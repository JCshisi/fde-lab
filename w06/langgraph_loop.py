# W06 · LangGraph 第二课：把直线改成"带条件边的回路"
#
# 和 langgraph_min.py 只差 3 处（下面用【改1】【改2】【改3】标出来了）：
#   【改1】State 多一格 attempts：记录已经搜过几次
#   【改2】search 节点：搜不到时不写结果，把 step 记成 "search_miss"
#   【改3】拼图时把 add_edge("search","answer") 换成 add_conditional_edges(...)
#          配一个路由函数 route_after_search：它像 W04 里的 if——
#             搜到了            → answer
#             没搜到、还没到上限 → 回 understand 换词重搜（回路就这么来的）
#             次数用完           → answer 兜底（不能无限循环，W04 的教训）
#
# 跑法（在 fde-lab 目录里）：
#   & $py w06\langgraph_loop.py                      # 默认问成都（资料库没有 → 会触发回路）
#   & $py w06\langgraph_loop.py "明天去北京天气怎么样？"  # 问北京（资料库有 → 一遍过，和上一课一样）

import os
import re
import sys
import httpx
from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()

# 和前面一样：不走系统代理，强制直连
http = httpx.Client(trust_env=False, timeout=httpx.Timeout(60.0, connect=10.0))

MAX_SEARCHES = 2   # 最多搜几次（到顶就放弃重试，转 answer 兜底）


# =====================================================================
# State：白板的格子清单
# =====================================================================

class SearchState(TypedDict):
    messages: Annotated[list, add_messages]   # 追加式对话记录
    user_query: str       # 理解后的"用户到底要什么"
    search_query: str     # 交给搜索的关键词
    search_results: str   # 搜索结果（空串 = 没搜到）
    final_answer: str     # 最终答案
    step: str             # 走到哪一步：start / understood / searched / search_miss / completed
    attempts: int         # 【改1】已搜索次数——路由函数靠它判断还能不能再试


# =====================================================================
# 模型调用（和上一课相同）
# =====================================================================

def call_llm(system: str, user: str, max_tokens: int = 500) -> str:
    """问一次模型，返回纯文本。"""
    body = {
        "model": os.getenv("LLM_MODEL_ID"),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    r = http.post(
        f"{os.getenv('LLM_BASE_URL')}/chat/completions",
        json=body,
        headers={"Authorization": f"Bearer {os.getenv('LLM_API_KEY')}"},
    )
    r.raise_for_status()
    return (r.json()["choices"][0]["message"].get("content") or "").strip()


# =====================================================================
# 假资料库：搜得到 / 搜不到，全看"搜索词里有没有这些城市"
# =====================================================================
# 真项目里这里是 Tavily 或向量检索；这里用"城市名匹配"代替，
# 为了让你能可复现地看到"搜不到"时流程怎么转弯。逻辑完全一样：
# 拿不到东西 → 返回空 → 交给路由决定下一步，而不是自己瞎编一个结果。

PAGES = {
    "北京": [
        "北京明天天气：多云，17~25℃，微风，适合户外活动。",
        "北京景点：故宫、天坛、颐和园需提前预约，周一闭馆；长城建议早去。",
        "北京 798 艺术区免费开放，适合拍照，傍晚人比较多。",
    ],
    "上海": [
        "上海明天小雨，19~22℃，出门记得带伞。",
        "上海外滩夜景 19:00 后最热闹；豫园城隍庙小吃多。",
    ],
    "杭州": [
        "杭州西湖明天晴，18~26℃，周末游客较多。",
        "杭州灵隐寺需提前在公众号预约。",
    ],
}


def fake_search(query: str) -> str:
    """搜：搜索词里提到哪个城市，就返回那个城市的网页；一个都没有 → 返回空串（没搜到）。"""
    hits = []
    for city, texts in PAGES.items():
        if city in query:
            hits.extend(texts)
    if not hits:
        return ""
    return "\n".join(f"[{i+1}] {t}" for i, t in enumerate(hits))


# =====================================================================
# 三个节点
# =====================================================================

def understand_node(state: SearchState) -> dict:
    """节点 1：理解问题 → 产出搜索词。重试时会带着"上次没搜到"的提示再问一次。"""
    # 原始问题永远在 messages 的第 1 条（HumanMessage）里；后面的都是 AI 的追加消息
    question = state["messages"][0].content

    # 如果是重试（attempts > 0），把上次失败的信息告诉模型，让它换个搜索词
    retry_hint = ""
    if state["attempts"] > 0:
        retry_hint = (
            f"\n注意：上一次的搜索词「{state['search_query']}」搜出来 0 条。"
            "请换一个更宽泛、更容易命中的关键词。"
        )

    reply = call_llm(
        system=(
            "你是搜索助手的第一步。看用户的话，做两件事：\n"
            "1. 用一句话总结他到底想了解什么\n"
            "2. 给一个适合搜索引擎的关键词串（去掉口语废话）\n"
            "严格按两行输出，不要多写字：\n"
            "理解：<一句话>\n"
            "搜索词：<关键词>"
        ),
        user=question + retry_hint,
    )
    print("    [模型原文 · 理解]\n    " + reply.replace("\n", "\n    "))

    m = re.search(r"搜索词\s*[:：]\s*(.+)", reply)
    search_query = m.group(1).strip() if m else question
    m2 = re.search(r"理解\s*[:：]\s*(.+)", reply)
    user_query = m2.group(1).strip() if m2 else question

    return {
        "user_query": user_query,
        "search_query": search_query,
        "step": "understood",
        "messages": [AIMessage(content=f"（第 {state['attempts'] + 1} 次理解）搜索词：{search_query}")],
    }


def search_node(state: SearchState) -> dict:
    """节点 2：拿 search_query 去搜。搜到写结果；搜不到把 step 标成 search_miss。"""
    attempt = state["attempts"] + 1          # 【改1】每进一次 search，次数 +1
    query = state["search_query"]
    results = fake_search(query)

    if results:
        n = results.count("[")
        print(f"    [搜索 #{attempt}] 「{query}」→ 命中 {n} 条")
        return {
            "search_results": results,
            "step": "searched",
            "attempts": attempt,
            "messages": [AIMessage(content=f"（搜索 #{attempt} 命中）{query}")],
        }

    # 【改2】搜不到：清空结果、step 记成 search_miss，让路由函数看得出来
    print(f"    [搜索 #{attempt}] 「{query}」→ 0 条（没搜到）")
    return {
        "search_results": "",
        "step": "search_miss",
        "attempts": attempt,
        "messages": [AIMessage(content=f"（搜索 #{attempt} 落空）{query}")],
    }


def answer_node(state: SearchState) -> dict:
    """节点 3：有结果就照着结果答；没结果就如实说没搜到（不编造）。"""
    if state["search_results"]:
        answer = call_llm(
            system="你是问答助手。只根据给出的搜索结果回答，不要编造结果里没有的信息。回答简洁，120 字以内。",
            user=(
                f"用户问题：{state['user_query']}\n"
                f"搜索结果：\n{state['search_results']}"
            ),
        )
    else:
        # 兜底分支：重试用完了还是没有资料，别硬编
        answer = call_llm(
            system=(
                "你是问答助手。这次没有检索到任何资料。"
                "请直接告诉用户没找到相关资料；可以给一句常识建议，但要说明未经检索核实。80 字以内。"
            ),
            user=f"用户问题：{state['user_query']}",
        )
    print("    [模型原文 · 回答]\n    " + answer.replace("\n", "\n    "))
    return {
        "final_answer": answer,
        "step": "completed",
        "messages": [AIMessage(content=answer)],
    }


# =====================================================================
# 路由函数：【改3】相当于手写 while 循环里的那个 if
# =====================================================================
# 它只做一件事：看当前白板，返回一个"路由键"字符串。
# 这个字符串必须在 add_conditional_edges 的字典里有对应项，否则流程会报错。

def route_after_search(state: SearchState) -> str:
    if state["step"] == "searched":
        print("    [路由] 搜到了 → 去 answer")
        return "ok"

    if state["attempts"] < MAX_SEARCHES:
        print(f"    [路由] 第 {state['attempts']} 次落空，还有次数 → 回 understand 换词重搜")
        return "retry"

    print(f"    [路由] 已试满 {MAX_SEARCHES} 次仍落空 → 不再重试，去 answer 兜底")
    return "giveup"


# =====================================================================
# 拼图
# =====================================================================

def build_graph():
    builder = StateGraph(SearchState)

    builder.add_node("understand", understand_node)
    builder.add_node("search", search_node)
    builder.add_node("answer", answer_node)

    builder.add_edge(START, "understand")       # 入口 → 理解
    builder.add_edge("understand", "search")    # 理解 → 搜索

    # 【改3】搜索之后不再写死走向，而是交给 route_after_search 决定走哪条路
    builder.add_conditional_edges(
        "search",                  # 从哪个节点出发
        route_after_search,        # 问谁"下一步去哪"
        {                          # 路由表：路由函数返回的字符串 → 真正要去的节点
            "ok": "answer",        # 搜到了 → 回答
            "retry": "understand", # 没搜到、还有次数 → 回到理解节点（画出来就是一个圈）
            "giveup": "answer",    # 次数用完 → 硬着头皮去回答（兜底）
        },
    )

    builder.add_edge("answer", END)

    return builder.compile()


# =====================================================================
# 跑
# =====================================================================

def short(text: str, n: int = 46) -> str:
    text = (text or "").replace("\n", " ")
    return text if len(text) <= n else text[:n] + "…"


def run(question: str):
    print("\n" + "=" * 62)
    print(f"用户问题：{question}")
    print("=" * 62)

    graph = build_graph()
    init_state = {
        "messages": [HumanMessage(content=question)],
        "user_query": "",
        "search_query": "",
        "search_results": "",
        "final_answer": "",
        "step": "start",
        "attempts": 0,
    }

    for i, snap in enumerate(graph.stream(init_state, stream_mode="values")):
        print(f"—— 第 {i} 次快照 · step={snap['step']} · attempts={snap['attempts']} ——")
        for key in ("user_query", "search_query", "search_results", "final_answer"):
            print(f"  {key:15s} = {short(snap[key])}")
        print(f"  messages 条数    = {len(snap['messages'])}")

    print("\n================ 最终答案 ================")
    print(snap["final_answer"])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(sys.argv[1])
    else:
        run("周末去成都玩什么？")
