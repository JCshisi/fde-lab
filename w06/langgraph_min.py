# W06 · LangGraph 最小版：三步问答助手（理解 → 搜索 → 回答）
#
# 先别管语法，先记住它和你 W04 手写的 react_manual.py 是同一个东西：
#   W04：一个 while 循环 + 一块 state 字典 + 一个 if 判断下一步 —— 你自己调度流程
#   LangGraph：把这三个东西画成"图"，让框架替你调度 —— 你只写每个节点里的那个函数
#
# 对照关系（看代码时心里默念这三行）：
#   State  = 那块共享白板（还是字典，只是规定了有哪些格子）
#   节点    = 一个普通 Python 函数：读 state → 返回"我改了的格子"
#   边      = 箭头；条件边 = 你写的 if（这一版全是直线，还没用条件边）
#   compile = 把图纸交给框架，生成一台能跑起来的"机器"
#
# 本文件不用 Tavily（没有 key），"搜索"用本地假网页代替 —— 这一步本来就是装个样子，
# 真正要看的是：白板（state）怎么在节点之间一格一格被填满。
#
# 跑法：GoLab 里先 cd 进 fde-lab，然后
#   & $py w06\langgraph_min.py
#   & $py w06\langgraph_min.py "明天去北京天气怎么样"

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

# 和 W04 一样：不读系统代理设置，强制直连
http = httpx.Client(trust_env=False, timeout=httpx.Timeout(60.0, connect=10.0))


# =====================================================================
# 第 1 部分：State —— 共享白板的"格子说明书"
# =====================================================================
# TypedDict 不会在运行时检查任何东西，它只是一份声明：
# "这块白板上有这 6 个格子，名字别写错"。写错名字 Python 不报错，
# 但值会掉到白板外面，下一个节点永远读不到 —— 所以字段名要逐字一致。

class SearchState(TypedDict):
    messages: Annotated[list, add_messages]   # 对话记录；Annotated+add_messages 表示"只追加、不覆盖"
    user_query: str       # 理解阶段的产出：用户到底想知道什么
    search_query: str     # 优化后交给搜索引擎的关键词
    search_results: str   # 搜索返回的结果
    final_answer: str     # 最终答案
    step: str             # 当前走到哪一步了（方便我们观察）


# =====================================================================
# 第 2 部分：调模型的工具函数（和 W04 的 call_llm 一模一样）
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
# 第 3 部分：三个节点 —— 每个都是"读 state → 返回我改的格子"
# =====================================================================
# 注意节点只 return 自己改的那几个字段，不是整个 state。
# 框架会把返回值"合并"进白板：返回里没有的格子，原样保留。
# （教材 6.5.1 第一段写的是 return state 整个对象，6.5.2 写的是 return {...} 只给改动 ——
#   两种写法都能跑，后一种是官方推荐，也更不容易手滑覆盖别人的格子。）

def understand_node(state: SearchState) -> dict:
    """节点 1：理解用户问题，并把问题改写成一句搜索词。"""
    # 用户的话存在 messages 的最后一条里（add_messages 把它转成了 HumanMessage 对象）
    question = state["messages"][-1].content

    reply = call_llm(
        system=(
            "你是搜索助手的第一步。看用户的话，做两件事：\n"
            "1. 用一句话总结他到底想了解什么\n"
            "2. 给一个适合搜索引擎的关键词串（去掉口语里的废话）\n"
            "严格按两行输出，不要多写字：\n"
            "理解：<一句话>\n"
            "搜索词：<关键词>"
        ),
        user=question,
    )
    print("    [模型原文 · 理解]\n    " + reply.replace("\n", "\n    "))

    # 从模型回复里抠"搜索词："这一行；抠不到就退回用原问题，别让流程断掉
    m = re.search(r"搜索词\s*[:：]\s*(.+)", reply)
    search_query = m.group(1).strip() if m else question
    m2 = re.search(r"理解\s*[:：]\s*(.+)", reply)
    user_query = m2.group(1).strip() if m2 else question

    # 只返回我改的 4 个格子
    return {
        "user_query": user_query,
        "search_query": search_query,
        "step": "understood",
        "messages": [AIMessage(content=f"（理解）{user_query}｜搜索词：{search_query}")],
    }


# 假网页库：本地写死几条"搜索结果"，代替 Tavily（没有 API key 也能把流程跑完）
FAKE_WEB = [
    "北京明天天气：多云，17~25℃，微风，适合户外活动。",
    "北京景点：故宫、天坛、颐和园需提前预约，周一闭馆；长城建议早去。",
    "北京 798 艺术区免费开放，适合拍照，傍晚人比较多。",
    "上海明天小雨，19~22℃，出门记得带伞。",
    "杭州西湖明天晴，18~26℃，周末游客较多。",
]


def fake_search(query: str, top_k: int = 2) -> str:
    """假搜索：按"查询里的字命中了几成"给每条网页打分，取最高的两条。
    它不懂语义，只是让 search_results 这格有东西 —— 换成真 Tavily 只需改这一个函数。"""
    q = set(ch.lower() for ch in query if ch.strip())
    ranked = sorted(
        FAKE_WEB,
        key=lambda page: len(q & set(page.lower())) / max(len(q), 1),
        reverse=True,
    )
    return "\n".join(f"[{i+1}] {page}" for i, page in enumerate(ranked[:top_k]))


def search_node(state: SearchState) -> dict:
    """节点 2：拿上一步写好的 search_query 去搜，把结果写进 search_results。"""
    query = state["search_query"]          # 读：上一个节点留下的搜索词
    print(f"    [搜索] 关键词：{query}")
    results = fake_search(query)           # 干活（真项目这里换成 Tavily 调用）

    return {
        "search_results": results,
        "step": "searched",
        "messages": [AIMessage(content=f"（搜索完成）{query}")],
    }


def answer_node(state: SearchState) -> dict:
    """节点 3：拿"用户原本想问的" + "搜到的结果" 生成最终答案。"""
    answer = call_llm(
        system="你是问答助手。只根据给出的搜索结果回答用户问题，不要编造搜索结果里没有的信息。回答简洁，120 字以内。",
        user=(
            f"用户问题：{state['user_query']}\n"
            f"搜索词：{state['search_query']}\n"
            f"搜索结果：\n{state['search_results']}"
        ),
    )
    print("    [模型原文 · 回答]\n    " + answer.replace("\n", "\n    "))

    return {
        "final_answer": answer,
        "step": "completed",
        "messages": [AIMessage(content=answer)],
    }


# =====================================================================
# 第 4 部分：拼图 —— 把三个节点用直线串起来
# =====================================================================

def build_graph():
    builder = StateGraph(SearchState)              # 拿着"白板说明书"建一张空图

    builder.add_node("understand", understand_node)  # 登记节点：名字 → 函数
    builder.add_node("search", search_node)
    builder.add_node("answer", answer_node)

    builder.add_edge(START, "understand")          # 从哪进：START → 理解
    builder.add_edge("understand", "search")       # 直线：理解完 → 必去搜索
    builder.add_edge("search", "answer")           # 直线：搜索完 → 必去回答
    builder.add_edge("answer", END)                # 回答完 → 收工

    return builder.compile()                       # 收工前"编译"：把图纸变成能跑的机器


# =====================================================================
# 第 5 部分：跑起来 —— 每跑完一个节点，打印一次白板
# =====================================================================

def short(text: str, n: int = 46) -> str:
    """把长文本压成一行短预览，方便在终端看整块白板。"""
    text = (text or "").replace("\n", " ")
    return text if len(text) <= n else text[:n] + "…"


def main():
    question = sys.argv[1] if len(sys.argv) > 1 else "明天我要去北京，天气怎么样？有合适的景点吗？"
    print(f"\n用户问题：{question}\n")

    graph = build_graph()

    # 初始白板：每个格子都要给值（哪怕空字符串），不然节点读它会 KeyError
    init_state = {
        "messages": [HumanMessage(content=question)],
        "user_query": "",
        "search_query": "",
        "search_results": "",
        "final_answer": "",
        "step": "start",
    }

    # stream_mode="values"：每跑完一个节点，就把当时的整块白板吐出来一次
    for i, snap in enumerate(graph.stream(init_state, stream_mode="values")):
        print(f"—— 第 {i} 次快照 · step={snap['step']} ——")
        for key in ("user_query", "search_query", "search_results", "final_answer"):
            print(f"  {key:15s} = {short(snap[key])}")
        # messages 的条数每次 +1，这就是 add_messages 在起作用：追加，不是覆盖
        print(f"  messages 条数    = {len(snap['messages'])}")

    print("\n================ 最终答案 ================")
    print(snap["final_answer"])


if __name__ == "__main__":
    main()
