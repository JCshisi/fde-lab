# W04 · 手写 Plan-and-Solve（先定计划，再一步步执行）
#
# 和 ReAct 的根本区别，一句话：
#   ReAct 是"走一步看一步"——每一步临时决定下一步干什么。
#   Plan-and-Solve 是"先出完整攻略，再照着做"——开头就把所有步骤定死，执行时不改计划。
#
# 打个比方：
#   ReAct 像出租车司机，乘客说个大概，他一路问路、随时改道。
#   Plan-and-Solve 像旅行团，出发前定好 8 天行程，导游按表走，中途不换。
#
# 什么时候谁更好：
#   路况复杂、随时有意外 → ReAct（能改道）
#   步骤清晰、要省时间   → Plan-and-Solve（一次规划，每步都短，token 少）
#
# 代价也在这里：计划一旦定错，执行得越顺、错得越远。这叫「计划僵化」。
#
# 跑法：& $py w04\plan_solve.py

import os
import re
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# 工具和提问都复用 ReAct 那份，保证两种范式比的是"同一个任务"
from react_manual import TOOLS, call_llm, extract_action, QUESTION

sys.stdout.reconfigure(encoding="utf-8")


# =====================================================================
# 角色一：规划器（Planner）
# =====================================================================
# 它只看任务，不看数据，一口气把步骤列完。注意这个"不看数据"——
# 这正是它的软肋：不知道中间结果，就可能规划出一条走不通的路线。

PLANNER_SYS = """你是任务规划器。把用户的任务拆成 3–5 个可执行的步骤。

要求：
1. 每步只做一件小事，动词开头（例如"查询 A 的单价"）。
2. 步骤要能靠工具完成，可用工具：lookup（查单价）、calc（算算式）。
3. 只输出一个 JSON 数组，不要任何解释、不要 markdown 代码块。

输出格式示例（只是示意格式，绝不是本题答案）：
["步骤一：做某件具体的事", "步骤二：再做下一件具体的事", "步骤三：算出结果"]
"""


def make_plan(question: str) -> list:
    """让模型一次性给出完整计划。"""
    raw = call_llm(PLANNER_SYS, f"任务：{question}")
    print("  [规划器模型原始回复 ↓ —— 这份计划是模型写的，脚本里没有写死任何步骤]")
    for line in raw.strip().splitlines():
        print("  │ " + line)
    print("  [规划器回复结束]")

    # 从回复里抠出 JSON 数组。模型爱加 ```json 包裹，所以别直接 json.loads 整段。
    m = re.search(r"\[[\s\S]*\]", raw)
    if not m:
        print(f"  [规划失败] 没有找到 JSON 数组，原始输出：\n{raw[:300]}")
        return []
    try:
        plan = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        print(f"  [规划失败] JSON 解析不了：{e}\n原始输出：{m.group(0)[:300]}")
        return []

    # 防御：模型可能返回 [{"step": "..."}] 这种对象数组，统一转成字符串列表
    out = []
    for item in plan:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            out.append(str(item.get("step") or item.get("description") or item))
    return out


# =====================================================================
# 角色二：执行器（Executor）
# =====================================================================
# 它每次只盯一个步骤，但能查到"前面几步的结果"（这就是状态）。
# 关键设计：把已完成的结果拼进提示，否则第 3 步不知道第 1 步查到了什么。

EXECUTOR_SYS = """你是步骤执行器。你只负责完成当前这一小步，不要去做别的步骤。

可用工具：
- lookup[产品名]：查单价
- calc[算式]：算数学表达式

规则：
1. 需要工具时，输出一行 Action: 工具名[参数]，然后等系统的 Observation。
2. 这一步完成后，用一行「结论：……」写出你能确定的事实或数字。
3. 不要自己写 Observation。
"""


def run_tool(name: str, arg: str) -> str:
    """执行工具。名字不对就给个明确的错，别静默吞掉。"""
    if name not in TOOLS:
        return f"没有这个工具：{name}，可用的是 {list(TOOLS)}"
    return TOOLS[name][0](arg)


def exec_step(question: str, step: str, memory: list, max_tools: int = 3) -> str:
    """执行单个步骤。最多允许 max_tools 次工具调用，防止它在这一步里绕圈。"""
    # 把已完成步骤的结果整理成一段文字 —— 这就是"状态"
    done = "\n".join(f"- {s} → {r}" for s, r in memory) or "（还没有完成的步骤）"

    scratch = ""
    reply = ""
    for _ in range(max_tools + 1):
        user = (f"总任务：{question}\n\n已完成的步骤：\n{done}\n\n"
                f"现在只做这一步：{step}\n{scratch}")
        reply = call_llm(EXECUTOR_SYS, user)

        parsed = extract_action(reply)
        if not parsed:
            break                     # 没有 Action，说明它在给结论了
        name, arg = parsed
        obs = run_tool(name, arg)
        print(f"      ↳ {name}[{arg}] = {obs}")
        scratch += f"\n{reply}\nObservation: {obs}\n"

    return reply


# =====================================================================
# 主流程：规划 → 逐步执行 → 汇总
# =====================================================================

def run_plan_solve(question: str) -> dict:
    print("\n" + "=" * 74)
    print("阶段 1 · 规划（一次性定完全部步骤）")
    print("=" * 74)

    plan = make_plan(question)
    if not plan:
        return {"ok": False, "reason": "规划失败，一步都没跑", "plan": []}

    for i, s in enumerate(plan, 1):
        print(f"  {i}. {s}")

    print("\n" + "=" * 74)
    print("阶段 2 · 执行（照着计划走，不重新规划）")
    print("=" * 74)

    memory = []       # 状态：已完成步骤 → 结果
    for i, step in enumerate(plan, 1):
        print(f"\n  ── 步骤 {i}/{len(plan)}：{step}")
        result = exec_step(question, step, memory)
        # 把这一步的结论截短一点存进状态，防止上下文越滚越长
        memory.append((step, result[-300:]))
        body = result[:160].replace("\n", " ")
        if body.startswith("结论："):          # 模型自己已经带了前缀，别打两遍
            body = body[len("结论："):]
        print(f"      结论：{body}")

    print("\n" + "=" * 74)
    print("阶段 3 · 汇总（把各步结论拼起来出最终答案）")
    print("=" * 74)

    collected = "\n".join(f"{i}. {s} → {r}" for i, (s, r) in enumerate(memory, 1))
    final = call_llm(
        "你是汇总员。根据下面每一步的结果，回答用户最初的问题。只输出最终答案，简洁。",
        f"用户的问题：{question}\n\n各步执行结果：\n{collected}",
    )
    print(final)

    return {"ok": True, "plan": plan, "memory": memory, "answer": final}


if __name__ == "__main__":
    print("=" * 74)
    print("手写 Plan-and-Solve · 先规划，后执行")
    print("=" * 74)
    print(f"问题：{QUESTION}")
    print("（和 ReAct 用的是同一道题；可以直接对比两者的步数和答案）")

    result = run_plan_solve(QUESTION)

    path = Path(__file__).resolve().parent / "traces" / "plan_solve_run.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n轨迹已存：{path}")

    total = 199 * 120 + 349 * 47 + 599 * 12
    print(f"\n【人工核对】原价营收 {total} 元，打 8 折 {total * 0.8:g} 元")
    print("注意看：它的计划里有没有漏掉某一步？如果有，执行得再顺也没用——这叫计划僵化。")
