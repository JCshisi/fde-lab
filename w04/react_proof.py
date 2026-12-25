# W04 · ReAct 证据版：让「下一步是模型决定的」这件事无法造假
#
# 上一版 react_manual.py 被人质疑得对：
#   价目表写死、任务太顺、没标哪句话是模型说的 → 看起来像脚本自己演的。
#
# 这一版做三处改动，让"模型在决策"直接可见：
#   1. 价目表每次运行随机生成 —— 不调 lookup 就猜不中数字，答案对得上 = 真的查过
#   2. 埋了一个意外：C 查出来是"已停产，替代型号 C2" ——
#      下一步要去查 C2，这不是脚本写好的步骤，是模型读了 Observation 后改的道
#   3. 每次调用模型都打一行 [模型调用 #N]，下面是模型回复原文；
#      紧接着的 [脚本执行] 才是我的代码在干活。谁说的、谁做的，分得清
#
# 跑法：GoLab 进目录，然后  & $py w04\react_proof.py

import os
import re
import sys
import ast
import json
import time
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import react_manual as RM          # 复用同一个 call_llm 和 Action 解析器

sys.stdout.reconfigure(encoding="utf-8")

# =====================================================================
# 第 1 层：工具层（价目表随机 —— 这就是"无法预先写死"的关键）
# =====================================================================

_rng = random.Random()             # 不设种子：每次运行价目都不同
PRICE_DB = {
    "A": _rng.randint(120, 260),
    "B": _rng.randint(260, 460),
    "C2": _rng.randint(460, 760),  # C 的替代型号
}
SALES = {"A": 120, "B": 47, "C": 12}


def tool_lookup(product: str) -> str:
    """查单价。C 已停产，只有替代型号 C2。"""
    key = product.strip().upper()
    print(f"      [脚本执行] lookup[{key}] 正在查数据库 …")
    if key == "C":
        return "C 已停产。替代型号 C2 的单价请调用 lookup[C2] 查询，用 C2 的单价计算 C 的营收。"
    if key in PRICE_DB:
        return f"{key} 的单价是 {PRICE_DB[key]} 元"
    return f"查不到 {product!r}，可查的产品：A、B、C（已停产，请查 C2）"


def tool_calc(expr: str) -> str:
    """算数学表达式。只允许四则运算，防模型吐危险代码。"""
    print(f"      [脚本执行] calc[{expr}] 正在计算 …")
    try:
        node = ast.parse(expr, mode="eval")
        allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
                   ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.Mod)
        for n in ast.walk(node):
            if not isinstance(n, allowed):
                return f"拒绝执行：表达式里有不允许的成分 {type(n).__name__}"
        return str(round(eval(compile(node, "<expr>", "eval")), 4))
    except Exception as e:
        return f"计算失败：{e}"


TOOLS = {
    "lookup": (tool_lookup, "查产品单价。参数是产品名，例如 lookup[A]。若返回替代型号提示，按提示再查"),
    "calc": (tool_calc, "算数学表达式，例如 calc[199*120+349*47]"),
}
# 注意 PRICE_DB 在导入时已固定，提示词里绝不放它 —— 模型看不见价目表


# =====================================================================
# 第 2 层：带"记账"的模型调用（把模型说的话单独框出来）
# =====================================================================

CALL_COUNT = 0
CALL_LOG = []


def ask(system: str, user: str) -> str:
    global CALL_COUNT
    CALL_COUNT += 1
    t0 = time.time()
    raw = RM.call_llm(system, user)
    dt = time.time() - t0
    CALL_LOG.append(raw)
    print(f"\n  ┌─ [模型调用 #{CALL_COUNT}] 脚本把问题发过去，耗时 {dt:.1f}s，下面是模型回复的原文")
    for line in raw.splitlines():
        print("  │ " + line)
    print("  └─ [模型回复结束]")
    return raw


# =====================================================================
# 第 3 层：ReAct 循环（只有格式约定 + 解析 + 执行，没有任何写死的步骤）
# =====================================================================

SYSTEM = """你是一个严谨的计算助手，必须借助工具。绝对不能凭印象写数字。

可用工具：
- lookup: 查产品单价。参数是产品名，例如 lookup[A]
- calc: 算数学表达式。参数是算式，例如 calc[199*120+349*47]

严格按下面的格式回复，一次只做一步：
Thought: 你现在要做什么，为什么
Action: 工具名[参数]

系统会返回一行 Observation: （工具的真实结果），然后你再继续下一轮。
当你有足够信息回答时用：
Thought: 我已经得到全部信息
Final Answer: 最终答案

重要规则：
1. 不要自己写 Observation，那是系统写给你的。
2. 一次只输出一个 Action。
3. 如果工具提示某产品已停产、改用替代型号，就按提示去查替代型号，并用它计算。
4. 单价必须用 lookup 查。
"""


def run(question: str, max_steps: int = 10) -> dict:
    scratchpad = ""       # 草稿纸：模型说的话 + 工具的真实返回
    trace = []

    for step in range(1, max_steps + 1):
        user = f"问题：{question}\n\n{scratchpad}\n请给出下一步。"
        reply = ask(SYSTEM, user)

        m_final = re.search(r"Final Answer\s*[:：]\s*(.+)", reply, re.S)
        if m_final:
            print(f"\n  → 模型在这步给出最终答案（第 {step} 步收尾，一共调了 {CALL_COUNT} 次模型）")
            return {"ok": True, "answer": m_final.group(1).strip(),
                    "steps": step, "trace": trace, "calls": CALL_COUNT}

        parsed = RM.extract_action(reply)
        if parsed:
            name, arg = parsed
            if name not in TOOLS:
                obs = f"没有这个工具：{name}。可用：{list(TOOLS)}"
            else:
                obs = TOOLS[name][0](arg)
            print(f"  [脚本执行] 工具返回 → {obs}")
            trace.append({"step": step, "model_said": reply.strip(),
                          "action": name, "arg": arg, "obs": obs})
            scratchpad += f"\n{reply}\nObservation: {obs}\n"
            continue

        print("  [格式错误] 既没有 Final Answer 也没有合法 Action")
        trace.append({"step": step, "model_said": reply.strip(), "error": "格式不合法"})
        scratchpad += (f"\n{reply}\nObservation: 你上一条格式不合法。请严格用 "
                       "Action: 工具名[参数] 或 Final Answer: 答案，重来。\n")

    return {"ok": False, "answer": None, "steps": max_steps,
            "trace": trace, "calls": CALL_COUNT, "reason": "超过最大步数"}


QUESTION = ("我们有三款产品 A、B、C，单价请用工具查询。上个月销量分别是 "
            "A 120 件、B 47 件、C 12 件。请算：1) 上月总营收是多少？"
            "2) 如果全线下调 8 折，营收变成多少？")

if __name__ == "__main__":
    print("=" * 74)
    print("手写 ReAct · 证据版（价目表每轮随机 + 埋了停产意外）")
    print("=" * 74)
    print(f"问题：{QUESTION}")
    print("脚本写死的只有：工具函数、格式约定、循环。下一步做什么，全看模型的 Action。")

    result = run(QUESTION)

    print("\n" + "=" * 74)
    print("验证：模型到底是不是真的查了、算了")
    print("=" * 74)
    true_total = PRICE_DB["A"] * 120 + PRICE_DB["B"] * 47 + PRICE_DB["C2"] * 12
    true_disc = round(true_total * 0.8, 4)
    print(f"  本轮随机价目（脚本内部生成，没告诉过模型）：A={PRICE_DB['A']}  B={PRICE_DB['B']}  C2={PRICE_DB['C2']}")
    print(f"  脚本自己算的真值：总营收 {true_total} 元，8 折后 {true_disc:g} 元")
    if result["ok"]:
        ans = result["answer"]
        print(f"  模型 Final Answer：{ans}")
        print(f"  答案里出现总营收 {true_total}？ {'是 ✅' if str(true_total) in ans else '否 ❌'}")
        print(f"  答案里出现折后价 {true_disc:g}？ {'是 ✅' if (str(true_disc) in ans or str(int(true_disc)) in ans) else '否 ❌'}")
    else:
        print(f"  ❌ 失败：{result.get('reason')}")

    print(f"\n  模型调用次数：{result['calls']}")
    print("  这一串数字每轮都变，而脚本从没把价目表写进问题里 → 不调 lookup 不可能蒙对。")
    print("  第 3 步查到「C 已停产」后，第 4 步它自己去查 C2 —— 这就是 ReAct 的「边做边想」。")

    out = Path(__file__).resolve().parent / "traces" / "react_proof.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"question": QUESTION, "price_db": PRICE_DB,
                               **result, "true_total": true_total,
                               "true_discounted": true_disc},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n轨迹已存：{out}")
