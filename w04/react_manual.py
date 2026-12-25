# W04 · 手写 ReAct（不使用任何 Agent 框架）
#
# ReAct 是什么，一句话：
#   让模型"边想边做"——想一步（Thought）、做一个动作（Action）、看结果（Observation），
#   然后再想下一步。和人类查资料算账的顺序一样。
#
# 为什么必须手写：
#   框架会把"循环 + 解析 + 错误处理"藏起来。这三样恰恰是 Agent 最容易崩的地方。
#   你手写一遍，就知道框架替你扛了什么、又埋了什么坑。
#
# 本文件只有三层，全部自己实现：
#   1. 工具层：几个普通 Python 函数，加上一份"说明书"
#   2. 提示词层：告诉模型有哪些工具、必须按什么格式回话
#   3. 循环层：调模型 → 抠出 Action → 执行 → 把结果喂回去 → 直到拿到 Final Answer
#
# 跑法：GoLab 进目录，然后  & $py w04\react_manual.py

import os
import re
import ast
import sys
import json
import time

import httpx
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding="utf-8")   # 避免 Windows 控制台中文乱码/崩
load_dotenv()

# 和前面几周一样：不读系统代理设置，强制直连（这台机器上残留过一个已关闭的代理）
http = httpx.Client(trust_env=False, timeout=httpx.Timeout(120.0, connect=10.0))


# =====================================================================
# 第 1 层：工具层
# =====================================================================
#
# 工具就是"普通函数 + 一段给模型看的说明书"。
# 注意：模型不会真的调用你的函数。它只会输出一行文字 Action: calc[199*120]，
# 是你的代码读到这行文字、才去执行函数。这个区别很关键——
# 所谓"AI 会自己用工具"，本质是"AI 说了一句暗号，代码照暗号办事"。

PRICE_DB = {          # 假装这是公司数据库，模型自己不可能知道这些数
    "A": 199,
    "B": 349,
    "C": 599,
}
SALES = {"A": 120, "B": 47, "C": 12}   # 上个月各产品销量


def tool_lookup(product: str) -> str:
    """查产品单价。参数：产品名（A / B / C）。"""
    print(f"      🗂  正在查数据库 …")
    key = product.strip().upper()
    if key in PRICE_DB:
        return f"{key} 的单价是 {PRICE_DB[key]} 元"
    return f"查不到产品 {product!r}，只有 A/B/C"


def tool_calc(expr: str) -> str:
    """算数学表达式。参数：一个算式，比如 199*120+349*47。"""
    print(f"      🧮 正在计算 {expr} …")
    # 为什么不用 eval 直接算：eval 能执行任意代码，模型吐出 __import__('os').system(...) 就完了。
    # 这里用 ast 先检查：只允许数字、四则运算、括号，别的一律拒绝。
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


# 工具注册表：名字 → (函数, 给模型看的说明)
TOOLS = {
    "lookup": (tool_lookup, "查产品单价。参数是产品名，例如 lookup[A]"),
    "calc": (tool_calc, "计算算式。参数是数学表达式，例如 calc[199*120+349*47]"),
}


# =====================================================================
# 第 2 层：提示词层
# =====================================================================
#
# ReAct 的提示词只有一个任务：把模型"锁"进格式里。
# 它必须每次只输出一步，而且必须用 Action: 工具名[参数] 这种写法，
# 否则循环层的正则抠不出来，整条链就断了。

def build_system() -> str:
    """把所有工具的说明书拼成一段文字，塞进系统提示。"""
    lines = [f"- {name}: {desc}" for name, (_, desc) in TOOLS.items()]
    return f"""你是一个严谨的计算助手，必须借助工具，不许自己心算。

可用工具：
{chr(10).join(lines)}

严格按下面的格式回复，一次只做一步：

Thought: 你现在要做什么，为什么
Action: 工具名[参数]

系统会返回一行 Observation: （工具的真实结果），然后你再继续下一轮。
当你有足够信息回答时，用这个格式收尾：

Thought: 我已经得到全部信息
Final Answer: 最终答案

硬性要求：
1. 不要自己写 Observation，那是系统写给你的。
2. 一次只输出一个 Action，不要连续写多个。
3. 单价必须用 lookup 查，不要凭印象写数字。
"""


# =====================================================================
# 第 3 层：循环层（ReAct 的心脏，约 40 行）
# =====================================================================

def call_llm(system: str, user: str) -> str:
    """问一次模型。注意 stop 参数：遇到 "Observation:" 就立刻停，
    防止模型自问自答（自己编一个观察结果，直接跳到结论——这是最常见的假成功）。"""
    body = {
        "model": os.getenv("LLM_MODEL_ID"),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.0,       # 0 度：让它的行为尽量可复现
        "max_tokens": 900,        # 给推理模型留够字数，太小会把格式挤断
        "stop": ["Observation:"], # ← 关键：不许它自己演 Observation
    }
    r = http.post(
        f"{os.getenv('LLM_BASE_URL')}/chat/completions",
        json=body,
        headers={"Authorization": f"Bearer {os.getenv('LLM_API_KEY')}"},
    )
    r.raise_for_status()
    return (r.json()["choices"][0]["message"].get("content") or "").strip()


def extract_action(reply: str):
    r"""从模型回复里抠出 (工具名, 参数)。抠不到返回 None。

    为什么不用正则：第一版我写的是
        r"Action:\s*(\w+)\s*[\[(](.*?)[\])]"
    看着挺好，但非贪婪的 .*? 遇到参数里嵌套括号就截断——
    模型写 calc[199(120)]，它抠出来是 "199(120"，右括号被当成了结束符。
    结果工具收到一个残缺表达式、报错、模型换写法再试，一步错步步错。
    所以这里改成逐字符扫描 + 括号配对计数，嵌套多少层都不怕。
    """
    m = re.search(r"Action\s*[:：]\s*([A-Za-z_]\w*)\s*", reply)
    if not m:
        return None
    name = m.group(1)
    i = m.end()
    if i >= len(reply) or reply[i] not in "[【(":
        return None
    open_ch = reply[i]
    close_ch = {"[": "]", "【": "】", "(": ")"}[open_ch]
    depth = 0
    for j in range(i, len(reply)):
        c = reply[j]
        if c in "[【(":
            depth += 1
        elif c in "]】)":
            depth -= 1
            if depth == 0:
                return name, reply[i + 1:j].strip()
    return None      # 括号没闭合，说明它话没说完或被截断了


def run_react(question: str, max_steps: int = 8) -> dict:
    """跑一整轮 ReAct。返回答案、轨迹、以及失败原因（如果有）。"""
    system = build_system()

    # scratchpad = 草稿纸。每轮把"模型说的话 + 工具的真实结果"都拼上去，
    # 下一次调用时整张草稿纸重新喂给模型——这就是模型"记得自己做过什么"的方式。
    # 大模型本身没有记忆，每次调用都是失忆的。记忆靠你外部拼。
    scratchpad = ""
    trace = []      # 给"失效清单"用：记下每一步到底发生了什么

    for step in range(1, max_steps + 1):
        user = f"问题：{question}\n\n{scratchpad}\n请给出下一步。"
        reply = call_llm(system, user)

        print(f"\n  ── 第 {step} 步 ──────────────────────────")
        print("  " + reply.replace("\n", "\n  "))

        # 情况 A：模型给出了最终答案 → 结束
        m_final = re.search(r"Final Answer\s*[:：]\s*(.+)", reply, re.S)
        if m_final:
            return {"ok": True, "answer": m_final.group(1).strip(),
                    "trace": trace, "steps": step}

        # 情况 B：模型给了一个 Action → 执行它
        parsed = extract_action(reply)
        if parsed:
            name, arg = parsed
            if name not in TOOLS:
                obs = f"没有这个工具：{name}。可用的是：{list(TOOLS)}"
                trace.append({"step": step, "error": "工具名不存在", "raw": reply})
            else:
                obs = TOOLS[name][0](arg)     # ← 真正执行的地方
                trace.append({"step": step, "action": name, "arg": arg, "obs": obs})
            print(f"      ↳ Observation: {obs}")
            # 把这一步的完整对话拼回草稿纸，下一轮模型就能看到
            scratchpad += f"\n{reply}\nObservation: {obs}\n"
            continue

        # 情况 C：既没有 Final Answer 也没有合法 Action → 格式崩了
        # 这一步是手写 ReAct 最值钱的地方：框架通常在这里静默重试，你永远不知道它崩过。
        trace.append({"step": step, "error": "格式不合法", "raw": reply})
        print("      ↳ [格式错误] 既没有 Final Answer，也没有能识别的 Action")
        scratchpad += (
            f"\n{reply}\n"
            "Observation: 你上一条回复格式不合法。必须严格用 "
            "Action: 工具名[参数] 或 Final Answer: 答案。请重来。\n"
        )

    # 步数用光还没答案 → 也是一种失败，而且是最难查的一种（它看起来"还在努力"）
    return {"ok": False, "answer": None, "trace": trace,
            "steps": max_steps, "reason": "超过最大步数仍未收敛"}


# =====================================================================
# 主程序
# =====================================================================

QUESTION = (
    "我们有三款产品 A、B、C，单价请用工具查询。上个月销量分别是 A 120 件、B 47 件、C 12 件。"
    "请算：1) 上月总营收是多少？2) 如果全线下调 8 折，营收变成多少？"
)

if __name__ == "__main__":
    print("=" * 74)
    print("手写 ReAct · 不用任何框架")
    print("=" * 74)
    print(f"问题：{QUESTION}")

    t0 = time.time()
    result = run_react(QUESTION)
    cost = time.time() - t0

    print("\n" + "=" * 74)
    if result["ok"]:
        print(f"最终答案（用了 {result['steps']} 步，{cost:.1f} 秒）")
        print("=" * 74)
        print(result["answer"])
    else:
        print(f"失败：{result.get('reason')}（{result['steps']} 步，{cost:.1f} 秒）")
        print("=" * 74)

    # 把轨迹存下来，后面写《范式失效清单》要用
    out_dir = os.path.join(os.path.dirname(__file__), "traces")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "react_run.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"question": QUESTION, **result}, f, ensure_ascii=False, indent=2)
    print(f"\n轨迹已存：{path}")

    # 自己核对一遍正确数字，不用信模型
    total = 199 * 120 + 349 * 47 + 599 * 12
    print(f"\n【人工核对】原价营收 = 199×120 + 349×47 + 599×12 = {total} 元")
    print(f"            打 8 折后 = {total} × 0.8 = {total * 0.8:.0f} 元")
    print("  对不上就说明它算错了——这就是'真算了还是蒙的'那条判据。")
