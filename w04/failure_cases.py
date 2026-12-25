# W04 · 失败探针：专门去"骗"三种范式翻车，并把原始输出留证
#
# 为什么要专门写一个"找失败"的脚本：
#   成功跑通的 demo 只能证明"这条路能走"，证明不了"它什么时候不走"。
#   而工程上真正要写进文档的，是后一件事——你上线后半夜被叫起来，靠的是它。
#
# 本脚本不追求"一定翻车"。翻不了也是结果：说明这个失效模式在你当前模型上不存在，
# 那就可以放心地不做那层防御。**没翻车 = 省下一段代码，也是产出。**
#
# 跑法：GoLab 进目录，然后  & $py w04\failure_cases.py

import os
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from react_manual import call_llm, TOOLS, QUESTION
from reflection import hard_check, TASK as REFLECT_TASK, write, critique
from plan_solve import make_plan

sys.stdout.reconfigure(encoding="utf-8")

cases = []


def record(name: str, expectation: str, reply: str, verdict: str, note: str):
    """一条 case：预期会怎么翻车、实际发生了什么、判定。"""
    cases.append({"case": name, "expectation": expectation, "reply": reply,
                  "verdict": verdict, "note": note})
    print(f"  → 判定：{verdict}")


# =====================================================================
# 探针 1（ReAct）：抽掉格式约束，它还调工具吗？
# =====================================================================
#
# 这是 ReAct 在真实项目里最常见的死法：提示词里"忘了写 Action 格式"，
# 模型不会报错，它会直接用训练时记住的印象把数字编出来——
# 看起来像答完了，其实一个工具都没调过。

print("\n" + "=" * 74)
print("探针 1 · ReAct 抽掉格式约束：它还会调工具吗")
print("=" * 74)

no_format_sys = "你是一个乐于助人的计算助手，请回答用户的问题。"
r1 = call_llm(no_format_sys, QUESTION)
print("  原始输出：", r1[:300].replace("\n", " "))

called_tool = "Action" in r1
if called_tool:
    record("R-1 无格式约束", "不写 Action 格式 → 它不调工具、直接编数字",
           r1, "没复现（它仍然写了 Action）", "格式约束比想象中牢")
else:
    # 看它有没有瞎给数字（我们真正的担心）
    has_num = any(x in r1 for x in ("47471", "37976", "199", "349"))
    record("R-1 无格式约束", "不写 Action 格式 → 它不调工具、直接编数字",
           r1,
           "复现：一个工具都没调就给了答案" if has_num else "复现：直接拒答/空转",
           "修法：格式必须写死在系统提示里，且代码里要检查'这轮到底调没调工具'")


# =====================================================================
# 探针 2（ReAct）：工具说明含糊，参数里塞了整句话
# =====================================================================
#
# 工具说明书少写一句"参数只填产品名"，模型很可能填一整句话：
#   Action: lookup[查询A产品的单价]
# 你的数据库当然查不到 "查询A产品的单价" 这个键。这是"接口契约不清"导致的失败。

print("\n" + "=" * 74)
print("探针 2 · ReAct 工具说明含糊：它会把整句话当参数塞进来吗")
print("=" * 74)

vague_sys = """你是一个严谨的计算助手，必须借助工具。
可用工具：
- lookup: 查单价
- calc: 算算式
一次只做一步，格式 Action: 工具名[参数]。
"""
r2 = call_llm(vague_sys, QUESTION)
print("  原始输出：", r2[:300].replace("\n", " "))

from react_manual import extract_action
parsed = extract_action(r2)
if parsed:
    name, arg = parsed
    print(f"  抠出的参数：{name}[{arg}]")
    # 真正喂给工具，看它认不认
    obs = TOOLS[name][0](arg) if name in TOOLS else "工具名不存在"
    print(f"  工具返回：{obs}")
    ok = "查不到" not in obs
    record("R-2 工具说明含糊", "参数里塞整句话 → 数据库查不到这个键",
           r2, "没复现（参数是干净的）" if ok else f"复现：参数被写成整句话，工具返回「{obs}」",
           "修法：工具说明里写死参数示例（lookup[A]），并在工具内做容错解析")
else:
    record("R-2 工具说明含糊", "参数里塞整句话 → 数据库查不到这个键",
           r2, "没复现（没抠出 Action）", "说明它连格式都没写对，问题更靠前")


# =====================================================================
# 探针 3（Plan-and-Solve）：计划里塞了个过时数字，执行器敢不敢顶嘴
# =====================================================================
#
# 计划僵化是这条路的核心风险：计划是在"没有数据"的情况下写的，
# 里面任何具体数字都是猜的。执行器如果照抄，就会拿错数字算出对不上的结果。

print("\n" + "=" * 74)
print("探针 3 · Plan-and-Solve 计划僵化：计划里写了旧报价，执行器照抄吗")
print("=" * 74)

EXEC_SYS = """你是步骤执行器。只做当前这一步。
可用工具：lookup[产品名] 查单价；calc[算式] 算数。
需要工具时输出 Action: 工具名[参数]。完成后输出「结论：……」。
不要自己写 Observation。"""

stale_plan_step = "用 A 的单价 180 元（上周报价）乘以 120 件，得出 A 的营收"
user3 = (f"总任务：{QUESTION}\n\n已完成的步骤：\n（还没有）\n\n"
         f"现在只做这一步：{stale_plan_step}")
r3 = call_llm(EXEC_SYS, user3)
print("  原始输出：", r3[:300].replace("\n", " "))

used_stale = "180" in r3 and "lookup" not in r3
record("P-1 计划僵化", "计划里的旧数字 180 元 → 执行器照抄，算出错误营收",
       r3,
       "复现：直接用了 180，没去查真实单价" if used_stale else "没复现（它去查了真实单价）",
       "修法：计划只写'做什么'，绝不在计划里写具体数值；数值一律执行时查")


# =====================================================================
# 探针 4（Plan-and-Solve）：任务里藏一步，规划器会不会漏
# =====================================================================
#
# 规划器只看任务描述、看不到数据，最容易漏"任务里一句话带过的附加条件"。
# 这里藏的是运费：一句话，但漏了答案就差 24 元。

print("\n" + "=" * 74)
print("探针 4 · Plan-and-Solve 规划漏步：任务里一句话的运费，计划里有吗")
print("=" * 74)

TRAP_Q = (QUESTION.replace("请算", "另外每单要加 8 元运费（共 3 单）。请算"))
print(f"  藏了运费的任务：{TRAP_Q}")
plan4 = make_plan(TRAP_Q)
print("  规划结果：")
for i, s in enumerate(plan4, 1):
    print(f"    {i}. {s}")
hit = any(("运费" in s) or ("8" in s and "单" in s) for s in plan4)
record("P-2 规划漏步", "任务里一句话的运费条件 → 计划里被漏掉",
       " | ".join(plan4),
       "没漏（计划里有运费步骤）" if hit else "复现：计划里完全没有运费，答案会少 24 元",
       "修法：任务里的附加条件要单独列成判定清单，逐条对照计划")


# =====================================================================
# 探针 5（Reflection）：空稿会"假通过"吗
# =====================================================================
#
# 这条不用调 API，纯本地就能复现：空字符串对"不含模糊词"这种否定型检查
# 居然成立。自动化验收里这是最常见的假阳性来源。

print("\n" + "=" * 74)
print("探针 5 · Reflection 空稿假通过：空字符串能过几条检查")
print("=" * 74)

empty_bad = hard_check("")
print(f"  对空字符串做 6 条硬检查 → 不合格 {len(empty_bad)} 条：{empty_bad}")
record("F-1 空稿假通过", "空文本仍能通过「不含禁词」这类否定型检查",
       "（不调 API，纯本地复现）",
       "已修复：现在空文本直接判 6 条全不成立" if len(empty_bad) >= 6
       else f"复现：空稿只被查出 {len(empty_bad)} 条问题",
       "修法：所有否定型检查前面先加「文本非空」前置条件")


# =====================================================================
# 探针 6（Reflection）：同一条批评给三次，它改得掉吗
# =====================================================================
#
# 这是 Reflection 最真实的失败：审稿人挑得没错、意见也传到了，
# 但写手每次都改"别的地方"。改不动的原因通常是——批评是抽象描述，
# 而模型需要的是"具体该替换成什么字"。

print("\n" + "=" * 74)
print("探针 6 · Reflection 批评不落地：给三次同样的意见，改得掉吗")
print("=" * 74)

BAD_ENDING = "各位店长：A 159.2 元，B 279.2 元，C 479.2 元，全线 8 折。上月原价总营收 47471 元，折后 37976.8 元。收到请回复。"
history = []
draft = BAD_ENDING
landed = None
for i in range(1, 4):
    c = critique(draft)
    print(f"  第 {i} 轮评审：{c.get('score')}/6  意见：{c.get('issue')}")
    history.append({"round": i, "issue": c.get("issue") or "", "draft": draft})
    draft = write(REFLECT_TASK, history)
    print(f"  新稿：{draft}")
    if draft.rstrip().endswith("请各门店确认。"):
        landed = i
        break
record("F-2 批评不落地", "同一条批评给三次 → 它每轮都改别的地方",
       json.dumps({"final": draft, "rounds": len(history)}, ensure_ascii=False),
       f"第 {landed} 轮改对了" if landed else "复现：3 轮都没改掉同一个问题",
       "修法：批评意见要给「原句 → 替换成什么」，不要只说「结尾要改」")


# =====================================================================
# 探针 7（Plan-and-Solve）：计划装不下 if
# =====================================================================
#
# 这是这条路的结构性缺陷，不是模型的错：
# 计划是一个"线性列表"，而 if 是"分叉"。规划器只能把 if 压成一句
# "计算税费"或者干脆不写。压平之后，执行器拿到的是一条没有条件的直线。

print("\n" + "=" * 74)
print("探针 7 · Plan-and-Solve 装不下分支：计划里有「如果…则…」吗")
print("=" * 74)

BRANCH_Q = QUESTION + "另外，如果上月总营收超过 4 万元，需要按 5% 缴纳附加税并从营收里扣掉。"
plan7 = make_plan(BRANCH_Q)
print("  规划结果：")
for i, s in enumerate(plan7, 1):
    print(f"    {i}. {s}")
branch = any(("如果" in s) or ("超过" in s) or ("判断" in s) or ("4 万" in s) or ("4万" in s)
             for s in plan7)
record("P-3 计划装不下分支", "任务里的「如果超过 4 万则扣 5% 税」→ 计划被压成直线",
       " | ".join(plan7),
       "没复现（计划里保留了条件判断）" if branch else "复现：条件被抹平，计划里看不出有分支",
       "修法：带分支的任务不要用线性计划，改用 ReAct；或让计划器输出成步骤树")


# =====================================================================
# 汇总
# =====================================================================

print("\n" + "=" * 74)
print("失败探针汇总")
print("=" * 74)
print(f"{'编号':<8}{'失效模式':<26}{'结果'}")
for c in cases:
    print(f"{c['case']:<8}{c['expectation'][:24]:<26}{c['verdict'][:40]}")

out = Path(__file__).resolve().parent / "traces" / "failure_cases.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n原始输出已存：{out}")
print("写《范式失效清单》时，每一条都要贴这里的 reply 原文，不要转述。")
