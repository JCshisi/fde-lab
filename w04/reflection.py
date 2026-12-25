# W04 · 手写 Reflection（做完 → 自己挑错 → 改 → 再看）
#
# 这是什么，一句话：
#   让模型交完作业后，换个身份当"审稿人"给自己挑错，然后照着意见改一遍。
#
# 和 ReAct / Plan-and-Solve 的根本区别：
#   ReAct 是"边做边看外面"（调工具、看真实结果）。
#   Reflection 是"做完回头看自己"（不调新工具，只审视已经写出来的东西）。
#
# 打个比方：
#   ReAct 像边查账边算，错了当场改。
#   Reflection 像交稿前自己通读一遍，红笔批注，再改一版交上去。
#
# 这条路能成立的前提是：审稿人比写手更会挑错，但**不一定会写**。
#   所以必须分工——一个写、一个挑，别让同一个身份干两件事。
#
# 它最大的坑不是"挑不出错"，是"挑个没完"：
#   不设终止条件，它会一直说"还可以更好"，永远交不了稿。
#   所以本文件的核心不是生成，是**什么时候停**。
#
# 跑法：GoLab 进目录，然后  & $py w04\reflection.py

import os
import re
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# 提问函数复用 ReAct 那份，保证三种范式比的是同一台模型、同一个温度
from react_manual import call_llm

sys.stdout.reconfigure(encoding="utf-8")


CALL_COUNT = 0


def ask_checked(system: str, user: str, tries: int = 3, label: str = "模型") -> str:
    """问模型，拿不到非空回复就重试——这就是今晚踩到的那个坑。

    实测：同一个接口连回三次空字符串，HTTP 200、没有异常、没有报错。
    代码如果直接用它，后果是静默的：写手交了个空稿，评审给 0 分，
    然后"反思"半天，最后交给你的是一张白纸，而全程没有任何红色报错。

    这类失败必须自己挡：**空字符串是最危险的错误，因为它长得像正常返回值。**

    label：这次调用是谁（写手 / 审稿人）。每次调用把模型回复原文框出来，
    让你能一眼分清"这句话是模型写的"，以及数清一共调了几次模型。
    """
    global CALL_COUNT
    for i in range(1, tries + 1):
        CALL_COUNT += 1
        txt = call_llm(system, user)
        if txt.strip():
            if i > 1:
                print(f"      [第 {i} 次才拿到非空回复，前 {i - 1} 次是空字符串]")
            print(f"      ┌─ [模型调用 #{CALL_COUNT} · {label}] 模型回复原文 ↓")
            for line in txt.strip().splitlines():
                print("      │ " + line)
            print("      └─ [模型回复结束]")
            return txt
        print(f"      [第 {i} 次（{label}）返回空字符串 → 重试]")
    return ""


# =====================================================================
# 第 0 层：任务 + 真值（用来做"独立核对"）
# =====================================================================
#
# 为什么要真值：评审员是模型，它说"满分"不算数。
# 我在下面另写了一段普通 Python 检查（hard_check），它才是裁判。
# 两个分数对不上，就是 Reflection 最典型的失败：**评审员放水**。

PRICE = {"A": 199, "B": 349, "C": 599}
SALES = {"A": 120, "B": 47, "C": 12}
TOTAL = sum(PRICE[k] * SALES[k] for k in PRICE)   # 47471
DISCOUNTED = round(TOTAL * 0.8, 1)                # 37976.8

TASK = (
    "写一份调价通知，发给各门店。已知三个产品的单价和上月销量："
    "A 单价 199 元、销量 120 件；B 单价 349 元、销量 47 件；C 单价 599 元、销量 12 件。"
    "通知里必须包含：上月的原价总营收、全线打 8 折之后的总营收，"
    "以及 A、B、C 各自折后的新单价（这是门店最需要的信息）。"
)

# 6 条硬要求（评审判定和代码检查都按这 6 条来，不许各说各话）
RULES = [
    "字数不超过 140 字（不算空格）",
    "不许出现模糊词：大约、大概、左右、约",
    "必须以「请各门店确认。」结尾",
    "必须写出原价总营收 47471",
    "必须写出折后总营收 37976.8（不许写成 3.8 万这种约数）",
    "必须写出三个折后单价：A 159.2、B 279.2、C 479.2（保留一位小数）",
]


def hard_check(text: str) -> list:
    """机器裁判：纯 Python 逐条查，不听模型解释。返回不合格项列表。"""
    # 空文本会"假通过"否定型检查——"不含模糊词"对一个空字符串居然成立。
    # 这叫空集上的真命题，是自动化检查里最常见的假阳性来源，先一票否决。
    if not text.strip():
        return ["①–⑥ 全文为空，六条全部不成立"]
    bad = []
    n = len(re.sub(r"\s", "", text))
    if n > 140:
        bad.append(f"① 字数 {n} > 140")
    for w in ("大约", "大概", "左右", "约"):
        if w in text:
            bad.append(f"② 出现模糊词「{w}」")
            break
    if not text.rstrip().endswith("请各门店确认。"):
        bad.append("③ 结尾不是「请各门店确认。」")
    # 数字比对前先去掉千分位逗号：模型写 47,471 和 47471 是同一个数。
    # 不处理就会把正确稿件判成"没写出 47471"——校验器自己制造假阴性。
    plain = re.sub(r"(?<=\d),(?=\d)", "", text)
    if str(TOTAL) not in plain:
        bad.append(f"④ 没写出原价总营收 {TOTAL}")
    if str(DISCOUNTED) not in plain:
        bad.append(f"⑤ 没写出折后总营收 {DISCOUNTED}")
    missing = [f"{k} {round(v * 0.8, 1)}" for k, v in PRICE.items()
               if str(round(v * 0.8, 1)) not in plain]
    if missing:
        bad.append(f"⑥ 缺折后单价：{('、'.join(missing))}")
    return bad


# =====================================================================
# 第 1 层：写手（Generator）—— 只负责写，不管对错
# =====================================================================

WRITER_SYS = """你是门店运营。根据给的数据写一段调价通知，直接输出通知正文，不要解释、不要标题、不要 markdown。
语气简洁，像真的发在工作群里的那种。硬性上限 140 字（不算空格），为保险尽量写到 120 字以内；宁短勿长，不要写括号里的明细计算过程。"""


def write(task: str, history: list) -> str:
    """写初稿，或根据上一轮的批评意见重写。history 就是记忆。"""
    user = f"任务：{task}\n\n"
    if history:
        user += "上一版被指出的问题，这版必须全部改掉（字数不达标就删细节，不要加括号明细）：\n"
        for h in history:
            user += f"- 第 {h['round']} 轮：{h['issue']}\n"
        user += f"\n上一版原文（供参考，不要照抄）：\n{history[-1]['draft']}\n"
    return ask_checked(WRITER_SYS, user, label="写手").strip()


# =====================================================================
# 第 2 层：审稿人（Critic）—— 只负责挑错，不许重写
# =====================================================================
#
# 关键设计：让它输出**结构化的逐条判定**，而不是"挺好的 8 分"。
# 一句"8 分"没有任何可执行信息，写手拿到也不知道改哪儿。

CRITIC_SYS = """你是严格的审稿人。逐条检查下面 6 条硬要求，只判定，不许重写。
6 条要求：
1. 字数不超过 140 字（不算空格）
2. 不许出现模糊词：大约、大概、左右、约
3. 必须以「请各门店确认。」结尾
4. 必须写出原价总营收 47471
5. 必须写出折后总营收 37976.8
6. 必须写出三个折后单价：A 159.2、B 279.2、C 479.2

只输出一个 JSON 对象，不要 markdown 代码块，不要任何前言后语：
{"pass": [通过的要求编号], "fail": [没通过的要求编号], "score": 通过条数, "issue": "最该先改的那一条，一句话"}
score 是 0 到 6 的整数。"""


def critique(draft: str) -> dict:
    """让模型打分。注意它可能放水、也可能格式崩——所以调用方还要用 hard_check 复核。

    这里有一次重试：模型偶尔会回一句"这份稿子很好，6 条全过"而不是 JSON。
    重试时把话说得更死一点。还是不行就返回 score=None，让上层按"评审失效"处理，
    绝不能默认当成满分——那是最危险的静默失败。
    """
    for attempt in (1, 2):
        sys_hint = CRITIC_SYS if attempt == 1 else CRITIC_SYS + "\n再强调一次：只输出 JSON，第一个字符是 {，最后一个字符是 }。"
        raw = ask_checked(sys_hint, f"待审稿件：\n{draft}", label="审稿人")

        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            try:
                d = json.loads(m.group(0))
            except json.JSONDecodeError:
                d = None
            if d is not None:
                try:
                    d["score"] = int(d.get("score"))
                except (TypeError, ValueError):
                    d["score"] = None
                if d["score"] is not None:
                    return d

        print(f"      [评审第 {attempt} 次没给出可解析的 JSON，原始输出：{raw[:80]!r}]")

    return {"score": None, "issue": "评审两次都没给出合法 JSON", "raw": raw}


# =====================================================================
# 第 3 层：循环 + 记忆 + 终止条件（Reflection 的心脏）
# =====================================================================
#
# 记忆不是"留着好看"的：没有它，第 2 轮它会犯第 1 轮同样的错，
# 你会看到同一个问题被批评三次、改三次、还是没改。
#
# 终止条件有三条，缺一条就会翻车：
#   a. 满分 → 停（最优）
#   b. 到轮数上限 → 停（兜底，防止无限自我批评）
#   c. 连续两轮分数不涨 → 停（防"原地打转"，这条最容易被忘）

MAX_ROUNDS = 3
TARGET = 6          # 6 条全过才算满分


def run_reflection(task: str) -> dict:
    print("\n" + "=" * 74)
    print("Reflection · 写 → 自审 → 改（记忆逐轮累积）")
    print("=" * 74)

    memory = []      # 每轮：{round, draft, self_score, real_issues, issue}
    log = []         # 给最后那张对照表用
    best = None
    stall = 0        # 连续几轮分数没涨

    draft = write(task, memory)
    print(f"\n  ── 初稿（没经过任何自审；如果不用 Reflection，交的就是这版）──\n  {draft}")
    first_score = TARGET - len(hard_check(draft))
    print(f"  [初稿代码实查：{first_score}/{TARGET}]")

    for rnd in range(1, MAX_ROUNDS + 1):
        print(f"\n  ── 第 {rnd} 轮评审 ──────────────────────────")

        # ① 模型当审稿人：说它自己过几条
        c = critique(draft)
        self_score = c.get("score")
        print(f"  评审员自评：{self_score}/{TARGET}    最该先改：{c.get('issue')}")

        # ② 代码当裁判：不听话、不给情面
        issues = hard_check(draft)
        real_score = TARGET - len(issues)
        print(f"  代码实查：  {real_score}/{TARGET}    {('；'.join(issues) if issues else '全过')}")

        # ③ 打分对不上 → 就是"评审员放水"，这是要记录的失败
        if self_score is not None and self_score != real_score:
            print(f"  ⚠ 两个分数不一致，差 {abs(self_score - real_score)} 条 —— 评审员放水/误判")

        log.append({"round": rnd, "self": self_score, "real": real_score,
                    "issues": issues, "draft": draft})

        # 记进记忆：下一轮写手会看到"被指出过什么"
        memory.append({"round": rnd, "issue": c.get("issue") or "；".join(issues) or "无",
                       "draft": draft})

        # 用代码的分数当真实进度（模型自评只能参考）
        if best is None or real_score > best:
            best = real_score
            stall = 0
        else:
            stall += 1

        # 终止条件 a：全过
        if real_score >= TARGET:
            print(f"  ✅ {TARGET} 条全过，第 {rnd} 轮收工")
            break
        # 终止条件 b：轮数用尽
        if rnd == MAX_ROUNDS:
            print(f"  ⏹ 已达 {MAX_ROUNDS} 轮上限，强制收工（这块要人工看一眼）")
            break
        # 终止条件 c：连续两轮没进步
        if stall >= 2:
            print(f"  ⏹ 连续 {stall} 轮分数没涨，判定原地打转，提前收工")
            break

        # ④ 带着全部批评意见重写
        print(f"  ↻ 交给写手重写 …")
        draft = write(task, memory)
        print(f"  新稿：{draft}")

    return {"task": task, "final": draft, "log": log, "best": best,
            "truth": {"total": TOTAL, "discounted": DISCOUNTED}}


if __name__ == "__main__":
    print("=" * 74)
    print("手写 Reflection · 靠自我评审改进")
    print("=" * 74)
    print(f"任务：{TASK}")
    print(f"真值（我自己算的，不是模型说的）：原价 {TOTAL} 元，8 折 {DISCOUNTED} 元")

    result = run_reflection(TASK)

    print("\n" + "=" * 74)
    print("汇总：评审员说的 vs 代码实查的")
    print("=" * 74)
    print(f"{'轮次':<6}{'评审员自评':<12}{'代码实查':<10}{'不合格项'}")
    for row in result["log"]:
        s = row["self"] if row["self"] is not None else "?"
        print(f"{row['round']:<6}{f'{s}/{TARGET}':<12}{f'{row['real']}/{TARGET}':<10}"
              f"{('；'.join(row['issues']) if row['issues'] else '全过')}")

    print("\n最终稿：")
    print(result["final"])
    print(f"\n最终成绩：{result['best']}/{TARGET}")

    out = Path(__file__).resolve().parent / "traces" / "reflection_run.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n轨迹已存：{out}")

    print("\n看这三件事：")
    print("  1. 评审员自评和代码实查对得上吗？对不上就是放水，这一版交付就是赌运气。")
    print("  2. 第 2 轮的稿子，是改掉了分配的任务，还是改掉了别处？")
    print("  3. 如果它轮数用尽还没全过，说明这个任务超出了它的能力上限——加轮数没用。")
