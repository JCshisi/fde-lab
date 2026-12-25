# -*- coding: utf-8 -*-
"""
W03 附加实验 · 消融实验：V5 里到底哪个零件真的有用
======================================================
"消融"就是从一台完整的机器上拆掉一个零件，看它还能不能跑。
拆掉后成绩掉得越多，说明那个零件越关键。

V5 这台机器由四个零件拼成：
  ① 角色 ：「你是客服主管，负责给工单定级。」
  ② 规则 ：三条判定标准 + 一句"别被嘴上说的不急骗了"
  ③ 示例 ：三个例子，其中一个是边界例
  ④ 格式 ：「只输出一行 JSON」

本脚本每次只拆一个，其余逐字不动——这就叫"控制变量"。
如果一次改两样，最后谁也说不清是谁起的作用。

（脚本直接复用 prompt_ab.py 里的 client / 测试题 / 解析函数，不重复写）
"""

import os
import sys

# 让本脚本能找到隔壁的 prompt_ab.py（不管从哪个目录启动）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 从上一个脚本借四样东西过来：
#   CASES   4 道测试题    extract  从回答里抠结论
#   client  已连好的模型  run_one  调一次模型的函数
from prompt_ab import CASES, extract, client, MODEL, run_one


# ============ 先把 V5 拆成四个可插拔的零件 ============
# 每个零件都写成独立常量，拼的时候一加就知道谁在谁不在

ROLE = "你是客服主管，负责给工单定级。\n\n"

RULES = (
    "判定规则：\n"
    "- 紧急：已经影响客户正在做的事（系统故障、无法开票、无法发货）\n"
    "- 一般：有明确时间点，但当下不受影响（如“月底前”“下周”）\n"
    "- 不急：没有时间点，也没有实际影响（如“有空再说”）\n"
    "注意：客户嘴上说“不急”“随便”，但描述里若出现正在发生的故障，仍判为紧急。\n\n"
)

SHOTS = (
    "示例：\n"
    "客户：服务器全挂了，赶紧看！\n"
    '输出：{"level": "紧急", "reason": "系统故障，业务中断"}\n\n'
    "客户：不急，月底前给我报价就行。\n"
    '输出：{"level": "一般", "reason": "有明确时间点，当下不影响"}\n\n'
    "客户：有空再说，随便什么时候。\n"
    '输出：{"level": "不急", "reason": "无时间点也无影响"}\n\n'
)

# 结尾这段是"输出契约"：规定格式、规定不许解释，最后把客户消息塞进去
TAIL = "现在判断这一条，只输出一行 JSON，不要任何解释：\n客户：{msg}\n"


def build(role=True, rules=True, shots=True):
    """按开关拼出一个 prompt。哪个开关关掉，就等于把那个零件拆了。"""
    def fn(msg):
        parts = []
        if role:
            parts.append(ROLE)
        if rules:
            parts.append(RULES)
        if shots:
            parts.append(SHOTS)
        parts.append(TAIL.format(msg=msg))
        return "".join(parts)   # 拼成一整段
    return fn


# ============ 五个对照组 ============
# A 是完整版（基准线），B~D 各拆一个零件，E 全部拆掉只留格式要求
VARIANTS = [
    ("A 完整 V5",      build(role=True,  rules=True,  shots=True),  "基准：四个零件都在"),
    ("B 拆掉角色",     build(role=False, rules=True,  shots=True),  "只少了“你是客服主管”"),
    ("C 拆掉规则",     build(role=True,  rules=False, shots=True),  "只剩角色+示例+格式"),
    ("D 拆掉示例",     build(role=True,  rules=True,  shots=False), "只剩角色+规则+格式"),
    ("E 只剩格式要求", build(role=False, rules=False, shots=False), "一个零件都没给"),
    ("F 只留示例+格式", build(role=False, rules=False, shots=True), "单独拆没事，一起拆还安全吗"),
]


def main():
    print("=" * 74)
    print("消融实验：每次只拆一个零件，看准确率掉不掉")
    print(f"模型：{MODEL}   temperature=0（差异只来自 prompt 里少了什么）")
    print("=" * 74)

    # 先自检连接，免得 20 次调用全失败还不知道为什么
    print("\n[自检] 正在测试 API 连通性 …")
    try:
        _r = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "回复两个字：通了"}],
            max_tokens=30,
            temperature=0,
        )
        print(f"[自检] 正常，模型回了：{(_r.choices[0].message.content or '').strip()[:20]}")
    except Exception as e:
        print(f"[自检] 连接失败：{type(e).__name__}: {e}")
        return

    results = []   # 存每组的总分，最后统一打印

    for name, fn, note in VARIANTS:
        print(f"\n----- {name}（{note}）-----")
        right = 0        # 判对了几题
        json_ok = 0      # 输出了几题合规 JSON
        tok_sum = 0      # 总 token

        for cid, msg, truth, kind in CASES:
            try:
                text, tin, tout, dt = run_one(fn(msg))
            except Exception as e:
                print(f"  {cid} 调用失败：{type(e).__name__}: {e}")
                continue

            got, is_json = extract(text)
            ok = (got == truth)
            right += 1 if ok else 0
            json_ok += 1 if is_json else 0
            tok_sum += tin + tout

            flag = "对" if ok else "错"
            one_line = (text or "").replace("\n", " ")[:60]
            print(f"  {cid} 真值={truth:<2} 判定={str(got):<4} {flag}  "
                  f"JSON={'是' if is_json else '否'}  [{kind}]")
            print(f"       原话：{one_line}")

        n = len(CASES)
        results.append((name, right, n, json_ok, tok_sum / n))
        print(f"  → 准确 {right}/{n} · 合规JSON {json_ok}/{n} · 平均 {tok_sum / n:.0f} token")

    # ---------- 汇总：谁掉了，掉多少 ----------
    # 注意：必须同时看「准确率」和「合规JSON」两列。
    # 只看准确率会得出误导结论——D 组准确 4/4，但合规只有 1/4，程序会崩。
    print("\n" + "=" * 78)
    print("汇总：拆掉谁之后成绩掉了（两列都要看，缺一不可）")
    print("=" * 78)
    base = results[0]            # A 组 = 基准线
    print(f"{'变体':<16}{'准确':<8}{'合规JSON':<10}{'平均token':<12}{'省token':<10}{'结论'}")
    for name, right, n, json_ok, avg_tok in results:
        if name.startswith("A"):
            verdict = "基准"
        else:
            d_acc = right - base[1]        # 准确率差几题
            d_json = json_ok - base[3]     # 合规 JSON 差几题
            if d_acc == 0 and d_json == 0:
                verdict = "两列都没掉 → 真的可以拆"
            else:
                why = []
                if d_acc != 0:
                    why.append(f"准确{d_acc:+d}题")
                if d_json != 0:
                    why.append(f"合规{d_json:+d}题")
                verdict = "、".join(why) + " → 不能拆"
        print(f"{name:<16}{f'{right}/{n}':<8}{f'{json_ok}/{n}':<10}{avg_tok:<12.0f}"
              f"{avg_tok - base[4]:<10.0f}{verdict}")

    print("\n看这张表时记住三件事：")
    print("  1. 只有 4 道题，掉 1 题就是 25% 的波动。结论只能当「倾向」，不能当「定律」。")
    print("  2. 准确率掉 0 题不代表安全：D 组准确 4/4，合规只有 1/4，下游程序照样崩。")
    print("  3. 单独拆没事 ≠ 一起拆没事。两个零件可能有交互，F 组就是来验这件事的。")
    print("=" * 74)


if __name__ == "__main__":
    main()
