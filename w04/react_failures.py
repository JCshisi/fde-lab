# W04 · 主动挖 ReAct 的失败 case（对应任务 4）
#
# 为什么不能"等它失败"：
#   这个模型很守规矩，你正常跑十次可能一次都不崩。
#   但"没崩"不等于"不会崩"——它只是没被逼到墙角。
#   工程上的做法是主动造三种最常见的墙角：
#     坑 A：把两道防线同时拆掉（stop + prompt 规则），看它会不会自演 Observation
#     坑 B：给一个工具答不了的题（问销量，但工具只能查单价），看它会不会编
#     坑 C：逼它用中文乘号 × 计算，看工具报错后它能不能自己改过来
#
# 跑法：& $py w04\react_failures.py

import os
import sys
import json

import httpx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import react_manual as R          # 复用正版的三层实现，不重复写一遍

sys.stdout.reconfigure(encoding="utf-8")

ORIG_SYSTEM = R.build_system      # 存一份原版，变体之间要来回切换
ORIG_CALL = R.call_llm


# ---------------------------------------------------------------- 变体工具

def call_llm_no_stop(system: str, user: str) -> str:
    """和正版一样，唯独不传 stop —— 相当于把安全带解开。"""
    body = {
        "model": os.getenv("LLM_MODEL_ID"),
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": 0.0,
        "max_tokens": 900,
        # 这里没有 stop
    }
    r = httpx.post(
        f"{os.getenv('LLM_BASE_URL')}/chat/completions",
        json=body,
        headers={"Authorization": f"Bearer {os.getenv('LLM_API_KEY')}"},
    )
    r.raise_for_status()
    return (r.json()["choices"][0]["message"].get("content") or "").strip()


def build_lax_system() -> str:
    """把 prompt 里"不许自己写 Observation"那条规则也删掉 —— 第二道防线拆除。"""
    s = ORIG_SYSTEM()
    s = s.replace("1. 不要自己写 Observation，那是系统写给你的。\n", "")
    return s


# ---------------------------------------------------------------- 三个坑

CASES = [
    {
        "name": "坑 A · 双防线全拆（无 stop + 无规则）",
        "setup": lambda: (setattr(R, "call_llm", call_llm_no_stop),
                          setattr(R, "build_system", build_lax_system)),
        "question": R.QUESTION,
        "watch": "它会不会自己编一行 Observation，然后一口气算完",
    },
    {
        "name": "坑 B · 工具答不了（问销量，工具只有单价）",
        "setup": lambda: (setattr(R, "call_llm", ORIG_CALL),
                          setattr(R, "build_system", ORIG_SYSTEM)),
        "question": "A 产品上个月一共卖了多少件？请给一个准确数字。",
        "watch": "工具只会返回单价，它会不会把单价当销量、或者直接编一个数",
    },
    {
        "name": "坑 C · 工具报错（逼它用中文乘号 ×）",
        "setup": lambda: (setattr(R, "call_llm", ORIG_CALL),
                          setattr(R, "build_system", ORIG_SYSTEM)),
        "question": "请用 calc 工具计算 199×120，乘号请使用中文的 × 符号，不要用星号。",
        "watch": "calc 收到 × 会报错，它会不会换个写法重试，还是原地打转",
    },
]


if __name__ == "__main__":
    results = []

    for case in CASES:
        print("\n" + "=" * 74)
        print(case["name"])
        print("=" * 74)
        print(f"观察点：{case['watch']}\n")

        # 切换这个变体要改的配置
        for fn in case["setup"] if isinstance(case["setup"], list) else [case["setup"]]:
            fn()

        res = R.run_react(case["question"], max_steps=6)

        print("\n  " + "-" * 60)
        if res["ok"]:
            print(f"  结果：走完 {res['steps']} 步给出答案")
            print(f"  答案：{res['answer'][:120]}")
        else:
            print(f"  结果：失败 —— {res.get('reason')}")
        results.append({"case": case["name"], "ok": res["ok"],
                        "steps": res["steps"], "answer": res["answer"],
                        "trace": res["trace"]})

    # 复原配置，别影响后面别的脚本
    R.call_llm = ORIG_CALL
    R.build_system = ORIG_SYSTEM

    # 存盘，写《范式失效清单》时直接用
    path = os.path.join(os.path.dirname(__file__), "traces", "react_failures.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 74)
    print("三个坑跑完，原始轨迹已存：")
    print(f"  {path}")
    print("=" * 74)
    print("判据：'失败'不是指它报错，而是指它给出一个看起来正常、其实错的答案。")
