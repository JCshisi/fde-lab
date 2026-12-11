# W03 · 提示工程对照实验（对应书上 3.2.1，p67–70）
#
# 同一件事，用 5 版 prompt 各做一遍，比「准不准」和「贵不贵」。
# 任务：给客户消息判定紧急程度（紧急 / 一般 / 不急）
#
# 为什么用这个任务：它有一条"骗人"的边界情况——客户嘴上说"随便什么时候"，
# 但描述里其实已经出了故障。弱 prompt 会被"随便"骗到，强 prompt 不会。
# 这种"能分出高下"的题，才看得出 prompt 加了什么真的有用。

import os
import re
import json
import time

from dotenv import load_dotenv

load_dotenv()  # 读 .env，拿模型名 / key / 地址

import httpx
from openai import OpenAI

# 为什么不用默认的 OpenAI()：它会自动读"环境变量"和"系统代理设置"。
# 如果机器上残留了一个已经关掉的代理软件（比如 127.0.0.1:12000），
# 请求就会被发去那个没人监听的端口，报 APIConnectionError: Connection error，
# 而你看代码完全看不出问题——这是最难查的一类故障。
# trust_env=False = "别读环境里的代理设置，我直连"。
http_client = httpx.Client(
    trust_env=False,
    timeout=httpx.Timeout(60.0, connect=15.0),
)

# 直接把"环境里有哪些代理变量"打出来，下次出事一眼能看到，不用再猜
_proxy_env = {k: v for k, v in os.environ.items()
              if k.lower() in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")}

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    http_client=http_client,   # 用上面那个"强制直连"的客户端
)
MODEL = os.getenv("LLM_MODEL_ID")


# ============ 4 条测试消息 ============
# C1 / C3 是"直白"的，C2 / C4 是"边界"的。
# 边界题才见真章：弱 prompt 在 C1、C3 上也能蒙对，差别全在 C2、C4。
CASES = [
    ("C1", "服务器挂了，客户全部下单失败，已经在群里骂了半小时。", "紧急", "直白"),
    ("C2", "不急，你方便的时候再看。月底前给我个报价就行。", "一般", "边界：有明确时间点"),
    ("C3", "什么时候都行，有空再说。", "不急", "直白"),
    ("C4", "随便你什么时候弄，但打印机已经冒烟了，我现在没法开票。", "紧急", "边界：嘴上说不急，实际在着火"),
]


# ============ 5 版 prompt ============
# 从"一句话"一步步加到"角色 + 规则 + 少样本 + 固定格式"，
# 每一版只比上一版多一样东西，这样多出来的 token 到底买了什么，看得清。

def v1(msg):
    """V1 零样本 · 一句话，什么要求都没有"""
    return f"判断下面这条客户消息紧急不紧急。\n\n{msg}"


def v2(msg):
    """V2 零样本 + 固定输出格式（对应书上 p68 零样本提示的思路）"""
    return (
        "判断下面这条客户消息的紧急程度。\n"
        "只能输出三个词之一：紧急、一般、不急。不要解释。\n\n"
        f"{msg}"
    )


def v3(msg):
    """V3 单样本：给一个例子，让它照着格式写（对应书上 p68 单样本提示）"""
    return (
        "判断客户消息的紧急程度。\n\n"
        "客户：服务器全挂了，赶紧看！\n"
        "程度：紧急\n\n"
        f"客户：{msg}\n"
        "程度："
    )


def v4(msg):
    """V4 少样本：三个例子，其中一个是边界（对应书上 p68 少样本提示）"""
    return (
        "判断客户消息的紧急程度。\n\n"
        "客户：服务器全挂了，赶紧看！\n"
        "程度：紧急\n\n"
        "客户：不急，月底前给我报价就行。\n"
        "程度：一般\n\n"
        "客户：有空再说，随便什么时候。\n"
        "程度：不急\n\n"
        f"客户：{msg}\n"
        "程度："
    )


def v5(msg):
    """V5 角色 + 判定规则 + 少样本 + 固定 JSON 输出"""
    return (
        "你是客服主管，负责给工单定级。\n\n"
        "判定规则：\n"
        "- 紧急：已经影响客户正在做的事（系统故障、无法开票、无法发货）\n"
        "- 一般：有明确时间点，但当下不受影响（如“月底前”“下周”）\n"
        "- 不急：没有时间点，也没有实际影响（如“有空再说”）\n"
        "注意：客户嘴上说“不急”“随便”，但描述里若出现正在发生的故障，仍判为紧急。\n\n"
        "示例：\n"
        "客户：服务器全挂了，赶紧看！\n"
        "输出：{\"level\": \"紧急\", \"reason\": \"系统故障，业务中断\"}\n\n"
        "客户：不急，月底前给我报价就行。\n"
        "输出：{\"level\": \"一般\", \"reason\": \"有明确时间点，当下不影响\"}\n\n"
        "客户：有空再说，随便什么时候。\n"
        "输出：{\"level\": \"不急\", \"reason\": \"无时间点也无影响\"}\n\n"
        f"现在判断这一条，只输出一行 JSON，不要任何解释：\n客户：{msg}\n"
    )


VERSIONS = [
    ("V1", "零样本·一句话", v1),
    ("V2", "零样本+固定格式", v2),
    ("V3", "单样本", v3),
    ("V4", "少样本(3例含边界)", v4),
    ("V5", "角色+规则+少样本+JSON", v5),
]


# ============ 从回答里把结论抠出来 ============
def extract(text):
    """返回 (判定结果, 是否输出了合规 JSON)"""
    t = (text or "").strip()

    # 先试 JSON：V5 要求输出 JSON，reason 里也可能带"紧急"二字，
    # 所以必须先解析结构化结果，不能直接全文搜关键词。
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            lv = str(d.get("level", "")).strip()
            if lv in ("紧急", "一般", "不急"):
                return lv, True
        except Exception:
            pass

    # 自由文本：先把"不紧急""不太紧急"归一成"不急"，
    # 否则"不太紧急"会被错误地判成"紧急"（包含关系踩坑）。
    norm = t.replace("不太紧急", "不急").replace("不紧急", "不急").replace("并不紧急", "不急")
    # 顺序很重要：先判"不急"，否则"不急"里没有"紧急"，但"不紧急"里会误中
    for kw in ("不急", "紧急", "一般"):
        if kw in norm:
            return kw, False
    return None, False


# ============ 跑一版 ============
def run_one(prompt, temperature=0.0):
    """调一次模型，返回 (回答文本, 输入token, 输出token, 耗时秒)"""
    t0 = time.time()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,   # 固定为 0：让 5 版之间的差异只来自 prompt 本身
        # max_tokens 给到 1200 而不是 200：deepseek-flash 这类推理模型会先"想"
        # （reasoning），想的字也算输出。给太少，它会想完就没了，正文空白——
        # 那不是 prompt 差，是我把预算卡死了，会冤枉这一版。
        max_tokens=1200,
    )
    dt = time.time() - t0
    text = resp.choices[0].message.content or ""
    u = resp.usage
    return text, u.prompt_tokens, u.completion_tokens, dt


def main():
    print("=" * 72)
    print("提示工程对照实验：同一个任务，5 版 prompt")
    print(f"模型：{MODEL}   temperature 固定 0（差异只来自 prompt）")
    print(f"环境代理变量：{_proxy_env or '无'}")
    print("连接方式：强制直连（trust_env=False，不读上面那些代理设置）")
    print("=" * 72)

    # 先自检一次连接：连不上就当场说明原因，
    # 别让你干等 29 次调用全部失败还不知道错在哪。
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
        print("\n按这个顺序查，八成是第一个：")
        print("  1. 代理：上面如果列出了 127.0.0.1:xxxx 这类变量，说明有代理软件没开，")
        print("           把那个软件打开，或者关掉终端里的代理变量再跑")
        print("  2. 网络：浏览器打开 https://api.deepseek.com 看能不能出页面")
        print("  3. 余额：登录 platform.deepseek.com 看账户余额是不是 0")
        return

    summary = []

    for tag, desc, fn in VERSIONS:
        print(f"\n----- {tag} · {desc} -----")
        right = 0
        json_ok = 0
        total_tokens = 0
        total_time = 0.0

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
            total_tokens += tin + tout
            total_time += dt

            one_line = (text or "").replace("\n", " ")[:58]
            print(f"  {cid} 真值={truth:<2} 判定={str(got):<4} {'✅' if ok else '❌'}"
                  f"  [{kind}]  in={tin} out={tout} {dt:.1f}s")
            print(f"       原话：{one_line}")

        n = len(CASES)
        summary.append((tag, desc, right, n, json_ok, total_tokens / n, total_time / n))
        print(f"  → 准确 {right}/{n} · 合规JSON {json_ok}/{n} · "
              f"平均 {total_tokens / n:.0f} token · 平均 {total_time / n:.1f}s")

    # ---------- 汇总 ----------
    print("\n" + "=" * 72)
    print("汇总：多花的 token 到底买到了什么")
    print("=" * 72)
    print(f"{'版本':<4}{'做法':<24}{'准确':<8}{'合规JSON':<10}{'平均token':<12}")
    for tag, desc, right, n, json_ok, avg_tok, _ in summary:
        print(f"{tag:<4}{desc:<24}{f'{right}/{n}':<8}{f'{json_ok}/{n}':<10}{avg_tok:<12.0f}")

    # ---------- 温度实验 ----------
    print("\n" + "=" * 72)
    print("温度实验：同一版 prompt（V5），只改温度，用最难的那条 C4")
    print("=" * 72)
    hard = [c for c in CASES if c[0] == "C4"][0]
    for temp in (0.0, 0.7, 1.2):
        outs, texts = [], []
        for _ in range(3):
            try:
                text, _, _, _ = run_one(v5(hard[1]), temperature=temp)
                got, _ = extract(text)
                outs.append(got)
                texts.append((text or "").strip())
            except Exception as e:
                outs.append(f"错误:{type(e).__name__}")
                texts.append("")
        # 判定一样不代表输出一样：措辞可能每次都不同。
        # 所以要比"原文是不是一模一样"，这才是温度真正影响的东西。
        same_text = len(set(texts)) == 1
        print(f"  T={temp:<4} 三次判定={outs}  "
              f"{'三次原文完全相同' if same_text else '三次原文各不相同'}")
        # 打印三次的长度，长度差得越多说明措辞变化越大
        print(f"        三次输出长度：{[len(t) for t in texts]} 字")

    print("\n结论提示：把上面三处数字对着看——")
    print("  1. V2 相比 V1 多了什么？准确率有没有变？token 多花了几成？")
    print("  2. V4→V5 多花的那部分 token，换来了什么？")
    print("  3. 温度从 0 往上调，输出是变准了还是变散了？")


if __name__ == "__main__":
    main()
