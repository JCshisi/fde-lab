# W03 补做 · 本地模型部署实验（教材 3.2.3 节 + 第 3 章习题第 4 题）
#
# 为什么值得做：
#   前面所有实验都跑云端大模型，它能力太强，把很多差异"盖住"了。
#   换成 0.5B 的小模型后，三件原本看不清的事会变得一清二楚：
#     1) 温度到底改了什么（大模型上几乎看不出抖动）
#     2) Chain-of-Thought 是不是万能良药（小模型上经常反而更差）
#     3) 本地和云端的真实速度差（只能自己掐表）
#
# 和教材的差异，先说清楚：
#   教材写的是 Qwen3-0.6B，但官方只开源了它的 base 版（预训练版，不做指令对齐）。
#   base 版不会听"只回两个字"这种话，拿它做指令实验得到的是噪声。
#   所以这里换成 Qwen2.5-0.5B-Instruct：同级别最小的、带指令对齐的模型。
#   这个"base 还是 instruct"的坑，本身就是本地部署第一个要过的关。
#
# 跑法：& $py w03\local_llm.py

import os
import re
import sys
import time
import ctypes
from pathlib import Path

# 离线模式：本地已经有模型文件了，不要让 transformers 去连 HuggingFace（会卡几十秒然后失败）
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")   # 少打无用的提示
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import httpx
from dotenv import load_dotenv

# Windows 控制台默认 GBK，遇到中文/特殊符号会抛 UnicodeEncodeError，强制改 UTF-8
sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()  # 读 .env，拿云端的模型名 / key / 地址

# ---------------------------------------------------------------- 路径与配置

BASE = Path(__file__).resolve().parent.parent          # 定位到 fde-lab 目录
MODEL_DIR = BASE / "models" / "Qwen2.5-0.5B-Instruct"  # 本地模型所在文件夹

MAX_NEW = 40          # 默认最多生成多少新 token
NUM_THREADS = 4       # 用几个 CPU 线程；这台机器 4 核 8 线程，留一半给系统

# 云端客户端：trust_env=False = 不读系统代理设置，直连。
# 这台机器上曾经残留过一个已关闭的代理（127.0.0.1:12000），不关这个开关会报 APIConnectionError。
http = httpx.Client(trust_env=False, timeout=httpx.Timeout(300.0, connect=10.0))


# ---------------------------------------------------------------- 内存探针

def avail_gb() -> float:
    """读当前可用物理内存（GB）。小机器上这一步很关键——它决定模型能不能装下。"""
    class M(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = M()
    m.dwLength = ctypes.sizeof(M)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2 ** 30


# ---------------------------------------------------------------- 本地模型

_tok = None      # 分词器：把文字切成 token
_model = None    # 模型本体


def load_local():
    """把模型读进内存。这一步最慢，所以只做一次，后面反复复用。"""
    global _tok, _model
    if _model is not None:
        return

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    torch.set_num_threads(NUM_THREADS)   # 限制线程数，避免把整台机器占死

    print(f"  正在加载 {MODEL_DIR.name} …（首次加载要读 900MB 文件，约 10–30 秒）")
    before = avail_gb()

    # 分词器：负责把"你好"变成 [108386] 这种数字
    _tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    # dtype=bfloat16：用 16 位存权重，内存减半（942MB 而不是 1.9GB）。
    # 注：旧版 transformers 里这个参数叫 torch_dtype，5.x 改名为 dtype。
    # low_cpu_mem_usage=True：一边读文件一边填进模型，不先整个读进内存（省一个峰值）。
    _model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    _model.eval()   # 推理模式：关掉 dropout 之类的训练专用行为

    print(f"  加载完成。可用内存 {before:.2f} GB → {avail_gb():.2f} GB "
          f"(模型吃掉约 {before - avail_gb():.2f} GB)")


def ask_local(prompt: str, temperature: float = 0.0, max_new_tokens: int = MAX_NEW) -> dict:
    """让本地模型回答一句，返回文本 + 耗时 + token 数。"""
    import torch

    # apply_chat_template：把"用户说的话"包成模型训练时见过的格式。
    # 不包这一层，instruct 模型会不知道谁是 AI、该不该接话。
    text = _tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,   # 在末尾加上"该你说了"的标记
    )
    inputs = _tok(text, return_tensors="pt")   # 转成 PyTorch 张量

    # 温度 = 0 时用贪心解码（每步都选概率最高的词），等于"最保守"；
    # 温度 > 0 时开采样，越高越敢选冷门词。
    kw = {"do_sample": False} if temperature <= 0 else {
        "do_sample": True, "temperature": temperature, "top_p": 0.95,
    }

    t0 = time.time()
    with torch.no_grad():        # 关掉梯度记录：我们只推理，不训练，能省一大半内存
        out = _model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=_tok.eos_token_id,   # 防止模型没有 eos 时报 warning
            **kw,
        )
    sec = time.time() - t0

    prompt_len = inputs["input_ids"].shape[1]           # 输入有几个 token
    new_ids = out[0][prompt_len:]                       # 只取新生成的那部分
    answer = _tok.decode(new_ids, skip_special_tokens=True).strip()

    return {"text": answer, "sec": sec, "eval_count": int(new_ids.shape[0])}


# ---------------------------------------------------------------- 云端对照

def ask_cloud(prompt: str, temperature: float = 0.0, max_tokens: int = 120) -> dict:
    """同一句话问云端，当对照组。用原始 HTTP，不引 SDK，少一层黑箱。"""
    body = {
        "model": os.getenv("LLM_MODEL_ID"),
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Authorization": f"Bearer {os.getenv('LLM_API_KEY')}"}
    t0 = time.time()
    r = http.post(f"{os.getenv('LLM_BASE_URL')}/chat/completions", json=body, headers=headers)
    r.raise_for_status()
    d = r.json()
    return {
        "text": (d["choices"][0]["message"].get("content") or "").strip(),
        "sec": time.time() - t0,
        "eval_count": d.get("usage", {}).get("completion_tokens", 0),
    }


# ---------------------------------------------------------------- 判分小工具

def pick_level(text: str):
    """抽出'紧急/一般/不急'。顺序讲究：先找'不急'，否则'不紧急'会被当成'紧急'。"""
    for kw in ("不急", "一般", "紧急"):
        if kw in text:
            return kw
    return None


def pick_numbers(text: str):
    """抓出文本里的所有整数，用来判算术题对不对。"""
    return [int(x) for x in re.findall(r"-?\d+", text)]


# ================================================================ 实验 1：温度

TEMP_PROMPT = (
    "客户留言：服务器全挂了，客户全部下单失败。\n"
    "判断紧急程度，只能从 紧急/一般/不急 里选一个，不要解释。"
)


def exp_temperature():
    print("\n" + "=" * 78)
    print("实验 1 · 温度到底改了什么（同一句话，每档温度跑 2 次）")
    print("=" * 78)
    print(f"{'温度':<7}{'来源':<7}{'两次判定':<20}{'两次字数':<14}{'一致':<7}{'平均秒'}")
    print("-" * 78)

    for temp in (0.0, 0.7, 1.2):
        for label, fn, kw in (("本地", ask_local, {"max_new_tokens": 16}),
                              ("云端", ask_cloud, {"max_tokens": 60})):
            levels, lens, secs = [], [], []
            for _ in range(2):
                r = fn(TEMP_PROMPT, temperature=temp, **kw)
                levels.append(pick_level(r["text"]) or "?")
                lens.append(len(r["text"]))
                secs.append(r["sec"])
            print(f"{temp:<7}{label:<7}{str(levels):<20}{str(lens):<14}"
                  f"{'是' if len(set(levels)) == 1 else '否':<7}{sum(secs)/2:.1f}")

    print("  读法：'一致'=是 表示两次判定完全相同；=否 表示温度把答案吹歪了。")


# ================================================================ 实验 2：CoT

# 两道多步算术题，答案分别是 15 和 6。
COT_CASES = [
    ("仓库有 3 箱货，每箱 12 件。先发出 25 件，客户又退回 4 件。现在还有多少件？", 15),
    ("一个班 40 人，其中 60% 是女生；女生里有 1/4 戴眼镜。戴眼镜的女生有几人？", 6),
]
COT_DIRECT = "只输出最终数字，不要写过程，不要解释。\n问题：{q}"
COT_STEP = "一步步想：先写算式，再给答案，最后单独一行写'答案：数字'。\n问题：{q}"


def exp_cot():
    print("\n" + "=" * 78)
    print("实验 2 · Chain-of-Thought 在小模型上是帮手还是拖累")
    print("=" * 78)
    print(f"{'来源':<7}{'问法':<10}{'题':<4}{'真值':<6}{'答对':<6}{'秒':<7}{'输出摘要'}")
    print("-" * 78)

    for label, fn, kw in (("本地", ask_local, {"max_new_tokens": 200}),
                          ("云端", ask_cloud, {"max_tokens": 800})):
        for mode, tpl in (("直接答", COT_DIRECT), ("一步步想", COT_STEP)):
            for idx, (q, truth) in enumerate(COT_CASES, 1):
                r = fn(tpl.format(q=q), temperature=0.0, **kw)
                # 只在最后 30 字里找数字，避免把题干里的 3、12、25 误当答案
                nums = pick_numbers(r["text"][-30:])
                ok = truth in nums
                # 截断检测：生成量顶到上限，说明话没说完，判"错"其实是冤枉它
                limit = kw.get("max_new_tokens") or kw.get("max_tokens")
                cut = "⚠截断" if r["eval_count"] >= limit else ""
                brief = r["text"][:26].replace("\n", " ")
                print(f"{label:<7}{mode:<10}{idx:<4}{truth:<6}"
                      f"{'对' if ok else '错':<6}{r['sec']:<7.1f}{brief}{cut}")

    print("  读法：若'一步步想'反而不如'直接答'，说明 CoT 不是万能药——")
    print("       它要求每一步都算对，小模型每步都会引入误差，误差会累积。")


# ================================================================ 实验 3：速度

SPEED_PROMPT = "用一句话解释什么是 KV Cache。"


def exp_speed():
    print("\n" + "=" * 78)
    print("实验 3 · 本地和云端的速度差（同一句话各跑 2 次）")
    print("=" * 78)
    print(f"{'来源':<7}{'平均耗时':<11}{'平均token':<11}{'token/秒':<11}{'相对倍数'}")
    print("-" * 78)

    base = None
    # 上限都要给足：如果生成量顶到上限，速度对比就变成"谁先被砍断"，没有意义
    for label, fn, kw in (("云端", ask_cloud, {"max_tokens": 300}),
                          ("本地", ask_local, {"max_new_tokens": 120})):
        secs, toks = [], []
        for _ in range(2):
            r = fn(SPEED_PROMPT, **kw)
            secs.append(r["sec"])
            toks.append(r["eval_count"])
        avg_s, avg_t = sum(secs) / 2, sum(toks) / 2
        if base is None:
            base = avg_s
        rate = avg_t / max(avg_s, 0.01)
        print(f"{label:<7}{avg_s:<11.1f}{avg_t:<11.1f}{rate:<11.1f}{avg_s / base:.1f}×")


# ================================================================ 主流程

if __name__ == "__main__":
    print("=" * 78)
    print("实验 0 · 环境自检")
    print("=" * 78)

    if not MODEL_DIR.exists():
        print(f"  [失败] 找不到模型目录 {MODEL_DIR}")
        print("         需要先下载：config.json / tokenizer.json / model.safetensors 等")
        sys.exit(1)

    weight = MODEL_DIR / "model.safetensors"
    print(f"  模型目录：{MODEL_DIR}")
    print(f"  权重文件：{weight.stat().st_size / 1024 / 1024:.0f} MB")
    print(f"  加载前可用内存：{avail_gb():.2f} GB")

    load_local()
    print(f"  加载后可用内存：{avail_gb():.2f} GB")

    t0 = time.time()
    r = ask_local("只回两个字：通了", max_new_tokens=12)
    print(f"  首答 {time.time() - t0:.1f}s，模型回了：{r['text'][:40]!r}")
    print(f"  生成速度：{r['eval_count'] / max(r['sec'], 0.01):.1f} token/秒")
    print("  注意：这个速度就是这台机器跑本地模型的上限，后面所有耗时都由它决定。")

    exp_temperature()
    exp_cot()
    exp_speed()

    print("\n" + "=" * 78)
    print("三组数据拿到手，自己回答三个问题（答案写进 notes/w03-本地部署.md）")
    print("=" * 78)
    print("  1. 温度从 0 调到 1.2，本地和云端谁的判定更晃？晃的是'结论'还是'措辞'？")
    print("  2. '一步步想'在本地模型上让准确率变好还是变差了？为什么？")
    print("  3. 本地慢几倍？这笔时间账，什么场景下值得付？")
