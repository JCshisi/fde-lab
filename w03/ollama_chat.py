# W03 补做 · Ollama 本地模型：交互式聊天小客户端
#
# 这个脚本让你亲手感受三件"看文章看不出来"的事：
#   1. 本地模型是怎么一个字一个字往外蹦的（流式输出 / stream）
#   2. "多轮对话"的真相：每问一句，之前的所有对话都要重新发一遍给模型
#      —— 所以聊得越久，首字延迟越高、越占内存
#   3. 本地模型的速度账：等第一个字要多久（首字延迟）、每秒吐几个字（token/秒）
#
# 跑法（PowerShell，在 fde-lab 目录下）：
#   & $py w03\ollama_chat.py
#
# 前提：Ollama 服务在跑（装好的 Ollama 一般会开机自启；没起就在终端里跑一下 `ollama serve`）
#
# 小实验（改一处看差异）：
#   把下面 TEMPERATURE 从 0.7 改成 0.0 → 同一个问题问两遍，答案应该完全一样；
#   改回 0.7 → 同样问两遍，答案可能不一样。这就是"温度"的作用。

import sys
import time

import requests
from openai import OpenAI

# Windows 终端默认用 GBK 编码，直接打印中文/符号会报错，强制切成 UTF-8
sys.stdout.reconfigure(encoding="utf-8")

OLLAMA_URL = "http://127.0.0.1:11434"     # Ollama 服务根地址（管理模型用）
OPENAI_BASE = f"{OLLAMA_URL}/v1"          # OpenAI 兼容接口挂在 /v1 下面
MODEL = "qwen2.5:1.5b"                    # 本地模型名，必须和 ollama list 里的一致
TEMPERATURE = 0.7                         # 温度：0 = 每次挑最可能的词（最稳），越高越随机
KEEP_TURNS = 6                            # 最多记住最近几轮对话（超过就丢最老的）
SYSTEM_PROMPT = "你是一个简洁的中文助手，回答尽量短。"


def check_ready():
    """启动前自检：服务在不在？模型下载了没？缺哪样就直说怎么补。"""
    try:
        version = requests.get(f"{OLLAMA_URL}/api/version", timeout=3).json()["version"]
    except Exception:
        print("❌ 连不上 Ollama 服务（127.0.0.1:11434）。")
        print("   在一个新的 PowerShell 窗口里运行：ollama serve")
        print("   （等它显示 'Listening on 127.0.0.1:11434' 后再来跑本脚本）")
        sys.exit(1)

    models = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5).json().get("models", [])
    names = [m["name"] for m in models]
    if MODEL not in names:
        print(f"❌ 本地还没有模型 {MODEL}。先运行：ollama pull {MODEL}")
        print(f"   当前已有的模型：{names or '（空）'}")
        sys.exit(1)

    return version, names


def main():
    version, names = check_ready()

    # 这个 client 的用法和调云端时一模一样，区别只在 base_url 指到了本机
    client = OpenAI(base_url=OPENAI_BASE, api_key="ollama")

    # 历史对话列表：system 是"给模型的人设"，之后一问一答往里追加
    history = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("=" * 64)
    print(f"  本地对话 · {MODEL} · 服务 v{version} · 温度 {TEMPERATURE}")
    print(f"  本地已装模型：{', '.join(names)}")
    print("-" * 64)
    print("  直接打字回车 → 发给本地模型")
    print("  /new  清空对话重新开始      /exit 退出")
    print("=" * 64)

    while True:
        try:
            question = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question in ("/exit", "/quit", "exit"):
            break
        if question == "/new":
            history = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("（已清空对话）")
            continue

        # 把这个问题追加进历史，然后把整段历史一次性发给模型
        history.append({"role": "user", "content": question})

        # 历史太长就把最老的一问一答丢掉：只留 system + 最近 KEEP_TURNS 轮
        # （一轮 = 一条 user + 一条 assistant，共 2 条）
        keep = 1 + KEEP_TURNS * 2
        if len(history) > keep:
            history = [history[0]] + history[-(keep - 1):]

        t0 = time.time()                       # 开始掐表
        stream = client.chat.completions.create(
            model=MODEL,
            messages=history,
            temperature=TEMPERATURE,
            stream=True,                       # 流式：不等整段话说完，来一个字打印一个字
        )

        print("模型> ", end="", flush=True)
        first_at = None                        # 第一个字到达的时刻
        pieces = []                            # 收集所有字，最后拼成完整回答
        n_chunks = 0                           # 收到多少段（约等于生成多少 token）

        for chunk in stream:
            if not chunk.choices:              # 有些收尾包不带内容，跳过
                continue
            piece = chunk.choices[0].delta.content or ""
            if not piece:
                continue
            if first_at is None:
                first_at = time.time() - t0    # 首字延迟：等多久才看到第一个字
            n_chunks += 1
            pieces.append(piece)
            print(piece, end="", flush=True)

        total = time.time() - t0
        answer = "".join(pieces)

        # 把模型的回答也存回历史，下一轮它才"记得"自己说过什么
        history.append({"role": "assistant", "content": answer})

        turns = (len(history) - 1) // 2
        speed = n_chunks / max(total, 0.001)
        print()
        print(f"  [首字 {first_at:.1f}s · 共 {total:.1f}s · 约 {n_chunks} token · "
              f"{speed:.1f} token/秒 · 本轮带了 {turns} 轮历史]")

    print("再见。")


if __name__ == "__main__":
    main()
