# W04 补充 · 用 transformers 直接跑千问（本地对话）
#
# 这个脚本干的事，等价于 Ollama 的 `ollama run qwen2.5:0.5b`：
#   加载模型 → 你说一句 → 它回一句 → 再说下一句。
#
# 为什么要自己写这一版：
#   上一周的 local_llm.py 是用来做实验的（固定问题、统计耗时）。
#   这个 chat_local.py 是用来"真的用"的：可以连续问，还会把历史带上，
#   所以它能记住你上一句说了什么（而 local_llm.py 每次都从零开始）。
#
# 跑法：GoLab 进目录，然后  & $py w04\chat_local.py

import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer

sys.stdout.reconfigure(encoding="utf-8")

# 本地模型路径（就是上一周下好的那个 942MB 的文件夹）
MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "Qwen2.5-0.5B-Instruct"

MAX_NEW = 200        # 每次最多生成多少个 token（约 200 个汉字）
HISTORY_TOKENS = 1200  # 历史对话最多留多少 token。超了就把最早的话丢掉

# =====================================================================
# 第一步：加载模型（只做一次，后面反复用）
# =====================================================================
print("正在加载模型，约 10 秒 …")

# 分词器：负责"文字 ↔ 数字"的互转。模型只认数字，不认汉字。
tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))

# 模型本体。三个参数各有作用：
#   dtype=torch.bfloat16  → 每个参数用 16 位存（不是 32 位），内存直接减半
#   low_cpu_mem_usage=True → 一边读文件一边往里填，不先整个读进内存
#   注意：模型文件在哪、叫什么，全靠这个路径；模型不会自己去网上找
model = AutoModelForCausalLM.from_pretrained(
    str(MODEL_DIR),
    dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)
model.eval()          # 推理模式：关掉训练用的随机行为
torch.set_num_threads(4)   # 只用 4 个线程，留一半 CPU 给系统，否则整机会卡

print("加载完成。输入问题回车；/clear 清空历史；/exit 退出。\n")


# =====================================================================
# 第二步：一个"问一句"的函数
# =====================================================================

def ask(question: str, history: list) -> str:
    """把历史 + 这次的问题一起喂进去，返回模型的回答。"""
    # messages 是一个列表，每条是 {"role": 谁说的, "content": 说了什么}
    # role 只有三种：system（设定人设）、user（你）、assistant（模型自己）
    # 把历史带上，模型才能"记得"前面聊过什么——大模型自己没有记忆，
    # 所谓记忆，就是每次把之前的对话重新贴给它看一遍。
    messages = history + [{"role": "user", "content": question}]

    # apply_chat_template：把上面的列表，翻译成模型训练时见过的固定格式。
    # 这一步不能省。不包这一层，模型不知道哪句是自己的、哪句该它接。
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tok(text, return_tensors="pt")   # 转成 PyTorch 张量
    prompt_len = inputs["input_ids"].shape[1]

    # 控制历史长度：超了就从头砍，因为最早的对话最不重要
    if prompt_len > HISTORY_TOKENS:
        history = history[-4:]     # 粗暴但有效：只留最近两条来回

    # TextStreamer：边生成边打印。这台机器 4 字/秒，不流式的话
    # 你会盯着空白屏幕十几秒，以为卡死了。
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)

    t0 = time.time()
    with torch.no_grad():          # 不记梯度：只推理不训练，省一半内存
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW,   # 最多吐多少字，防止它滔滔不绝
            do_sample=False,          # 贪心解码：每次选概率最高的词（相当于温度 0）
            pad_token_id=tok.eos_token_id,
            streamer=streamer,
        )
    cost = time.time() - t0

    new_ids = out[0][prompt_len:]                                     # 只要新生成的部分
    answer = tok.decode(new_ids, skip_special_tokens=True).strip()    # 数字转回文字

    n = int(new_ids.shape[0])
    print(f"\n  [本地生成 {n} token，{cost:.1f} 秒，{n / max(cost, .01):.1f} token/秒]\n")
    return answer


# =====================================================================
# 第三步：循环读你说的每一句
# =====================================================================

if __name__ == "__main__":
    history = []      # 对话历史：每条都是一问一答

    while True:
        try:
            q = input("你说：").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not q:
            continue
        if q == "/exit":
            break
        if q == "/clear":
            history = []          # 清空历史 = 让它忘掉之前所有内容
            print("（历史已清空）\n")
            continue

        print("千问：", end="", flush=True)
        ans = ask(q, history)

        # 把这一问一答存进历史，下一句它就"记得"了
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": ans})

    print("再见。")
