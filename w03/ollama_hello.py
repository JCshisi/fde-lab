# W03 补做 · Ollama 最小示例：20 行代码，把"云端"换成"本地"
#
# 核心认知：Ollama 对外提供的接口格式和 OpenAI 完全一样。
#   你在 Hello-Agents 里学的 client.chat.completions.create(...) 那套写法，一个字都不用改，
#   只要把 base_url 从云端地址指到本机，就是在和"装在自己电脑上的模型"说话。
#
# 跑法（PowerShell，在 fde-lab 目录下）：
#   & $py w03\ollama_hello.py
#
# 前提：Ollama 服务在跑、模型已下载（ollama list 能看到 qwen2.5:1.5b）。

from openai import OpenAI

# 跟调用云端时相比，只有三个地方不一样：
#   base_url —— 云端是 https://api.deepseek.com，本地是 http://127.0.0.1:11434/v1
#               （127.0.0.1 代表"这台电脑自己"，11434 是 Ollama 默认的端口号）
#   api_key  —— 本地服务不验身份，但 SDK 要求必填，随便写个 "ollama" 占位
#   model    —— 必须是本地下载过的模型名，写错会报 404（用 ollama list 查）
client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama")

resp = client.chat.completions.create(
    model="qwen2.5:1.5b",
    messages=[{"role": "user", "content": "用一句话解释什么是本地大模型。"}],
)

print(resp.choices[0].message.content)
