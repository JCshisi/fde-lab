# W01 · 对照实验：同一个问题，有没有工具差在哪
# 跑法（在 fde-lab 目录下）： & $py w01\experiment_tool_power.py
#
# 结论先说：差别不在"算得更准"，而在"能不能碰到模型摸不到的东西"。
# secret.txt 里的暗号只存在你的硬盘上，模型训练时从来没见过。

from pathlib import Path

from dotenv import load_dotenv
load_dotenv()                                    # 读 .env

from hello_agents import HelloAgentsLLM, SimpleAgent, ToolRegistry
from hello_agents.tools.builtin import ReadTool  # 内置的"读文件"工具

llm = HelloAgentsLLM()

HERE = Path(__file__).parent.resolve()           # → ...\fde-lab\w01
ROOT = HERE.parent                               # → ...\fde-lab（工具的"项目根目录"）

QUESTION = "w01/secret.txt 里写的暗号是什么？只回答暗号本身，不要解释。"

# ---------- A：没有工具，纯问模型 ----------
print("=== A：没有工具 ===")
blind = SimpleAgent(
    name="blind",
    llm=llm,
    system_prompt="你是一个简洁的助手，回答不超过一句话。",
)
print(blind.run(QUESTION))
# 它给你的任何"暗号"都是编的 —— 因为它根本读不到你的硬盘

# ---------- B：挂上 Read 工具 ----------
print("\n=== B：挂了 Read 工具 ===")
registry = ToolRegistry()
registry.register_tool(ReadTool(project_root=str(ROOT)))   # 允许它读 ROOT 下的文件

reader = SimpleAgent(
    name="reader",
    llm=llm,
    system_prompt="需要文件内容时必须调用 Read 工具去读，绝对不允许凭猜测回答。",
    tool_registry=registry,
)
print(reader.run(QUESTION))
# 这次它会先调用 Read，拿到真实内容再回答
