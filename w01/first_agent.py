# W01 · 第一个能跑起来的智能体（两关）
# 运行方式（在 fde-lab 目录下）： & $py w01\first_agent.py

from dotenv import load_dotenv            # 提供"读 .env 文件"的能力
load_dotenv()                             # 真正执行读取，把三行配置装进环境变量
                                          # ^ 少了这句，下面一定报"没有 api key"

from hello_agents import HelloAgentsLLM, SimpleAgent, ToolRegistry, CalculatorTool

llm = HelloAgentsLLM()                    # 不带参数：它自己去环境变量里取模型名/key/地址

# ========== 第 1 关：最简对话 ==========
print("=== 第 1 关：最简对话 ===")

plain_agent = SimpleAgent(
    name="w01-plain",                     # 名字，只用于日志显示
    llm=llm,                              # 给它配一个模型客户端
    system_prompt="你是一个简洁的助手，回答不超过两句话。",
)
print(plain_agent.run("用一句话说明智能体是什么。"))
#        ^ run = 执行一次完整对话，返回值就是模型的回答文本

# ========== 第 2 关：挂上计算器 ==========
print("\n=== 第 2 关：挂上计算器 ===")

registry = ToolRegistry()                 # 工具登记册：一个能装工具的容器
registry.register_tool(CalculatorTool())  # 把"计算器"这个工具实例塞进登记册

calc_agent = SimpleAgent(
    name="w01-calc",
    llm=llm,
    system_prompt="你可以使用计算器工具。需要算数时必须调用工具，不要自己心算。",
    tool_registry=registry,               # 把登记册交给它 → 工具调用能力从此打开
)
print(calc_agent.run("请用计算器算一下 3721*48 等于多少，只回答结果。"))
