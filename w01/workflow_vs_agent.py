# W02 · 核心实验：同一件事，Workflow 和 Agent 各做一遍
# 跑法（进 fde-lab 后）： & $py w01\workflow_vs_agent.py
#
# 这个脚本要让你看见的不是"谁更聪明"，而是：
#   Workflow = 步骤提前写死（便宜、稳、但只能干你想到过的事）
#   Agent    = 下一步由模型决定（灵活、贵、会跑偏，但能应付没预演过的任务）

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
# 复用书版里已经写好的三个部件，不重复造
from book_agent import (          # noqa: E402
    AGENT_SYSTEM_PROMPT,
    OpenAICompatibleClient,
    get_attraction,
    get_weather,
)
from dotenv import load_dotenv     # noqa: E402
import os                          # noqa: E402

load_dotenv()

tool_calls = 0                     # 统计工具被调了几次


class CountingClient(OpenAICompatibleClient):
    """在书版客户端上加一个计数器，好看出"贵不贵"。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0

    def generate(self, prompt, system_prompt):
        self.calls += 1
        return super().generate(prompt, system_prompt)


def make_llm():
    return CountingClient(
        model=os.getenv("LLM_MODEL_ID"),
        api_key=os.getenv("LLM_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL"),
    )


# ============================================================
# A 组：Workflow —— 三步写死，模型只负责最后说人话
# ============================================================
def run_workflow(task: str) -> str:
    global tool_calls
    llm = make_llm()

    city = "北京"                                  # 城市写死：这就是 workflow 的典型代价
    print(f"  [写死的第 1 步] 查 {city} 天气")
    weather = get_weather(city)
    tool_calls += 1
    print(f"    → {weather}")

    print("  [写死的第 2 步] 推荐景点")
    spots = get_attraction(city, weather)
    tool_calls += 1
    print(f"    → {spots}")

    print("  [写死的第 3 步] 让模型组织成一段话")
    answer = llm.generate(
        f"用户请求: {task}\n查到的天气: {weather}\n查到的景点: {spots}\n请用两三句话回答用户。",
        system_prompt="你是简洁的旅行助手。",
    )
    print(f"  模型调用 {llm.calls} 次")
    return answer


# ============================================================
# B 组：Agent —— 下一步由模型自己决定（逻辑与书版主循环一致）
# ============================================================
def run_agent(task: str, max_turns: int = 6) -> str:
    global tool_calls
    llm = make_llm()
    tools = {"get_weather": get_weather, "get_attraction": get_attraction}

    history = [f"用户请求: {task}"]
    for turn in range(max_turns):
        out = llm.generate("\n".join(history), system_prompt=AGENT_SYSTEM_PROMPT)
        m = re.search(r"(Thought:.*?Action:.*?)(?=\n\s*(?:Thought:|Action:|Observation:)|\Z)",
                      out, re.DOTALL)
        out = (m.group(1).strip() if m else out.strip())
        print(f"  [第 {turn + 1} 轮] {out.splitlines()[0][:60]}")
        history.append(out)

        act = re.search(r"Action: (.*)", out, re.DOTALL)
        if not act:
            history.append("Observation: 格式错误，请严格按 Thought:/Action: 输出。")
            continue
        action = act.group(1).strip()

        if action.startswith("Finish"):
            print(f"  模型调用 {llm.calls} 次")
            return re.match(r"Finish\[(.*)\]", action, re.DOTALL).group(1)

        name = re.search(r"(\w+)\(", action).group(1)
        raw = re.search(r"\((.*)\)", action).group(1)
        kwargs = dict(re.findall(r'(\w+)="([^"]*)"', raw))
        if name not in tools:
            obs = f"错误:未定义的工具 '{name}'"
        else:
            obs = tools[name](**kwargs)             # 真执行
            tool_calls += 1
        print(f"    → {obs[:70]}")
        history.append(f"Observation: {obs}")
    return "（达到最大轮数，未收尾）"


TASKS = [
    ("标准任务", "查一下北京今天的天气，然后推荐一个合适的景点。"),
    ("变体任务", "我只想知道北京今天要不要穿羽绒服出门，不用推荐景点。"),
]

for label, task in TASKS:
    print("\n" + "=" * 60)
    print(f"【{label}】{task}")
    print("=" * 60)

    tool_calls = 0
    print("\n--- A · Workflow（步骤写死）---")
    wf = run_workflow(task)
    wf_cost = (tool_calls,)
    print(f"  答案: {wf.strip()[:110]}")

    tool_calls = 0
    print("\n--- B · Agent（模型决定下一步）---")
    ag = run_agent(task)
    ag_cost = (tool_calls,)
    print(f"  答案: {ag.strip()[:110]}")

    print(f"\n  ⟶ 对比：Workflow 工具 {wf_cost[0]} 次 · Agent 工具 {ag_cost[0]} 次")
