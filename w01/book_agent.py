# W01 · 书上的版本（1.3 节 p18–23）—— 不用框架，从零手搭一个 Agent
# 跑法（在 fde-lab 目录下）： & $py w01\book_agent.py
#
# 和 first_agent.py 的区别：那个用 hello-agents 框架（"用轮子"），
# 这个用原始 openai SDK 手写 Thought→Action→Observation 循环（"造轮子"）。
# 造轮子这版能让你亲眼看见循环跑了三轮、每轮模型想着什么。

import json
import os
import re

import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()                                  # 从 .env 读 key（书上让你手动填 API_KEY）

# ============ 1. 指令模板（书的 p18–19，一字未改） ============
AGENT_SYSTEM_PROMPT = """
你是一个智能旅行助手。你的任务是分析用户的请求，并使用可用工具一步步地解决问题。
# 可用工具:
- `get_weather(city: str)`: 查询指定城市的实时天气。
- `get_attraction(city: str, weather: str)`: 根据城市和天气搜索推荐的旅游景点。
# 输出格式要求:
你的每次回复必须严格遵循以下格式，包含一对Thought和Action：
Thought: [你的思考过程和下一步计划]
Action: [你要执行的具体行动]
Action的格式必须是以下之一：
1. 调用工具：function_name(arg_name="arg_value")
2. 结束任务：Finish[最终答案]

# 重要提示:
- 每次只输出一对Thought-Action
- Action必须在同一行，不要换行
- 当收集到足够信息可以回答用户问题时，必须使用 Action: Finish[最终答案] 格式结束
请开始吧！
"""


# ============ 2. 工具 1：查真实天气（书 p19，wttr.in 免费、不用 key） ============
def get_weather(city: str) -> str:
    """通过 wttr.in 查询真实天气。"""
    url = f"https://wttr.in/{city}?format=j1"
    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        data = response.json()
        cur = data["current_condition"][0]
        desc = cur["weatherDesc"][0]["value"]
        temp_c = cur["temp_C"]
        return f"{city}当前天气:{desc}，气温{temp_c}摄氏度"
    except requests.exceptions.RequestException as e:
        return f"错误:查询天气时遇到网络问题 - {e}"
    except (KeyError, IndexError) as e:
        return f"错误:解析天气数据失败，可能是城市名称无效 - {e}"


# ============ 3. 工具 2：推荐景点 ============
# 书上这步用 Tavily 搜索 API（要 key、要注册）。你没注册，先用本地规则顶着。
# 想看真版：pip install tavily-python，去 tavily.com 拿免费 key，把下面这个函数换成书上 p20 那段。
def get_attraction(city: str, weather: str) -> str:
    """按天气给一份推荐（本地规则，非联网搜索）。"""
    rules = {
        "sunny": f"{city}晴天适合去有开阔视野的地方：颐和园、长城、或者城郊的山。",
        "clear": f"{city}晴天适合去有开阔视野的地方：颐和园、长城、或者城郊的山。",
        "rain": f"{city}下雨建议室内：博物馆、美术馆、或者本地特色书店。",
        "cloud": f"{city}多云适合去老街区和公园，走走停停不晒。",
        "snow": f"{city}下雪去古建筑最有味道，注意保暖和路滑。",
    }
    weather_text = (weather or "").lower()
    for k, v in rules.items():
        if k in weather_text:          # 整串里搜关键词，不只看第一个词
            return v
    return f"{city}（天气:{weather}）建议先看博物馆，再按现场情况决定户外行程。"


available_tools = {"get_weather": get_weather, "get_attraction": get_attraction}


# ============ 4. LLM 客户端（书 p21 的 OpenAICompatibleClient） ============
class OpenAICompatibleClient:
    """调用任何兼容 OpenAI 接口的模型服务。"""

    def __init__(self, model: str, api_key: str, base_url: str):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def generate(self, prompt: str, system_prompt: str) -> str:
        print("正在调用大语言模型...")
        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, stream=False
            )
            print("大语言模型响应成功。")
            return response.choices[0].message.content
        except Exception as e:
            print(f"调用LLM API时发生错误: {e}")
            return "错误:调用语言模型服务时出错。"


# ============ 5. 主循环（书 p22–23） ============
if __name__ == "__main__":
    llm = OpenAICompatibleClient(
        model=os.getenv("LLM_MODEL_ID"),
        api_key=os.getenv("LLM_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL"),
    )

    user_prompt = "你好，请帮我查询一下今天北京的天气，然后根据天气推荐一个合适的旅游景点。"
    prompt_history = [f"用户请求: {user_prompt}"]
    print(f"用户输入: {user_prompt}\n" + "=" * 40)

    for i in range(5):                     # 最多循环 5 轮，防止死循环
        print(f"--- 循环 {i + 1} ---\n")

        full_prompt = "\n".join(prompt_history)
        llm_output = llm.generate(full_prompt, system_prompt=AGENT_SYSTEM_PROMPT)

        # 模型可能多吐几对 Thought-Action，截掉第一对之后的
        match = re.search(
            r"(Thought:.*?Action:.*?)(?=\n\s*(?:Thought:|Action:|Observation:)|\Z)",
            llm_output,
            re.DOTALL,
        )
        if match:
            truncated = match.group(1).strip()
            if truncated != llm_output.strip():
                llm_output = truncated
                print("已截断多余的 Thought-Action 对")
        print(f"模型输出:\n{llm_output}\n")
        prompt_history.append(llm_output)

        # 解析 Action
        action_match = re.search(r"Action: (.*)", llm_output, re.DOTALL)
        if not action_match:
            observation = "错误: 未能解析到 Action 字段。请确保回复严格遵循 'Thought: ... Action: ...' 格式。"
            observation_str = f"Observation: {observation}"
            print(f"{observation_str}\n" + "=" * 40)
            prompt_history.append(observation_str)
            continue

        action_str = action_match.group(1).strip()
        if action_str.startswith("Finish"):
            final_answer = re.match(r"Finish\[(.*)\]", action_str, re.DOTALL).group(1)
            print(f"任务完成，最终答案: {final_answer}")
            break

        tool_name = re.search(r"(\w+)\(", action_str).group(1)
        args_str = re.search(r"\((.*)\)", action_str).group(1)
        kwargs = dict(re.findall(r'(\w+)="([^"]*)"', args_str))

        if tool_name in available_tools:
            observation = available_tools[tool_name](**kwargs)     # ← 真正执行工具
        else:
            observation = f"错误:未定义的工具 '{tool_name}'"

        observation_str = f"Observation: {observation}"
        print(f"{observation_str}\n" + "=" * 40)
        prompt_history.append(observation_str)
