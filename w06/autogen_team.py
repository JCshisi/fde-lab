# W06 · 第 2 项：AutoGen 软件团队 —— 四个角色靠"对话"协作
#
# 一句话区分：
#   LangGraph：你画好节点 + 箭头，框架按图调度 —— "画流程图"
#   AutoGen  ：你给每个角色写一段 system message（职责），把座位排成一圈，
#              他们按顺序轮流发言，靠"对话"把活往前推 —— "开圆桌会"
#
# 对应教材 6.2（AutoGen 0.7.x 新架构），四个角色：
#   ProductManager  产品经理：把需求拆成开发计划
#   Engineer        工程师  ：照计划写代码
#   CodeReviewer    代码审查员：挑代码的毛病
#   UserProxy       用户代理：代表用户，最后说 TERMINATE 收工（它不调模型）
#
# 团队机制（都在 RoundRobinGroupChat 里）：
#   participants  座位顺序：按列表顺序一个接一个发言，一圈完了再来一圈
#   termination_condition=TextMentionTermination("TERMINATE")：任何一条消息出现 TERMINATE 就停
#   max_turns=8   安全阀：最多 8 轮，防止聊到天荒地老（W04 的教训：循环必须有上限）
#
# 跑法（先 cd 进 fde-lab）：
#   & $py w06\autogen_team.py          # 每条消息只显示前 400 字（看协作过程够了）
#   & $py w06\autogen_team.py --full   # 显示全文（包括工程师写的完整代码）

import asyncio
import os
import sys

from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.base import TaskResult
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.messages import BaseChatMessage, ThoughtEvent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()


# =====================================================================
# 1) 模型客户端
# =====================================================================
# 教材 6.2.3 用 OpenAIChatCompletionClient 接 OpenAI；
# 我们用的是 DeepSeek（兼容 OpenAI 接口），按教材 6.2.4 的"非 OpenAI 模型补充"写法：
# 多传一个 model_info 字典，告诉框架"这个模型会什么、不会什么"。
# 不传它不认识 "deepseek-flash"，会直接报错。

def create_client() -> OpenAIChatCompletionClient:
    return OpenAIChatCompletionClient(
        model=os.getenv("LLM_MODEL_ID"),
        api_key=os.getenv("LLM_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL"),
        model_info={
            "vision": False,           # 不能看图
            "function_calling": True,  # 会调工具
            "json_output": True,       # 能输出 JSON
            "family": "unknown",       # 不属于 gpt-4 之类的已知家族
            "structured_output": False,
        },
    )


# =====================================================================
# 2) 四个角色
# =====================================================================
# 角色分工全靠 system message —— 和你在 W03 学的"角色提示词"是同一个东西，
# 区别是这里每个智能体各有一份，而且他们能看到彼此说过的话（整段对话历史）。
#
# 注意每个提示词的最后一句都写了"交接暗号"（请工程师开始实现 / 请代码审查员检查 …）。
# 这不是装饰：轮询机制只会按座位轮，但下一棒接不接得住，靠上一棒的话里带没带任务。

PM_PROMPT = """你是产品经理。接到开发需求后，用 4 条以内简要输出：
1. 需求理解（一句话）
2. 功能拆解（3 条左右）
3. 技术方案（一句话）
4. 验收标准（2-3 条）
不要写代码，全文不超过 200 字。最后一行必须写：请工程师开始实现。"""

ENGINEER_PROMPT = """你是资深 Python 工程师。照产品经理的计划写完整可运行代码：
- 只用一个代码块，不超过 40 行
- 关键行写中文注释
- 不做计划之外的功能
不要长篇解释。最后一行必须写：请代码审查员检查。"""

REVIEWER_PROMPT = """你是代码审查员。只审工程师给的代码，输出两部分：
1. 最多 3 个最重要的问题（指出具体函数或行；没有大问题就写"无阻塞问题"）
2. 一条最关键的可落地修改建议
不要重写全部代码。全文不超过 150 字。最后一行必须写：代码审查完成，请用户代理测试。"""


def create_team(client: OpenAIChatCompletionClient) -> RoundRobinGroupChat:
    # 三个"会说话的"成员：都用 AssistantAgent（背后是一个模型调用）
    product_manager = AssistantAgent(
        name="ProductManager", model_client=client, system_message=PM_PROMPT
    )
    engineer = AssistantAgent(
        name="Engineer", model_client=client, system_message=ENGINEER_PROMPT
    )
    code_reviewer = AssistantAgent(
        name="CodeReviewer", model_client=client, system_message=REVIEWER_PROMPT
    )

    # 用户代理：UserProxyAgent 不调模型，它的"回答"来自 input_func。
    # 教材里它是等人敲键盘（所以教材输出里有 "Enter your response: TERMINATE"）。
    # 我们让它自动回 "TERMINATE"：相当于用户看完验收，直接说"收工"。
    user_proxy = UserProxyAgent(
        name="UserProxy",
        description="用户代理：代表用户验收，完成后回复 TERMINATE。",
        input_func=lambda _prompt: "TERMINATE",
    )

    # 把四个人排成一圈；座位顺序 = 发言顺序
    return RoundRobinGroupChat(
        participants=[product_manager, engineer, code_reviewer, user_proxy],
        termination_condition=TextMentionTermination("TERMINATE"),
        max_turns=8,
    )


# =====================================================================
# 3) 跑起来
# =====================================================================

TASK = """请团队协作完成一个小任务：写一个 Python 脚本 btc_price.py，
功能是查询比特币当前价格（美元）并打印出来。
要求：
- 用 requests 调一个公开的行情接口
- 要有错误处理和重试
- 不超过 40 行
- 最后给一行"怎么运行"的说明"""


async def main():
    show_full = "--full" in sys.argv          # 带 --full 就显示全文
    client = create_client()
    team = create_team(client)

    print("=" * 64)
    print("AutoGen 圆桌会议开始  |  座位顺序：ProductManager → Engineer → CodeReviewer → UserProxy")
    print("=" * 64)
    print(f"\n[用户发起任务] {TASK}\n")

    # run_stream 一边跑一边吐出每条消息（谁说的、说了什么、什么时候停）
    turns = 0
    async for msg in team.run_stream(task=TASK):
        # 流里最后会吐一个"总结包" TaskResult，里面装着全部消息和停止原因
        if isinstance(msg, TaskResult):
            chat_msgs = [m for m in msg.messages if isinstance(m, BaseChatMessage)]
            print("\n" + "=" * 64)
            print(f"会议结束 | 停止原因：{msg.stop_reason} | 正式发言 {len(chat_msgs)} 条")
            print("=" * 64)
            print("各条发言长度（不含思考）：")
            for m in chat_msgs:
                text = m.content if isinstance(m.content, str) else str(m.content)
                print(f"  {getattr(m, 'source', '?'):14s} {len(text):5d} 字")
            break

        # DeepSeek 这类推理模型说话前会先"打草稿"（reasoning_content），
        # AutoGen 把它当 ThoughtEvent 单独吐出来，不算正式发言 —— 这里只记一笔长度，不打印
        if isinstance(msg, ThoughtEvent):
            print(f"\n  〔{msg.source} 的内心思考 {len(msg.content)} 字，不打印〕")
            continue

        # 其他"事件"（比如 UserProxy 发出的"正在等用户输入"）不是发言，直接跳过
        if not isinstance(msg, BaseChatMessage):
            continue

        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        turns += 1
        print(f"\n──────── 第 {turns} 条发言 · [{msg.source}] · {len(text)} 字 ────────")
        if show_full or len(text) <= 400:
            print(text)
        else:
            print(text[:400] + "\n  …（已截断，跑 & $py w06\\autogen_team.py --full 看全文）")

    await client.close()


if __name__ == "__main__":
    asyncio.run(main())
