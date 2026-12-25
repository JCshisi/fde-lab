# W06 · 第 3 项：AgentScope 三国狼人杀 —— 体会"消息驱动"
#
# 一句话区分三个框架：
#   LangGraph ：流程画成图，框架按箭头调度（你写死谁先谁后）
#   AutoGen   ：一圈人轮流说话，群的聊天记录对所有人共享（谁都能看到全部）
#   AgentScope：**没有共享记录**。每个人只有自己的记忆，一句话你没送到他耳朵里，
#               他就永远不知道 —— 它靠"把消息送给谁"来决定谁知道什么。
#               所以狼人能开小会（消息只送给两个狼人），预言家查验结果只送回给自己。
#
# 对应教材 6.3（参考 6.3.2 三国狼人杀，按 2.0 新接口重写）：
#   · MsgHub 在 AgentScope 2.0 里已经没有了，这里用 15 行的 Channel 类还原它的核心动作：
#       publish(msg) = 给频道里每个成员调一次 observe(msg)（observe = "你听到了这句话"）
#   · 教材用结构化输出约束游戏规则 —— 这里用 Pydantic 模型 + reply(structured_schema=...)
#   · 教材用 fanout_pipeline 并行收集投票 —— 这里用 asyncio.gather 同时投票
#
# 简化说明（为了 1-2 分钟能跑完）：
#   6 名玩家：孙权/周瑜 狼人，曹操 预言家，张飞 女巫，司马懿/赵云 村民
#   狼人讨论合并成"每人一句带目标"，只跑 MAX_DAYS=2 天；主持人由代码扮演（不调模型）
#
# 跑法（先 cd 进 fde-lab）：
#   & $py w06\agentscope_werewolf.py

import asyncio
import os
import sys
from collections import Counter
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from agentscope.agent import Agent
from agentscope.credential import DeepSeekCredential
from agentscope.message import Msg, TextBlock
from agentscope.model import DeepSeekChatModel

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()

MAX_DAYS = 2        # 最多打几天（安全阀，和 W04 的道理一样：循环必须有上限）
SPEECH_LIMIT = 40   # 白天每人发言字数上限（控制节奏，省时间）

# =====================================================================
# 1) 消息与频道 —— 消息驱动的全部秘密就在这里
# =====================================================================

def text_msg(name: str, text: str, role: str = "user") -> Msg:
    """造一条干净的纯文本消息。role: user = 主持人/系统侧，assistant = 玩家发言。"""
    return Msg(name=name, content=[TextBlock(type="text", text=text)], role=role)


class Channel:
    """频道 = 一组能互相听见的人。

    publish(msg) 做一件事：给频道里除说话人之外的每个成员调一次 observe(msg)。
    observe 是什么？就是"把这句话记进你的记忆"。没被 observe 的人，记忆里就完全没有这句话。
    （AgentScope 2.0 删掉了 1.x 的 MsgHub；我们这 8 行等价于它的 enable_auto_broadcast=True）
    """

    def __init__(self, *members):
        self.members = list(members)

    async def publish(self, msg: Msg, exclude=None) -> None:
        for m in self.members:
            if m is exclude:
                continue
            await m.observe(msg)


def memory_text(agent: Agent) -> str:
    """把某个智能体记忆里的所有文字拼出来（用来验证"他到底听没听见"）。"""
    parts = []
    for m in (agent.state.context or []):
        for blk in (m.content or []):
            t = getattr(blk, "text", None)
            if t:
                parts.append(t)
    return "\n".join(parts)


# =====================================================================
# 2) 结构化输出模型 —— 逼模型"交表格"而不是"说废话"
# =====================================================================
# 每个字段都是强制要求的格子；模型填完框架自动解析成 dict 交回来。
# 注意：它只能保证"格式对、字段在"，**不保证目标是自己人/活着** —— 合法性还得代码来查。

class WolfKillModel(BaseModel):
    target: str = Field(description="今晚要击杀的玩家姓名")
    reason: str = Field(description="一句话理由，不超过 20 字")


class SeerCheckModel(BaseModel):
    target: str = Field(description="要查验身份的玩家姓名")
    reason: str = Field(description="为什么查他，不超过 20 字")


class WitchActionModel(BaseModel):
    use_antidote: bool = Field(description="是否使用解药救下今晚被袭击的人")
    use_poison: bool = Field(description="是否使用毒药毒杀一名玩家")
    poison_target: Optional[str] = Field(default=None, description="毒药目标姓名；不用毒药则填 null")


class VoteModel(BaseModel):
    target: str = Field(description="要投票放逐的玩家姓名")
    reason: str = Field(description="一句话理由，不超过 20 字")


# =====================================================================
# 3) 六个三国人物（双重身份：游戏角色 + 人物性格）
# =====================================================================

ROSTER = {
    "孙权": dict(role="狼人", teammate="周瑜", desc="江东之主，沉稳多疑，说话有威势"),
    "周瑜": dict(role="狼人", teammate="孙权", desc="东吴大都督，儒雅机敏，善于顺势"),
    "曹操": dict(role="预言家", desc="魏主，多疑果决，善于察言观色"),
    "张飞": dict(role="女巫", desc="燕人张飞，性子直、嗓门大、讲义气"),
    "司马懿": dict(role="村民", desc="魏国谋士，隐忍谨慎，话不多"),
    "赵云": dict(role="村民", desc="常山赵子龙，忠厚谨慎，说话朴素"),
}


def build_prompt(name: str, info: dict) -> str:
    """把游戏规则和人物性格揉成 system prompt —— 教材 6.3.2 的"角色建模双重挑战"。"""
    role = info["role"]
    if role == "狼人":
        extra = f"你的狼队友是 {info['teammate']}。夜晚你们可以商量击杀谁；白天要隐藏身份、带节奏误导好人。"
    elif role == "预言家":
        extra = "每晚可以查验一名玩家的身份（好人/狼人），白天可以拿查验结果说服大家，但小心暴露招刀。"
    elif role == "女巫":
        extra = "你有一瓶解药和一瓶毒药，各只能用一次。夜晚主持人会单独告诉你谁被狼人袭击。"
    else:
        extra = "你没有特殊能力，只能靠听别人发言推理谁是狼人。"
    return (
        f"你是{name}，{info['desc']}。\n"
        f"你在这场三国狼人杀里是【{role}】。{extra}\n"
        f"要求：只用第一人称发言，符合你的性格；正常发言用纯文本、不超过 {SPEECH_LIMIT} 字；"
        f"主持人要求结构化输出时按要求填字段；不要调用任何工具。"
    )


# =====================================================================
# 4) 小工具：校验目标是否合法
# =====================================================================

def pick_name(raw, candidates, forbid=()) -> Optional[str]:
    """把模型给的姓名（可能带空格/多余字）对到合法候选上；对不上返回 None。"""
    if not raw:
        return None
    s = str(raw).strip().replace(" ", "")
    allowed = [c for c in candidates if c not in forbid]
    for c in allowed:                      # 先找完全相同的
        if c == s:
            return c
    for c in allowed:                      # 再找包含关系（如"杀曹操"→"曹操"）
        if c in s or s in c:
            return c
    return None


def who(role: str) -> list:
    return [n for n, i in ROSTER.items() if i["role"] == role]


# =====================================================================
# 5) 主流程：夜晚 -> 天亮 -> 白天讨论 -> 投票 -> 判胜负
# =====================================================================

async def main():
    cred = DeepSeekCredential(api_key=os.getenv("LLM_API_KEY"), base_url=os.getenv("LLM_BASE_URL"))
    model = DeepSeekChatModel(credential=cred, model=os.getenv("LLM_MODEL_ID"), stream=False)

    # 六个玩家各是一个 Agent：各有各的 system prompt（身份），各有各的记忆（互不相通）
    players = {
        name: Agent(name=name, system_prompt=build_prompt(name, info), model=model)
        for name, info in ROSTER.items()
    }
    alive = list(ROSTER.keys())            # 存活名单（顺序就是白天发言顺序）
    antidote_left, poison_left = True, True

    print("=" * 64)
    print("🎮 三国狼人杀（AgentScope · 消息驱动版）")
    print(f"参与者：{'、'.join(alive)}  |  最多 {MAX_DAYS} 天")
    print("=" * 64)

    winner = None
    day = 1
    while day <= MAX_DAYS and winner is None:
        # =============================================================
        # 🌙 夜晚
        # =============================================================
        print(f"\n{'=' * 64}\n🌙 第 {day} 夜 · 天黑请闭眼\n{'=' * 64}")

        wolves_alive = [n for n in who("狼人") if n in alive]
        seer = who("预言家")[0]
        witch = who("女巫")[0]

        # ---- (1) 狼人密频道：消息只送给两个狼人 ----------------------
        kill_votes = {}        # 狼人姓名 -> 他选的击杀目标（合法才记）
        first_private = None   # 记下第一句密聊原文，后面用来验证"预言家没听到"
        if wolves_alive:
            wolf_channel = Channel(*(players[n] for n in wolves_alive))
            print(f"[狼人密频道] 只有 {'、'.join(wolves_alive)} 能听见；其他人的记忆里不会出现这些话")
            for wname in wolves_alive:
                prompt = text_msg(
                    "主持人",
                    f"（狼人密频道）请决定今晚击杀谁。存活玩家：{'、'.join(alive)}。",
                )
                r = await players[wname].reply(prompt, structured_schema=WolfKillModel)
                so = r.structured_output or {}
                target = pick_name(so.get("target"), alive, forbid=set(who("狼人")))
                reason = (so.get("reason") or "").strip().replace("\n", " ")[:30]
                if target:
                    kill_votes[wname] = target
                line = f"我建议今晚杀 {target or so.get('target')}：{reason}"
                if first_private is None:
                    first_private = line
                print(f"  → {wname}: {line}")
                # 只发给频道内的人（除自己外）—— 传出去的那句是他能听见的全部
                await wolf_channel.publish(text_msg(wname, line, role="assistant"), exclude=players[wname])

            # 计票：多数决；平票取先手狼的选择；都无效则由主持人兜底
            cnt = Counter(kill_votes.values())
            if cnt:
                top = cnt.most_common()
                if len(top) > 1 and top[0][1] == top[1][1]:
                    kill_target = kill_votes.get(wolves_alive[0], top[0][0])
                else:
                    kill_target = top[0][0]
            else:
                kill_target = next(n for n in alive if ROSTER[n]["role"] != "狼人")
            print(f"  [计票] {'，'.join(f'{k}→{v}' for k, v in kill_votes.items()) or '无有效票'}"
                  f" ⇒ 今晚狼人要杀：{kill_target}")
        else:
            kill_target = None

        # ---- 验证"消息驱动"：预言家此刻的记忆里没有狼人密聊 ----------
        if first_private is not None and seer in alive:
            heard = first_private in memory_text(players[seer])
            print(f"[验证] 此刻预言家 {seer} 的记忆条数={len(players[seer].state.context)}，"
                  f"里面有狼人密聊那句话吗？{'有（泄露！）' if heard else '没有 ✓'}")

        # ---- (2) 预言家查验：结果只回给预言家本人 --------------------
        if seer in alive:
            candidates = [n for n in alive if n != seer]
            prompt = text_msg("主持人", f"（预言家）请查验一名玩家。候选：{'、'.join(candidates)}。")
            r = await players[seer].reply(prompt, structured_schema=SeerCheckModel)
            so = r.structured_output or {}
            target = pick_name(so.get("target"), candidates)
            if target is None:
                print(f"  ⚠ 预言家给了非法目标「{so.get('target')}」，主持人按规则改查 {candidates[0]}")
                target = candidates[0]
            is_wolf = ROSTER[target]["role"] == "狼人"
            result = text_msg("主持人", f"查验结果：{target} 是 {'狼人' if is_wolf else '好人'}。")
            await players[seer].observe(result)      # 只 observe 给预言家一个人
            print(f"[预言家] {seer} 查验 {target} → {'狼人' if is_wolf else '好人'}（结果只在 {seer} 记忆里）")

        # ---- (3) 女巫：先私下得知谁被刀，再决定救/毒 -----------------
        poisoned = None
        saved = False
        if witch in alive and kill_target:
            await players[witch].observe(text_msg("主持人", f"今晚被狼人袭击的是：{kill_target}。"))
            prompt = text_msg(
                "主持人",
                f"（女巫）今晚被狼人袭击的是 {kill_target}。"
                f"解药{'还在' if antidote_left else '已用完'}，毒药{'还在' if poison_left else '已用完'}。"
                f"请用 use_antidote / use_poison / poison_target 回答你的行动。",
            )
            r = await players[witch].reply(prompt, structured_schema=WitchActionModel)
            so = r.structured_output or {}
            if so.get("use_antidote") and antidote_left:
                antidote_left = False
                saved = True
            if so.get("use_poison") and poison_left:
                pt = pick_name(so.get("poison_target"), alive, forbid={witch})
                if pt:
                    poison_left = False
                    poisoned = pt
                else:
                    print(f"  ⚠ 女巫想毒「{so.get('poison_target')}」但不是合法目标，这次毒药没生效")
            acts = []
            if saved:
                acts.append(f"用解药救下 {kill_target}")
            if poisoned:
                acts.append(f"用毒药毒 {poisoned}")
            print(f"[女巫] {witch}：{'；'.join(acts) if acts else '不出手'}")

        # ---- (4) 结算夜晚：谁死了 -------------------------------------
        deaths = []
        if kill_target and not saved:
            deaths.append(kill_target)
        if poisoned and poisoned not in deaths:
            deaths.append(poisoned)
        for d in deaths:
            if d in alive:
                alive.remove(d)

        # =============================================================
        # ☀ 天亮：主持人公开宣布（这句话发给所有存活者）
        # =============================================================
        alive_agents = [players[n] for n in alive]
        public = Channel(*alive_agents)
        dawn = (f"第 {day} 天天亮了。昨夜死亡：{'、'.join(deaths)}。" if deaths
                else f"第 {day} 天天亮了。昨夜平安无事，无人死亡。")
        print(f"\n☀ {dawn}")
        await public.publish(text_msg("主持人", dawn))

        # ---- 判胜负（1）：狼人全死 → 好人胜；狼人数 ≥ 好人数 → 狼人胜 ----
        w = [n for n in alive if ROSTER[n]["role"] == "狼人"]
        g = [n for n in alive if ROSTER[n]["role"] != "狼人"]
        if not w:
            winner = "好人阵营"
            break
        if len(w) >= len(g):
            winner = "狼人阵营"
            break

        # =============================================================
        # ☀ 白天讨论：按顺序每人一句，每句话广播给所有存活者
        # =============================================================
        print(f"\n— 第 {day} 天 · 公开讨论（每句话广播给所有存活者）—")
        for name in alive:
            prompt = text_msg(
                "主持人",
                f"第 {day} 天白天公开讨论。请用不超过 {SPEECH_LIMIT} 字说说你的判断"
                f"（可以指认你怀疑的人，也可以为自己辩护）。",
            )
            r = await players[name].reply(prompt)
            line = (r.get_text_content() or "").strip().replace("\n", " ")
            print(f"  {name}: {line}")
            await public.publish(text_msg(name, line, role="assistant"), exclude=players[name])

        # =============================================================
        # 🗳 投票：asyncio.gather 同时投（模拟"同时亮票"）
        # =============================================================
        print(f"— 第 {day} 天 · 投票（{len(alive)} 人并行投票）—")
        vote_prompt = text_msg(
            "主持人",
            f"请投票放逐一名玩家。候选：{'、'.join(alive)}。用 target 填姓名，reason 填一句理由。",
        )

        async def cast_vote(n: str):
            r = await players[n].reply(vote_prompt, structured_schema=VoteModel)
            return n, (r.structured_output or {})

        raw_votes = await asyncio.gather(*(cast_vote(n) for n in alive))
        votes, abstain = {}, []
        for voter, so in raw_votes:
            tgt = pick_name(so.get("target"), alive, forbid={voter})
            reason = (so.get("reason") or "").strip().replace("\n", " ")[:30]
            if tgt is None:
                abstain.append(voter)
                print(f"  {voter}: ⚠ 投了非法目标「{so.get('target')}」→ 记弃权")
            else:
                votes[voter] = tgt
                print(f"  {voter} → {tgt}（{reason}）")

        if votes:
            cnt = Counter(votes.values())
            top = cnt.most_common()
            if len(top) > 1 and top[0][1] == top[1][1]:
                out_name = None
                print(f"  [计票] {dict(cnt)} → 平票，本轮无人被放逐")
            else:
                out_name = top[0][0]
                print(f"  [计票] {dict(cnt)} → {out_name} 得票最高")
        else:
            out_name = None
            print("  [计票] 无人投出有效票 → 本轮无人被放逐")

        if out_name:
            alive.remove(out_name)
            role = ROSTER[out_name]["role"]
            msg = text_msg("主持人", f"投票结果：{out_name} 被放逐，身份是【{role}】。")
            if alive:
                await Channel(*[players[n] for n in alive]).publish(msg)
            print(f"  ⇒ {out_name} 出局，身份：{role}")

        # ---- 判胜负（2）：投完票再查一次 ------------------------------
        w = [n for n in alive if ROSTER[n]["role"] == "狼人"]
        g = [n for n in alive if ROSTER[n]["role"] != "狼人"]
        if not w:
            winner = "好人阵营"
        elif len(w) >= len(g):
            winner = "狼人阵营"
        else:
            day += 1

    # =================================================================
    # 终局
    # =================================================================
    print("\n" + "=" * 64)
    if winner is None:                      # 打满 MAX_DAYS 还没分出来 → 按人数硬判
        w = [n for n in alive if ROSTER[n]["role"] == "狼人"]
        g = [n for n in alive if ROSTER[n]["role"] != "狼人"]
        winner = "狼人阵营" if len(w) >= len(g) else "好人阵营"
        print(f"已打满 {MAX_DAYS} 天上限，按存活人数判定")
    print(f"🏁 游戏结束：{winner} 获胜")
    print(f"存活玩家：{'、'.join(alive) if alive else '（无）'}")
    print("=" * 64)


if __name__ == "__main__":
    asyncio.run(main())
