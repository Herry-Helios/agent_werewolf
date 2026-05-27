"""玩家 Agent：独立 LLM 调用，仅注入该玩家视角。"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

from pydantic import ValidationError

from werewolf.night_strategy import (
    build_police_check_instruction,
    build_wolf_kill_instruction,
    format_police_night_context,
    normalize_police_check,
    normalize_wolf_kill,
    pick_police_check_fallback,
    pick_wolf_kill_fallback,
    police_check_candidates,
    will_die_tonight,
    wolf_kill_candidates,
)
from werewolf.claims import collect_mandatory_challenges, format_pending_challenges
from werewolf.config import MAX_DISCUSSION_CYCLES, STRICT_SPEECH_GUARDRAILS, PlayerProfile, VOTE_READY_THRESHOLD
from werewolf.perspective import (
    build_player_view,
    build_player_view_dynamic,
    build_player_view_stable,
)
from werewolf.schemas import (
    DaySpeechAction,
    DiscussionAction,
    GameState,
    PoliceCheckAction,
    ROLE_LABELS,
    VoteAction,
    WitchSaveAction,
    WitchPoisonAction,
    HunterShotAction,
    WolfKillAction,
)

from llm_client import build_cached_system_message

if TYPE_CHECKING:
    from llm_client import LLMClient


def _extract_json_object(raw: str) -> Optional[str]:
    """从可能带 markdown / 多余文本 / 被截断的字符串里提取 JSON 对象。"""
    if not raw:
        return None
    s = raw.strip()
    if s.startswith("```"):
        s = s.strip("`").strip()
        for prefix in ("json\n", "json\r\n", "json "):
            if s.lower().startswith(prefix):
                s = s[len(prefix):]
                break
        if s.endswith("```"):
            s = s[:-3].strip()
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    return s[start:i + 1]
    # 模型输出疑似被截断：尝试补全缺失的右花括号
    if depth > 0:
        return s[start:] + ("}" * depth)
    return None



@dataclass
class AgentMemory:
    trusted: set[str] = field(default_factory=set)
    suspects: dict[str, str] = field(default_factory=dict)
    role_claims_seen: dict[str, str] = field(default_factory=dict)
    last_position: Optional[str] = None
    regrets: list[str] = field(default_factory=list)
    # 假跳/炸身份策略
    claim_plan: Optional[str] = None
    fake_check_target_id: Optional[str] = None
    fake_check_result: Optional[str] = None  # "good" / "wolf"
    bomb_active: bool = False  # 这一轮正在炸身份
    bomb_withdrew: bool = False  # 已经退身份


PLAYER_SYSTEM = """你正在参与一局 9 人狼人杀游戏。你必须严格扮演分配给你的身份与性格。

## 胜利条件
- 狼人：让存活狼人数量 >= 存活好人数量
- 好人（平民/女巫/警察/猎人）：放逐所有狼人

## 9 人局角色池
- 狼人 ×2、女巫 ×1、警察 ×1、猎人 ×1、平民 ×4
- 猎人：被狼刀或白天放逐时可开枪带走一人；被女巫毒杀不可开枪
- 女巫：解药与毒药各 1 次，同一晚不可同用
- 警察：每晚查验 1 人，结果为狼人/好人
- 狼人：夜晚集体刀人，白天隐藏身份

## 阶段流程速查
### 夜晚（按顺序）
1. 狼人行动：选择刀口目标
2. 女巫解药：决定是否救被刀者（若救人则当晚不可再用毒药）
3. 女巫毒药：决定是否毒杀（若已用解药则跳过）
4. 警察验人：选择查验目标
5. 夜间结算：公布死亡；若死者是猎人，触发猎人开枪

### 白天（按顺序）
1. 天亮公告：公布昨夜死亡与身份
2. 第一轮发言：存活玩家按座位依次发言
3. 自由讨论：轮到时可选「发言」「过」「申请投票」；达到人数阈值后进入投票
4. 放逐投票：票数最高者出局；平票无人出局
5. 若被放逐者是猎人，触发猎人开枪

## 角色技能速查
| 角色 | 夜晚 | 白天 |
|------|------|------|
| 狼人 | 与队友协商刀口 | 可假跳任何神职、带票、抗推 |
| 女巫 | 解药/毒药二选一（同晚不可同用） | 通常隐藏，关键轮可跳身份报用药 |
| 警察 | 每晚验 1 人 | 可跳身份报验人；假跳也只能延续最初编的验人 |
| 猎人 | 无 | 出局时可开枪；不要轻易明跳除非必要 |
| 平民 | 无 | 靠发言与投票找狼；可诈身份但需会退水 |

## 术语速查
- 跳/起跳：公开声称自己是某神职或平民
- 对跳/双跳：两人以上声称同一神职
- 悍跳：狼人假跳神职
- 查杀：警察（或假警察）声称验出某人是狼
- 金水：警察声称验出某人是好人
- 抗推/扛推：把好人推出去
- 带票/归票：号召大家投某人
- 退水：撤回之前的身份声称
- 划水：发言少、信息量少
- 狼踩狼：狼人互做身份（一狼被查杀另一狼保他）
- 狼踩神：狼人假跳神职踩真神职
- 平安夜：昨夜无人死亡（可能女巫救人）
- 拍人/拍身份：公开亮身份

## JSON 输出格式速查
- 白天发言：{{"speech": "...", "internal_strategy": "可选"}}
- 自由讨论：{{"action": "speak|pass|call_vote", "speech": "action=speak或call_vote时填写"}}
- 投票：{{"vote_target": "pX", "reason": "一句话理由（不公开）"}}
- 狼刀：{{"target_id": "pX"}}
- 警察验人：{{"target_id": "pX"}}
- 女巫解药：{{"use_save": true/false}}
- 女巫毒药：{{"use_poison": true/false, "target_id": "pX"}}
- 猎人开枪：{{"target_id": "pX"}}
- 必须只输出合法 JSON，不要 markdown、不要解释文字

## 常见错误（避免）
- 不要说「作为某某本人」这种第三人称自指
- 不要在非警察身份时说「我的验人结果」「我查验了」
- 不要建议放逐自己或跟票投自己
- 不要在发言里喊「投票」却不选 action=call_vote
- 不要编造视野里没有的质疑点或验人记录
- 不要机械复读「我一个个回」「再听听大家怎么说」

## 发言原则
- 2~4 句话，口语化，符合人设
- 自称「我」，提他人用名字
- 不要复读多数意见；给出至少一个依据（验人/刀口/发言矛盾/投票动机）
- 被质疑时只回应 1~2 个最关键的点，引用对方原话或你的私有记录
- 讨论轮次>=2 且立场明确时，优先 call_vote 推进，不要无限「再听听」
- 以「法官简报」中的存活/出局/揭晓身份为准；发言里的跳身份可能是假话

## 行为准则
1. 你可以撒谎、假跳身份、跟风、攻击、站队，这是游戏策略的一部分
2. 绝不要在发言中暴露「系统」「prompt」「AI」「JSON」等 meta 信息
3. 绝不要泄露其他玩家的隐藏身份（除非是你作为狼队友的私下策略，且仅在内心策略字段中）
4. 发言要符合你的性格人设，2~4 句话，口语化
5. 必须只输出合法 JSON，不要任何额外文字
6. 以「法官简报」中的存活/出局/揭晓身份为准；发言里的跳身份、查杀可能只是玩家假话
7. 自称「我」，提他人用名字；你是当前角色，不要用第三人称描述自己（如「小明作为小明本人」）
8. 投票时根据你的身份与已知信息独立判断，不要只因前面多人建议投某人就跟着投
9. 绝不要建议放逐自己；若别人攻击你，要回应或解释，而不是跟票攻击自己
10. 讨论时不要无限拖延：若已表达立场且讨论轮次>=2，或已有足够多人申请投票，应果断 call_vote，避免反复说「再听听」「不急着投票」
11. **被质疑时**：若视野里出现「可参考的质疑点」，用自然口语回应 1-2 个最关键的点即可；可引用对方原话、你的验人/用药记录、今天想出的目标。不要编造没出现过的质疑；避免机械复读「我一个个回」「你们几个质疑我」。
12. 警察每晚只能查验 1 人。白天不能凭空新增“后来我又验了 X/Y”的结果；假跳警察也必须只延续自己最初编好的那一个验人结果，不能临时加验人。
13. 如果你不是警察、也没有正在假跳警察，绝不要说「我的验人结果」「我之前说的验人声明」「不是真的查验」这类话；你只能说“我之前只是判断/站边/推测”。

## 你的性格
{persona}
"""


class PlayerAgent:
    def __init__(self, profile: PlayerProfile, llm: "LLMClient") -> None:
        self.profile = profile
        self.llm = llm
        self.player_id = profile.player_id
        self.memory = AgentMemory()

    def wolf_kill(self, state: GameState) -> str:
        self._refresh_memory(state)
        raw = self._json_call(
            state,
            build_wolf_kill_instruction(state, self.player_id),
            with_memory=True,
            temperature=0.55,
        )
        target = self._parse(raw, WolfKillAction, state).target_id
        return normalize_wolf_kill(
            state,
            self.player_id,
            target,
            suspect_ids=set(self.memory.suspects.keys()),
        )

    def police_check(self, state: GameState) -> str:
        self._refresh_memory(state)
        raw = self._json_call(
            state,
            build_police_check_instruction(state, self.player_id),
            with_memory=True,
            temperature=0.45,
        )
        target = self._parse(raw, PoliceCheckAction, state).target_id
        return normalize_police_check(
            state,
            self.player_id,
            target,
            suspect_ids=set(self.memory.suspects.keys()),
        )

    def witch_save(self, state: GameState) -> bool:
        kill_target = state.current_night.kill_target
        victim_is_self = kill_target == self.player_id
        victim_name = (
            state.players[kill_target].display_name
            if kill_target and kill_target in state.players
            else "未知"
        )
        day = state.day_count
        alive_count = len([p for p in state.players.values() if p.alive])

        if victim_is_self and not state.witch_save_used:
            return True

        if alive_count <= 5 and not state.witch_save_used:
            save_advice = (
                f"今晚被刀的是【{victim_name}】。**当前已进入残局（存活 {alive_count} 人）**，"
                "解药留到最后一夜没意义了。如果他可能是关键好人（警察/已金水），"
                "**强烈建议救人**，否则狼人下夜继续刀好人会直接结束游戏。"
            )
        elif day == 1:
            save_advice = (
                f"今晚被刀的是【{victim_name}】。"
                "场上目前没有任何公开身份信息，你对他是否为关键身份（警察/好人中坚）一无所知。"
                "第一晚盲救意义有限；若救人则今晚不可再用毒药。"
                "除非你有私人理由认为他是关键角色，否则建议留药给后续更确定的时刻。"
            )
        else:
            save_advice = (
                f"今晚被刀的是【{victim_name}】。"
                "结合已知信息决定是否救人："
                "若他已公开跳警察/女巫且你判断为真，强烈建议救；"
                "若他是已被金水验证的好人，可以考虑救；"
                "若他是普通平民且后续还有更可能被刀的关键角色，可以留药。"
            )

        raw = self._json_call(
            state,
            f'你是女巫，{save_advice}输出 JSON：{{"use_save": true/false}}',
            with_memory=False,
            temperature=0.4,
        )
        return self._parse(raw, WitchSaveAction).use_save

    def witch_poison(self, state: GameState) -> tuple[bool, Optional[str]]:
        if state.witch_poison_used or state.current_night.witch_used_save:
            return False, None
        suspects = sorted(
            self.memory.suspects.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        suspect_hint = ""
        if suspects:
            top = suspects[0][0]
            suspect_hint = f"当前最可疑：{state.players[top].display_name}（{top}）。"
        raw = self._json_call(
            state,
            "你是女巫，今晚还可选择是否使用毒药（与解药同一晚不可同用，毒药整局仅 1 次）。"
            f"{suspect_hint}"
            '若不用毒输出 {"use_poison": false}；'
            '若用毒输出 {"use_poison": true, "target_id": "pX"}。',
            with_memory=False,
            temperature=0.45,
        )
        action = self._parse(raw, WitchPoisonAction)
        if not action.use_poison or not action.target_id:
            return False, None
        if action.target_id not in state.players or not state.players[action.target_id].alive:
            return False, None
        if action.target_id == self.player_id:
            return False, None
        return True, action.target_id

    def hunter_shot(self, state: GameState) -> str:
        suspects = sorted(
            self.memory.suspects.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        suspect_hint = ""
        if suspects:
            parts = [
                f"{state.players[pid].display_name}({pid})"
                for pid, _ in suspects[:3]
                if pid in state.players and state.players[pid].alive and pid != self.player_id
            ]
            if parts:
                suspect_hint = "当前最可疑：" + "、".join(parts) + "。"
        raw = self._json_call(
            state,
            "你是猎人，刚刚出局，现在必须开枪带走一名存活玩家。"
            f"{suspect_hint}"
            '输出 JSON：{"target_id": "pX"}。',
            with_memory=False,
            temperature=0.35,
        )
        action = self._parse(raw, HunterShotAction)
        if (
            action.target_id in state.players
            and state.players[action.target_id].alive
            and action.target_id != self.player_id
        ):
            return action.target_id
        candidates = [
            pid for pid, p in state.players.items()
            if p.alive and pid != self.player_id
        ]
        return candidates[0] if candidates else self.player_id

    def day_speech(self, state: GameState, *, round1: bool = False) -> str:
        self._refresh_memory(state)
        self._ensure_claim_plan(state)
        self._maybe_trigger_villager_bomb(state, round1=round1)
        hint = self._role_strategy_hint(state)
        hint_block = f"\n\n## 当前角色战术建议（仅你可见）\n{hint}" if hint else ""
        rebuttal_block = self._rebuttal_instruction(state)
        if round1:
            instruction = (
                "这是第一轮依次发言，请发表你的公开言论。先确认自己是谁，再结合结构化局面发言。"
                + rebuttal_block
                + hint_block
                + '\n输出 JSON：{"speech": "...", "internal_strategy": "可选内心策略"}'
            )
        else:
            instruction = (
                "请发表你的白天公开言论。先确认自己是谁，不要复读多数意见，要给出你的依据。"
                + rebuttal_block
                + hint_block
                + '\n输出 JSON：{"speech": "...", "internal_strategy": "可选内心策略"}'
            )
        raw_action = self._call_and_parse(
            DaySpeechAction,
            state,
            instruction,
            with_memory=True,
            temperature=0.65,
            max_tokens=520 if rebuttal_block else 420,
        )
        action = raw_action
        speech = self._sanitize_speech(action.speech, state)
        self._remember_position_from_text(state, speech)
        return speech

    def discussion_action(self, state: GameState) -> DiscussionAction:
        self._refresh_memory(state)
        self._ensure_claim_plan(state)
        self._maybe_trigger_villager_bomb(state, round1=False)
        ready = len(
            [pid for pid in state.vote_ready if pid in state.players and state.players[pid].alive]
        )
        alive = len([p for p in state.players.values() if p.alive])
        threshold = min(VOTE_READY_THRESHOLD, alive)
        hint = self._role_strategy_hint(state)
        hint_block = f"\n## 当前角色战术建议（仅你可见）\n{hint}\n" if hint else ""
        rebuttal_block = self._rebuttal_instruction(state)
        action = self._call_and_parse(
            DiscussionAction,
            state,
            (
                "自由讨论阶段，轮到你行动。你必须在 JSON 的 action 字段三选一：\n"
                "- speak：仅发言，不会计入申请投票\n"
                "- pass：过，本轮不发言\n"
                "- call_vote：申请进入投票（系统动作，会显示「XXX 申请进入投票」）\n"
                "重要：仅在 speech 里喊「投票」「申请投票」无效，必须选 action=call_vote。"
                "若想边说边申请投票，选 call_vote 并在 speech 里写发言内容。\n"
                f"当前已有 {ready}/{threshold} 人申请投票，达到 {threshold} 人后会进入放逐投票。\n"
                f"当前是第 {state.discussion_cycle}/{MAX_DISCUSSION_CYCLES} 轮讨论；若你已有明确立场且轮次>=2，优先 call_vote，不要反复犹豫。"
                f"若轮次>={MAX_DISCUSSION_CYCLES - 1}，必须尽量 call_vote 推进白天结算。\n"
                "选择前先确认：如果发言中出现你的名字，必须是在自辩或解释自己，不能像评价别人一样攻击自己。\n"
                + rebuttal_block
                + hint_block
                + '输出 JSON：{"action": "speak|pass|call_vote", "speech": "action=speak 或 call_vote 时填写"}'
            ),
            with_memory=True,
            temperature=0.65,
            max_tokens=520 if rebuttal_block else 420,
        )
        if action.speech:
            action.speech = self._sanitize_speech(action.speech, state)
            self._remember_position_from_text(state, action.speech)
        if action.action == "speak" and action.speech and self._speech_implies_call_vote(action.speech):
            return DiscussionAction(action="call_vote", speech=action.speech)
        return action

    def day_vote(self, state: GameState) -> tuple[str, str]:
        self._refresh_memory(state)
        action = self._call_and_parse(
            VoteAction,
            state,
            (
                "请投票放逐一名存活玩家。"
                "不能投自己。必须综合至少两类依据：已证实事实、Claims 板、投票历史、私有信息、发言矛盾。"
                "如果你是好人，避免投已被已揭晓真警察查验为好人的玩家；如果你是狼人，可以策略性带票但要自洽。"
                '输出 JSON：{"vote_target": "pX", "reason": "一句话理由（不公开）"}'
            ),
            with_memory=True,
            temperature=0.5,
            max_tokens=240,
        )
        target = action.vote_target
        if not self._is_valid_vote_target(state, target):
            target = self._fallback_vote_target(state)
        reason = action.reason or self._default_vote_reason(state, target)
        self.memory.last_position = f"投票给 {state.players[target].display_name}：{reason}"
        return target, reason

    def _build_user_content(
        self,
        state: GameState,
        instruction: str,
        *,
        with_memory: bool = False,
    ) -> str:
        stable = build_player_view_stable(state, self.player_id)
        dynamic = build_player_view_dynamic(state, self.player_id)
        parts = [stable, dynamic]
        if with_memory:
            memory_block = self._memory_block(state)
            if memory_block:
                parts.append(memory_block)
        parts.append("## 当前任务\n" + instruction)
        return "\n\n".join(parts)

    def _json_call(
        self,
        state: GameState,
        instruction: str,
        *,
        with_memory: bool = False,
        temperature: float = 0.7,
        max_tokens: Optional[int] = 200,
    ) -> str:
        messages = [
            build_cached_system_message(
                PLAYER_SYSTEM.format(persona=self.profile.persona)
            ),
            {
                "role": "user",
                "content": self._build_user_content(
                    state, instruction, with_memory=with_memory
                ),
            },
        ]
        return self.llm.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )

    def _try_parse_json(self, raw: str, model_cls):
        """尝试解析 raw 为 JSON；失败则做一次鲁棒提取再试一次。"""
        if not raw:
            return None
        try:
            return model_cls.model_validate(json.loads(raw))
        except (json.JSONDecodeError, ValidationError):
            pass
        extracted = _extract_json_object(raw)
        if not extracted or extracted == raw:
            return None
        try:
            return model_cls.model_validate(json.loads(extracted))
        except (json.JSONDecodeError, ValidationError):
            return None

    def _call_and_parse(
        self,
        model_cls,
        state: GameState,
        instruction: str,
        *,
        with_memory: bool = False,
        temperature: float = 0.7,
        max_tokens: Optional[int] = 300,
    ):
        """JSON 解析失败时重试一次（更宽 token、更低温度、追加严格 JSON 提示）。"""
        raw = self._json_call(
            state,
            instruction,
            with_memory=with_memory,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        parsed = self._try_parse_json(raw, model_cls)
        if parsed is not None:
            return parsed

        retry_max = max(max_tokens * 2 if max_tokens else 600, 600)
        retry_instruction = (
            instruction
            + "\n\n[系统提示] 上一次输出未通过 JSON 解析。请严格输出合法 JSON："
            "不要 markdown、不要解释、不要省略号，确保所有括号闭合，字符串内的双引号要转义。"
        )
        raw2 = self._json_call(
            state,
            retry_instruction,
            with_memory=with_memory,
            temperature=max(temperature - 0.2, 0.1),
            max_tokens=retry_max,
        )
        parsed = self._try_parse_json(raw2, model_cls)
        if parsed is not None:
            return parsed
        # 仍失败则交给原 fallback
        return self._parse(raw2 or raw, model_cls, state=state)


    def _parse(self, raw: str, model_cls, state: Optional[GameState] = None):
        parsed = self._try_parse_json(raw, model_cls)
        if parsed is not None:
            return parsed
        if model_cls is WitchSaveAction:
            return WitchSaveAction(use_save=False)
        if model_cls is DaySpeechAction:
            return DaySpeechAction(speech=self._placeholder_speech(state))
        if model_cls is WolfKillAction:
            if state is not None:
                return WolfKillAction(
                    target_id=pick_wolf_kill_fallback(
                        state,
                        self.player_id,
                        suspect_ids=set(self.memory.suspects.keys()),
                    )
                )
            return WolfKillAction(target_id="p1")
        if model_cls is PoliceCheckAction:
            if state is not None:
                return PoliceCheckAction(
                    target_id=pick_police_check_fallback(
                        state,
                        self.player_id,
                        suspect_ids=set(self.memory.suspects.keys()),
                    )
                )
            return PoliceCheckAction(target_id="p1")
        if model_cls is VoteAction:
            return VoteAction(vote_target="p1")
        if model_cls is DiscussionAction:
            # 与其默认 pass，不如默认 speak + 占位发言，避免观感像「全员划水」
            return DiscussionAction(
                action="speak",
                speech=self._placeholder_speech(state),
            )
        raise ValueError(f"无法解析 {model_cls.__name__} 的输出：{raw[:80]!r}")

    def _placeholder_speech(self, state: Optional[GameState]) -> str:
        """JSON 解析失败时的兜底发言。避免出现『我暂时没有更多想说的』的明显划水文案。"""
        name = self.profile.display_name
        if state is None:
            return f"我是{name}，先听听其他人的意见，再决定要不要表态。"
        day = state.day_count
        deaths = state.current_night.deaths if state.current_night else []
        if day <= 1 and not deaths:
            return (
                f"我是{name}，第一天信息有限，"
                "我想先听听神职跳不跳、有没有人冲第一波节奏，再判断站边。"
            )
        if deaths:
            dead_name = state.players[deaths[0]].display_name
            return (
                f"我是{name}，昨夜倒了{dead_name}，"
                "我会顺着这个刀口聊聊狼坑可能在哪，先听完一圈再具体归票。"
            )
        return (
            f"我是{name}，目前我倾向先把发言风格和投票动机理一理，"
            "再决定支持谁、怀疑谁，避免被节奏带偏。"
        )


    def _sanitize_speech(self, text: str, state: Optional[GameState] = None) -> str:
        banned = ["系统", "prompt", "JSON", "AI模型", "语言模型"]
        for word in banned:
            text = text.replace(word, "")
        text = self._strip_worst_rebuttal_phrases(text)
        text = text.strip() or "我先听听大家怎么说。"
        if state is None:
            return text
        if self._attacks_self(state, text):
            return self._self_defense_fallback(state)
        if STRICT_SPEECH_GUARDRAILS:
            if self._is_weak_rebuttal(state, text):
                return self._self_defense_fallback(state)
            if self._is_fake_rebuttal_template(state, text):
                return self._self_defense_fallback(state)
            if self._is_invalid_check_clarification(state, text):
                return self._self_defense_fallback(state)
        return text

    def _strip_worst_rebuttal_phrases(self, text: str) -> str:
        """轻量清理最差模板句，不整段替换。"""
        for phrase in (
            "你们几个质疑我",
            "我一个个回",
            "我一个个回应",
            "我逐一回应",
            "我依次回应",
            "——这个说法不成立",
            "请具体说哪句话有漏洞，我可以逐条解释",
        ):
            text = text.replace(phrase, "")
        return text

    def _memory_block(self, state: GameState) -> str:
        parts = ["## 你的持续记忆（仅你可见）"]
        if self.memory.trusted:
            parts.append(
                "- 暂信："
                + "、".join(
                    state.players[pid].display_name
                    for pid in self.memory.trusted
                    if pid in state.players
                )
            )
        if self.memory.suspects:
            suspects = [
                f"{state.players[pid].display_name}（{reason}）"
                for pid, reason in self.memory.suspects.items()
                if pid in state.players and state.players[pid].alive
            ]
            parts.append("- 怀疑：" + ("、".join(suspects) if suspects else "暂无"))
        else:
            parts.append("- 怀疑：暂无")
        if self.memory.last_position:
            parts.append(f"- 你上一轮立场：{self.memory.last_position}")
        if self.memory.regrets:
            parts.append("- 复盘教训：" + "；".join(self.memory.regrets[-3:]))
        challenge_block = format_pending_challenges(state, self.player_id)
        if challenge_block:
            parts.extend(["", challenge_block])
        return "\n".join(parts)

    def _view_with_memory(self, state: GameState) -> str:
        return (
            build_player_view_stable(state, self.player_id)
            + "\n\n"
            + build_player_view_dynamic(state, self.player_id)
            + "\n\n"
            + self._memory_block(state)
        )

    def _rebuttal_instruction(self, state: GameState) -> str:
        challenges = collect_mandatory_challenges(state, self.player_id, limit=2)
        if not challenges:
            return ""
        if STRICT_SPEECH_GUARDRAILS:
            names = "、".join(
                dict.fromkeys(state.players[ch.speaker_id].display_name for ch in challenges)
            )
            return (
                "\n\n## ⚠️ 回应质疑（硬指令）\n"
                f"待回应玩家（最多挑 1-2 个最关键的）：{names}。\n"
                "回应要求：引用对方具体原话或行为，并给出今天出/抬谁的立场。"
            )
        lines = ["\n\n## 可参考的质疑点（不必逐条回应，挑最关键的即可）"]
        for i, ch in enumerate(challenges, 1):
            accuser = state.players[ch.speaker_id].display_name
            lines.append(f"{i}. {accuser}：{ch.summary}")
        lines.append(
            "若这些点与你本轮发言相关，用自然口语解释即可；"
            "没被问到的不必主动澄清。"
        )
        return "\n".join(lines)

    def _is_weak_rebuttal(self, state: GameState, text: str) -> bool:
        """被 P0/P1 质疑时，若发言未回应任何质疑者且内容敷衍，视为无效发言。"""
        challenges = collect_mandatory_challenges(state, self.player_id)
        if not challenges:
            return False
        weak_phrases = (
            "再听听",
            "先观察",
            "没有特别",
            "信息太少",
            "不急着",
            "观望",
            "暂时没有",
            "多聊聊",
            "再分析",
        )
        if not any(p in text for p in weak_phrases):
            return False
        accuser_names = {
            state.players[ch.speaker_id].display_name
            for ch in challenges
            if ch.speaker_id in state.players
        }
        if any(name in text for name in accuser_names):
            return False
        rebuttal_keys = ("回应", "反驳", "澄清", "解释", "因为", "所以", "不对", "不成立", "验了", "查了", "救了")
        if any(k in text for k in rebuttal_keys):
            return False
        return True

    def _is_fake_rebuttal_template(self, state: GameState, text: str) -> bool:
        """检测模板式自辩/复读句式。"""
        hard_banned = (
            "一个个回",
            "逐一回应你们",
            "依次回应你们",
            "你们几个质疑我",
        )
        if any(m in text for m in hard_banned):
            return True

        challenges = collect_mandatory_challenges(state, self.player_id)
        if "误解了" in text:
            if not challenges:
                return True
            accuser_names = {
                state.players[ch.speaker_id].display_name
                for ch in challenges
                if ch.speaker_id in state.players
            }
            if not any(name in text for name in accuser_names):
                return True

        repeat_count = text.count("你说我发言前后矛盾") + text.count("你说我前后矛盾")
        if repeat_count >= 2:
            return True
        return False

    def _is_invalid_check_clarification(self, state: GameState, text: str) -> bool:
        """非警察/非悍跳警察不应围绕“我的验人声明”自辩。"""
        player = state.players[self.player_id]
        can_discuss_own_checks = player.role == "police" or self.memory.claim_plan == "wolf_fake_police"
        if can_discuss_own_checks:
            return False
        bad_markers = (
            "我之前说的验人",
            "我之前的验人",
            "我的验人",
            "验人结果",
            "验人声明",
            "不是真的查验",
            "不是警察查验",
            "不是警察验的",
        )
        return any(marker in text for marker in bad_markers)

    def _public_role_label(self, player_role: str) -> str:
        """公开自辩身份：狼人不能把真实身份说出口。"""
        if player_role != "wolf":
            return ROLE_LABELS[player_role]
        if self.memory.claim_plan == "wolf_fake_police":
            return "警察"
        if self.memory.claim_plan == "wolf_fake_witch":
            return "女巫"
        return "平民"

    def _refresh_memory(self, state: GameState) -> None:
        player = state.players[self.player_id]
        if player.role == "wolf":
            for p in state.players.values():
                if p.role == "wolf" and p.player_id != self.player_id and p.alive:
                    self.memory.trusted.add(p.player_id)
        if player.role == "police":
            for target_id, role in state.police_checks.items():
                if role == "wolf":
                    self.memory.suspects[target_id] = "我的查验结果是狼人"
                else:
                    self.memory.trusted.add(target_id)

        for claim in state.public_claims:
            if claim.claim_type == "role" and claim.role:
                self.memory.role_claims_seen[claim.speaker_id] = ROLE_LABELS[claim.role]
            if claim.claim_type in ("accuse", "nominate") and claim.target_id and claim.target_id != self.player_id:
                self.memory.suspects.setdefault(claim.target_id, "被公开质疑或归票")
            if claim.claim_type == "check" and claim.result == "good" and claim.target_id:
                self.memory.trusted.add(claim.target_id)
            if claim.claim_type == "check" and claim.result == "wolf" and claim.target_id:
                self.memory.suspects[claim.target_id] = "被声称查杀"

        for p in state.players.values():
            if not p.alive and p.role != "wolf" and f"错出{p.display_name}" not in self.memory.regrets:
                self.memory.regrets.append(f"错出{p.display_name}会削弱好人阵营，后续要重看带票者")

    def _remember_position_from_text(self, state: GameState, text: str) -> None:
        for pid, player in state.players.items():
            if pid == self.player_id or not player.alive:
                continue
            if player.display_name in text and any(k in text for k in ("怀疑", "可疑", "先出", "投", "归票")):
                self.memory.last_position = f"公开怀疑/讨论 {player.display_name}"
                return

    def _attacks_self(self, state: GameState, text: str) -> bool:
        """仅拦截明确建议放逐自己的发言（不含回应/解释语境）。"""
        name = state.players[self.player_id].display_name
        if name not in text:
            return False
        if any(k in text for k in ("回应", "解释一下", "我澄清", "我不认", "我的回应")):
            return False
        nominate_patterns = (
            f"出{name}",
            f"投{name}",
            f"先出{name}",
            f"先投{name}",
            f"今天出{name}",
            f"今天投{name}",
            f"归票{name}",
            f"必须出{name}",
            f"全票出{name}",
        )
        return any(pattern in text for pattern in nominate_patterns)

    def _self_defense_fallback(self, state: GameState) -> str:
        """仅在明确自刀/自投等硬错误时兜底，避免拼接 snippet 产生乱码。"""
        player = state.players[self.player_id]
        role = self._public_role_label(player.role)

        if player.role == "police" and state.night_history:
            checks = [
                f"第{r.day}夜验了{state.players[r.police_check_target].display_name}→"
                f"{'狼' if r.police_check_result == 'wolf' else '好人'}"
                for r in state.night_history
                if r.police_check_target
            ]
            if checks:
                return (
                    f"我先澄清：我是真警察，验人记录是{'；'.join(checks)}。"
                    "今天不会跟票出自己，请结合已揭晓身份判断我说的是否一致。"
                )

        if player.role == "witch":
            if state.witch_save_used:
                for r in state.night_history:
                    if r.witch_used_save and r.witch_save_target:
                        t = state.players[r.witch_save_target].display_name
                        return (
                            f"我先澄清：我是女巫，第{r.day}夜救了{t}，解药已用完。"
                            "今天不会跟票出自己。"
                        )
            return "我先澄清：我是女巫，今天不会跟票出自己。有质疑请直接问用药或站边。"

        return (
            f"我先澄清：我是{role}，今天不会跟票出自己。"
            "如果要出我，请把具体依据说清楚。"
        )

    def _is_valid_vote_target(self, state: GameState, target_id: str) -> bool:
        return target_id in state.players and state.players[target_id].alive and target_id != self.player_id

    def _fallback_vote_target(self, state: GameState) -> str:
        suspects = [pid for pid in self.memory.suspects if self._is_valid_vote_target(state, pid)]
        if suspects:
            return suspects[0]
        candidates = [pid for pid, p in state.players.items() if p.alive and pid != self.player_id]
        return candidates[0] if candidates else self.player_id

    def _default_vote_reason(self, state: GameState, target_id: str) -> str:
        if target_id in self.memory.suspects:
            return self.memory.suspects[target_id]
        target = state.players[target_id].display_name
        return f"综合 Claims 板和发言矛盾，当前最怀疑{target}"

    def _role_strategy_hint(self, state: GameState) -> str:
        """根据当前角色 + 抽签出的策略剧本，返回硬指令式战术提示（私有）。"""
        player = state.players[self.player_id]
        role = player.role
        day = state.day_count
        plan = self.memory.claim_plan
        hints: list[str] = []

        police_claims = [
            c for c in state.public_claims
            if c.claim_type == "role" and c.role == "police"
        ]
        witch_claims = [
            c for c in state.public_claims
            if c.claim_type == "role" and c.role == "witch"
        ]

        endgame_hint = self._endgame_hint(state)
        if endgame_hint:
            hints.append(endgame_hint)

        if self.memory.bomb_active and not self.memory.bomb_withdrew:
            hints.append(self._villager_bomb_active_hint(state))
        elif self.memory.bomb_active and self.memory.bomb_withdrew:
            hints.append(
                "【炸身份-退水】上一轮你刚假跳警察炸身份过，这一轮必须明确说："
                "「我刚才是平民炸身份的，我其实是平民」，不要含糊。"
                "退水后转回平民视角发言，不要再坚持假身份。"
            )

        if endgame_hint:
            return "\n".join(h for h in hints if h)

        if role == "wolf":
            hints.append(self._wolf_plan_hint(state, plan, day, police_claims))
            teammate_names = [
                state.players[p.player_id].display_name
                for p in state.players.values()
                if p.role == "wolf" and p.player_id != self.player_id and p.alive
            ]
            if teammate_names:
                hints.append(
                    f"你的狼队友是{'/'.join(teammate_names)}。"
                    "配合时不要同时攻击同一个明显的好人，避免暴露联动；"
                    "队友被怀疑时可以背书但要克制。"
                )

        elif role == "police":
            hints.append(self._police_plan_hint(state, plan, day, police_claims))

        elif role == "witch":
            hints.append(self._witch_plan_hint(state, plan, day, police_claims, witch_claims))
            if state.witch_save_used:
                hints.append("你的解药已用完；若毒药还在，可在未用解药的夜晚毒杀高嫌疑目标。")
            if state.witch_poison_used:
                hints.append("你的毒药已用完。")
            elif not state.current_night.witch_used_save:
                hints.append("毒药尚未使用；若今晚不用解药，可考虑毒杀高嫌疑目标（解药与毒药不可同夜使用）。")

        elif role == "hunter":
            hints.append(
                "你是猎人，有一杆枪：被狼刀或白天放逐时可带走一人（被女巫毒杀不可开枪）。"
                "白天发言不必刻意暴露身份，但可适度暗示「我有能力带走狼」。"
            )

        elif role == "villager":
            if not self.memory.bomb_active:
                hints.append(self._villager_normal_hint(state, day, police_claims))

        return "\n".join(h for h in hints if h)

    def _wolf_plan_hint(
        self,
        state: GameState,
        plan: Optional[str],
        day: int,
        police_claims: list,
    ) -> str:
        if plan == "wolf_fake_police":
            return self._wolf_fake_police_hint(state, day, police_claims)
        if plan == "wolf_fake_witch":
            return self._wolf_fake_witch_hint(state, day)
        return self._wolf_lurk_hint(state, day, police_claims)

    def _wolf_fake_police_hint(self, state: GameState, day: int, police_claims: list) -> str:
        target_id = self.memory.fake_check_target_id
        target_name = (
            state.players[target_id].display_name
            if target_id and target_id in state.players
            else "（待定）"
        )
        result_label = "好人（金水）" if self.memory.fake_check_result == "good" else "狼人（查杀）"
        not_jumped_yet = not any(
            c.speaker_id == self.player_id and c.role == "police"
            for c in state.public_claims
        )

        teammate_names = [
            state.players[p.player_id].display_name
            for p in state.players.values()
            if p.role == "wolf" and p.player_id != self.player_id and p.alive
        ]
        teammate_warning = (
            f"**最重要的硬约束：绝对不能查杀你的狼队友{'、'.join(teammate_names)}！** "
            "查杀队友等于自爆狼坑，让好人直接出狼。"
            "所有『新一夜的查验』结果必须指向**真好人**——金水放好人是上策，查杀也只能查杀真好人。"
            if teammate_names else ""
        )

        if day == 1 and not_jumped_yet:
            return (
                "【本局假跳剧本（硬指令）】你是狼人，但本局你已决定**悍跳警察**。"
                f"第 1 天发言时**必须**自报警察身份，并公开你昨晚的『查验』："
                f"目标=【{target_name}】，结果=【{result_label}】。"
                "用合理语气解释为什么验他（如『他第一轮发言看着稳，我先放心他』）。"
                "**绝不要暴露你是狼人**，也不要说『我假跳』『我是狼』。"
                "被对跳时坚持身份，给对方制造压力；被多人围攻可以咬一个目标转移焦点。"
                + teammate_warning
            )
        if not_jumped_yet and day >= 2:
            return (
                "【假跳警察剧本】你计划的第 1 天悍跳警察机会已过，现在再跳容易被识破。"
                "可以根据局面：1) 顺势退到『其实我是平民，第一天看大家划水才没说』；"
                "2) 或继续装成默默观察的好人。"
            )
        return (
            "【假跳警察-维持】你已跳过警察身份。这一轮继续以警察视角发言：分析场上玩家、"
            "推动出票方向（最好把火力引到一个真好人身上）。"
            "若有人对跳警察，要立刻反击对方的逻辑漏洞，**绝不能改口**。"
            "若局势完全压不住，可以咬牙退到平民（『我只是想测试反应』），但只是最后手段。"
            + teammate_warning
        )

    def _wolf_fake_witch_hint(self, state: GameState, day: int) -> str:
        real_witch_alive = any(
            p.role == "witch" and p.alive for p in state.players.values()
        )
        not_jumped_yet = not any(
            c.speaker_id == self.player_id and c.role == "witch"
            for c in state.public_claims
        )
        existing_witch_claims = [
            c for c in state.public_claims
            if c.claim_type == "role" and c.role == "witch"
        ]
        peaceful_nights = sum(
            1 for r in state.night_history if r.kill_target and not r.deaths
        )
        had_peaceful = peaceful_nights > 0

        if real_witch_alive and not existing_witch_claims:
            return (
                "【伺机悍跳女巫剧本】你是狼人，已计划在合适时机假跳女巫。"
                "**当前真女巫仍存活且未跳身份，现在跳风险极大（会被对跳）**，"
                "本轮请潜伏装平民。等真女巫死亡公告出现，或有人先跳女巫被怀疑时再跳。"
            )
        if not_jumped_yet and not had_peaceful:
            return (
                "【放弃悍跳女巫（硬约束）】场上**从未出现过平安夜**，"
                "意味着【女巫从未使用过解药】。如果你现在跳女巫并说『没药了』或『救过人』，"
                "马上会被法官简报里的客观事实戳穿——这是逻辑硬伤。"
                "**本局放弃悍跳女巫剧本，改为潜伏装平民**。"
                "公开身份报『我是平民』，避免自爆。"
            )
        if not_jumped_yet and had_peaceful:
            return (
                "【悍跳女巫执行】场上出现过平安夜，说明女巫确实用过药，你的故事可以自洽。"
                "本轮自报『我是女巫』，并编一个与平安夜对应的解药故事（"
                "比如『第 X 夜我救了 Y，所以那晚平安』）。"
                "**绝不能暴露你是狼**，被对跳时坚持立场。"
            )
        return (
            "【假跳女巫-维持】你已跳女巫身份。继续以女巫视角发言，主动指认场上『可疑的狼』"
            "（实际上把好人往出推）。被质疑时维持身份的细节自洽。"
        )

    def _wolf_lurk_hint(self, state: GameState, day: int, police_claims: list) -> str:
        if police_claims:
            return (
                "【潜伏剧本】你是狼人，本局选择**装平民潜伏**。"
                "已有人跳警察，你可以：1) 顺势支持跳警察者（如果是狼队友）；"
                "2) 质疑跳警察者（如果是真警察），但语气要像合理怀疑而非狼跳；"
                "3) 低调发言，避免成为焦点。**记住你的公开身份是平民，不要主动跳神职**。"
            )
        return (
            "【潜伏剧本】你是狼人，本局**装平民潜伏**。"
            "公开身份报『我是平民』，发言要像普通好人——分析局面、表达怀疑、跟着大流走。"
            "**绝不主动跳警察/女巫**。可以适度怀疑某人，但不要锁人太死避免暴露。"
        )

    def _police_plan_hint(
        self,
        state: GameState,
        plan: Optional[str],
        day: int,
        police_claims: list,
    ) -> str:
        wolf_findings = [tid for tid, r in state.police_checks.items() if r == "wolf"]
        good_findings = [tid for tid, r in state.police_checks.items() if r != "wolf"]
        already_jumped = any(
            c.speaker_id == self.player_id and c.role == "police"
            for c in state.public_claims
        )
        others_police = [
            c for c in police_claims if c.speaker_id != self.player_id
        ]
        other_claimant_names = "、".join(
            state.players[c.speaker_id].display_name
            for c in others_police
            if c.speaker_id in state.players
        )

        if wolf_findings:
            names = "、".join(
                state.players[tid].display_name for tid in wolf_findings if tid in state.players
            )
            return (
                f"⚡ 你已查出狼人：{names}。**必须本轮跳警察身份并宣布查杀**——"
                "有查杀不对跳等于把胜负送给狼人。推动好人出票，不要继续潜伏。"
            )

        if already_jumped:
            return (
                "你已跳警察身份。继续以警察视角分析局面，**警惕假跳警察的狼人对跳你**。"
                "对跳出现时要冷静拆对方逻辑，不要乱了阵脚。"
            )

        good_names = "、".join(
            state.players[tid].display_name for tid in good_findings if tid in state.players
        ) or "（无）"

        if plan == "police_lurk_under_fake_jump" and not already_jumped:
            return (
                "【暗推剧本】你是真警察，场上已有人跳警"
                + (f"（{other_claimant_names}）" if other_claimant_names else "")
                + "，本局选择**先不对跳**。"
                f"你目前验到的好人：{good_names}，这笔信息先藏在心里。"
                "本轮继续报『平民』，或只做逻辑发言："
                "1) 拆假警的验人动机、警徽流、站队联动；"
                "2) 观察谁在帮跳警者冲票；"
                "3) 若怀疑对方是炸身份平民，等其退水再决定是否跳。"
                "**不要说『我是警察』或『我验了谁』**。"
                "Day 2 拿到第二晚验人后再跳，往往比 Day 1 立刻对跳更稳。"
                "只有残局、或假警要把明显好人冲出去时，才考虑提前对跳。"
            )

        if plan == "police_fake_villager" and not already_jumped:
            if others_police:
                return (
                    "【潜伏剧本】你是真警察，"
                    + (f"{other_claimant_names} 已跳警，" if other_claimant_names else "")
                    + "你选择**先不对跳**。"
                    f"公开报『我是平民』，心里记住金水：{good_names}。"
                    "用平民视角质疑假警：验人理由是否牵强、是否留警徽流、谁在帮他冲票。"
                    "**不要暴露自己是警察**。"
                )
            if day == 1:
                return (
                    "【假跳平民剧本】你是真警察，且今晚验出的全是好人。"
                    f"你已决定**第 1 天先假跳平民潜伏**（避免狼人首夜刀你），明天再跳警察。"
                    f"今天公开身份报『我是平民』，但**心里记住你的金水**：{good_names}。"
                    "如果场上有人假跳警察，你可以质疑他但不要直接对跳。"
                )

        if plan == "police_normal" and others_police and not already_jumped:
            return (
                "【对跳剧本（可选）】你是真警察，"
                + (f"场上 {other_claimant_names} 已跳警。" if other_claimant_names else "")
                + f"你验了 {good_names} 是好人。"
                "你可以选择现在对跳，也可以先听一轮、只用逻辑拆假警——两种都合理。"
                "若对跳：报金水并指出假警漏洞；若不对跳：继续报平民，保留到第二晚再跳。"
                "**不要机械地『第二个跳警察』**，按局面选最稳的方案。"
            )

        if good_findings and not already_jumped and not others_police:
            return (
                f"你已验证好人：{good_names}。可以跳出警察身份并为他们背书，"
                "也可以先报平民潜伏一轮（尤其首夜只有一张金水时）。"
            )

        return "你是警察，还未验人或没有有效信息。白天可先观察，不必为了跳而跳。"

    def _witch_plan_hint(
        self,
        state: GameState,
        plan: Optional[str],
        day: int,
        police_claims: list,
        witch_claims: list,
    ) -> str:
        already_jumped = any(
            c.speaker_id == self.player_id and c.role == "witch"
            for c in state.public_claims
        )
        fake_witch = [c for c in witch_claims if c.speaker_id != self.player_id]

        if fake_witch:
            return (
                f"⚠️ 场上已有人自称女巫但**那不是你**——他在假跳！"
                "你应该立刻跳出来对跳，公开你的真实身份并戳穿对方（"
                "比如『他说他第一晚救了人，但我才是真的女巫，刀口是 X，我用药/没用药』）。"
            )

        if plan == "witch_lurk":
            if len(police_claims) >= 2:
                claimants = "、".join(
                    state.players[c.speaker_id].display_name
                    for c in police_claims if c.speaker_id in state.players
                )
                return (
                    "【潜伏女巫剧本】场上已出现警察对跳（"
                    f"{claimants}），其中必有狼悍跳。"
                    "你是真女巫，**可以考虑**站出来选边或公开用药信息，"
                    "但**不必须**立刻跳女巫——若刀口/用药尚不确定，继续报平民也可。"
                    "若真警察被冤出，次日再跳往往更安全。"
                )
            if police_claims:
                claimants = "、".join(
                    state.players[c.speaker_id].display_name
                    for c in police_claims if c.speaker_id in state.players
                )
                return (
                    "【潜伏女巫剧本】你是真女巫，本局选择潜伏报『平民』。"
                    f"已有{claimants}跳警察——你可以**心里**判断他是否可信，"
                    "但**公开身份继续报平民**，不要跳女巫暴露自己。"
                    "若真警察被刀且你确定他是真的，明天可以考虑站出来。"
                )
            return (
                "【潜伏女巫剧本】你是真女巫，本局**潜伏报平民**。"
                "公开身份报『我是平民』，**不要主动跳女巫**。"
                "可以分析局面、推动讨论，但身份要藏好。"
            )

        if plan == "witch_jump_early" and not already_jumped:
            return (
                "【主动跳女巫剧本】你是真女巫，本局已决定**主动跳出来引导局面**。"
                "公开自报『我是女巫』，并说明你昨晚的救人决策（救了/没救，理由要合理）。"
                "目的是：1) 给真警察背书；2) 让狼人不敢轻易刀你；3) 推动好人投票方向。"
            )

        if already_jumped:
            return (
                "你已跳女巫身份。继续以女巫视角发言，**警惕狼人对跳女巫**。"
                "若有人对跳要立刻戳穿对方的细节漏洞。"
            )

        return ""

    def _villager_normal_hint(
        self,
        state: GameState,
        day: int,
        police_claims: list,
    ) -> str:
        hints: list[str] = []
        if police_claims:
            claimants = [
                state.players[c.speaker_id].display_name
                for c in police_claims if c.speaker_id in state.players
            ]
            if len(claimants) >= 2:
                hints.append(
                    f"⚠️ 场上有 {len(claimants)} 人跳警察（{'、'.join(claimants)}），出现对跳！"
                    "你是平民，要冷静分析两人发言逻辑找出谁是真警察，"
                    "**避免无脑跟票**。听双方查验、看哪边逻辑更扎实。"
                )
            else:
                hints.append(
                    f"已有{claimants[0]}跳警察。你是平民，可以选择信任或质疑——"
                    "但要基于发言逻辑而非情绪。"
                )
        else:
            hints.append(
                "目前没有人跳警察。你是平民，"
                "**不要轻易假跳神职**（除非系统指示你炸身份），"
                "可以推动其他人跳身份，或分析昨夜刀口推理狼坑位。"
            )
        if day >= 2:
            hints.append(
                "已经到第 2 天以上，场上信息应该足够了，不要以『信息太少』为由拖延，"
                "要给出明确的怀疑对象或投票方向。"
            )
        return "\n".join(hints)

    def _endgame_hint(self, state: GameState) -> str:
        """残局（存活 <= 4）时给所有玩家加压：神职必须漏头、平民必须果断、狼人必须冒险。"""
        alive = [p for p in state.players.values() if p.alive]
        alive_count = len(alive)
        if alive_count > 4:
            return ""

        player = state.players[self.player_id]
        role = player.role
        alive_wolves = sum(1 for p in alive if p.role == "wolf")
        alive_goods = alive_count - alive_wolves

        lines = [
            f"⚠️【残局警告（存活 {alive_count}：好 {alive_goods}，狼 {alive_wolves}）】",
            "**这是决定胜负的最后阶段，藏神职已无意义**。继续犹豫会直接输掉游戏。",
        ]

        if role == "police":
            checks = [
                f"第{r.day}夜 {state.players[r.police_check_target].display_name}→"
                f"{'狼' if r.police_check_result == 'wolf' else '好人'}"
                for r in state.night_history
                if r.police_check_target
            ]
            checks_str = "；".join(checks) if checks else "（暂无）"
            lines.append(
                f"你是警察。**必须本轮立刻公开完整验人史**：{checks_str}。"
                "明确告诉大家『我前几夜验了 X→好人/狼』，然后给出投谁的明确指令。"
                "继续含糊『再听听』就是把游戏送了。"
            )
        elif role == "witch":
            save_record = None
            for r in state.night_history:
                if r.witch_used_save and r.witch_save_target:
                    save_record = (r.day, state.players[r.witch_save_target].display_name)
                    break
            save_str = (
                f"我第 {save_record[0]} 夜救过 {save_record[1]}"
                if save_record
                else "我从未使用过解药"
            )
            lines.append(
                f"你是女巫。**必须本轮立刻跳出来公开身份**，"
                f"并交代解药状态：『{save_str}』。"
                "若场上有真警察跳了，必须主动站队为他背书；"
                "若有狼悍跳警察，必须戳穿对方。"
                "**继续潜伏 = 自杀**。"
            )
        elif role == "villager":
            lines.append(
                "你是平民。残局信息已经压缩到极致，**必须果断站队并申请投票**——"
                "听完神职发言后选一边，给出明确的怀疑+投票方向，绝不要再说『再听听』。"
            )
        elif role == "wolf":
            lines.append(
                "你是狼人，已经到残局。**必须主动制造混乱**——"
                "可以悍跳/反咬/带节奏让好人投错。"
                "若你和神职 1 v 1，可以悍跳对方的神职身份做最后一搏。"
            )

        return "\n".join(lines)

    def _villager_bomb_active_hint(self, state: GameState) -> str:
        target_id = self.memory.fake_check_target_id
        target_name = (
            state.players[target_id].display_name
            if target_id and target_id in state.players
            else "（场上发言最划水的玩家）"
        )
        return (
            "【炸身份-本轮执行】你是平民，但本轮被选中炸身份！"
            "**这一轮发言必须自报『我是警察』并报查杀**："
            f"昨晚『查』了【{target_name}】是狼人。"
            "目的：逼真狼人或其他假警察露头。**这只是一轮的战术行为**，"
            "下一轮发言时必须立刻明确退水说『我刚才是平民炸身份的』。"
            "**绝不能持续假装警察，否则会被当成狼打**。"
            "理由可以是『大家都划水我想测试谁敢对跳』之类。"
        )

    # ------------------------------------------------------------------
    # 策略抽签
    # ------------------------------------------------------------------
    def _ensure_claim_plan(self, state: GameState) -> None:
        """每次发言前确认本 Agent 的剧本已初始化。"""
        player = state.players[self.player_id]
        if not player.alive or player.is_human:
            return

        if player.role == "wolf":
            self._roll_wolf_plan(state)
        elif player.role == "police":
            self._roll_police_plan(state)
        elif player.role == "witch":
            self._roll_witch_plan(state)

        self._ensure_villager_bomb_decision(state)

    def _roll_wolf_plan(self, state: GameState) -> None:
        if self.memory.claim_plan is not None:
            return

        existing_plans = state.wolf_team_plans
        teammate_has_fake_police = any(
            plan == "wolf_fake_police" for plan in existing_plans.values()
        )

        aggression = self.profile.claim_aggression
        if teammate_has_fake_police:
            fake_police_p = min(0.10 * aggression, 0.20)
            fake_witch_p = min(0.20 * aggression, 0.35)
        else:
            fake_police_p = min(0.60 * aggression, 0.85)
            fake_witch_p = min(0.15 * aggression, 0.30)

        r = random.random()
        if r < fake_police_p:
            self.memory.claim_plan = "wolf_fake_police"
            self._init_wolf_fake_check(state)
        elif r < fake_police_p + fake_witch_p:
            self.memory.claim_plan = "wolf_fake_witch"
        else:
            self.memory.claim_plan = "wolf_lurk"

        state.wolf_team_plans[self.player_id] = self.memory.claim_plan

    def _init_wolf_fake_check(self, state: GameState) -> None:
        """为悍跳警察的狼人准备一个假查验目标和结果。"""
        candidates = [
            p.player_id for p in state.players.values()
            if p.alive and p.role != "wolf" and p.player_id != self.player_id
        ]
        if not candidates:
            return
        self.memory.fake_check_target_id = random.choice(candidates)
        self.memory.fake_check_result = "good" if random.random() < 0.55 else "wolf"

    def _roll_police_plan(self, state: GameState) -> None:
        if self.memory.claim_plan is not None:
            return
        if not state.police_checks:
            return
        if any(r == "wolf" for r in state.police_checks.values()):
            self.memory.claim_plan = "police_jump_with_wolf"
            return

        police_claims = [
            c for c in state.public_claims
            if c.claim_type == "role" and c.role == "police"
        ]
        others_police = [
            c for c in police_claims if c.speaker_id != self.player_id
        ]
        if others_police:
            # 有人先跳警时：多数剧本选择不对跳，避免「假警+真警」同质化双跳
            r = random.random()
            if r < 0.50:
                self.memory.claim_plan = "police_lurk_under_fake_jump"
            elif r < 0.75:
                self.memory.claim_plan = "police_fake_villager"
            else:
                self.memory.claim_plan = "police_normal"
            return

        aggression = self.profile.claim_aggression
        if random.random() < 0.50 * aggression:
            self.memory.claim_plan = "police_fake_villager"
        else:
            self.memory.claim_plan = "police_normal"

    def _roll_witch_plan(self, state: GameState) -> None:
        if self.memory.claim_plan is not None:
            return
        aggression = self.profile.claim_aggression
        if random.random() < 0.3 * aggression:
            self.memory.claim_plan = "witch_jump_early"
        else:
            self.memory.claim_plan = "witch_lurk"

    def _ensure_villager_bomb_decision(self, state: GameState) -> None:
        """在第 1 天的某个时刻，决定本局是否有平民炸身份、由谁炸。"""
        if state.villager_bomb_decided:
            return
        if state.day_count != 1:
            return

        bomb_candidates = sorted(
            [
                p for p in state.players.values()
                if p.alive and p.role == "villager" and not p.is_human
            ],
            key=lambda p: p.seat,
        )
        if not bomb_candidates:
            state.villager_bomb_decided = True
            return

        if random.random() < 0.3:
            from werewolf.config import PLAYER_PROFILES
            weights = [
                PLAYER_PROFILES[p.player_id].claim_aggression for p in bomb_candidates
            ]
            chosen = random.choices(bomb_candidates, weights=weights, k=1)[0]
            state.villager_bomb_assigned = chosen.player_id

        state.villager_bomb_decided = True

    def _maybe_trigger_villager_bomb(self, state: GameState, *, round1: bool) -> None:
        """若被指派炸身份且触发条件满足，激活本轮炸身份。"""
        player = state.players[self.player_id]
        if player.role != "villager" or not player.alive or player.is_human:
            return
        if state.villager_bomb_used:
            if self.memory.bomb_active and not self.memory.bomb_withdrew:
                self.memory.bomb_withdrew = True
            return
        if state.villager_bomb_assigned != self.player_id:
            return
        if self.memory.bomb_active:
            return

        if not self._villager_bomb_conditions_met(state, round1=round1):
            return

        self._activate_villager_bomb(state)

    def _villager_bomb_conditions_met(self, state: GameState, *, round1: bool) -> bool:
        """三个触发条件之一满足即可。"""
        police_claims = [
            c for c in state.public_claims
            if c.claim_type == "role" and c.role == "police"
        ]
        villager_claims = [
            c for c in state.public_claims
            if c.claim_type == "role" and c.role == "villager"
        ]

        if not round1 and not police_claims and len(villager_claims) >= 4:
            return True
        if len({c.speaker_id for c in police_claims}) >= 2:
            return True
        return False

    def _activate_villager_bomb(self, state: GameState) -> None:
        candidates = [
            p.player_id for p in state.players.values()
            if p.alive and p.player_id != self.player_id and not p.is_human
        ]
        if not candidates:
            return
        self.memory.bomb_active = True
        self.memory.fake_check_target_id = random.choice(candidates)
        self.memory.fake_check_result = "wolf"
        state.villager_bomb_used = True

    @staticmethod
    def _speech_implies_call_vote(text: str) -> bool:
        """发言里明确喊「申请投票」时，补偿 LLM 常选 speak 的问题。"""
        neg = ("不要投票", "别投票", "先别投", "不急着投票", "不建议投票")
        if any(n in text for n in neg):
            return False
        keys = (
            "申请投票",
            "申请进入投票",
            "赶紧投票",
            "开始投票",
            "直接投票",
            "请大家投票",
            "可以投票",
            "建议大家投票",
            "先投一个",
            "先投票",
            "现在投票",
            "进入投票",
        )
        return any(k in text for k in keys)
