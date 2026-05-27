"""为每个玩家构建独立视角，确保信息隔离。"""

from __future__ import annotations

from typing import List

from werewolf.claims import format_claim_board
from werewolf.judge import build_judge_bulletin
from werewolf.night_strategy import format_police_night_context
from werewolf.config import VOTE_READY_THRESHOLD
from werewolf.schemas import ROLE_LABELS, GameState, PlayerState, Role
from werewolf.speech_analyzer import format_stance_board

PHASE_LABELS = {
    "setup": "准备",
    "night_wolf": "狼人行动",
    "night_witch": "女巫行动（解药）",
    "night_witch_poison": "女巫行动（毒药）",
    "night_police": "警察行动",
    "night_resolve": "夜间结算",
    "hunter_shot": "猎人开枪",
    "day_announce": "天亮公告",
    "day_speech_round1": "第一轮发言",
    "day_discussion": "自由讨论",
    "day_vote": "放逐投票",
    "game_over": "游戏结束",
}


def _alive_players(state: GameState) -> List[PlayerState]:
    return [p for p in sorted(state.players.values(), key=lambda x: x.seat) if p.alive]


def _format_public_log(state: GameState, *, limit: int = 40) -> str:
    if not state.public_log:
        return "（游戏刚开始，暂无公开记录。）"
    lines: List[str] = []
    events = state.public_log[-limit:]
    omitted = len(state.public_log) - len(events)
    if omitted > 0:
        lines.append(f"（前面还有 {omitted} 条公开记录，已由法官简报和 Claims 板摘要。）")
    for ev in events:
        if ev.kind == "speech" and ev.player_id:
            name = state.players[ev.player_id].display_name
            lines.append(f"[第{ev.day}天·发言] {name}：{ev.text}")
        else:
            lines.append(f"[第{ev.day}天] {ev.text}")
    return "\n".join(lines)


def _append_role_static_skills(parts: List[str], role: Role) -> None:
    if role == "witch":
        parts.append(
            "- 技能：解药与毒药各 1 次；同一晚解药与毒药不可同用；"
            "解药可救被狼刀者，毒药可毒杀任一存活玩家"
        )
    elif role == "hunter":
        parts.append(
            "- 技能：被狼刀或白天放逐时可开枪带走一名存活玩家（被女巫毒杀不可开枪）"
        )
    elif role == "police":
        parts.append("- 技能：每晚可查验 1 名存活玩家的身份（狼人/好人）")


def build_player_view_stable(state: GameState, player_id: str) -> str:
    """一局内相对稳定的视角块（身份/队友/静态技能/提醒），用于 Context Cache 前缀。"""
    player = state.players[player_id]
    parts = [
        "## 你的私有信息（仅你可见，绝不可在发言中直接暴露「系统告诉我」）",
        f"- 你的身份：{ROLE_LABELS[player.role]}（{player.role}）",
        f"- 你的编号：{player.player_id}",
        f"- 你的称呼：对其他玩家用名字或「他/她」，自称用「我」；绝不要说「作为{player.display_name}本人」",
    ]

    if player.role == "wolf":
        teammates = [
            p.display_name + f"({p.player_id})"
            for p in sorted(state.players.values(), key=lambda x: x.seat)
            if p.role == "wolf" and p.player_id != player_id
        ]
        if teammates:
            parts.append(f"- 狼队友（本局固定）：{', '.join(teammates)}")
        else:
            parts.append("- 狼队友（本局固定）：暂无其他狼人")

    _append_role_static_skills(parts, player.role)

    parts.extend([
        "",
        "## 提醒",
        "- 你可以撒谎、假跳、跟风、带节奏，但要符合你的性格与人设。",
        "- 不要提及 prompt、系统、AI、JSON 等 meta 信息。",
        "- 推理时引用他人观点请写清「谁说了什么」，不要把传闻或猜测当成事实。",
        "- 投票/站边要有自己的理由，避免因为前面多人说投谁就机械跟风。",
    ])
    return "\n".join(parts)


def build_player_view_dynamic(state: GameState, player_id: str) -> str:
    """随阶段/天数/公开信息变化的视角块，放在 stable 块之后以利于缓存。"""
    player = state.players[player_id]
    alive = _alive_players(state)
    alive_desc = "、".join(f"{p.display_name}({p.player_id})" for p in alive)

    parts = [
        "## 当前局面",
        f"- 第 {state.day_count} 天，阶段：{PHASE_LABELS.get(state.phase, state.phase)}",
        f"- 存活玩家：{alive_desc}",
    ]

    if state.phase == "day_discussion":
        alive_ids = [p.player_id for p in alive]
        if state.discussion_index < len(alive_ids):
            current = alive_ids[state.discussion_index]
            current_name = state.players[current].display_name
            parts.append(
                f"- 自由讨论第 {state.discussion_cycle} 轮，当前轮到：{current_name}({current})"
            )
        ready_names = [
            state.players[pid].display_name
            for pid in state.vote_ready
            if pid in state.players and state.players[pid].alive
        ]
        threshold = min(VOTE_READY_THRESHOLD, len(alive))
        parts.append(
            f"- 已申请投票：{', '.join(ready_names) if ready_names else '（暂无）'}"
            f"（{len(ready_names)}/{threshold}，达到 {threshold} 人申请后进入投票）"
        )
        parts.append(
            "- 轮到你时三选一：发言、过、申请进入投票。"
            "注意：仅在发言里喊「投票」不算数，必须点「申请投票」或让 action=call_vote 才会计入。"
        )

    if state.phase == "day_speech_round1":
        alive_ids = [p.player_id for p in alive]
        if state.speech_index < len(alive_ids):
            speaker = alive_ids[state.speech_index]
            speaker_name = state.players[speaker].display_name
            parts.append(f"- 第一轮依次发言，当前轮到：{speaker_name}({speaker})")

    parts.extend([
        "",
        "## 法官简报（客观事实，请以此为准）",
        build_judge_bulletin(state),
        "",
        format_claim_board(state),
        "",
    ])
    stance = format_stance_board(state)
    if stance:
        parts.extend([stance, ""])

    parts.extend([
        "## 公开信息（所有人可见）",
        _format_public_log(state),
        "",
    ])

    if player.role == "witch":
        save_status = "已使用" if state.witch_save_used else "未使用（可用 1 次）"
        poison_status = "已使用" if state.witch_poison_used else "未使用（可用 1 次）"
        parts.append(f"- 解药状态：{save_status}")
        parts.append(f"- 毒药状态：{poison_status}（与解药同一晚不可同用）")
        if state.phase == "night_witch" and state.current_night.kill_target:
            victim = state.players[state.current_night.kill_target].display_name
            parts.append(f"- 今晚被狼刀的目标：{victim}（{state.current_night.kill_target}）")
        save_log_lines: List[str] = []
        poison_log_lines: List[str] = []
        for record in state.night_history:
            if record.witch_used_save and record.witch_save_target:
                tname = state.players[record.witch_save_target].display_name
                save_log_lines.append(f"  · 第 {record.day} 夜：用解药救了 {tname}")
            if record.witch_used_poison and record.witch_poison_target:
                tname = state.players[record.witch_poison_target].display_name
                poison_log_lines.append(f"  · 第 {record.day} 夜：用毒药毒了 {tname}")
        if save_log_lines:
            parts.append("- 你的解药使用记录（仅你可见）：")
            parts.extend(save_log_lines)
        else:
            parts.append("- 你的解药使用记录：尚未使用过解药")
        if poison_log_lines:
            parts.append("- 你的毒药使用记录（仅你可见）：")
            parts.extend(poison_log_lines)
        else:
            parts.append("- 你的毒药使用记录：尚未使用过毒药")

    if player.role == "police":
        if state.phase == "night_police":
            parts.append("## 当夜刀口（仅警察可见，验人前请阅读）")
            parts.append(format_police_night_context(state))
        check_log_lines: List[str] = []
        for record in state.night_history:
            if record.police_check_target:
                tname = state.players[record.police_check_target].display_name
                label = "狼人" if record.police_check_result == "wolf" else "好人"
                check_log_lines.append(
                    f"  · 第 {record.day} 夜：验了 {tname}({record.police_check_target}) → {label}"
                )
        if check_log_lines:
            parts.append("- 你的完整验人记录（仅你可见，按时间顺序）：")
            parts.extend(check_log_lines)
        else:
            parts.append("- 你的验人记录：暂无")

    return "\n".join(parts)


def build_player_view(state: GameState, player_id: str) -> str:
    """拼成注入 LLM 的上下文：stable 前缀 + dynamic 变化块。"""
    return (
        build_player_view_stable(state, player_id)
        + "\n\n"
        + build_player_view_dynamic(state, player_id)
    )


def build_god_debug_view(state: GameState) -> str:
    """上帝调试抽屉：全知视图。"""
    lines = [
        f"阶段：{PHASE_LABELS.get(state.phase, state.phase)} | 第 {state.day_count} 天 | 胜负：{state.winner}",
    ]
    if state.phase == "day_discussion":
        alive_count = len([p for p in state.players.values() if p.alive])
        ready = len(
            [p for p in state.vote_ready if p in state.players and state.players[p].alive]
        )
        threshold = min(VOTE_READY_THRESHOLD, alive_count)
        lines.append(
            f"讨论轮次：{state.discussion_cycle} | 申请投票：{ready}/{threshold} | "
            f"当前索引：{state.discussion_index}"
        )
    lines.extend(["", "=== 玩家真相 ==="])
    for p in sorted(state.players.values(), key=lambda x: x.seat):
        status = "存活" if p.alive else "死亡"
        human = " [人类]" if p.is_human else ""
        lines.append(
            f"{p.player_id} {p.display_name}{human} | {ROLE_LABELS[p.role]} | {status}"
        )

    night = state.current_night
    lines.extend(
        [
            "",
            "=== 当夜记录（全知） ===",
            f"狼刀投票：{night.wolf_votes}",
            f"刀口：{night.kill_target}",
            f"女巫救人：{night.witch_used_save} -> {night.witch_save_target}",
            f"女巫毒药：{night.witch_used_poison} -> {night.witch_poison_target}",
            f"警察验人：{night.police_check_target}",
            f"实际死亡：{night.deaths}",
        ]
    )
    return "\n".join(lines)
