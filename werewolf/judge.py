"""法官：规则型局面简报（不调用 LLM，只陈述可验证的客观事实）。"""

from __future__ import annotations

from typing import List

from werewolf.schemas import ROLE_LABELS, GameState, PlayerState


def _sorted_players(state: GameState) -> List[PlayerState]:
    return sorted(state.players.values(), key=lambda x: x.seat)


def _night_public_summary(state: GameState) -> str:
    """根据公开记录与当夜结果，生成上一夜对外可见的结论。"""
    night = state.current_night
    if night.deaths:
        names = [state.players[pid].display_name for pid in night.deaths]
        return f"第 {state.day_count} 夜 — 死亡：{'、'.join(names)}"
    if night.kill_target and night.witch_used_save and not night.deaths:
        return f"第 {state.day_count} 夜 — 无人死亡（女巫使用解药）"
    return f"第 {state.day_count} 夜 — 无人死亡"


def _public_facts_summary(state: GameState) -> List[str]:
    """客观事实摘要：所有玩家都该意识到的硬事实。"""
    if not state.night_history:
        return []

    total_kills_attempted = sum(1 for r in state.night_history if r.kill_target)
    total_deaths_at_night = sum(len(r.deaths) for r in state.night_history)
    peaceful_nights = sum(
        1 for r in state.night_history
        if r.kill_target and not r.deaths
    )

    lines = ["- 客观事实摘要（所有人可见，请用于推理）："]

    if peaceful_nights > 0:
        lines.append(
            f"  · 出现过 {peaceful_nights} 次平安夜（狼人有刀口但无人死亡）"
            f"——这说明【女巫至少使用过 {peaceful_nights} 次解药】"
        )
    else:
        if total_kills_attempted > 0:
            lines.append(
                "  · 至今未出现过平安夜——这说明【女巫从未使用过解药】，"
                "若有人跳女巫并声称『没药了』、『用过解药』，逻辑上是假的。"
            )

    if total_deaths_at_night > 0:
        lines.append(
            f"  · 夜间死亡总数：{total_deaths_at_night}；狼刀总次数：{total_kills_attempted}"
        )

    return lines


def build_judge_bulletin(state: GameState) -> str:
    """拼成注入每位玩家视角的法官简报。"""
    alive = [p for p in _sorted_players(state) if p.alive]
    dead = [p for p in _sorted_players(state) if not p.alive]

    lines = [
        f"**第 {state.day_count} 天**",
        f"- 存活（{len(alive)}）："
        + "、".join(f"{p.display_name}({p.player_id})" for p in alive),
    ]

    if dead:
        lines.append("- 已出局（身份已揭晓）：")
        for p in dead:
            lines.append(f"  · {p.display_name}({p.player_id}) — **{ROLE_LABELS[p.role]}**")
    else:
        lines.append("- 已出局：无")

    if state.day_count >= 1:
        lines.append(f"- {_night_public_summary(state)}")

    lines.extend(_public_facts_summary(state))

    lines.extend(
        [
            "- 说明：简报仅含座位、生死与已揭晓身份；发言中的跳身份、查杀均为玩家声明，可能作假。",
            "- 推理时请区分「谁说了什么」与「什么是已证实事实」，避免把他人发言当成真相。",
        ]
    )
    return "\n".join(lines)


def format_judge_announce(state: GameState) -> str:
    """写入公开日志的法官口播（白天开始时）。"""
    alive = [p.display_name for p in _sorted_players(state) if p.alive]
    dead_parts = [
        f"{p.display_name}（{ROLE_LABELS[p.role]}）"
        for p in _sorted_players(state)
        if not p.alive
    ]
    parts = [f"当前存活 {len(alive)} 人：{'、'.join(alive)}。"]
    if dead_parts:
        parts.append(f"已出局并揭晓身份：{'、'.join(dead_parts)}。")
    if state.day_count >= 1:
        parts.append(_night_public_summary(state) + "。")
    return "【法官】" + " ".join(parts)
