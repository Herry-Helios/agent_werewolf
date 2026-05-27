"""上帝：第一版纯规则，无 LLM。"""

from __future__ import annotations

from typing import List

from werewolf.schemas import GameState, ROLE_LABELS


def _police_check_lines(state: GameState) -> List[str]:
    """汇总警察验人记录（night_history + 当夜尚未归档的查验）。"""
    lines: List[str] = []
    seen: set[tuple[int, str]] = set()

    for record in state.night_history:
        if not record.police_check_target:
            continue
        key = (record.day, record.police_check_target)
        if key in seen:
            continue
        seen.add(key)
        tname = state.players[record.police_check_target].display_name
        label = "狼人" if record.police_check_result == "wolf" else "好人"
        lines.append(f"- 第 {record.day} 夜：{tname} → **{label}**")

    night = state.current_night
    if night.police_check_target:
        key = (night.day, night.police_check_target)
        if key not in seen:
            tname = state.players[night.police_check_target].display_name
            label = "狼人" if night.police_check_result == "wolf" else "好人"
            lines.append(f"- 第 {night.day} 夜：{tname} → **{label}**")

    return lines


def format_role_reveal(state: GameState, player_id: str) -> str:
    player = state.players[player_id]
    lines = [f"你的身份是：**{ROLE_LABELS[player.role]}**"]

    if player.role == "wolf":
        teammates = [
            p
            for p in sorted(state.players.values(), key=lambda x: x.seat)
            if p.role == "wolf" and p.player_id != player_id
        ]
        if teammates:
            mate_desc = "、".join(
                f"{p.display_name}({p.player_id}){' [已出局]' if not p.alive else ''}"
                for p in teammates
            )
            lines.append(f"你的狼队友：**{mate_desc}**")
        else:
            lines.append("你的狼队友：暂无（你是唯一存活狼人）")

    if player.role == "police":
        if state.phase == "night_police":
            from werewolf.night_strategy import format_police_night_context

            lines.append("")
            lines.append("**当夜刀口**（验人前请参考）")
            lines.append(format_police_night_context(state))

        check_lines = _police_check_lines(state)
        lines.append("")
        if check_lines:
            lines.append("**验人记录**（仅你可见）")
            lines.extend(check_lines)
        else:
            lines.append("验人记录：暂无")

    if player.role == "witch":
        save_status = "已使用" if state.witch_save_used else "未使用（可用 1 次）"
        poison_status = "已使用" if state.witch_poison_used else "未使用（可用 1 次）"
        lines.append(f"解药：**{save_status}**")
        lines.append(f"毒药：**{poison_status}**（与解药同一晚不可同用）")
        if state.phase == "night_witch" and state.current_night.kill_target:
            victim = state.players[state.current_night.kill_target].display_name
            lines.append(f"今晚被刀：**{victim}**")

    if player.role == "hunter":
        lines.append("技能：**出局时可开枪带走一名玩家**（被狼刀或白天放逐；被女巫毒杀不可）")

    return "  \n".join(lines)
