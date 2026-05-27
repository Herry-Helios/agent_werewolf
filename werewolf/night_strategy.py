"""夜间刀口/验人策略：候选筛选、目标打分、合法性校验。"""

from __future__ import annotations

import random
from typing import Iterable, List, Optional, Sequence, Set

from werewolf.schemas import GameState, Role


def _alive_ids(state: GameState) -> List[str]:
    return [
        p.player_id
        for p in sorted(state.players.values(), key=lambda x: x.seat)
        if p.alive
    ]


def wolf_teammate_ids(state: GameState, wolf_id: str) -> Set[str]:
    return {
        p.player_id
        for p in state.players.values()
        if p.role == "wolf" and p.player_id != wolf_id and p.alive
    }


def will_die_tonight(state: GameState, player_id: str) -> bool:
    """当晚结算后会死亡（狼刀且女巫未救）。"""
    night = state.current_night
    if not night.kill_target or night.kill_target != player_id:
        return False
    if night.witch_used_save and night.witch_save_target == player_id:
        return False
    return True


def police_checked_ids(state: GameState) -> Set[str]:
    return set(state.police_checks.keys())


def wolf_kill_candidates(state: GameState, wolf_id: str) -> List[str]:
    teammates = wolf_teammate_ids(state, wolf_id)
    return [pid for pid in _alive_ids(state) if pid != wolf_id and pid not in teammates]


def police_check_candidates(state: GameState, police_id: str) -> List[str]:
    checked = police_checked_ids(state)
    return [
        pid
        for pid in _alive_ids(state)
        if pid != police_id
        and pid not in checked
        and not will_die_tonight(state, pid)
    ]


def _recent_kill_targets(state: GameState, *, limit: int = 2) -> Set[str]:
    targets: Set[str] = set()
    for record in reversed(state.night_history):
        if record.kill_target:
            targets.add(record.kill_target)
        if len(targets) >= limit:
            break
    return targets


def _players_who_claimed_role(state: GameState, role: Role) -> Set[str]:
    ids: Set[str] = set()
    for claim in state.public_claims:
        if claim.claim_type == "role" and claim.role == role:
            ids.add(claim.speaker_id)
    return ids


def _score_wolf_target(
    state: GameState,
    wolf_id: str,
    target_id: str,
    *,
    suspect_ids: Optional[Set[str]] = None,
) -> float:
    player = state.players[target_id]
    score = random.uniform(0, 0.5)
    suspects = suspect_ids or set()

    if target_id in suspects:
        score += 3.0
    if target_id in _players_who_claimed_role(state, "police"):
        score += 4.0
    if target_id in _players_who_claimed_role(state, "witch"):
        score += 2.5

    for claim in state.public_claims:
        if claim.claim_type == "nominate" and claim.target_id in wolf_teammate_ids(state, wolf_id):
            if claim.speaker_id == target_id:
                score += 3.5

    for vote in state.vote_history:
        if vote.day >= state.day_count - 1 and vote.target_id in wolf_teammate_ids(state, wolf_id):
            if vote.voter_id == target_id:
                score += 2.5

    if state.day_count == 1:
        seat = player.seat
        max_seat = max(p.seat for p in state.players.values())
        if max_seat > 0:
            score += (seat / max_seat) * 2.0
    else:
        if target_id in _recent_kill_targets(state):
            score -= 2.0

    return score


def _score_police_target(
    state: GameState,
    police_id: str,
    target_id: str,
    *,
    suspect_ids: Optional[Set[str]] = None,
) -> float:
    player = state.players[target_id]
    score = random.uniform(0, 0.5)
    suspects = suspect_ids or set()

    if target_id in suspects:
        score += 4.0
    if target_id in _players_who_claimed_role(state, "police"):
        score += 5.0
    if target_id in _players_who_claimed_role(state, "witch"):
        score += 2.0

    for claim in state.public_claims:
        if claim.claim_type in ("accuse", "nominate") and claim.speaker_id == target_id:
            score += 1.5
        if claim.claim_type == "check" and claim.speaker_id == target_id and claim.result == "wolf":
            score += 2.0

    if state.day_count == 1:
        seat = player.seat
        max_seat = max(p.seat for p in state.players.values())
        if max_seat > 0:
            score += (seat / max_seat) * 1.5

    return score


def pick_wolf_kill_fallback(
    state: GameState,
    wolf_id: str,
    *,
    suspect_ids: Optional[Set[str]] = None,
) -> str:
    candidates = wolf_kill_candidates(state, wolf_id)
    if not candidates:
        return wolf_id
    scored = sorted(
        candidates,
        key=lambda pid: _score_wolf_target(state, wolf_id, pid, suspect_ids=suspect_ids),
        reverse=True,
    )
    top = scored[: max(3, len(scored) // 3)]
    return random.choice(top)


def pick_police_check_fallback(
    state: GameState,
    police_id: str,
    *,
    suspect_ids: Optional[Set[str]] = None,
) -> str:
    candidates = police_check_candidates(state, police_id)
    if not candidates:
        return police_id
    scored = sorted(
        candidates,
        key=lambda pid: _score_police_target(state, police_id, pid, suspect_ids=suspect_ids),
        reverse=True,
    )
    top = scored[: max(3, len(scored) // 3)]
    return random.choice(top)


def normalize_wolf_kill(
    state: GameState,
    wolf_id: str,
    target_id: str,
    *,
    suspect_ids: Optional[Set[str]] = None,
) -> str:
    if target_id in wolf_kill_candidates(state, wolf_id):
        return target_id
    return pick_wolf_kill_fallback(state, wolf_id, suspect_ids=suspect_ids)


def normalize_police_check(
    state: GameState,
    police_id: str,
    target_id: str,
    *,
    suspect_ids: Optional[Set[str]] = None,
) -> str:
    if target_id in police_check_candidates(state, police_id):
        return target_id
    return pick_police_check_fallback(state, police_id, suspect_ids=suspect_ids)


def format_police_night_context(state: GameState) -> str:
    """警察验人阶段可见的当夜刀口信息。"""
    night = state.current_night
    lines: List[str] = []
    if not night.kill_target:
        lines.append("- 今晚狼人尚未确定刀口，或暂无刀口。")
        return "\n".join(lines)

    victim = state.players[night.kill_target]
    lines.append(f"- 今晚狼刀目标：{victim.display_name}（{night.kill_target}）")
    if night.witch_used_save and night.witch_save_target == night.kill_target:
        lines.append("- 女巫已使用解药，该玩家今晚不会死亡，可以查验。")
    else:
        lines.append(
            "- **该玩家今晚将被刀且未获救，验他等于浪费**——请选择其他存活玩家查验。"
        )
    return "\n".join(lines)


def build_wolf_kill_instruction(state: GameState, wolf_id: str) -> str:
    candidates = wolf_kill_candidates(state, wolf_id)
    cand_desc = "、".join(
        f"{state.players[pid].display_name}({pid})" for pid in candidates
    )
    day = state.day_count
    if day == 1:
        strategy = (
            "第一晚没有白天信息，但不要机械地总刀座位最靠前的玩家。"
            "优先在存活好人中**分散选择**（中后位也可），避免连续多局都刀同座位。"
            "不要刀狼队友。"
        )
    else:
        strategy = (
            "结合 Claims 板、投票历史与白天发言选择刀口："
            "优先刀跳警察/女巫且像真神职的人、归票狼队友的人、带票出狼的人。"
            "避免重复刀最近几夜已死的同一目标（若仍存活则降低优先级）。"
        )
    return (
        f"你是狼人，请选择今晚要刀的目标。可选：{cand_desc}。"
        f"{strategy}"
        '输出 JSON：{"target_id": "pX"}'
    )


def build_police_check_instruction(state: GameState, police_id: str) -> str:
    candidates = police_check_candidates(state, police_id)
    checked = police_checked_ids(state)
    checked_names = "、".join(
        state.players[pid].display_name for pid in checked if pid in state.players
    ) or "（无）"
    cand_desc = "、".join(
        f"{state.players[pid].display_name}({pid})" for pid in candidates
    ) or "（无，可能都已验过或今晚必死）"
    day = state.day_count
    if day == 1:
        strategy = (
            "第一晚优先验**未验过的中后位玩家**，不要总验 1 号位；"
            "**绝不要验今晚将被刀且未获救的玩家**（见下方当夜刀口）。"
        )
    else:
        strategy = (
            "优先验：未验过的跳警察者（查对跳）、白天重点怀疑对象、带票者；"
            "不要重复验已验过的人；不要验今晚必死者。"
        )
    return (
        f"你是警察，请选择一名存活玩家查验。已验过：{checked_names}。"
        f"本轮可验：{cand_desc}。{strategy}"
        '输出 JSON：{"target_id": "pX"}'
    )
