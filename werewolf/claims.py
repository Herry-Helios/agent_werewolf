"""Claims 板、质疑收集与投票历史格式化。

发言结构化解析由 speech_analyzer 负责；本模块读取 state.speech_analyses / public_claims。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

from werewolf.config import STRICT_SPEECH_GUARDRAILS
from werewolf.schemas import GameState, PublicClaim, Role, VoteRecord


@dataclass
class PendingChallenge:
    """指向某玩家的公开质疑，供 Agent 逐条回应。"""

    day: int
    speaker_id: str
    kind: str
    summary: str
    snippet: str
    priority: int = 1  # 0=必须回应 1=强烈建议 2=一般怀疑(不强制)


def _truncate(text: str, limit: int = 48) -> str:
    text = text.strip().replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def record_vote(state: GameState, voter_id: str, target_id: str, reason: str | None = None) -> None:
    state.vote_history.append(
        VoteRecord(day=state.day_count, voter_id=voter_id, target_id=target_id, reason=reason)
    )


def _collect_speaker_check_contradictions(
    state: GameState, speaker_id: str
) -> List[PendingChallenge]:
    """同一玩家多次声称不同验人目标 → 自身逻辑矛盾。"""
    checks = [
        c
        for c in state.public_claims
        if c.speaker_id == speaker_id and c.claim_type == "check" and c.target_id
    ]
    if len(checks) < 2:
        return []

    by_target: dict[str, str] = {}
    for c in checks:
        result = c.result or "unknown"
        if c.target_id in by_target and by_target[c.target_id] != result:
            continue
        by_target[c.target_id] = result

    if len(by_target) < 2:
        return []

    parts = []
    for tid, result in by_target.items():
        tname = state.players[tid].display_name
        label = "狼人" if result == "wolf" else "好人"
        parts.append(f"{tname}→{label}")
    summary = "、".join(parts)
    return [
        PendingChallenge(
            day=state.day_count,
            speaker_id=speaker_id,
            kind="contradiction",
            summary=f"你的公开验人声明前后不一致（{summary}），必须解释",
            snippet=_truncate(checks[-1].text),
            priority=0,
        )
    ]


def collect_challenges_against(
    state: GameState,
    target_id: str,
    *,
    limit: int = 6,
    mandatory_only: bool = False,
) -> List[PendingChallenge]:
    """从 speech_analyses + public_claims 收集指向 target 的质疑。"""
    if target_id not in state.players:
        return []

    challenges: List[PendingChallenge] = []
    seen: set[tuple] = set()

    def _add(ch: PendingChallenge) -> None:
        if mandatory_only and ch.priority > 1:
            return
        key = (ch.day, ch.speaker_id, ch.kind, ch.summary[:24])
        if key in seen:
            return
        seen.add(key)
        challenges.append(ch)

    for ch in _collect_speaker_check_contradictions(state, target_id):
        _add(ch)

    for claim in state.public_claims:
        if claim.target_id != target_id:
            continue
        speaker = state.players[claim.speaker_id].display_name
        if claim.claim_type == "check" and claim.result == "wolf":
            _add(
                PendingChallenge(
                    day=claim.day,
                    speaker_id=claim.speaker_id,
                    kind="check_wolf",
                    summary=f"{speaker} 声称验你是狼人/查杀你",
                    snippet=_truncate(claim.text),
                    priority=1,
                )
            )
        elif claim.claim_type == "nominate":
            _add(
                PendingChallenge(
                    day=claim.day,
                    speaker_id=claim.speaker_id,
                    kind="nominate",
                    summary=f"{speaker} 主张今天出/投你",
                    snippet=_truncate(claim.text),
                    priority=1,
                )
            )
        elif claim.claim_type == "accuse":
            _add(
                PendingChallenge(
                    day=claim.day,
                    speaker_id=claim.speaker_id,
                    kind="accuse",
                    summary=f"{speaker} 公开怀疑/攻击你",
                    snippet=_truncate(claim.text),
                    priority=2,
                )
            )

    for rec in reversed(state.speech_analyses):
        if rec.speaker_id == target_id:
            continue
        if rec.speaker_id not in state.players:
            continue
        if not state.players[rec.speaker_id].alive:
            continue

        cited = {c.cited_player_id for c in rec.citations}
        speaker = state.players[rec.speaker_id].display_name

        for q in rec.questions:
            if q.target_id != target_id or target_id in cited:
                continue
            if q.priority == 0:
                summary = f"{speaker} 向你追问验人/逻辑（{q.topic}）"
                kind = "logic_trap"
            else:
                summary = f"{speaker} 向你提问（{q.topic}）"
                kind = "question"
            _add(
                PendingChallenge(
                    day=rec.day,
                    speaker_id=rec.speaker_id,
                    kind=kind,
                    summary=summary,
                    snippet=_truncate(q.snippet),
                    priority=q.priority,
                )
            )

        for atk in rec.attacks:
            if atk.target_id != target_id or target_id in cited:
                continue
            if atk.kind == "logic_trap":
                summary = f"{speaker} 指出你发言前后矛盾/验人逻辑漏洞"
            elif atk.kind == "nominate":
                summary = f"{speaker} 在发言中明确要求出/投你"
            elif atk.kind == "check_wolf":
                summary = f"{speaker} 在发言中称你是狼/查杀你"
            else:
                summary = f"{speaker} 在发言中怀疑你"
            _add(
                PendingChallenge(
                    day=rec.day,
                    speaker_id=rec.speaker_id,
                    kind=atk.kind,
                    summary=summary,
                    snippet=_truncate(atk.snippet),
                    priority=atk.priority,
                )
            )

    challenges.sort(key=lambda c: (c.priority, -c.day))
    return challenges[:limit]


def collect_mandatory_challenges(
    state: GameState, target_id: str, *, limit: int = 6
) -> List[PendingChallenge]:
    """P0/P1：必须回应的质疑。"""
    return collect_challenges_against(state, target_id, limit=limit, mandatory_only=True)


def format_pending_challenges(state: GameState, target_id: str, *, top_k: int = 2) -> str:
    """格式化为注入 LLM 的质疑参考（Pro 模式下为软提示）。"""
    items = collect_mandatory_challenges(state, target_id)
    if not items:
        return ""
    items = items[:top_k]
    if STRICT_SPEECH_GUARDRAILS:
        lines = [
            "## 待你回应的最关键质疑（最多 1-2 条）",
            "下面是最近、最具体针对你的质疑；请正面解释/反驳。",
        ]
        for i, ch in enumerate(items, 1):
            tag = "【必答】" if ch.priority == 0 else "【重要】"
            lines.append(f"{i}. {tag} 第{ch.day}天 · {ch.summary}")
            lines.append(f"   原话摘录：「{ch.snippet}」")
        lines.append("必须引用对方原话，并给出今天出/抬谁的明确立场。")
        return "\n".join(lines)

    lines = [
        "## 可参考的质疑点（软提示，不必机械逐条回应）",
        "若与你本轮发言相关，挑 1-2 个最关键的自然回应即可。",
    ]
    for i, ch in enumerate(items, 1):
        lines.append(f"{i}. 第{ch.day}天 · {ch.summary}")
        if ch.snippet:
            lines.append(f"   相关原话：「{ch.snippet}」")
    return "\n".join(lines)


def format_claim_board(state: GameState, *, limit: int = 24) -> str:
    claims = state.public_claims[-limit:]
    lines: list[str] = []
    if claims:
        lines.append("## Claims 板（玩家声明，可能为假）")
        for claim in claims:
            speaker = state.players[claim.speaker_id].display_name
            prefix = f"- 第{claim.day}天 {speaker}"
            if claim.claim_type == "role" and claim.role:
                lines.append(f"{prefix} 声称身份：{_role_label(claim.role)}")
            elif claim.claim_type == "check" and claim.target_id:
                target = state.players[claim.target_id].display_name
                result = "狼人" if claim.result == "wolf" else "好人"
                lines.append(f"{prefix} 声称查验：{target} -> {result}")
            elif claim.claim_type == "save" and claim.target_id:
                target = state.players[claim.target_id].display_name
                lines.append(f"{prefix} 声称救过：{target}")
            elif claim.claim_type == "nominate" and claim.target_id:
                target = state.players[claim.target_id].display_name
                lines.append(f"{prefix} 主张出/投：{target}")
            elif claim.claim_type == "accuse" and claim.target_id:
                target = state.players[claim.target_id].display_name
                lines.append(f"{prefix} 怀疑/攻击：{target}")
    else:
        lines.append("## Claims 板（玩家声明，可能为假）")
        lines.append("- 暂无结构化声明。")

    lines.extend(_format_vote_history(state))
    return "\n".join(lines)


def _format_vote_history(state: GameState) -> Iterable[str]:
    if not state.vote_history:
        return ["", "## 投票历史", "- 暂无实际投票。"]
    lines = ["", "## 投票历史"]
    by_day: dict[int, list[VoteRecord]] = {}
    for vote in state.vote_history:
        by_day.setdefault(vote.day, []).append(vote)
    for day in sorted(by_day):
        votes = []
        for v in by_day[day]:
            item = f"{state.players[v.voter_id].display_name}->{state.players[v.target_id].display_name}"
            if v.reason:
                item += f"（{v.reason}）"
            votes.append(item)
        lines.append(f"- 第{day}天：{', '.join(votes)}")
    return lines


def _role_label(role: Role) -> str:
    from werewolf.schemas import ROLE_LABELS

    return ROLE_LABELS[role]
