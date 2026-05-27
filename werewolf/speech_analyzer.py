"""发言结构化解析：LLM 主解析 + 轻量校验 + 立场板生成。"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Callable, List, Optional

from pydantic import ValidationError

from werewolf.schemas import (
    GameState,
    ParsedAssertion,
    ParsedAttack,
    ParsedCitation,
    ParsedQuestion,
    ParsedSupport,
    PublicClaim,
    Role,
    SpeechAnalysisRecord,
    SpeechAssertion,
    SpeechAttack,
    SpeechCitation,
    SpeechParseResult,
    SpeechQuestion,
    SpeechSupport,
)

if TYPE_CHECKING:
    from llm_client import LLMClient

from llm_client import build_cached_system_message

SpeechParser = Callable[[GameState, str, str], Optional[SpeechAnalysisRecord]]

ANALYZER_SYSTEM = """你是狼人杀游戏的「发言结构化解析器」，只做信息抽取，不参与游戏、不生成发言。

## 任务
阅读一条公开发言，输出 JSON，提取：
1. assertions：第一人称明确声明（跳身份、验人、救人、归票、怀疑）
2. questions：向某位玩家**直接**提问（必须 from→to 明确）
3. attacks：明确指向某玩家的查杀/归票/怀疑/逻辑矛盾指控
4. supports：明确支持某玩家或其观点
5. citations：引用他人原话自辩（「X你说…」「回应X」），**不是**攻击
6. logic_comments：对第三方逻辑的泛泛评论（如「小刚查杀小红又归票小丽，逻辑矛盾」），不指向任何玩家

## 9 人局术语（抽取相关）
- 跳/起跳/悍跳：声称自己是某神职
- 查杀：声称验出某人是狼
- 金水：声称验出某人是好人
- 归票/带票：主张今天投某人
- 怀疑/踩：认为某人像狼
- 退水：撤回身份声称
- 对跳：两人以上声称同一神职

## 关键区分（非常重要）
- 「小刚逻辑矛盾」→ logic_comments，**不要**生成对阿美/小华等的 attack
- 「阿美，你说我前后矛盾，但我原话是…」→ citations 引用阿美，**不要** attack 阿美
- 「等会？阿美你什么时候查小刚？不是查小明吗？」→ questions 指向阿美，priority=0
- 「今天先出小刚」→ attacks nominate 指向小刚
- 「我同意阿强的看法，今天先出小刚」→ supports 阿强 + attacks nominate 小刚
- assertions 只记录说话者自己的声明；转述他人（「阿强验了阿美」「Player验了小刚」）不算 assertions
- check/save 只有出现「我查/我验/我救/我用药」或「我是警察/女巫」后紧跟查验/救人动作，才算自己的声明

## 样例对照
| 原文片段 | 应输出 |
|---------|--------|
| 「我是警察，昨晚验了小明是狼」 | assertions: role=police + check target=小明 result=wolf |
| 「我是平民，先听听」 | assertions: role=villager |
| 「今天全票出阿美」 | attacks: nominate target=阿美 |
| 「我信老陈的警察面」 | supports: target=老陈 |
| 「Player，你凭什么查杀我？」 | questions: from=speaker to=Player |
| 「小明说我是狼，但我只是推测」 | citations: 引用小明，**不是** attack 小明 |
| 「两个跳警察的，逻辑上必有一狼」 | logic_comments |

## 边界 case
- 含人名但只是转述（「阿强说验了阿美」）→ 不生成 assertion，可进 logic_comments
- 「回应X」「X你说」→ citations，不是 attacks
- 「我觉得X像狼」「X发言不好」→ attacks suspect 或 nominate，看是否明确归票
- 不确定 from/to 时宁可省略 question/attack，不要猜
- snippet 必须来自原文，≤40 字

## JSON Schema
{
  "assertions": [{"kind": "role|check|save|nominate|suspect", "role": "...", "target_id": "pX", "result": "wolf|good", "snippet": "..."}],
  "questions": [{"from_id": "pX", "to_id": "pY", "text": "...", "priority": 0}],
  "attacks": [{"kind": "nominate|suspect|contradiction", "from_id": "pX", "to_id": "pY", "snippet": "..."}],
  "supports": [{"from_id": "pX", "to_id": "pY", "snippet": "..."}],
  "citations": [{"from_id": "pX", "quoted_snippet": "...", "snippet": "..."}],
  "logic_comments": ["..."]
}

## 输出约束
- 只使用输入中给出的 player_id（如 p0、p3）
- snippet 必须来自原文，≤40字
- 不确定的条目宁可省略，不要猜测
- 只输出合法 JSON，无额外文字

## 常见误抽取（避免）
- 不要把转述当成说话者自己的 assertion
- 不要把引用他人原话（citations）当成 attack
- 不要把泛泛逻辑评论（logic_comments）当成指向某人的 attack
- 不要因同句出现两个名字就生成错误的 from/to
- 不要猜测未在原文出现的验人/用药/跳身份
"""

ROLE_LABEL_TO_ROLE: tuple[tuple[str, Role], ...] = (
    ("警察", "police"),
    ("女巫", "witch"),
    ("猎人", "hunter"),
    ("平民", "villager"),
    ("狼人", "wolf"),
)


def _alive_player_roster(state: GameState) -> str:
    lines = []
    for p in sorted(state.players.values(), key=lambda x: x.seat):
        if p.alive:
            lines.append(f"- {p.display_name} ({p.player_id})")
    return "\n".join(lines)


def _recent_claims_summary(state: GameState, *, limit: int = 8) -> str:
    from werewolf.claims import _role_label

    claims = state.public_claims[-limit:]
    if not claims:
        return "（暂无）"
    lines = []
    for c in claims:
        speaker = state.players[c.speaker_id].display_name
        if c.claim_type == "role" and c.role:
            lines.append(f"- 第{c.day}天 {speaker} 声称 {_role_label(c.role)}")
        elif c.claim_type == "check" and c.target_id:
            target = state.players[c.target_id].display_name
            result = "狼" if c.result == "wolf" else "好人"
            lines.append(f"- 第{c.day}天 {speaker} 声称验 {target}→{result}")
        elif c.claim_type == "nominate" and c.target_id:
            target = state.players[c.target_id].display_name
            lines.append(f"- 第{c.day}天 {speaker} 主张出 {target}")
    return "\n".join(lines) if lines else "（暂无）"


def _name_in_snippet(state: GameState, player_id: str, snippet: str, full_text: str) -> bool:
    if player_id not in state.players:
        return False
    name = state.players[player_id].display_name
    return bool(name and (name in snippet or name in full_text))


def _valid_player_id(state: GameState, player_id: Optional[str]) -> bool:
    return bool(player_id and player_id in state.players)


def _sentence_around(text: str, token: str) -> str:
    pos = text.find(token)
    if pos < 0:
        return text
    start = max(text.rfind("。", 0, pos), text.rfind("！", 0, pos), text.rfind("？", 0, pos))
    end_candidates = [
        idx for idx in (text.find("。", pos), text.find("！", pos), text.find("？", pos)) if idx >= 0
    ]
    end = min(end_candidates) if end_candidates else len(text)
    return text[start + 1 : end + 1]


def _has_self_role_claim(text: str, role_label: str) -> bool:
    return bool(
        re.search(
            rf"我(?:就|可|确实|真|才)?是(?:真|个|一个|真正的)?[\u4e00-\u9fa5，、,]{{0,6}}?{role_label}",
            text,
        )
        or re.search(rf"我(?:来|先)?跳\s*{role_label}", text)
    )


def _has_self_check_context(state: GameState, speaker_id: str, text: str, target_id: str) -> bool:
    """验人声明必须是第一人称；转述别人验人不算。"""
    if target_id not in state.players:
        return False
    name = state.players[target_id].display_name
    sent = _sentence_around(text, name)
    target_pos = sent.find(name)
    if target_pos < 0:
        return False
    before = sent[max(0, target_pos - 14) : target_pos]
    after = sent[target_pos : target_pos + len(name) + 16]

    direct_self = any(v in before for v in ("我查", "我验", "我昨晚查", "我昨晚验", "我昨天晚上查验"))
    scoped_self = _has_self_role_claim(text, "警察") and any(
        v in before for v in ("查了", "验了", "查的是", "验的是")
    )
    has_result = any(k in after for k in ("好人", "金水", "狼", "查杀"))
    third_person = any(
        marker in sent
        for marker in ("阿强验", "Player验", "小刚验", "小华验", "他说", "她说", "声称", "跳警察说验")
    )
    speaker_name = state.players[speaker_id].display_name
    if speaker_name in sent and f"{speaker_name}验" in sent and "我" not in before:
        third_person = True
    return has_result and (direct_self or scoped_self) and not third_person


def _has_self_save_context(state: GameState, text: str, target_id: str) -> bool:
    if target_id not in state.players:
        return False
    name = state.players[target_id].display_name
    sent = _sentence_around(text, name)
    target_pos = sent.find(name)
    if target_pos < 0:
        return False
    before = sent[max(0, target_pos - 12) : target_pos]
    return (
        any(v in before for v in ("我救", "我用药救", "我用解药救"))
        or (_has_self_role_claim(text, "女巫") and "救" in before)
    )


def validate_and_build_record(
    state: GameState,
    speaker_id: str,
    text: str,
    parsed: SpeechParseResult,
) -> SpeechAnalysisRecord:
    """校验 LLM 输出并构建 SpeechAnalysisRecord。"""
    record = SpeechAnalysisRecord(
        day=state.day_count,
        speaker_id=speaker_id,
        text=text,
    )
    cited_ids = {
        c.cited_player_id
        for c in parsed.citations
        if _valid_player_id(state, c.cited_player_id)
        and _name_in_snippet(state, c.cited_player_id, c.snippet, text)
    }

    for item in parsed.assertions:
        if not _assertion_valid(state, speaker_id, text, item):
            continue
        record.assertions.append(
            SpeechAssertion(
                kind=item.kind,
                snippet=item.snippet or text[:40],
                target_id=item.target_id,
                role=item.role,
                result=item.result,
            )
        )

    for item in parsed.questions:
        if item.target_id == speaker_id:
            continue
        if not _valid_player_id(state, item.target_id):
            continue
        if not _name_in_snippet(state, item.target_id, item.snippet, text):
            continue
        if item.target_id in cited_ids:
            continue
        record.questions.append(
            SpeechQuestion(
                target_id=item.target_id,
                topic=item.topic,
                snippet=item.snippet,
                priority=max(0, min(1, item.priority)),
            )
        )

    for item in parsed.attacks:
        if item.target_id == speaker_id:
            continue
        if not _valid_player_id(state, item.target_id):
            continue
        if item.target_id in cited_ids:
            continue
        if not _name_in_snippet(state, item.target_id, item.snippet, text):
            continue
        record.attacks.append(
            SpeechAttack(
                target_id=item.target_id,
                kind=item.kind,
                snippet=item.snippet,
                priority=max(0, min(2, item.priority)),
            )
        )

    for item in parsed.supports:
        if not _valid_player_id(state, item.target_id):
            continue
        if item.target_id == speaker_id:
            continue
        about = item.about_player_id if _valid_player_id(state, item.about_player_id) else None
        record.supports.append(
            SpeechSupport(
                target_id=item.target_id,
                kind=item.kind,
                snippet=item.snippet or text[:40],
                about_player_id=about,
            )
        )

    for item in parsed.citations:
        if not _valid_player_id(state, item.cited_player_id):
            continue
        if not _name_in_snippet(state, item.cited_player_id, item.snippet or text, text):
            continue
        record.citations.append(
            SpeechCitation(
                cited_player_id=item.cited_player_id,
                snippet=item.snippet or text[:40],
            )
        )

    for comment in parsed.logic_comments:
        comment = comment.strip()
        if comment and len(comment) <= 80:
            record.logic_comments.append(comment)

    return record


def _assertion_valid(
    state: GameState, speaker_id: str, text: str, item: ParsedAssertion
) -> bool:
    if item.kind == "role":
        if item.role is None:
            return False
        role_label = next((k for k, role in ROLE_LABEL_TO_ROLE if role == item.role), "")
        return bool(role_label and _has_self_role_claim(text, role_label))
    if item.kind in ("check", "save", "nominate", "accuse"):
        if not item.target_id or item.target_id == speaker_id:
            return False
        if not _valid_player_id(state, item.target_id):
            return False
        if not _name_in_snippet(state, item.target_id, item.snippet or text, text):
            return False
        if item.kind == "check":
            return _has_self_check_context(state, speaker_id, text, item.target_id)
        if item.kind == "save":
            return _has_self_save_context(state, text, item.target_id)
        return True
    return False


def apply_speech_analysis(state: GameState, record: SpeechAnalysisRecord) -> None:
    """将解析结果写入 state.speech_analyses 并同步 public_claims。"""
    state.speech_analyses.append(record)
    for a in record.assertions:
        claim = PublicClaim(
            day=record.day,
            speaker_id=record.speaker_id,
            claim_type=a.kind,
            text=record.text,
            target_id=a.target_id,
            role=a.role,
            result=a.result,
        )
        _append_claim(state, claim)

    for atk in record.attacks:
        if atk.kind == "nominate":
            _append_claim(
                state,
                PublicClaim(
                    day=record.day,
                    speaker_id=record.speaker_id,
                    claim_type="nominate",
                    text=record.text,
                    target_id=atk.target_id,
                ),
            )
        elif atk.kind == "accuse":
            _append_claim(
                state,
                PublicClaim(
                    day=record.day,
                    speaker_id=record.speaker_id,
                    claim_type="accuse",
                    text=record.text,
                    target_id=atk.target_id,
                ),
            )


def _append_claim(state: GameState, claim: PublicClaim) -> None:
    key = (
        claim.day,
        claim.speaker_id,
        claim.claim_type,
        claim.target_id,
        claim.role,
        claim.result,
        claim.text[:24],
    )
    for existing in state.public_claims:
        existing_key = (
            existing.day,
            existing.speaker_id,
            existing.claim_type,
            existing.target_id,
            existing.role,
            existing.result,
            existing.text[:24],
        )
        if existing_key == key:
            return
    state.public_claims.append(claim)


class SpeechAnalyzer:
    """LLM 发言解析器。"""

    def __init__(self, llm: "LLMClient") -> None:
        self.llm = llm

    def parse(self, state: GameState, speaker_id: str, text: str) -> SpeechAnalysisRecord:
        if not text.strip():
            return SpeechAnalysisRecord(
                day=state.day_count, speaker_id=speaker_id, text=text
            )
        speaker = state.players[speaker_id].display_name
        user_content = (
            f"## 存活玩家\n{_alive_player_roster(state)}\n\n"
            f"## 最近 Claims 摘要\n{_recent_claims_summary(state)}\n\n"
            f"## 本条发言\n"
            f"- 发言者：{speaker} ({speaker_id})\n"
            f"- 第 {state.day_count} 天\n"
            f"- 原文：{text}\n\n"
            "请输出 JSON，字段：assertions, questions, attacks, supports, citations, logic_comments"
        )
        try:
            raw = self.llm.chat(
                [
                    build_cached_system_message(ANALYZER_SYSTEM),
                    {"role": "user", "content": user_content},
                ],
                temperature=0.1,
                max_tokens=600,
                json_mode=True,
                reasoning_effort=None,
                thinking_enabled=False,
            )
            data = json.loads(raw)
            parsed = SpeechParseResult.model_validate(data)
        except (json.JSONDecodeError, ValidationError, Exception):
            parsed = HeuristicSpeechParser()._parse_to_result(state, speaker_id, text)
        return validate_and_build_record(state, speaker_id, text, parsed)


class HeuristicSpeechParser:
    """无 LLM 时的启发式解析（测试/降级）。"""

    def parse(self, state: GameState, speaker_id: str, text: str) -> SpeechAnalysisRecord:
        parsed = self._parse_to_result(state, speaker_id, text)
        return validate_and_build_record(state, speaker_id, text, parsed)

    def _parse_to_result(
        self, state: GameState, speaker_id: str, text: str
    ) -> SpeechParseResult:
        assertions: List[ParsedAssertion] = []
        questions: List[ParsedQuestion] = []
        attacks: List[ParsedAttack] = []
        supports: List[ParsedSupport] = []
        citations: List[ParsedCitation] = []
        logic_comments: List[str] = []

        role_pattern = re.compile(
            r"我(?:就|可|确实|真|才)?是(?:真|个|一个|真正的)?[\u4e00-\u9fa5，、,]{0,6}?(警察|女巫|猎人|平民|狼人)"
        )
        for m in role_pattern.finditer(text):
            label = m.group(1)
            role = next((r for k, r in ROLE_LABEL_TO_ROLE if k == label), None)
            if role:
                assertions.append(
                    ParsedAssertion(kind="role", role=role, snippet=m.group(0))
                )

        for pid, p in state.players.items():
            if pid == speaker_id or not p.alive:
                continue
            name = p.display_name
            if not name or name not in text:
                continue

            cite_markers = (
                f"{name}你说",
                f"{name}，你说",
                f"回应{name}",
                f"针对{name}",
            )
            if any(m in text for m in cite_markers):
                citations.append(
                    ParsedCitation(cited_player_id=pid, snippet=text[:40])
                )
                continue

            if any(
                p in text
                for p in (
                    f"{name}你什么时候",
                    f"{name}，你什么时候",
                    f"{name}不是查",
                    f"{name}不是验",
                )
            ) or (
                text.strip().startswith(("等会", "等等"))
                and name in text[:30]
                and any(k in text for k in ("什么时候", "不是查", "不是验"))
            ):
                questions.append(
                    ParsedQuestion(
                        target_id=pid,
                        topic="验人/逻辑",
                        snippet=text[:48],
                        priority=0,
                    )
                )
            elif (f"{name}，" in text or f"{name}你" in text) and any(
                k in text for k in ("验的谁", "查了谁", "吗", "?", "？")
            ):
                questions.append(
                    ParsedQuestion(
                        target_id=pid,
                        topic="验人/身份",
                        snippet=text[:48],
                        priority=0,
                    )
                )

            if f"出{name}" in text or f"投{name}" in text or f"先出{name}" in text:
                attacks.append(
                    ParsedAttack(
                        target_id=pid,
                        kind="nominate",
                        snippet=text[:48],
                        priority=1,
                    )
                )
            elif f"怀疑{name}" in text or f"{name}可疑" in text:
                attacks.append(
                    ParsedAttack(
                        target_id=pid,
                        kind="accuse",
                        snippet=text[:48],
                        priority=2,
                    )
                )

            pos = text.find(name)
            if pos >= 0:
                tail = text[pos : pos + len(name) + 20]
                if "查杀" in tail or ("查了" in tail and "狼" in tail):
                    if any(k in text for k in ("我查", "我验", "查了", "验了")):
                        result = "wolf"
                        assertions.append(
                            ParsedAssertion(
                                kind="check",
                                target_id=pid,
                                result=result,
                                snippet=tail[:40],
                            )
                        )
                        attacks.append(
                            ParsedAttack(
                                target_id=pid,
                                kind="check_wolf",
                                snippet=tail[:48],
                                priority=1,
                            )
                        )
                elif "好人" in tail or "金水" in tail:
                    if any(k in text for k in ("我查", "我验", "查了", "验了")):
                        assertions.append(
                            ParsedAssertion(
                                kind="check",
                                target_id=pid,
                                result="good",
                                snippet=tail[:40],
                            )
                        )

            if f"同意{name}" in text or f"信{name}" in text or f"支持{name}" in text:
                supports.append(
                    ParsedSupport(
                        target_id=pid,
                        kind="trust",
                        snippet=text[:40],
                    )
                )

        if "逻辑矛盾" in text or "逻辑奇怪" in text:
            if not any(q.target_id for q in questions) and not attacks:
                logic_comments.append(text[:60])

        return SpeechParseResult(
            assertions=assertions,
            questions=questions,
            attacks=attacks,
            supports=supports,
            citations=citations,
            logic_comments=logic_comments,
        )


def format_stance_board(state: GameState, *, limit: int = 20) -> str:
    """生成场上立场关系摘要。"""
    records = state.speech_analyses[-limit:]
    if not records:
        return ""

    lines = ["## 场上立场摘要（AI 解析，可能有误）"]
    for rec in records:
        speaker = state.players[rec.speaker_id].display_name
        prefix = f"第{rec.day}天 {speaker}"

        for a in rec.assertions:
            if a.kind == "role" and a.role:
                from werewolf.claims import _role_label

                lines.append(f"- {prefix} → 声称 {_role_label(a.role)}")
            elif a.kind == "check" and a.target_id:
                target = state.players[a.target_id].display_name
                result = "狼" if a.result == "wolf" else "好人"
                lines.append(f"- {prefix} → 声称验 {target}→{result}")
            elif a.kind == "nominate" and a.target_id:
                target = state.players[a.target_id].display_name
                lines.append(f"- {prefix} → 主张出 {target}")

        for q in rec.questions:
            target = state.players[q.target_id].display_name
            lines.append(f"- {prefix} → 提问 → {target}：{q.topic}")

        for atk in rec.attacks:
            if atk.kind == "logic_trap":
                continue
            target = state.players[atk.target_id].display_name
            kind_label = {
                "nominate": "归票",
                "check_wolf": "查杀",
                "accuse": "怀疑",
            }.get(atk.kind, atk.kind)
            lines.append(f"- {prefix} → {kind_label} → {target}")

        for sup in rec.supports:
            target = state.players[sup.target_id].display_name
            if sup.about_player_id and sup.about_player_id in state.players:
                about = state.players[sup.about_player_id].display_name
                lines.append(f"- {prefix} → 支持 {target}（关于 {about}）")
            else:
                lines.append(f"- {prefix} → 支持/站边 → {target}")

        for comment in rec.logic_comments:
            lines.append(f"- {prefix} → 评论：{comment}")

    return "\n".join(lines)
