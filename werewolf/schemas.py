"""狼人杀核心数据结构。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

Role = Literal["wolf", "villager", "witch", "police", "hunter"]
Phase = Literal[
    "setup",
    "night_wolf",
    "night_witch",
    "night_witch_poison",
    "night_police",
    "night_resolve",
    "hunter_shot",
    "day_announce",
    "day_speech_round1",
    "day_discussion",
    "day_vote",
    "game_over",
]
Winner = Literal["good", "wolf", "none"]
EventKind = Literal["announce", "speech", "vote", "death"]
ClaimType = Literal["role", "check", "save", "accuse", "nominate"]


ROLE_LABELS: Dict[Role, str] = {
    "wolf": "狼人",
    "villager": "平民",
    "witch": "女巫",
    "police": "警察",
    "hunter": "猎人",
}

ROLE_POOL: List[Role] = [
    "wolf", "wolf", "witch", "police", "hunter",
    "villager", "villager", "villager", "villager",
]


@dataclass
class PlayerState:
    player_id: str
    display_name: str
    is_human: bool
    role: Role
    alive: bool = True
    seat: int = 0


@dataclass
class PublicEvent:
    kind: EventKind
    text: str
    player_id: Optional[str] = None
    day: int = 0


@dataclass
class PublicClaim:
    """从公开发言中提取的结构化声明。"""

    day: int
    speaker_id: str
    claim_type: ClaimType
    text: str
    target_id: Optional[str] = None
    role: Optional[Role] = None
    result: Optional[str] = None


@dataclass
class SpeechAssertion:
    """解析器提取的单条公开声明。"""

    kind: ClaimType
    snippet: str = ""
    target_id: Optional[str] = None
    role: Optional[Role] = None
    result: Optional[str] = None


@dataclass
class SpeechQuestion:
    """A 向 B 的直接提问。"""

    target_id: str
    topic: str
    snippet: str
    priority: int = 0  # 0=必答 1=重要


@dataclass
class SpeechAttack:
    """明确指向某玩家的攻击/归票/查杀。"""

    target_id: str
    kind: str  # nominate | check_wolf | accuse | logic_trap
    snippet: str
    priority: int = 1


@dataclass
class SpeechSupport:
    """对某玩家或其观点的支持/站边。"""

    target_id: str
    kind: str  # trust | agree | side_with
    snippet: str
    about_player_id: Optional[str] = None


@dataclass
class SpeechCitation:
    """引用他人原话（自辩/回应），不是攻击。"""

    cited_player_id: str
    snippet: str


@dataclass
class SpeechAnalysisRecord:
    """单条发言的 LLM/启发式解析结果。"""

    day: int
    speaker_id: str
    text: str
    assertions: List[SpeechAssertion] = field(default_factory=list)
    questions: List[SpeechQuestion] = field(default_factory=list)
    attacks: List[SpeechAttack] = field(default_factory=list)
    supports: List[SpeechSupport] = field(default_factory=list)
    citations: List[SpeechCitation] = field(default_factory=list)
    logic_comments: List[str] = field(default_factory=list)


@dataclass
class VoteRecord:
    """实际投票记录，用于后续复盘。"""

    day: int
    voter_id: str
    target_id: str
    reason: Optional[str] = None


@dataclass
class NightRecord:
    """引擎全知的当夜记录。"""

    day: int = 0
    wolf_votes: Dict[str, str] = field(default_factory=dict)
    kill_target: Optional[str] = None
    witch_used_save: bool = False
    witch_save_target: Optional[str] = None
    witch_used_poison: bool = False
    witch_poison_target: Optional[str] = None
    police_check_target: Optional[str] = None
    police_check_result: Optional[Role] = None
    deaths: List[str] = field(default_factory=list)


@dataclass
class GameState:
    players: Dict[str, PlayerState]
    phase: Phase = "setup"
    day_count: int = 0
    human_player_id: str = "p0"
    public_log: List[PublicEvent] = field(default_factory=list)
    current_night: NightRecord = field(default_factory=NightRecord)
    night_history: List[NightRecord] = field(default_factory=list)
    witch_save_used: bool = False
    witch_poison_used: bool = False
    police_checks: Dict[str, Role] = field(default_factory=dict)
    winner: Winner = "none"
    speech_index: int = 0
    day_votes: Dict[str, str] = field(default_factory=dict)
    waiting_for_human: bool = False
    human_action: Optional[str] = None
    witch_decided: bool = False
    witch_poison_decided: bool = False
    police_decided: bool = False
    pending_hunter_id: Optional[str] = None
    hunter_shot_context: Optional[str] = None  # night | day_vote
    hunter_shot_decided: bool = False
    # 自由讨论
    discussion_index: int = 0
    discussion_cycle: int = 1
    vote_ready: List[str] = field(default_factory=list)  # 已「申请进入投票」的玩家 id
    public_claims: List[PublicClaim] = field(default_factory=list)
    speech_analyses: List[SpeechAnalysisRecord] = field(default_factory=list)
    vote_history: List[VoteRecord] = field(default_factory=list)
    # 策略协调（仅 Agent 之间通过 state 共享，不公开给玩家视野）
    wolf_team_plans: Dict[str, str] = field(default_factory=dict)
    villager_bomb_assigned: Optional[str] = None
    villager_bomb_decided: bool = False
    villager_bomb_used: bool = False


# ---------------------------------------------------------------------------
# LLM 结构化输出
# ---------------------------------------------------------------------------


class WolfKillAction(BaseModel):
    target_id: str = Field(..., description="要刀的玩家 ID")


class WitchSaveAction(BaseModel):
    use_save: bool = Field(..., description="是否使用解药救人")


class WitchPoisonAction(BaseModel):
    use_poison: bool = Field(..., description="是否使用毒药")
    target_id: Optional[str] = Field(default=None, description="毒杀目标玩家 ID")


class HunterShotAction(BaseModel):
    target_id: str = Field(..., description="猎人出局时要带走的玩家 ID")


class PoliceCheckAction(BaseModel):
    target_id: str = Field(..., description="要查验的玩家 ID")


class DaySpeechAction(BaseModel):
    speech: str = Field(..., description="白天公开发言，2~4 句")
    internal_strategy: Optional[str] = Field(default=None, description="内心策略，不公开")


class VoteAction(BaseModel):
    vote_target: str = Field(..., description="投票放逐的玩家 ID")
    reason: Optional[str] = Field(default=None, description="投票理由，不公开")


class DiscussionAction(BaseModel):
    action: Literal["speak", "pass", "call_vote"] = Field(
        ..., description="speak=发言, pass=过, call_vote=申请进入投票"
    )
    speech: Optional[str] = Field(default=None, description="action=speak 时必填")


class ParsedAssertion(BaseModel):
    kind: Literal["role", "check", "save", "nominate", "accuse"] = Field(
        ..., description="声明类型"
    )
    target_id: Optional[str] = Field(default=None, description="目标玩家 ID，如 p3")
    role: Optional[Literal["wolf", "villager", "witch", "police", "hunter"]] = Field(
        default=None, description="role 声明时的身份"
    )
    result: Optional[Literal["good", "wolf"]] = Field(
        default=None, description="check 声明时的结果"
    )
    snippet: str = Field(default="", description="原文摘录，≤40字")


class ParsedQuestion(BaseModel):
    target_id: str = Field(..., description="被提问玩家 ID")
    topic: str = Field(..., description="提问主题，如「验人记录」")
    snippet: str = Field(..., description="原文摘录")
    priority: int = Field(default=0, description="0=必答 1=重要")


class ParsedAttack(BaseModel):
    target_id: str = Field(..., description="被攻击玩家 ID")
    kind: Literal["nominate", "check_wolf", "accuse", "logic_trap"] = Field(
        ..., description="攻击类型"
    )
    snippet: str = Field(..., description="原文摘录")
    priority: int = Field(default=1, description="0=必答 1=重要 2=一般")


class ParsedSupport(BaseModel):
    target_id: str = Field(..., description="支持的对象玩家 ID")
    kind: Literal["trust", "agree", "side_with"] = Field(..., description="支持类型")
    snippet: str = Field(default="", description="原文摘录")
    about_player_id: Optional[str] = Field(
        default=None, description="所支持观点涉及的第三方，如支持小刚查杀小红"
    )


class ParsedCitation(BaseModel):
    cited_player_id: str = Field(..., description="被引用玩家 ID")
    snippet: str = Field(default="", description="引用上下文摘录")


class SpeechParseResult(BaseModel):
    """LLM 对单条发言的结构化解析。"""

    assertions: List[ParsedAssertion] = Field(default_factory=list)
    questions: List[ParsedQuestion] = Field(default_factory=list)
    attacks: List[ParsedAttack] = Field(default_factory=list)
    supports: List[ParsedSupport] = Field(default_factory=list)
    citations: List[ParsedCitation] = Field(default_factory=list)
    logic_comments: List[str] = Field(
        default_factory=list,
        description="对第三方逻辑的泛泛评论，不指向任何存活玩家",
    )
