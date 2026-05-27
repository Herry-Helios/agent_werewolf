"""核心数据结构定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# 对话历史 / 世界
# ---------------------------------------------------------------------------


MessageKind = Literal["root", "user", "narration", "character"]


@dataclass
class ChatTurn:
    """一条群聊消息（喂给 Agent 的 LLM-facing 视图）。

    speaker_id:
        - ``"user"``    : 用户
        - ``"narration"``: DM 输出的旁白/环境描写
        - 其他           : 某个角色 (CharacterProfile.role_id)
    """

    speaker_id: str
    speaker_name: str
    content: str
    kind: Literal["user", "narration", "character"] = "character"


@dataclass
class WorldState:
    """世界观与场景的可变状态。"""

    setting: str
    current_scene: str


# ---------------------------------------------------------------------------
# 对话树
# ---------------------------------------------------------------------------


@dataclass
class MessageNode:
    """对话树的一个节点，对应群聊里的一条消息（或根占位）。"""

    node_id: str
    parent_id: Optional[str]
    kind: MessageKind = "character"
    speaker_id: str = ""
    speaker_name: str = ""
    content: str = ""
    children_ids: List[str] = field(default_factory=list)
    selected_child_idx: int = 0
    round_id: Optional[str] = None
    plan_idx: Optional[int] = None
    dispatch: Optional["DispatchResult"] = None


# ---------------------------------------------------------------------------
# DM 调度协议（结构化 JSON）
# ---------------------------------------------------------------------------


class SpeakerPlan(BaseModel):
    """DM 安排的一个发言位。"""

    role_id: str = Field(..., description="角色 ID，必须在已注册角色中")
    hint: Optional[str] = Field(
        default=None,
        description="给该角色的额外提示，例如情绪/动作/要点。可为空。",
    )


class DispatchResult(BaseModel):
    """DM 一次调度的完整结果。"""

    narration: str = Field(
        default="",
        description="本轮旁白；如果不需要旁白请返回空字符串。",
    )
    scene_update: Optional[str] = Field(
        default=None,
        description="如果本轮场景发生显著变化，给出新的场景描述；否则置空。",
    )
    speakers: List[SpeakerPlan] = Field(
        default_factory=list,
        description="本轮要依次发言的角色列表，可以为 0~N 个。",
    )
