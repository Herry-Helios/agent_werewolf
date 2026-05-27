"""狼人杀 Demo 配置。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from config import LLM_ANALYZER_MODEL

# Flash 走严格 guardrails；Pro / Max 信任模型自然发言
STRICT_SPEECH_GUARDRAILS: bool = "flash" in LLM_ANALYZER_MODEL.lower()


@dataclass
class PlayerProfile:
    player_id: str
    display_name: str
    persona: str
    is_human: bool = False
    claim_aggression: float = 1.0


PLAYERS: List[PlayerProfile] = [
    PlayerProfile("p0", "Player", "人类玩家，由你自己决策。", is_human=True),
    PlayerProfile("p1", "小明", "逻辑型，喜欢盘时间线和发言矛盾，说话有条理。", claim_aggression=1.0),
    PlayerProfile("p2", "小红", "跟票型，平时话少，关键时刻容易跟风投票。", claim_aggression=0.3),
    PlayerProfile("p3", "小刚", "激进型，爱首刀怀疑对象，发言直接带攻击性。", claim_aggression=1.5),
    PlayerProfile("p4", "小丽", "保守型，不轻易站边，喜欢观察后再表态。", claim_aggression=0.6),
    PlayerProfile("p5", "阿强", "煽动型，擅长带节奏、假跳身份迷惑他人。", claim_aggression=1.5),
    PlayerProfile("p6", "阿美", "情感型，容易被同情牌打动，也善用卖惨。", claim_aggression=0.9),
    PlayerProfile("p7", "老陈", "经验型，喜欢总结前几轮信息，偶尔打防守。", claim_aggression=1.0),
    PlayerProfile("p8", "小华", "谨慎型，不轻易归票，但信息足够时会推动投票。", claim_aggression=0.6),
]

PLAYER_PROFILES: Dict[str, PlayerProfile] = {p.player_id: p for p in PLAYERS}

HUMAN_PLAYER_ID = "p0"
MAX_DAYS = 10
VOTE_READY_THRESHOLD = 6  # 申请投票达到此人数即进入放逐投票（不超过当前存活人数）
MAX_DISCUSSION_CYCLES = 5  # 自由讨论最多轮数，避免首日无限复读
