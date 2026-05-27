"""角色 Agent：扮演群里的某个具体角色，按 DM 的提示发言。"""

from __future__ import annotations

from typing import Iterator, List, Optional

from config import CharacterProfile
from llm_client import LLMClient
from schemas import ChatTurn, WorldState

from .base import Agent


CHARACTER_SYSTEM_TEMPLATE = """你是一个群聊扮演中的角色。请严格按下面的人设说话，不要跳出角色，不要解释自己是 AI。

## 你的身份
- 角色名：{name}
- 人设：{persona}

## 表演规则
1. 只输出你这个角色的一句或几句台词，不要写其他人的台词。
2. 不要写旁白/动作描写过多，每次输出控制在 1~3 句话，自然口语化。
3. 用第一人称说话，可以用「（）」表示极简动作，但优先用台词推进。
4. 保持人设一致：语气、口头禅、知识范围都要符合人设。
5. 如果用户用 @{name} 直接喊你，你应当直接回应他。
6. 不要重复别人刚刚说过的话；要让对话向前推进。
"""


class CharacterAgent(Agent):
    """一个具体的角色。"""

    def __init__(self, profile: CharacterProfile, llm: LLMClient) -> None:
        system_prompt = CHARACTER_SYSTEM_TEMPLATE.format(
            name=profile.name,
            persona=profile.persona,
        )
        super().__init__(
            agent_id=profile.role_id,
            name=profile.name,
            system_prompt=system_prompt,
            llm=llm,
        )
        self.profile = profile

    def stream_reply(
        self,
        world: WorldState,
        history: List[ChatTurn],
        hint: Optional[str] = None,
    ) -> Iterator[str]:
        """流式生成本角色的本轮发言，逐 delta yield。"""
        messages = self._base_messages(world, history)

        instruction_parts = [f"现在轮到你（{self.name}）说话。"]
        if hint:
            instruction_parts.append(f"DM 给你的提示：{hint}")
        instruction_parts.append(
            "请只输出你这个角色要说的话，不要加角色名前缀，不要写其他人的台词。"
        )
        messages.append({"role": "user", "content": "\n".join(instruction_parts)})

        yield from self.llm.stream(messages, temperature=0.9)
