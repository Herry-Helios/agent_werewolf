"""Agent 基类。"""

from __future__ import annotations

from typing import List

from llm_client import LLMClient, Message
from schemas import ChatTurn, WorldState


def format_history_as_script(history: List[ChatTurn]) -> str:
    """把群聊历史拼成「剧本式」文本，作为单条 user message 的内容。

    这种方式比把每个角色都映射成 OpenAI 的 user/assistant 角色更稳定，
    因为多 Agent 群聊里"谁是 assistant"本身就是歧义的。
    """
    if not history:
        return "（暂无对话历史，场景刚刚开始。）"
    lines: List[str] = []
    for turn in history:
        if turn.kind == "narration":
            lines.append(f"[旁白] {turn.content}")
        elif turn.kind == "user":
            lines.append(f"[用户] {turn.content}")
        else:
            lines.append(f"[{turn.speaker_name}] {turn.content}")
    return "\n".join(lines)


class Agent:
    """所有 Agent 的基类，持有自己的系统提示词和共享的 LLM 客户端。"""

    def __init__(self, agent_id: str, name: str, system_prompt: str, llm: LLMClient) -> None:
        self.agent_id = agent_id
        self.name = name
        self.system_prompt = system_prompt
        self.llm = llm

    def _base_messages(self, world: WorldState, history: List[ChatTurn]) -> List[Message]:
        """构造通用前缀消息：system + 世界观/场景 + 历史剧本。

        子类可以在此基础上 append 自己的指令（例如「你现在说话」）。
        """
        script = format_history_as_script(history)
        context_block = (
            "## 世界观\n"
            f"{world.setting}\n\n"
            "## 当前场景\n"
            f"{world.current_scene}\n\n"
            "## 群聊历史（按时间从上到下）\n"
            f"{script}"
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": context_block},
        ]
