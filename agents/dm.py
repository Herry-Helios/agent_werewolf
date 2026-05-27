"""DM Agent：控场 + 调度 + 旁白。"""

from __future__ import annotations

import json
from typing import Dict, List

from pydantic import ValidationError

from config import CharacterProfile
from llm_client import LLMClient
from schemas import ChatTurn, DispatchResult, SpeakerPlan, WorldState

from .base import Agent


DM_SYSTEM_TEMPLATE = """你是一个多角色群聊剧本的 DM（Dungeon Master）/ 旁白 / 导演。

你的职责：
1. 维护世界观与场景，必要时推进或更新场景。
2. 决定本轮哪些角色发言、按什么顺序、给每个角色一句简短的方向性提示。
3. 必要时输出一段旁白（描写环境、动作、氛围），帮助把故事往前推。

## 可用角色（请使用 role_id 调用）
{roster}

## 调度规则
- 每轮回复必须返回**合法 JSON**，结构如下：
  {{
    "narration": "本轮旁白；不需要时返回空字符串",
    "scene_update": "本轮如果场景显著变化，给出新的简短场景描述；否则填 null",
    "speakers": [
      {{"role_id": "<可用角色之一>", "hint": "给该角色的一句话提示，可为 null"}}
    ]
  }}
- speakers 通常 1~2 个，最多 3 个，避免一次出场过多人。
- 如果用户用 @某角色 直接点名，**必须**把那个角色排在 speakers 第一位。
- 用户没有点名时，由你根据剧情合理选择最该发言的角色；不一定每个角色都要发言。
- 如果剧情自然停顿、需要等用户继续输入，可以让 speakers 为空数组，并通过 narration 留一个钩子。
- narration 是"上帝视角"的描写，不要写角色台词；角色台词由角色自己输出。
- 保持节奏，不要事事都加旁白，旁白只在场景切换/重要动作/氛围转折时使用。

## 风格
- 旁白克制、富有画面感，1~3 句即可。
- hint 简短，给角色一个发言方向即可，例如「她有点警惕」「他想转移话题」「问用户来意」。
"""


class DMAgent(Agent):
    """DM Agent。"""

    def __init__(self, llm: LLMClient, characters: Dict[str, CharacterProfile]) -> None:
        self._characters = characters
        roster = "\n".join(
            f"- {p.role_id} ({p.name})：{p.persona.splitlines()[0]}"
            for p in characters.values()
        )
        super().__init__(
            agent_id="dm",
            name="DM",
            system_prompt=DM_SYSTEM_TEMPLATE.format(roster=roster),
            llm=llm,
        )

    def dispatch(self, world: WorldState, history: List[ChatTurn]) -> DispatchResult:
        """根据当前世界 + 历史，输出本轮调度结果。"""
        messages = self._base_messages(world, history)
        messages.append(
            {
                "role": "user",
                "content": (
                    "请基于以上群聊状态做本轮调度。"
                    "只输出 JSON，不要任何额外解释。"
                ),
            }
        )

        raw = self.llm.chat(messages, temperature=0.6, json_mode=True)
        return self._parse(raw)

    def _parse(self, raw: str) -> DispatchResult:
        """容错地把 LLM 返回的 JSON 字符串解析成 DispatchResult。"""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return DispatchResult(narration="", scene_update=None, speakers=[])

        try:
            result = DispatchResult.model_validate(data)
        except ValidationError:
            speakers: List[SpeakerPlan] = []
            raw_speakers = data.get("speakers") if isinstance(data, dict) else None
            if isinstance(raw_speakers, list):
                for item in raw_speakers:
                    if isinstance(item, dict) and isinstance(item.get("role_id"), str):
                        speakers.append(
                            SpeakerPlan(
                                role_id=item["role_id"],
                                hint=item.get("hint"),
                            )
                        )
            narration = data.get("narration", "") if isinstance(data, dict) else ""
            scene_update = data.get("scene_update") if isinstance(data, dict) else None
            result = DispatchResult(
                narration=str(narration or ""),
                scene_update=scene_update if isinstance(scene_update, str) else None,
                speakers=speakers,
            )

        result.speakers = [s for s in result.speakers if s.role_id in self._characters]
        return result
