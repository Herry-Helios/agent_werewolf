"""程序入口：组装依赖，启动 Gradio。"""

from __future__ import annotations

import gradio as gr

from agents import CharacterAgent, DMAgent
from chat_engine import ChatEngine
from config import (
    CHARACTERS,
    INITIAL_SCENE,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_PROVIDER,
    LLM_THINKING_ENABLED,
    WORLD_SETTING,
)
from llm_client import LLMClient
from schemas import WorldState
from ui.gradio_app import build_app


def main() -> None:
    llm = LLMClient(
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        model=LLM_MODEL,
        provider=LLM_PROVIDER,
        thinking_enabled=LLM_THINKING_ENABLED,
    )

    dm = DMAgent(llm=llm, characters=CHARACTERS)
    characters = {
        role_id: CharacterAgent(profile=profile, llm=llm)
        for role_id, profile in CHARACTERS.items()
    }

    world = WorldState(setting=WORLD_SETTING, current_scene=INITIAL_SCENE)
    engine = ChatEngine(dm=dm, characters=characters, profiles=CHARACTERS, world=world)

    demo = build_app(engine, CHARACTERS)
    demo.queue().launch(theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
