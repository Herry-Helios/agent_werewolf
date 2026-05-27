"""狼人杀 Demo 入口。"""

from __future__ import annotations

import gradio as gr

from werewolf.ui.gradio_app import build_app


def main() -> None:
    demo = build_app()
    demo.queue().launch(theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
