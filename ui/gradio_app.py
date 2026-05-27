"""Gradio 群聊 UI（树状对话版）。

布局：
- 顶部说明
- gr.Chatbot 群聊（按 current_path 渲染，metadata.title 末尾会带 (i/n) 标识）
- 末端分支切换条：当 current_path 末端有多分支时，显示 "< 分支 i/n >" 两个按钮
- 输入栏 + 角色 @ 快捷键
- 「最近一轮编辑」面板：下拉选一条最近一轮的消息 → 预填 → 改文本 → 保存

UI 入口只暴露"最近一轮"的编辑，引擎本身支持任意节点，扩展时打开下拉的过滤即可。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import gradio as gr

from chat_engine import ChatEngine
from config import CharacterProfile, INITIAL_SCENE, WORLD_SETTING
from schemas import WorldState


def _editable_choices(engine: ChatEngine) -> List[Tuple[str, str]]:
    """把最近一轮的节点转成 (label, node_id) 供 Dropdown.choices 用。"""
    nodes = engine.latest_round_nodes()
    choices: List[Tuple[str, str]] = []
    for n in nodes:
        snippet = n.content.replace("\n", " ").strip()
        if len(snippet) > 30:
            snippet = snippet[:30] + "…"
        if n.kind == "user":
            label = f"[你] {snippet}"
        elif n.kind == "narration":
            label = f"[旁白] {snippet}"
        else:
            label = f"[{n.speaker_name}] {snippet}"
        choices.append((label, n.node_id))
    return choices


def _branch_status(engine: ChatEngine) -> str:
    nid = engine.last_branched_node_id()
    if not nid:
        return "末端分支：—"
    choice = engine.branch_choice_at(nid)
    if not choice:
        return "末端分支：—"
    return f"末端分支：{choice[0]} / {choice[1]}"


def _content_of(engine: ChatEngine, node_id: Optional[str]) -> str:
    if not node_id:
        return ""
    try:
        return engine.tree[node_id].content
    except KeyError:
        return ""


def _refresh_panels(engine: ChatEngine, selected_node_id: Optional[str] = None):
    """编辑面板与分支栏一并刷新。返回 (dropdown_update, editor_update, branch_text)。"""
    choices = _editable_choices(engine)
    valid_ids = {nid for _, nid in choices}
    keep_selected = selected_node_id if selected_node_id in valid_ids else None
    return (
        gr.update(choices=choices, value=keep_selected),
        gr.update(value=_content_of(engine, keep_selected)),
        _branch_status(engine),
    )


def build_app(
    engine: ChatEngine,
    profiles: Dict[str, CharacterProfile],
) -> gr.Blocks:
    roster_md = "\n".join(
        f"- {p.avatar} **{p.name}**：{p.persona.splitlines()[0]}"
        for p in profiles.values()
    )

    with gr.Blocks(title="多角色 TRPG 群聊") as demo:
        gr.Markdown(
            "# 🎲 多角色 TRPG 群聊（树状对话版）\n"
            f"> {WORLD_SETTING}\n\n"
            f"**当前出场：**\n{roster_md}"
        )

        chatbot = gr.Chatbot(label="锈齿酒馆", height=520)

        with gr.Row():
            branch_label = gr.Markdown(_branch_status(engine))
            branch_prev = gr.Button("◀ 上一分支", size="sm")
            branch_next = gr.Button("下一分支 ▶", size="sm")

        with gr.Row():
            input_box = gr.Textbox(
                placeholder="说点什么……可以用 @角色名 直接喊某个角色",
                scale=8,
                show_label=False,
                container=False,
                lines=1,
                autofocus=True,
            )
            send_btn = gr.Button("发送", scale=1, variant="primary")

        with gr.Row():
            for profile in profiles.values():
                at_btn = gr.Button(f"@{profile.name}", size="sm")
                at_btn.click(
                    fn=_make_at_inserter(profile.name),
                    inputs=[input_box],
                    outputs=[input_box],
                    queue=False,
                )
            reset_btn = gr.Button("🔄 重置故事", size="sm", variant="stop")

        with gr.Accordion("✏️ 编辑最近一轮的消息", open=False):
            edit_dropdown = gr.Dropdown(
                label="选择要修改的消息",
                choices=_editable_choices(engine),
                value=None,
                interactive=True,
            )
            edit_textbox = gr.Textbox(
                label="新内容（手改文本，不会重新调 AI 生成这一条；其后的同轮消息会自动重生）",
                lines=3,
            )
            with gr.Row():
                save_btn = gr.Button("💾 保存修改", variant="primary")
                regen_btn = gr.Button("🎲 重新生成本轮")

        # --------------------------------------------------------------
        # 回调
        # --------------------------------------------------------------
        def on_send(text: str):
            text = (text or "").strip()
            if not text:
                yield (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    _branch_status(engine),
                )
                return
            for snapshot in engine.submit_user(text):
                yield (
                    snapshot,
                    "",
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
            dd, ed, br = _refresh_panels(engine)
            yield (engine.render(), "", dd, ed, br)

        send_btn.click(
            on_send,
            inputs=[input_box],
            outputs=[chatbot, input_box, edit_dropdown, edit_textbox, branch_label],
        )
        input_box.submit(
            on_send,
            inputs=[input_box],
            outputs=[chatbot, input_box, edit_dropdown, edit_textbox, branch_label],
        )

        def on_pick_for_edit(node_id: Optional[str]):
            return gr.update(value=_content_of(engine, node_id))

        edit_dropdown.change(
            on_pick_for_edit,
            inputs=[edit_dropdown],
            outputs=[edit_textbox],
            queue=False,
        )

        def on_save_edit(node_id: Optional[str], new_text: str):
            if not node_id:
                yield (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    _branch_status(engine),
                )
                return
            new_text = (new_text or "").strip()
            if not new_text:
                yield (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    _branch_status(engine),
                )
                return
            for snapshot in engine.edit_message(node_id, new_text):
                yield (
                    snapshot,
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
            dd, ed, br = _refresh_panels(engine)
            yield (engine.render(), dd, ed, br)

        save_btn.click(
            on_save_edit,
            inputs=[edit_dropdown, edit_textbox],
            outputs=[chatbot, edit_dropdown, edit_textbox, branch_label],
        )

        def on_regen():
            user_nid = engine.last_user_node_id()
            if not user_nid:
                yield (
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    _branch_status(engine),
                )
                return
            for snapshot in engine.regenerate_round(user_nid):
                yield (
                    snapshot,
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
            dd, ed, br = _refresh_panels(engine)
            yield (engine.render(), dd, ed, br)

        regen_btn.click(
            on_regen,
            inputs=None,
            outputs=[chatbot, edit_dropdown, edit_textbox, branch_label],
        )

        def on_branch(direction: int):
            nid = engine.last_branched_node_id()
            if not nid:
                return (gr.update(), gr.update(), gr.update(), _branch_status(engine))
            snapshot = engine.switch_branch(nid, direction)
            dd, ed, br = _refresh_panels(engine)
            return (snapshot, dd, ed, br)

        branch_prev.click(
            lambda: on_branch(-1),
            inputs=None,
            outputs=[chatbot, edit_dropdown, edit_textbox, branch_label],
            queue=False,
        )
        branch_next.click(
            lambda: on_branch(+1),
            inputs=None,
            outputs=[chatbot, edit_dropdown, edit_textbox, branch_label],
            queue=False,
        )

        def on_reset():
            engine.reset(WorldState(setting=WORLD_SETTING, current_scene=INITIAL_SCENE))
            return (
                [],
                "",
                gr.update(choices=[], value=None),
                gr.update(value=""),
                _branch_status(engine),
            )

        reset_btn.click(
            on_reset,
            inputs=None,
            outputs=[chatbot, input_box, edit_dropdown, edit_textbox, branch_label],
            queue=False,
        )

    return demo


def _make_at_inserter(name: str):
    def _insert(current: str) -> str:
        current = current or ""
        prefix = current if (not current or current.endswith(" ")) else current + " "
        return f"{prefix}@{name} "

    return _insert
