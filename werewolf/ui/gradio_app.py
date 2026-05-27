"""狼人杀 Gradio UI。"""

from __future__ import annotations

import time
from typing import Dict, Generator, List, Optional, Tuple

import gradio as gr

from config import (
    LLM_ANALYZER_API_KEY,
    LLM_ANALYZER_BASE_URL,
    LLM_ANALYZER_MODEL,
    LLM_ANALYZER_PROVIDER,
    LLM_ANALYZER_REASONING_EFFORT,
    LLM_ANALYZER_THINKING_ENABLED,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_PROVIDER,
    LLM_REASONING_EFFORT,
    LLM_THINKING_ENABLED,
)
from llm_client import LLMClient
from llm_usage import LLMUsageTracker, format_usage_markdown
from werewolf.agents.god import format_role_reveal
from werewolf.agents.player import PlayerAgent
from werewolf.config import HUMAN_PLAYER_ID, PLAYER_PROFILES, VOTE_READY_THRESHOLD
from werewolf.game_engine import WerewolfEngine
from werewolf.night_strategy import police_check_candidates, wolf_kill_candidates
from werewolf.perspective import PHASE_LABELS, build_god_debug_view
from werewolf.schemas import GameState
from werewolf.speech_analyzer import SpeechAnalyzer


class GameSession:
    """连接引擎与 AI Agent。"""

    def __init__(self) -> None:
        self.usage_tracker = LLMUsageTracker()
        self.llm = LLMClient(
            api_key=LLM_API_KEY,
            base_url=LLM_BASE_URL,
            model=LLM_MODEL,
            provider=LLM_PROVIDER,
            reasoning_effort=LLM_REASONING_EFFORT,
            thinking_enabled=LLM_THINKING_ENABLED,
            usage_tracker=self.usage_tracker,
            usage_channel="agent",
        )
        self.analyzer_llm = LLMClient(
            api_key=LLM_ANALYZER_API_KEY,
            base_url=LLM_ANALYZER_BASE_URL,
            model=LLM_ANALYZER_MODEL,
            provider=LLM_ANALYZER_PROVIDER,
            reasoning_effort=LLM_ANALYZER_REASONING_EFFORT,
            thinking_enabled=LLM_ANALYZER_THINKING_ENABLED,
            usage_tracker=self.usage_tracker,
            usage_channel="analyzer",
        )
        self.speech_analyzer = SpeechAnalyzer(self.analyzer_llm)
        self.agents: Dict[str, PlayerAgent] = {
            pid: PlayerAgent(profile, self.llm)
            for pid, profile in PLAYER_PROFILES.items()
            if not profile.is_human
        }
        self.engine = WerewolfEngine(
            ai_handler=self._ai_handler,
            speech_parser=self._parse_speech,
        )
        self.started = False

    def _parse_speech(self, state: GameState, speaker_id: str, text: str):
        return self.speech_analyzer.parse(state, speaker_id, text)

    def _ai_handler(self, state: GameState, player_id: str, action_type: str):
        agent = self.agents.get(player_id)
        if agent is None:
            return None
        try:
            if action_type == "wolf_kill":
                return agent.wolf_kill(state)
            if action_type == "witch_save":
                return agent.witch_save(state)
            if action_type == "witch_poison":
                return agent.witch_poison(state)
            if action_type == "hunter_shot":
                return agent.hunter_shot(state)
            if action_type == "police_check":
                return agent.police_check(state)
            if action_type == "day_speech_round1":
                return agent.day_speech(state, round1=True)
            if action_type == "discussion_action":
                return agent.discussion_action(state)
            if action_type == "day_vote":
                return agent.day_vote(state)
        except Exception:
            return None
        return None

    def start(self) -> GameState:
        self.usage_tracker.reset()
        self.agents = {
            pid: PlayerAgent(profile, self.llm)
            for pid, profile in PLAYER_PROFILES.items()
            if not profile.is_human
        }
        self.engine.new_game(HUMAN_PLAYER_ID)
        self.started = True
        return self.engine.get_state()


def _alive_choices(state: GameState, actor_id: str, allow_self: bool) -> List[Tuple[str, str]]:
    choices: List[Tuple[str, str]] = []
    for p in sorted(state.players.values(), key=lambda x: x.seat):
        if not p.alive:
            continue
        if not allow_self and p.player_id == actor_id:
            continue
        choices.append((f"{p.display_name} ({p.player_id})", p.player_id))
    return choices


def _status_md(state: Optional[GameState]) -> str:
    if state is None:
        return "点击「开始新游戏」"
    alive = [p.display_name for p in state.players.values() if p.alive]
    phase_label = PHASE_LABELS.get(state.phase, state.phase)
    extra = ""
    if state.phase == "day_discussion":
        ready = len(
            [pid for pid in state.vote_ready if pid in state.players and state.players[pid].alive]
        )
        alive_count = len(alive)
        threshold = min(VOTE_READY_THRESHOLD, alive_count)
        extra = f"  \n**申请投票**：{ready}/{threshold}"
    return (
        f"**阶段**：{phase_label}  \n"
        f"**第 {state.day_count} 天**  \n"
        f"**存活**：{', '.join(alive)}  \n"
        f"**结果**：{state.winner if state.phase == 'game_over' else '进行中'}"
        f"{extra}"
    )


def _action_hint(state: Optional[GameState], session: GameSession) -> str:
    if state is None or not session.started:
        return "请先开始游戏。"
    if state.phase == "game_over":
        return "游戏已结束，可重新开始。"
    hid = state.human_player_id
    human = state.players[hid]
    if not session.engine.human_needs_action():
        return "等待其他玩家行动…（可点击「推进 AI」）"
    if state.phase == "night_wolf" and human.role == "wolf":
        return "🐺 **请选择刀口目标**，然后点击「确认刀口」"
    if state.phase == "night_witch" and human.role == "witch":
        victim = state.current_night.kill_target
        if victim:
            name = state.players[victim].display_name
            return (
                f"🧪 今晚 **{name}** 被狼刀。请选择：**救人** 或 **不救**"
                "（解药仅 1 次；若救人则今晚不可再用毒药）"
            )
        return "🧪 今夜无刀口，无需操作"
    if state.phase == "night_witch_poison" and human.role == "witch":
        if state.current_night.witch_used_save:
            return "🧪 今晚已用解药，不可再用毒药"
        return "☠️ **选择毒杀目标**后点「使用毒药」，或点「不使用毒药」跳过（毒药仅 1 次）"
    if state.phase == "hunter_shot" and state.pending_hunter_id == hid:
        return "🔫 **你是猎人，请选择要带走的玩家**，然后点击「确认开枪」"
    if state.phase == "night_police" and human.role == "police":
        night = state.current_night
        if night.kill_target and not (
            night.witch_used_save and night.witch_save_target == night.kill_target
        ):
            name = state.players[night.kill_target].display_name
            return (
                f"🔍 **请选择查验目标**（今晚 {name} 将被刀且未获救，**不要验他**，验了也白验）"
            )
        if night.kill_target:
            name = state.players[night.kill_target].display_name
            return f"🔍 **请选择查验目标**（今晚刀口 {name} 已被救，可验）"
        return "🔍 **请选择查验目标**，然后点击「确认查验」"
    if state.phase == "day_speech_round1":
        speaker = session.engine.current_speaker_id()
        if speaker == hid:
            return "💬 **第一轮发言，轮到你**——输入内容后点击「提交发言」"
    if state.phase == "day_discussion":
        current = session.engine.current_discussion_player_id()
        if current == hid:
            ready, total = session.engine.vote_ready_count()
            return (
                f"💬 **自由讨论，轮到你**——可「提交发言」、「过」或「申请投票」"
                f"（已申请 {ready}/{total}）"
            )
    if state.phase == "day_vote":
        return "🗳️ **请选择投票目标**，然后点击「确认投票」"
    return "当前无需操作"


def _role_md(state: Optional[GameState]) -> str:
    if state is None:
        return ""
    return format_role_reveal(state, HUMAN_PLAYER_ID)


def _progress_md(progress_info: Optional[dict] = None) -> str:
    if not progress_info:
        return (
            "<div style='padding:10px;border:1px solid #3333;border-radius:8px;'>"
            "<strong>AI 进度</strong><br>暂无进行中的 AI 行动"
            "</div>"
        )
    percent = int(progress_info.get("percent", 0))
    done = int(progress_info.get("done", 0))
    total = int(progress_info.get("total", 1))
    message = str(progress_info.get("message", "AI 正在思考…"))
    return (
        "<div style='padding:10px;border:1px solid #3333;border-radius:8px;'>"
        f"<strong>AI 进度</strong><br>{message}<br>"
        "<div style='height:10px;background:#e5e7eb;border-radius:999px;overflow:hidden;margin:8px 0;'>"
        f"<div style='height:100%;width:{percent}%;background:#2563eb;'></div>"
        "</div>"
        f"<span style='font-size:12px;color:#6b7280;'>{done}/{total} · {percent}%</span>"
        "</div>"
    )


def build_app() -> gr.Blocks:
    session = GameSession()

    with gr.Blocks(title="AI 狼人杀") as demo:
        gr.Markdown(
            "# AI 狼人杀（9 人局）\n"
            "1 人类 + 8 AI | 狼×2 女巫×1 警察×1 猎人×1 平民×4\n\n"
            f"**Agent 模型**：{LLM_MODEL}（{LLM_PROVIDER}）"
            + (" + 深度思考" if LLM_THINKING_ENABLED else "（无深度思考，偏速度）")
            + f"\n\n**Analyzer 模型**：{LLM_ANALYZER_MODEL}（{LLM_ANALYZER_PROVIDER}）"
            + (" + 深度思考" if LLM_ANALYZER_THINKING_ENABLED else "（无深度思考，偏速度）")
        )

        with gr.Row():
            with gr.Column(scale=3):
                log_box = gr.Markdown(label="游戏记录", value="（暂无）")
            with gr.Column(scale=1):
                status_box = gr.Markdown(_status_md(None))
                role_box = gr.Markdown("")
                action_hint = gr.Markdown("请先开始游戏")
                progress_box = gr.Markdown(_progress_md(None))

                gr.Markdown("### 你的操作")
                target_dd = gr.Dropdown(
                    label="选择目标", choices=[], interactive=True, visible=False
                )
                speech_tb = gr.Textbox(
                    label="发言内容",
                    placeholder="输入你想对大家说的话……",
                    lines=4,
                    interactive=True,
                    visible=False,
                )

                with gr.Row():
                    witch_save_btn = gr.Button(
                        "💊 使用解药救人", variant="primary", visible=False
                    )
                    witch_skip_btn = gr.Button("不使用解药", variant="secondary", visible=False)

                with gr.Row():
                    witch_poison_btn = gr.Button(
                        "☠️ 使用毒药", variant="primary", visible=False
                    )
                    witch_poison_skip_btn = gr.Button(
                        "不使用毒药", variant="secondary", visible=False
                    )

                with gr.Row():
                    act_btn = gr.Button("确认行动", variant="primary", visible=False)
                    pass_btn = gr.Button("过", variant="secondary", visible=False)
                    call_vote_btn = gr.Button("申请投票", variant="secondary", visible=False)
                    advance_btn = gr.Button("推进 AI", size="sm")

                new_btn = gr.Button("开始新游戏", variant="secondary")

        with gr.Accordion("上帝调试抽屉（全知）", open=False):
            god_box = gr.Markdown("")

        with gr.Accordion("Token 用量观测（Tier 0）", open=False):
            usage_box = gr.Markdown(format_usage_markdown(session.usage_tracker))

        def pack_ui(state: Optional[GameState], progress_info: Optional[dict] = None):
            hidden_dd = gr.update(visible=False, choices=[], value=None)
            hidden_speech = gr.update(visible=False, value="")
            hidden_witch = gr.update(visible=False)
            hidden_poison = gr.update(visible=False)
            hidden_act = gr.update(visible=False, value="确认行动")
            hidden_disc = gr.update(visible=False)

            if state is None:
                return (
                    "（暂无）",
                    _status_md(None),
                    "",
                    "请先开始游戏",
                    _progress_md(None),
                    hidden_dd,
                    hidden_speech,
                    hidden_witch,
                    hidden_witch,
                    hidden_poison,
                    hidden_poison,
                    hidden_act,
                    hidden_disc,
                    hidden_disc,
                    "",
                    format_usage_markdown(session.usage_tracker),
                )

            hid = state.human_player_id
            human = state.players[hid]
            needs = session.engine.human_needs_action()
            phase = state.phase

            witch_vis = needs and phase == "night_witch" and human.role == "witch"
            witch_save_up = gr.update(visible=witch_vis)
            witch_skip_up = gr.update(visible=witch_vis)

            poison_vis = needs and phase == "night_witch_poison" and human.role == "witch"
            witch_poison_up = gr.update(visible=poison_vis)
            witch_poison_skip_up = gr.update(visible=poison_vis)

            hunter_vis = needs and phase == "hunter_shot" and state.pending_hunter_id == hid

            speaker = session.engine.current_speaker_id()
            is_round1_speech = needs and phase == "day_speech_round1" and speaker == hid
            current = session.engine.current_discussion_player_id()
            is_discussion = needs and phase == "day_discussion" and current == hid

            speech_up = gr.update(
                visible=is_round1_speech or is_discussion,
                value="",
                placeholder="输入你想对大家说的话（可自然提到其他玩家名字）……",
            )

            need_target = needs and phase in (
                "night_wolf",
                "night_witch_poison",
                "night_police",
                "day_vote",
                "hunter_shot",
            )
            dd_choices: List[Tuple[str, str]] = []
            dd_label = "选择目标"
            if need_target and phase == "night_wolf":
                dd_label = "选择刀口目标"
                valid = wolf_kill_candidates(state, hid) if human.role == "wolf" else []
                if valid:
                    dd_choices = [
                        (f"{state.players[pid].display_name} ({pid})", pid)
                        for pid in valid
                    ]
                else:
                    dd_choices = _alive_choices(state, hid, allow_self=False)
            elif need_target and phase == "night_witch_poison":
                dd_label = "选择毒杀目标"
                dd_choices = _alive_choices(state, hid, allow_self=False)
            elif need_target and phase == "hunter_shot":
                dd_label = "选择开枪目标"
                dd_choices = _alive_choices(state, hid, allow_self=False)
            elif need_target and phase == "night_police":
                dd_label = "选择查验目标"
                valid = police_check_candidates(state, hid)
                dd_choices = [
                    (f"{state.players[pid].display_name} ({pid})", pid)
                    for pid in valid
                ]
            elif need_target and phase == "day_vote":
                dd_label = "选择投票放逐目标"
                dd_choices = _alive_choices(state, hid, allow_self=False)

            dd_up = gr.update(
                visible=need_target,
                choices=dd_choices,
                value=None,
                label=dd_label,
            )

            act_vis = needs and phase in (
                "night_wolf",
                "night_police",
                "day_vote",
                "hunter_shot",
            )
            act_label = "确认行动"
            if phase == "night_wolf":
                act_label = "确认刀口"
            elif phase == "night_police":
                act_label = "确认查验"
            elif phase == "day_vote":
                act_label = "确认投票"
            elif phase == "hunter_shot":
                act_label = "确认开枪"

            act_up = gr.update(visible=act_vis, value=act_label)

            if is_round1_speech or is_discussion:
                act_up = gr.update(visible=True, value="提交发言")

            pass_up = gr.update(visible=is_discussion)
            call_vote_up = gr.update(visible=is_discussion)

            if (
                not need_target
                and not is_round1_speech
                and not is_discussion
                and not witch_vis
                and not poison_vis
                and not hunter_vis
            ):
                dd_up = hidden_dd
                speech_up = hidden_speech

            return (
                session.engine.public_log_text(),
                _status_md(state),
                _role_md(state),
                _action_hint(state, session),
                _progress_md(progress_info),
                dd_up,
                speech_up,
                witch_save_up,
                witch_skip_up,
                witch_poison_up,
                witch_poison_skip_up,
                act_up,
                pass_up,
                call_vote_up,
                build_god_debug_view(state),
                format_usage_markdown(session.usage_tracker),
            )

        def stream_turns() -> Generator:
            for step in session.engine.iter_ai_turns():
                progress_info = step.get("progress") if isinstance(step, dict) else None
                yield pack_ui(session.engine.get_state(), progress_info)
                if isinstance(step, dict) and step.get("event") == "after":
                    time.sleep(0.05)
            yield pack_ui(session.engine.get_state())

        def _after_action():
            yield from stream_turns()

        def on_new():
            session.start()
            yield from stream_turns()

        def on_advance():
            if not session.started:
                yield pack_ui(None)
                return
            yield from stream_turns()

        def on_act(target, speech):
            if not session.started:
                yield pack_ui(None)
                return
            state = session.engine.get_state()
            hid = state.human_player_id
            try:
                if state.phase == "night_wolf" and target:
                    session.engine.submit_wolf_kill(hid, target)
                elif state.phase == "night_police" and target:
                    session.engine.submit_police_check(hid, target)
                elif state.phase == "day_speech_round1" and speech and speech.strip():
                    session.engine.submit_speech(hid, speech.strip())
                elif state.phase == "day_discussion" and speech and speech.strip():
                    session.engine.submit_discussion_speak(hid, speech.strip())
                elif state.phase == "day_vote" and target:
                    session.engine.submit_vote(hid, target)
                elif state.phase == "hunter_shot" and target:
                    session.engine.submit_hunter_shot(hid, target)
            except ValueError:
                pass
            yield from _after_action()

        def on_discussion_pass():
            if not session.started:
                yield pack_ui(None)
                return
            state = session.engine.get_state()
            hid = state.human_player_id
            try:
                if state.phase == "day_discussion":
                    session.engine.submit_discussion_pass(hid)
            except ValueError:
                pass
            yield from _after_action()

        def on_discussion_call_vote():
            if not session.started:
                yield pack_ui(None)
                return
            state = session.engine.get_state()
            hid = state.human_player_id
            try:
                if state.phase == "day_discussion":
                    session.engine.submit_discussion_call_vote(hid)
            except ValueError:
                pass
            yield from _after_action()

        def on_witch_save():
            if not session.started:
                yield pack_ui(None)
                return
            state = session.engine.get_state()
            hid = state.human_player_id
            try:
                if state.phase == "night_witch":
                    session.engine.submit_witch_save(hid, True)
            except ValueError:
                pass
            yield from _after_action()

        def on_witch_skip():
            if not session.started:
                yield pack_ui(None)
                return
            state = session.engine.get_state()
            hid = state.human_player_id
            try:
                if state.phase == "night_witch":
                    session.engine.submit_witch_save(hid, False)
            except ValueError:
                pass
            yield from _after_action()

        def on_witch_poison(target):
            if not session.started:
                yield pack_ui(None)
                return
            state = session.engine.get_state()
            hid = state.human_player_id
            try:
                if state.phase == "night_witch_poison" and target:
                    session.engine.submit_witch_poison(hid, True, target)
            except ValueError:
                pass
            yield from _after_action()

        def on_witch_poison_skip():
            if not session.started:
                yield pack_ui(None)
                return
            state = session.engine.get_state()
            hid = state.human_player_id
            try:
                if state.phase == "night_witch_poison":
                    session.engine.submit_witch_poison(hid, False)
            except ValueError:
                pass
            yield from _after_action()

        outs = [
            log_box,
            status_box,
            role_box,
            action_hint,
            progress_box,
            target_dd,
            speech_tb,
            witch_save_btn,
            witch_skip_btn,
            witch_poison_btn,
            witch_poison_skip_btn,
            act_btn,
            pass_btn,
            call_vote_btn,
            god_box,
            usage_box,
        ]

        new_btn.click(on_new, outputs=outs)
        advance_btn.click(on_advance, outputs=outs)
        act_btn.click(on_act, inputs=[target_dd, speech_tb], outputs=outs)
        pass_btn.click(on_discussion_pass, outputs=outs)
        call_vote_btn.click(on_discussion_call_vote, outputs=outs)
        witch_save_btn.click(on_witch_save, outputs=outs)
        witch_skip_btn.click(on_witch_skip, outputs=outs)
        witch_poison_btn.click(on_witch_poison, inputs=[target_dd], outputs=outs)
        witch_poison_skip_btn.click(on_witch_poison_skip, outputs=outs)
        speech_tb.submit(on_act, inputs=[target_dd, speech_tb], outputs=outs)

        # 初始隐藏操作控件
        demo.load(
            fn=lambda: pack_ui(None),
            outputs=outs,
        )

    return demo
