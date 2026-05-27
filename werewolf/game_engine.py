"""狼人杀游戏引擎：阶段 FSM、规则结算、胜负判定。"""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Dict, List, Optional

from werewolf.claims import record_vote
from werewolf.speech_analyzer import SpeechParser, apply_speech_analysis
from werewolf.config import (
    HUMAN_PLAYER_ID,
    MAX_DAYS,
    MAX_DISCUSSION_CYCLES,
    VOTE_READY_THRESHOLD,
)
from werewolf.schemas import (
    ROLE_LABELS,
    ROLE_POOL,
    GameState,
    NightRecord,
    Phase,
    PlayerState,
    PublicEvent,
    Role,
    Winner,
)
from werewolf.judge import format_judge_announce


AiActionHandler = Callable[[GameState, str, str], Optional[object]]


class WerewolfEngine:
    """维护全知 GameState，按阶段推进游戏。"""

    def __init__(
        self,
        ai_handler: Optional[AiActionHandler] = None,
        speech_parser: Optional[SpeechParser] = None,
    ) -> None:
        self.ai_handler = ai_handler
        self.speech_parser = speech_parser
        self.state: Optional[GameState] = None

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------
    def new_game(self, human_player_id: str = HUMAN_PLAYER_ID) -> GameState:
        from werewolf.config import PLAYERS

        roles = ROLE_POOL.copy()
        random.shuffle(roles)
        seats = list(range(len(PLAYERS)))
        random.shuffle(seats)
        players: Dict[str, PlayerState] = {}
        for i, profile in enumerate(PLAYERS):
            players[profile.player_id] = PlayerState(
                player_id=profile.player_id,
                display_name=profile.display_name,
                is_human=(profile.player_id == human_player_id),
                role=roles[i],
                alive=True,
                seat=seats[i],
            )

        self.state = GameState(
            players=players,
            phase="setup",
            day_count=0,
            human_player_id=human_player_id,
        )
        seat_order = "、".join(
            p.display_name for p in sorted(players.values(), key=lambda x: x.seat)
        )
        self._log_announce("游戏开始。角色已随机分配，请查看你的身份。")
        self._log_announce(f"本局发言顺序（按座位）：{seat_order}")
        self._start_night()
        return self.state

    def get_state(self) -> GameState:
        if self.state is None:
            raise RuntimeError("游戏尚未开始")
        return self.state

    # ------------------------------------------------------------------
    # 公开查询
    # ------------------------------------------------------------------
    def alive_player_ids(self) -> List[str]:
        s = self.get_state()
        return [
            p.player_id
            for p in sorted(s.players.values(), key=lambda x: x.seat)
            if p.alive
        ]

    def alive_wolves(self) -> List[str]:
        s = self.get_state()
        return [p.player_id for p in s.players.values() if p.alive and p.role == "wolf"]

    def alive_goods(self) -> List[str]:
        s = self.get_state()
        return [p.player_id for p in s.players.values() if p.alive and p.role != "wolf"]

    def public_log_text(self) -> str:
        s = self.get_state()
        lines = []
        for ev in s.public_log:
            if ev.kind == "speech" and ev.player_id:
                name = s.players[ev.player_id].display_name
                lines.append(f"**{name}**：{ev.text}")
            else:
                lines.append(f"*{ev.text}*")
        return "\n\n".join(lines) if lines else "（暂无记录）"

    def current_speaker_id(self) -> Optional[str]:
        s = self.get_state()
        if s.phase != "day_speech_round1":
            return None
        alive = self.alive_player_ids()
        if s.speech_index >= len(alive):
            return None
        return alive[s.speech_index]

    def current_discussion_player_id(self) -> Optional[str]:
        s = self.get_state()
        if s.phase != "day_discussion":
            return None
        alive = self.alive_player_ids()
        if not alive or s.discussion_index >= len(alive):
            return None
        return alive[s.discussion_index]

    def vote_ready_count(self) -> tuple[int, int]:
        """返回 (已申请投票人数, 进入投票所需人数)。"""
        alive = self.alive_player_ids()
        ready = {pid for pid in self.get_state().vote_ready if pid in alive}
        threshold = min(VOTE_READY_THRESHOLD, len(alive))
        return len(ready), threshold

    def human_needs_action(self) -> bool:
        s = self.get_state()
        if s.phase == "game_over":
            return False
        hid = s.human_player_id
        human = s.players[hid]
        if s.phase == "hunter_shot" and s.pending_hunter_id == hid:
            return not s.hunter_shot_decided
        if not human.alive and s.phase in (
            "night_wolf",
            "night_witch",
            "night_witch_poison",
            "night_police",
            "hunter_shot",
            "day_speech_round1",
            "day_discussion",
            "day_vote",
        ):
            return False

        if s.phase == "night_wolf" and human.role == "wolf" and human.alive:
            return hid not in s.current_night.wolf_votes
        if s.phase == "night_witch" and human.role == "witch" and human.alive:
            if not s.current_night.kill_target or s.witch_save_used:
                return False
            return not s.witch_decided
        if s.phase == "night_witch_poison" and human.role == "witch" and human.alive:
            if s.witch_poison_used or s.current_night.witch_used_save:
                return False
            return not s.witch_poison_decided
        if s.phase == "night_police" and human.role == "police" and human.alive:
            return not s.police_decided
        if s.phase == "day_speech_round1":
            speaker = self.current_speaker_id()
            return speaker == hid
        if s.phase == "day_discussion":
            current = self.current_discussion_player_id()
            return current == hid
        if s.phase == "day_vote" and human.alive:
            return hid not in s.day_votes
        return False

    # ------------------------------------------------------------------
    # 人类提交行动
    # ------------------------------------------------------------------
    def submit_wolf_kill(self, player_id: str, target_id: str) -> None:
        self._validate_alive_target(player_id, target_id, allow_self=False)
        s = self.get_state()
        if s.players[player_id].role != "wolf":
            raise ValueError("只有狼人可以刀人")
        s.current_night.wolf_votes[player_id] = target_id
        s.waiting_for_human = False
        self._try_advance_night_wolf()

    def submit_witch_save(self, player_id: str, use_save: bool) -> None:
        s = self.get_state()
        if s.players[player_id].role != "witch":
            raise ValueError("只有女巫可以救人")
        s.witch_decided = True
        if use_save and not s.witch_save_used and s.current_night.kill_target:
            s.current_night.witch_used_save = True
            s.current_night.witch_save_target = s.current_night.kill_target
            s.witch_save_used = True
        s.waiting_for_human = False
        self._advance_from_witch_save()

    def submit_witch_poison(self, player_id: str, use_poison: bool, target_id: Optional[str] = None) -> None:
        s = self.get_state()
        if s.players[player_id].role != "witch":
            raise ValueError("只有女巫可以使用毒药")
        if s.current_night.witch_used_save:
            raise ValueError("今晚已使用解药，不可再使用毒药")
        if s.witch_poison_used:
            raise ValueError("毒药已用完")
        s.witch_poison_decided = True
        if use_poison:
            if not target_id:
                raise ValueError("请选择毒杀目标")
            self._validate_alive_target(player_id, target_id, allow_self=False)
            s.current_night.witch_used_poison = True
            s.current_night.witch_poison_target = target_id
            s.witch_poison_used = True
        s.waiting_for_human = False
        self._advance_from_witch_poison()

    def submit_hunter_shot(self, hunter_id: str, target_id: str) -> None:
        s = self.get_state()
        if s.pending_hunter_id != hunter_id:
            raise ValueError("当前不是猎人开枪阶段")
        if s.players[hunter_id].role != "hunter":
            raise ValueError("只有猎人可以开枪")
        self._validate_alive_target(hunter_id, target_id, allow_self=False)
        s.hunter_shot_decided = True
        s.waiting_for_human = False
        victim_name = s.players[target_id].display_name
        hunter_name = s.players[hunter_id].display_name
        self._kill_player(target_id, trigger_hunter=False)
        self._log_announce(f"{hunter_name} 开枪带走了 {victim_name}。")
        context = s.hunter_shot_context
        s.pending_hunter_id = None
        s.hunter_shot_context = None
        if self._check_win():
            return
        if context == "night":
            self._finish_night_after_hunter()
        elif context == "day_vote":
            self._after_vote(None)

    def submit_police_check(self, player_id: str, target_id: str) -> None:
        self._validate_alive_target(player_id, target_id, allow_self=False)
        s = self.get_state()
        if s.players[player_id].role != "police":
            raise ValueError("只有警察可以验人")
        from werewolf.night_strategy import normalize_police_check

        target_id = normalize_police_check(s, player_id, target_id)
        s.police_decided = True
        s.current_night.police_check_target = target_id
        s.current_night.police_check_result = s.players[target_id].role
        s.police_checks[target_id] = s.players[target_id].role
        s.waiting_for_human = False
        self._advance_from_police()

    def submit_speech(self, player_id: str, speech: str) -> None:
        speech = (speech or "").strip()
        if not speech:
            raise ValueError("发言不能为空")
        s = self.get_state()
        if s.phase != "day_speech_round1":
            raise ValueError("当前不是第一轮发言阶段")
        if self.current_speaker_id() != player_id:
            raise ValueError("还没轮到你发言")
        self._log_speech(player_id, speech)
        s.speech_index += 1
        s.waiting_for_human = False
        self._try_advance_round1()

    def submit_discussion_speak(self, player_id: str, speech: str) -> None:
        speech = (speech or "").strip()
        if not speech:
            raise ValueError("发言不能为空")
        self._validate_discussion_turn(player_id)
        self.get_state().waiting_for_human = False
        self._apply_discussion_action(player_id, "speak", speech)

    def submit_discussion_pass(self, player_id: str) -> None:
        self._validate_discussion_turn(player_id)
        self.get_state().waiting_for_human = False
        self._apply_discussion_action(player_id, "pass", None)

    def submit_discussion_call_vote(self, player_id: str) -> None:
        self._validate_discussion_turn(player_id)
        self.get_state().waiting_for_human = False
        self._apply_discussion_action(player_id, "call_vote", None)

    def submit_vote(self, player_id: str, target_id: str) -> None:
        self._validate_alive_target(player_id, target_id, allow_self=False)
        s = self.get_state()
        if not s.players[player_id].alive:
            raise ValueError("你已出局")
        s.day_votes[player_id] = target_id
        record_vote(s, player_id, target_id)
        s.waiting_for_human = False
        self._try_advance_day_vote()

    # ------------------------------------------------------------------
    # AI 自动推进
    # ------------------------------------------------------------------
    def run_ai_turns(self) -> None:
        """尽可能推进 AI 行动，直到需要人类输入或阶段结束。"""
        for _ in self.iter_ai_turns():
            pass

    def iter_ai_turns(self):
        """尽可能推进 AI；行动前后各 yield 一次，供 UI 展示进度。"""
        guard = 0
        while guard < 50:
            guard += 1
            s = self.get_state()
            if s.phase == "game_over":
                yield {"event": "done", "progress": self.ai_progress_snapshot()}
                return
            if self.human_needs_action():
                s.waiting_for_human = True
                yield {"event": "wait_human", "progress": self.ai_progress_snapshot()}
                return

            yield {"event": "before", "progress": self.ai_progress_snapshot()}
            progressed = self._run_one_ai_step()
            if not progressed:
                self._auto_advance_phase()
                if self.get_state().phase == s.phase and not self.human_needs_action():
                    break
            yield {"event": "after", "progress": self.ai_progress_snapshot()}

    def ai_progress_snapshot(self) -> Dict[str, object]:
        """返回当前 AI 推进状态，供 UI 展示非阻塞进度。

        不向 UI 暴露具体玩家或神职身份，避免夜间/私密决策泄露信息。
        """
        s = self.get_state()
        phase = s.phase
        total = 1
        done = 0
        message = "AI 推进中…"

        if phase in ("night_wolf", "night_witch", "night_witch_poison", "night_police", "night_resolve"):
            total = 4
            step = {
                "night_wolf": 0,
                "night_witch": 1,
                "night_witch_poison": 2,
                "night_police": 3,
                "night_resolve": 4,
            }[phase]
            done = step
            if phase == "night_resolve":
                message = "夜间结算中…"
            else:
                message = "夜晚行动进行中…"
        elif phase == "hunter_shot":
            total = 1
            done = 1 if s.hunter_shot_decided else 0
            message = "技能结算中…" if not s.hunter_shot_decided else "技能结算完成"
        elif phase == "day_speech_round1":
            alive = self.alive_player_ids()
            total = max(len(alive), 1)
            done = min(s.speech_index, len(alive))
            current = done + 1 if done < total else total
            message = f"第一轮发言进行中（{current}/{total}）"
        elif phase == "day_discussion":
            alive = self.alive_player_ids()
            total = max(len(alive), 1)
            done = min(s.discussion_index, len(alive))
            current = done + 1 if done < total else total
            message = f"自由讨论第 {s.discussion_cycle} 轮（{current}/{total}）"
        elif phase == "day_vote":
            alive = self.alive_player_ids()
            total = max(len(alive), 1)
            done = len([pid for pid in alive if pid in s.day_votes])
            pending = total - done
            if pending > 1:
                message = "多名玩家投票中…"
            elif pending == 1:
                message = "等待最后一位投票…"
            else:
                message = "投票统计中…"
        elif phase == "day_announce":
            message = "天亮公告中…"
        elif phase == "game_over":
            done = total
            message = "游戏已结束"

        percent = int((done / total) * 100) if total else 0
        return {
            "phase": phase,
            "message": message,
            "done": done,
            "total": total,
            "percent": max(0, min(percent, 100)),
        }

    def _run_one_ai_step(self) -> bool:
        s = self.get_state()
        phase = s.phase

        if phase == "night_wolf":
            for wid in self.alive_wolves():
                if wid in s.current_night.wolf_votes:
                    continue
                if s.players[wid].is_human:
                    return False
                target = self._ai_wolf_kill(wid)
                s.current_night.wolf_votes[wid] = target
                return True
            self._try_advance_night_wolf()
            return True

        if phase == "night_witch":
            witch = self._find_role_player("witch")
            if (
                witch is None
                or not witch.alive
                or s.witch_save_used
                or not s.current_night.kill_target
            ):
                if not s.witch_decided:
                    s.witch_decided = True
                self._advance_from_witch_save()
                return True
            if s.witch_decided:
                self._advance_from_witch_save()
                return True
            if witch.is_human:
                return False
            use_save = self._ai_witch_save(witch.player_id)
            s.witch_decided = True
            if use_save:
                s.current_night.witch_used_save = True
                s.current_night.witch_save_target = s.current_night.kill_target
                s.witch_save_used = True
            self._advance_from_witch_save()
            return True

        if phase == "night_witch_poison":
            witch = self._find_role_player("witch")
            if (
                witch is None
                or not witch.alive
                or s.witch_poison_used
                or s.current_night.witch_used_save
            ):
                if not s.witch_poison_decided:
                    s.witch_poison_decided = True
                self._advance_from_witch_poison()
                return True
            if s.witch_poison_decided:
                self._advance_from_witch_poison()
                return True
            if witch.is_human:
                return False
            use_poison, target = self._ai_witch_poison(witch.player_id)
            s.witch_poison_decided = True
            if use_poison and target:
                s.current_night.witch_used_poison = True
                s.current_night.witch_poison_target = target
                s.witch_poison_used = True
            self._advance_from_witch_poison()
            return True

        if phase == "hunter_shot":
            hunter_id = s.pending_hunter_id
            if not hunter_id:
                self._resolve_hunter_shot_timeout()
                return True
            hunter = s.players.get(hunter_id)
            if hunter is None or hunter.role != "hunter":
                self._resolve_hunter_shot_timeout()
                return True
            if s.hunter_shot_decided:
                self._resolve_hunter_shot_timeout()
                return True
            if hunter.is_human:
                return False
            target = self._ai_hunter_shot(hunter_id)
            s.hunter_shot_decided = True
            victim_name = s.players[target].display_name
            hunter_name = hunter.display_name
            self._kill_player(target, trigger_hunter=False)
            self._log_announce(f"{hunter_name} 开枪带走了 {victim_name}。")
            context = s.hunter_shot_context
            s.pending_hunter_id = None
            s.hunter_shot_context = None
            if self._check_win():
                return True
            if context == "night":
                self._finish_night_after_hunter()
            elif context == "day_vote":
                self._after_vote(None)
            return True

        if phase == "night_police":
            police = self._find_role_player("police")
            if police is None or not police.alive:
                self._advance_from_police()
                return True
            if s.police_decided:
                self._advance_from_police()
                return True
            if police.is_human:
                return False
            target = self._ai_police_check(police.player_id)
            s.police_decided = True
            s.current_night.police_check_target = target
            s.current_night.police_check_result = s.players[target].role
            s.police_checks[target] = s.players[target].role
            self._advance_from_police()
            return True

        if phase == "day_speech_round1":
            speaker = self.current_speaker_id()
            if speaker is None:
                self._start_day_discussion()
                return True
            if s.players[speaker].is_human:
                return False
            text = self._ai_speech(speaker, round1=True)
            self._log_speech(speaker, text)
            s.speech_index += 1
            if s.speech_index >= len(self.alive_player_ids()):
                self._start_day_discussion()
            return True

        if phase == "day_discussion":
            current = self.current_discussion_player_id()
            if current is None:
                self._check_discussion_vote_ready()
                return True
            if s.players[current].is_human:
                return False
            action, speech = self._ai_discussion(current)
            self._apply_discussion_action(current, action, speech)
            return True

        if phase == "day_vote":
            pending_ai = [
                pid for pid in self.alive_player_ids()
                if pid not in s.day_votes and not s.players[pid].is_human
            ]
            if pending_ai:
                votes = self._collect_ai_votes_parallel(pending_ai)
                for pid in pending_ai:
                    if pid in s.day_votes or not s.players[pid].alive:
                        continue
                    target, reason = votes[pid]
                    s.day_votes[pid] = target
                    record_vote(s, pid, target, reason)
                return True
            self._resolve_day_vote()
            return True

        return False

    def _auto_advance_phase(self) -> None:
        s = self.get_state()
        if s.phase == "night_resolve":
            self._resolve_night()
        elif s.phase == "day_announce":
            self._start_day_speech_round1()
        elif s.phase == "night_wolf" and len(s.current_night.wolf_votes) >= len(self.alive_wolves()):
            self._try_advance_night_wolf()

    # ------------------------------------------------------------------
    # AI fallback / handler
    # ------------------------------------------------------------------
    def _ai_wolf_kill(self, wolf_id: str) -> str:
        from werewolf.night_strategy import normalize_wolf_kill, pick_wolf_kill_fallback

        if self.ai_handler:
            result = self.ai_handler(self.get_state(), wolf_id, "wolf_kill")
            if isinstance(result, str) and self._is_valid_target(wolf_id, result, allow_self=False):
                return normalize_wolf_kill(self.get_state(), wolf_id, result)
        return pick_wolf_kill_fallback(self.get_state(), wolf_id)

    def _ai_witch_save(self, witch_id: str) -> bool:
        if self.ai_handler:
            result = self.ai_handler(self.get_state(), witch_id, "witch_save")
            if isinstance(result, bool):
                return result
        return random.random() < 0.5

    def _ai_witch_poison(self, witch_id: str) -> tuple[bool, Optional[str]]:
        if self.ai_handler:
            result = self.ai_handler(self.get_state(), witch_id, "witch_poison")
            if isinstance(result, tuple) and len(result) == 2:
                use_poison, target = result
                if not use_poison:
                    return False, None
                if isinstance(target, str) and self._is_valid_target(witch_id, target, allow_self=False):
                    return True, target
            if hasattr(result, "use_poison"):
                use_poison = bool(result.use_poison)
                target = getattr(result, "target_id", None)
                if not use_poison:
                    return False, None
                if isinstance(target, str) and self._is_valid_target(witch_id, target, allow_self=False):
                    return True, target
        return False, None

    def _ai_hunter_shot(self, hunter_id: str) -> str:
        if self.ai_handler:
            result = self.ai_handler(self.get_state(), hunter_id, "hunter_shot")
            if isinstance(result, str) and self._is_valid_target(hunter_id, result, allow_self=False):
                return result
        candidates = [p for p in self.alive_player_ids() if p != hunter_id]
        if not candidates:
            raise RuntimeError("猎人开枪无合法目标")
        return random.choice(candidates)

    def _ai_police_check(self, police_id: str) -> str:
        from werewolf.night_strategy import normalize_police_check, pick_police_check_fallback

        if self.ai_handler:
            result = self.ai_handler(self.get_state(), police_id, "police_check")
            if isinstance(result, str) and self._is_valid_target(police_id, result, allow_self=False):
                return normalize_police_check(self.get_state(), police_id, result)
        return pick_police_check_fallback(self.get_state(), police_id)

    def _ai_speech(self, player_id: str, *, round1: bool = False) -> str:
        action_type = "day_speech_round1" if round1 else "day_speech"
        if self.ai_handler:
            result = self.ai_handler(self.get_state(), player_id, action_type)
            if isinstance(result, str) and result.strip():
                return result.strip()
        name = self.get_state().players[player_id].display_name
        return f"我是{name}，目前信息还不够，建议大家多发言。"

    def _ai_discussion(self, player_id: str) -> tuple[str, Optional[str]]:
        if self.ai_handler:
            result = self.ai_handler(self.get_state(), player_id, "discussion_action")
            if isinstance(result, tuple) and len(result) == 2:
                action, speech = result
                if action in ("speak", "pass", "call_vote"):
                    return action, speech
            if hasattr(result, "action"):
                return result.action, getattr(result, "speech", None)
        r = random.random()
        if r < 0.25:
            return "call_vote", None
        if r < 0.45:
            return "pass", None
        return "speak", self._ai_speech(player_id)

    def _ai_vote(self, player_id: str) -> tuple[str, Optional[str]]:
        if self.ai_handler:
            result = self.ai_handler(self.get_state(), player_id, "day_vote")
            if isinstance(result, tuple) and len(result) == 2:
                target, reason = result
                if isinstance(target, str) and self._is_valid_target(player_id, target, allow_self=False):
                    return target, str(reason) if reason else None
            if hasattr(result, "vote_target"):
                target = result.vote_target
                reason = getattr(result, "reason", None)
                if isinstance(target, str) and self._is_valid_target(player_id, target, allow_self=False):
                    return target, reason
            if isinstance(result, str) and self._is_valid_target(player_id, result, allow_self=False):
                return result, None
        return self._fallback_vote(player_id)

    def _fallback_vote(self, player_id: str) -> tuple[str, Optional[str]]:
        candidates = [p for p in self.alive_player_ids() if p != player_id]
        if not candidates:
            return player_id, None
        return random.choice(candidates), "fallback random valid target"

    def _collect_ai_votes_parallel(
        self,
        voter_ids: List[str],
    ) -> Dict[str, tuple[str, Optional[str]]]:
        """并行收集 AI 投票；统一落盘，避免并发写 GameState。"""
        if len(voter_ids) <= 1:
            pid = voter_ids[0]
            return {pid: self._ai_vote(pid)}

        results: Dict[str, tuple[str, Optional[str]]] = {}
        max_workers = min(len(voter_ids), 8)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self._ai_vote, pid): pid for pid in voter_ids}
            for future in as_completed(futures):
                pid = futures[future]
                try:
                    target, reason = future.result()
                except Exception:
                    target, reason = self._fallback_vote(pid)
                if not self._is_valid_target(pid, target, allow_self=False):
                    target, reason = self._fallback_vote(pid)
                results[pid] = (target, reason)
        return results

    # ------------------------------------------------------------------
    # 阶段推进
    # ------------------------------------------------------------------
    def _start_night(self) -> None:
        s = self.get_state()
        s.day_count += 1
        s.current_night = NightRecord(day=s.day_count)
        s.witch_decided = False
        s.witch_poison_decided = False
        s.police_decided = False
        s.pending_hunter_id = None
        s.hunter_shot_context = None
        s.hunter_shot_decided = False
        s.phase = "night_wolf"
        s.waiting_for_human = False
        self._log_announce(f"第 {s.day_count} 天夜晚降临，狼人请行动。")

    def _try_advance_night_wolf(self) -> None:
        s = self.get_state()
        wolves = self.alive_wolves()
        if not wolves:
            self._log_announce("没有存活狼人，跳过刀人。")
            self._enter_witch_phase(skip_save_announce=True)
            return
        if len(s.current_night.wolf_votes) < len(wolves):
            return
        votes = list(s.current_night.wolf_votes.values())
        if len(set(votes)) == 1:
            s.current_night.kill_target = votes[0]
        else:
            s.current_night.kill_target = random.choice(votes)
        self._log_announce("狼人行动完毕。")
        self._enter_witch_phase()

    def _enter_witch_phase(self, *, skip_save_announce: bool = False) -> None:
        s = self.get_state()
        s.phase = "night_witch"
        s.witch_decided = False
        s.witch_poison_decided = False
        witch = self._find_role_player("witch")
        if witch is None or not witch.alive:
            self._advance_from_witch_save()
            return
        if skip_save_announce or not s.current_night.kill_target or s.witch_save_used:
            if not s.witch_decided:
                s.witch_decided = True
            self._advance_from_witch_save()
            return
        if not skip_save_announce:
            self._log_announce("女巫请决定是否使用解药（解药与毒药同一晚不可同用）。")

    def _should_run_witch_poison_phase(self) -> bool:
        s = self.get_state()
        witch = self._find_role_player("witch")
        if witch is None or not witch.alive:
            return False
        if s.witch_poison_used:
            return False
        if s.current_night.witch_used_save:
            return False
        return True

    def _advance_from_witch_save(self) -> None:
        if self._should_run_witch_poison_phase():
            s = self.get_state()
            s.phase = "night_witch_poison"
            s.witch_poison_decided = False
            self._log_announce("女巫还可选择是否使用毒药（今晚已用解药则不可再用毒药）。")
            return
        self._advance_from_witch_poison()

    def _advance_from_witch_poison(self) -> None:
        s = self.get_state()
        s.phase = "night_police"
        self._log_announce("女巫行动完毕。警察请查验。")

    def _advance_from_police(self) -> None:
        s = self.get_state()
        s.phase = "night_resolve"
        self._resolve_night()

    def _resolve_night(self) -> None:
        s = self.get_state()
        deaths: List[str] = []
        target = s.current_night.kill_target
        if target and s.players[target].alive:
            if s.current_night.witch_used_save and s.current_night.witch_save_target == target:
                pass
            else:
                self._kill_player(target, deaths, trigger_hunter=True)

        poison_target = s.current_night.witch_poison_target
        if (
            s.current_night.witch_used_poison
            and poison_target
            and s.players[poison_target].alive
        ):
            self._kill_player(poison_target, deaths, trigger_hunter=False)

        s.current_night.deaths = deaths
        if not deaths:
            self._log_announce("昨夜平安，无人死亡。")

        if s.pending_hunter_id:
            s.phase = "hunter_shot"
            s.hunter_shot_context = "night"
            s.hunter_shot_decided = False
            hunter_name = s.players[s.pending_hunter_id].display_name
            self._log_announce(f"{hunter_name} 是猎人，请选择要带走的玩家。")
            return

        self._finish_night_after_hunter()

    def _finish_night_after_hunter(self) -> None:
        s = self.get_state()
        s.night_history.append(s.current_night)
        if self._check_win():
            return
        s.phase = "day_announce"
        self._log_announce(f"天亮了。第 {s.day_count} 天讨论开始。")
        self._start_day_speech_round1()

    def _resolve_hunter_shot_timeout(self) -> None:
        """猎人阶段异常时跳过（不应常见）。"""
        s = self.get_state()
        context = s.hunter_shot_context
        s.pending_hunter_id = None
        s.hunter_shot_context = None
        s.hunter_shot_decided = True
        if context == "night":
            self._finish_night_after_hunter()
        elif context == "day_vote":
            self._after_vote(None)

    def _kill_player(
        self,
        player_id: str,
        deaths: Optional[List[str]] = None,
        *,
        trigger_hunter: bool,
    ) -> None:
        s = self.get_state()
        if not s.players[player_id].alive:
            return
        s.players[player_id].alive = False
        if deaths is not None:
            deaths.append(player_id)
        self._log_death(player_id)
        if trigger_hunter and s.players[player_id].role == "hunter" and s.pending_hunter_id is None:
            s.pending_hunter_id = player_id

    def _start_day_speech_round1(self) -> None:
        s = self.get_state()
        s.phase = "day_speech_round1"
        s.speech_index = 0
        s.waiting_for_human = False
        self._log_announce(format_judge_announce(s))
        self._log_announce("第一轮：请存活玩家按座位依次发言。")

    def _try_advance_round1(self) -> None:
        s = self.get_state()
        alive = self.alive_player_ids()
        if s.speech_index >= len(alive):
            self._start_day_discussion()

    def _start_day_discussion(self) -> None:
        s = self.get_state()
        s.phase = "day_discussion"
        s.discussion_index = 0
        s.discussion_cycle = 1
        s.vote_ready = []
        s.waiting_for_human = False
        self._log_announce(
            "第一轮发言结束，进入自由讨论。"
            "每位玩家轮到时可以选择：发言、过、或申请进入投票。"
            f"当 {min(VOTE_READY_THRESHOLD, len(self.alive_player_ids()))} 名存活玩家申请投票后，开始放逐投票；"
            f"若讨论达到 {MAX_DISCUSSION_CYCLES} 轮仍未达成，也会自动进入投票。"
        )

    def _validate_discussion_turn(self, player_id: str) -> None:
        s = self.get_state()
        if s.phase != "day_discussion":
            raise ValueError("当前不是自由讨论阶段")
        if self.current_discussion_player_id() != player_id:
            raise ValueError("还没轮到你行动")

    def _apply_discussion_action(
        self, player_id: str, action: str, speech: Optional[str]
    ) -> None:
        s = self.get_state()
        name = s.players[player_id].display_name
        if action == "speak":
            text = (speech or "").strip() or self._ai_speech(player_id)
            self._log_speech(player_id, text)
            if self._speech_implies_call_vote(text) and player_id not in s.vote_ready:
                s.vote_ready.append(player_id)
                s.public_log.append(
                    PublicEvent(
                        kind="announce",
                        text=f"{name} 申请进入投票。",
                        day=s.day_count,
                    )
                )
        elif action == "pass":
            s.public_log.append(
                PublicEvent(kind="announce", text=f"{name} 选择过。", day=s.day_count)
            )
        elif action == "call_vote":
            text = (speech or "").strip()
            if text:
                self._log_speech(player_id, text)
            if player_id not in s.vote_ready:
                s.vote_ready.append(player_id)
                s.public_log.append(
                    PublicEvent(
                        kind="announce",
                        text=f"{name} 申请进入投票。",
                        day=s.day_count,
                    )
                )
        self._advance_discussion_turn()

    @staticmethod
    def _speech_implies_call_vote(text: str) -> bool:
        neg = ("不要投票", "别投票", "先别投", "不急着投票", "不建议投票")
        if any(n in text for n in neg):
            return False
        keys = (
            "申请投票",
            "申请进入投票",
            "赶紧投票",
            "开始投票",
            "直接投票",
            "请大家投票",
            "可以投票",
            "建议大家投票",
            "先投一个",
            "先投票",
            "现在投票",
            "进入投票",
        )
        return any(k in text for k in keys)

    def _advance_discussion_turn(self) -> None:
        s = self.get_state()
        alive = self.alive_player_ids()
        if not alive:
            return
        s.discussion_index += 1
        if s.discussion_index >= len(alive):
            s.discussion_index = 0
            if s.discussion_cycle >= MAX_DISCUSSION_CYCLES:
                self._start_day_vote(force=True)
                return
            s.discussion_cycle += 1
            self._log_announce(f"自由讨论第 {s.discussion_cycle} 轮开始。")
        self._check_discussion_vote_ready()

    def _check_discussion_vote_ready(self) -> None:
        ready, threshold = self.vote_ready_count()
        if threshold > 0 and ready >= threshold:
            self._start_day_vote()

    def _start_day_vote(self, *, force: bool = False) -> None:
        s = self.get_state()
        s.phase = "day_vote"
        s.day_votes = {}
        s.waiting_for_human = False
        ready, threshold = self.vote_ready_count()
        if force:
            self._log_announce(
                f"自由讨论已达 {MAX_DISCUSSION_CYCLES} 轮，自动进入放逐投票。"
                "请投票放逐一名玩家，平票则无人出局。"
            )
        else:
            self._log_announce(
                f"申请投票已达 {ready}/{threshold}，发言结束，请投票放逐一名玩家。平票则无人出局。"
            )

    def _try_advance_day_vote(self) -> None:
        s = self.get_state()
        if len(s.day_votes) < len(self.alive_player_ids()):
            return
        self._resolve_day_vote()

    def _resolve_day_vote(self) -> None:
        s = self.get_state()
        tally: Dict[str, int] = {}
        for target in s.day_votes.values():
            tally[target] = tally.get(target, 0) + 1
        if not tally:
            self._after_vote(None)
            return
        max_votes = max(tally.values())
        top = [t for t, c in tally.items() if c == max_votes]
        if len(top) > 1:
            self._log_announce(f"投票平票（{max_votes} 票），今日无人出局。")
            self._after_vote(None)
            return
        eliminated = top[0]
        name = s.players[eliminated].display_name
        max_votes = tally[eliminated]
        self._log_announce(f"投票结果：{name} 以 {max_votes} 票被放逐。")
        self._kill_player(eliminated, trigger_hunter=True)
        if s.pending_hunter_id:
            s.phase = "hunter_shot"
            s.hunter_shot_context = "day_vote"
            s.hunter_shot_decided = False
            hunter_name = s.players[s.pending_hunter_id].display_name
            self._log_announce(f"{hunter_name} 是猎人，请选择要带走的玩家。")
            return
        self._after_vote(eliminated)

    def _after_vote(self, eliminated: Optional[str]) -> None:
        if self._check_win():
            return
        if self.get_state().day_count >= MAX_DAYS:
            self._end_game("good", "达到最大天数，好人阵营获胜。")
            return
        self._start_night()

    def _check_win(self) -> bool:
        s = self.get_state()
        wolves = len(self.alive_wolves())
        goods = len(self.alive_goods())
        if wolves == 0:
            self._end_game("good", "所有狼人已被消灭，好人阵营获胜！")
            return True
        if wolves >= goods:
            self._end_game("wolf", "狼人数量已达到或超过好人，狼人阵营获胜！")
            return True
        return False

    def _end_game(self, winner: Winner, message: str) -> None:
        s = self.get_state()
        s.phase = "game_over"
        s.winner = winner
        s.waiting_for_human = False
        self._log_announce(message)

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------
    def _find_role_player(self, role: Role) -> Optional[PlayerState]:
        for p in self.get_state().players.values():
            if p.role == role:
                return p
        return None

    def _validate_alive_target(self, actor_id: str, target_id: str, allow_self: bool) -> None:
        if not self._is_valid_target(actor_id, target_id, allow_self):
            raise ValueError(f"非法目标: {target_id}")

    def _is_valid_target(self, actor_id: str, target_id: str, allow_self: bool) -> bool:
        s = self.get_state()
        if target_id not in s.players:
            return False
        if not s.players[target_id].alive:
            return False
        if not allow_self and target_id == actor_id:
            return False
        return True

    def _log_announce(self, text: str) -> None:
        s = self.get_state()
        s.public_log.append(PublicEvent(kind="announce", text=text, day=s.day_count))

    def _log_speech(self, player_id: str, text: str) -> None:
        s = self.get_state()
        s.public_log.append(PublicEvent(kind="speech", text=text, player_id=player_id, day=s.day_count))
        if self.speech_parser is not None:
            record = self.speech_parser(s, player_id, text)
            if record is not None:
                apply_speech_analysis(s, record)

    def _log_death(self, player_id: str) -> None:
        s = self.get_state()
        p = s.players[player_id]
        role_label = ROLE_LABELS[p.role]
        s.public_log.append(
            PublicEvent(
                kind="death",
                text=f"{p.display_name} 死亡，身份揭晓：**{role_label}**。",
                player_id=player_id,
                day=s.day_count,
            )
        )
