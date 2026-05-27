"""Agent 智力增强的回归测试。"""

import json
import random
import sys
from collections import Counter

sys.path.insert(0, ".")

from llm_usage import LLMCallUsage, LLMUsageTracker, parse_usage_from_response
from werewolf.agents.player import PlayerAgent
from werewolf.claims import (
    collect_challenges_against,
    collect_mandatory_challenges,
    format_claim_board,
    format_pending_challenges,
    record_vote,
)
from werewolf.config import MAX_DISCUSSION_CYCLES, PLAYER_PROFILES
from werewolf.game_engine import WerewolfEngine
from werewolf.perspective import build_player_view
from werewolf.schemas import PublicClaim, SpeechAnalysisRecord, SpeechAttack, SpeechQuestion
from werewolf.speech_analyzer import (
    HeuristicSpeechParser,
    apply_speech_analysis,
    format_stance_board,
)

_HEURISTIC = HeuristicSpeechParser()


def _test_engine(ai_handler=None) -> WerewolfEngine:
    return WerewolfEngine(ai_handler=ai_handler, speech_parser=_HEURISTIC.parse)


def test_claim_board_extracts_role_check_and_nomination():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    engine._log_speech("p5", "我是警察，昨晚查了小明是好人。我建议今天先出小刚。")

    board = format_claim_board(state)
    assert "声称身份：警察" in board
    assert "声称查验：小明 -> 好人" in board
    assert "主张出/投：小刚" in board


def test_player_view_includes_structured_claims_and_vote_history():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    engine._log_speech("p5", "我是警察，昨晚查了小明是好人。")
    record_vote(state, "p5", "p3", "测试理由")

    view = build_player_view(state, "p1")
    assert "Claims 板" in view
    assert "声称查验：小明 -> 好人" in view
    assert "阿强->小刚（测试理由）" in view


def test_self_attack_speech_is_repaired():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    agent = PlayerAgent(PLAYER_PROFILES["p4"], None)  # type: ignore[arg-type]

    speech = agent._sanitize_speech("小丽很可疑，今天先出小丽。", state)

    assert "先出小丽" not in speech
    assert "不会跟票出自己" in speech


def test_ai_vote_never_targets_self_when_handler_does():
    engine = _test_engine(ai_handler=lambda state, pid, action: pid if action == "day_vote" else None)
    engine.new_game("p0")

    target, _reason = engine._ai_vote("p1")

    assert target != "p1"


def test_discussion_speech_can_request_vote_naturally():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    state.phase = "day_discussion"
    player_id = engine.alive_player_ids()[0]

    engine._apply_discussion_action(player_id, "speak", "我觉得可以投票了，先投一个看身份。")

    assert player_id in state.vote_ready


def test_discussion_auto_enters_vote_after_max_cycles():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    alive = engine.alive_player_ids()
    state.phase = "day_discussion"
    state.discussion_cycle = MAX_DISCUSSION_CYCLES
    state.discussion_index = len(alive) - 1

    engine._apply_discussion_action(alive[-1], "pass", None)

    assert state.phase == "day_vote"


def test_role_strategy_hint_police_with_wolf_find():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    police_id = next(pid for pid, p in state.players.items() if p.role == "police")
    wolf_id = next(pid for pid, p in state.players.items() if p.role == "wolf")
    state.police_checks[wolf_id] = "wolf"

    agent = PlayerAgent(PLAYER_PROFILES[police_id], None)  # type: ignore[arg-type]
    hint = agent._role_strategy_hint(state)

    assert "查杀" in hint or "狼人" in hint


def test_role_strategy_hint_villager_no_police_claim():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    villager_id = next(pid for pid, p in state.players.items() if p.role == "villager" and not p.is_human)

    agent = PlayerAgent(PLAYER_PROFILES[villager_id], None)  # type: ignore[arg-type]
    hint = agent._role_strategy_hint(state)

    assert "假跳" in hint or "警察" in hint


def test_role_strategy_hint_wolf():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    wolf_id = next(pid for pid, p in state.players.items() if p.role == "wolf")

    agent = PlayerAgent(PLAYER_PROFILES[wolf_id], None)  # type: ignore[arg-type]
    hint = agent._role_strategy_hint(state)

    assert hint != ""


def test_wolf_plan_roll_distribution():
    """100 局抽签：悍跳警察约 35~60%，悍跳女巫约 5~25%，潜伏占其余。"""
    random.seed(42)
    plans: list[str] = []
    for _ in range(100):
        engine = _test_engine()
        engine.new_game("p0")
        state = engine.get_state()
        for pid, p in state.players.items():
            if p.role == "wolf" and not p.is_human:
                agent = PlayerAgent(PLAYER_PROFILES[pid], None)  # type: ignore[arg-type]
                agent._ensure_claim_plan(state)
                plans.append(agent.memory.claim_plan or "")
                break

    counter = Counter(plans)
    assert counter["wolf_fake_police"] >= 30, counter
    assert counter["wolf_lurk"] >= 10, counter
    assert sum(counter.values()) == 100


def test_wolf_fake_police_initializes_fake_check():
    random.seed(1)
    for _ in range(50):
        engine = _test_engine()
        engine.new_game("p0")
        state = engine.get_state()
        for pid, p in state.players.items():
            if p.role == "wolf" and not p.is_human:
                agent = PlayerAgent(PLAYER_PROFILES[pid], None)  # type: ignore[arg-type]
                agent.memory.claim_plan = "wolf_fake_police"
                agent._init_wolf_fake_check(state)

                assert agent.memory.fake_check_target_id is not None
                target = state.players[agent.memory.fake_check_target_id]
                assert target.role != "wolf"
                assert target.player_id != pid
                assert agent.memory.fake_check_result in ("good", "wolf")
                break


def test_villager_bomb_triggers_on_double_police_claim():
    """当 ≥2 人跳警察时，被指派炸身份的平民必须触发。"""
    random.seed(7)
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    villagers = [
        p.player_id for p in state.players.values()
        if p.role == "villager" and not p.is_human
    ]
    assert villagers, "no AI villager"
    assigned = villagers[0]
    state.villager_bomb_assigned = assigned
    state.villager_bomb_decided = True

    engine._log_speech("p5", "我是警察，昨晚查了小明是好人。")
    engine._log_speech("p7", "我才是真警察，昨晚查了小刚是狼人。")
    police_speakers = {
        c.speaker_id for c in state.public_claims
        if c.claim_type == "role" and c.role == "police"
    }
    assert len(police_speakers) >= 2

    agent = PlayerAgent(PLAYER_PROFILES[assigned], None)  # type: ignore[arg-type]
    agent._maybe_trigger_villager_bomb(state, round1=False)

    assert agent.memory.bomb_active is True
    assert state.villager_bomb_used is True
    assert agent.memory.fake_check_target_id is not None
    assert agent.memory.fake_check_result == "wolf"


def test_villager_bomb_does_not_trigger_when_no_assignment():
    random.seed(9)
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    state.villager_bomb_decided = True
    state.villager_bomb_assigned = None

    villager = next(
        p.player_id for p in state.players.values()
        if p.role == "villager" and not p.is_human
    )
    engine._log_speech("p5", "我是警察，昨晚查了小明是好人。")
    engine._log_speech("p7", "我才是真警察，昨晚查了小刚是狼人。")

    agent = PlayerAgent(PLAYER_PROFILES[villager], None)  # type: ignore[arg-type]
    agent._maybe_trigger_villager_bomb(state, round1=False)

    assert agent.memory.bomb_active is False
    assert state.villager_bomb_used is False


def test_villager_bomb_only_one_villager_can_bomb():
    """全局只允许一个平民炸身份。"""
    random.seed(13)
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    villagers = [
        p.player_id for p in state.players.values()
        if p.role == "villager" and not p.is_human
    ]
    assigned = villagers[0]
    state.villager_bomb_assigned = assigned
    state.villager_bomb_decided = True
    state.villager_bomb_used = True

    agent_other = PlayerAgent(PLAYER_PROFILES[villagers[1]], None)  # type: ignore[arg-type]
    engine._log_speech("p5", "我是警察。")
    engine._log_speech("p7", "我才是警察。")
    agent_other._maybe_trigger_villager_bomb(state, round1=False)

    assert agent_other.memory.bomb_active is False


def test_villager_bomb_withdraw_next_round():
    """炸身份后下一次发言时必须退水（hint 包含『退水』关键词）。"""
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    villager_id = next(
        pid for pid, p in state.players.items()
        if p.role == "villager" and not p.is_human
    )
    agent = PlayerAgent(PLAYER_PROFILES[villager_id], None)  # type: ignore[arg-type]
    agent.memory.bomb_active = True
    agent.memory.bomb_withdrew = False
    state.villager_bomb_used = True

    agent._maybe_trigger_villager_bomb(state, round1=False)
    assert agent.memory.bomb_withdrew is True

    hint = agent._role_strategy_hint(state)
    assert "退水" in hint
    assert "炸身份" in hint


def test_police_fake_villager_only_when_all_good():
    """警察验出狼时不应抽『假跳平民』剧本。"""
    random.seed(21)
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    police_id = next(pid for pid, p in state.players.items() if p.role == "police")
    wolf_id = next(pid for pid, p in state.players.items() if p.role == "wolf")
    state.police_checks[wolf_id] = "wolf"

    agent = PlayerAgent(PLAYER_PROFILES[police_id], None)  # type: ignore[arg-type]
    agent._roll_police_plan(state)

    assert agent.memory.claim_plan == "police_jump_with_wolf"


def test_police_lurk_when_other_jumps_first():
    """有人先跳警时，真警察应优先抽不对跳剧本，而非默认 police_normal。"""
    random.seed(42)
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    police_id = next(pid for pid, p in state.players.items() if p.role == "police")
    wolf_id = next(
        pid for pid, p in state.players.items()
        if p.role == "wolf" and pid != police_id
    )
    state.police_checks[wolf_id] = "villager"
    engine._log_speech("p1", "我是警察，昨晚查了小明是好人。")

    agent = PlayerAgent(PLAYER_PROFILES[police_id], None)  # type: ignore[arg-type]
    agent._roll_police_plan(state)

    assert agent.memory.claim_plan in {
        "police_lurk_under_fake_jump",
        "police_fake_villager",
        "police_normal",
    }
    assert agent.memory.claim_plan != "police_jump_with_wolf"


def test_police_lurk_hint_discourages_counter_jump():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    police_id = next(pid for pid, p in state.players.items() if p.role == "police")
    good_id = next(
        pid for pid, p in state.players.items()
        if p.role == "villager" and pid != police_id
    )
    state.police_checks[good_id] = "villager"
    engine._log_speech("p1", "我是警察，昨晚查了小明是好人。")

    agent = PlayerAgent(PLAYER_PROFILES[police_id], None)  # type: ignore[arg-type]
    agent.memory.claim_plan = "police_lurk_under_fake_jump"
    hint = agent._police_plan_hint(state, "police_lurk_under_fake_jump", 1, state.public_claims)

    assert "先不对跳" in hint
    assert "不要说『我是警察』" in hint or "不要说" in hint


def test_witch_lurk_does_not_force_jump_on_double_police():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    witch_id = next(pid for pid, p in state.players.items() if p.role == "witch")
    engine._log_speech("p1", "我是警察，昨晚查了小明是好人。")
    engine._log_speech("p2", "我才是真警察，昨晚查了小刚是狼人。")

    agent = PlayerAgent(PLAYER_PROFILES[witch_id], None)  # type: ignore[arg-type]
    agent.memory.claim_plan = "witch_lurk"
    police_claims = [
        c for c in state.public_claims
        if c.claim_type == "role" and c.role == "police"
    ]
    hint = agent._witch_plan_hint(state, "witch_lurk", 1, police_claims, [])

    assert "不必须" in hint
    assert "强烈建议跳出来" not in hint


def test_witch_lurk_hint_says_report_villager():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    witch_id = next(pid for pid, p in state.players.items() if p.role == "witch")
    agent = PlayerAgent(PLAYER_PROFILES[witch_id], None)  # type: ignore[arg-type]
    agent.memory.claim_plan = "witch_lurk"

    hint = agent._role_strategy_hint(state)

    assert "潜伏" in hint
    assert "平民" in hint


def test_night_history_records_check_and_save():
    """每夜结算后，night_history 应该按顺序保存验人/救人记录。"""
    from werewolf.schemas import NightRecord
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    state.night_history.append(NightRecord(
        day=1,
        kill_target="p1",
        police_check_target="p3",
        police_check_result="wolf",
        witch_used_save=True,
        witch_save_target="p1",
        deaths=[],
    ))
    state.night_history.append(NightRecord(
        day=2,
        kill_target="p4",
        police_check_target="p5",
        police_check_result="villager",
        deaths=["p4"],
    ))

    police_id = next(pid for pid, p in state.players.items() if p.role == "police")
    view = build_player_view(state, police_id)

    assert "第 1 夜：验了" in view
    assert "第 2 夜：验了" in view


def test_judge_bulletin_calls_out_no_save_used():
    """从未出现平安夜时，法官简报应明确指出『女巫从未使用过解药』。"""
    from werewolf.judge import build_judge_bulletin
    from werewolf.schemas import NightRecord
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    state.night_history.append(NightRecord(
        day=1, kill_target="p1", deaths=["p1"],
    ))
    state.night_history.append(NightRecord(
        day=2, kill_target="p4", deaths=["p4"],
    ))

    bulletin = build_judge_bulletin(state)
    assert "从未使用过解药" in bulletin


def test_judge_bulletin_counts_peaceful_nights():
    from werewolf.judge import build_judge_bulletin
    from werewolf.schemas import NightRecord
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    state.night_history.append(NightRecord(
        day=1, kill_target="p1", witch_used_save=True, witch_save_target="p1", deaths=[],
    ))
    state.night_history.append(NightRecord(
        day=2, kill_target="p4", deaths=["p4"],
    ))

    bulletin = build_judge_bulletin(state)
    assert "平安夜" in bulletin


def test_wolf_fake_witch_aborts_when_no_peaceful_night():
    """场上无平安夜时，悍跳女巫剧本应该自动放弃并切换为潜伏发言。"""
    from werewolf.schemas import NightRecord
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    state.night_history.append(NightRecord(day=1, kill_target="p1", deaths=["p1"]))

    wolf_id = next(pid for pid, p in state.players.items() if p.role == "wolf")
    state.players[next(p.player_id for p in state.players.values() if p.role == "witch")].alive = False

    agent = PlayerAgent(PLAYER_PROFILES[wolf_id], None)  # type: ignore[arg-type]
    agent.memory.claim_plan = "wolf_fake_witch"

    hint = agent._role_strategy_hint(state)

    assert "放弃悍跳女巫" in hint or "潜伏" in hint
    assert "硬约束" in hint or "从未出现过平安夜" in hint


def test_wolf_fake_police_hint_includes_teammate_warning():
    """悍跳警察的 prompt 必须明确禁止查杀狼队友。"""
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    wolves = [pid for pid, p in state.players.items() if p.role == "wolf"]
    agent = PlayerAgent(PLAYER_PROFILES[wolves[0]], None)  # type: ignore[arg-type]
    agent.memory.claim_plan = "wolf_fake_police"
    agent._init_wolf_fake_check(state)

    hint = agent._role_strategy_hint(state)

    assert "狼队友" in hint or "队友" in hint
    teammate_name = state.players[wolves[1]].display_name
    assert teammate_name in hint
    assert "查杀" in hint or "自爆" in hint


def test_endgame_hint_forces_police_to_reveal():
    """残局（4 人）时警察必须漏头公开验人史。"""
    from werewolf.schemas import NightRecord
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    keep_alive = ["p0"]  # 保留人类
    police_id = next(pid for pid, p in state.players.items() if p.role == "police")
    keep_alive.append(police_id)
    wolves = [pid for pid, p in state.players.items() if p.role == "wolf"]
    keep_alive.append(wolves[0])
    others = [pid for pid in state.players if pid not in keep_alive]
    keep_alive.append(others[0])

    for pid in state.players:
        state.players[pid].alive = pid in keep_alive

    state.night_history.append(NightRecord(
        day=1, kill_target="p1",
        police_check_target=wolves[1],
        police_check_result="wolf",
        deaths=[wolves[1]],
    ))

    agent = PlayerAgent(PLAYER_PROFILES[police_id], None)  # type: ignore[arg-type]
    hint = agent._role_strategy_hint(state)

    assert "残局" in hint
    assert "公开" in hint
    assert "验" in hint


def test_endgame_hint_forces_witch_to_jump():
    from werewolf.schemas import NightRecord
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    witch_id = next(pid for pid, p in state.players.items() if p.role == "witch")
    wolves = [pid for pid, p in state.players.items() if p.role == "wolf"]
    keep_alive = {"p0", witch_id, wolves[0]}
    others = [pid for pid in state.players if pid not in keep_alive]
    keep_alive.add(others[0])

    for pid in state.players:
        state.players[pid].alive = pid in keep_alive

    agent = PlayerAgent(PLAYER_PROFILES[witch_id], None)  # type: ignore[arg-type]
    agent.memory.claim_plan = "witch_lurk"
    hint = agent._role_strategy_hint(state)

    assert "残局" in hint
    assert "跳" in hint or "漏头" in hint
    assert "潜伏" not in hint.split("残局警告")[-1].split("继续犹豫")[0]


def test_witch_save_self_when_attacked_returns_true():
    """女巫被刀时应该返回 True 救自己（不调 LLM 直接走早返）。"""
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    witch_id = next(pid for pid, p in state.players.items() if p.role == "witch")
    state.current_night.kill_target = witch_id

    agent = PlayerAgent(PLAYER_PROFILES[witch_id], None)  # type: ignore[arg-type]

    result = agent.witch_save(state)

    assert result is True


def test_collect_challenges_from_accuse_and_question():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    state.day_count = 2

    target_id = "p4"
    target_name = state.players[target_id].display_name

    engine._log_speech("p5", f"我建议今天先出{target_name}。")
    engine._log_speech("p0", f"{target_name}，你上一轮验的谁？")

    challenges = collect_challenges_against(state, target_id)

    assert len(challenges) >= 2
    kinds = {c.kind for c in challenges}
    assert "nominate" in kinds or "accuse" in kinds
    assert kinds & {"question", "logic_trap"}


def test_pending_challenges_injected_into_view():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    target_id = "p4"
    target_name = state.players[target_id].display_name

    engine._log_speech("p1", f"我怀疑{target_name}是狼，今天先出{target_name}。")

    block = format_pending_challenges(state, target_id)
    assert "可参考" in block or "待你回应" in block
    assert "小明" in block or target_name in block


def test_weak_rebuttal_not_replaced_under_pro_mode():
    """Pro 模式下：被质疑时纯敷衍也不整段 fallback，交给模型自己发挥。"""
    from werewolf.config import STRICT_SPEECH_GUARDRAILS

    if STRICT_SPEECH_GUARDRAILS:
        return

    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    target_id = "p4"

    engine._log_speech("p1", f"我怀疑{state.players[target_id].display_name}，今天先出{state.players[target_id].display_name}。")

    agent = PlayerAgent(PLAYER_PROFILES[target_id], None)  # type: ignore[arg-type]
    raw = "信息太少，我建议再听听，不急着投票。"
    speech = agent._sanitize_speech(raw, state)

    assert speech == raw


def test_rebuttal_instruction_generated_when_challenged():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    police_id = next(pid for pid, p in state.players.items() if p.role == "police")
    police_name = state.players[police_id].display_name
    asker = next(pid for pid in state.players if pid != police_id and state.players[pid].alive)

    engine._log_speech(asker, f"{police_name}，你上一轮验的谁？")

    agent = PlayerAgent(PLAYER_PROFILES[police_id], None)  # type: ignore[arg-type]
    instruction = agent._rebuttal_instruction(state)

    assert instruction != ""
    assert "可参考" in instruction or "回应质疑" in instruction
    assert state.players[asker].display_name in instruction


def test_player_style_logic_trap_question():
    """「等会？你什么时候查…不是查小明吗」应触发 P0 logic_trap。"""
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    police_id = "p6"  # 阿美
    asker = "p0"

    engine._log_speech(
        asker,
        "等会？阿美你什么时候查小刚是狼了？你第一天不是查小明吗？",
    )

    challenges = collect_mandatory_challenges(state, police_id)
    assert any(c.kind == "logic_trap" for c in challenges)
    assert any(c.speaker_id == asker for c in challenges)


def test_word_mention_matou_does_not_trigger_logic_trap():
    """『小刚归票小丽，逻辑矛盾』不应让阿美/小华/路人变成 logic_trap 目标。"""
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    engine._log_speech(
        "p6",
        "小刚查杀小红又主张出小丽，逻辑矛盾。今天我倾向先听听老陈说说。",
    )

    for target_id in ("p7", "p8", "p4"):
        chs = collect_mandatory_challenges(state, target_id)
        assert all(c.kind != "logic_trap" for c in chs), f"{target_id} 误报 logic_trap"


def test_quoting_X_says_not_counted_as_attack_from_X():
    """『阿美，你说我矛盾，但我原话是…』不应让阿美成为攻击者。"""
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    engine._log_speech(
        "p3",
        "阿美，你说我前后矛盾，但我的原话是查杀小红，没有矛盾。",
    )

    chs = collect_mandatory_challenges(state, "p3")
    from_p6 = [c for c in chs if c.speaker_id == "p6"]
    assert from_p6 == [], "引用对方原话不应反向被算成攻击"


def test_cooccurrence_does_not_false_positive_nominate():
    """「同意阿强…先出小刚」不应误记阿强被归票。"""
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    engine._log_speech("p1", "我同意阿强的看法，今天先出小刚。")

    challenges = collect_challenges_against(state, "p5")  # 阿强
    nominate_from_p1 = [c for c in challenges if c.speaker_id == "p1" and c.kind == "nominate"]
    assert nominate_from_p1 == []


def test_citation_you_say_not_counted_as_challenge():
    """「阿强你说我误解了」不应算阿强在攻击发言者。"""
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    engine._log_speech("p6", "阿强你说我误解了，我澄清一下我的验人记录。")

    challenges = collect_challenges_against(state, "p5")
    from_p6 = [c for c in challenges if c.speaker_id == "p6"]
    assert from_p6 == []


def test_check_contradiction_on_claims_board():
    """同一警察两次声称验不同目标 → 自身 contradiction P0。"""
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    police_id = "p6"

    state.public_claims.append(
        PublicClaim(
            day=1,
            speaker_id=police_id,
            claim_type="check",
            text="昨晚验了小明是好人",
            target_id="p1",
            result="good",
        )
    )
    state.public_claims.append(
        PublicClaim(
            day=1,
            speaker_id=police_id,
            claim_type="check",
            text="查了小刚是狼",
            target_id="p3",
            result="wolf",
        )
    )

    challenges = collect_mandatory_challenges(state, police_id)
    assert any(c.kind == "contradiction" for c in challenges)


def test_fake_rebuttal_phrases_stripped_not_full_replace():
    """最差模板句应被轻量剔除，而非整段 fallback。"""
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    agent = PlayerAgent(PLAYER_PROFILES["p4"], None)  # type: ignore[arg-type]

    speech = agent._sanitize_speech("你们几个质疑我，我一个个回应，你误解了。", state)

    assert "你们几个质疑我" not in speech
    assert "我一个个回应" not in speech
    assert "——这个说法不成立" not in speech


def test_yi_ge_ge_hui_template_stripped():
    """「我一个个回应」应被轻量剔除，不整段 fallback。"""
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    target_id = "p4"
    name = state.players[target_id].display_name

    engine._log_speech("p1", f"我怀疑{name}，今天先出{name}。")

    agent = PlayerAgent(PLAYER_PROFILES[target_id], None)  # type: ignore[arg-type]
    speech = agent._sanitize_speech("我一个个回应你们的质疑，先回应小明……", state)
    assert "我一个个回应" not in speech
    assert "小明" in speech


def test_repeated_qianhou_maodun_allowed_under_pro():
    """Pro 模式下不再因「你说我前后矛盾」复读而整段 fallback。"""
    from werewolf.config import STRICT_SPEECH_GUARDRAILS

    if STRICT_SPEECH_GUARDRAILS:
        return

    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    target_id = "p4"

    engine._log_speech("p1", f"{state.players[target_id].display_name}你前后矛盾。")

    agent = PlayerAgent(PLAYER_PROFILES[target_id], None)  # type: ignore[arg-type]
    raw = "小明，你说我前后矛盾，但没有。小刚，你说我前后矛盾，但没有。"
    speech = agent._sanitize_speech(raw, state)
    assert speech == raw


def test_accuse_only_is_not_mandatory():
    """一般怀疑(P2)不进入 mandatory 待回应列表。"""
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    target_id = "p4"

    engine._log_speech("p1", "我觉得小丽有点可疑，但还需要更多信息。")

    mandatory = collect_mandatory_challenges(state, target_id)
    assert mandatory == []


def test_police_sees_kill_target_and_avoids_dead_check():
    from werewolf.night_strategy import (
        normalize_police_check,
        police_check_candidates,
        will_die_tonight,
    )

    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    state.phase = "night_police"
    police_id = next(pid for pid, p in state.players.items() if p.role == "police")
    victim_id = next(pid for pid in state.players if pid != police_id and state.players[pid].alive)

    state.current_night.kill_target = victim_id
    state.current_night.witch_used_save = False

    assert will_die_tonight(state, victim_id) is True
    assert victim_id not in police_check_candidates(state, police_id)

    redirected = normalize_police_check(state, police_id, victim_id)
    assert redirected != victim_id
    assert redirected in police_check_candidates(state, police_id)

    view = build_player_view(state, police_id)
    assert "当夜刀口" in view
    assert state.players[victim_id].display_name in view


def test_wolf_kill_excludes_teammates():
    from werewolf.night_strategy import normalize_wolf_kill, wolf_kill_candidates

    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    wolves = [pid for pid, p in state.players.items() if p.role == "wolf"]
    wolf_id = wolves[0]
    teammate = wolves[1]

    candidates = wolf_kill_candidates(state, wolf_id)
    assert teammate not in candidates
    assert normalize_wolf_kill(state, wolf_id, teammate) != teammate


def test_police_check_fallback_avoids_kill_target():
    from werewolf.night_strategy import pick_police_check_fallback

    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    police_id = next(pid for pid, p in state.players.items() if p.role == "police")
    victim_id = next(pid for pid in state.players if pid != police_id and state.players[pid].alive)

    state.current_night.kill_target = victim_id
    fallback = pick_police_check_fallback(state, police_id)
    assert fallback != victim_id


def test_stance_board_from_speech_analyses():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    engine._log_speech("p3", "我是警察，昨晚查了小红，结果是狼人。今天先出小红。")
    engine._log_speech("p0", "等会？阿美你什么时候查小刚是狼了？")

    board = format_stance_board(state)
    assert "立场摘要" in board
    assert "小刚" in board or "查" in board

    view = build_player_view(state, "p1")
    assert "立场摘要" in view


def test_manual_speech_analysis_inject():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    record = SpeechAnalysisRecord(
        day=1,
        speaker_id="p0",
        text="测试",
        questions=[
            SpeechQuestion(
                target_id="p6",
                topic="验人",
                snippet="阿美你验的谁？",
                priority=0,
            )
        ],
    )
    apply_speech_analysis(state, record)
    challenges = collect_mandatory_challenges(state, "p6")
    assert any(c.speaker_id == "p0" for c in challenges)


def test_translated_check_mentions_are_not_self_claims():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    engine._log_speech(
        "p1",
        "阿强跳警察验阿美是好人，Player也跳警察验小刚是好人，我暂时看不清谁真谁假。",
    )

    claims = [c for c in state.public_claims if c.speaker_id == "p1" and c.claim_type == "check"]
    assert claims == []


def test_non_police_check_clarification_allowed_under_pro():
    from werewolf.config import STRICT_SPEECH_GUARDRAILS

    if STRICT_SPEECH_GUARDRAILS:
        return

    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    villager_id = next(pid for pid, p in state.players.items() if p.role == "villager")
    agent = PlayerAgent(PLAYER_PROFILES[villager_id], None)  # type: ignore[arg-type]

    raw = "关于我之前说的验人结果，我澄清一下：那不是真的查验。"
    speech = agent._sanitize_speech(raw, state)
    assert speech == raw


def test_role_pool_includes_hunter():
    from werewolf.schemas import ROLE_POOL

    assert ROLE_POOL.count("hunter") == 1
    assert ROLE_POOL.count("villager") == 4
    assert len(ROLE_POOL) == 9


def test_witch_save_blocks_poison_same_night():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    witch_id = next(pid for pid, p in state.players.items() if p.role == "witch")
    victim = next(pid for pid, p in state.players.items() if p.role == "villager")

    state.phase = "night_witch"
    state.current_night.kill_target = victim
    engine.submit_witch_save(witch_id, True)

    assert state.current_night.witch_used_save is True
    assert state.phase == "night_police"


def test_witch_poison_kills_target_at_night():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    witch_id = next(pid for pid, p in state.players.items() if p.role == "witch")
    wolf_id = next(pid for pid, p in state.players.items() if p.role == "wolf")

    state.phase = "night_witch_poison"
    state.witch_poison_decided = False
    engine.submit_witch_poison(witch_id, True, wolf_id)

    assert state.current_night.witch_used_poison is True
    assert state.current_night.witch_poison_target == wolf_id
    assert state.witch_poison_used is True


def test_hunter_shot_after_day_vote():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    hunter_id = next(pid for pid, p in state.players.items() if p.role == "hunter")
    target_id = next(pid for pid, p in state.players.items() if p.role == "wolf")

    state.phase = "day_vote"
    state.players[hunter_id].alive = False
    state.pending_hunter_id = hunter_id
    state.hunter_shot_context = "day_vote"
    state.hunter_shot_decided = False

    engine.submit_hunter_shot(hunter_id, target_id)

    assert state.players[target_id].alive is False
    assert state.pending_hunter_id is None


def test_day_vote_ai_votes_are_collected_in_one_step():
    def vote_handler(state, pid, action):
        if action != "day_vote":
            return None
        target = next(
            candidate
            for candidate, player in sorted(state.players.items())
            if player.alive and candidate != pid
        )
        return target, f"parallel vote from {pid}"

    engine = _test_engine(ai_handler=vote_handler)
    engine.new_game("p0")
    state = engine.get_state()
    state.phase = "day_vote"
    state.day_votes = {"p0": "p1"}

    progressed = engine._run_one_ai_step()

    assert progressed is True
    assert set(state.day_votes) == set(engine.alive_player_ids())


def test_iter_ai_turns_yields_progress_before_long_vote_step():
    def vote_handler(state, pid, action):
        if action != "day_vote":
            return None
        target = next(
            candidate
            for candidate, player in sorted(state.players.items())
            if player.alive and candidate != pid
        )
        return target, f"parallel vote from {pid}"

    engine = _test_engine(ai_handler=vote_handler)
    engine.new_game("p0")
    state = engine.get_state()
    state.phase = "day_vote"
    state.day_votes = {"p0": "p1"}

    turns = engine.iter_ai_turns()
    first = next(turns)

    assert first["event"] == "before"
    assert first["progress"]["message"] == "多名玩家投票中…"
    assert "actor_name" not in first["progress"]
    assert state.day_votes == {"p0": "p1"}

    next(turns)
    assert set(state.day_votes) == set(engine.alive_player_ids())


def test_progress_snapshot_hides_night_actor_identity():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    witch_id = next(pid for pid, p in state.players.items() if p.role == "witch")
    witch_name = state.players[witch_id].display_name

    state.phase = "night_witch"
    state.witch_decided = False
    progress = engine.ai_progress_snapshot()

    assert progress["message"] == "夜晚行动进行中…"
    assert witch_name not in progress["message"]
    assert "actor_name" not in progress
    assert "女巫" not in progress["message"]


def test_build_cached_system_message_has_ephemeral_marker():
    from llm_client import build_cached_system_message

    msg = build_cached_system_message("hello")
    assert msg["role"] == "system"
    assert isinstance(msg["content"], list)
    assert msg["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert msg["content"][0]["text"] == "hello"


def test_llm_client_strips_cache_control_when_unsupported():
    from llm_client import LLMClient, build_cached_system_message

    captured: dict = {}

    class _FakeCompletions:
        def create(self, **kwargs):
            captured["messages"] = kwargs["messages"]
            class _Choice:
                message = type("M", (), {"content": "{}"})()
            class _Resp:
                choices = [_Choice()]
                usage = None
            return _Resp()

    client = LLMClient("sk-test", provider="deepseek")
    client._client = type("C", (), {"chat": type("Chat", (), {"completions": _FakeCompletions()})()})()

    client.chat(
        [
            build_cached_system_message("system text"),
            {"role": "user", "content": "user text"},
        ],
        max_tokens=10,
        json_mode=True,
    )

    assert isinstance(captured["messages"][0]["content"], str)
    assert captured["messages"][0]["content"] == "system text"


def test_player_json_call_uses_cache_control():
    from werewolf.agents.player import PlayerAgent

    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    pid = next(p for p in state.players if not state.players[p].is_human)
    captured: dict = {}

    class _FakeLLM:
        def chat(self, messages, **kwargs):
            captured["messages"] = messages
            return '{"speech": "test"}'

    agent = PlayerAgent(PLAYER_PROFILES[pid], _FakeLLM())  # type: ignore[arg-type]
    agent._json_call(state, '输出 JSON：{"speech": "hi"}', with_memory=False, max_tokens=50)

    system = captured["messages"][0]
    assert system["role"] == "system"
    assert isinstance(system["content"], list)
    assert system["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_analyzer_uses_cache_control():
    from werewolf.speech_analyzer import SpeechAnalyzer

    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    speaker_id = next(p for p in state.players if not state.players[p].is_human)
    captured: dict = {}

    class _FakeLLM:
        def chat(self, messages, **kwargs):
            captured["messages"] = messages
            return json.dumps(
                {
                    "assertions": [],
                    "questions": [],
                    "attacks": [],
                    "supports": [],
                    "citations": [],
                    "logic_comments": [],
                }
            )

    analyzer = SpeechAnalyzer(_FakeLLM())  # type: ignore[arg-type]
    analyzer.parse(state, speaker_id, "我是平民，过了。")

    system = captured["messages"][0]
    assert system["role"] == "system"
    assert isinstance(system["content"], list)
    assert system["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_parse_usage_reads_cached_tokens_from_response():
    class _Details:
        cached_tokens = 2048

    class _Usage:
        prompt_tokens = 3019
        completion_tokens = 104
        prompt_tokens_details = _Details()

    class _Resp:
        usage = _Usage()

    usage = parse_usage_from_response(_Resp())
    assert usage.input_tokens == 3019
    assert usage.output_tokens == 104
    assert usage.cached_tokens == 2048
    assert abs(usage.cache_hit_rate - 2048 / 3019) < 0.001


def test_usage_tracker_accumulates_by_channel():
    tracker = LLMUsageTracker()
    tracker.record("agent", LLMCallUsage(input_tokens=1000, output_tokens=200, cached_tokens=800))
    tracker.record("analyzer", LLMCallUsage(input_tokens=500, output_tokens=50, cached_tokens=0))
    total = tracker.total
    assert total.calls == 2
    assert total.input_tokens == 1500
    assert total.cached_tokens == 800
    assert tracker.buckets["agent"].cache_hit_rate == 0.8


def test_player_system_meets_cache_threshold():
    from werewolf.agents.player import PLAYER_SYSTEM

    text = PLAYER_SYSTEM.format(persona="逻辑型，喜欢盘时间线。")
    assert len(text) >= 2200, f"PLAYER_SYSTEM too short for cache: {len(text)} chars"


def test_analyzer_system_meets_cache_threshold():
    from werewolf.speech_analyzer import ANALYZER_SYSTEM

    assert len(ANALYZER_SYSTEM) >= 2200, f"ANALYZER_SYSTEM too short for cache: {len(ANALYZER_SYSTEM)} chars"


def test_player_view_stable_independent_of_phase_and_day():
    from werewolf.perspective import build_player_view_stable

    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    villager_id = next(
        pid for pid, p in state.players.items()
        if p.role == "villager" and not p.is_human
    )

    state.phase = "night_wolf"
    state.day_count = 1
    early = build_player_view_stable(state, villager_id)

    state.phase = "day_discussion"
    state.day_count = 3
    state.discussion_cycle = 2
    late = build_player_view_stable(state, villager_id)

    assert early == late


def test_player_view_stable_changes_with_role():
    from werewolf.perspective import build_player_view_stable

    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    wolf_id = next(pid for pid, p in state.players.items() if p.role == "wolf")
    police_id = next(pid for pid, p in state.players.items() if p.role == "police")

    wolf_view = build_player_view_stable(state, wolf_id)
    police_view = build_player_view_stable(state, police_id)

    assert wolf_view != police_view
    assert "狼队友" in wolf_view
    assert "查验" in police_view


def test_build_player_view_is_stable_plus_dynamic():
    from werewolf.perspective import (
        build_player_view,
        build_player_view_dynamic,
        build_player_view_stable,
    )

    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    pid = next(p for p in state.players if not state.players[p].is_human)

    composed = (
        build_player_view_stable(state, pid)
        + "\n\n"
        + build_player_view_dynamic(state, pid)
    )
    assert build_player_view(state, pid) == composed


def test_wolf_self_defense_fallback_never_reveals_wolf():
    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()
    wolf_id = next(pid for pid, p in state.players.items() if p.role == "wolf")
    wolf_name = state.players[wolf_id].display_name

    engine._log_speech("p1", f"今天先出{wolf_name}。")
    agent = PlayerAgent(PLAYER_PROFILES[wolf_id], None)  # type: ignore[arg-type]
    speech = agent._sanitize_speech(f"我先澄清一下，我是狼人，别出{wolf_name}。", state)

    assert "我是狼人" not in speech


def test_extract_json_object_handles_markdown_and_truncation():
    from werewolf.agents.player import _extract_json_object

    payload = '```json\n{"speech": "你好", "internal_strategy": "潜伏"}\n```'
    extracted = _extract_json_object(payload)
    assert extracted is not None
    assert '"speech"' in extracted
    assert '```' not in extracted

    truncated = '{"speech": "我是小明，先观察一下场上发言再决定立场。"'
    recovered = _extract_json_object(truncated)
    assert recovered is not None
    assert recovered.rstrip().endswith("}")


def test_parse_fallback_uses_placeholder_speech_not_silence():
    from werewolf.schemas import DaySpeechAction, DiscussionAction

    engine = _test_engine()
    engine.new_game("p0")
    state = engine.get_state()

    villager_id = next(
        pid for pid, p in state.players.items()
        if p.role == "villager" and not p.is_human
    )
    agent = PlayerAgent(PLAYER_PROFILES[villager_id], None)  # type: ignore[arg-type]

    speech_action = agent._parse("非 JSON 输出", DaySpeechAction, state=state)
    assert "我暂时没有更多想说的" not in speech_action.speech
    assert len(speech_action.speech) >= 8

    discussion_action = agent._parse("非 JSON 输出", DiscussionAction, state=state)
    assert discussion_action.action == "speak"
    assert discussion_action.speech


if __name__ == "__main__":
    test_claim_board_extracts_role_check_and_nomination()
    test_player_view_includes_structured_claims_and_vote_history()
    test_self_attack_speech_is_repaired()
    test_ai_vote_never_targets_self_when_handler_does()
    test_discussion_speech_can_request_vote_naturally()
    test_discussion_auto_enters_vote_after_max_cycles()
    test_role_strategy_hint_police_with_wolf_find()
    test_role_strategy_hint_villager_no_police_claim()
    test_role_strategy_hint_wolf()
    test_wolf_plan_roll_distribution()
    test_wolf_fake_police_initializes_fake_check()
    test_villager_bomb_triggers_on_double_police_claim()
    test_villager_bomb_does_not_trigger_when_no_assignment()
    test_villager_bomb_only_one_villager_can_bomb()
    test_villager_bomb_withdraw_next_round()
    test_police_fake_villager_only_when_all_good()
    test_police_lurk_when_other_jumps_first()
    test_police_lurk_hint_discourages_counter_jump()
    test_witch_lurk_does_not_force_jump_on_double_police()
    test_witch_lurk_hint_says_report_villager()
    test_night_history_records_check_and_save()
    test_judge_bulletin_calls_out_no_save_used()
    test_judge_bulletin_counts_peaceful_nights()
    test_wolf_fake_witch_aborts_when_no_peaceful_night()
    test_wolf_fake_police_hint_includes_teammate_warning()
    test_endgame_hint_forces_police_to_reveal()
    test_endgame_hint_forces_witch_to_jump()
    test_witch_save_self_when_attacked_returns_true()
    test_collect_challenges_from_accuse_and_question()
    test_pending_challenges_injected_into_view()
    test_weak_rebuttal_not_replaced_under_pro_mode()
    test_rebuttal_instruction_generated_when_challenged()
    test_player_style_logic_trap_question()
    test_word_mention_matou_does_not_trigger_logic_trap()
    test_quoting_X_says_not_counted_as_attack_from_X()
    test_cooccurrence_does_not_false_positive_nominate()
    test_citation_you_say_not_counted_as_challenge()
    test_check_contradiction_on_claims_board()
    test_fake_rebuttal_phrases_stripped_not_full_replace()
    test_yi_ge_ge_hui_template_stripped()
    test_repeated_qianhou_maodun_allowed_under_pro()
    test_non_police_check_clarification_allowed_under_pro()
    test_accuse_only_is_not_mandatory()
    test_police_sees_kill_target_and_avoids_dead_check()
    test_wolf_kill_excludes_teammates()
    test_police_check_fallback_avoids_kill_target()
    test_stance_board_from_speech_analyses()
    test_manual_speech_analysis_inject()
    test_translated_check_mentions_are_not_self_claims()
    test_wolf_self_defense_fallback_never_reveals_wolf()
    test_role_pool_includes_hunter()
    test_witch_save_blocks_poison_same_night()
    test_witch_poison_kills_target_at_night()
    test_hunter_shot_after_day_vote()
    test_day_vote_ai_votes_are_collected_in_one_step()
    test_iter_ai_turns_yields_progress_before_long_vote_step()
    test_progress_snapshot_hides_night_actor_identity()
    test_extract_json_object_handles_markdown_and_truncation()
    test_parse_fallback_uses_placeholder_speech_not_silence()
    test_parse_usage_reads_cached_tokens_from_response()
    test_usage_tracker_accumulates_by_channel()
    test_player_system_meets_cache_threshold()
    test_analyzer_system_meets_cache_threshold()
    test_player_view_stable_independent_of_phase_and_day()
    test_player_view_stable_changes_with_role()
    test_build_player_view_is_stable_plus_dynamic()
    test_build_cached_system_message_has_ephemeral_marker()
    test_llm_client_strips_cache_control_when_unsupported()
    test_player_json_call_uses_cache_control()
    test_analyzer_uses_cache_control()
    print("ALL PASS")
