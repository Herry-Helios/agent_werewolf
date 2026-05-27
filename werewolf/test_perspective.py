"""视角隔离测试。"""

import sys

sys.path.insert(0, ".")

from werewolf.agents.god import format_role_reveal
from werewolf.game_engine import WerewolfEngine
from werewolf.perspective import build_player_view
from werewolf.schemas import NightRecord, ROLE_LABELS


def test_non_wolf_cannot_see_wolf_teammates():
    engine = WerewolfEngine()
    engine.new_game("p0")
    state = engine.get_state()
    wolves = {p.player_id for p in state.players.values() if p.role == "wolf"}

    for viewer_id, viewer in state.players.items():
        view = build_player_view(state, viewer_id)
        if viewer.role == "wolf":
            assert "狼队友" in view
            continue
        assert "狼队友" not in view
        for wid in wolves:
            mate = state.players[wid]
            assert f"狼队友：{mate.display_name}" not in view


def test_police_checks_only_for_police():
    engine = WerewolfEngine()
    engine.new_game("p0")
    state = engine.get_state()
    state.police_checks["p3"] = "wolf"
    state.night_history.append(
        NightRecord(day=1, police_check_target="p3", police_check_result="wolf")
    )

    for viewer_id, viewer in state.players.items():
        view = build_player_view(state, viewer_id)
        if viewer.role == "police":
            assert "验人记录" in view
            assert "p3" in view
        else:
            assert "你的完整验人记录" not in view
            assert "你的验人记录" not in view


def test_wolf_sees_teammate_name():
    engine = WerewolfEngine()
    engine.new_game("p0")
    state = engine.get_state()
    wolves = [p for p in state.players.values() if p.role == "wolf"]
    if len(wolves) < 2:
        return
    view = build_player_view(state, wolves[0].player_id)
    mate = wolves[1]
    assert mate.display_name in view
    assert "狼队友" in view


def test_human_police_role_panel_shows_check_history():
    engine = WerewolfEngine()
    engine.new_game("p0")
    state = engine.get_state()
    police_id = next(pid for pid, p in state.players.items() if p.role == "police")
    state.human_player_id = police_id

    state.night_history.append(
        NightRecord(
            day=1,
            police_check_target="p3",
            police_check_result="wolf",
        )
    )
    state.police_checks["p3"] = "wolf"

    panel = format_role_reveal(state, police_id)
    assert "验人记录" in panel
    assert "小刚" in panel
    assert "狼人" in panel

    view = build_player_view(state, police_id)
    assert "验人记录" in view or "完整验人记录" in view


if __name__ == "__main__":
    test_non_wolf_cannot_see_wolf_teammates()
    test_police_checks_only_for_police()
    test_wolf_sees_teammate_name()
    test_human_police_role_panel_shows_check_history()
    print("ALL PASS")
