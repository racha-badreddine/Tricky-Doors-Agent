"""sweep skill (strategy/sweep_skill.py) on Member 3's grid (exploration/sweep.py)."""

import pytest

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, Observation
from tricky_doors.contracts.skill import SkillContext, Termination
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.strategy.sweep_skill import SweepSkill

GOAL = Goal(kind=GoalKind.EXPLORE)
SIZE = (2340, 1080)
HUD = [
    Hotspot(id="menu", bbox=(170, 946, 290, 1064), kind="ui", label="menu"),
    Hotspot(id="hint", bbox=(1854, 945, 1970, 1065), kind="ui", label="hint"),
    Hotspot(id="back", bbox=(2106, 946, 2226, 1064), kind="ui", label="back"),
]
CLOSEUP = [
    Hotspot(id="book", bbox=(1300, 260, 1580, 450), label="book"),
    Hotspot(id="leaf", bbox=(1100, 260, 1210, 350), label="leaves"),
]


def _world(hud=HUD, puzzle=None):
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="closeup", hotspots=[*CLOSEUP, *hud], puzzle_kind=puzzle))
    return w


def _tap_all(w, hud=HUD, puzzle=None):
    for i, h in enumerate(CLOSEUP, 1):
        w.update(feedback=Feedback(step=i, action=Action(kind=ActionKind.TAP, target=h.id),
                                   scene_before="closeup", scene_after="closeup", changed=False))
        w.update(observation=Observation(step=i, scene_id="closeup", hotspots=[*CLOSEUP, *hud], puzzle_kind=puzzle))


def _skill(frame=None, **opts):
    s = SweepSkill(SkillContext(), **opts)
    s.ctx.extras["frame_size"] = SIZE
    if frame is not None:
        s.ctx.extras["frame"] = frame
    return s


def test_eligible_in_a_closeup_once_detected_objects_were_tried():
    w = _world()
    assert not _skill().can_run(w, GOAL)                    # untried objects: explore first
    _tap_all(w)
    assert _skill().can_run(w, GOAL)                        # only back is untried: sweep before leaving


def test_not_in_a_room_or_on_a_recognised_puzzle():
    room = _world(hud=HUD[:2])                              # no back control: a room overview
    _tap_all(room, hud=HUD[:2])
    assert not _skill().can_run(room, GOAL)
    board = _world(puzzle="sliding_block")
    _tap_all(board, puzzle="sliding_block")
    assert not _skill().can_run(board, GOAL)                # solve_puzzle / leave_puzzle handle it


def test_without_a_screenshot_each_grid_cell_is_tapped_once_up_to_max_taps():
    w = _world()
    _tap_all(w)
    s = _skill(max_taps=5)
    first = [c.xy for c, _ in s.plan(w)]
    seen = []
    while s.can_run(w, GOAL):
        a = s.propose(w, GOAL).actions[0]
        assert a.kind == ActionKind.TAP and a.xy not in seen
        seen.append(a.xy)
    assert seen == first[:5]                                # Member 3's cells, in Member 3's order
    assert s.cells_done["closeup"] == seen


def test_with_a_screenshot_the_detailed_cell_comes_first_and_the_tap_lands_on_its_detail():
    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("numpy")
    from PIL import ImageDraw

    im = image.new("RGB", SIZE, (40, 30, 20))               # plain screen with one small detailed object
    d = ImageDraw.Draw(im)
    for i in range(0, 120, 12):
        d.line([(1700, 590 + i), (1790, 600 + i)], fill=(220, 220, 230), width=3)
    w = _world()
    _tap_all(w)
    s = _skill(frame=im)
    plan = s.plan(w)
    cell, (x, y) = plan[0]
    assert 1690 <= x <= 1800 and 580 <= y <= 740            # on the object, not on the cell centre
    assert cell.xy != (x, y)
    assert len(plan) <= 2                                   # plain cells are not tapped
    s.propose(w, GOAL)
    assert cell.xy in s.cells_done["closeup"]               # the cell counts as covered


def test_a_change_ends_the_sweep_and_the_stuck_counter_pauses():
    s = _skill()
    tap = Action(kind=ActionKind.TAP, xy=(100, 100))
    same = Feedback(step=1, action=tap, scene_before="a", scene_after="a", changed=False)
    moved = Feedback(step=1, action=tap, scene_before="a", scene_after="b", changed=True)
    assert s.check_termination(WorldModel(), same) == Termination.CONTINUE
    assert s.check_termination(WorldModel(), moved) == Termination.DONE
    assert SweepSkill.pauses_stuck


def test_bad_order_option():
    with pytest.raises(ValueError, match="order"):
        SweepSkill(SkillContext(), order="random")


def test_status_tells_the_router_what_the_sweep_did_here():
    w = _world()
    _tap_all(w)
    s = _skill(max_taps=2)
    assert s.status(w) is None                              # never swept here
    s.propose(w, GOAL)
    assert s.status(w).startswith("sweep in progress here: 1 grid taps changed nothing")
    s.propose(w, GOAL)
    assert s.status(w) == "this screen was swept: 2 grid taps, nothing changed"
    tap = Action(kind=ActionKind.TAP, xy=(1, 1))
    s.check_termination(w, Feedback(step=3, action=tap, scene_before="closeup", scene_after="closeup", changed=True))
    assert s.status(w) == "the sweep found something on this screen (2 grid taps)"


def test_a_big_untried_object_does_not_hold_the_sweep_back():
    """Chest close-up (16 Dec): the only object is the chest, and tapping it leads away. Sweep first."""
    chest = Hotspot(id="chest", bbox=(705, 129, 1618, 430), label="wooden barrel")       # 11% of the screen
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="closeup", hotspots=[chest, *HUD]))
    s = _skill()
    assert s.can_run(w, GOAL)
    cells = [c for c, _ in s.plan(w)]
    assert cells and not any(c.bbox[0] >= 705 and c.bbox[2] <= 1618 and c.bbox[1] >= 129 and c.bbox[3] <= 430
                             for c in cells)                 # cells on the chest itself stay explore's
    assert not _skill(exit_threshold=0.9).can_run(w, GOAL)      # not a likely exit: explore taps it first


def test_a_blind_room_is_swept():
    """18 Dec phone run: the room came back with no object at all; the agent waited 28 times until the phone
    locked. With nothing to tap, the grid taps the room (its big objects open their close-ups)."""
    room_hud = [h for h in HUD if h.id != "back"]                     # a room overview has no back control
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="room", hotspots=room_hud))
    s = _skill()
    assert s.blind(w, "room") and s.can_run(w, GOAL)
    w.update(observation=Observation(step=1, scene_id="room", hotspots=[*room_hud, *CLOSEUP]))
    assert not s.blind(w, "room") and not s.can_run(w, GOAL)          # objects seen: a room is explore's again


def test_a_blind_room_keeps_sweeping_past_max_taps():
    """21 Dec run 144122 (B2 pick): perception boxed nothing in the main room on any look; the sweep stopped at
    its 16 taps with 21 cells left and explore waited for the rest of the run. A blind screen has its own budget
    (``blind_max_taps``): the grid is all that can act there."""
    room_hud = [h for h in HUD if h.id != "back"]
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="room", hotspots=room_hud))
    s = _skill(max_taps=16)
    for _ in range(16):
        s.propose(w, GOAL)
    assert s.can_run(w, GOAL) and "cells left" in s.status(w)               # blind: 40 taps
    for _ in range(24):
        s.propose(w, GOAL)
    assert not s.can_run(w, GOAL)                                            # the blind budget is spent too
    w.update(observation=Observation(step=1, scene_id="room", hotspots=[*room_hud, *CLOSEUP]))
    assert not _skill(max_taps=16, blind_max_taps=16).can_run(w, GOAL)


def test_blind_budget_is_never_below_max_taps():
    room_hud = [h for h in HUD if h.id != "back"]
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="room", hotspots=room_hud))
    s = _skill(max_taps=10, blind_max_taps=4)
    for _ in range(9):
        s.propose(w, GOAL)
    assert s.can_run(w, GOAL)


def test_rooms_option_sweeps_a_room_only_when_everything_was_tried_and_no_frontier_is_left(monkeypatch):
    """21 Dec run 012513: "no frontier left" eight times in the room; the cobweb close-up was never boxed."""
    from tricky_doors.strategy import sweep_skill

    room = _world(hud=HUD[:2])
    assert not _skill(rooms=True).can_run(room, GOAL)       # untried objects: explore first
    _tap_all(room, hud=HUD[:2])
    assert not _skill().can_run(room, GOAL)                 # option off (default)
    monkeypatch.setattr(sweep_skill, "frontier_scenes", lambda world: ["closeup_2"])
    assert not _skill(rooms=True).can_run(room, GOAL)       # explore still has somewhere to go
    monkeypatch.setattr(sweep_skill, "frontier_scenes", lambda world: [])
    assert _skill(rooms=True).can_run(room, GOAL)


def test_sweep_first_in_a_tried_closeup_for_the_first_taps_only():
    w = _world()
    s = _skill(closeup_first_taps=2)
    assert not s.sweep_first(w)                             # untried objects
    _tap_all(w)
    assert not _skill().sweep_first(w)                      # off by default
    assert s.sweep_first(w)
    s.propose(w, GOAL)
    assert s.sweep_first(w)
    s.propose(w, GOAL)
    assert not s.sweep_first(w)                             # two taps given: explore may leave again
    room = _world(hud=HUD[:2])
    _tap_all(room, hud=HUD[:2])
    assert not s.sweep_first(room)                          # a room: only with the rooms option


def test_router_leaves_explore_out_while_a_tried_closeup_gets_its_first_sweep_taps():
    from tricky_doors.core.config import RouterCfg
    from tricky_doors.exploration.explore_skill import ExploreSkill
    from tricky_doors.strategy.router import RuleRouter

    w = _world()
    _tap_all(w)
    sweep, explore = _skill(closeup_first_taps=1), ExploreSkill(SkillContext())
    r = RuleRouter(skills={"sweep": sweep, "explore": explore}, cfg=RouterCfg(skill_priority=["sweep", "explore"]))
    assert r.eligible(w, GOAL) == ["sweep"]
    r.committed = "explore"                                 # walking through: let it go on
    assert r.eligible(w, GOAL) == ["sweep", "explore"]
    r.committed = None
    sweep.propose(w, GOAL)
    assert r.eligible(w, GOAL) == ["sweep", "explore"]


def test_sweep_first_in_a_room_where_explore_has_nothing_left(monkeypatch):
    from tricky_doors.strategy import sweep_skill

    room = _world(hud=HUD[:2])
    _tap_all(room, hud=HUD[:2])
    monkeypatch.setattr(sweep_skill, "frontier_scenes", lambda world: [])
    assert not _skill().sweep_first(room)                   # rooms option off
    assert _skill(rooms=True).sweep_first(room)
    monkeypatch.setattr(sweep_skill, "frontier_scenes", lambda world: ["closeup_2"])
    assert not _skill(rooms=True).sweep_first(room)         # explore can still walk somewhere new


def test_room_first_taps_come_even_while_explore_has_frontiers(monkeypatch):
    """21 Dec run 081436: the room always had a frontier; the table close-up opened at the last step."""
    from tricky_doors.strategy import sweep_skill

    room = _world(hud=HUD[:2])
    _tap_all(room, hud=HUD[:2])
    monkeypatch.setattr(sweep_skill, "frontier_scenes", lambda world: ["closeup_2"])
    s = _skill(rooms=True, room_first_taps=2)
    assert s.can_run(room, GOAL) and s.sweep_first(room)
    s.propose(room, GOAL)
    s.propose(room, GOAL)
    assert not s.can_run(room, GOAL)                        # the rest waits for "no frontier left"
    monkeypatch.setattr(sweep_skill, "frontier_scenes", lambda world: [])
    assert s.can_run(room, GOAL)


def test_closeup_spot_inner_keeps_the_tap_near_the_cell_middle():
    """21 Dec run 081436: the ruby eye's cell was tapped on the ornament at its edge, 40 px from the eye."""
    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("numpy")
    from PIL import ImageDraw

    im = image.new("RGB", SIZE, (40, 30, 20))
    d = ImageDraw.Draw(im)
    for i in range(0, 120, 12):                             # detail near the edge of one cell
        d.line([(1840, 500 + i), (1930, 510 + i)], fill=(220, 220, 230), width=3)
    w = _world()
    _tap_all(w)
    edge = _skill(frame=im).plan(w)[0]
    inner = _skill(frame=im, closeup_spot_inner=0.5).plan(w)[0]
    assert edge[0] == inner[0]                              # same cell first
    (cx, cy), (ex, ey), (ix, iy) = inner[0].xy, edge[1], inner[1]
    assert abs(ix - cx) + abs(iy - cy) < abs(ex - cx) + abs(ey - cy)
