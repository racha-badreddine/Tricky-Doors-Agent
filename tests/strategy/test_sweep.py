"""sweep: grid taps once every detected object here was tried, then leave (strategy/sweep_skill.py)."""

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
CLOSEUP = [                                   # objects on a close-up panel in the middle of the screen
    Hotspot(id="book", bbox=(1300, 260, 1580, 450), label="book"),
    Hotspot(id="leaf", bbox=(1100, 260, 1210, 350), label="leaves"),
    Hotspot(id="jar", bbox=(1760, 40, 1950, 310), label="jar"),
    Hotspot(id="cloth", bbox=(500, 500, 900, 800), label="cloth"),
]


def _world(spots=CLOSEUP, puzzle=None):
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="closeup", hotspots=[*spots, *HUD], puzzle_kind=puzzle))
    return w


def _tap_all(w, spots=CLOSEUP):
    for i, h in enumerate(spots, 1):
        w.update(feedback=Feedback(step=i, action=Action(kind=ActionKind.TAP, target=h.id),
                                   scene_before="closeup", scene_after="closeup", changed=False))
        w.update(observation=Observation(step=i, scene_id="closeup", hotspots=[*spots, *HUD]))


def _skill(**opts):
    s = SweepSkill(SkillContext(), **opts)
    s.ctx.extras["frame_size"] = SIZE
    return s


def test_waits_until_explore_has_tried_every_detected_object():
    w = _world()
    assert not _skill().can_run(w, GOAL)                    # untried objects: explore first
    _tap_all(w)
    assert _skill().can_run(w, GOAL)                        # only the back control is untried: sweep first


def test_needs_the_frame_size_and_no_recognised_puzzle():
    w = _world()
    _tap_all(w)
    w.update(observation=Observation(step=9, scene_id="closeup", hotspots=[*CLOSEUP, *HUD],
                                     puzzle_kind="sliding_block"))
    assert not _skill().can_run(w, GOAL)                    # solve_puzzle / leave_puzzle handle it
    w = _world()
    _tap_all(w)
    assert not SweepSkill(SkillContext()).can_run(w, GOAL)  # no frame size shared by the agent


def test_without_a_screenshot_points_go_centre_first_above_the_hud_and_skip_small_tried_objects():
    w = _world()
    _tap_all(w)
    pts = _skill().points(w)
    assert pts and max(y for _, y in pts) < 946                                      # above the HUD strip
    leaf = (1100, 260, 1210, 350)
    assert not any(leaf[0] <= x <= leaf[2] and leaf[1] <= y <= leaf[3] for x, y in pts)  # small, tried
    d = [((x - SIZE[0] / 2) ** 2 + (y - SIZE[1] / 2) ** 2) for x, y in pts]
    assert d == sorted(d)


def test_with_a_screenshot_detailed_spots_come_first_and_plain_ones_are_skipped():
    import pytest

    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("numpy")
    from PIL import ImageDraw

    im = image.new("RGB", SIZE, (40, 30, 20))                        # plain dark screen ...
    d = ImageDraw.Draw(im)
    for i in range(0, 120, 12):                                       # ... with one detailed object
        d.line([(1700, 590 + i), (1790, 600 + i)], fill=(220, 220, 230), width=3)
    w = _world()
    _tap_all(w)
    s = _skill()
    s.ctx.extras["frame"] = im
    pts = s.points(w)
    x, y = pts[0]
    assert 1640 <= x <= 1850 and 530 <= y <= 780                      # the object's cell, on its detail
    assert len(pts) < 10                                              # plain cells are not tapped


def test_taps_each_point_once_then_leaves_by_the_back_control():
    w = _world()
    _tap_all(w)
    s = _skill(max_taps=3)
    seen = []
    for _ in range(3):
        a = s.propose(w, GOAL).actions[0]
        assert a.kind == ActionKind.TAP and a.xy is not None and a.xy not in seen
        seen.append(a.xy)
    leave = s.propose(w, GOAL).actions[0]
    assert leave == Action(kind=ActionKind.TAP, target="back")
    assert not s.can_run(w, GOAL)                           # swept and left


def test_without_a_back_control_it_sends_the_back_key():
    w = _world(spots=CLOSEUP)
    w.update(observation=Observation(step=0, scene_id="closeup", hotspots=[*CLOSEUP, *HUD[:2]]))
    _tap_all(w)
    w.update(observation=Observation(step=9, scene_id="closeup", hotspots=[*CLOSEUP, *HUD[:2]]))
    s = _skill(max_taps=0)
    assert s.propose(w, GOAL).actions == [Action(kind=ActionKind.BACK)]


def test_a_change_ends_the_sweep():
    s = _skill()
    tap = Action(kind=ActionKind.TAP, xy=(100, 100))
    same = Feedback(step=1, action=tap, scene_before="a", scene_after="a", changed=False)
    moved = Feedback(step=1, action=tap, scene_before="a", scene_after="b", changed=True)
    assert s.check_termination(WorldModel(), same) == Termination.CONTINUE
    assert s.check_termination(WorldModel(), moved) == Termination.DONE
