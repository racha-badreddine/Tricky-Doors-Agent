"""Blind screens (18 Dec phone runs, #113) next to the leave / frontier / breadth rules (issue #114).

A *blind room* has no object but the HUD, a *blind close-up* only the HUD and back. #113 made explore leave a
close-up with nothing to tap (back tap, then the back key) and the sweep (M4) eligible on a blind screen of
any kind. These tests pin how the exploration rules answer on such screens, so a change in one of them that
breaks the other shows up here:

  screen                       leave_target  breadth  frontier        sweep_remaining  explore alone
  blind room (start)           None          None     []              > 0              wait (sweep's job)
  blind room (seen before)     None          None     room + close-up > 0, not eligible tap an object memory kept
  blind close-up               None          None     itself + room   > 0              tap back (it is untried)

None of the rules fights the sweep: the unproductive and breadth rules count only plain taps (``target``
set; sweep taps have none), they need a back control and objects to leave, and the sweep has its own budget.
"""

from __future__ import annotations

import pytest

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, Observation
from tricky_doors.contracts.skill import SkillContext
from tricky_doors.exploration.breadth import breadth_leave_target
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.frontier import frontier_scenes
from tricky_doors.exploration.scoring import explore_options
from tricky_doors.exploration.sweep import sweep_remaining
from tricky_doors.exploration.unproductive import leave_target
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.strategy.sweep_skill import SweepSkill

GOAL = Goal(kind=GoalKind.EXPLORE)
OPTS = explore_options({"unproductive_wait_untried": True})          # as in live_phone_b2.yaml


def ui(id_, box, label=None):
    return Hotspot(id=id_, bbox=box, kind="ui", label=label or id_)


MENU, HINT, CURRENCY, PLUS = (ui("menu", (163, 939, 305, 1070)), ui("hint", (1848, 939, 1989, 1070)),
                              ui("currency", (2126, 0, 2324, 75)), ui("plus", (2251, 4, 2317, 72), "+"))
BACK = ui("back", (2098, 939, 2235, 1070))
HUD = [MENU, HINT, CURRENCY, PLUS]
TABLE = Hotspot(id="table", bbox=(560, 660, 970, 880), kind="unknown", label="table")
FIREPLACE = Hotspot(id="fireplace", bbox=(1029, 212, 1594, 644), kind="unknown", label="stone fireplace")
PEN = Hotspot(id="pen", bbox=(300, 200, 500, 400), kind="unknown", label="pen")
MUG = Hotspot(id="mug", bbox=(900, 200, 1100, 400), kind="unknown", label="mug")


def look(w, scene, spots, step):
    w.update(observation=Observation(step=step, scene_id=scene, hotspots=list(spots)))


def tap(w, step, target, before, after=None):
    after = after or before
    w.update(feedback=Feedback(step=step, action=Action(kind=ActionKind.TAP, target=target),
                               scene_before=before, scene_after=after, changed=after != before))


def sweep_can_run(w) -> bool:
    skill = SweepSkill(SkillContext())
    skill.ctx.extras["frame_size"] = (2340, 1080)
    return skill.can_run(w, GOAL)


def answers(w):
    here = w.scene_id
    return {
        "leave": leave_target(w, OPTS), "breadth": breadth_leave_target(w, OPTS), "frontier": frontier_scenes(w, OPTS),
        "sweep_cells": sweep_remaining(w, here, OPTS), "sweep": sweep_can_run(w),
        "explore": ExploreSkill(unproductive_wait_untried=True).propose(w, GOAL).actions[0],
    }


def blind_room_at_start():
    w = WorldModel()
    look(w, "room", HUD, 0)
    return w


def blind_room_seen_before():
    w = WorldModel()
    look(w, "room", [TABLE, FIREPLACE, *HUD], 0)
    tap(w, 1, "table", "room", "desk")
    look(w, "desk", [PEN, MENU, HINT, BACK, CURRENCY, PLUS], 1)
    tap(w, 2, "back", "desk", "room")
    look(w, "room", HUD, 2)                                   # perception lost the objects
    return w


def blind_closeup(room_untried=True):
    w = WorldModel()
    look(w, "room", [TABLE, FIREPLACE, *HUD] if room_untried else [TABLE, *HUD], 0)
    tap(w, 1, "table", "room", "desk")
    look(w, "desk", [MENU, HINT, BACK, CURRENCY, PLUS], 1)
    return w


def test_blind_room_at_start_belongs_to_the_sweep():
    a = answers(blind_room_at_start())
    assert a["leave"] is None and a["breadth"] is None and a["frontier"] == []
    assert a["sweep_cells"] > 0 and a["sweep"]
    assert a["explore"].kind == ActionKind.WAIT                      # explore alone has nothing to tap


def test_blind_room_that_had_objects_taps_what_memory_kept():
    """Memory keeps a scene's last objects when a look shows none (run 190208, obs_0027): the room still has its
    table and the untried fireplace, so explore taps the fireplace (the agent taps it at its last box) before
    walking anywhere, and the sweep waits. Before, the room looked empty: the frontier walk to the desk through
    the table's last place (issue #127) and the sweep answered it."""
    w = blind_room_seen_before()
    a = answers(w)
    assert w.objects_kept_since("room") == 2
    assert a["leave"] is None and a["breadth"] is None and a["frontier"] == ["room", "desk"]
    assert a["sweep_cells"] > 0 and not a["sweep"]
    assert (a["explore"].kind, a["explore"].target) == (ActionKind.TAP, "fireplace")


@pytest.mark.parametrize("room_untried", [True, False])
def test_blind_closeup_is_left_through_its_back_control(room_untried):
    w = blind_closeup(room_untried)
    a = answers(w)
    assert a["leave"] is None and a["breadth"] is None              # nothing was tapped here: no rule fires
    assert a["sweep_cells"] > 0 and a["sweep"]                      # M4: sweep before leaving
    assert (a["explore"].kind, a["explore"].target) == (ActionKind.TAP, "back")
    assert "desk" in a["frontier"] and ("room" in a["frontier"]) == room_untried


def test_sweep_taps_do_not_count_for_the_leave_and_breadth_rules():
    """A blind close-up swept for 16 taps: the unproductive and breadth rules stay out of it, explore backs out."""
    w = blind_closeup()
    for i in range(16):
        w.update(feedback=Feedback(step=2 + i, action=Action(kind=ActionKind.TAP, xy=(100 + i, 100)),
                                   scene_before="desk", scene_after="desk", changed=False))
        look(w, "desk", [MENU, HINT, BACK, CURRENCY, PLUS], 2 + i)
    assert leave_target(w, OPTS) is None and breadth_leave_target(w, OPTS) is None
    assert ExploreSkill(unproductive_wait_untried=True).propose(w, GOAL).actions[0].target == "back"


def test_back_that_did_nothing_is_followed_by_the_back_key():
    """#113 fallback: nothing to tap, the back tap changed nothing -> the Android back key (not a loop)."""
    w = WorldModel()
    look(w, "desk", [MENU, HINT, BACK, CURRENCY, PLUS], 0)
    tap(w, 1, "back", "desk")
    p = ExploreSkill().propose(w, GOAL)
    assert p.actions[0].kind == ActionKind.BACK


def test_a_small_first_visit_closeup_with_everything_tapped_is_still_the_sweeps():
    """Known limit: two objects tapped, the room has more. The limit is 3 taps, so breadth does not act; the
    sweep (M4) may spend its budget here before explore goes back. Documented in the PR, not changed."""
    w = WorldModel()
    look(w, "room", [TABLE, FIREPLACE, *HUD], 0)
    tap(w, 1, "table", "room", "desk")
    spots = [PEN, MUG, MENU, HINT, BACK, CURRENCY, PLUS]
    look(w, "desk", spots, 1)
    for step, target in ((2, "pen"), (3, "mug")):
        tap(w, step, target, "desk")
        look(w, "desk", spots, step)
    assert breadth_leave_target(w, OPTS) is None and sweep_can_run(w)
