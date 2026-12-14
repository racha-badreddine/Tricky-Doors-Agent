"""investigate_v2 skill, inferred back edges and the far_key simulator run (issue #53)."""

from __future__ import annotations

from pathlib import Path

import pytest
from explore_helpers import box_for, hs, see, tap

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.contracts.skill import Termination
from tricky_doors.core.config import load_config
from tricky_doors.exploration.frontier import scene_distances
from tricky_doors.exploration.investigate_v2 import InvestigateV2Skill
from tricky_doors.exploration.navigation import first_hop, inferred_back_edges
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.sim.bench import run_scenario

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "m3_candidates.yaml"
GOAL = Goal(kind=GoalKind.EXPLORE)


def _with_key(w: WorldModel, scene: str, *spots: Hotspot, step: int) -> None:
    w.update(observation=Observation(step=step, scene_id=scene, hotspots=list(spots),
                                     inventory=[InventoryItem(id="key", xy=(0, 0))]))


def _corridor() -> WorldModel:
    """hall -(to_b)-> b -(to_c)-> c, back controls never tapped; key found in c."""
    w = WorldModel()
    see(w, "hall", hs("to_b", "door"), Hotspot(id="exit_door", bbox=box_for("exit_door"), state="locked"))
    tap(w, 1, "to_b", "hall", after="b")
    see(w, "b", hs("to_c", "door"), hs("back"), step=1)
    tap(w, 2, "to_c", "b", after="c")
    _with_key(w, "c", hs("back"), step=2)
    return w


# ------------------------------------------------------------ inferred back edges
def test_untried_back_is_assumed_to_return():
    w = _corridor()
    assert inferred_back_edges(w) == {"b": ("back", "hall"), "c": ("back", "b")}
    assert first_hop(w, "c", "hall") is None                    # default: only known transitions
    assert first_hop(w, "c", "hall", infer_back=True) == "back"
    assert "hall" not in scene_distances(w, "c")
    assert scene_distances(w, "c", infer_back=True)["hall"] == 2


def test_back_arrival_is_not_a_second_predecessor():
    w = _corridor()
    tap(w, 3, "back", "c", after="b")                           # real return c -> b
    see(w, "b", hs("to_c", "door"), hs("back"), step=3)
    assert inferred_back_edges(w) == {"b": ("back", "hall")}    # c's back is now known, b's still inferred


def test_two_entrances_make_back_ambiguous():
    w = WorldModel()
    see(w, "x", hs("to_m", "door"))
    tap(w, 1, "to_m", "x", after="m")
    see(w, "y", hs("to_m", "door"))
    tap(w, 2, "to_m", "y", after="m")
    see(w, "m", hs("back"), step=2)
    assert inferred_back_edges(w) == {}


def test_tapped_back_that_did_not_move_is_not_inferred():
    w = _corridor()
    tap(w, 3, "back", "c")                                       # no_change
    assert "c" not in inferred_back_edges(w)


# ------------------------------------------------------------ skill
def test_walks_toward_far_target():
    w = _corridor()
    skill = InvestigateV2Skill()
    assert skill.can_run(w, GOAL)
    p = skill.propose(w, GOAL)
    assert p.actions == [Action(kind=ActionKind.TAP, target="back")]
    assert "exit_door" in p.rationale and "exit_door" in skill.explain(w, GOAL)


def test_uses_item_when_target_is_here():
    w = WorldModel()
    _with_key(w, "hall", Hotspot(id="exit_door", bbox=box_for("exit_door"), state="locked"), step=0)
    p = InvestigateV2Skill().propose(w, GOAL)
    assert p.actions == [Action(kind=ActionKind.USE_ITEM, item="key", target="exit_door")]


def test_no_inventory_no_run():
    w = WorldModel()
    see(w, "hall", Hotspot(id="exit_door", bbox=box_for("exit_door"), state="locked"))
    assert not InvestigateV2Skill().can_run(w, GOAL)


def test_infer_back_can_be_disabled():
    assert not InvestigateV2Skill(infer_back=False).can_run(_corridor(), GOAL)


@pytest.mark.parametrize(("kind", "before", "after", "changed", "want"), [
    (ActionKind.USE_ITEM, "a", "a", True, Termination.DONE),
    (ActionKind.USE_ITEM, "a", "a", False, Termination.FAILED),
    (ActionKind.TAP, "a", "b", True, Termination.CONTINUE),
    (ActionKind.TAP, "a", "a", False, Termination.FAILED),
])
def test_termination(kind, before, after, changed, want):
    action = Action(kind=kind, target="t", item="key" if kind == ActionKind.USE_ITEM else None)
    fb = Feedback(step=1, action=action, scene_before=before, scene_after=after, changed=changed)
    assert InvestigateV2Skill().check_termination(WorldModel(), fb) == want


# ------------------------------------------------------------ config + simulator
def test_config_swaps_investigate_for_v2():
    cfg = load_config(CONFIG)
    assert "investigate_v2" in cfg.skills and "investigate" not in cfg.skills
    assert "investigate_v2" in cfg.router.skill_priority and "investigate" not in cfg.router.skill_priority
    assert "tricky_doors.exploration.investigate_v2" in cfg.plugins


@pytest.mark.parametrize(("unknown_kinds", "limit"), [(False, 28), (True, 28)])
def test_far_key_solved_faster(unknown_kinds, limit):
    """Baseline (configs/default.yaml): 33 steps, 38 with unknown kinds."""
    r = run_scenario(CONFIG, "far_key", None, unknown_kinds)
    assert r.solved and r.steps < limit
    assert r.skill_counts.get("investigate_v2", 0) >= 1
