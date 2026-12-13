"""Explore leaves an unsolvable puzzle instead of tapping the board (second safety net to leave_puzzle)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, Observation
from tricky_doors.contracts.skill import Event, Proposal
from tricky_doors.core.config import load_config
from tricky_doors.core.plugins import load_components
from tricky_doors.core.puzzles import puzzle_unsolvable
from tricky_doors.core.registries import SOLVERS
from tricky_doors.exploration.explore_skill import ExploreSkill, unsolvable_open_puzzle
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.sim.simulator import SimPerceiver
from tricky_doors.strategy.leave_puzzle_skill import LeavePuzzleSkill

load_components()                          # registers the solvers, as build() does in a real run

GOAL = Goal(kind=GoalKind.EXPLORE)
ROOT = Path(__file__).resolve().parents[2]
SCENARIO = ROOT / "tests/strategy/scenarios/optional_puzzle.yaml"
BOARD = (140, 300, 940, 1100)              # optional_puzzle's chessboard board_bbox
BACK = Hotspot(id="back", bbox=(880, 1560, 1040, 1680), kind="ui")
# Live perception reported boxes inside the board; explore used to tap them.
CELLS = [Hotspot(id=f"cell_{i}", bbox=(160 + 200 * i, 320, 320 + 200 * i, 480), kind="puzzle") for i in range(4)]
BOARD_READ = {"n": 4, "cell_xy": {"0,0": [240, 400]}}


@pytest.fixture
def no_queens_solver(monkeypatch):
    monkeypatch.delitem(SOLVERS._factories, "queens")


def puzzle_world(kind, board=None, hotspots=(*CELLS, BACK)):
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="puzzle_screen", hotspots=list(hotspots),
                                     puzzle_kind=kind, puzzle_state=board))
    return w


def act(world):
    return ExploreSkill().propose(world, GOAL).actions[0]


# --- the rule ------------------------------------------------------------------------------------

def test_no_solver_with_back_control_taps_back():
    a = act(puzzle_world("sliding_blocks"))
    assert (a.kind, a.target) == (ActionKind.TAP, "back")


def test_no_solver_without_back_control_sends_the_back_key():
    a = act(puzzle_world("sliding_blocks", hotspots=CELLS))
    assert a.kind == ActionKind.BACK and a.target is None


def test_solver_but_board_not_read_still_leaves():
    assert "queens" in SOLVERS
    a = act(puzzle_world("queens", board=None))
    assert (a.kind, a.target) == (ActionKind.TAP, "back")
    a = act(puzzle_world("queens", board={"n": 4}))               # a state without cell_xy is not a board
    assert (a.kind, a.target) == (ActionKind.TAP, "back")


def test_never_taps_the_board_over_many_steps():
    w = puzzle_world("sliding_blocks")
    skill = ExploreSkill()
    for _ in range(10):
        assert skill.propose(w, GOAL).actions[0].target == "back"


def test_same_rule_and_same_action_as_leave_puzzle():
    """The exact rule of Member 4's leave_puzzle (core.puzzles.puzzle_unsolvable), and the same exit."""
    leave = LeavePuzzleSkill()
    cases = [("sliding_blocks", None), ("queens", None), ("queens", {"n": 4}), ("queens", BOARD_READ), (None, None)]
    for kind, board in cases:
        for spots in ((*CELLS, BACK), tuple(CELLS)):
            w = puzzle_world(kind, board, spots)
            assert bool(unsolvable_open_puzzle(w)) == leave.can_run(w, GOAL) == puzzle_unsolvable(
                kind, bool(board and "cell_xy" in board))
            if leave.can_run(w, GOAL):
                assert act(w) == leave.propose(w, GOAL).actions[0]


def test_solvable_puzzle_is_unchanged():
    """Solver registered and board read: explore does what it did before (best untried hotspot)."""
    w = puzzle_world("queens", BOARD_READ)
    assert unsolvable_open_puzzle(w) is None
    a = act(w)
    assert a.kind == ActionKind.TAP and a.target == "cell_0"


def test_no_puzzle_is_unchanged():
    w = puzzle_world(None, None)
    assert unsolvable_open_puzzle(w) is None
    assert act(w).target == "cell_0"
    w2 = puzzle_world(None, None, hotspots=[BACK])
    assert act(w2).target == "back"


# --- STUCK: the router forces explore -----------------------------------------------------------

def test_router_forces_explore_on_stuck_and_explore_leaves(cfg_path):
    cfg = load_config(cfg_path("default"))
    router = build(cfg).router
    w = puzzle_world("sliding_blocks")
    assert router.select(w, GOAL, None).skill.name == "leave_puzzle"
    chosen = router.select(w, GOAL, Event.STUCK).skill
    assert chosen.name == "explore"                                # router.stuck_skill
    assert chosen.propose(w, GOAL).actions[0].target == "back"


def _run_optional_puzzle(cfg_path, monkeypatch, leave_fails):
    """M4's optional_puzzle end to end, with live-like board boxes added by perception.

    ``leave_fails``: leave_puzzle waits instead of leaving, so the agent stays stuck in the puzzle and
    the router forces explore (stuck_after 2). Returns the result and explore's actions in the puzzle.
    """
    observe = SimPerceiver.observe

    def with_board_boxes(self, frame, step):
        obs = observe(self, frame, step)
        if obs.puzzle_kind:
            obs = obs.model_copy(update={"hotspots": [*CELLS, *obs.hotspots]})
        return obs

    monkeypatch.setattr(SimPerceiver, "observe", with_board_boxes)
    if leave_fails:
        monkeypatch.setattr(LeavePuzzleSkill, "propose",
                            lambda self, w, g: Proposal(actions=[Action(kind=ActionKind.WAIT)], rationale="test"))
    in_puzzle: list[tuple[Action, str]] = []
    propose = ExploreSkill.propose

    def recording(self, world, goal):
        p = propose(self, world, goal)
        if world.puzzle_kind:
            in_puzzle.append((p.actions[0], p.rationale))
        return p

    monkeypatch.setattr(ExploreSkill, "propose", recording)
    cfg = load_config(cfg_path("default"), {"device": {"options": {"path": str(SCENARIO)}},
                                            "run": {"max_steps": 40, "stuck_after": 2}})
    return Agent(cfg, build(cfg)).run(), in_puzzle


def test_end_to_end_stuck_in_unsolvable_puzzle_explore_leaves(cfg_path, monkeypatch, no_queens_solver):
    result, in_puzzle = _run_optional_puzzle(cfg_path, monkeypatch, leave_fails=True)
    assert result.solved, result
    assert in_puzzle, "explore was never forced inside the puzzle"
    assert all(a.target == "back" for a, _ in in_puzzle)           # never a board cell
    assert "solve_puzzle" not in result.skill_counts


def test_end_to_end_unsolvable_puzzle_with_working_leave_puzzle(cfg_path, monkeypatch, no_queens_solver):
    result, in_puzzle = _run_optional_puzzle(cfg_path, monkeypatch, leave_fails=False)
    assert result.solved, result
    assert result.skill_counts.get("leave_puzzle") == 1
    assert all(a.target == "back" for a, _ in in_puzzle)


def test_end_to_end_with_solver_the_puzzle_is_solved_as_before(cfg_path, monkeypatch):
    result, in_puzzle = _run_optional_puzzle(cfg_path, monkeypatch, leave_fails=False)
    assert result.solved and result.skill_counts.get("solve_puzzle") == 1
    assert "leave_puzzle" not in result.skill_counts
    assert not any("unsolvable" in why for _, why in in_puzzle)   # explore never took the exit
