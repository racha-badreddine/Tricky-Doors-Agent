import json
from pathlib import Path

import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, Observation
from tricky_doors.core.config import load_config
from tricky_doors.core.plugins import load_components
from tricky_doors.core.puzzles import puzzle_unsolvable
from tricky_doors.core.registries import SOLVERS
from tricky_doors.exploration.frontier import frontier_scenes
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.strategy.episode_log import RunRecorder
from tricky_doors.strategy.leave_puzzle_skill import LeavePuzzleSkill

load_components()                         # registers the solvers, as build() does in a real run
GOAL = Goal(kind=GoalKind.EXPLORE)
SCENARIO = Path(__file__).parent / "scenarios" / "optional_puzzle.yaml"
BACK = Hotspot(id="back_arrow", bbox=(900, 900, 1000, 1000), kind="ui", label="back")
CELL = Hotspot(id="cell", bbox=(100, 100, 200, 200))


@pytest.fixture
def no_queens_solver(monkeypatch):
    """Pretend the queens solver does not exist (like the real sliding-block puzzle today)."""
    monkeypatch.delitem(SOLVERS._factories, "queens")


def _world(kind, board=None, hotspots=(BACK, CELL)):
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="puzzle_screen", hotspots=list(hotspots),
                                     puzzle_kind=kind, puzzle_state=board))
    return w


def test_unsolvable_rule():
    assert not puzzle_unsolvable(None, False)                       # not a puzzle
    assert puzzle_unsolvable("sliding_blocks", True)                 # no solver for this kind
    assert puzzle_unsolvable("queens", False)                        # solver, but no board read
    assert not puzzle_unsolvable("queens", True)                     # solve_puzzle handles it


def test_eligible_only_on_puzzles_solve_puzzle_cannot_handle():
    skill = LeavePuzzleSkill()
    assert not skill.can_run(_world(None), GOAL)
    assert skill.can_run(_world("sliding_blocks", {"cell_xy": {}}), GOAL)
    assert skill.can_run(_world("queens"), GOAL)
    assert not skill.can_run(_world("queens", {"n": 4, "cell_xy": {"0,0": [1, 1]}}), GOAL)
    assert "no solver" in skill.explain(_world("sliding_blocks"), GOAL)
    assert "could not be read" in skill.explain(_world("queens"), GOAL)


def test_leaves_by_the_back_control_else_the_back_key():
    p = LeavePuzzleSkill().propose(_world("sliding_blocks"), GOAL)
    assert [(a.kind, a.target) for a in p.actions] == [(ActionKind.TAP, "back_arrow")]
    p = LeavePuzzleSkill().propose(_world("sliding_blocks", hotspots=[CELL]), GOAL)
    assert [a.kind for a in p.actions] == [ActionKind.BACK]


def test_done_when_the_puzzle_closed():
    skill, w = LeavePuzzleSkill(), _world("sliding_blocks")
    tap = Action(kind=ActionKind.TAP, target="back_arrow")
    stayed = Feedback(step=1, action=tap, scene_before="puzzle_screen", scene_after="puzzle_screen", changed=False)
    moved = Feedback(step=1, action=tap, scene_before="puzzle_screen", scene_after="room", changed=True)
    assert skill.check_termination(w, stayed).value == "failed"
    assert skill.check_termination(w, moved).value == "done"


def test_memory_remembers_puzzle_scenes_and_frontier_skips_unsolvable_ones():
    w = _world("sliding_blocks")
    assert w.scene_puzzle("puzzle_screen") == ("sliding_blocks", False)
    w.update(observation=Observation(step=1, scene_id="room", hotspots=[CELL]))
    assert w.scene_puzzle("room") == (None, False)
    assert "puzzle_screen" not in frontier_scenes(w)                 # untried cell there, but unsolvable
    w2 = _world("queens", {"n": 4, "cell_xy": {"0,0": [1, 1]}})
    w2.update(observation=Observation(step=1, scene_id="room", hotspots=[CELL]))
    assert "puzzle_screen" in frontier_scenes(w2)                    # solvable puzzles stay on the frontier


def _run(tmp_path, cfg_path):
    cfg = load_config(cfg_path("default"), {"device": {"options": {"path": str(SCENARIO)}}, "run": {"max_steps": 40}})
    rec = RunRecorder(tmp_path / "run", cfg)
    result = Agent(cfg, build(cfg), recorder=rec).run()
    steps = [json.loads(x) for x in (rec.dir / "steps.jsonl").read_text().splitlines()]
    entered = sum(
        1 for s in steps
        if s.get("scene") == "chessboard" and s.get("feedback", {}).get("scene_before") != "chessboard"
    )
    return result, entered


def test_agent_leaves_an_unsolvable_puzzle_and_finds_the_other_way(tmp_path, cfg_path, no_queens_solver):
    result, entered = _run(tmp_path, cfg_path)
    assert result.solved, result
    assert result.skill_counts.get("leave_puzzle") == 1 and "solve_puzzle" not in result.skill_counts
    assert entered == 1                                              # went in once, never walked back in


def test_with_a_solver_the_puzzle_is_solved_not_left(tmp_path, cfg_path):
    result, _ = _run(tmp_path, cfg_path)
    assert result.solved and "leave_puzzle" not in result.skill_counts
    assert result.skill_counts.get("solve_puzzle") == 1
