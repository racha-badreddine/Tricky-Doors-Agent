from pathlib import Path

from tricky_doors.eval.router_suite import run_suite

ROOT = Path(__file__).resolve().parents[2]


def test_router_situation_suite_rule_mode():
    results = run_suite(str(ROOT / "configs/default.yaml"), str(ROOT / "tests/router_situations.yaml"))
    wrong = [(n, e, g) for n, e, g in results if e != g]
    assert not wrong, wrong


def test_llm_router_only_chooses_among_eligible(cfg_path):
    from tricky_doors.app.build import build
    from tricky_doors.contracts.goals import Goal, GoalKind
    from tricky_doors.contracts.skill import Event
    from tricky_doors.core.config import load_config

    cfg = load_config(cfg_path("eval_b2"))
    parts = build(cfg)
    parts.llm.inner.script = ["solve_puzzle"]            # not eligible (no puzzle) -> must be ignored
    from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation

    parts.world.update(observation=Observation(
        step=0, scene_id="s", hotspots=[Hotspot(id="x", bbox=(0, 0, 5, 5))],
        inventory=[InventoryItem(id="k", xy=(1, 1))]))
    sel = parts.router.select(parts.world, Goal(kind=GoalKind.EXPLORE), Event.START)
    assert sel.skill.name in sel.eligible and sel.skill.name != "solve_puzzle"


class _Prefers:
    """Fake LLM that always answers with its favourite skill when it is eligible."""

    model = "prefers"
    calls = 0

    def __init__(self, favourite):
        self.favourite = favourite

    def complete(self, prompt):
        return ""

    def choose(self, prompt, options):
        return self.favourite if self.favourite in options else None


def test_llm_that_always_picks_explore_cannot_starve_other_skills():
    """Regression: STUCK recovery re-picked the current ``explore`` forever (200 steps, never solved)."""
    from tricky_doors.app.agent import Agent
    from tricky_doors.app.build import build
    from tricky_doors.core.config import load_config

    cfg = load_config(
        str(ROOT / "configs/eval_b1_chain.yaml"), {"router": {"kind": "llm"}, "llm": {"kind": "mock"}}
    )
    parts = build(cfg)
    parts.llm.inner = _Prefers("explore")
    assert Agent(cfg, parts).run().solved


def test_an_llm_that_likes_explore_gets_the_sweep_on_a_blind_room():
    """20 Dec emulator run: B2's LLM chose explore on a room with no boxes and it waited 25 times."""
    from tricky_doors.app.build import build
    from tricky_doors.contracts.goals import Goal, GoalKind
    from tricky_doors.contracts.observation import Hotspot, Observation
    from tricky_doors.contracts.skill import Event
    from tricky_doors.core.config import load_config

    cfg = load_config(str(ROOT / "configs/live_phone_b2.yaml"), {"llm": {"kind": "mock"}})
    parts = build(cfg)
    parts.llm.inner = _Prefers("explore")
    parts.world.update(observation=Observation(step=0, scene_id="room", hotspots=[
        Hotspot(id="menu", bbox=(170, 946, 290, 1064), kind="ui", label="menu"),
        Hotspot(id="hint", bbox=(1854, 945, 1970, 1065), kind="ui", label="hint")]))
    sel = parts.router.select(parts.world, Goal(kind=GoalKind.EXPLORE), Event.START)
    assert "explore" not in sel.eligible and sel.skill.name == "sweep"
