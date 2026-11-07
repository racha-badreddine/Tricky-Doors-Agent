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
