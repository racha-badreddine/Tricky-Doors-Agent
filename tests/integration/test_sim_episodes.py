import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.core.config import load_config
from tricky_doors.eval.metrics import summarize
from tricky_doors.eval.run_episode import run_episodes


@pytest.mark.parametrize("name", ["default", "chain", "eval_b1", "eval_b2"])
def test_hybrid_configs_solve_sim(cfg_path, name):
    r = run_episodes(cfg_path(name), n=3)
    assert all(x.solved for x in r), r


def test_b0_baseline_runs_and_uses_llm(cfg_path):
    r = run_episodes(cfg_path("eval_b0"), n=2)
    s = summarize(r)
    assert s["mean_llm_calls"] > 0 and s["episodes"] == 2


def test_persisted_memory_speeds_up_second_run(cfg_path, tmp_path):
    mem = str(tmp_path / "mem.json")
    ov = {"memory": {"path": mem, "save_on_end": True, "load_on_start": True}}
    cfg = load_config(cfg_path("default"), ov)
    first = Agent(cfg, build(cfg)).run()
    cfg2 = load_config(cfg_path("default"), ov)
    parts = build(cfg2)
    assert parts.world.fact("hall/locked_door", "opens_with") is not None   # loaded from disk
    second = Agent(cfg2, parts).run()
    assert first.solved and second.solved
    assert second.steps <= first.steps


def test_episode_log_written(cfg_path, tmp_path):
    cfg = load_config(cfg_path("default"))
    log = tmp_path / "ep.jsonl"
    Agent(cfg, build(cfg), log).run()
    assert log.read_text().count("\n") > 3
