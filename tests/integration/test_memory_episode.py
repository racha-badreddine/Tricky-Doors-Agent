"""World model inside a full simulator episode (offline)."""

import json

import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.contracts.facts import Fact, FactStatus, Source
from tricky_doors.core.config import load_config


def _verified(subject, predicate, value):
    return Fact(subject=subject, predicate=predicate, value=value, status=FactStatus.KNOWN_TRUE,
                source=Source.ACTION_RESULT, confidence=1.0)


@pytest.mark.parametrize("scenario", ["two_rooms", "three_rooms_chain", "clue_code", "queens_room"])
def test_episode_runs_start_to_end_and_memory_is_consistent(cfg_path, scenario, tmp_path):
    cfg = load_config(cfg_path("default"), {"device": {"options": {"scenario": scenario}}})
    parts = build(cfg)
    result = Agent(cfg, parts).run()
    w = parts.world
    assert result.solved, result
    assert w.contradictions() == []                       # a clean run must not contradict itself
    p = w.to_planning_state()
    assert set(p.opened) <= set(p.locks)                  # every lock we opened is a known lock
    for target, item in p.locks.items():                  # and its key either came from a known source or is held
        assert item in p.sources or item in p.inventory or target in p.opened
    for sid, rec in w.state.scenes.items():               # every visible hotspot has a box to tap
        for hid in rec.hotspots:
            assert w.object_box(hid, sid) is not None
    w.save(tmp_path / "m.json")
    assert type(w).load(tmp_path / "m.json").state == w.state


def test_wrong_verified_fact_raises_contradiction_and_agent_recovers(cfg_path, tmp_path):
    cfg = load_config(cfg_path("default"), {"device": {"options": {"scenario": "three_rooms_chain"}}})
    parts = build(cfg)
    # Stale memory: it "knows" the silver key opens the exit (it opens the vault).
    parts.world.update(facts=[_verified("hall/exit_door", "opens_with", "silver_key"),
                              _verified("study/desk", "gives", "silver_key")])
    log = tmp_path / "ep.jsonl"
    result = Agent(cfg, parts, log).run()
    assert result.solved, result
    kinds = [c.kind for c in parts.world.contradictions()]
    # The stale fact is caught either by a failed unlock with it or, when investigate finishes its walk first
    # and opens the exit with the gold key (21 Dec: a walk to a target is finished), by the conflicting fact.
    assert {"unlock_failed", "fact_conflict"} & set(kinds)
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert any(e.get("contradiction", {}).get("subject") == "hall/exit_door" for e in events)
    assert parts.world.fact("hall/exit_door", "opens_with").value == "gold_key"   # corrected by a verified use
