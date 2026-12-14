"""memory.short_term / memory.long_term in a full simulator episode."""

import json

import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.core.config import AppConfig, load_config
from tricky_doors.memory.long_term import LongTermMemory
from tricky_doors.memory.short_term import DEFAULT_SIZE
from tricky_doors.memory.world_model import WorldModel

SCENARIOS = ["two_rooms", "clue_code", "queens_room", "sliding_room", "far_key"]


def _run(cfg, tmp_path, name, world=None):
    parts = build(cfg)
    if world is not None:
        parts.world = world
    log = tmp_path / f"{name}.jsonl"
    result = Agent(cfg, parts, log).run()
    actions = [(e["skill"], e["action"], e["scene"]) for e in map(json.loads, log.read_text().splitlines())
               if "action" in e]
    return result, actions, parts.world


def test_defaults(cfg_path):
    for cfg in (load_config(cfg_path("default")), AppConfig()):
        assert cfg.memory.short_term.size == DEFAULT_SIZE
        assert cfg.memory.long_term.enabled is False


def test_short_term_size_from_config(cfg_path):
    cfg = load_config(cfg_path("default"), {"memory": {"short_term": {"size": 7}}})
    parts = build(cfg)
    assert parts.world.short_term.size == 7
    Agent(cfg, parts).run()
    assert len(parts.world.recent()) == 7


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_long_term_disabled_is_exactly_the_old_behaviour(cfg_path, scenario, tmp_path, monkeypatch):
    """Off (the default): no file touched, never consolidated, same actions and memory as a plain WorldModel()."""
    lt_path = tmp_path / "lt.json"

    def never(*a, **k):
        raise AssertionError("long-term memory must not be used when disabled")

    monkeypatch.setattr(LongTermMemory, "load", never)
    monkeypatch.setattr(LongTermMemory, "consolidate", never)
    ov = {"device": {"options": {"scenario": scenario}},
          "memory": {"long_term": {"enabled": False, "path": str(lt_path)}}}
    cfg = load_config(cfg_path("default"), ov)
    r_off, a_off, w_off = _run(cfg, tmp_path, "off")
    r_old, a_old, w_old = _run(cfg, tmp_path, "old", world=WorldModel())        # the pre-long-term world model
    assert w_off.long_term is None
    assert (r_off, a_off) == (r_old, a_old)
    assert w_off.state == w_old.state
    assert not lt_path.exists()


@pytest.mark.parametrize("scenario", ["queens_room", "sliding_room"])
def test_long_term_enabled_learns_puzzle_family_across_episodes(cfg_path, scenario, tmp_path):
    lt_path = tmp_path / "lt.json"
    ov = {"device": {"options": {"scenario": scenario}}, "memory": {"long_term": {"enabled": True, "path": str(lt_path)}}}
    kind = scenario.removesuffix("_room")
    for i in range(2):
        cfg = load_config(cfg_path("default"), ov)
        parts = build(cfg)
        assert parts.world.long_term.episodes == i                           # loaded at episode start
        assert Agent(cfg, parts).run().solved
    lt = LongTermMemory.load(lt_path)
    st = lt.puzzle_stats(kind)
    assert lt.episodes == 2 and st.success == 2 and st.fail == 0 and st.solver == kind
    assert any(t.kind == "ui" for t in lt.templates().values())


def test_cancelled_long_term_write_is_logged_and_the_run_still_ends(cfg_path, tmp_path, monkeypatch):
    from tricky_doors.memory import long_term

    lt_path = tmp_path / "lt.json"
    ov = {"device": {"options": {"scenario": "two_rooms"}}, "memory": {"long_term": {"enabled": True, "path": str(lt_path)}}}
    monkeypatch.setattr(long_term, "check_no_episode_secrets",
                        lambda data, secrets: (_ for _ in ()).throw(long_term.EpisodeLeak("test leak")))
    cfg = load_config(cfg_path("default"), ov)
    log = tmp_path / "ep.jsonl"
    assert Agent(cfg, build(cfg), log).run().solved
    assert not lt_path.exists()
    assert any("write cancelled" in e.get("warning", "") for e in map(json.loads, log.read_text().splitlines()))


def test_long_term_enabled_does_not_store_the_clue_code(cfg_path, tmp_path):
    lt_path = tmp_path / "lt.json"
    ov = {"device": {"options": {"scenario": "clue_code"}}, "memory": {"long_term": {"enabled": True, "path": str(lt_path)}}}
    cfg = load_config(cfg_path("default"), ov)
    parts = build(cfg)
    assert Agent(cfg, parts).run().solved
    assert any("1984" in c.text for c in parts.world.clues())           # the episode did read the code ...
    text = lt_path.read_text()
    for secret in ["1984", "Kitchen code", "exit_door", "hall", "kitchen", "study"]:
        assert secret not in text, secret                                # ... but long-term memory did not keep it
