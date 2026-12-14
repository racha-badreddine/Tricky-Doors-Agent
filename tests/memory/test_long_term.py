"""Long-term memory: level-independent knowledge only, read-only during the run."""

import json
import logging

import pytest
from memory_helpers import fb, obs

from tricky_doors.contracts.facts import Fact, FactStatus, Source
from tricky_doors.contracts.observation import Hotspot, Observation
from tricky_doors.memory.long_term import (
    SCHEMA_VERSION,
    EpisodeLeak,
    InterfaceTemplate,
    LongTermMemory,
    LongTermState,
    PuzzleFamilyStats,
)
from tricky_doors.memory.world_model import WorldModel


def ui_obs(scene, step=0, puzzle=None, puzzle_state=None, texts=()):
    return Observation(
        step=step, scene_id=scene, texts=list(texts), puzzle_kind=puzzle, puzzle_state=puzzle_state,
        # Real ids are per-frame hashes; only kind, label and position repeat.
        hotspots=[Hotspot(id=f"hotspot_{scene}_{step}_a", bbox=(880, 1560, 1040, 1680), kind="ui", label="Back"),
                  Hotspot(id=f"hotspot_{scene}_{step}_b", bbox=(0, 0, 50, 50), kind="object", label="vase")],
    )


def episode(puzzles=(("queens", "solved"),)) -> WorldModel:
    """hall -> puzzle scenes -> hall; one clue with a code; one verified unlock.

    Per puzzle: "solved" (moves, closes in place), "failed" (moves, then left), "left" (no moves, left).
    """
    w = WorldModel()
    w.update(observation=ui_obs("hall", texts=["Kitchen code: 1984"]))
    step = 1
    for kind, how in puzzles:
        board = f"{kind}_board"
        w.update(observation=ui_obs(board, step, puzzle=kind, puzzle_state={"board": [[3, 1], [2, 0]]}))
        step += 1
        if how != "left":
            w.update(observation=ui_obs(board, step, puzzle=kind), feedback=fb(step, None, before=board, after=board))
            step += 1
        if how == "solved":                                          # gone for two frames in place
            w.update(observation=ui_obs(board, step))
            step += 1
        w.update(observation=ui_obs(board if how == "solved" else "hall", step))
        step += 1
    w.update(observation=obs("hall", inv=["brass_key"], step=step))
    w.update(observation=obs("exit", step=step + 1),
             feedback=fb(step + 1, "door", item="brass_key", after="exit", changed=True))
    return w


def test_missing_file_is_empty_memory(tmp_path):
    lt = LongTermMemory.load(tmp_path / "none.json")
    assert lt.episodes == 0 and lt.puzzle_stats("queens") is None and lt.find_template("ui", "back") is None
    assert not (tmp_path / "none.json").exists()                     # loading never writes


def test_consolidate_writes_family_stats_and_templates(tmp_path):
    path = tmp_path / "lt.json"
    lt = LongTermMemory.load(path)
    w = episode([("queens", "solved"), ("sliding", "failed"), ("maze", "left")])
    lt.consolidate(w, solver_for=lambda k: f"{k}_solver")
    lt2 = LongTermMemory.load(path)
    assert lt2.episodes == 1
    q, s = lt2.puzzle_stats("queens"), lt2.puzzle_stats("sliding")
    assert (q.solver, q.success, q.fail) == ("queens_solver", 1, 0)
    assert (s.solver, s.success, s.fail) == (None, 0, 1)
    assert lt2.puzzle_stats("maze") is None                          # only looked at: neutral, not a fail
    assert lt2.templates() == {
        "ui:back@950,1600": InterfaceTemplate(kind="ui", label="back", box=(880, 1560, 1040, 1680), episodes=1)}
    assert lt2.find_template("object", "vase") is None               # not UI: level content


def test_consolidate_accumulates_over_episodes(tmp_path):
    path = tmp_path / "lt.json"
    LongTermMemory.load(path).consolidate(episode([("queens", "solved")]), solver_for=lambda k: k)
    LongTermMemory.load(path).consolidate(episode([("queens", "failed"), ("queens", "left")]))
    lt = LongTermMemory.load(path)
    q = lt.puzzle_stats("queens")
    assert (lt.episodes, q.success, q.fail, q.solver) == (2, 1, 1, "queens")
    assert lt.find_template("ui", "back").episodes == 2              # new ids every run, one template


def test_puzzle_still_open_at_episode_end_counts_as_fail(tmp_path):
    w = WorldModel()
    w.update(observation=ui_obs("board", puzzle="queens"))
    st = LongTermMemory.summarize(w).puzzle_families["queens"]
    assert (st.success, st.fail) == (0, 1)


def test_level_specific_values_are_never_written(tmp_path):
    path = tmp_path / "lt.json"
    w = episode([("sliding", "solved")])
    w.update(facts=[Fact(subject="vault/safe", predicate="code", value="7319", status=FactStatus.KNOWN_TRUE,
                         source=Source.CV_OCR)])
    LongTermMemory.load(path).consolidate(w, solver_for=lambda k: k)
    text = path.read_text()
    for secret in ["1984", "Kitchen code", "7319", "brass_key", "hall/door", "vault/safe", "[[3, 1], [2, 0]]",
                   "hall", "exit", "sliding_board", "vase"]:
        assert secret not in text, secret
    data = json.loads(text)
    assert set(data) == {"version", "episodes", "puzzle_families", "interface_templates"}


def test_guard_refuses_to_write_anything_on_a_leak(tmp_path, monkeypatch, caplog):
    path = tmp_path / "lt.json"
    lt = LongTermMemory.load(path)
    lt.consolidate(episode())
    before = path.read_text()
    real = LongTermMemory.summarize

    def leaky(world, solver_for=None):
        out = real(world, solver_for)
        out.interface_templates["ui:keypad"] = InterfaceTemplate(           # a code smuggled in a label
            kind="ui", label="keypad 1984", box=(0, 0, 10, 10))
        return out

    monkeypatch.setattr(LongTermMemory, "summarize", staticmethod(leaky))
    with caplog.at_level(logging.WARNING, logger="tricky_doors.memory.long_term"), pytest.raises(EpisodeLeak):
        lt.consolidate(episode())
    assert any("write cancelled" in r.getMessage() and "1984" in r.getMessage() for r in caplog.records)
    assert path.read_text() == before                                # file untouched
    assert lt.episodes == 1                                          # memory untouched


@pytest.mark.parametrize("name", ["[[3, 1], [2, 0]]", "brass_key", "hall/door"])
def test_guard_catches_an_arrangement_and_level_names(tmp_path, monkeypatch, name):
    """Even through a whitelisted field (a family name here), level content is refused."""
    w = WorldModel()
    w.update(observation=ui_obs("board", puzzle="sliding", puzzle_state={"board": [[3, 1], [2, 0]]}))
    w.update(facts=[Fact(subject="hall/door", predicate="opens_with", value="brass_key",
                         status=FactStatus.KNOWN_TRUE, source=Source.ACTION_RESULT)])
    real = LongTermMemory.summarize

    def leaky(world, solver_for=None):
        out = real(world, solver_for)
        out.puzzle_families[name] = PuzzleFamilyStats(success=1)
        return out

    monkeypatch.setattr(LongTermMemory, "summarize", staticmethod(leaky))
    with pytest.raises(EpisodeLeak):
        LongTermMemory(tmp_path / "lt.json").consolidate(w)
    assert not (tmp_path / "lt.json").exists()


def test_only_whitelisted_fields_are_merged(tmp_path, monkeypatch):
    class Extra(LongTermState):
        model_config = {"extra": "allow"}

    real = LongTermMemory.summarize
    monkeypatch.setattr(LongTermMemory, "summarize",
                        staticmethod(lambda world, solver_for=None: Extra(**real(world).model_dump(), code="1984")))
    LongTermMemory(tmp_path / "lt.json").consolidate(episode())
    assert "code" not in json.loads((tmp_path / "lt.json").read_text())


def test_box_coordinates_that_look_like_digits_are_not_false_leaks(tmp_path):
    w = WorldModel()
    w.update(observation=ui_obs("hall", texts=["code 1040"]))          # 1040 is also in the back button box
    LongTermMemory(tmp_path / "lt.json").consolidate(w)
    assert LongTermMemory.load(tmp_path / "lt.json").find_template("ui", "back").box == (880, 1560, 1040, 1680)


def test_read_only_during_the_run(tmp_path):
    path = tmp_path / "lt.json"
    LongTermMemory.load(path).consolidate(episode(), solver_for=lambda k: k)
    lt = LongTermMemory.load(path)
    lt.puzzle_stats("queens").success = 99
    lt.find_template("ui", "back").episodes = 99
    lt.snapshot().episodes = 99
    assert lt.puzzle_stats("queens").success == 1 and lt.find_template("ui", "back").episodes == 1 and lt.episodes == 1
    w = WorldModel(long_term=lt)
    w.update(observation=ui_obs("board", puzzle="queens"))
    w.update(observation=ui_obs("board", step=1))
    w.start_episode()
    assert lt.snapshot() == LongTermMemory.load(path).snapshot()   # world updates never touch it
    assert path.read_text() == LongTermMemory.load(path).snapshot().model_dump_json(indent=2)


def _ui(world, step, *buttons):
    world.update(observation=Observation(step=step, scene_id="room", hotspots=[
        Hotspot(id=f"h{step}_{i}", bbox=box, kind="ui", label=label) for i, (label, box) in enumerate(buttons)]))


def test_templates_match_by_kind_label_and_position(tmp_path):
    path = tmp_path / "lt.json"
    w = WorldModel()
    _ui(w, 0, ("Menu", (100, 900, 200, 1000)), ("menu", (2200, 900, 2300, 1000)), ("hint", (100, 50, 200, 150)))
    LongTermMemory.load(path).consolidate(w)
    w2 = WorldModel()                                                 # next run: new ids, boxes jitter
    _ui(w2, 0, ("MENU ", (108, 905, 210, 1003)), ("hint", (2200, 50, 2300, 150)))
    LongTermMemory.load(path).consolidate(w2)
    lt = LongTermMemory.load(path)
    assert sorted(lt.templates()) == ["ui:hint@150,100", "ui:hint@2250,100", "ui:menu@150,950", "ui:menu@2250,950"]
    left = lt.find_template("ui", "menu", near=(100, 900, 200, 1000))
    assert left.episodes == 2 and left.box == (108, 905, 210, 1003)  # same button, box follows the latest
    assert lt.find_template("ui", "Menu", near=(2200, 900, 2300, 1000)).episodes == 1
    assert lt.find_template("ui", "hint", near=(2200, 50, 2300, 150)).box == (2200, 50, 2300, 150)
    assert lt.find_template("ui", "settings") is None


def test_same_button_in_several_scenes_is_one_template(tmp_path):
    w = WorldModel()
    for i, scene in enumerate(["hall", "study", "cellar"]):
        w.update(observation=Observation(step=i, scene_id=scene, hotspots=[
            Hotspot(id=f"{scene}_back", bbox=(880 + i, 1560, 1040 + i, 1680), kind="ui", label="back")]))
    assert len(LongTermMemory.summarize(w).interface_templates) == 1


def test_v1_file_keeps_puzzle_stats_and_drops_id_keyed_templates(tmp_path):
    p = tmp_path / "lt.json"
    p.write_text(json.dumps({"version": 1, "episodes": 3,
                             "puzzle_families": {"queens": {"solver": "queens", "success": 2, "fail": 1}},
                             "interface_templates": {"hotspot_ab12": {"kind": "ui", "box": [1, 1, 9, 9], "episodes": 3}}}))
    lt = LongTermMemory.load(p)
    assert lt.episodes == 3 and lt.puzzle_stats("queens").success == 2 and lt.templates() == {}


def test_unknown_version_is_rejected(tmp_path):
    p = tmp_path / "lt.json"
    p.write_text(json.dumps({"version": SCHEMA_VERSION + 1}))
    with pytest.raises(ValueError):
        LongTermMemory.load(p)
