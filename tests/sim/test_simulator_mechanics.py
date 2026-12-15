"""Unit tests for the scenario-driven simulator mechanics (Member 3)."""

from pathlib import Path

import pytest
import yaml

from tricky_doors.core.frame import frame_size
from tricky_doors.execution.solvers.constraint import solve_queens
from tricky_doors.execution.solvers.sliding import solve_sliding
from tricky_doors.perception.validator import validate
from tricky_doors.sim.bench import format_table, run_scenario, scenario_names
from tricky_doors.sim.simulator import ScenarioError, SimDevice, SimPerceiver

BACK = {"id": "back", "bbox": [880, 1560, 1040, 1680], "kind": "ui", "goto": "a"}


def make(tmp_path: Path, scenes: dict, start: str = "a", goal: str = "exit") -> SimDevice:
    p = tmp_path / "scenario.yaml"
    p.write_text(yaml.safe_dump({"start": start, "goal_scene": goal, "scenes": scenes}), encoding="utf-8")
    return SimDevice(path=str(p))


def spot(dev: SimDevice, hid: str) -> dict:
    return next(h for h in dev.screenshot()["hotspots"] if h["id"] == hid)


def tap(dev: SimDevice, hid: str) -> None:
    x1, y1, x2, y2 = spot(dev, hid)["bbox"]
    dev.tap((x1 + x2) // 2, (y1 + y2) // 2)


def ids(dev: SimDevice) -> list[str]:
    return [h["id"] for h in dev.screenshot()["hotspots"]]


def use(dev: SimDevice, item: str, hid: str) -> None:
    inv = dev.screenshot()["inventory"]
    dev.tap(*next(i["xy"] for i in inv if i["id"] == item))
    tap(dev, hid)


# ------------------------------------------------------------------ hidden / reveals
def test_hidden_hotspot_appears_after_reveal_tap(tmp_path):
    dev = make(tmp_path, {"a": {"hotspots": [
        {"id": "drawer", "bbox": [100, 100, 300, 300], "reveals": ["coin"]},
        {"id": "coin", "bbox": [400, 100, 500, 200], "hidden": True, "gives": "coin"},
    ]}})
    assert ids(dev) == ["drawer"]
    dev.tap(450, 150)                                  # tapping a hidden spot does nothing
    assert dev.inventory == []
    tap(dev, "drawer")
    assert ids(dev) == ["drawer", "coin"]
    tap(dev, "coin")
    assert dev.inventory == ["coin"]


def test_locked_hotspot_reveals_only_after_unlock(tmp_path):
    dev = make(tmp_path, {"a": {"hotspots": [
        {"id": "key_spot", "bbox": [100, 1200, 300, 1400], "gives": "key"},
        {"id": "box", "bbox": [100, 100, 300, 300], "requires": "key", "reveals": ["gem"]},
        {"id": "gem", "bbox": [400, 100, 500, 200], "hidden": True},
    ]}})
    tap(dev, "box")
    assert "gem" not in ids(dev)
    tap(dev, "key_spot")
    use(dev, "key", "box")
    assert "gem" in ids(dev)


def test_reveal_in_another_scene(tmp_path):
    dev = make(tmp_path, {
        "a": {"hotspots": [{"id": "lever", "bbox": [100, 100, 300, 300], "reveals": ["b/hatch"]},
                           {"id": "to_b", "bbox": [400, 100, 600, 300], "goto": "b"}]},
        "b": {"hotspots": [{"id": "hatch", "bbox": [100, 100, 300, 300], "hidden": True}, BACK]},
    })
    tap(dev, "lever")
    tap(dev, "to_b")
    assert "hatch" in ids(dev)


# ------------------------------------------------------------------ state / state_after
def test_state_reported_and_changed_by_tap(tmp_path):
    dev = make(tmp_path, {"a": {"hotspots": [
        {"id": "drawer", "bbox": [100, 100, 300, 300], "kind": "container", "state": "closed", "state_after": "open"},
        {"id": "plant", "bbox": [400, 100, 600, 300]},
    ]}})
    assert spot(dev, "drawer")["state"] == "closed" and spot(dev, "plant")["state"] is None
    before = SimPerceiver().observe(dev.screenshot(), 0)
    tap(dev, "drawer")
    after = SimPerceiver().observe(dev.screenshot(), 1)
    assert after.hotspots[0].state == "open"
    from tricky_doors.contracts.actions import Action, ActionKind
    from tricky_doors.execution.verifier import build_feedback

    fb = build_feedback(1, Action(kind=ActionKind.TAP, target="drawer"), before, after)
    assert fb.changed


def test_state_unchanged_while_locked(tmp_path):
    dev = make(tmp_path, {"a": {"hotspots": [
        {"id": "door", "bbox": [100, 100, 300, 300], "requires": "key", "state": "locked", "state_after": "open"},
    ]}})
    tap(dev, "door")
    assert spot(dev, "door")["state"] == "locked"


# ------------------------------------------------------------------ shows_text
def test_shows_text_persists_per_scene(tmp_path):
    dev = make(tmp_path, {
        "a": {"hotspots": [{"id": "note", "bbox": [100, 100, 300, 300], "shows_text": "code 42"},
                           {"id": "to_b", "bbox": [400, 100, 600, 300], "goto": "b"}]},
        "b": {"hotspots": [BACK]},
    })
    assert dev.screenshot()["texts"] == []
    tap(dev, "note")
    tap(dev, "note")                                   # no duplicates
    assert dev.screenshot()["texts"] == ["code 42"]
    tap(dev, "to_b")
    assert dev.screenshot()["texts"] == []             # scene-local
    tap(dev, "back")
    obs = SimPerceiver().observe(dev.screenshot(), 3)
    assert obs.texts == ["code 42"]


# ------------------------------------------------------------------ keypad
KEYPAD_SCENES = {
    "a": {
        "keypad": {"code": "1984", "bbox": [240, 400, 840, 1200],
                   "on_success": {"unlock": "b/door", "gives": "token", "reveals": ["prize"]}},
        "hotspots": [{"id": "prize", "bbox": [100, 1300, 300, 1450], "hidden": True},
                     {"id": "to_b", "bbox": [700, 1300, 1000, 1450], "goto": "b"}],
    },
    "b": {"hotspots": [{"id": "door", "bbox": [100, 100, 300, 300], "locked": True,
                        "state": "locked", "state_after": "open", "goto": "exit"}, BACK]},
}


def test_keypad_generates_digit_hotspots(tmp_path):
    dev = make(tmp_path, KEYPAD_SCENES)
    digits = [h for h in dev.screenshot()["hotspots"] if h["id"].startswith("d")]
    assert sorted(h["id"] for h in digits) == [f"d{i}" for i in range(10)]
    assert all(h["kind"] == "button" for h in digits)
    boxes = [h["bbox"] for h in digits]
    for i, a in enumerate(boxes):                      # no two digit boxes overlap
        for b in boxes[i + 1:]:
            assert a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]


def test_keypad_wrong_code_does_nothing_and_locked_door_stays_shut(tmp_path):
    dev = make(tmp_path, KEYPAD_SCENES)
    for d in "1985":
        tap(dev, f"d{d}")
    assert dev.inventory == [] and "prize" not in ids(dev)
    tap(dev, "to_b")
    tap(dev, "door")
    assert dev.scene == "b" and spot(dev, "door")["state"] == "locked"


def test_keypad_success_runs_on_success_once(tmp_path):
    dev = make(tmp_path, KEYPAD_SCENES)
    for d in "771984":                                 # only the last len(code) digits count
        tap(dev, f"d{d}")
    assert dev.inventory == ["token"] and "prize" in ids(dev)
    for d in "1984":
        tap(dev, f"d{d}")
    assert dev.inventory == ["token"]                  # once
    tap(dev, "to_b")
    assert spot(dev, "door")["state"] == "open"        # unlock applies state_after
    tap(dev, "door")
    assert dev.is_done()


def test_keypad_on_success_goto(tmp_path):
    dev = make(tmp_path, {"a": {"keypad": {"code": "07", "bbox": [240, 400, 840, 1200], "on_success": {"goto": "exit"}},
                                "hotspots": []}})
    tap(dev, "d0")
    tap(dev, "d7")
    assert dev.is_done()


def test_keypad_accepts_explicit_digit_hotspots(tmp_path):
    digits = [{"id": f"d{i}", "bbox": [10 + 100 * i, 100, 90 + 100 * i, 200]} for i in range(10)]
    dev = make(tmp_path, {"a": {"keypad": {"code": "3", "on_success": {"gives": "x"}}, "hotspots": digits}})
    tap(dev, "d3")
    assert dev.inventory == ["x"]


# ------------------------------------------------------------------ queens
QUEENS = {
    "a": {"puzzle": {"kind": "queens", "n": 4, "board_bbox": [140, 300, 940, 1100],
                     "on_success": {"reveals": ["compartment"]}},
          "hotspots": [{"id": "compartment", "bbox": [140, 1200, 940, 1400], "hidden": True, "gives": "key"}, BACK]},
}


def test_queens_state_matches_solver_format(tmp_path):
    dev = make(tmp_path, QUEENS)
    frame = dev.screenshot()
    state = frame["puzzle_state"]
    assert frame["puzzle_kind"] == "queens" and state["n"] == 4 and state["queens"] == []
    assert set(state["cell_xy"]) == {f"{r},{c}" for r in range(4) for c in range(4)}
    assert state["cell_xy"]["0,0"] == [240, 400] and state["cell_xy"]["3,3"] == [840, 1000]
    obs = SimPerceiver().observe(frame, 0)
    assert obs.puzzle_state == state and validate(obs, frame_size(frame)) == []


def test_queens_tap_toggles_and_solution_runs_on_success(tmp_path):
    dev = make(tmp_path, QUEENS)
    xy = dev.screenshot()["puzzle_state"]["cell_xy"]
    dev.tap(*xy["0,0"])
    assert dev.screenshot()["puzzle_state"]["queens"] == ["0,0"]
    dev.tap(*xy["0,0"])
    assert dev.screenshot()["puzzle_state"]["queens"] == []
    for cell in solve_queens(dev.screenshot()["puzzle_state"]):
        dev.tap(*xy[cell])
    frame = dev.screenshot()
    assert frame["puzzle_kind"] is None and frame["puzzle_state"] is None
    assert "compartment" in ids(dev)


def test_queens_invalid_full_board_does_not_solve(tmp_path):
    dev = make(tmp_path, QUEENS)
    xy = dev.screenshot()["puzzle_state"]["cell_xy"]
    for cell in ("0,0", "1,1", "2,2", "3,3"):
        dev.tap(*xy[cell])
    assert dev.screenshot()["puzzle_kind"] == "queens"


def test_hotspots_outside_board_still_work_in_puzzle_scene(tmp_path):
    puzzle_scene = {**QUEENS["a"], "hotspots": [QUEENS["a"]["hotspots"][0], {**BACK, "goto": "b"}]}
    dev = make(tmp_path, {"a": puzzle_scene, "b": {"hotspots": [{"id": "to_a", "bbox": [100, 100, 300, 300], "goto": "a"}]}})
    tap(dev, "back")
    assert dev.scene == "b" and dev.screenshot()["puzzle_kind"] is None


def test_tap_goes_to_topmost_overlapping_hotspot(tmp_path):
    dev = make(tmp_path, {"a": {"hotspots": [
        {"id": "drawer", "bbox": [100, 100, 900, 900], "reveals": ["coin"]},
        {"id": "coin", "bbox": [400, 400, 600, 600], "hidden": True, "gives": "coin"},
    ]}})
    dev.tap(500, 500)                                  # coin still hidden: the drawer gets the tap
    assert dev.inventory == [] and "coin" in ids(dev)
    dev.tap(500, 500)
    assert dev.inventory == ["coin"]


# ------------------------------------------------------------------ sliding
SLIDING = {
    "a": {"puzzle": {"kind": "sliding", "board": [4, 1, 3, 7, 2, 6, 0, 5, 8], "board_bbox": [190, 400, 890, 1100],
                     "on_success": {"gives": "key"}},
          "hotspots": [BACK]},
}


def test_sliding_state_matches_solver_format(tmp_path):
    dev = make(tmp_path, SLIDING)
    frame = dev.screenshot()
    state = frame["puzzle_state"]
    assert frame["puzzle_kind"] == "sliding" and state["board"] == [4, 1, 3, 7, 2, 6, 0, 5, 8]
    assert set(state["cell_xy"]) == {str(i) for i in range(9)}
    assert validate(SimPerceiver().observe(frame, 0), frame_size(frame)) == []


def test_sliding_only_adjacent_tiles_move(tmp_path):
    dev = make(tmp_path, SLIDING)
    xy = dev.screenshot()["puzzle_state"]["cell_xy"]
    dev.tap(*xy["0"])                                  # not adjacent to the blank (index 6)
    assert dev.screenshot()["puzzle_state"]["board"] == [4, 1, 3, 7, 2, 6, 0, 5, 8]
    dev.tap(*xy["7"])
    assert dev.screenshot()["puzzle_state"]["board"] == [4, 1, 3, 7, 2, 6, 5, 0, 8]


def test_sliding_solver_moves_solve_and_give_item(tmp_path):
    dev = make(tmp_path, SLIDING)
    state = dev.screenshot()["puzzle_state"]
    for cell in solve_sliding(state):
        dev.tap(*state["cell_xy"][cell])
    assert dev.inventory == ["key"] and dev.screenshot()["puzzle_kind"] is None


# ------------------------------------------------------------------ validation
@pytest.mark.parametrize(
    ("scenes", "message"),
    [
        ({"a": {"hotspots": [{"id": "x", "bbox": [0, 0, 1081, 10]}]}}, "bbox"),
        ({"a": {"hotspots": [{"id": "x", "bbox": [0, 1650, 100, 1750]}]}}, "inventory strip"),
        ({"a": {"hotspots": [{"id": "x", "bbox": [0, 0, 10, 10], "reveals": ["nope"]}]}}, "unknown hotspot ref"),
        ({"a": {"hotspots": [{"id": "x", "bbox": [0, 0, 10, 10], "goto": "nowhere"}]}}, "goto unknown scene"),
        ({"a": {"hotspots": [{"id": "x", "bbox": [0, 0, 10, 10], "hiden": True}]}}, "unknown fields"),
        ({"a": {"keypad": {"code": 1984, "bbox": [240, 400, 840, 1200]}, "hotspots": []}}, "quoted string"),
        ({"a": {"keypad": {"code": "1"}, "hotspots": []}}, "needs a bbox"),
        ({"a": {"keypad": {"code": "1", "bbox": [240, 400, 840, 1200], "on_success": {"unlock": "a/zz"}},
                "hotspots": []}}, "unknown hotspot ref"),
        ({"a": {"keypad": {"code": "1", "bbox": [240, 400, 840, 1200], "on_success": {"open": "x"}},
                "hotspots": []}}, "unknown on_success fields"),
        ({"a": {"puzzle": {"kind": "queens", "n": 3, "board_bbox": [0, 0, 300, 300]}}}, "n must be"),
        ({"a": {"puzzle": {"kind": "queens", "n": 4, "board_bbox": [0, 0, 300, 300], "queens": ["0,1"]}}},
         "start empty"),
        ({"a": {"puzzle": {"kind": "sudoku", "board_bbox": [0, 0, 300, 300]}}}, "puzzle kind"),
        ({"a": {"puzzle": {"kind": "sliding", "board": [1, 2, 3, 4, 5, 6, 8, 7, 0], "board_bbox": [0, 0, 300, 300]}}},
         "cannot reach"),
        ({"a": {"puzzle": {"kind": "sliding", "board": [1, 2, 3, 4, 5, 6, 7, 8, 0], "board_bbox": [0, 0, 300, 300]}}},
         "already solved"),
        ({"a": {"puzzle": {"kind": "queens", "n": 4, "board_bbox": [0, 0, 300, 300]},
                "hotspots": [{"id": "x", "bbox": [100, 100, 400, 400]}]}}, "overlaps"),
    ],
)
def test_invalid_scenarios_are_rejected(tmp_path, scenes, message):
    with pytest.raises(ScenarioError, match=message):
        make(tmp_path, scenes)


def test_start_override(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump({"start": "a", "goal_scene": "exit", "scenes": {**QUEENS, "z": {"hotspots": []}}}))
    assert SimDevice(path=str(p), start="z").scene == "z"


# ------------------------------------------------------------------ shipped scenarios
@pytest.mark.parametrize("name", scenario_names())
def test_every_scenario_frame_passes_validator(name):
    dev = SimDevice(name)
    frame = dev.screenshot()
    assert frame_size(frame) == dev.size() == tuple(dev.spec.get("screen", {}).get("size", (1080, 1920)))
    for scene in dev.scenes:                           # every scene, with every hidden spot revealed
        dev.scene = scene
        dev.revealed = {f"{scene}/{h['id']}" for h in dev.scenes[scene]["hotspots"]}
        frame = dev.screenshot()
        assert validate(SimPerceiver().observe(frame, 0), frame_size(frame)) == [], scene


def test_clue_code_scenario_solvable_by_reading_the_note():
    dev = SimDevice("clue_code")
    tap(dev, "to_study")
    tap(dev, "note")
    code = dev.screenshot()["texts"][0].split()[-1]
    tap(dev, "back")
    tap(dev, "to_kitchen")
    for d in code:
        tap(dev, f"d{d}")
    tap(dev, "back")
    tap(dev, "exit_door")
    assert dev.is_done()


def test_zoom_reveal_scenario_solvable_by_hand():
    dev = SimDevice("zoom_reveal")
    tap(dev, "desk")
    tap(dev, "drawer")
    tap(dev, "key_in_drawer")
    tap(dev, "back")
    use(dev, "key", "door")
    assert dev.is_done()


def test_bench_runs_and_formats(cfg_path, tmp_path):
    r = run_scenario(cfg_path("default"), "two_rooms", tmp_path)
    assert r.solved and (tmp_path / "two_rooms.jsonl").exists()
    table = format_table([("two_rooms", r)])
    assert "| two_rooms" in table and "skill_counts" in table


# ------------------------------------------------------------------ screen, inventory strip, opaque puzzle
WIDE = {"size": [2340, 1080], "inventory": {"bbox": [652, 900, 1686, 1080], "first_xy": [760, 992], "step": 137}}


def make_screen(tmp_path: Path, scenes: dict, screen: dict | None) -> SimDevice:
    p = tmp_path / "scenario.yaml"
    spec = {"start": "a", "goal_scene": "exit", "scenes": scenes, **({"screen": screen} if screen else {})}
    p.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return SimDevice(path=str(p))


def test_default_screen_is_portrait_with_bottom_strip():
    dev = SimDevice("two_rooms")
    assert dev.size() == frame_size(dev.screenshot()) == (1080, 1920)


def test_screen_size_and_inventory_strip_from_yaml(tmp_path):
    scenes = {"a": {"hotspots": [
        {"id": "box", "bbox": [100, 100, 300, 300], "gives": "key"},
        {"id": "menu", "bbox": [170, 946, 290, 1064], "kind": "ui", "goto": "exit"},     # bottom row, beside the strip
        {"id": "door", "bbox": [1600, 150, 1950, 850], "requires": "key", "goto": "exit"},
    ]}}
    dev = make_screen(tmp_path, scenes, WIDE)
    frame = dev.screenshot()
    assert dev.size() == frame_size(frame) == (2340, 1080)
    tap(dev, "box")
    assert dev.screenshot()["inventory"] == [{"id": "key", "xy": (760, 992)}]
    use(dev, "key", "door")
    assert dev.is_done()


def test_custom_strip_slots_follow_step(tmp_path):
    dev = make_screen(tmp_path, {"a": {"hotspots": [
        {"id": f"b{i}", "bbox": [100 + 200 * i, 100, 250 + 200 * i, 250], "gives": f"item{i}"} for i in range(3)
    ]}}, WIDE)
    for i in range(3):
        tap(dev, f"b{i}")
    assert [i["xy"] for i in dev.screenshot()["inventory"]] == [(760, 992), (897, 992), (1034, 992)]
    dev.tap(897 + 60, 992)                           # nearest slot wins
    assert dev.selected == "item1"


def test_bottom_row_tap_outside_wide_strip_reaches_hotspot(tmp_path):
    dev = make_screen(tmp_path, {"a": {"hotspots": [
        {"id": "menu", "bbox": [170, 946, 290, 1064], "kind": "ui", "goto": "m"}]}, "m": {"hotspots": []}}, WIDE)
    tap(dev, "menu")
    assert dev.scene == "m"


def test_hotspot_may_reach_into_strip_but_not_its_centre(tmp_path):
    room = {"id": "room", "bbox": [0, 0, 2339, 1079]}
    assert make_screen(tmp_path, {"a": {"hotspots": [room]}}, WIDE)
    with pytest.raises(ScenarioError, match="inventory strip"):
        make_screen(tmp_path, {"a": {"hotspots": [{"id": "x", "bbox": [1000, 950, 1100, 1050]}]}}, WIDE)
    with pytest.raises(ScenarioError, match="inventory strip"):    # boards stay fully clear of the strip
        make_screen(tmp_path, {"a": {"puzzle": {"kind": "x", "opaque": True, "board_bbox": [700, 600, 1500, 950]}}},
                    WIDE)


@pytest.mark.parametrize(("screen", "message"), [
    ({"size": [0, 10]}, "size"),
    ({"size": [2340, 1080], "inventory": {"bbox": [0, 1700, 1080, 1920]}}, "inside the 2340x1080 screen"),
    ({"inventory": {"first_xy": [5, 5]}}, "first_xy"),
    ({"inventory": {"step": 0}}, "step"),
    ({"inventory": {"slots": 3}}, "unknown fields"),
    ({"dpi": 300}, "unknown fields"),
])
def test_invalid_screen_is_rejected(tmp_path, screen, message):
    with pytest.raises(ScenarioError, match=message):
        make_screen(tmp_path, {"a": {"hotspots": []}}, screen)


OPAQUE = {"a": {
    "puzzle": {"kind": "sliding_block", "opaque": True, "board_bbox": [100, 100, 700, 700]},
    "hotspots": [{"id": "decoy", "bbox": [200, 200, 300, 300], "goto": "exit"}, BACK],
}}


def test_opaque_puzzle_reports_kind_without_state_and_ignores_board_taps(tmp_path):
    dev = make(tmp_path, OPAQUE)
    frame = dev.screenshot()
    assert frame["puzzle_kind"] == "sliding_block" and frame["puzzle_state"] is None
    obs = SimPerceiver().observe(frame, 0)
    assert obs.puzzle_kind == "sliding_block" and obs.puzzle_state is None
    tap(dev, "decoy")                                  # on the board: the board takes the tap, nothing happens
    assert dev.scene == "a" and dev.tap_log[-1][3] == "board"
    tap(dev, "back")
    assert dev.tap_log[-1][3] == "back"


@pytest.mark.parametrize(("puzzle", "message"), [
    ({"kind": "sliding_block", "board_bbox": [100, 100, 700, 700]}, "or set opaque"),
    ({"kind": "", "opaque": True, "board_bbox": [100, 100, 700, 700]}, "needs a kind"),
    ({"kind": "x", "opaque": "yes", "board_bbox": [100, 100, 700, 700]}, "opaque must be"),
    ({"kind": "x", "opaque": True, "board_bbox": [100, 100, 700, 700], "cells": 4}, "unknown puzzle fields"),
])
def test_invalid_opaque_puzzle_is_rejected(tmp_path, puzzle, message):
    with pytest.raises(ScenarioError, match=message):
        make(tmp_path, {"a": {"puzzle": puzzle}})


def test_tap_log_names_what_was_hit(tmp_path):
    dev = make(tmp_path, {"a": {"hotspots": [
        {"id": "room", "bbox": [0, 0, 1000, 1600]}, {"id": "box", "bbox": [100, 100, 300, 300], "gives": "key"}]}})
    tap(dev, "box")                                    # drawn on top of the room
    dev.tap(900, 1500)
    dev.tap(1070, 100)
    dev.tap(60, 1750)
    assert [t[3] for t in dev.tap_log] == ["box", "room", None, "inventory"]
    assert dev.tap_log[0][:3] == ("a", 200, 200)


def test_id_noise_keeps_boxes_on_a_custom_screen(tmp_path):
    dev = make_screen(tmp_path, {"a": {"hotspots": [{"id": "room", "bbox": [0, 0, 2339, 1079]}]}}, WIDE)
    for seed in range(20):
        (h,) = SimPerceiver(id_noise=1.0, noise_seed=seed).observe(dev.screenshot(), 0).hotspots
        assert 0 <= h.bbox[0] and 0 <= h.bbox[1] and h.bbox[2] < 2340 and h.bbox[3] < 1080
