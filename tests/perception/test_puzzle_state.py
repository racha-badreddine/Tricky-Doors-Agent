import json
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from tricky_doors.contracts.actions import ActionKind
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Observation
from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.core.plugins import load_components
from tricky_doors.execution.solve_skill import SolvePuzzleSkill
from tricky_doors.memory.world_model import WorldModel

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from tricky_doors.perception.puzzle_state import (  # noqa: E402
    PuzzleEvidence,
    extract_puzzle,
    validate_solver_state,
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
SCREENSHOTS = FIXTURES / "screenshots/world01"
SLIDING_REGION = (400, 100, 700, 400)


def checkerboard(n, *, marker=False):
    pixels = np.full((480, 820, 3), 30, dtype=np.uint8)
    for r in range(n):
        for c in range(n):
            pixels[55 + r * 44:55 + (r + 1) * 44, 150 + c * 44:150 + (c + 1) * 44] = (
                (220, 204, 165) if (r + c) % 2 else (65, 71, 77)
            )
    if marker:
        cv2.circle(pixels, (150 + 2 * 44 + 22, 55 + 44 + 22), 13, (220, 25, 25), -1)
    return Image.fromarray(pixels)


def sliding_board(values, *, background=None):
    pixels = (np.asarray(background).copy() if background is not None else np.full((720, 1600, 3), 22, dtype=np.uint8))
    left, top, right, bottom = SLIDING_REGION
    pixels[top:bottom, left:right] = 22
    for i, value in enumerate(values):
        x, y = left + (i % 3) * 100 + 6, top + (i // 3) * 100 + 6
        pixels[y:y + 88, x:x + 88] = 94 if value == 0 else 218
        if value:
            font = cv2.FONT_HERSHEY_SIMPLEX
            (w, h), _ = cv2.getTextSize(str(value), font, 1.8, 3)
            cv2.putText(pixels, str(value), (x + (88 - w) // 2, y + (88 + h) // 2),
                        font, 1.8, (20, 20, 20), 3, cv2.LINE_8)
    return Image.fromarray(pixels)


@pytest.mark.parametrize("n", [4, 8])
def test_empty_classic_checkerboard_emits_solver_keys_and_original_pixels(n):
    image = checkerboard(n)
    result = extract_puzzle(image, PuzzleEvidence("queens", (120, 40, 550, 430)))
    assert result.status == "ready"
    assert result.layout.rows == result.layout.columns == result.state["n"] == n
    assert len(result.layout.cells) == n * n and all(len(cell.corners) == 4 for cell in result.layout.cells)
    assert result.colors[:4] == ("dark", "light", "dark", "light")
    assert result.state["cell_xy"]["0,0"] == pytest.approx([172, 77], abs=2)
    assert result.state["cell_xy"][f"{n - 1},{n - 1}"] == pytest.approx([172 + (n - 1) * 44, 77 + (n - 1) * 44], abs=2)
    assert validate_solver_state("queens", result.state, result.layout, ScreenGeometry(image.size)) is None


def test_queens_preserves_piece_evidence_without_arming_empty_board_solver():
    marked = extract_puzzle(checkerboard(4, marker=True), PuzzleEvidence("queens"))
    assert marked.status == "geometry_only" and marked.reason == "occupied_queens_layout"
    assert marked.state is None
    assert [(m.row, m.column, m.source) for m in marked.markers] == [(1, 2, "red_piece_pixels")]
    grounded = extract_puzzle(checkerboard(4), PuzzleEvidence("queens", queen_boxes=((212, 110, 220, 131),)))
    assert grounded.state is None and grounded.markers[0].source == "grounded_queen_box"
    unspecified_rules = extract_puzzle(checkerboard(4), PuzzleEvidence("chessboard"))
    assert unspecified_rules.reason == "queens_rules_not_established" and unspecified_rules.state is None
    assert extract_puzzle(checkerboard(6), PuzzleEvidence("queens")).state is None
    assert extract_puzzle(checkerboard(4), PuzzleEvidence("color_region_queens")).status == "unsupported"


@pytest.mark.parametrize(("board", "reason"), [
    ([1, 2, 3, 4, 5, 6, 7, 0, 0], "invalid_tile_permutation"),
    ([1, 2, 3, 4, 5, 6, 7, 8, 8], "invalid_tile_permutation"),
    ([2, 1, 3, 4, 5, 6, 7, 8, 0], "unsolvable_tile_parity"),
    ([1, 2, 3, 4, 5, 6, 7, None, 8], "ambiguous_tile_or_blank"),
    ([1, 2, 3, 4, 5, 6, 7, 0], "tile_grid_not_resolved"),
])
def test_sliding_rejects_missing_ambiguous_or_invalid_tiles(board, reason):
    result = extract_puzzle(sliding_board(board), PuzzleEvidence("sliding", SLIDING_REGION))
    assert result.status == "incomplete" and result.reason == reason and result.state is None


def test_sliding_reads_tiles_and_blank_and_checks_coordinate_schema():
    board = [4, 1, 3, 7, 2, 6, 0, 5, 8]
    image = sliding_board(board)
    result = extract_puzzle(image, PuzzleEvidence("sliding", SLIDING_REGION))
    assert result.status == "ready" and result.state["board"] == board
    assert result.state["cell_xy"]["6"] == [450, 350]
    assert result.state["cell_xy"]["8"] == [650, 350]
    geom = ScreenGeometry(image.size)
    bad_coords = {**result.state["cell_xy"], "6": [image.width, 350]}
    assert validate_solver_state(
        "sliding", {**result.state, "cell_xy": bad_coords}, result.layout, geom,
    ) == "cell_outside_screenshot"
    assert extract_puzzle(image, PuzzleEvidence("sliding")).reason == "sliding_region_required"
    assert extract_puzzle(image, PuzzleEvidence("sliding", (-1, 0, 460, 300))).reason == "invalid_pixel_bounds"
    solved = extract_puzzle(sliding_board([1, 2, 3, 4, 5, 6, 7, 8, 0]), PuzzleEvidence("sliding", SLIDING_REGION))
    assert solved.status == "finished" and solved.reason == "already_solved"


@pytest.mark.parametrize(("name", "kind", "status", "cells", "reviewed"), [
    ("living_room/chessboard/active", "queens", "geometry_only", 64, 41),
    ("living_room/chessboard/board_with_side_compartment", "queens", "geometry_only", 64, 43),
    ("living_room/chessboard/instructions", "queens", "incomplete", 0, 0),
    ("kitchen/microwave_keypad/nine_button_panel", "keypad", "geometry_only", 9, 9),
    ("kitchen/under_sink/water_supply/pipes_and_valves", "pipe_network", "unsupported", 0, 27),
    ("living_room/colored_chip_board/active", "color_chip_placement", "unsupported", 0, 0),
    ("living_room/colored_chip_board/instructions", "color_chip_placement", "unsupported", 0, 0),
    ("kitchen/microwave_dial_clue/four_dial_diagram", "unknown", "unsupported", 0, 0),
])
def test_real_fixture_geometry_against_independent_annotations(name, kind, status, cells, reviewed):
    with Image.open(SCREENSHOTS / f"{name}.jpg") as image:
        result = extract_puzzle(image, PuzzleEvidence(kind))
    assert result.status == status and result.state is None
    actual = {(c.row, c.column): c.xy for c in result.layout.cells} if result.layout else {}
    assert len(actual) == cells
    # Annotations are scoring truth only. Extraction above sees the image and family cue.
    labels = json.loads((FIXTURES / "labels/world01" / f"{name}.json").read_text(encoding="utf-8"))
    gold = [row for row in labels["objects"] if "row" in row and "col" in row and row["visibility"] == "clear"]
    assert len(gold) == reviewed
    if actual:
        for row in gold:
            x, y = actual[row["row"], row["col"]]
            x1, y1, x2, y2 = row["bbox"]
            assert x1 <= x < x2 and y1 <= y < y2
    if name.endswith("chessboard/active"):
        assert {(m.row, m.column) for m in result.markers} == {(1, 6), (6, 4), (6, 6)}


def test_keypad_reuses_grounded_3x3_cells_without_setting_puzzle_state():
    boxes = tuple((20 + c * 60, 20 + r * 60, 60 + c * 60, 60 + r * 60) for r in range(3) for c in range(3))
    result = extract_puzzle(Image.new("RGB", (260, 240)), PuzzleEvidence("keypad", (10, 10, 190, 190), boxes))
    assert result.provenance == "grounded_3x3_cells" and result.state is None
    assert result.layout.cells[-1].xy == (160, 160)


def test_colored_region_rules_block_classic_queens_dispatch():
    from tricky_doors.perception.puzzle_inspection import inspect_solver_puzzle_type
    from tricky_doors.perception.scene_analysis import SceneAnalysis

    scene = SceneAnalysis(
        view_type="puzzle", scene_description="The board contains colored regions.", foreground_objects=["queens puzzle"],
    )
    assert inspect_solver_puzzle_type(scene)[0] == "color_region_queens"


@pytest.mark.parametrize("kind", ["queens", "sliding"])
def test_member_five_skill_consumes_state_from_synthetic_screenshot(kind):
    image = checkerboard(4) if kind == "queens" else sliding_board([1, 2, 3, 4, 5, 6, 7, 0, 8])
    result = extract_puzzle(image, PuzzleEvidence(kind, SLIDING_REGION if kind == "sliding" else None))
    assert result.status == "ready"
    load_components()
    world = WorldModel()
    world.update(observation=Observation(step=0, scene_id="puzzle", puzzle_kind=kind, puzzle_state=result.state))
    skill = SolvePuzzleSkill()
    goal = Goal(kind=GoalKind.SOLVE)
    assert skill.can_run(world, goal)
    actions = skill.propose(world, goal).actions
    assert len(actions) == (4 if kind == "queens" else 1)
    cell_points = {cell.xy for cell in result.layout.cells}
    assert all(action.kind == ActionKind.TAP and action.xy in cell_points for action in actions)
    if kind == "sliding":
        assert actions[0].xy == tuple(result.state["cell_xy"]["8"])
    else:
        positions = {cell.xy: (cell.row, cell.column) for cell in result.layout.cells}
        selected = [positions[action.xy] for action in actions]
        for i, (r, c) in enumerate(selected):
            assert all(r != other_r and c != other_c and abs(r - other_r) != abs(c - other_c)
                       for other_r, other_c in selected[:i])


def test_model_adapter_publishes_only_validated_solver_state_and_preserves_hotspots(monkeypatch):
    from tricky_doors.perception.model_backend import Detection
    from tricky_doors.perception.model_observe import ModelPerceiver
    from tricky_doors.perception.scene_analysis import SceneAnalysis

    perceiver = ModelPerceiver()
    scene = SceneAnalysis(
        view_type="puzzle", scene_description="A sliding tile puzzle", foreground_objects=["sliding tile puzzle", "door"],
        foreground_region=(248, 135, 440, 560),
        grid={"rows": 3, "columns": 3, "panel_label": "sliding tile puzzle", "cell_label": "tile"},
    )
    calls = []

    def ground(image, prompts):
        calls.append(prompts)
        return (Detection("door", (12, 12, 60, 60), 0.8, "door"),) if "door" in prompts else ()

    monkeypatch.setattr(perceiver.pipeline.analyzer, "analyze", lambda image: scene)
    monkeypatch.setattr(perceiver.pipeline.grounder, "ground", ground)
    board = [1, 2, 3, 4, 5, 6, 7, 0, 8]
    with Image.open(SCREENSHOTS / "kitchen/overview/fridge_closed.jpg") as source:
        image = sliding_board(board, background=source)
    observation = perceiver.observe(image, 0)
    assert observation.puzzle_kind == "sliding" and observation.puzzle_state["board"] == board
    assert observation.puzzle_state["cell_xy"]["8"] == [650, 350]
    assert any(hotspot.label == "door" for hotspot in observation.hotspots) and observation.inventory
    assert perceiver.last_puzzle_extraction.status == "ready"
    assert ("tile",) not in calls  # sliding tile grids must not enter legacy keypad grounding
    incomplete = perceiver.observe(sliding_board([1, 2, 3, 4, 5, 6, 6, 0, 8]), 1)
    assert incomplete.puzzle_kind == "sliding" and incomplete.puzzle_state is None
    assert perceiver.last_inference["puzzle"]["extraction_status"] == "incomplete"
    hidden = perceiver.observe(sliding_board(board), 1)
    assert hidden.puzzle_kind == "sliding" and hidden.puzzle_state["board"] == board
    assert not hidden.inventory_known and hidden.inventory == []
    assert perceiver.last_puzzle_extraction.status == "ready"

    scene = scene.model_copy(update={
        "scene_description": "A colored chip placement puzzle", "foreground_objects": ["colored chip board", "door"],
        "grid": None,
    })
    unsupported = perceiver.observe(image, 1)
    assert unsupported.scene_id == observation.scene_id and unsupported.inventory == observation.inventory
    assert unsupported.hotspots == observation.hotspots
    assert unsupported.puzzle_kind == "color_chip_placement" and unsupported.puzzle_state is None
    assert perceiver.last_puzzle_extraction.status == "unsupported"

    scene = scene.model_copy(update={"view_type": "room", "foreground_objects": ["door"]})
    ordinary = perceiver.observe(image, 2)
    assert ordinary.puzzle_kind is None and ordinary.puzzle_state is None
    assert perceiver.last_puzzle_extraction is None


def test_real_queens_remains_recognized_with_hidden_inventory(monkeypatch):
    from tricky_doors.perception.model_observe import ModelPerceiver
    from tricky_doors.perception.scene_analysis import SceneAnalysis

    perceiver = ModelPerceiver()
    scene = SceneAnalysis(
        view_type="puzzle", scene_description="A queens puzzle on a chessboard", foreground_objects=["chessboard"],
    )
    monkeypatch.setattr(perceiver.pipeline.analyzer, "analyze", lambda image: scene)
    monkeypatch.setattr(perceiver.pipeline.grounder, "ground", lambda image, prompts: ())
    observation = perceiver.observe(SCREENSHOTS / "living_room/chessboard/active.jpg", 0)
    assert observation.puzzle_kind == "queens" and observation.puzzle_state is None
    assert not observation.inventory_known and observation.inventory == []
    assert perceiver.last_identity_evidence.inventory.visibility == "unavailable"
    result = perceiver.last_puzzle_extraction
    assert result.status == "geometry_only" and result.reason == "occupied_queens_layout"
    assert len(result.layout.cells) == 64 and result.state is None


def test_prediction_reuse_reextracts_identical_puzzle_and_infers_after_tile_move(monkeypatch):
    from tricky_doors.perception import model_observe
    from tricky_doors.perception.model_backend import Detection
    from tricky_doors.perception.scene_analysis import SceneAnalysis

    perceiver = model_observe.ModelPerceiver(prediction_reuse="near")
    scene = SceneAnalysis(
        view_type="puzzle", scene_description="A sliding tile puzzle", foreground_objects=["door"],
        foreground_region=(248, 135, 440, 560),
    )
    monkeypatch.setattr(perceiver.pipeline.analyzer, "analyze", lambda image: scene)
    monkeypatch.setattr(perceiver.pipeline.grounder, "ground",
                        lambda image, prompts: (Detection("door", (12, 12, 60, 60), 0.8, "door"),))
    before = [1, 2, 3, 4, 5, 6, 7, 0, 8]
    after = [1, 2, 3, 4, 5, 6, 0, 7, 8]
    with Image.open(SCREENSHOTS / "kitchen/overview/fridge_closed.jpg") as source:
        first_frame = sliding_board(before, background=source)
        moved_frame = sliding_board(after, background=source)
        finished_frame = sliding_board([1, 2, 3, 4, 5, 6, 7, 8, 0], background=source)
    first = perceiver.observe(first_frame, 0)
    first_extraction = perceiver.last_puzzle_extraction
    with patch.object(model_observe, "extract_puzzle", wraps=model_observe.extract_puzzle) as extract:
        repeated = perceiver.observe(first_frame, 1)
    extract.assert_called_once()
    assert perceiver.last_puzzle_extraction is not first_extraction
    assert repeated == first.model_copy(update={"step": 1})
    assert perceiver.last_prediction_reuse["reason"] == "exact_frame"
    lightly_changed = first_frame.copy()
    x, y = (407, 107)
    red, green, blue = lightly_changed.getpixel((x, y))
    lightly_changed.putpixel((x, y), (red - 1, green, blue))
    perceiver.observe(lightly_changed, 2)
    assert perceiver.last_prediction_reuse["reason"] == "exact_required"
    moved = perceiver.observe(moved_frame, 3)
    assert moved.scene_id == first.scene_id
    assert first.puzzle_state["board"] == before and moved.puzzle_state["board"] == after
    assert perceiver.last_prediction_reuse["reason"] == "pixels_changed"
    finished = perceiver.observe(finished_frame, 4)
    assert finished.puzzle_kind is None and finished.puzzle_state is None
    assert perceiver.last_inference["puzzle"]["extraction_status"] == "finished"
