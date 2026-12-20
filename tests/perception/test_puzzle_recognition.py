"""Puzzle recognition and publication without running either vision model."""
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from PIL import Image, ImageOps

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.core.config import RouterCfg
from tricky_doors.core.plugins import load_components
from tricky_doors.execution.solve_skill import SolvePuzzleSkill
from tricky_doors.execution.verifier import build_feedback
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.frontier import frontier_scenes
from tricky_doors.exploration.scoring import candidates, explore_options, tap_candidates, untried
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.perception.model_observe import ModelPerceiver
from tricky_doors.perception.puzzle_inspection import sliding_block_phrases
from tricky_doors.perception.puzzle_recognition import recognize_puzzle
from tricky_doors.perception.remote import PerceptionService, RemotePerceiver
from tricky_doors.perception.scene_analysis import SceneAnalysis
from tricky_doors.strategy.enter_code_skill import EnterCodeSkill
from tricky_doors.strategy.leave_puzzle_skill import LeavePuzzleSkill
from tricky_doors.strategy.router import NoEligibleSkill, RuleRouter

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / "Tricky-Doors-Dataset/live-runs"
PHONE_ARCHIVE = DATA / "eval_phone_b1-20261216-154459.zip"
PHONE_RUN = "eval_phone_b1-20261216-155853"
FIXTURES = ROOT / "fixtures/screenshots/world01"
GOAL = Goal(kind=GoalKind.SOLVE)


def phone_frame(index):
    if not PHONE_ARCHIVE.is_file():
        pytest.skip("The December 16 phone recording is an external dataset")
    with ZipFile(PHONE_ARCHIVE) as archive:
        return archive.read(f"{PHONE_RUN}/frames/obs_{index:04d}.png")


@pytest.mark.parametrize("phrase", [
    "Sliding-block puzzle", "sliding blocks", "block escape puzzle", "unblock puzzle",
    "movable rectangular blocks", "Rush Hour-style puzzle",
])
def test_sliding_block_semantics_require_active_board_context(phrase):
    assert sliding_block_phrases([phrase]) == (phrase,)
    image = Image.new("RGB", (640, 288), "steelblue")
    records = {"view_type": "close_up", "foreground_objects": [phrase]}
    assert recognize_puzzle(image, records).kind is None
    records.update(view_type="puzzle", foreground_objects=[phrase, "Track grid", "Movable rectangular blocks",
                                                           "Target block beside an exit slot"])
    assert recognize_puzzle(image, records).kind == "sliding_block"


@pytest.mark.parametrize("index", [8, 9, 10, 13, 17])
def test_real_block_board_is_recognized_from_pixels_even_without_color(index):
    with Image.open(BytesIO(phone_frame(index))) as source:
        gray = ImageOps.grayscale(source)
        frames = [source.copy(), gray, ImageOps.expand(source, border=(30, 0, 30, 0)),
                  ImageOps.mirror(source.resize((1560, 720)))]
    for image in frames:
        result = recognize_puzzle(image, {})
        assert result.kind == "sliding_block" and result.reason == "board_geometry"
        assert result.visual.blocks >= 4 and result.visual.orientations == 2


@pytest.mark.parametrize("name", [
    "living_room/aquarium/key_in_inventory", "kitchen/microwave_dial_clue/four_dial_diagram",
    "kitchen/overview/fridge_closed",
])
def test_ordinary_fixtures_are_not_block_boards(name):
    with Image.open(FIXTURES / f"{name}.jpg") as image:
        assert recognize_puzzle(image, {}).kind is None


@pytest.mark.parametrize("remote", [False, True])
def test_recognition_through_local_and_remote_model_adapters(monkeypatch, remote):
    board = phone_frame(9)
    room = phone_frame(6)
    calls = []
    perceiver = ModelPerceiver(prediction_reuse="near", inference_mode="hybrid",
                               direct_grounding=True, collectible_recovery={"enabled": True})

    def analyze(image):
        calls.append(image.size)
        # Deliberately omit puzzle cues and give the wrong view type.
        return SceneAnalysis(view_type="room", scene_description="An object on screen")

    monkeypatch.setattr(perceiver.pipeline.analyzer, "analyze", analyze)
    monkeypatch.setattr(perceiver.pipeline.grounder, "ground", lambda image, prompts, **kwargs: ())
    inspect_hud = perceiver.pipeline._inspect_hud
    strip_hidden = True

    def inspect_inventory(image):
        ui, inventory, visibility, masks = inspect_hud(image)
        if strip_hidden:
            return ui, [], {**visibility, "inventory_strip": False}, masks
        return ui, inventory, visibility, masks

    monkeypatch.setattr(perceiver.pipeline, "_inspect_hud", inspect_inventory)
    if remote:
        service = PerceptionService(lambda: perceiver, "test")
        client = RemotePerceiver(token="test", reset_on_start=False)

        def request(method, path, body):
            return json.loads(json.dumps(service.observe(body, int(path.split("=")[1]))))

        monkeypatch.setattr(client, "_request", request)
    else:
        client = perceiver

    first = client.observe(board, 0)
    assert first.puzzle_kind == "sliding_block" and first.puzzle_state is None
    assert not first.inventory_known and first.inventory == []
    assert client.last_inference["puzzle"]["confidence"] == "high"
    assert client.last_inference["puzzle"]["extraction_reason"] == "no_compatible_extractor"
    assert client.observe(board, 1) == first.model_copy(update={"step": 1})
    assert client.last_prediction_reuse["reason"] == "exact_frame" and len(calls) == 1
    with Image.open(BytesIO(board)) as input_image:
        image = input_image.convert("RGB")
    r, g, b = image.getpixel((500, 100))
    image.putpixel((500, 100), (r - 1 if r else 1, g, b))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    assert client.observe(buffer.getvalue(), 2).puzzle_kind == "sliding_block"
    assert client.last_prediction_reuse["reason"] == "exact_required" and len(calls) == 2
    strip_hidden = False
    assert client.observe(room, 3).puzzle_kind is None


def test_hidden_inventory_keeps_last_confirmation_and_never_fabricates_item_feedback():
    item = InventoryItem(id="key", xy=(10, 10))
    before = Observation(step=0, scene_id="room", inventory=[item])
    hidden = Observation(step=1, scene_id="board", puzzle_kind="sliding_block", inventory_known=False)
    restored = before.model_copy(update={"step": 2})
    world = WorldModel()
    world.update(before)
    open_board = build_feedback(1, Action(kind=ActionKind.TAP, target="entrance"), before, hidden)
    world.update(hidden, open_board)
    assert world.inventory == ["key"] and not world.state.inventory_known and not open_board.lost_items
    leave = build_feedback(2, Action(kind=ActionKind.BACK), hidden, restored)
    world.update(restored, leave)
    assert world.inventory == ["key"] and world.state.inventory_known and not leave.gained_items
    assert world.state.puzzle_outcomes == []
    assert Observation.model_validate({"step": 0, "scene_id": "older"}).inventory_known
    assert not Observation.model_validate_json(hidden.model_dump_json()).inventory_known
    changed = hidden.model_copy(update={"step": 2, "scene_id": "room", "inventory_known": True,
                                        "inventory": [InventoryItem(id="coin", xy=(15, 15))]})
    redisplay = build_feedback(2, Action(kind=ActionKind.BACK), hidden, changed)
    assert not redisplay.gained_items and not redisplay.lost_items
    world.update(changed, redisplay)
    assert world.inventory == ["coin"] and world.state.inventory_known
    visible_change = build_feedback(3, Action(kind=ActionKind.TAP, target="container"), changed, restored)
    assert visible_change.gained_items == ["key"] and visible_change.lost_items == ["coin"]
    with pytest.raises(ValueError, match="unknown inventory"):
        Observation(step=0, scene_id="board", inventory_known=False, inventory=[item])


# sliding_block takes no items (puzzle_no_item_kinds, #127): after a new item it is not entered again.
# A kind outside that list that is still unsolvable (no solver) keeps the re-entry when the context changes.
@pytest.mark.parametrize(("kind", "reentered"), [("sliding_block", False), ("rotary_dial", True)])
def test_unsupported_puzzle_exit_and_reentry_use_existing_back_and_context(kind, reentered):
    load_components()
    world = WorldModel()
    entrance = Hotspot(id="entrance", bbox=(30, 30, 90, 90), label="chest")
    replacement = entrance.model_copy(update={"id": "entrance_reidentified"})
    back = Hotspot(id="back", bbox=(620, 260, 639, 279), kind="ui", label="back")
    board = Observation(step=1, scene_id="board", puzzle_kind=kind, hotspots=[back])
    before = Observation(step=0, scene_id="room", hotspots=[entrance])
    world.update(before)
    world.update(board, build_feedback(1, Action(kind=ActionKind.TAP, target=entrance.id), before, board))
    leave = LeavePuzzleSkill()
    solver = SolvePuzzleSkill()
    assert leave.can_run(world, GOAL) and not solver.can_run(world, GOAL)
    first, = leave.propose(world, GOAL).actions
    assert first.target == "back"
    world.update(board, build_feedback(2, first, board, board))
    fallback, = leave.propose(world, GOAL).actions
    assert fallback.kind == ActionKind.BACK
    after = Observation(step=3, scene_id="room", hotspots=[replacement])
    world.update(after, build_feedback(3, fallback, board, after))
    assert "board" not in frontier_scenes(world)
    assert not tap_candidates(world, "room", explore_options())
    assert candidates(world, "room", explore_options()) == [replacement]
    world.update(after.model_copy(update={"inventory": [InventoryItem(id="key", xy=(10, 10))]}))
    assert untried(world, "room", explore_options()) == ([replacement] if reentered else [])


@pytest.mark.parametrize("error", [None, "device rejected BACK"])
def test_exit_attempts_are_bounded_across_noisy_scene_ids(error):
    world = WorldModel()
    leave, explore = LeavePuzzleSkill(), ExploreSkill()
    router = RuleRouter({"leave_puzzle": leave, "explore": explore},
                        RouterCfg(skill_priority=["leave_puzzle", "explore"]))
    back = Hotspot(id="back", bbox=(620, 260, 639, 279), kind="ui")
    before = Observation(step=0, scene_id="board", puzzle_kind="sliding_block", hotspots=[back])
    world.update(before)
    tap, = leave.propose(world, GOAL).actions
    rerender = before.model_copy(update={"step": 1, "scene_id": "same_board_rerendered"})
    world.update(rerender, build_feedback(1, tap, before, rerender))
    assert world.transition(before.scene_id, back.id) is None
    key, = explore.propose(world, GOAL).actions
    assert key.kind == ActionKind.BACK
    failure = Feedback(step=2, action=key, scene_before=rerender.scene_id,
                       scene_after=rerender.scene_id, changed=False, error=error)
    world.update(rerender, failure)
    with pytest.raises(NoEligibleSkill):
        router.select(world, GOAL, None)
    world.update(Observation(step=3, scene_id="room"))
    world.update(before.model_copy(update={"step": 4}))
    assert leave.propose(world, GOAL).actions == [tap]


def test_unsupported_family_cannot_dispatch_with_coordinate_like_state():
    world = WorldModel()
    world.update(Observation(step=0, scene_id="board", puzzle_kind="sliding_block",
                             puzzle_state={"cell_xy": {"0": [12, 30]}}))
    skill = SolvePuzzleSkill()
    assert not skill.can_run(world, GOAL)
    assert [action.kind for action in skill.propose(world, GOAL).actions] == [ActionKind.WAIT]


def test_keypad_with_known_code_is_compatible_and_unready_board_can_leave():
    load_components()
    leave = LeavePuzzleSkill()
    enter = EnterCodeSkill()
    explore = ExploreSkill()
    router = RuleRouter({"leave_puzzle": leave, "enter_code": enter, "explore": explore},
                        RouterCfg(skill_priority=["leave_puzzle", "enter_code", "explore"]))
    world = WorldModel()
    buttons = [Hotspot(id=f"k{i}", label=str(i), bbox=(i * 20, 10, i * 20 + 10, 20)) for i in range(1, 10)]
    keypad = Observation(step=0, scene_id="keypad", puzzle_kind="keypad", hotspots=buttons)
    world.update(keypad)
    assert router.select(world, GOAL, None).skill is leave
    world.update(keypad.model_copy(update={"step": 1, "texts": ["Code 123"]}))
    assert router.select(world, GOAL, None).skill is enter


@pytest.mark.parametrize("action", [Action(kind=ActionKind.BACK), Action(kind=ActionKind.TAP, target="back")])
def test_intentional_same_scene_exit_does_not_record_puzzle_completion(action):
    world = WorldModel()
    back = Hotspot(id="back", bbox=(620, 260, 639, 279), kind="ui", label="back")
    puzzle = Observation(step=0, scene_id="overlay", puzzle_kind="sliding_block", hotspots=[back])
    plain = Observation(step=1, scene_id="overlay")
    world.update(puzzle)
    world.update(plain, build_feedback(1, action, puzzle, plain))
    world.update(plain.model_copy(update={"step": 2}))
    assert world.state.open_puzzle is None and world.state.solved_puzzles == []
