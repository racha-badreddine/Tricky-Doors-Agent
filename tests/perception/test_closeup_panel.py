"""December 20 emulator replays and synthetic panel geometry checks."""

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.closeup_panel import closeup_panel
from tricky_doors.perception.hotspot_history import HotspotContext, HotspotFrame, HotspotSample
from tricky_doors.perception.memory_history import history_input
from tricky_doors.perception.remote import build_perceiver
from tricky_doors.perception.tap_candidates import TapPointEvidence
from tricky_doors.perception.targeted_inspection import InspectionRequest
from tricky_doors.perception.two_stage import GroundedObject

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/dec20_closeup_panels"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))["observations"]


def _perceiver(monkeypatch, replies):
    perceiver, _ = build_perceiver(ROOT / "configs/live_perception_server.yaml")
    monkeypatch.setattr(perceiver, "_inventory_labeler", None)
    remaining = iter(replies)

    def generate(image, prompt, limit, attempt):
        attempt["invoked"] = True
        return next(remaining)

    monkeypatch.setattr(perceiver.pipeline.analyzer, "generate", generate)
    return perceiver


@pytest.mark.parametrize(("case", "foreground", "background"), [
    ("obs_0047", "spider web", {"wooden chest", "wooden cabinet", "wooden shelf", "wooden table", "wooden door"}),
    ("obs_0022", "golden mask", {"wooden chest"}),
])
def test_recorded_panel_filters_background_and_reuses_only_foreground(monkeypatch, case, foreground, background):
    record = CASES[case]
    p = _perceiver(monkeypatch, [a["raw_response"] for a in record["recorded_attempts"]])
    # Simulate memory returning both old room and current panel targets under the same scene ID.
    tracks = [dict(id="old-" + h["label"], label=h["label"], kind=h["kind"], boxes=[[1, h["bbox"]]])
              for h in record["world_hotspots"]]
    p.hotspot_history_provider = lambda query: history_input(query, tracks, clock=1)
    with Image.open(FIXTURES / f"{case}.jpg") as frame:
        panel = closeup_panel(frame)
        assert panel is not None
        observation = p.observe(frame, record["step"])
        scope = ScreenGeometry(frame.size, panel)
        world = [h for h in observation.hotspots if h.kind != "ui"]
        assert [h.label for h in world] == [foreground]
        assert scope.contains_point(world[0].center)
        assert world[0].id == "old-" + foreground
        assert {"back", "inventory_strip"} <= {h.label for h in observation.hotspots if h.kind == "ui"}
        assert [list(i.xy) for i in observation.inventory] == [i["xy"] for i in record["inventory"]]
        assert not p.last_hotspot_match.reinspection
        assert p.last_inference["model_calls"]["qwen_generations"] == 2
        rejected = p.last_inference["direct_grounding"]["panel_rejections"]
        assert background <= {r["label"] for r in rejected}
        replay = p.observe(frame, record["step"] + 1)
    assert replay.hotspots == observation.hotspots
    assert replay.inventory == observation.inventory
    assert p.last_inference["path"] == "cache_hit"
    assert p.last_inference["model_calls"]["qwen_generations"] == 0


@pytest.mark.parametrize("case", ["obs_0023", "obs_0054"])
def test_recorded_room_and_full_screen_puzzle_are_not_scoped(monkeypatch, case):
    record = CASES[case]
    p = _perceiver(monkeypatch, [a["raw_response"] for a in record["recorded_attempts"]])
    with Image.open(FIXTURES / f"{case}.jpg") as frame:
        assert closeup_panel(frame) is None
        observation = p.observe(frame, record["step"])
    assert observation.puzzle_kind == record["puzzle_kind"]
    if observation.puzzle_kind is None:
        assert {"chest", "mask"} <= {h.label for h in observation.hotspots}
    assert p.last_inference["direct_grounding"]["panel_rejections"] == []


def test_recorded_inventory_key_is_not_republished_as_a_world_key(monkeypatch):
    record = CASES["obs_0048"]
    p = _perceiver(monkeypatch, [a["raw_response"] for a in record["recorded_attempts"]])
    with Image.open(FIXTURES / "obs_0048.jpg") as frame:
        observation = p.observe(frame, record["step"])
    assert [h.label for h in observation.hotspots if h.kind != "ui"] == ["wooden door"]
    assert [list(item.xy) for item in observation.inventory] == [item["xy"] for item in record["inventory"]]
    assert {row["label"] for row in p.last_inference["direct_grounding"]["panel_rejections"]} == {"simple key"}


def test_under_sink_selects_outer_panel_around_the_tipped_bin(monkeypatch):
    screenshot = ROOT / "fixtures/screenshots/world01/kitchen/under_sink/bin_tipped_contents_visible.jpg"
    reply = json.dumps({"view_type": "close_up", "actionable_boxes": [
        _row("water valve", [358, 567, 398, 773]),
        _row("tipped bin", [570, 272, 808, 872]),
        _row("kitchen drawer", [30, 485, 144, 596]),
    ]})
    p = _perceiver(monkeypatch, [reply, '{"view_type":"close_up","actionable_boxes":[]}'])
    with Image.open(screenshot) as frame:
        panel = closeup_panel(frame)
        result = p.pipeline.predict(frame)
    assert panel is not None
    assert panel[1] == 0
    assert all(abs(actual - expected) < 8 for actual, expected in zip(panel, (265, 0, 1334, 633), strict=True))
    assert [obj.label for obj in result.world] == ["water valve", "tipped bin"]
    assert [row["label"] for row in result.records["direct_grounding"]["panel_rejections"]] == ["kitchen drawer"]


def _panel_image(size, bounds, *, incomplete=False):
    image = Image.new("RGB", size, (24, 22, 19))
    draw = ImageDraw.Draw(image)
    draw.rectangle(bounds, fill=(143, 141, 140))
    x1, y1, x2, y2 = bounds
    draw.rectangle((x1 + 4, y1 + 4, x2 - 4, y2 - 4), fill=(63, 56, 51))
    if incomplete:
        draw.rectangle((x2 - 4, y1, x2 + 3, y2), fill=(24, 22, 19))
    return image


def _row(label, bbox, collectible=False):
    return {"label": label, "bbox_2d": bbox, "collectible": collectible}


@pytest.mark.parametrize(("size", "bounds"), [
    ((1000, 600), (100, 75, 850, 510)), ((800, 600), (247, 150, 721, 512)),
])
def test_panel_dimensions_vary(size, bounds):
    panel = closeup_panel(_panel_image(size, bounds))
    assert panel and all(abs(a - b) < 8 for a, b in zip(panel, bounds, strict=True))


def test_frame_scope_preserves_large_foreground_puzzle_and_edge_collectible(monkeypatch):
    frame = _panel_image((1000, 600), (100, 75, 850, 510))
    prefix = json.dumps([
        _row("key", [91, 260, 127, 310], True),
        _row("number pad", [108, 134, 845, 840]),
        _row("cabinet", [866, 150, 997, 610]),
    ])
    reply = '{"actionable_boxes":' + prefix + ',"view_type":"puzzle","puzzle_hints":["number pad"]'
    p = _perceiver(monkeypatch, [reply])
    prediction = p.pipeline.predict(frame)
    result = p._record_prediction(prediction, ScreenGeometry(frame.size), {})
    assert [obj.label for obj in result.world] == ["key", "number pad"]
    assert result.world[0].bbox[0] == 91  # untouched box crossing the rim with its tap inside
    assert result.records["puzzle"]["type"] == "keypad"
    assert [r["label"] for r in result.records["direct_grounding"]["panel_rejections"]] == ["cabinet"]
    attempt, = p.pipeline.attempts
    assert attempt["parse_status"] == "truncated_prefix"


def test_uncertain_rim_leaves_room_boxes_actionable(monkeypatch):
    frame = _panel_image((800, 600), (140, 88, 568, 480), incomplete=True)
    assert closeup_panel(frame) is None
    reply = json.dumps({"actionable_boxes": [_row("cabinet", [780, 200, 915, 470])], "view_type": "room"})
    p = _perceiver(monkeypatch, [reply])
    result = p.pipeline.predict(frame)
    assert [obj.label for obj in result.world] == ["cabinet"]


def test_fresh_targeted_inspection_ignores_background_history_and_tap_points(monkeypatch):
    p = _perceiver(monkeypatch, [])
    with Image.open(FIXTURES / "obs_0047.jpg") as bitmap:
        geometry = ScreenGeometry(bitmap.size)
        panel = closeup_panel(bitmap)
        assert panel is not None
        context = HotspotContext("test", "close_up", "current")
        frame = HotspotFrame(context, geometry, 2)
        earlier = HotspotFrame(context, geometry, 1)
        chest = HotspotSample(earlier, (1680, 531, 2170, 888), "unknown", "wooden chest")
        blocked = p.inspect_target(bitmap, InspectionRequest(frame, current_bbox=chest.bbox))
        assert blocked.reasons == ("outside_closeup_panel",) and not blocked.attempts
        blocked = p.inspect_target(bitmap, InspectionRequest(frame, history=(chest,)))
        assert blocked.status == "incompatible_history" and not blocked.attempts

        web = (673, 68, 1667, 856)
        monkeypatch.setattr(p.pipeline, "_ground", lambda *args, **kwargs: [
            GroundedObject("spider web", web, None),
            GroundedObject("wooden chest", chest.bbox, None),
        ])
        result = p.inspect_target(bitmap, InspectionRequest(
            frame, target="spider web", current_bbox=web, hotspot_id="web",
            verified=(TapPointEvidence(earlier, (1927, 708), "tap"),), action_context="tap",
        ))
    assert result.status == "found" and len(result.attempts) == 1
    candidate, = result.candidates
    assert candidate.grounding.bbox == web
    assert candidate.tap_candidates
    assert all(ScreenGeometry(geometry.size, panel).contains_point(tap.point) for tap in candidate.tap_candidates)
