from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.hotspot_history import HotspotContext, HotspotFrame, HotspotSample
from tricky_doors.perception.model_backend import Detection
from tricky_doors.perception.refinement import RefinementConfig
from tricky_doors.perception.tap_candidates import TapPointEvidence
from tricky_doors.perception.targeted_inspection import InspectionBudget, InspectionRequest, inspect_target
from tricky_doors.perception.two_stage import TwoStagePerceiver

SCREEN = (
    Path(__file__).resolve().parents[2] / "fixtures/screenshots/world01/kitchen/overview/fridge_closed.jpg"
)
FRAME = HotspotFrame(HotspotContext("scene_online", "overview", "stable"), ScreenGeometry((1600, 720)), 3)
BOX = (400, 200, 500, 300)
FOUND = (407, 206, 491, 296)
CROP_DETECTION = Detection("cabinet", (31, 30, 115, 120), 0.84, "cupboard")


@pytest.fixture
def screenshot():
    with Image.open(SCREEN) as image:
        yield image


@pytest.fixture
def pipeline():
    def factory(*responses):
        inputs = []

        def ground(image, prompts):
            inputs.append((image, prompts))
            value = responses[len(inputs) - 1] if len(inputs) <= len(responses) else ()
            if isinstance(value, Exception):
                raise value
            return value

        def analyze(image):
            pytest.fail("Targeted inspection must not call scene analysis")

        backend = TwoStagePerceiver(SimpleNamespace(analyze=analyze), SimpleNamespace(ground=ground), RefinementConfig(24))
        return backend, inputs

    return factory


def test_named_descriptive_query_keeps_fresh_supported_box_and_canonical_label(pipeline, screenshot):
    backend, inputs = pipeline((
        Detection("small gold key under cabinet", (430, 330, 438, 336), 0.62, "small golden key"),
        Detection("small gold key under cabinet", (100, 110, 225, 255), 0.95, "cabinet"),
    ))
    result = inspect_target(backend, screenshot, InspectionRequest(FRAME, target="Small gold key under cabinet"))
    assert result.status == "found"
    assert len(inputs) == 1 and inputs[0][1] == ("small gold key under cabinet",)
    [row] = result.candidates
    assert (row.sample.bbox, row.sample.label, row.sample.kind, row.sample.score) == (
        (430, 330, 438, 336), "key", "item", 0.62,
    )
    assert row.sample.source == "grounding_dino" and row.label_evidence == "target_supported"
    assert row.hotspot_id is None and not row.grounding.record()["tap_verified"]


def test_refine_uses_existing_padding_remaps_and_returns_prior_tap_evidence(pipeline, screenshot):
    backend, inputs = pipeline((CROP_DETECTION,))
    success = TapPointEvidence(replace(FRAME, step=2), (395, 250), "open cabinet")
    request = InspectionRequest(
        FRAME, target="cabinet", current_bbox=BOX, hotspot_id="cabinet_17",
        verified=(success,), action_context="open cabinet",
    )
    result = inspect_target(backend, screenshot, request)
    assert result.status == "found" and len(inputs) == 1 and inputs[0][0].size == (148, 148)
    assert result.attempts[0].source == "current_box" and result.attempts[0].input_bbox == (376, 176, 524, 324)
    [row] = result.candidates
    assert row.sample.bbox == FOUND and row.hotspot_id == "cabinet_17"
    assert row.tap_candidates[0].point == (395, 250) and row.tap_candidates[0].origin == "verified_success"
    assert any(tap.origin == "current_center" for tap in row.tap_candidates)


@pytest.mark.parametrize("historical_label", ["cabinet", None])
def test_reinspect_historical_region_with_or_without_name(pipeline, screenshot, historical_label):
    old_frame = replace(FRAME, step=1, geometry=ScreenGeometry((800, 360)))
    previous = HotspotSample(old_frame, (200, 100, 250, 150), "container", historical_label)
    detection = CROP_DETECTION if historical_label else Detection("object", (31, 30, 115, 120), 0.6, "object")
    backend, inputs = pipeline((detection,))
    result = inspect_target(backend, screenshot, InspectionRequest(FRAME, history=(previous,), hotspot_id="cabinet_17"))
    assert result.status == "found" and len(inputs) == 1
    [attempt] = result.attempts
    assert attempt.source == "history" and attempt.history_step == 1
    assert attempt.input_bbox == (376, 176, 524, 324)
    [candidate] = result.candidates
    assert candidate.sample.bbox == FOUND
    if historical_label:
        assert attempt.prompts == ("cabinet",) and candidate.hotspot_id == "cabinet_17"
        assert any(tap.origin == "historical_only" for tap in candidate.tap_candidates)
    else:
        assert attempt.prompts == ("object", "small object")
        assert candidate.label_evidence == "region_only" and candidate.sample.label is None
        assert candidate.hotspot_id is None and "generic_region_proposal" in result.reasons


def test_tiled_fallback_preserves_tiny_box_and_stops_when_found(pipeline, screenshot):
    backend, calls = pipeline((), (Detection("gold key", (65, 110, 69, 116), 0.7, "key"),))
    result = inspect_target(
        backend, screenshot, InspectionRequest(FRAME, target="gold key", budget=InspectionBudget(max_calls=2)),
    )
    assert result.status == "found" and len(calls) == 2
    assert [attempt.source for attempt in result.attempts] == ["scene_area", "fallback_tile"]
    assert calls[1][0].size == (824, 492)
    assert result.candidates[0].sample.bbox == (65, 110, 69, 116)


@pytest.mark.parametrize(("cap", "status", "expected_calls"), [
    (0, "budget_exhausted", 0), (1, "budget_exhausted", 1), (8, "not_found", 7),
])
def test_missing_object_has_bounded_calls_and_no_fabricated_box(pipeline, screenshot, cap, status, expected_calls):
    backend, inputs = pipeline()
    result = inspect_target(backend, screenshot, InspectionRequest(FRAME, target="fuse", budget=InspectionBudget(cap)))
    assert result.status == status and len(result.attempts) == len(inputs) == expected_calls
    if cap:
        assert "no_fresh_detection" in result.reasons
    assert not result.candidates


def test_deduplication_runs_before_counting_ambiguity_and_capping_candidates(pipeline, screenshot):
    duplicate = replace(CROP_DETECTION, bbox=(32, 30, 114, 121), confidence=0.80)
    other = Detection("cabinet", (74, 108, 91, 121), 0.7, "cabinet")
    request = InspectionRequest(FRAME, target="cabinet", current_bbox=BOX, hotspot_id="cabinet_17")
    backend, _ = pipeline((duplicate, CROP_DETECTION))
    unique = inspect_target(backend, screenshot, request)
    assert unique.status == "found" and len(unique.candidates) == 1
    assert unique.candidates[0].sample.bbox == FOUND
    backend, _ = pipeline((duplicate, CROP_DETECTION, other))
    capped = inspect_target(backend, screenshot, replace(request, budget=InspectionBudget(max_candidates=1)))
    assert capped.status == "ambiguous" and capped.reasons[0] == "multiple_candidates"
    assert len(capped.candidates) == 1 and "candidate_limit" in capped.reasons
    assert capped.candidates[0].hotspot_id is None


def test_neighbor_blocks_identity_even_for_a_single_fresh_proposal(pipeline, screenshot):
    backend, _ = pipeline((CROP_DETECTION,))
    neighbor = HotspotSample(FRAME, (433, 225, 485, 275), "container", "cabinet")
    result = inspect_target(backend, screenshot, InspectionRequest(
        FRAME, target="cabinet", current_bbox=BOX, hotspot_id="other", neighbors=(neighbor,),
    ))
    assert result.status == "ambiguous" and "neighboring_hotspot_conflict" in result.reasons
    assert result.candidates[0].hotspot_id is None and not result.candidates[0].tap_candidates


@pytest.mark.parametrize(("earlier", "reason"), [
    (replace(FRAME, step=1, context=replace(FRAME.context, scene_id="scene_other")), "history_context_mismatch"),
    (replace(FRAME, step=1, context=replace(FRAME.context, viewpoint="close_up")), "history_context_mismatch"),
    (replace(FRAME, step=1, context=replace(FRAME.context, scene_state="open")), "history_context_mismatch"),
    (replace(FRAME, step=3), "history_not_earlier"),
    (replace(FRAME, step=1, geometry=ScreenGeometry((1600, 1000))), "history_viewport_mismatch"),
])
def test_reject_stale_or_incompatible_history_even_when_named_search_can_continue(pipeline, screenshot, earlier, reason):
    previous = HotspotSample(earlier, BOX, "container", "cabinet")
    backend, inputs = pipeline((Detection("cabinet", BOX, 0.8, "cabinet"),))
    request = InspectionRequest(FRAME, history=(previous,), hotspot_id="prior_id")
    rejected = inspect_target(backend, screenshot, request)
    assert rejected.status == "incompatible_history" and reason in rejected.reasons and not inputs
    result = inspect_target(backend, screenshot, replace(request, target="cabinet"))
    assert result.status == "found" and "incompatible_history" in result.reasons
    assert result.attempts[0].source == "scene_area" and result.candidates[0].hotspot_id is None


def test_masks_hud_and_inventory_and_validates_dimensions(pipeline, screenshot):
    backend, inputs = pipeline((
        Detection("cabinet", (510, 630, 540, 680), 0.9, "cabinet"),
        Detection("cabinet", (1490, 10, 1520, 28), 0.9, "cabinet"),
        Detection("cabinet", BOX, 0.7, "cabinet"),
    ))
    request = InspectionRequest(FRAME, target="cabinet")
    assert inspect_target(backend, screenshot.resize((100, 60)), request).reasons == ("frame_size_mismatch",)
    assert inspect_target(backend, screenshot, replace(request, current_bbox=(-1, 10, 200, 80))).status == "invalid_request"
    assert not inputs
    [row] = inspect_target(backend, screenshot, request).candidates
    assert row.sample.bbox == BOX
    sent = inputs[0][0]
    assert sent.getpixel((514, 662)) == sent.getpixel((1493, 20)) == (96, 96, 96)
    assert sent.getpixel((440, 260)) == screenshot.getpixel((440, 260))


def test_backend_failure_keeps_prior_fresh_geometry_without_associating(pipeline, screenshot):
    backend, inputs = pipeline((CROP_DETECTION,), RuntimeError("backend unavailable"))
    older = HotspotSample(replace(FRAME, step=1), (395, 200, 495, 300), "container", "cabinet")
    result = inspect_target(backend, screenshot, InspectionRequest(
        FRAME, target="cabinet", current_bbox=BOX, history=(older,), hotspot_id="prior",
    ))
    assert result.status == "backend_error" and len(inputs) == len(result.attempts) == 2
    assert "RuntimeError: backend unavailable" in result.reasons
    assert result.candidates[0].sample.bbox == FOUND and result.candidates[0].hotspot_id is None


def test_uninspected_history_region_prevents_identity_even_when_one_crop_found(pipeline, screenshot):
    backend, inputs = pipeline((CROP_DETECTION,))
    older = HotspotSample(replace(FRAME, step=1), (395, 200, 495, 300), "container", "cabinet")
    result = inspect_target(backend, screenshot, InspectionRequest(
        FRAME, target="cabinet", current_bbox=BOX, history=(older,), hotspot_id="prior", budget=InspectionBudget(1),
    ))
    assert result.status == "budget_exhausted" and len(inputs) == 1
    assert result.candidates[0].sample.bbox == FOUND and result.candidates[0].hotspot_id is None


def test_targeted_request_does_not_relabel_a_different_historical_object(pipeline, screenshot):
    backend, _ = pipeline((Detection("drawer", CROP_DETECTION.bbox, 0.9, "drawer"),))
    older = HotspotSample(replace(FRAME, step=1), BOX, "container", "cabinet")
    request = InspectionRequest(FRAME, target="drawer", history=(older,), hotspot_id="prior")
    result = inspect_target(backend, screenshot, request)
    assert result.status == "found" and "historical_label_conflict" in result.reasons
    assert result.candidates[0].sample.label == "drawer" and result.candidates[0].hotspot_id is None
