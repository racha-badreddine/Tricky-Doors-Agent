from dataclasses import replace

import pytest

from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.hotspot_history import (
    HotspotContext,
    HotspotFrame,
    HotspotHistory,
    HotspotMatchConfig,
    HotspotSample,
    match_hotspots,
)
from tricky_doors.perception.tap_candidates import TapCandidateConfig, TapPointEvidence, generate_tap_candidates

CONTEXT = HotspotContext("scene_opaque_1", "room", "drawer_closed")
GEOMETRY = ScreenGeometry((1000, 600))


def frame(step, *, context=CONTEXT, geometry=GEOMETRY, excluded=()):
    return HotspotFrame(context, geometry, step, excluded)


def sample(box, *, step=0, context=CONTEXT, geometry=GEOMETRY, kind="container", label="cabinet"):
    return HotspotSample(frame(step, context=context, geometry=geometry), box, kind, label)


@pytest.mark.parametrize("box,label", [
    ((103, 104, 183, 184), "cupboard"),
    ((115, 115, 165, 165), "chest"),
    ((70, 70, 210, 210), "drawer"),
])
def test_match_keeps_id_and_returns_current_box(box, label):
    last = sample((100, 100, 180, 180), step=1)
    current = sample(box, step=2, label=label)
    [match] = match_hotspots(current.frame, [current], [HotspotHistory("persisted", last)]).associations
    assert match.status == "matched" and match.hotspot_id == "persisted"
    assert match.current is current and match.current.bbox == box


def test_multiple_older_boxes_rescue_latest_and_limit_is_configurable():
    current = sample((100, 100, 180, 180), step=6)
    history = HotspotHistory("a", sample((250, 100, 330, 180), step=5), (
        sample((102, 100, 182, 180), step=2), sample((250, 100, 330, 180), step=4),
        sample((250, 100, 330, 180), step=3), sample((100, 102, 180, 182), step=1),
    ))
    [unmatched] = match_hotspots(current.frame, [current], [history]).associations
    [match] = match_hotspots(current.frame, [current], [history], config=HotspotMatchConfig(previous_limit=4)).associations
    assert unmatched.status == "unmatched"
    assert match.status == "matched" and match.candidates[0].supporting_steps == (2, 1)
    assert len(history.previous) == 4


def test_two_nearby_same_label_objects_keep_independent_ids():
    left = HotspotHistory("left", sample((100, 100, 180, 180)))
    right = HotspotHistory("right", sample((159, 100, 239, 180)))
    current_left = sample((104, 100, 184, 180), step=1)
    current_right = sample((155, 105, 235, 185), step=1)
    result = match_hotspots(current_left.frame, [current_right, current_left], [right, left])
    assert [row.hotspot_id for row in result.associations] == ["right", "left"]
    assert not result.reinspection


def test_ambiguous_association_and_missing_history_are_separate():
    left = HotspotHistory("left", sample((100, 100, 180, 180)))
    right = HotspotHistory("right", sample((140, 100, 220, 180)))
    missing = HotspotHistory("gone_from_detection", sample((300, 200, 370, 260)))
    current = sample((120, 100, 200, 180), step=1)
    novel = sample((500, 300, 580, 380), step=1)
    result = match_hotspots(current.frame, [current, novel], [right, left, missing])
    ambiguity, unmatched = result.associations
    assert ambiguity.status == "ambiguous" and ambiguity.hotspot_id is None
    assert {row.hotspot_id for row in ambiguity.candidates} == {"left", "right"}
    assert unmatched.status == "unmatched" and unmatched.current is novel
    assert {row.history.hotspot_id: row.reason for row in result.reinspection} == {
        "left": "ambiguous", "right": "ambiguous", "gone_from_detection": "not_detected",
    }
    assert len(match_hotspots(current.frame, [], [left]).reinspection) == 1


def test_two_claimants_require_a_clear_winner_from_history_side():
    history = HotspotHistory("existing", sample((100, 100, 180, 180)))
    left = sample((95, 100, 175, 180), step=1)
    right = sample((105, 100, 185, 180), step=1)
    for detections in ([left, right], [right, left]):
        result = match_hotspots(left.frame, detections, [history])
        assert [row.status for row in result.associations] == ["ambiguous", "ambiguous"]
    exact = sample(history.current.bbox, step=1)
    weak = sample((122, 100, 202, 180), step=1)
    result = match_hotspots(left.frame, [weak, exact], [history])
    assert [row.hotspot_id for row in result.associations] == [None, "existing"]


@pytest.mark.parametrize("changes", [
    {"scene_id": "scene_other"}, {"viewpoint": "close_up"}, {"scene_state": "drawer_open"},
])
def test_reject_incompatible_history_context(changes):
    old = sample((100, 100, 180, 180))
    current = sample(old.bbox, step=1, context=replace(CONTEXT, **changes))
    result = match_hotspots(current.frame, [current], [HotspotHistory("a", old)])
    assert result.associations[0].status == "unmatched" and not result.reinspection


def test_rescales_compatible_viewports_and_rejects_unknown_geometry():
    old = sample((100, 100, 180, 180))
    geometry = ScreenGeometry((2200, 1400), (100, 100, 2100, 1300))
    current = sample((300, 300, 460, 460), step=1, geometry=geometry)
    [match] = match_hotspots(current.frame, [current], [HotspotHistory("a", old)]).associations
    assert match.hotspot_id == "a"
    stretched = replace(current, frame=frame(1, geometry=ScreenGeometry(geometry.size)))
    result = match_hotspots(stretched.frame, [stretched], [HotspotHistory("a", old)])
    assert result.associations[0].status == "unmatched" and not result.reinspection


def test_no_history_or_incompatible_kind_is_unmatched():
    old = sample((100, 100, 180, 180), kind="ui")
    current = sample(old.bbox, step=1, kind="unknown")
    for history in ([], [HotspotHistory("old", old)]):
        [row] = match_hotspots(current.frame, [current], history).associations
        assert row.status == "unmatched" and row.candidates == ()
    with pytest.raises(ValueError, match="viewport"):
        sample((950, 100, 1100, 150))


def test_ranked_alternatives_include_supported_regions_outside_narrow_box():
    current = sample((140, 125, 180, 165), step=3)
    history = HotspotHistory("a", sample((100, 100, 200, 180), step=2), (
        sample((102, 102, 205, 185), step=1), sample((97, 99, 195, 175)),
    ))
    result = generate_tap_candidates(current, history)
    assert result[0].point == (160, 145) and result[0].origin == "current_center"
    assert result[0].supporting_steps == (3, 2, 1, 0)
    assert any(row.origin == "historical_only" and row.point[0] < 140 for row in result)
    assert len(result) <= 5 and all(row.source_steps for row in result)
    assert all(
        (a.point[0] - b.point[0])**2 + (a.point[1] - b.point[1])**2 > 36
        for i, a in enumerate(result) for b in result[i + 1:]
    )


def test_verified_and_attempted_points_are_scoped_to_action_and_geometry():
    current = sample((140, 125, 180, 165), step=3)
    earlier = frame(1, geometry=ScreenGeometry((2000, 1200)))
    verified = TapPointEvidence(earlier, (213, 281), "plain tap")
    invalid = TapPointEvidence(earlier, (2000, 1200), "plain tap")
    wrong_state = TapPointEvidence(replace(earlier, context=replace(CONTEXT, scene_state="open")), (256, 281), "plain tap")
    wrong_step = TapPointEvidence(frame(4), (128, 140), "plain tap")
    evidence = (invalid, wrong_state, wrong_step, verified)
    ranked = generate_tap_candidates(current, verified=evidence, action_context="plain tap")
    assert [row.point for row in ranked] == [(106, 140), (160, 145)]
    assert ranked[0].origin == "verified_success" and ranked[0].source_steps == (1,)
    attempted = TapPointEvidence(current.frame, (109, 141), "plain tap")
    assert [row.point for row in generate_tap_candidates(
        current, verified=evidence, attempted=[attempted], action_context="plain tap",
    )] == [(160, 145)]
    assert [row.point for row in generate_tap_candidates(
        current, verified=evidence, attempted=[replace(attempted, action_context="use key")], action_context="plain tap",
        config=TapCandidateConfig(limit=1),
    )] == [(106, 140)]


def test_world_taps_exclude_hud_neighbors_and_incompatible_historical_points():
    current_frame = frame(3, excluded=((200, 100, 270, 190),))
    current = HotspotSample(current_frame, (120, 100, 180, 180), "container")
    neighbor = HotspotSample(current_frame, (300, 100, 350, 200), "door")
    history = HotspotHistory("a", sample(
        (90, 100, 210, 180), step=2, context=replace(CONTEXT, viewpoint="close_up"),
    ))
    verified = [
        TapPointEvidence(current_frame, point, "tap")
        for point in ((210, 130), (310, 150), (600, 540), (970, 20), (1000, 200))
    ]
    result = generate_tap_candidates(current, history, neighbors=[neighbor], verified=verified, action_context="tap")
    assert [(row.point, row.origin) for row in result] == [((150, 140), "current_center")]
