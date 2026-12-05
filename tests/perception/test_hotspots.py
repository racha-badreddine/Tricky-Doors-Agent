"""Exercise hotspot discovery through an in-process fake executor."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from tricky_doors.core.geometry import ScreenGeometry  # noqa: E402
from tricky_doors.perception import hotspots  # noqa: E402
from tricky_doors.perception.hotspots import (  # noqa: E402
    HotspotCache,
    HotspotFinder,
    ProbeConfig,
    ProbeSnapshot,
    merge_responsive_points,
)
from tricky_doors.perception.scene_identifier import SceneIdentifier  # noqa: E402

FIRST = (60, 60)
SECOND = (100, 60)
THIRD = (180, 60)


def textured_frame(seed):
    rng = np.random.default_rng(seed)
    frame = np.full((144, 320, 3), 40, dtype=np.uint8)
    for x, y in rng.integers((0, 0), (309, 110), (75, 2)):
        frame[y:y + 8, x:x + 11] = rng.integers(70, 165, 3)
    return frame


class FakeExecutor:
    def __init__(self, frame, actions=None):
        self.frame = frame.copy()
        self.actions = actions or {}
        self.taps = []
        self.inventory = "empty"
        self.puzzle = "inactive"
        self.restore_calls = 0
        self.after_capture = None

    def capture(self, deadline):
        snapshot = ProbeSnapshot(self.frame.copy(), self.inventory, self.puzzle)
        if self.after_capture is not None:
            action, self.after_capture = self.after_capture, None
            action(self)
        return snapshot

    def tap(self, point, deadline):
        self.taps.append(point)
        if point in self.actions:
            self.actions[point](self, point)

    def restore(self, baseline, deadline):
        self.restore_calls += 1
        self.frame = baseline.frame.copy()
        self.inventory = baseline.inventory_key
        self.puzzle = baseline.puzzle_key
        return True


def local(executor, point):
    x, y = point
    executor.frame[y - 8:y + 8, x - 8:x + 8] = 245


def minor_noise(executor, point):
    executor.frame += 3
    executor.frame[35, 35] = 255


def hud_change(executor, point):
    executor.frame[128:143, 55:95] = 190


def lighting(executor, point):
    executor.frame += 45


def distant_text(executor, point):
    executor.frame[10:22, 180:245] = 230


def temporary_highlight(executor, point):
    initial = executor.frame.copy()
    local(executor, point)
    executor.after_capture = lambda backend: setattr(backend, "frame", initial)


def fail(executor, point):
    raise RuntimeError("mock tap failed")


@pytest.fixture
def setup():
    frame = textured_frame(7)
    scenes = SceneIdentifier()
    scene_id = scenes.register(frame, "room")
    return frame, scenes, scene_id


def test_no_change_and_animation_noise_are_ignored(setup):
    frame, scenes, scene_id = setup
    backend = FakeExecutor(frame, {SECOND: minor_noise})
    result = HotspotFinder(backend, scenes).find(frame, scene_id, points=[FIRST, SECOND, SECOND])
    assert backend.taps == [FIRST, SECOND]
    assert result.stop_reason == "complete"
    assert result.regions == ()
    assert [item.change.kind for item in result.probes] == ["no_change", "no_change"]


def test_generated_grid_stays_in_playable_region(setup):
    frame, scenes, scene_id = setup
    backend = FakeExecutor(frame)
    config = ProbeConfig(grid_spacing=20, max_probes=200)
    excluded = (0, 0, 60, 40)
    result = HotspotFinder(backend, scenes, config=config).find(frame, scene_id, exclude=[excluded])
    assert result.stop_reason == "complete"
    assert backend.taps
    assert all(y < 120 for _, y in backend.taps)
    assert not any(x >= 288 and y < 12 for x, y in backend.taps)
    assert not any(x < 60 and y < 40 for x, y in backend.taps)


def test_localized_change_merges_measured_points_after_verified_restore(setup):
    frame, scenes, scene_id = setup
    backend = FakeExecutor(frame, {FIRST: local, SECOND: local})
    config = ProbeConfig(grid_spacing=40, merge_distance=45)
    finder = HotspotFinder(backend, scenes, restore=backend.restore, config=config)
    result = finder.find(frame, scene_id, points=[FIRST, SECOND, THIRD])
    assert result.stop_reason == "complete"
    assert backend.restore_calls == 2
    region, = result.regions
    assert region.responsive_points == (FIRST, SECOND)
    assert region.tap_point in region.responsive_points
    assert region.center not in region.responsive_points
    assert all(item.change.world_boxes for item in result.probes if item.responsive)


@pytest.mark.parametrize(("action", "reason"), [
    (hud_change, "inventory_ui"),
    (lambda backend, point: setattr(backend, "inventory", "collected"), "inventory_ui"),
    (lambda backend, point: setattr(backend, "puzzle", "solved"), "puzzle_state"),
    (lighting, "ambiguous"),
    (distant_text, "ambiguous"),
    (temporary_highlight, "ambiguous"),
])
def test_unsafe_or_ambiguous_changes_stop_without_guessing_success(setup, action, reason):
    frame, scenes, scene_id = setup
    backend = FakeExecutor(frame, {FIRST: action})
    result = HotspotFinder(backend, scenes, restore=backend.restore).find(frame, scene_id, points=[FIRST, SECOND])
    assert result.stop_reason == reason
    assert result.probes[0].change.kind == reason
    assert result.regions == ()
    assert backend.taps == [FIRST]
    assert backend.restore_calls == 0


def test_recognized_scene_transition_stops(setup):
    frame, scenes, scene_id = setup
    other = textured_frame(50)
    scenes.register(other, "other")
    backend = FakeExecutor(frame, {FIRST: lambda backend, point: setattr(backend, "frame", other)})
    result = HotspotFinder(backend, scenes).find(frame, scene_id, points=[FIRST, SECOND])
    assert result.stop_reason == "scene_transition"
    assert result.regions == ()
    assert backend.taps == [FIRST]


@pytest.mark.parametrize("restore_kind", ["missing", "declined", "unchanged"])
def test_localized_action_requires_verified_restoration(setup, restore_kind):
    frame, scenes, scene_id = setup
    backend = FakeExecutor(frame, {FIRST: local})
    restore = None if restore_kind == "missing" else lambda frame, deadline: restore_kind == "unchanged"
    result = HotspotFinder(backend, scenes, restore=restore).find(frame, scene_id, points=[FIRST, SECOND])
    assert result.stop_reason == ("restore_required" if restore is None else "restore_failed")
    assert result.regions[0].responsive_points == (FIRST,)
    assert backend.taps == [FIRST]


def test_clustering_keeps_distinct_overlaps_deduplicates_and_clips():
    geometry = ScreenGeometry((120, 70))
    config = ProbeConfig(grid_spacing=50, merge_distance=10, min_region_size=40)
    regions = merge_responsive_points([(0, 0), (0, 0), (20, 0), (119, 69)], geometry, config)
    assert len(regions) == 3
    assert all(geometry.contains_bbox(region.bbox) for region in regions)
    assert all(region.bbox[2] - region.bbox[0] >= 40 for region in regions)
    assert regions[0].bbox[2] > regions[1].bbox[0]
    assert sum(len(region.responsive_points) for region in regions) == 3


def test_cache_round_trip_fresh_state_and_invalidation(setup, tmp_path):
    frame, scenes, scene_id = setup
    first = FakeExecutor(frame, {FIRST: local})
    finder = HotspotFinder(first, scenes, restore=first.restore)
    result = finder.find(frame, scene_id, state_key="save/1", points=[FIRST])
    assert not result.cached
    path = tmp_path / "hotspots.json"
    finder.cache.save(path)
    cache = HotspotCache.load(path)
    second = FakeExecutor(frame, {FIRST: local})
    finder = HotspotFinder(second, scenes, cache=cache, restore=second.restore)
    hit = finder.find(frame, scene_id, state_key="save/1", points=[FIRST])
    assert hit.cached and hit.regions == result.regions
    assert second.taps == []
    second.puzzle = "different-board"
    assert not finder.find(frame, scene_id, state_key="save/1", points=[FIRST]).cached
    assert not finder.find(frame, scene_id, state_key="save/2", points=[FIRST]).cached
    cache.invalidate(scene_id)
    assert not finder.find(frame, scene_id, state_key="save/1", points=[FIRST]).cached


def test_unknown_or_ambiguous_scene_avoids_probing_and_caching(setup):
    frame, scenes, scene_id = setup
    backend = FakeExecutor(frame)
    finder = HotspotFinder(backend, scenes)
    assert finder.find(frame, "unknown", state_key="save").stop_reason == "unresolved_scene"
    assert finder.find(frame, "missing", state_key="save").stop_reason == "unresolved_scene"
    scenes.register(frame, "duplicate")
    assert finder.find(frame, scene_id, state_key="save").stop_reason == "unresolved_scene"
    assert backend.taps == []


def test_cancellation_after_tap_returns_an_unobserved_attempt(setup):
    frame, scenes, scene_id = setup
    backend = FakeExecutor(frame)
    result = HotspotFinder(backend, scenes).find(
        frame, scene_id, points=[FIRST, SECOND], cancelled=lambda: bool(backend.taps),
    )
    assert result.stop_reason == "cancelled"
    assert backend.taps == [FIRST]
    assert result.probes == (hotspots.ProbeEvidence(FIRST),)


def test_probe_budget_exhaustion_keeps_partial_result(setup):
    frame, scenes, scene_id = setup
    backend = FakeExecutor(frame, {FIRST: local})
    finder = HotspotFinder(backend, scenes, config=ProbeConfig(max_probes=1), restore=backend.restore)
    result = finder.find(frame, scene_id, state_key="state", points=[FIRST, SECOND])
    assert result.stop_reason == "probe_budget"
    assert result.regions[0].tap_point == FIRST
    assert backend.taps == [FIRST]
    resumed = finder.find(frame, scene_id, state_key="state", points=[FIRST, SECOND])
    assert resumed.stop_reason == "complete" and not resumed.cached
    assert backend.taps == [FIRST, SECOND]
    assert resumed.regions == result.regions
    assert finder.find(frame, scene_id, state_key="state", points=[FIRST, SECOND]).cached


def test_time_budget_and_deadline_are_enforced_between_calls(setup, monkeypatch):
    frame, scenes, scene_id = setup
    clock = [100.0]
    monkeypatch.setattr(hotspots, "monotonic", lambda: clock[0])

    class SlowExecutor(FakeExecutor):
        def tap(self, point, deadline):
            assert deadline == 102.0
            super().tap(point, deadline)
            clock[0] = 102.1

    backend = SlowExecutor(frame)
    result = HotspotFinder(backend, scenes, config=ProbeConfig(max_seconds=2)).find(
        frame, scene_id, points=[FIRST, SECOND],
    )
    assert result.stop_reason == "time_budget"
    assert backend.taps == [FIRST]


def test_executor_failure_stops_with_prior_evidence(setup):
    frame, scenes, scene_id = setup
    backend = FakeExecutor(frame, {FIRST: local, SECOND: fail})
    result = HotspotFinder(backend, scenes, restore=backend.restore).find(
        frame, scene_id, points=[FIRST, SECOND, THIRD],
    )
    assert result.stop_reason == "executor_error"
    assert "mock tap failed" in result.detail
    assert result.regions[0].tap_point == FIRST
    assert backend.taps == [FIRST, SECOND]
