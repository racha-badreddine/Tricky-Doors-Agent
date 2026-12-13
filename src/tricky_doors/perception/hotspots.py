"""Bounded click-and-diff discovery with an injected executor and scene registry."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, replace
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import Protocol, TypeVar

from tricky_doors.core.geometry import PixelBox, PixelPoint, ScreenGeometry

from .hotspot_diff import DifferenceConfig, ProbeDifference, VisualChange, probe_image
from .scene_identifier import Frame, SceneIdentifier

T = TypeVar("T")
_HUD = ((0.0, 5 / 6, 1.0, 1.0), (0.90, 0.0, 1.0, 1 / 12))


@dataclass(frozen=True)
class ProbeSnapshot:
    frame: Frame
    inventory_key: str | None = None
    puzzle_key: str | None = None


class ProbeExecutor(Protocol):
    """Return settled snapshots and obey the absolute monotonic deadline on each call."""

    def capture(self, deadline: float) -> ProbeSnapshot: ...
    def tap(self, point: PixelPoint, deadline: float) -> None: ...


RestoreProbe = Callable[[ProbeSnapshot, float], bool]


@dataclass(frozen=True)
class ProbeConfig:
    grid_spacing: int = 160
    max_probes: int = 40
    max_seconds: float = 30.0
    merge_distance: int = 165
    min_region_size: int = 48
    difference: DifferenceConfig = field(default_factory=DifferenceConfig)

    def __post_init__(self) -> None:
        if (min(self.grid_spacing, self.max_probes, self.merge_distance, self.min_region_size) < 1
                or not isfinite(self.max_seconds) or self.max_seconds <= 0):
            raise ValueError("Probe limits and distances must be positive.")


@dataclass(frozen=True)
class ProbeEvidence:
    point: PixelPoint
    change: VisualChange | None = None
    responsive: bool = False


@dataclass(frozen=True)
class HotspotRegion:
    bbox: PixelBox
    center: PixelPoint
    tap_point: PixelPoint
    responsive_points: tuple[PixelPoint, ...]


@dataclass(frozen=True)
class ProbeResult:
    stop_reason: str
    regions: tuple[HotspotRegion, ...] = ()
    probes: tuple[ProbeEvidence, ...] = ()
    cached: bool = False
    detail: str = ""


def merge_responsive_points(
    points: Iterable[PixelPoint], geometry: ScreenGeometry, config: ProbeConfig,
) -> tuple[HotspotRegion, ...]:
    """Use Euclidean single linkage and pad the point bounds with half a grid cell."""
    unique = set(points)
    if any(not geometry.contains_point(point) for point in unique):
        raise ValueError("Responsive point outside the playable viewport.")
    left, top, right, bottom = geometry.bounds
    padding = max(config.grid_spacing, config.min_region_size) // 2
    clusters: dict[PixelBox, set[PixelPoint]] = {}
    while unique:
        group = {min(unique)}
        unique -= group
        queue = list(group)
        while queue:
            x, y = queue.pop()
            linked = {point for point in unique
                      if (point[0] - x)**2 + (point[1] - y)**2 <= config.merge_distance**2}
            group.update(linked)
            unique -= linked
            queue.extend(linked)
        xs, ys = zip(*group, strict=True)
        box = (max(left, min(xs) - padding), max(top, min(ys) - padding),
               min(right, max(xs) + padding + 1), min(bottom, max(ys) + padding + 1))
        # Translate a clipped estimate inward where possible to preserve the minimum size.
        x1, y1, x2, y2 = box
        x2, y2 = min(right, max(x2, x1 + config.min_region_size)), min(bottom, max(y2, y1 + config.min_region_size))
        box = (max(left, min(x1, x2 - config.min_region_size)), max(top, min(y1, y2 - config.min_region_size)), x2, y2)
        clusters.setdefault(box, set()).update(group)
    regions = []
    for box, group in sorted(clusters.items()):
        center = ((box[0] + box[2] - 1) // 2, (box[1] + box[3] - 1) // 2)
        points_in_region = tuple(sorted(group))
        tap = min(points_in_region, key=lambda point: (point[0] - center[0])**2 + (point[1] - center[1])**2)
        regions.append(HotspotRegion(box, center, tap, points_in_region))
    return tuple(regions)


@dataclass(frozen=True)
class _CacheProgress:
    checked: tuple[PixelPoint, ...]
    responsive: tuple[PixelPoint, ...]


class HotspotCache:
    """Persist safe sweep progress keyed by resolved scene and an exact state/scope signature."""

    def __init__(self) -> None:
        self._entries: dict[str, dict[str, _CacheProgress]] = {}

    def invalidate(self, scene_id: str | None = None) -> None:
        if scene_id is None:
            self._entries.clear()
        else:
            self._entries.pop(scene_id, None)

    def save(self, path: Path) -> None:
        payload = {
            "version": 1,
            "scenes": {scene: {key: asdict(progress) for key, progress in entries.items()}
                       for scene, entries in self._entries.items()},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            staged = Path(stream.name)
            try:
                json.dump(payload, stream, indent=2, sort_keys=True)
                stream.close()
                staged.replace(path)
            finally:
                staged.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> HotspotCache:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["version"] != 1:
            raise ValueError("Unsupported hotspot cache version.")
        cache = cls()
        for scene, entries in payload["scenes"].items():
            if not scene.strip() or scene.casefold() in {"unknown", "ambiguous", "unresolved"}:
                raise ValueError("Hotspot cache contains an unresolved scene ID.")
            cache._entries[scene] = {
                key: _CacheProgress(tuple(map(tuple, row["checked"])), tuple(map(tuple, row["responsive"])))
                for key, row in entries.items()
            }
        return cache


class _Stop(RuntimeError):
    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        self.detail = detail


class _ProbeSession:
    def __init__(self, config: ProbeConfig, cancelled: Callable[[], bool] | None) -> None:
        self.deadline = monotonic() + config.max_seconds
        self.cancelled = cancelled

    def check(self) -> None:
        if self.cancelled is not None and self.cancelled():
            raise _Stop("cancelled")
        if monotonic() >= self.deadline:
            raise _Stop("time_budget")

    def call(self, operation: str, action: Callable[..., T], *args: object) -> T:
        self.check()
        try:
            result = action(*args, self.deadline)
        except TimeoutError as exc:
            raise _Stop("time_budget", f"{operation}: {exc}") from exc
        except Exception as exc:
            raise _Stop("executor_error", f"{operation}: {exc}") from exc
        self.check()
        return result

    def capture(self, executor: ProbeExecutor) -> ProbeSnapshot:
        snapshot = self.call("capture", executor.capture)
        try:
            return replace(snapshot, frame=probe_image(snapshot.frame))
        except (OSError, ValueError, AttributeError, TypeError) as exc:
            raise _Stop("executor_error", f"capture: {exc}") from exc


class HotspotFinder:
    """Discover candidate tap regions for a registered scene, with no automatic reset."""

    def __init__(
        self, executor: ProbeExecutor, scenes: SceneIdentifier, *, config: ProbeConfig | None = None,
        cache: HotspotCache | None = None, restore: RestoreProbe | None = None,
    ) -> None:
        self.executor = executor
        self.scenes = scenes
        self.config = config or ProbeConfig()
        self.cache = cache if cache is not None else HotspotCache()
        self.restore = restore

    def find(
        self, frame: Frame, scene_id: str | None, *, state_key: str | None = None,
        viewport: PixelBox | None = None, exclude: Iterable[PixelBox] = (),
        points: Iterable[PixelPoint] | None = None, cancelled: Callable[[], bool] | None = None,
    ) -> ProbeResult:
        """Probe an authorized view. A state key opts safe sweep progress into caching."""
        session = _ProbeSession(self.config, cancelled)
        evidence: list[ProbeEvidence] = []
        if not scene_id or scene_id.strip().casefold() in {"", "unknown", "ambiguous", "unresolved"}:
            return ProbeResult("unresolved_scene")
        image = probe_image(frame)
        height, width = image.shape[:2]
        geometry = ScreenGeometry((width, height), viewport)
        masks = tuple(geometry.denormalize_bbox(bounds) for bounds in _HUD) + tuple(exclude)
        if any(not geometry.contains_bbox(mask) for mask in masks):
            raise ValueError("Exclusion boxes must lie within the playable viewport.")
        exclusion_zones = tuple(ScreenGeometry(geometry.size, mask) for mask in masks)
        left, top, right, bottom = geometry.bounds
        spacing = self.config.grid_spacing
        if points is None:
            points = ((x, y) for y in range(min(top + spacing // 2, bottom - 1), bottom, spacing)
                      for x in range(min(left + spacing // 2, right - 1), right, spacing))
        candidates = tuple(dict.fromkeys(
            (int(point[0]), int(point[1])) for point in points if geometry.contains_point(point)
            and not any(zone.contains_point(point) for zone in exclusion_zones)
        ))
        difference = ProbeDifference(geometry, masks, self.config.difference)
        checked: set[PixelPoint] = set()
        responsive: set[PixelPoint] = set()
        key = None

        def scene_for(screenshot: Frame) -> str | None:
            result = self.scenes.identify(screenshot[top:bottom, left:right])
            return result.scene_id if result.status == "matched" else None

        def compare(before: ProbeSnapshot, after: ProbeSnapshot, point: PixelPoint | None = None) -> VisualChange:
            change = difference.compare(before.frame, after.frame, point)
            if change.kind == "scene_transition":
                return change
            actual = scene_for(after.frame)
            if actual is not None and actual != scene_id:
                kind = "scene_transition"
            elif before.puzzle_key != after.puzzle_key:
                kind = "puzzle_state"
            elif before.inventory_key != after.inventory_key:
                kind = "inventory_ui"
            elif actual is None:
                kind = "ambiguous"
            else:
                kind = change.kind
            return replace(change, kind=kind)

        try:
            session.check()
            if scene_for(image) != scene_id:
                raise _Stop("unresolved_scene")
            baseline = session.capture(self.executor)
            original = ProbeSnapshot(image, baseline.inventory_key, baseline.puzzle_key)
            initial = compare(original, baseline)
            if initial.kind != "no_change":
                raise _Stop("baseline_changed", initial.kind)
            if state_key:
                scope = (state_key, baseline.inventory_key, baseline.puzzle_key, geometry.size, geometry.bounds,
                         masks, candidates, asdict(self.config))
                key = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
                cached = self.cache._entries.get(scene_id, {}).get(key)
                if cached is not None and set(cached.responsive) <= set(cached.checked) <= set(candidates):
                    checked.update(cached.checked)
                    responsive.update(cached.responsive)
                    if len(checked) == len(candidates):
                        regions = merge_responsive_points(responsive, geometry, self.config)
                        return ProbeResult("complete", regions, cached=True)
            for point in candidates:
                if point in checked:
                    continue
                if len(evidence) >= self.config.max_probes:
                    raise _Stop("probe_budget")
                before = session.capture(self.executor)
                drift = compare(baseline, before)
                if drift.kind != "no_change":
                    raise _Stop("baseline_changed", drift.kind)
                session.check()
                evidence.append(ProbeEvidence(point))
                session.call("tap", self.executor.tap, point)
                after = session.capture(self.executor)
                change = compare(before, after, point)
                evidence[-1] = ProbeEvidence(point, change)
                if change.kind == "no_change":
                    checked.add(point)
                    continue
                if change.kind != "localized":
                    raise _Stop(change.kind)
                confirmed = session.capture(self.executor)
                repeated = compare(before, confirmed, point)
                if repeated.kind != "localized" or compare(after, confirmed).kind != "no_change":
                    stop_changes = {"inventory_ui", "puzzle_state", "scene_transition"}
                    kind = repeated.kind if repeated.kind in stop_changes else "ambiguous"
                    evidence[-1] = ProbeEvidence(point, replace(change, kind=kind))
                    raise _Stop(kind, "The localized change did not settle consistently.")
                evidence[-1] = ProbeEvidence(point, change, responsive=True)
                responsive.add(point)
                if self.restore is None:
                    raise _Stop("restore_required")
                if not session.call("restore", self.restore, replace(baseline, frame=baseline.frame.copy())):
                    raise _Stop("restore_failed")
                restored = session.capture(self.executor)
                verified = compare(baseline, restored)
                if verified.kind != "no_change":
                    raise _Stop("restore_failed", verified.kind)
                checked.add(point)
            session.check()
        except _Stop as stopped:
            reason, detail = stopped.reason, stopped.detail
        else:
            reason, detail = "complete", ""

        regions = merge_responsive_points(responsive, geometry, self.config)
        if key is not None and reason in {"complete", "probe_budget"}:
            self.cache._entries.setdefault(scene_id, {})[key] = _CacheProgress(
                tuple(sorted(checked)), tuple(sorted(responsive)),
            )
        return ProbeResult(reason, regions, tuple(evidence), detail=detail)
