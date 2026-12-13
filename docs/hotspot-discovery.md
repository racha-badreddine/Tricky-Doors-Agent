# Hotspot discovery by click-and-diff (#42)

`HotspotFinder` samples an authorized scene, compares settled screenshots around each tap, and estimates hotspot regions from responsive points. A responsive point is evidence of a persistent visual change near that tap. The game may still have rejected the intended interaction. The finder has no ADB dependency.

## API

```python
from pathlib import Path

from tricky_doors.perception.hotspots import HotspotCache, HotspotFinder, ProbeConfig
from tricky_doors.perception.scene_identifier import SceneIdentifier

scenes = SceneIdentifier.load(Path("scene-registry.json"))
cache = HotspotCache()
finder = HotspotFinder(executor, scenes, config=ProbeConfig(grid_spacing=120), cache=cache)
scene = scenes.identify(frame)
result = finder.find(frame, scene.scene_id, state_key=state_revision)
cache.save(Path("hotspot-cache.json"))

for region in result.regions:
    print(region.bbox, region.tap_point, region.responsive_points)
print(result.stop_reason)
```

Here `frame` is the current screenshot, `executor` implements the interface below, and `state_revision` is a caller-supplied identifier for the known scene state in this save. Use `HotspotCache.load(path)` to reuse a saved cache. `find` also accepts an explicit viewport, additional HUD or unsafe exclusion boxes, explicit candidate points, and a `cancelled` predicate. Coordinates are original screenshot pixels, with exclusive right and bottom box edges.

## Member 5 executor interface

| Method or callback | Responsibility |
| --- | --- |
| `capture(deadline) -> ProbeSnapshot` | Return a settled screenshot and, where available, stable inventory and puzzle state keys. Use `None` when a key is unavailable. A known empty inventory or inactive puzzle can use an explicit key. |
| `tap(point, deadline) -> None` | Send one authorized tap at a screenshot-pixel point. Validate or convert device coordinates outside the finder. |
| Optional `restore(baseline, deadline) -> bool` | Restore the exact authorized pre-probe state, including known inventory and puzzle state. Return true only when restoration succeeded. The finder independently checks a new capture before resuming. |

Deadlines are absolute values from Python's monotonic clock. Each operation must enforce its deadline. The finder checks elapsed time and cancellation before and after operations and stops scheduling taps once a limit is reached. A synchronous adapter that blocks or dispatches taps asynchronously can defeat that guarantee. Member 5's `stable_frame` helper can inform the adapter's settling logic. Its existing device `reset()` can restart or wipe game progress, so the optional restore callback must supply a separately authorized restoration mechanism. Reuse a saved scene registry and pass the cropped playable view to scene matching when the device frame includes borders.

## Probing and safeguards

1. Resolve the supplied scene ID against the initial frame and check it again on a fresh capture. Reject unknown, ambiguous, stale, or mismatched scenes before tapping.
2. Sample a row-major grid. Defaults are 160 screenshot pixels between probes, at most 40 attempted taps, and a 30-second elapsed budget. The default profile assumes the uncropped landscape 20:9 game view used by #43. Within the playable viewport, skip the bottom sixth and the top-right 10% × 8.3% for fixed HUD. The caller can exclude additional boxes and supply a viewport for letterboxed frames.
3. Recheck each settled pre-tap frame against the baseline. After the tap, compare the largest absolute BGR channel change per pixel. This catches color changes that share a grayscale value. Ignore changes below 24 levels and 8-connected components smaller than 0.04% of viewport area, with a minimum of four pixels. Measurements report the surviving changed fractions separately for the world and HUD.
4. Treat a HUD-only change as `inventory_ui`. A changed inventory key also stops the sweep. A different recognized scene or frame size gives `scene_transition`. A changed puzzle key gives `puzzle_state`. Broad, mixed HUD/world, distant, or unrecognized changes are ambiguous. Small isolated noise stays `no_change`.
5. For a localized candidate, the changed world area must be at most 12% and each surviving component must lie at or within 32 pixels of the tap, measured against its bounding box. Require a second consistent settled capture. A transient highlight or inconsistent response stops the sweep as ambiguous. Persistent local feedback can still be unrelated to a successful interaction.
6. Stop after a persistent response unless the optional restore callback succeeds and a fresh capture verifies the baseline scene, visual evidence, and available state keys. Transitions, inventory or puzzle changes, and ambiguous changes always stop. Stop on cancellation, timeout, or executor error and return prior evidence. An interrupted tap can appear in the trace with no observed result.

## Regions and caching

Clustering uses Euclidean single linkage, with a default link distance of 165 pixels. The finder pads each cluster by roughly half a grid cell, enforces a 48-pixel minimum extent where the viewport permits it, clips to the viewport, and merges duplicate boxes. Distinct clusters may yield overlapping estimated boxes. The geometric center describes an estimate. The suggested tap is an observed responsive point nearest that center, and each region retains all supporting points.

The versioned JSON cache stores checked and responsive points per stable scene ID and hashed state and probe scope. The signature incorporates the caller's state key, observed inventory and puzzle keys, frame geometry, exclusions, candidates, and probe settings. Change the state key when meaningful state changes or call `invalidate(scene_id)` to clear that scene. Call `invalidate()` to clear the cache. Supply a state key only when it covers relevant game state. Without one, the finder probes without writing or reusing cache entries.

Complete sweeps reuse evidence without tapping. When a probe-count limit ends a verified sweep, subsequent calls with the same key resume at unchecked points. Results from unsafe or interrupted sweeps are returned to the caller without saving the new progress. The scene and baseline are checked before any cache read. For Member 2, use only a resolved `Observation.scene_id` and agree on which save identity and state revision govern the cache. The regions are estimates and can be mapped to the existing hotspot contract by a caller after deciding how to handle IDs, trust, and stale evidence.

## CPU evaluation

```sh
python -m pip install -e ".[vision,dev]"
python scripts/evaluate_hotspots.py --output runs/world01-hotspot-evaluation.json
python -m pytest -q tests/perception
python -m ruff check .
git diff --check
```

| Evidence | Evaluable screenshots | Annotated targets | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Genuine fixture taps | 0 | 0 confirmed | Pending | Pending | Pending | Pending | Pending |
| Synthetic interactions | 3 | 5 | 3 | 1 | 2 | 75% | 60% |

The genuine evidence audit found 50 fixture screenshots, 98 legacy hotspot annotations, 423 candidate interaction targets, and zero confirmed before/after tap pairs. Those static annotations cannot supply observed tap outcomes. Genuine precision, recall, and error counts remain pending.

The synthetic harness uses independently specified clickable regions and a fake executor. Estimated boxes match those regions one-to-one, highest IoU first, at IoU ≥ 0.30. The false positive is persistent local feedback at a non-target. One false negative falls between grid points. The other is unreachable after an inventory change stops the sweep. The JSON report includes the per-scenario trace, matches, and errors. These results describe the simulated scenarios only.

Future genuine evaluation needs baseline and settled after-images, original screenshot tap coordinates, a recorded outcome, and knowledge of which points were actually probed. Replay those pairs with the same guards and compare only against confirmed targets in the evaluated scope. The archived candidate layer can guide coverage review while confirmed outcomes are collected. Until then, blank or ambiguous frames, heavy animation, subtle or invisible state changes, and changes outside the viewport remain limitations.
