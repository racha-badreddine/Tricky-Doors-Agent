# Cross-frame hotspot association

The matcher consumes current detections and a snapshot of caller-owned history. TwoStagePerceiver still deduplicates boxes within each frame. Cross-frame association runs afterward and only changes the ID assigned to a current box. Neither the matcher nor the model adapter keeps durable hotspot history.

## History input and association

`HotspotContext` carries the exact scene ID, viewpoint and scene-state token. A state token describes visual conditions that keep the hotspot geometry and action evidence applicable. A cabinet opening or a modal overlay can require a new state token even when the underlying scene ID stays the same. Opaque and provisional scene IDs are accepted as given. The matcher never reconciles two different scene IDs.

`HotspotFrame` carries the context, the observation step, and `ScreenGeometry` with the screenshot dimensions and optional game viewport. It can also carry HUD and other excluded rectangles in original pixels. For each persistent ID, `HotspotHistory` contains the latest `HotspotSample` and a tuple of earlier samples. Each sample retains its own box, frame, label, kind, detector source and raw score. Use a monotonically increasing step within the exploration. The default uses the latest box plus the previous three by step. `HotspotMatchConfig.previous_limit` can use a deeper history when supplied.

The current and historical context must match exactly, historical steps must precede the query, and viewport aspect ratios must agree within 2%. The caller establishes that the declared viewports represent the same content. Positions are compared in viewport-relative coordinates, so letterbox offsets and resolution changes can be accounted for. The latest historical sample must pass compatibility. Earlier incompatible samples are ignored.

### Default score and gates

- Equal kinds are eligible. A world kind can also pair with `unknown`. UI only pairs with UI.
- Reject pairs with center distance greater than 0.075 in normalized coordinates, either side shorter than 33% of its counterpart, or aspect similarity below 0.55. Require IoU of at least 0.25 or close centers. Close centers are at most 0.025 apart with each axis offset at most 35% of the larger corresponding side.
- Pair score is `0.46 × IoU + 0.32 × (1 − center_distance / 0.075) + 0.08 × (size_similarity + aspect_similarity) + 0.06 × canonical_label_agreement`. Size similarity is the least ratio between corresponding sides. Aspect similarity is the smaller of the two aspect ratios divided by the larger. Unknown labels receive zero label credit.
- A history must have a latest sample with score at least 0.40 or two samples at or above 0.52. Its aggregate is the best pair score plus `0.08 × second_best × (1 − best)`, capped at 1. A match requires aggregate at least 0.52 and a lead of at least 0.08 on both the current-detection and historical-ID sides. Near-threshold alternatives can contest a lead. Ties and competing claims can cause abstention. The score is a heuristic.

`match_hotspots(frame, detections, history)` returns one association per detection in input order, each with its current sample and `matched`, `unmatched` or `ambiguous` status. A match carries the persistent ID. Unmatched and ambiguous detections remain current detections. Compatible historical records without an accepted match appear separately in `reinspection`. Reinspection means a future frame might clarify visibility or identity. Memory should avoid treating a miss as disappearance or reinserting its old geometry as current.

## Member 2 handoff

1. Store samples by exploration, exact scene ID, viewpoint, state, and persistent hotspot ID. Retain the latest and individual previous boxes with their frame dimensions and steps. Keep an ID associated with multiple contexts only when memory has its own evidence for that relationship.
2. After building the model perceiver, set `perceiver.hotspot_history_provider` to a callable accepting `HotspotHistoryQuery`. The query gives the resolved scene ID, current frame geometry, step, and predicted view type as a hint. Return `HotspotHistoryInput(context, records)` only when the current viewpoint and state can be established. Return an empty record tuple to collect current samples for a new context. Return `None` when context is uncertain. The adapter rejects a response for another scene. For resumed sessions where the agent resets its step counter, supply the chronological `session_step` in the response. This leaves the shared Observation step intact.
3. After a successful `observe`, read `perceiver.last_hotspot_match`. Zip its associations with `Observation.hotspots` in order. For a match, append `association.current` to the persistent ID's history and make that sample the latest geometry. For unmatched detections, decide whether to create a new record. Keep ambiguous IDs separate pending reconciliation. Retain reinspection records outside the current hotspot list. The side channel describes the latest successful call and clears when the next call begins.
4. For an accepted association, look up the pre-observation history by `association.hotspot_id` and pass that snapshot and `association.current` to `generate_tap_candidates`. The older snapshot supplies prior boxes. Include other current hotspot samples as neighbors when available.

Without a provider, the adapter continues to emit its existing frame-derived IDs and skips matching. The hook and the standalone matcher both work without model weights or a memory implementation when given samples directly.

## Example

```python
from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.hotspot_history import (
    HotspotContext, HotspotFrame, HotspotHistory, HotspotSample, match_hotspots,
)
from tricky_doors.perception.tap_candidates import TapPointEvidence, generate_tap_candidates

context = HotspotContext("scene_demo", "overview", "closed")
geometry = ScreenGeometry((1000, 600))

def cabinet(step, box):
    return HotspotSample(HotspotFrame(context, geometry, step), box, "container", "cabinet")

history = HotspotHistory("cabinet_17", cabinet(3, (100, 100, 200, 180)), (
    cabinet(2, (102, 102, 205, 185)),
    cabinet(1, (97, 99, 195, 175)),
    cabinet(0, (102, 101, 200, 180)),
))
current = cabinet(4, (140, 125, 180, 165))
(association,) = match_hotspots(current.frame, [current], [history]).associations
# association.hotspot_id == "cabinet_17"
# association.current.bbox == (140, 125, 180, 165)

candidates = generate_tap_candidates(
    current, history, action_context="tap:cabinet_17",
    verified=[TapPointEvidence(history.current.frame, (112, 144), "tap:cabinet_17")],
)
```

The illustrative output starts with `(112, 144)` from a supplied verified success, `(160, 145)` from the current center, and `(151, 141)` from shared overlap. It also includes `(146, 137)` from a historical center and `(120, 140)` from a portion of a historical box outside the current box. Every candidate reports its source steps and the steps whose boxes cover the point.

By default the helper returns up to five original-pixel points at least six pixels apart. Verified successes for the supplied action context rank first, then geometric support and provenance. The helper clips no invalid coordinates. It filters frame and viewport bounds, current neighbor boxes, and, for world targets, provided HUD/inventory exclusions plus conservative bottom-sixth and top-right masks. Historical alternatives use individual boxes and their intersections with the current or other supported boxes. Center and overlap evidence alone does not verify clickability.

The planner still needs to choose a candidate and supply a target-specific action context incorporating meaningful state and item evidence. It should pass only attempts from the current action context, so a failed interaction can be reconsidered in a different context. The executor already accepts explicit screenshot coordinates in `Action.xy`. Integration needs to carry the observation geometry for stale-frame checks and feed verified outcomes back to memory. Only candidates tied to a current detection are suitable for this interface.

## Offline evidence

Run `python scripts/evaluate_hotspot_history.py` from the repository root with the package installed. It prints the fixture and synthetic metrics separately. The fixture cohort uses original clear box annotations for repeated objects in the lit living-room overview, aquarium housing and door-lock housing. Existing correspondence IDs serve as truth. The matcher receives opaque history IDs, boxes and annotation class labels. History is supplied from earlier reviewed frames. This measures association on annotated boxes and does not measure detector recall or an autonomous tracker end to end.

| Evidence | Association precision | Association recall | Consistent tracks | False merges | False splits | Unassigned | Ambiguous |
|---|---:|---:|---:|---:|---:|---:|---:|
| Repeated fixture annotations | 24/24 | 24/25 | 14/15 | 0 | 1 | 1 | 0 |
| Synthetic cases | 3/3 | 3/4 | 3/4 | 0 | 1 | 2 | 1 |

Precision counts correct accepted IDs over all assignments. Recall counts correct accepted IDs over expected recurring detections. A track is consistent when all its evaluated revisits recover the same expected ID. Wrong assignments count as false merges. Missed or wrong expected IDs count as false splits. Unassigned includes legitimate new detections and ambiguous abstentions. The fixture miss was the door-lock handle, whose annotated bounds changed from `(735, 143, 1004, 376)` to `(734, 143, 1042, 243)`. The synthetic false split is a deliberate geometric tie. The evaluator executes no taps.
