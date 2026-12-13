# Targeted world-object inspection

`ModelPerceiver.inspect_target(screenshot, request)` inspects one screenshot on demand. It uses the same Grounding DINO instance as ordinary observation, including its configured thresholds and lazily loaded weights. It reuses the crop padding, box clipping and remapping, label checks, HUD masking, and proposal deduplication of the perception pipeline. The `inspect_target(pipeline, image, request)` function also accepts a Pillow image directly for callers with an existing `TwoStagePerceiver`. Neither path calls Qwen, captures a new screenshot, updates scene or item registries, or executes an action.

## Build a request

Supply a `HotspotFrame` for the current screenshot, including its scene ID, viewpoint, scene-state token, original dimensions, and observation step. A recent `last_hotspot_match.frame` already carries this information when the history hook is active. If constructing a frame yourself, establish its context using the current observation and navigation evidence. An opaque or provisional scene ID works directly. History must be from an earlier step with the same scene, viewpoint, and state, and a compatible viewport. Use the same chronological step convention for request and history after resuming a session.

```python
from tricky_doors.perception.targeted_inspection import InspectionBudget, InspectionRequest

# 1. Search for a missed object. An optional search_region can restrict the area.
named = perceiver.inspect_target(
    screenshot,
    InspectionRequest(frame, target="small gold key under the cabinet",
                      budget=InspectionBudget(max_calls=3)),
)

# 2. Refine the box of a currently visible hotspot.
refined = perceiver.inspect_target(
    screenshot,
    InspectionRequest(frame, target=hotspot.label, current_bbox=hotspot.bbox,
                      hotspot_id=hotspot.id),
)

# 3. Reinspect a missing hotspot from the history/reinspection interface.
record = reinspection.history
rechecked = perceiver.inspect_target(
    screenshot,
    InspectionRequest(frame, history=(record.current, *record.previous),
                      hotspot_id=record.hotspot_id),
)
```

The third request uses a compatible historical label as a prompt if it has one. A nameless region uses the fixed text prompts `object` and `small object`. The backend remains text-conditioned. Generic proposals are fresh model boxes with region-only evidence, and their precision and recall have not been measured. A historical box serves as a search hint and never appears in the result as a fresh detection.

## Budget and result

The default budget is **three DINO calls and five returned boxes**. Configurable ranges are zero to eight calls and one to ten returned boxes. The calls use short prompt batches, and the budget bounds call count rather than wall-clock latency. The search starts at the current box, then tries distinct compatible historical crops, newest first. A named query with no usable hint starts in the caller's search region or the current viewport. The pipeline applies its configured crop padding, 24 pixels by default, and maps all boxes back to original pixels. If the initial search finds nothing, the existing overlapping small-object tiles give a bounded fallback. It stops at the first tile with fresh evidence. A limited search can leave other regions uninspected.

Each candidate carries a current `HotspotSample` with its box, canonical label and kind when available, source and raw model score. It also carries the grounding record, optional persistent ID, and up to five tap candidates with provenance. Each attempt identifies the actual crop, prompts, and historical step when applicable. Detected HUD and inventory areas are masked along with conservative bottom and top-right exclusions. Geometry and label filters reject HUD proposals. Current neighbor boxes can block association and candidate tap points.

| Status | Meaning |
|---|---|
| `found` | One fresh proposal survived the completed search. Check its label evidence and ID separately. |
| `ambiguous` | Multiple distinct proposals survived, or a supplied neighboring hotspot conflicts with the only candidate. No persistent ID is assigned. |
| `not_found` | The planned search finished without a fresh proposal. The target may still be present. |
| `budget_exhausted` | The call limit prevented the planned search from finishing. Any returned fresh boxes have no persistent ID. |
| `incompatible_history` | The request relied on historical hints that could not be used. When an explicit target or current region can still be used, the result records the rejected history as a reason. |
| `invalid_request` / `backend_error` | The request or screenshot cannot be used, or the backend failed. An error can preserve earlier fresh boxes in the same request, without assigning an ID. |

When a single target-supported candidate survives, the cross-frame matcher can recover the supplied historical ID. A conflicting known historical label blocks ID reuse. Same-frame refinement without history requires IoU of at least 0.55 with the supplied current box. Generic proposals, competing detections, and incomplete searches leave identity unconfirmed. Model scores and these gates are heuristic evidence.

## Planner handoff

Select an action only after checking the status, fresh geometry, and target evidence. Treat current-center and historical-box alternatives as unverified. To prioritize a previously verified point, supply it as `TapPointEvidence` in the same action context. The inspection only carries verified points into candidates with a supported persistent ID. Pass attempted points under the current action context so a failure under a different item or state does not permanently rule out the coordinate.

Member 2 still owns accepting current evidence into memory and maintaining history. The planner still owns choosing a target and point. If it elects to use a candidate, the existing executor accepts original screenshot pixels in `Action.xy` and can use the observation dimensions for stale-frame checks. Capture and inspect again when the frame or state changes. No planning, routing, memory storage, or execution behavior is changed here.

Tests use real saved game screenshots with mocked grounding responses. They cover named search, padded refinement, compatible and nameless reinspection, small-box fallback, call limits, HUD filtering, tap provenance, and ordinary autonomous observations after targeted calls. No real-model inference or device taps were run for this change.
