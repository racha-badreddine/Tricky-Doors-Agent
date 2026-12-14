# Model-backed observations

`configs/model_perception.yaml` opts into the `qwen_dino` perceiver. Its online mode starts with empty visual registries and automatically registers scenes and occupied inventory slots. It accepts Android screenshot bytes or replay frames and emits the existing `Observation` contract. The scene matcher expects the uncropped landscape 20:9 game layout, with up to 5% aspect-ratio deviation. The default Android, simulator, and vision configurations retain their existing perceivers.

Install `.[vision,qwen-dino]` and check the model config with `tricky-doors --config configs/model_perception.yaml --check`. The check constructs the perceiver without loading model weights or contacting a device.

## Online identity and checkpoints

- Scenes use the existing spatial scene matcher with the HUD and inventory masked out. A match clears the 0.62 similarity gate and leads the next candidate by at least 0.10. A well-supported revisit can contribute another exemplar, up to four. New exemplars must match the original anchor strongly. An unmatched detailed view starts a new identity hypothesis. It can be a changed view of a known room, a close-up, or a new room.
- Ambiguous and low-detail views receive provisional scene IDs. An exact repeat in the normalized, masked image reuses the provisional ID. Candidate IDs and scores are recorded for reconciliation. Perception never merges scene IDs automatically.
- Inventory uses grayscale perceptual hashes of normalized crops from the HUD's occupied-slot detector. The existing Hamming-distance limit of 10 and lead of four govern matches. Reliable matches survive slot changes and can reappear after a gap. New distinguishable crops take new opaque IDs.
- The whole strip is assigned at once. Conflicting claims use the distance lead and, when available, recent visual continuity in the same slot. Tied or low-detail crops can receive distinct provisional IDs; repeated frames reuse those IDs when the prior crop evidence permits it. Identical-looking physical items can be swapped without leaving visual evidence. Provisional IDs can change after a gap, and distinct IDs alone do not prove physical identity.

A perceiver instance owns one exploration registry. IDs include a randomly generated session namespace and a sequential counter within each identity type. Use a fresh perceiver for a new level or independent evaluation. By default the registry lives in memory. For restarts, set the following options within `perception.options`.

```yaml
identity_mode: online
identity_session_path: memory_store/world01-attempt-a-identities.json
resume_identity_session: false
```

Use a fresh path for a new exploration. An existing path is rejected unless `resume_identity_session` is explicitly enabled. On resuming, point to the matching checkpoint and, if also restoring world memory, use its corresponding snapshot. Use one active writer per checkpoint. The perceiver atomically saves both registries and their counters after validating an Observation. A failed frame does not consume IDs, change the committed registry, or carry same-slot continuity across the gap. Checkpoints preserve reference and provisional evidence. Short-lived item slot associations are kept in memory only. Call `save_identity_session(path)` for an explicit snapshot.

## Inventory visibility and the memory handoff

In online mode, read `ModelPerceiver.last_identity_evidence` immediately after `observe`. It exposes the returned scene resolution, candidate scene scores, and `InventoryEvidence`. The latter describes `visible_items`, `visible_empty`, `unavailable`, or `partial` inventory and includes item-level provisional status and candidate distances for visible slots.

- A visible, empty strip publishes an empty inventory list. A visible strip with observed slots publishes one item per slot, with current screenshot coordinates. A full strip with uncertain identity can still publish distinct provisional IDs and sets `identities_certain` to false.
- A hidden strip, incomplete slot coverage flagged by the detector, or invalid or duplicated slot geometry raises `ObservationUnavailable` with typed inventory evidence. No current item coordinates are emitted. Previously learned references remain. The present HUD detector is heuristic and cannot reliably identify every partial occlusion.
- `Observation.inventory` currently replaces the whole inventory in `WorldModel`, and feedback compares item IDs across frames. Member 2 needs an availability/completeness field and item-level provisional evidence carried through observation and feedback. Memory must retain previously known identities on unavailable frames, suppress unconfirmed gains and losses when identity is uncertain, and expose item actions only for reliable current coordinates. Member 2 also needs to decide how to reconcile scene candidates, preserve scene namespaces with world saves, and use provisional IDs in navigation or facts.

The contract's provenance and confidence are preserved. `confidence: 0.0` remains an uncalibrated aggregate sentinel. Hotspot boxes and visible slot centers use original screenshot pixels. Hotspot keys still depend on label and normalized geometry. The adapter only fills the puzzle fields when solver-ready extraction becomes available.

For supported visual profiles, the adapter now publishes validated Queens or sliding state and exposes geometry-only or incomplete evidence through `last_puzzle_extraction`. The existing inventory visibility gate still applies. [Visual puzzle state and solver handoff](puzzle-state.md)

Callers can opt into persistent hotspot association by supplying explicit history through `hotspot_history_provider`. The returned Observation keeps current boxes, and the side channel exposes association and reinspection evidence. [Cross-frame hotspot association](hotspot-history.md)

For a missed target, uncertain box, or reinspection candidate, call `ModelPerceiver.inspect_target` with a current screenshot and typed request. It shares the grounding backend and returns separate fresh evidence for the caller. [Targeted world-object inspection](targeted-inspection.md)

## Prediction reuse

Set `perception.options.prediction_reuse` in `configs/model_perception.yaml` to `"exact"` or `"near"`. The default `"off"` keeps the always-infer baseline available for comparison. With remote perception, set the option on the model server.

- Exact reuse requires the same current scene ID, screenshot dimensions, and decoded RGB pixels as the last inferred frame. Near reuse additionally accepts up to two intensity levels of difference in each 8-bit channel at every pixel. The comparison covers the full screenshot at native resolution, including the HUD. Puzzle views, close-ups, provisional scenes, and room predictions with puzzle or grid evidence require pixel equality.
- A hit skips Qwen and Grounding DINO and retains the inferred world hotspot IDs, labels, and boxes. Each frame still goes through scene resolution, HUD and inventory detection, inventory assignment, and puzzle extraction as applicable. Changes to HUD masks or history-based world hotspot IDs force fresh inference.
- A hit leaves the inferred reference frame unchanged. A successful miss replaces it, a failed observation discards it, and a new identity session starts with an empty cache. The cache lives in memory for one model perceiver instance.
- Run recorder observation JSON and remote observation responses include a `prediction_reuse` record with the outcome, reason, check time, pipeline time, and total time inside the model perceiver. Times are in seconds and pipeline time is zero on hits. Direct callers can read `last_prediction_reuse`.

The near threshold favors misses. HUD animations, compression changes, and any larger single-pixel difference trigger inference. Changes within two intensity levels per channel can still pass in an eligible room. Fixture tests exercise the gates with mocked model backends. Real-device hit rates and GPU latency savings remain to be measured.

## Hybrid inference

Set `perception.options.inference_mode` to `hybrid` on the model host. The default `qwen_dino` uses the original two-stage pipeline on cache misses. Both modes accept any `prediction_reuse` setting. With reuse set to `"off"`, hybrid evaluates eligible known rooms on every observation. With reuse enabled, a Phase 1 cache hit skips both models before hybrid selection.

Hybrid uses full inference for new and provisional scenes. For an eligible known room, it runs Grounding DINO Tiny on the current frame using the frozen World 01 v1 Colab prompts in their original order, batches of eight prompts, and box and text thresholds of 0.28 and 0.24. It uses the same resident model and processor as full inference and targeted inspection. The live HUD exclusions apply to both inference modes. [World 01 experiment protocol](experiments/world01-experiments.md)

An accepted generic prediction uses only current boxes. The hotspot matcher checks fresh detections against the scene's latest successful full observation. A previous name is retained only with a clear association and current label evidence for that name. Changes outside the overlap of corroborated boxes and the current HUD masks trigger full inference. A change covering more than 12% of the screenshot outside the HUD also triggers full inference, using the existing visual locality limit.

Known puzzle views, close-ups, missing references, geometry changes, insufficient or ambiguous matches, unexplained changes, and puzzle-like detections select or fall back to full inference so current puzzle semantics and extraction can run. Room references are in memory for the 16 most recently analyzed scenes and are rebuilt after reset or resume. The conservative gates can run both the generic and full passes on a single frame. Generic DINO has limited vocabulary and recall. Fixture tests cover the fallback paths, while real-device fallback frequency and speed remain to be measured.

The `inference` record in run JSON and remote responses contains the selected path (`qwen_dino`, `generic_dino`, or `cache_hit`), the selection reason, any fallback reason, and wall-clock backend timings in seconds. `dino_seconds` includes all DINO calls, and `generic_dino_seconds` isolates the generic attempt. Direct callers can read `last_inference`. Cache hits record zero model time.

## World bounding box filtering

Set `perception.options.box_filter.enabled` to `true` on the model host. The default is off for baseline runs. The filter works with either inference mode and any prediction reuse setting.

- The minimum width and height are each 0.3% of the corresponding screenshot dimension, rounded up. A strongly decoded collectible localized through a refinement or tile crop can use the 0.1% minimum. The screen-area cap is 40%. Strongly grounded structural objects can occupy up to 85%, and corroborated puzzle panels and regions can qualify through grid, panel, or close-up evidence.
- World duplicate suppression starts at IoU 0.80. It collapses same-label or alias duplicates, identical boxes with different labels, and overlapping cross-label boxes with weak evidence. Distinct decoded subjects with different boxes can survive high overlap. When directly supported labels disagree on identical boxes, the retained location becomes an unknown candidate.
- The filter requires decoded subject agreement to retain a name. An item kind additionally requires a grounding score of at least 0.45 and a structured small-object hint or localized crop. Candidates with weaker evidence stay available as unknowns. A fresh Generic DINO whole-frame label alone does not confer item kind.
- `inference.box_filter` records input and output counts, rejection and exception reasons, duplicate winners and IoUs, and label or kind downgrades. `reused: true` identifies a cache hit reporting earlier decisions. If hybrid tries Generic DINO and falls back, its filter decisions appear under `inference.generic_box_filter`.

Filtering precedes world hotspot association. Puzzle extraction continues to use the existing panel, cell, and piece evidence. HUD and inventory detection and on-demand targeted inspection follow their existing paths. [CPU archive replay](experiments/live-box-filter-evaluation.md)

## Position-based HUD protection

Set `perception.options.hud_filter.enabled` to `true` on the model host. The default is off for baseline runs. The option is independent of prediction reuse, hybrid inference, and world box filtering.

The detector uses bounded screen-relative searches for menu, hint, back, and the currency-plus shop entry. It localizes visible button chrome and uses nearby coin pixels to confirm the attached hint counter and coin bar. It reports passive UI for the counter, coin bar, inventory strip, and visually confirmed inactive controls. Inventory slots still come from the existing strip and occupancy detector. Supported geometry is the uncropped landscape phone layout, including 20:9 and compatible 19.5:9. Separate shop modal layouts and tablet layouts lack fixture validation.

A world box is rejected if its integer center is inside a protected HUD region or the union of the HUD regions covers at least 50% of the box. Configure the second rule with `overlap_fraction`. The union counts shared pixels once. Small edge overlap alone is allowed. World taps use the current protected regions, including verified or historical tap alternatives. Intentional back and inventory interactions still use their UI and slot coordinates.

Both inference paths mask current HUD zones before grounding and check proposals again before publishing them. Cache hits refresh the HUD and revalidate cached boxes. A layout change forces fresh inference. The existing matching interface screens world history against the current regions before it can supply an ID or reinspection target. On-demand inspection also checks request boxes, history, fresh detections, and proposed tap points against the current frame.

Run records and remote responses include `inference.hud_filter` with region geometry and spatial rejections. The corresponding `generic_hud_filter`, `cache_hud_filter`, and `hud_history` fields track discarded generic attempts, blocked cached boxes, and rejected history when applicable. A cache hit marks copied detection decisions with `reused: true`. Targeted inspection exposes `hud_rejections`, and callers of the standalone tap-candidate function can pass a list to collect its spatial decisions. [CPU replay and fixture results](experiments/positioned-hud-evaluation.md)

## Manually enrolled evaluation

Set `identity_mode: manual`, or continue using a legacy configuration with `scene_registry` or `inventory_templates`. This mode uses `SceneIdentifier` references and the existing RGB template or `phash` recognizer. In this mode, an unresolved scene, hidden strip, unknown item, or duplicate ID still causes abstention. The historical Observation smoke script explicitly selects manual mode. The standalone model predictions and frozen November evaluation retain their original format and scores.

```yaml
identity_mode: manual
scene_registry: local/world01-scenes.json
inventory_method: phash
inventory_templates:
  item_01:
    - local/verified-crops/bottle.png
```

Paths resolve from the process working directory. The manual scene file can hold multiple verified exemplars per scene. The optional model config selects `phash` for manual comparisons, and a direct caller omitting the method gets the original RGB template default.

## Validation scope

The autonomous fixture and agent replay tests start with empty registries. They use real screenshots and the actual scene matcher, HUD detector, and inventory hash matcher, with Qwen and DINO mocked. A tested replay observes an empty living-room inventory, enters the kitchen and assigns two new item IDs, then returns to the original living-room ID. No real-model or live-device exploration result is established by this change.
