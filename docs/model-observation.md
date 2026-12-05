# Model-backed observations

The opt-in `qwen_dino` perceiver converts an Android screenshot or replay frame into the existing `Observation` contract. It uses `TwoStagePerceiver.predict(image)` directly. The standalone `TwoStagePerceiver.run(image_path, output_dir)` still writes the same prediction JSON and review overlay. The default Android, simulator, and vision configurations retain their existing perceivers.

## Configuration

Install `.[vision,qwen-dino]` and start from [configs/model_perception.yaml](../configs/model_perception.yaml). The `--check` command builds the perceiver without loading the model weights or contacting the phone.

```text
tricky-doors --config configs/model_perception.yaml --check
```

For observation, set `perception.options.scene_registry` to a JSON registry saved by [SceneIdentifier](scene-identity.md). Enroll trusted screenshots under their existing scene IDs. Where state or lighting changes are too large for a single exemplar, enroll additional independently verified views under the same ID. Use the uncropped landscape layout supported by the matcher.

For inventory, set `perception.options.inventory_templates` to a mapping from verified item IDs to lists of aligned slot crop paths. For example:

```yaml
scene_registry: local/world01-scenes.json
inventory_method: phash
inventory_templates:
  item_01:
    - local/verified-crops/bottle.png
```

Relative paths are resolved from the process working directory. The checked-in configuration contains no private references; an empty registry prevents observation. An empty template mapping allows observations when the visible strip has no detected occupied slots.

The example config selects `phash` based on the [fixture comparison](inventory-identity-evaluation.md). Use `template` to retain the RGB RMS approach. Configs that omit this option use `template`. IDs may be opaque and should remain fixed when updating the verified reference set.

## Observation behavior

- **World and UI.** World boxes use original screenshot pixels with exclusive right and bottom edges. Recognized labels map to conservative contract kinds. A box with unsupported label evidence carries `kind: unknown` and no label. HUD buttons are UI hotspots. The currency display and inventory strip remain in the standalone records as HUD geometry, and occupied slots are represented separately as inventory. A box center is a candidate coordinate.
- **Hotspot IDs.** IDs are scene-local keys derived from the kind, normalized label and rounded normalized box. Reordering detections leaves IDs stable. Changes to labels or box geometry can change the key. There is no persistent object tracking.
- **Scene identity.** The adapter returns only an ID resolved by the existing matcher. An empty registry, weak match, ambiguous match, or unsupported frame raises `ObservationUnavailable`. It never enrolls a frame automatically. The current agent stops if observation fails; it does not write the frame to memory or infer a transition from it.
- **Inventory.** Each detected occupied slot uses its center and a template-backed item ID. A hidden strip, unidentified occupied slot, repeated item ID, or invalid center stops the observation. The current world model replaces its inventory list each time. Publishing a partial list could turn missing evidence into false losses and later gains. This behavior still depends on the HUD detector finding the occupied slots and the verified template library covering them.
- **Source and confidence.** The source contains the analyzer and grounder model names. `confidence: 0.0` is the conservative sentinel for an uncalibrated observation-wide score. Individual grounder scores and scene similarity measure different things and remain outside this contract field.
- **Puzzle state.** Panel and type evidence remain available in the standalone output. Both contract puzzle fields are unset until there is a solver-ready extraction.

## Integration status

The fixture tests use actual screenshots, the scene matcher, HUD extraction and enrolled inventory crop matching with mocked Qwen and DINO backends. The replay test exercises the normal agent loop, executor and world model. The Task 4 comparison uses separate enrollment and evaluation screenshots. Independent visits and real-device use remain unverified.

Member 2 owns policy for continuing after a perception abstention and representing unavailable or partial inventory in shared memory. Member 5 owns live capture and tap verification, ADB alignment, and the solver handoff for validated board state. This adapter requires no changes to shared contracts.
