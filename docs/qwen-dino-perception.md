# Qwen and Grounding DINO screenshot perception

The CLI defaults to the existing Florence-2 baseline. Select `--backend qwen-dino`
for the two-stage pipeline and use a separate Python environment for each backend.
The two extras pin different versions of Transformers.

```sh
python -m pip install -e ".[qwen-dino]"
python scripts/run_perception_demo.py --backend qwen-dino --retry-missed 2 --image screenshot.jpg --output-dir runs/qwen-dino/demo
```

The CLI writes `prediction.json` and `annotated.png`. It takes the screenshot as
its only scene input. Cyan outlines show world detections, purple outlines show
UI detections, amber outlines show occupied inventory slots, and green outlines
show the accepted grid panel and cells. Yellow markers show unverified tap candidates.
Coordinates are full screenshot pixels with
exclusive right and bottom edges.

## Model stages and output

- `SceneAnalyzer` takes the RGB screenshot. `QwenSceneAnalyzer` returns a
  validated JSON description, view type, foreground and background object lists,
  UI objects, visible puzzle hints, and possible interaction targets. These
  semantic suggestions are retained even when grounding returns no box.
- `Grounder` takes an RGB image and noun phrases. `GroundingDinoBackend` uses the
  Qwen phrases to ground world objects on the relevant region. It retains DINO's
  returned score and decoded label, alongside the requested phrase and crop
  bounds for single-prompt passes. A missing score is `null`, and every tap
  candidate has `tap_verified: false`.
- A close-up or puzzle with a valid foreground region uses a padded crop.
  Fullscreen puzzles and ordinary room views use the full frame. When a modal
  view's region is unresolved, a panel that passes the 3×3 geometry check can
  supply the crop. Otherwise world grounding abstains. Qwen's region is
  approximate. Room views ground both visible object lists. In close-ups and
  puzzles, background objects remain in the scene description while grounding
  uses the foreground list.
- A screen-relative HUD profile searches for visual evidence of menu, hint,
  back, currency, plus, and inventory chrome. It reports visibility and masks
  detected regions before world grounding. DINO receives no full-frame UI
  prompts. Occupied slots have geometry and an unknown item identity. Their
  evidence has no model confidence. `--exclude-ui X1 Y1 X2 Y2` adds masks in
  original screenshot pixels for other layouts. The profile targets the
  game's landscape HUD and does not discover arbitrary layout changes.
- Qwen's `small_objects` entries and concrete small-item mentions from the
  description and hints produce individual grounding prompts. An identified
  parent supplies a padded search region. `--retry-missed 2` allows up to two
  small candidates to be re-grounded in six overlapping tiles when a pass
  misses, is weak, or yields multiple boxes. The JSON records every prompted
  crop and every unlocalized candidate. Separate returned locations remain
  available as candidates, even when one later proves to be a false positive.
  Candidates tied only to background objects stay in the audit when a puzzle
  or close-up limits grounding to the foreground.
- `--crop-padding` sets the extra context in screenshot pixels. `--refine 3`
  re-runs DINO for up to three of the smallest first-pass world detections. It
  keeps a same-class crop result when it overlaps the seed and satisfies the
  same foreground and UI checks. The output retains the first-pass box on
  accepted replacements. Refinement starts from detected boxes, so a missed
  object supplies no crop seed.
- The 3×3 prototype checks the DINO panel and repeated cell detections against
  an axis-aligned grid. It checks up to three panel candidates and emits row
  and column indices only when one panel supports nine distinct, regularly
  spaced cell detections. When Qwen names a puzzle panel or similar control
  without supplying a grid hint, DINO probes that panel for square buttons.
  Perspective, missing cells, and ambiguous panels can cause it to abstain.
- World suppression uses normalized class aliases and a 0.55 IoU threshold,
  or at least 90% containment with a smaller-to-larger area ratio of at least
  0.50 (0.40 across small-object passes). The higher raw DINO score wins. Grid cells retain a distinct suppression
  rule and spatial validation so separate controls can survive.

The demo output is separate from the shared `Observation` contract. Stable
scene identity and interaction verification remain responsibilities of the
agent integration. See the [M2 mapping in the Florence guide](model-perception-baseline.md#m2-mapping).

## Free GPU Colab

Use the source archive commands in the [Florence setup guide](model-perception-baseline.md#google-colab)
to upload the current Python source and the three comparison images. In a fresh
Colab session select **Runtime → Change runtime type → T4 GPU** when available.
The two-stage run uses FP16 Qwen weights on CUDA and releases Qwen before loading
DINO. Qwen's checkpoint is about 7.5 GB on disk, and DINO Tiny is about 689 MB.
A 16 GB T4 is the intended configuration with the 1,280 visual-token cap.
These are sizing estimates. CUDA memory has yet to be measured locally.
[Qwen model card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3) ·
[DINO model card](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) ·
[Colab GPU availability](https://research.google.com/colaboratory/faq.html#resource-limits)

Run the upload, extract, and `%cd` lines from the Florence guide. Install the
two-stage extra in place of the Florence extra, then check CUDA.

```python
%pip install -e '.[qwen-dino]'
```

```python
import torch

assert torch.cuda.is_available(), 'Select a Colab GPU runtime.'
print(torch.cuda.get_device_name(0))
```

```bash
%%bash
set -e
images=fixtures/screenshots/world01
python scripts/run_perception_demo.py --backend qwen-dino --device cuda --retry-missed 2 --image "$images/living_room/aquarium/three_chips_in_inventory.jpg" --output-dir runs/qwen-dino/aquarium
python scripts/run_perception_demo.py --backend qwen-dino --device cuda --retry-missed 2 --image "$images/kitchen/microwave_keypad/nine_button_panel.jpg" --output-dir runs/qwen-dino/keypad
python scripts/run_perception_demo.py --backend qwen-dino --device cuda --retry-missed 2 --image "$images/kitchen/overview/fridge_closed.jpg" --output-dir runs/qwen-dino/kitchen
```

```python
import json
from pathlib import Path
from IPython.display import Image, display

for folder in sorted(Path('runs/qwen-dino').iterdir()):
    result = json.loads((folder / 'prediction.json').read_text())
    print(folder.name, result['view_type'], result['grounding_scope'], result['scene_description'])
    print('World', len(result['detections']), 'UI', len(result['ui_detections']), 'Grid', result['grid_geometry']['status'])
    display(Image(filename=str(folder / 'annotated.png')))
```

For an optional crop-pass comparison, repeat the same commands with `--refine 3`
and a different output directory. Run Florence in a separate environment or
fresh Colab session using the [baseline commands](model-perception-baseline.md#google-colab).
Review the aquarium key and tank, keypad panel and individual cells, and kitchen
appliances and HUD. Report wrong labels and missing objects alongside any gains.

## Quantitative #40 evaluation

Run the evaluator after creating saved predictions in separate output trees.
It reads the labels independently of inference and scores only screenshots
present in every supplied run.

```sh
python scripts/evaluate_perception.py --predictions florence=runs/perception --predictions qwen=runs/qwen-dino --output runs/metrics.json
```

For a full dataset run, apply each backend to every JPEG under
`fixtures/screenshots/world01/`, using a unique output directory for each
relative image path. Run the backends in their separate environments. The
evaluator joins on the original screenshot path inside each prediction and
lists missing screenshots. Unrun screenshots do not count as misses.

- World truth uses `objects` without row and column indices. Indexed objects
  are puzzle cells. Inventory uses `inventory_detections` and UI uses
  `ui_elements`. The evaluator routes flat Florence output only when a label
  explicitly names a fixed HUD role. Remaining Florence detections are world
  predictions, so it receives no credit for dedicated cell or inventory output.
- Semantic matching uses exact lowercased, separator-normalized names with
  [explicit aliases](../scripts/evaluate_perception.py). World truth can match
  its stable ID or a specific kind. Broad kinds such as `container` and
  `appliance` do not authorize a semantic match. Inventory uses item identity.
  Puzzle cells require the correct row and column as well as the label.
- Geometry metrics drop the label requirement and retain puzzle indices. Both
  modes require IoU of at least 0.50 by default and match one box per annotation
  greedily by decreasing IoU with stable ordering for ties. Precision and recall
  are micro-averaged counts. Mean IoU averages the matched pairs. Empty
  denominators are `null`.
- Complete and partial layers are scored against their visible annotations.
  Partial-layer precision is relative to the reviewed annotations, so an
  unannotated visible detection can count as a false positive. The report also
  includes complete-only aggregates. Occluded and unreviewed layers are
  skipped, as are cell layers with no indexed truth. Unknown inventory and
  unknown-object identities are eligible for geometry only. Each frame includes unmatched annotations,
  false positives, competing matches and overlapping label conflicts.

### Three-view results with real models

Florence-2, Qwen2.5-VL and Grounding DINO ran with their pinned pretrained
weights on CPU. Florence reproduced the prior artifacts byte-for-byte. For the
revised run, fresh Qwen responses at 640 visual tokens were saved and passed to
real DINO with padding 24, box threshold 0.30, text threshold 0.25, and two
small-object retries. The report is `runs/perception-v2-metrics/summary.json`.

| Category at IoU ≥ 0.50 | Florence precision / recall / mean IoU | Prior Qwen+DINO | Revised Qwen+DINO |
| --- | --- | --- | --- |
| World, semantic | 12.8% / 54.5% / 0.686 | 15.6% / 45.5% / 0.784 | 16.3% / 63.6% / 0.768 |
| UI, semantic | — / 0% / — | 0% / 0% / — | 100% / 100% / 0.837 |
| Inventory occupancy, geometry | — / 0% / — | — / 0% / — | 100% / 100% / 0.742 |
| Puzzle cells, semantic and indexed | — / 0% / — | 100% / 100% / 0.849 | 100% / 100% / 0.843 |

Revised world scoring produced 7 matches, 36 unmatched predictions and 4
missed annotations. Inventory identity remains unassigned. Its semantic score
was 0 of 10 matches. The full two-model run covered three of the 50 fixtures.

**Visual review.** The inventory strip stayed in the bottom HUD in all three
overlays. In the aquarium, the DINO `small key` box `[638, 394, 674, 423]`
matched the key at 0.765 IoU with raw confidence 0.364. Two other key boxes
landed on tank scenery, and the lid was missed. The keypad retained all nine
separate buttons. A candle suggestion tied to the background desk stayed in
the audit without a foreground grounding call. In the kitchen, suppression
removed 13 duplicates and 30 world proposals remained, including overlapping
cabinet and appliance boxes. The sink, faucet, and cup group did not match at
the evaluation threshold, and the utensil rack still received a `chair` label.

### HUD-only coverage across all 50 screenshots

Running the pixel HUD and inventory-slot detector alone on the full fixture
set gave these scores at IoU ≥ 0.50. This pass measures HUD geometry and
visibility independently of the two pretrained stages.

| Category | Precision | Recall | Mean matched IoU | Matches |
| --- | ---: | ---: | ---: | ---: |
| UI roles and boxes | 99.6% | 79.9% | 0.837 | 259 / 324 |
| Occupied inventory slot geometry | 100.0% | 100.0% | 0.747 | 157 / 157 |

The UI denominator includes reviewed dialog, message, and puzzle-specific
controls outside the six core HUD roles. Slot detection reports occupancy and
geometry, with unknown item identities. The full 50-image run did not run Qwen
or DINO. To reproduce the HUD-only pass, call `inspect_hud` for each source JPEG
and score prediction JSONs with its `ui_detections` and `inventory_detections`
records, an empty `detections` list, the source `image`, and its `image_size`.

## Prior two-stage CPU comparison

Both pretrained checkpoints ran locally with PyTorch 2.7.1 and Transformers
4.57.3. The run used `--device cpu --visual-tokens 640` and the default DINO
thresholds without the optional crop pass. The review compared the screenshots
and overlays by eye. After the room-routing and panel-probe changes, real DINO
re-grounded the three screenshots using the Qwen responses saved from their
original runs. The updated artifacts are under `runs/qwen-dino-eval/`.

| Screenshot | Improvement over Florence-2 | Visible failures |
| --- | --- | --- |
| Aquarium | Qwen mentioned the key in its puzzle hints, and DINO boxed the foreground tank. Florence's detection boxes covered background furniture. | Qwen classified the close-up as a room, so grounding also covered background furniture. The key was absent from its object prompts and has no box. DINO also boxed the overlay frame and mislabeled large regions as inventory UI. |
| Microwave keypad | The panel probe used Qwen's `puzzle panel` description to locate the foreground, recover all nine cells, and exclude the inventory tray from world detections. Florence labeled the panel `remote control` and emitted no cell boxes. | Qwen called it a room, supplied `center` instead of a region, and omitted the grid hint. DINO's UI pass mislabeled the panel as inventory and HUD buttons. |
| Kitchen overview | Re-grounding localized the microwave, fridge, stove, cutting board and table. It avoided Florence's `chair` box on the inventory tray and put HUD boxes in the UI output. | The utensil rack was labeled `chair`, the sink acquired two partial boxes, and most of the frame was labeled `inventory bar`. Qwen's missing-bread hint had no visible support. |

## Detector diagnostics against Florence

The following qualitative comparison uses real DINO Tiny CPU inference with
manually supplied phrases to isolate the detector and grid geometry. These
diagnostics are separate from full Qwen-to-DINO inference. No golden
annotations were loaded.

| Screenshot | Florence-2 | DINO Tiny with manual prompts |
| --- | --- | --- |
| Aquarium | The caption named the tank, but its boxes covered only background furniture. The key was missed. | `aquarium` boxed the foreground tank and also its overlay frame. `gold key` landed on an inventory bottle. The actual key was missed. |
| Microwave keypad | The whole panel was labeled `remote control`, with no individual buttons. | `keypad` located the panel and also misidentified the inventory tray. `square button` recovered all nine cells from the true panel crop, and the geometry check rejected the false panel. |
| Kitchen overview | Found several large appliances, with overlapping boxes and a `chair` box on the inventory tray. | `microwave oven`, `refrigerator`, `sink` and `cup` localized visible targets. Two `sink` boxes split across the basin. The four supplied phrases restrict coverage, so the smaller detection set does not establish an overall precision gain. |

A separate `microwave oven` crop check kept the detection and remapped it
from `[864, 106, 1000, 194]` to `[866, 107, 999, 193]` after the second pass.
That confirms the crop path on real DINO output. Box accuracy was not measured.
