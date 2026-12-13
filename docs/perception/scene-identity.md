# Scene identity from a frame (#43)

`SceneIdentifier` identifies a recognizable rendered view within one game or world. A room overview, a meaningful close-up, and a separate puzzle board each get their own ID. Inventory, HUD, lighting, minor animation, object collection, and dialogs keep the underlying ID when there is enough evidence to recognize the view. A large occlusion can leave the scene unresolved. IDs name entries in a persistent registry. Exact screenshot identity, visit identity, and room grouping are separate concepts.

## CPU matcher

The matcher converts the frame to grayscale at 320 × 144 and computes locally normalized intensity and signed Sobel gradients over aligned tiles. It excludes the bottom sixth for the inventory and navigation HUD and masks the top-right 10% × 8.3% for the currency controls. The profile assumes the uncropped, landscape 20:9 layout recorded by #40 and accepts a 5% aspect-ratio deviation. It uses screen-relative regions so a resolution change keeps the same profile.

For each exemplar, the matcher compares corresponding tiles. It downweights flat tiles, trims a fraction of the lowest tile scores to allow localized differences, and gives the center extra weight to separate close-ups from shared backgrounds. Local normalization helps with global light changes. Aligned layout preserves viewpoint information and keeps the method lightweight at the cost of sensitivity to camera shifts and large overlays.

The best exemplar represents each ID. The default similarity gate is 0.62 and the best ID needs a lead of at least 0.10 over the runner-up. A score is a similarity, not a calibrated probability. An empty registry returns `empty_registry`, weak evidence returns `unknown`, and a tight lead returns `ambiguous`. These statuses carry no ID. Registry entries are created only by explicit enrollment.

## API and Member 2 handoff

```python
from pathlib import Path

from tricky_doors.perception.scene_identifier import SceneIdentifier

registry = SceneIdentifier()
scene_id = registry.register(Path("trusted-room.jpg"))
registry.register(Path("trusted-room-variant.jpg"), scene_id)
registry.save(Path("scene-registry.json"))

registry = SceneIdentifier.load(Path("scene-registry.json"))
match = registry.identify(Path("current-frame.jpg"))
if match.scene_id is not None:
    # Use this string as PartialObservation.scene_id (or as a hotspot cache key).
    print(match.scene_id)
```

An explicit ID can be supplied during manual enrollment when one already exists. The registry also accepts encoded bytes, Pillow images, and uint8 grayscale/BGR/BGRA arrays. It persists the ID, exemplars, and matcher gates. The world model indexes observations by the exact `Observation.scene_id` string. The opt-in model adapter supports online registration and exposes provisional IDs and candidate matches through its perception-side evidence. Manual evaluation continues to abstain when the matcher cannot resolve a scene. Use a resolved ID for a shared hotspot cache. [Model-backed observations](model-observation.md)

### Open questions for Member 2

- Who owns the registry lifecycle and the ID namespace across world changes, save slots, and agent restarts?
- Should unresolved frames defer the world-model update, or can the caller reuse the last ID when independent navigation evidence confirms no transition?
- Should a room overview and its close-ups remain peer `scene_id` records, with room grouping owned separately by the world model?

For #42, use the resolved ID as a cache key. Tap verification and whether a cached hotspot is still visible in the current state remain decisions for the hotspot caller.

## Evaluation protocol

The input is the 50 original World 01 JPEGs and the human-reviewed fixture `scene_id` and view metadata. The matcher receives only image pixels. Scene groups are disjoint between calibration and evaluation. Calibration uses the kitchen microwave, keypad, and refrigerator and the living-room overview and rug corner. The other 16 scene IDs are held out. In each group, enroll one reference per ID. The predeclared reference rule puts a plain view before filenames tagged dark, instructions, message, pickup, or preview and before item-popup and item-preview view types, then breaks ties by path. Every other image becomes a query. Singleton scene IDs supply distractor references only.

The gates were fixed on calibration before running evaluation. The strongest wrong reference in calibration scored about 0.600. The 0.62 gate rejects it when the correct reference is absent. The 0.10 lead protects against similarly strong candidates. The held-out results below use those gates.

Each query is compared against all references in its split. The pair with the true reference is positive. Every other query/reference pair is negative. Assigning the wrong ID counts as a false merge and a false split. An abstention counts as a false split only. A separate open-set check repeats the queries with the true reference removed.

The fixtures have no visit IDs, so these results measure cross-frame and cross-state matching within one archive. They do not establish independent-visit accuracy or generalization to another world. Instructions and pickup dialogs retain their underlying fixture IDs, but the extent of occlusion makes some of those matches uncertain from pixels alone. The fixture labels are used as supplied.

## Results

OpenCV 5.1.0, NumPy 2.5.4. The full confusion matrices, pair scores, reference paths, and failure records are in `runs/world01-scene-identity.json`.

| Split | Frames | References | Queries | Positive / negative pairs | TP | FP | FN | TN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Calibration | 14 | 5 | 9 | 9 / 36 | 6 | 0 | 3 | 36 | 100% | 66.7% |
| Held out | 36 | 16 | 20 | 20 / 300 | 17 | 0 | 3 | 300 | 100% | 85.0% |

The held-out confusion matrix below shows all nonzero cells. The diagonal column counts assignments to the row's scene ID. All off-diagonal assignments and the ambiguous column were zero. Six held-out IDs enrolled as distractors with zero queries. Each split has one room overview label. Cross-room fixture comparisons therefore include close-ups or other views, and the distinct-overview check is covered by synthetic unit tests.

| True scene (without the `world01_` prefix) | Assigned same ID | Unknown |
| --- | ---: | ---: |
| kitchen_overview | 0 | 1 |
| kitchen_under_sink | 2 | 0 |
| living_room_aquarium | 1 | 0 |
| living_room_chessboard | 1 | 1 |
| living_room_colored_chip_board | 0 | 1 |
| living_room_door_lock | 1 | 0 |
| living_room_fireplace | 4 | 0 |
| living_room_fuse_panel | 3 | 0 |
| living_room_sofa_pillows | 1 | 0 |
| living_room_window_box | 4 | 0 |

The open-set check gave zero false merges. All nine calibration queries and all 20 held-out queries returned unknown when their true reference was removed.

| Held-out false split | True reference score | Visible difference |
| --- | ---: | --- |
| `kitchen/overview/fridge_open_bin_visible.jpg` | 0.422 | The fridge and sink cabinet are open and the room landmarks are vertically offset from the reference. |
| `living_room/chessboard/instructions.jpg` | 0.430 | The instructions cover the playing grid and pieces visible in the active reference. |
| `living_room/colored_chip_board/instructions.jpg` | 0.366 | The instructions cover much of the board, including the lower sockets. |

Calibration also abstained on the open microwave door, magnet-on-rope pickup, and magnet preview. The matcher recognized the dark living-room overview against a lit reference in calibration. The misses reflect the one-reference protocol. A caller can explicitly enroll a verified alternate view under the same ID.

## Reproduce on CPU

Run from the repository root.

```sh
python -m pip install -e ".[vision,dev]"
python scripts/evaluate_scene_identity.py --output runs/world01-scene-identity.json
python -m pytest -q tests/perception
python -m ruff check .
git diff --check
```

`--split calibration` restricts scoring to the calibration groups and allows `--threshold` and `--margin` overrides. `--split evaluation` uses the fixed defaults. The OpenCV-dependent unit tests are enabled when the existing vision extra is installed.
