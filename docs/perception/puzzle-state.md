# Visual puzzle state and solver handoff

Recognition runs on the current screenshot before extraction. It publishes an active `puzzle_kind` even when the extractor returns `geometry_only`, `incomplete`, or `unsupported`. Only a validated `ready` result supplies `puzzle_state`. A finished numbered board clears the active puzzle fields and keeps the completion evidence in telemetry.

The sliding-block profile looks for strong repeated horizontal and vertical tracks at a common pitch and a prominent area with aligned elongated rectangles. The rectangles need continuous borders and weaker internal seams than the surrounding grid. A relatively distinct block supports recognition across palettes. Scene descriptions of movable blocks, a target, or an exit can corroborate partial visual evidence. Instruction overlays suppress recognition. `sliding_block` is an unsupported family. `sliding` remains the numbered-tile family.

Puzzle telemetry is under `inference.puzzle` in local and remote observations. It carries the family, categorical confidence, recognition reason, evidence, recognition duration, and extraction status and reason. Recognition and extraction use the current screenshot on cache hits. A recognized puzzle limits prediction reuse to exact frames, including when the model described that frame as a room.

`extract_puzzle(image, PuzzleEvidence(...))` accepts a current Pillow screenshot and a family cue. The evidence can include a current panel region in original pixels, current grounded keypad boxes, or current grounded queen boxes. Runtime extraction uses pixel evidence and those visual hints. Fixture annotations and simulator boards are used only to check results in tests.

The result carries the family, validation status, reason, and provenance. When geometry is available, `layout` contains row and column counts and each cell's row-major index, original-pixel center, and boundary quadrilateral. Checkerboard colors and marker candidates are separate evidence. A visible center supplies a possible input coordinate. It establishes no tap outcome.

| Status | Meaning |
|---|---|
| `ready` | Current logical state and all coordinates satisfy the existing solver schema. |
| `geometry_only` | The visible board can be localized. A required logical field, valid starting state, or registered solver is unavailable. |
| `incomplete` | Geometry, tile values, or another required constraint could not be verified. |
| `unsupported` | The family or rules lack a compatible extractor. |
| `finished` | A recognized sliding board is already solved. The state is diagnostic and the adapter leaves the solver fields unset. |

## Supported visual profiles

**Queens.** OpenCV checkerboard corners feed a perspective transform. The extractor checks residuals, frame bounds, alternating light/dark evidence, and whether the checker pattern continues beyond a proposed edge. It supports 4×4 and 8×8 geometry. It reports red marker candidates from the lower footprint of red components and can project current grounded queen boxes to cells. A bright/dark checkerboard alone does not establish the rules. A solver-ready result requires an explicit Queens family cue and verified empty two-color board appearance. Colored-region rules, known occupied boards, and unexplained cell appearance are withheld from the solver. Unmarked brown piece recognition is incomplete.

**Sliding.** The current profile accepts an axis-aligned 3×3 numeric board within a supplied panel region. It needs nine separated tile or cavity contours, eight light faces with recognizable dark digits, and a distinct uniform darker blank. Glyphs are checked against small OpenCV-rendered digit shape templates with a minimum agreement and runner-up margin. The ordered board must be a permutation of 0–8 and satisfy the solver's parity requirement. Arbitrary fonts, picture tiles, and other layouts remain unvalidated. No genuine sliding board is present in the checked-in screenshots.

**Keypad.** The existing 3×3 validator is reused for current grounded cells. A classical round-recess fallback can supply nine centers on the reviewed microwave panel. The result is geometry only. It does not infer a code, button state, or slider tile values. The adjacent four-dial screenshot is a clue.

## Member 5 contract

The registered `queens` solver consumes `{"n": 4, "cell_xy": {"0,0": [172, 76], ...}}`. Every `"row,column"` key is zero-based. It produces one placement per row for an empty classic board. It has no schema for locked or already placed queens, colored regions, or piece-move mechanics. Even a correctly localized pre-populated screenshot therefore stays outside solver dispatch.

The registered `sliding` solver consumes `{"board": [1,2,3,4,5,6,7,0,8], "cell_xy": {"7": [550,350], "8": [650,350], ...}}`. All nine string indices are required in the coordinate map, and the board is row-major with `0` as the blank. On this synthetic example, the existing skill returns a tap at `(650, 350)` for tile index `"8"`. The solver consumes neither color evidence nor model scores.

`ModelPerceiver.observe` can publish a recognized puzzle while the strip is hidden. It sets `inventory_known: false` and supplies no item tap positions. Memory retains the last confirmed inventory. Verification cannot attribute pickups or losses across an observation with hidden inventory. Visible and incomplete inventory handling follows the existing path. Older observations without this field mean known inventory. Update both the perception server and agent for remote runs so both honor the new field.

The existing leave skill handles unsupported or unreadable puzzles. Each encounter allows one visible Back tap and one Android BACK. If the board persists after both, the rule or LLM router re-observes through the existing idle recovery. A keypad with a compatible code and readable keys remains eligible for code entry. Plain exploration avoids repeating a known entrance in the same inventory and hotspot context. Changed inventory, a changed entrance state, or a new keypad clue can make a revisit eligible. Item-target planning keeps its regular candidate filtering. Memory records intentional exits separately from solves.

## Evaluation

The fixture checks supply only a family cue. Pixel extraction runs before any annotation is read. A cell matches when its predicted center lies inside the corresponding clear indexed box.

| Genuine screenshot | Extracted geometry | Annotation check | Solver state |
|---|---:|---:|---|
| Queens active | 8×8, 64 centers | 41/41 indexed clear cells | Withheld. Three red marker candidates at `(1,6)`, `(6,4)`, and `(6,6)` |
| Queens with side compartment | 8×8, 64 centers | 43/43 indexed clear cells | Withheld. The empty-board profile failed |
| Queens instructions | No usable board | No clear indexed cells | Withheld while the overlay obscures the grid |
| Microwave keypad | 3×3, 9 centers | 9/9 indexed clear buttons | Geometry only |
| Pipe rotation, colored-chip placement, and four-dial clue | Unsupported by this extractor | No state evaluation | No compatible registered solver |

Synthetic checkerboards exercise 4×4 and 8×8 empty-board extraction. Synthetic numeric tiles exercise 3×3 OCR, blank recognition, invalid permutations, parity, and ambiguity. Integration tests feed extracted synthetic states into the existing solver skill and check original-pixel action coordinates. The simulator scenarios exercise their native symbolic states independently of screenshot parsing. The adapter regression uses mock Qwen and DINO to exercise the normal Observation path with a synthetic board and a genuine HUD. No new real-model inference or live-device actions were run.

Run the CPU replay from the repository with the agent installed and the dataset beside it.

```powershell
python scripts/replay_puzzle_recognition.py ../Tricky-Doors-Dataset --output runs/puzzle-recognition.json
```

The replay covers all 18 requested sliding-block frames in the three recording runs, ordinary scenes and instruction overlays, and the reviewed active Queens, keypad, colored-chip, and pipe fixtures. It reports phone pixels alone, phone pixels with recorded hotspot labels, and fixture pixels with manually supplied scene semantics. The recordings preserve grounded hotspot labels only. The fixture cases establish handoff and abstention for the supplied family cues. Synthetic fixtures cover numbered-tile and empty Queens solver readiness.

Recognition uses the existing default behavior and vision dependencies. Use `configs/model_perception.yaml` on the model host and `configs/colab_perception.yaml` for the remote Android agent on this branch. For the agent's rule or LLM router, leave `solve_puzzle`, `leave_puzzle`, and `enter_code` enabled as in the default config. Direct grounding, collectible recovery, and `inference_mode: hybrid` are optional and independent of recognition. The CPU replay measures recognition and route eligibility on one real sliding-block design. Physical phone interaction and exit verification remain pending.

For a remote run, launch the server from this updated source. Set the same `TD_PERCEPTION_TOKEN` on both hosts and set `perception.options.url` in the agent config to the server or tunnel address.

```text
python -m tricky_doors.perception.remote serve --config configs/model_perception.yaml
tricky-doors --config configs/colab_perception.yaml --run
```
