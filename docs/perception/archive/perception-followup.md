# #41 perception follow-up

The original Tesla T4 archive, `world01-qwen-dino-results.zip`, contains 47 predictions and the original metrics. Its SHA-256 is `4d552a0677f40c4227e297fb1c560b067e2dc7ca5778beb0df3b60a12e93988d`. The archive is read only during replay. The original three development fixtures are the kitchen overview, aquarium, and microwave keypad used in the earlier comparison. This patch uses synthetic cases and that existing development split for validation. The 47 evaluated screens informed the audit and are retrospective for this patch. There is no untouched World 01 test split.

## Baseline audit

| Category | Evidence at IoU ≥ 0.50 |
| --- | --- |
| Missed objects | Geometry missed 195 reviewed objects. The 25 scopes that remained unresolved account for 137 of those misses. Microwave door, pillows, and window-box examples emitted no world boxes. |
| Incorrect labels | The scorer records 47 overlapping world label conflict pairs. For example, a `table lamp` box overlaps an aquarium tank. The final single-query records include a requested book paired with a decoded table. |
| Duplicate boxes | The original pipeline removed 19 duplicates before export. The 445 saved world boxes still contain 97 within-frame pairs at IoU ≥ 0.80. Examples include identical `book` and `small book` boxes, as well as incompatible `jar` and `mug` boxes. Cross-class overlaps can represent real parts and remain in the audit. |
| False-positive proposals | Geometry has 395 unmatched proposals. Some dial positions were assigned key or candle labels, and one fireplace grate was called a bed. Unmatched incidental objects in partial layers may still be visible and correct. |
| Incomplete prompts or scope | All 25 Qwen close-up/puzzle calls ended with unresolved scope. Saved responses sometimes used position words, coordinate strings, or `null` with visible background objects. Some room-routed close-ups prompted primarily for background furniture. |
| Inventory identity | All 147 scored slot boxes matched in geometry. The 143 reviewed known identities had zero semantic matches. Four inventory annotations had unknown identities. |
| Puzzle type or cell extraction | Zero of 182 indexed cells matched. The denominator consists of 18 microwave-view cells, 36 water-supply cells, and 128 chessboard cells. Neither a pipe network nor an 8 × 8 chessboard fits the existing 3 × 3 axis-aligned validator. |
| Golden ambiguity | World coverage is partial on 38 frames and complete on nine. Seven world identities are unknown. Candidate interaction targets do not verify taps. Complete-layer world semantic scoring had zero matches against 46 reviewed objects. |

The existing DINO adapter supplies a decoded label and historically substitutes the requested phrase for single-query detections. The previous small-object path also converted words in hints or suggested interactions into queries. The audit supports routing and attribution changes. It does not establish that a stronger detector or more permissive confidence threshold would recover the missing objects.

## Targeted changes

1. **Foreground routing and world evidence.** Prompt Qwen to put the primary visible foreground object first and use the explicit coordinate schema. When bounds remain unresolved, query only concrete foreground phrases that do not overlap background or HUD classes. The full-frame fallback emits no foreground box and retains only label-supported world proposals. It avoids automatic small-object tiles without a resolved scope. Hints and interactions remain in the JSON for review and supply no automatic queries. Named aliases and size descriptors help deduplicate geometrically overlapping boxes without merging distinct classes. DINO's decoded subject must support the requested subject for a semantic claim. With resolved scope an uncertain detection keeps its geometry, raw score, and decoded label, with `label: "unknown"` and its `proposed_label` preserved. The existing refinement remains crop-based and skips unknown seeds.
2. **Inventory crop identity.** `TwoStagePerceiver(..., inventory_recognizer=...)` accepts any `InventoryRecognizer` implementing `recognize(crop) -> str | None`. The supplied Pillow template backend compares aligned, independently verified crops and abstains on weak matches or ties. The default produces unknown identities. Slot geometry, inventory IDs when available, and candidate coordinates retain the existing schema. The baseline archive has no verified reference library for calibrating the optional matcher. Template alignment and thresholds need validation on independently sourced slot crops before deployment.
3. **Puzzle evidence and validation.** The additive `puzzle` output separates a phrase-based type candidate, panel geometry and status, validated layout, and logical state. A chessboard or pipe-network cue blocks the 3 × 3 validator even when a speculative grid hint exists. The legacy `grid_geometry.cells` still contains only geometrically validated 3 × 3 cells. Color placement, pipe connectivity, perspective grids, and board state remain unsupported. `state_status: "not_extracted"` is explicit.

The output remains additive apart from reporting unsupported world labels as `unknown` and using the new `foreground_prompts_full_frame` scope value. The evaluator accepts both old and new structures. `tap_verified` stays false. The Florence backend, #42 HotspotFinder, #43 SceneIdentifier, and Member 2 and Member 5 modules require no changes for this patch.

## CPU replay

```powershell
python scripts/audit_perception.py "$HOME/Downloads/world01-qwen-dino-results.zip" --output runs/world01-perception-retrospective-replay.json
python -m pytest -q tests/perception
python -m ruff check .
git diff --check
```

The audit compares the archived aggregate to a fresh score using the existing evaluator and annotations. Then it reapplies label checks and alias deduplication to saved final boxes. The replay reduced 445 world boxes to 406 and marked 15 remaining labels unknown. All 17 semantic matches and all 50 geometry matches were retained.

| All reviewed world layers | Baseline | Saved-box replay |
| --- | --- | --- |
| Label precision / recall / mean IoU | 3.86% / 7.14% / 0.797 | 4.22% / 7.14% / 0.797 |
| Geometry precision / recall / mean IoU | 11.24% / 20.41% / 0.780 | 12.32% / 20.41% / 0.780 |
| Label FP / FN | 423 / 221 | 386 / 221 |
| Geometry FP / FN | 395 / 195 | 356 / 195 |

The replay cannot reconstruct suppressed candidates, evaluate a new crop or prompt, or establish inventory or puzzle-state accuracy. The changes to Qwen prompting and foreground routing need real inference for recall measurement. No new result on these 47 frames is an unbiased accuracy estimate.

The [Task 1 center-based re-score](../experiments/world01-center-evaluation.md) compares this replay with the frozen run using the same prediction cohort and annotations.

## Resumable Colab follow-up

1. From the repository root, run `python scripts/evaluate_world01_colab.py pack runs/world01-perception-review-input.zip`.
2. Open `docs/perception/archive/world01_qwen_dino_colab.ipynb` in hosted Colab and select a CUDA GPU. Leave `EVALUATION_SPLIT = "development"` to start with the three original development images. Step 1 supports direct upload by default or the same ZIP through Drive.
3. Install dependencies in step 2, then run step 4. For an interrupted follow-up, restore its own checkpoint in step 3 using the same split and GPU environment. Step 5 downloads an incremental checkpoint. Upload-mode storage is temporary and a new runtime can continue only from the saved ZIP.
4. At 3/3, score and download results in steps 6 and 7. Run the separate `retrospective` split only if the development result justifies a broader comparison. Each mode uses separate output and checkpoint names. Keep the original archive as the baseline.

For Member 2, agree on routing unknown world labels and optional inventory IDs into observations and on which puzzle evidence can be consumed before logical state is supported. For Member 5, confirm original-pixel coordinate mapping and validate candidate taps with execution feedback. Neither inventory crops nor localized boxes provide action authorization.
