# World 01 recall and speed experiments

The experiment code is ready for a hosted run. Tasks 2 and 6 remain experimentally incomplete until Colab produces actual predictions and profiles. No new GPU results or real-model Observation outcome are available from the Windows implementation tests.

## Variants and filters

| Mode | Source |
| --- | --- |
| v0 | Read the immutable November 22 Qwen+DINO T4 predictions and Task 1/5 scores. The runner does no v0 inference. |
| updated | Reuse the current Qwen2.5-VL 3B + DINO Tiny pipeline, including foreground fallback, decoded-label validation, HUD exclusion, alias-aware deduplication and small-object grounding. |
| v1 | DINO Tiny only. The seed configuration supplies a fixed game-object vocabulary and editable box/text thresholds. Qwen does not load. |
| v2 | SAM ViT-B automatic masks without text queries. It returns mask-derived boxes with unknown semantic labels and optional predicted mask-quality scores. |
| v3 | Deterministic IoU suppression over saved SAM proposals and one DINO-based mode selected on development evidence. The DINO-based source has priority for overlapping boxes, with score, geometry and label ordering within each source. |

SAM ViT-B provides an independent point-prompted mask source through the same pinned Transformers runtime. OWLv2 is a text-conditioned detector, so a generic object query would still be a textual proxy for a proposal. The SAM seed uses a 16 × 16 point grid, 16 points per batch, no additional crop layers, predicted IoU ≥ 0.86 and stability ≥ 0.92. Its mask score estimates segmentation quality. SAM can return parts, textures and regions with no interaction affordance, and the sparse grid can miss very small objects. T4 memory use remains to be measured. [SAM ViT-B model card](https://huggingface.co/facebook/sam-vit-base) · [Transformers 4.57.3 mask generation source](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/pipelines/mask_generation.py)

Updated, v1 and v2 mask the bottom sixth, the top-right currency area and detected HUD regions for world proposals. The final filter rejects boxes centered in those regions or with at least 25% of their area overlapping any one of them. It also rejects boxes covering more than 55% of the frame, exact background names such as `wall` and `floor`, and boxes with an edge shorter than 0.2% of the corresponding frame dimension. On 1600 × 720 screens the minimum edges are 4 × 2 px. The filter leaves small legitimate proposals in play, but world targets crossing the HUD boundary may be lost. v3 inherits the masks and filter from both sources. v0 keeps the original archive outputs. Every new box is in original screenshot pixels with exclusive right and bottom edges.

## What to upload

Use [world01_experiments_colab.ipynb](world01_experiments_colab.ipynb), the committed source bundle `runs/world01-experiments-input.zip`, and the original `world01-qwen-dino-results.zip`. The November input `runs/world01-colab-input.zip` predates the newer source and is unsuitable here. The older notebook remains available for its historical workflow. The new notebook installs the existing `.[vision,qwen-dino]` extra, whose Transformers 4.57.3 release also provides SAM. The source bundle is created from Git HEAD and identifies its commit. It contains tracked source and fixtures and excludes ignored local artifacts.

To create a bundle from a later committed revision, run from the repository root with local development dependencies installed and a new output path.

```powershell
$env:PYTHONPATH = "src"
python scripts/run_world01_experiments.py pack runs/world01-experiments-input.zip
```

## Run in Colab

1. **Cells 01–04.** Open the notebook in Colab and select **T4 GPU**. Cell 02 defaults to Drive. Put both ZIPs in `My Drive/tricky-doors-inputs/` with the names above. Set `USE_DRIVE = False` to upload both directly in the cell. Verify that the displayed commit matches the bundle. Cell 03 installs dependencies. Cell 04 verifies the frozen ZIP SHA-256, all 50 JPEG hashes, the 47 archived annotation hashes, and records the three development annotation hashes in `dataset.json`.
2. **Cell 05.** Run development on the original kitchen overview, microwave keypad, and aquarium with three chips. The starting numbers in `configs/world01_experiments.json` are seed settings. Compare candidate trials on development coverage, center hit rate, geometry, box count, and resource limits. Change `TRIAL` for new settings in an already-run mode. The cell chooses SAM plus the completed DINO-based mode with the highest development coverage, using tap hit rate and runtime to break ties. Choose the final thresholds, size filter and union IoU using development evidence only. Run and score every selected mode in the final trial.
3. **Cell 06.** Record explicit reasons for modes you cannot run, such as CUDA OOM, incompatible dependencies, or excessive runtime. Freeze only completed development configurations. The runner records the exact source hashes, dataset, settings, selected modes, skip reasons, and development evidence.
4. **Cell 07.** Run the frozen retrospective modes independently. The default processes up to 12 pending images per mode per invocation. Select one mode at a time when needed. Repeat until selected modes reach 47/47. v3 needs both of its source modes complete on the same cohort. If a mode fails, its log and earlier completed predictions remain available. Record a retrospective skip reason rather than changing its frozen settings.
5. **Cells 08–10.** Inspect profiles, score each completed run, and generate both comparison scopes and example failures. The nine complete world layers are primary, and all 47 reviewed screenshots are supplementary. Task 1 center metrics and Task 5 label metrics are reused with one-to-one geometry matching at IoU ≥ 0.50. The 47 screens informed earlier failure analysis, so this is retrospective. Compare actual complete-layer object coverage with the approximate 60% target. Box-center containment is an offline metric, and coarse-kind credit does not establish semantic object identity.
6. **Cell 11.** After completing fresh updated inference, attempt actual Qwen+DINO on two fixture screenshots through the existing Observation adapter. The smoke test uses explicitly enrolled scene references and the Task 4 inventory enrollment, with query images excluded from both reference sets. It records the full Observation or the exact abstention reason, plus stage timing. An inventory or scene abstention remains a valid outcome. Puzzle state follows the existing adapter behavior. This test uses fixture images only and supplies no live-device action evidence.
7. **Cell 12.** Export a timestamped result ZIP. This cell can also export partial progress before the retrospective run or smoke test is complete.

## Resume and return results

With Drive, reopen the same source and restart cells 01–04. The run folders persist under `My Drive/tricky-doors-world01-experiments/`. Continue cell 05 with the same trial and settings if still in development. If a frozen plan exists, resume at cell 07. Drive results and each completed prediction/overlay pair are written incrementally.

Without Drive, run cell 12 before ending the session. In a new runtime, run cells 01–04 using the same source and archive, upload the outer results ZIP with Colab’s Files pane, and set `RESTORE_EXPORT` in cell 08. It restores the dataset and freeze records and each nested variant checkpoint into a fresh destination. Then continue cell 05 or 07 as appropriate. To move one variant explicitly, extract its nested ZIP from the outer export and run `restore OUTPUT_DIR CHECKPOINT.zip` through the runner. A frozen retrospective continuation also needs its development evidence and plan. Use the same GPU and package environment; the runner rejects source, settings, cohort, environment or artifact fingerprint mismatches.

Return **`world01-experiment-results-*.zip`** from cell 12. It contains `comparison.md`, `comparison.json`, `freeze.json`, `dataset.json`, `smoke.json` if attempted, and separate development and retrospective variant checkpoint ZIPs and logs. Completed scored variant ZIPs include `metrics.json`, `profiles.json`, a contact sheet, prediction pairs and failure logs. Partial variant ZIPs retain their completed pairs and journals. A missing result stays pending or skipped with its recorded reason.

## Measurement details

The timer synchronizes CUDA before and after timed GPU-backed sections. It records the measured full frame from image decode through the final perception output, plus stage totals for preprocessing, Qwen, DINO, SAM, deduplication, HUD/inventory, and filtering where applicable. Backend tensor preprocessing is included in its model stage. Unattributed work is reported as other. The smoke test also measures scene matching and Observation construction. Output overlays, file writes, evaluator scoring and device capture are outside the runtime.

Every process records checkpoint loading and a development-image warm-up separately. A warm-up failure is logged. The measured profile resets peak CUDA statistics before each frame and captures absolute peak allocated and reserved bytes as well as the starting allocation, which already includes resident weights. Loading can include initial weight downloads. GPU name, capacity, capability, model revisions, precision, quantization and software versions are recorded. Warm-up and load events are excluded from the mean, median and nearest-rank p95 of measured frames.

Each GPU variant runs in a separate process, reusing its loaded models within the invocation and the Hugging Face cache within the Colab runtime. Updated loads Qwen 3B and DINO together. SAM is loaded separately. v3 only reads saved boxes, so its reported CPU union time and derived serial source-work time are separate, and it has no measured GPU peak. The November archive contained no measured runtime or GPU peak. The 7B vision and 7B router co-residency question remains untested.
