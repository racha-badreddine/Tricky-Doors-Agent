# World 01 integration smoke, recall and speed experiments

Run the integration smoke cases on a Colab T4 before development and retrospective inference. The Windows checks cover the workflow and fixture controls. Model outcomes, recall and GPU profiles come from the Colab run.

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

Open [world01_experiments_colab.ipynb](../../../notebooks/world01_experiments_colab.ipynb). Upload `runs/world01-experiments-input-colab-v2.zip` and the original November 22 archive, `world01-qwen-dino-results.zip`, from Downloads. The original archive has SHA-256 `4d552a0677f40c4227e297fb1c560b067e2dc7ca5778beb0df3b60a12e93988d`. The source bundle contains the tracked code and fixtures from Git HEAD and identifies that commit. The notebook installs `.[vision,qwen-dino]`, including OpenCV for puzzle extraction and Transformers 4.57.3 for Qwen, DINO and SAM.

To create a bundle from a later committed revision, run from the repository root with local development dependencies installed and a new output path.

```powershell
$env:PYTHONPATH = "src"
python scripts/run_world01_experiments.py pack runs/world01-experiments-input-colab-v2.zip
```

## Run in Colab

1. **Cells 01–04.** Select **T4 GPU** in Colab. Cell 02 defaults to Drive. Put both ZIPs in `My Drive/tricky-doors-inputs/` with the names above, or set `USE_DRIVE = False` to upload both through the cell. Verify the displayed source commit. Cell 03 installs dependencies, and cell 04 verifies the baseline ZIP, all 50 JPEGs and the 47 archived label hashes. It records those checks and the three development annotation hashes in `dataset.json`.
2. **Cell 05.** Skip for a fresh run or for an in-place Drive resume. Use this cell to restore an outer results ZIP into a fresh destination.
3. **Cell 06.** Start with `registration`, then run `revisits`, `hotspots`, `tap_candidates`, `targeted`, and `puzzle`. Select one or several cases with `SMOKE_CASES`. Each selected case starts with empty scene and inventory registries and discovers identities from pixels. Review the reports before starting recall. Hidden inventory produces an explicit `hidden_inventory_abstention`; the runner preserves any puzzle diagnostics and emits no Observation for the frame. The puzzle case also reports separately measured fixed-cue controls for occupied queens geometry, keypad geometry and supported numeric sliding. The sliding input is synthetic and labeled as such. Candidate tap coordinates are evaluated offline.
4. **Cell 07.** Run development on the original kitchen overview, microwave keypad, and aquarium with three chips. Run updated Qwen+DINO, generic DINO and SAM first. The cell selects the scored DINO-based source with the highest development coverage, breaking ties on center hit rate and runtime, then runs v3 with that source and SAM. Use a new `TRIAL` to evaluate changed settings and score every selected mode in the final trial.
5. **Cell 08.** Freeze the selected, scored development settings. Record explicit reasons for any skipped modes. Keep both source modes if v3 is selected.
6. **Cell 09.** Run the frozen retrospective modes in batches of 12 pending screenshots per mode by default. Complete both source modes before v3. Repeat until selected modes reach 47/47, or record a reason for any selected mode that cannot finish.
7. **Cells 10–11.** Inspect profiles, score completed sets, and generate the comparison and failure examples. The nine complete world layers are primary, with all 47 reviewed screenshots supplementary. The comparison reads v0 from the original archive and reuses Task 1 center metrics and Task 5 label metrics with one-to-one geometry matching at IoU ≥ 0.50.
8. **Cell 12.** Export the timestamped results ZIP. You can run this cell after smoke, development or any retrospective batch to save partial progress.

## Resume and return results

With Drive, reopen the same notebook, keep the same two input ZIPs and T4 environment, and rerun cells 01–04. The results persist under `My Drive/tricky-doors-world01-experiments/<full source commit>/`. Use one runtime per results directory. Cell 06 retains completed smoke cases and reruns an interrupted or failed case from empty registries in a new numbered attempt. Cell 07 resumes the same development trial and settings. With a frozen plan, cell 09 processes the remaining retrospective images. Smoke events and completed prediction/overlay pairs are written incrementally.

Without Drive, run cell 12 before ending the session. In a fresh runtime, run cells 01–04 with the same source and baseline, upload the outer results ZIP through Colab’s Files pane, and set `RESTORE_EXPORT` in cell 05 to its path. The cell verifies the dataset and restores the smoke journal, configuration drafts, logs, freeze and skip records, and nested variant checkpoints. Resume at cell 06, 07 or 09. Match the original GPU and packages to resume inference. The runner checks source, dataset, settings, environment and saved artifact fingerprints.

Return **`world01-experiment-results-*.zip`** from cell 12. The integration results are in `smoke/manifest.json`, `smoke/<case>/attempt-*.json`, and `logs/smoke.log`. Recall artifacts include `dataset.json`, configuration drafts, `freeze.json`, skip records when present, `comparison.json`, `comparison.md`, and distinct development and retrospective variant ZIPs and logs. Scored variant ZIPs include `run.json`, `status.json`, `metrics.json`, `profiles.json`, `summary.md`, a contact sheet, prediction/overlay pairs, and any failure logs. Partial exports contain the files created so far.

## Measurement details

The timer synchronizes CUDA before and after timed GPU-backed sections. It records the measured full frame from image decode through the final perception output, plus stage totals for preprocessing, Qwen, DINO, SAM, deduplication, HUD/inventory, and filtering where applicable. Backend tensor preprocessing is included in its model stage. Unattributed work is reported as other. The smoke test also measures scene matching and Observation construction. Output overlays, file writes, evaluator scoring and device capture are outside the runtime.

Every process records checkpoint loading and a development-image warm-up separately. A warm-up failure is logged. The measured profile resets peak CUDA statistics before each frame and captures absolute peak allocated and reserved bytes as well as the starting allocation, which already includes resident weights. Loading can include initial weight downloads. GPU name, capacity, capability, model revisions, precision, quantization and software versions are recorded. Warm-up and load events are excluded from the mean, median and nearest-rank p95 of measured frames.

Each GPU variant runs in a separate process, reusing its loaded models within the invocation and the Hugging Face cache within the Colab runtime. Updated loads Qwen 3B and DINO together. SAM is loaded separately. v3 only reads saved boxes, so its reported CPU union time and derived serial source-work time are separate, and it has no measured GPU peak. The November archive contained no measured runtime or GPU peak. The 7B vision and 7B router co-residency question remains untested.
