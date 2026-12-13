# World 01 GPU evaluation

For the proposal and runtime experiments, use the [new experiment notebook and runbook](../experiments/world01-experiments.md). This page covers the historical workflow.

This page records the original evaluation procedure. For the current notebook's separate development and retrospective modes, use the [#41 follow-up procedure](perception-followup.md#resumable-colab-follow-up).

Use the Colab notebook to evaluate the existing Qwen2.5-VL 3B + Grounding DINO Tiny pipeline on the 47 held-out World 01 fixture screenshots. The three development screenshots were used in the prior model comparison and are reserved by their full relative paths.

| Development screenshots under `fixtures/screenshots/world01/` |
| --- |
| `kitchen/microwave_keypad/nine_button_panel.jpg` |
| `kitchen/overview/fridge_closed.jpg` |
| `living_room/aquarium/three_chips_in_inventory.jpg` |

## Open the notebook

From the repository root, rebuild the input ZIP with the updated runner. The command packages the working-tree source, all 50 fixture JPEGs and their scoring annotations. It can run on the laptop.

```powershell
python scripts/evaluate_world01_colab.py pack runs/world01-colab-input.zip
```

In Colab, use **File → Upload notebook** to open `docs/perception/archive/world01_qwen_dino_colab.ipynb`. Choose **Runtime → Change runtime type**, select **T4 GPU** or another CUDA GPU, and connect to the hosted runtime. Keep the GPU type and runtime version consistent when resuming. [Google Colab](https://colab.research.google.com/) · [Colab FAQ](https://research.google.com/colaboratory/faq.html) · [Colab GPU setup](https://colab.research.google.com/notebooks/pro.ipynb)

## Upload mode

1. Leave `STORAGE = "upload"` in step 1. Run the cell and select `runs/world01-colab-input.zip` from your computer. The notebook extracts it under `/content` and saves results in `/content/world01-qwen-dino-v1`. [Colab file upload and download](https://colab.research.google.com/notebooks/io.ipynb)
2. Run step 2 to install dependencies. Skip step 3 for a fresh run.
3. Run step 4 for up to three pending images. The runner checks CUDA and available VRAM, then saves each completed pair immediately.
4. Run step 5 and confirm the checkpoint ZIP has finished downloading to your computer. Each checkpoint includes all completed pairs so far. Repeat steps 4 and 5 until progress reaches `47/47`. If inference stops while the runtime is still available, step 5 can export the pairs already saved.
5. Run step 6 to score and display the summary and contact sheet. Run step 7 to download `world01-qwen-dino-results.zip`.

Colab runtime storage is temporary. To resume in a fresh runtime, rerun steps 1 and 2 with the same input ZIP, enable `RESTORE_CHECKPOINT` in step 3, and select the latest checkpoint ZIP you downloaded. Continue at step 4. The fresh runtime can recover only the progress in the uploaded ZIP. While the same runtime is still active, continue at step 4 using the existing output folder. [Colab runtime lifetime](https://research.google.com/colaboratory/faq.html)

## Google Drive mode

Place the input ZIP at the top level of **My Drive**, set `STORAGE = "drive"` in step 1, and authorize the mount. Run steps 1 and 2, then step 4 to process all pending images. Outputs are saved after each image under `My Drive/tricky-doors-evaluations/world01-qwen-dino-v1/`. Reconnect and rerun the same cells to continue from that folder. Use one active runtime per output folder. Steps 5–7 export a checkpoint, score the run, and download the final results.

The runner checks saved screenshots, inference settings, source files, and the recorded GPU software environment when resuming. To continue a run started before the scene JSON fix, rebuild the input ZIP from this checkout and restore your latest checkpoint with the same GPU environment. Compatible predictions from the earlier Drive and upload runners are preserved. A final results ZIP can also restore its prediction pairs, and step 6 regenerates the reports.

## Qwen scene JSON failures

Qwen gets one retry with a stricter JSON-only prompt when its first response fails parsing or validation. Successful predictions include the raw response from each attempt. When both attempts fail, the runner writes `failures/<relative screenshot path without extension>/failure.json` with both raw responses, token counts, and error categories. It continues the batch and includes those diagnostics in checkpoints. Run step 4 again to retry pending images. Unseen screenshots run first, so repeat steps 4 and 5 until all 47 have predictions before scoring.

## Output and scoring

- `predictions/<relative screenshot path without extension>/prediction.json` and `annotated.png` record model outputs for each held-out image.
- `metrics.json` reports precision, recall, mean matched IoU, false positives, false negatives and label conflicts by world object, UI, inventory and indexed puzzle cell layer. It also breaks down complete-layer world matches and misses by golden object kind and false positives by predicted label.
- `summary.md` presents semantic and geometry metrics. The primary table uses complete annotation layers. The all-reviewed table also includes partial layers, where precision is relative to annotated boxes. Scoring uses the existing evaluator and its one-to-one matching at IoU ≥ 0.50.
- The annotation audit records coverage notes, unknown object or inventory identities, and candidate interaction targets. Unknown identities can contribute to geometry where coverage allows. Candidate targets are hypotheses about interaction and never enter the scored layers. Inference reads the JPEGs. Gold JSON is loaded after all 47 predictions are present.
- `contact_sheet.png` shows all 47 annotated screenshots with their relative paths. `run.json` records the split and inference inputs for resuming and reproducing the run.

The configuration uses 640 visual tokens, DINO box and text thresholds of 0.30 and 0.25, 24 pixels of crop padding, two missed-object retries, and zero optional refinement passes. This follows the settings documented for the revised three-view run. Real held-out measurements and annotated review are pending the Colab GPU run.
