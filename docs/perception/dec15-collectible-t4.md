# December 15 phone collectible evaluation on Colab T4

Open `notebooks/dec15_collectible_grounding_t4.ipynb` in Colab and select **Runtime → Change runtime type → T4 GPU**.
Upload `td-dec15-t4-input.zip` from the local December 15 evaluation directory. Its SHA-256 is
`94666c24c7a56fd4540aea14b4ca60e4b9d71cb1c0ea390af43098cc4fcfe1b5`.
The verified ZIP supplies the implementation at `b4011d0a581c9bd1092d6ac96e471d8aa9780790`, the
evaluation runner, and the original frames and annotations from `td-dec15-colab.zip`. The notebook
installs from that snapshot. It does not require a GitHub checkout, a Drive mount, or a phone connection.

| Cell | What to run |
| --- | --- |
| **1. T4** | Check that Colab assigned a T4. |
| **2. Upload** | Upload `td-dec15-t4-input.zip`. The cell checks the ZIP and every bundled file. |
| **3. Install and restore** | Keep `RESTORE_CHECKPOINT=False` for a new run. Set it to `True` after a disconnect and select the latest downloaded results ZIP when requested. Resume requires the same input, GPU type, and recorded package versions. |
| **4. Processor calibration** | Run the actual pinned Qwen processor on two synthetic landmark images. Confirm the reported grids and edge errors and that malformed boxes were rejected. Both cases use synthetic geometry. |
| **5. Four-way grounding** | Run the next two cases, or set `CASES_PER_BATCH=1` for shorter sessions. Repeat cells 5 and 6 until all seven are recorded. A case is saved atomically when its four arms finish. |
| **6. Review and download** | Run after each batch to download a results ZIP. Set `PREVIEW_CASE` to inspect a particular comparison in Colab. The archive includes all completed overlays, summary metrics, and resume data. |
| **7. Emitted coordinate probe** | After all seven frames, run two short synthetic Qwen prompts. Review the raw box replies, mapped positions, and IoU. Rerun cell 6 to include the diagnostics. A small geometry error from cell 4 does not establish good model localization. |
| **8. Occlusion** | Optional. Enable `RUN_OCCLUSION` for two covered-ring diagnostics. The output lists proposals separately from the clear-key and key-absent scores. |
| **9. Puzzle replay** | Leave disabled during the grounding comparison. This optional baseline replay outputs `puzzle_replay.json` for eight puzzle frames and two non-puzzle controls. It uses the pinned observer. |

After a completely lost Colab runtime, start a new T4, run cells 1–3 with the same input ZIP, and restore
the downloaded results ZIP in cell 3. The runner skips completed cases and retries a case interrupted
before its atomic save. Cell 4 and the model probe also skip saved results. Rerun cell 6 after any optional
work to download the updated export.

## Workload and scoring

The main evaluation uses five clear-key frames and two key-absent frames. Each runs one combined pass
with the default limits of 18 total forwards and 9 recovery DINO forwards. It runs one full-frame and six
tile DINO forwards with the fixed key prompt. Direct Qwen uses the boxes already emitted during the
combined scene generation. Over seven frames the ceiling is **175 total model forwards**, including
**49 comparator DINO forwards** and **7–14 Qwen generations** if the seven cases complete. The emitted
coordinate probe adds at most **two Qwen generations**. Two optional occlusion frames add at most
**50 forwards**. The optional puzzle replay is a separate ten-observation baseline workload.

Table rows report top-ranked tap accuracy and one-to-one target recall for clear keys, correct abstention
for key-absent frames, and false actionable **key** proposals. A tap hit means the prediction center is
inside a reviewed bounding box. The annotations are exhaustive for keys. The occlusion report shows
candidate counts for manual review. Errors remain in the frame count and cannot count as correct
abstentions. Latency summarizes completed arms and the checkpoint retains per-case error timings.
Peak memory is absolute PyTorch allocated and reserved bytes with both backends resident. The
direct-Qwen memory snapshot is taken at the end of the shared generation. Count those Qwen generations
once when calculating the physical workload. The timed comparison excludes weight loading, uploads,
and ADB. Tile and crop selection use frame geometry and live model evidence.

To rebuild the exact input from the repository root, use a new output path.

```powershell
python scripts/build_dec15_t4_input.py '../Tricky-Doors-Dataset/live-evaluation-20261215/td-dec15-colab.zip' '../Tricky-Doors-Dataset/live-evaluation-20261215/td-dec15-t4-input.rebuilt.zip'
```
