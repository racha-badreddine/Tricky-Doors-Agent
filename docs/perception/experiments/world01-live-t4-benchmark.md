# World 01 live perception T4 benchmark

This benchmark evaluates the production `ModelPerceiver` at `e8fee3f1965807f4013e5e9015a9d8f53d24e24e`. The target is a median successful-observation latency of **10 seconds or less** on a Colab T4. The report also shows all-attempt latency and observation failures so the median can be interpreted alongside its success rate.

The input ZIP contains the committed runtime at that revision and a separately checksummed copy of the benchmark harness and plan. The original retrospective experiment notebook remains at [world01_experiments_colab.ipynb](../../../notebooks/world01_experiments_colab.ipynb).

## Inputs and Colab cells

1. Open the [staged benchmark notebook](../../../notebooks/world01_live_t4_benchmark.ipynb) in Colab and select **Runtime ? Change runtime type ? T4 GPU**.
   - Use the rebuilt `world01-live-t4-e8fee3f-input.zip` from `runs/`. To build a separate copy, run `python scripts/world01_live_benchmark.py pack runs/world01-live-t4-e8fee3f-staged-copy.zip` from the repository root with `PYTHONPATH=src`.
   - Use the immutable November `world01-qwen-dino-results.zip`, SHA-256 `4d552a0677f40c4227e297fb1c560b067e2dc7ca5778beb0df3b60a12e93988d`. The benchmark reads it to verify fixture hashes.
2. **Cell 01 ? Locate inputs.** With `USE_DRIVE=True`, place both ZIPs in `My Drive/tricky-doors-inputs/` and reuse the same `RUN_NAME` after reconnecting. With `USE_DRIVE=False`, select both named ZIPs in the upload dialog and keep the downloaded checkpoint ZIPs on your computer.
3. **Cell 02 ? Verify and install.** The notebook verifies the staged input bundle and installs the pinned runtime. Resume requires the same source, fixture hashes, replay plan, mode options, and GPU software environment.
4. **Cell 03 ? Prepare or restore.** Drive users can reopen the existing results folder. To restore a downloaded checkpoint, choose a fresh `RUN_NAME`, set `UPLOAD_RESTORE=True`, and select the latest checkpoint on your computer. A ZIP already on Colab or Drive can be supplied via `RESTORE_ZIP` instead. Direct-upload runs automatically download a lightweight recovery ZIP after each completed GPU batch unless `DOWNLOAD_CHECKPOINTS` is switched off.
5. **Cell 04 ? Review budgets.** Check the frozen matrix, attempts, and Qwen and DINO ceilings (CPU only).
6. **Cell 05 ? Stage A.** Run the existing B0/B7 smoke test on the three development screens and the exact and synthetic-near controls. The first pending batch in a GPU process also records two cold/warm-up observations, separately.
7. **Cell 06 ? Stage B.** Repeat until the compact paired comparison reaches **10/10 blocks**. This is the primary fixture latency comparison.
8. **Cell 07 ? Stage C.** Repeat until the B0/B7 retrospective quality comparison reaches **14/14 blocks**. These are the 47 originals per mode.
9. **Cell 08 ? Stage D, optional.** Set `ENABLE_STAGE_D=True` and choose `D_WORKLOAD="compact"` to add B2/B4/B5, or `"retrospective"` to add the six missing retrospective modes. Run either or both if the budget permits.
10. **Cell 09 ? Compare.** Generate CPU summaries from completed blocks. Stage B reports paired comparisons against B0 on matching steps that succeeded in both modes, alongside the unpaired latency and failure counts.
11. **Cell 10 ? Export partial.** Save a restorable partial ZIP with reports, logs, and overlays. Turn on `DOWNLOAD_PARTIAL` to download it. A lightweight automatic recovery ZIP is also sufficient to restore.
12. **Cell 11 ? Export final.** After A?C finish, download the final ZIP. It includes any completed Stage D blocks. Stage D is optional.

Checkpoints commit at scenario boundaries. Restore skips every completed block in the uploaded ZIP. An interrupted block, and any work completed after the most recent downloaded ZIP, can require rerunning. Keep the kernel alive between batches to reuse DINO. A previously exported ZIP from the pre-staged benchmark has a different schema.

## Matrix and workload

| Mode | Inference | Prediction reuse | Box filter | HUD protection |
| --- | --- | --- | --- | --- |
| B0 | Qwen + DINO | Off | Off | Off |
| B1 | Qwen + DINO | Exact | Off | Off |
| B2 | Qwen + DINO | Near | Off | Off |
| B3 | Hybrid | Off | Off | Off |
| B4 | Hybrid | Exact | Off | Off |
| B5 | Hybrid | Exact | On | Off |
| B6 | Hybrid | Exact | On | On |
| B7 | Hybrid | Near | On | On |

All modes inherit the committed model defaults, including 640 Qwen visual tokens and the previously frozen Generic DINO v1 profile. Each mode and scenario starts with fresh scene and inventory identities, prediction cache, and hybrid references. Weights are not warmed separately per configuration. The runner keeps DINO resident across finished blocks in a GPU process, as the live server does. Qwen uses its normal runtime residency. Reloads made during ordinary observations count toward the measured latency.

The existing split is three development fixtures and 47 retrospective fixtures. Stage B uses a frozen subset of those 47 frames in two hand-authored sequences, one for a kitchen revisit and one for a living-room puzzle transition. Its 11 steps per mode comprise eight original fixtures, one immediate exact repeat and two nonconsecutive revisits. They include new views, changes within an annotated scene, visible inventory changes, and transitions into a puzzle. Stage B uses no synthetic edits. Stage A retains its original one-channel, one-level synthetic edit and lossless PNG encoding as a separate cache control.

Stage C evaluates B0 and the preselected B7 on every original retrospective fixture, once per mode, in seven scenario blocks. The stage has no inserted repeats or synthetic frames. Scoring reports the nine complete world layers separately from the partially annotated screens. Failed observations contribute empty world predictions. Partial world coverage and precision are relative to reviewed annotations. HUD scoring uses reviewed roles and reports hint counters separately because they lack their own annotation layer. The fixture sequences are assembled from stills. No actual live run recording was available locally.

## Timing and GPU budget

Timing spans `ModelPerceiver.observe` with CUDA synchronization at the frame boundaries. It includes screenshot decoding, scene and inventory identity, cache and hybrid checks, model work, filtering, puzzle extraction, and Observation construction. Fixture disk reads, ADB, HTTP, visualizations, and result writes are outside this timing. Qwen analysis calls, generation requests, DINO grounding calls, and DINO forward batches are counted separately. GPU peaks are absolute PyTorch allocated and reserved bytes, including resident weights.

| Stage | Configurations | Observations | Qwen analyses if only planned cache hits qualify | Qwen analysis ceiling | Qwen generation ceiling |
| --- | --- | ---: | ---: | ---: | ---: |
| A ? Development smoke | B0, B7 | 10 | 8 | 10 | 20 |
| B ? Compact paired replay | B0, B1, B3, B6, B7 | 55 | 52 | 55 | 110 |
| C ? Retrospective quality | B0, B7 | 94 | 94 | 94 | 188 |
| **Required total** | | **159** | **154** | **159** | **318** |
| D ? Optional compact additions | B2, B4, B5 | 33 | 30 | 33 | 66 |
| D ? Optional retrospective additions | B1?B6 | 282 | 282 | 282 | 564 |

The planned-cache column assumes successful qualifying repeats and no hybrid savings. Generic successes can reduce Qwen use further. Each new CUDA process adds two cold/warm-up observations. Stage B is the only workload that evaluates the 10-second latency target. Stage A measures controls and Stage C reports quality and diagnostic costs in its own table. CPU verification establishes neither T4 latency nor target attainment.
