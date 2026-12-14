# Position-based HUD protection replay

The CPU evaluation used the frozen World 01 Colab export `world01-experiment-results-60d54c0-20261213-074157.zip` and verified the screenshot and label hashes against its fixture lock. It evaluated 47 retrospective screenshots and read the archive without changing it.

```powershell
$env:PYTHONPATH = "src"
python scripts/evaluate_positioned_hud.py <completed-Colab-export.zip>
```

For reviewed phone HUD roles at IoU ≥ 0.50, the baseline matched 241 of 274 annotations and position-based detection matched 265 of 274. Recall rose from **87.96% to 96.72%**, precision from **99.59% to 99.62%**, and mean matched IoU from **83.68% to 87.27%**. The HUD scorer treats active and inactive back and shop entry controls as the same geometric roles. It separately counts 40 detected hint counters, which lack their own fixture annotation layer.

The archived world replay kept the same candidates and scores in both annotation subsets. The Qwen + DINO candidate counts were 43 on the nine complete world layers and 426 on the 38 partial world layers. Generic DINO had 145 and 617 respectively. The frozen archive had already applied broad HUD masking and proposal filtering, so it supplies little evidence about filtering live false positives. The replay compares CPU processing of saved boxes and does not measure the effect of the new masks on fresh model inference.

The reported live-device recording was unavailable locally. The regression resizes the World 01 kitchen fixture to 2340 × 1080 and injects the reported (1987, 967, 2087, 1045) false light-switch box. The detected hint counter covers about 95% of that box in the fixture and contains its center. A nearby box that only crosses the HUD boundary is retained. Additional tests cover empty and occupied inventory, stale boxes and taps, and the remote observation path over HTTP. Independent shop modal images and native tablet layouts are outside this evaluation.
