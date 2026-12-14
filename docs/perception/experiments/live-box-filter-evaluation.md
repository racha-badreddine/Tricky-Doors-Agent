# Live box filter archive replay

The CPU replayer read the frozen `updated` (Qwen + DINO) and `v1` (Generic DINO) predictions from `world01-experiment-results-60d54c0-20261213-074157.zip`. It verified the fixture lock and evaluated the 47 retrospective frames per model. The filter settings came from the reported live examples and the existing experiment thresholds, before inspecting retrospective scores. The source archives were opened read-only.

Run from the repository root.

```powershell
$env:PYTHONPATH = "src"
python scripts/evaluate_live_box_filter.py <completed-Colab-export.zip>
```

Object coverage is the share of annotated world objects reached by at least one integer box-center tap. Tap hit rate is the share of proposed centers inside any annotated world object. Geometry uses the existing one-to-one matcher at IoU ≥ 0.50. Counts are world candidates across each subset. The complete subset has 9 frames and 46 world annotations. The partial subset has 38 frames and 199 reviewed world annotations. A box on an unannotated object can count as a miss in the partial subset, so its precision and hit rate are relative to those annotations.

| World annotations | Archived model | Candidates | Object coverage | Geometry precision | Geometry recall | Tap hit rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Complete | Qwen + DINO | 43 → 43 | 41.30% → 41.30% | 16.28% → 16.28% | 15.22% → 15.22% | 72.09% → 72.09% |
| Complete | Generic DINO | 145 → 139 | 89.13% → 89.13% | 23.45% → 24.46% | 73.91% → 73.91% | 40.69% → 38.85% |
| Partial | Qwen + DINO | 426 → 414 | 51.76% → 51.76% | 13.38% → 13.77% | 28.64% → 28.64% | 45.54% → 45.17% |
| Partial | Generic DINO | 617 → 604 | 62.81% → 62.81% | 15.07% → 14.90% | 46.73% → 45.23% | 35.82% → 35.43% |

The replay removed 31 duplicates and kept the same set of objects reached by center taps. Generic DINO lost three one-to-one geometry matches on partial annotations. The complete Generic DINO subset gained geometry precision while its tap hit rate fell because several duplicate centers had been counted as hits. The number of candidates classified as items fell from 27 to 11 for Qwen + DINO and from 38 to 0 for Generic DINO across the 47 frames. That measures the effect of the kind rules and does not establish which items were collectible.

The archives already passed the Colab proposal size/HUD filters and earlier deduplication. No archived proposal triggered the new size rules. The replay measures post-filtering of saved candidates. It cannot recover suppressed proposals, measure the runtime deduplication change before archiving, or establish real-device exploration outcomes. Regression tests cover the reported live coordinates and supported size exceptions.
