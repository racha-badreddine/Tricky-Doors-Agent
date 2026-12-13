# World 01 center-based evaluation

Task 1 scores the click coordinates the agent would derive from the saved world boxes. The primary comparison uses the nine screenshots with complete world annotation layers. The all-reviewed comparison includes those nine plus 38 screenshots with partial world layers. The three development screenshots are excluded from both scopes.

## Metrics

- **Tap hit rate** is the number of predicted world-box centers inside at least one annotated world-object box divided by the number of predicted world boxes. Each prediction contributes at most one hit.
- **Object coverage** is the number of annotated world objects containing at least one predicted center divided by the number of annotated world objects. Multiple predictions on the same object count once for coverage. A center in overlapping annotations can cover each annotation.
- The center uses the same integer midpoint as `Hotspot.center`, `((x1 + x2) // 2, (y1 + y2) // 2)`. The annotated box includes its left and top edges and excludes its right and bottom edges. Both metrics ignore labels and use full-screenshot pixels. World annotations with unknown identities are eligible. UI, inventory, indexed puzzle cells, and candidate interaction targets are excluded.
- A zero denominator produces JSON `null`. Zero predictions give zero object coverage if there are annotated objects. Zero annotations give zero tap hit rate if there are predictions. If both lists are empty, both rates are undefined.
- Each scope pools numerators and denominators across its reviewed screens before dividing. Average boxes per screen is total predictions divided by the number of evaluated screens, including screens with zero predictions. Occluded and unreviewed world layers are excluded.
- Geometry precision and recall retain one-to-one class-agnostic matching at IoU ≥ 0.50. The existing label score uses aliases and eligible known identities. Its denominators can differ from the raw world-box and annotation totals.

## Frozen baseline and saved-box replay

Every percentage is shown with its numerator and denominator. Boxes per screen also shows the underlying counts.

| World scope | Variant | Screens | Tap hit rate | Object coverage | Geometry precision | Geometry recall | Label precision | Label recall | Predicted boxes | Annotated objects | Boxes/screen |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Complete** | November 22 Qwen+DINO T4 | 9 | 17/23 (73.91%) | 5/46 (10.87%) | 5/23 (21.74%) | 5/46 (10.87%) | 0/23 (0%) | 0/46 (0%) | 23 | 46 | 23/9 (2.56) |
| **Complete** | CPU saved-box replay | 9 | 13/19 (68.42%) | 5/46 (10.87%) | 5/19 (26.32%) | 5/46 (10.87%) | 0/19 (0%) | 0/46 (0%) | 19 | 46 | 19/9 (2.11) |
| All reviewed | November 22 Qwen+DINO T4 | 47 | 178/445 (40.00%) | 70/245 (28.57%) | 50/445 (11.24%) | 50/245 (20.41%) | 17/440 (3.86%) | 17/238 (7.14%) | 445 | 245 | 445/47 (9.47) |
| All reviewed | CPU saved-box replay | 47 | 157/406 (38.67%) | 70/245 (28.57%) | 50/406 (12.32%) | 50/245 (20.41%) | 17/403 (4.22%) | 17/238 (7.14%) | 406 | 245 | 406/47 (8.64) |

| World scope | T4 predictions per screen | Replay predictions per screen | Annotations per screen |
| --- | ---: | ---: | ---: |
| Complete | 0–23 | 0–19 | 2–9 |
| All reviewed | 0–39 | 0–37 | 1–12 |

The replay retained object coverage and all IoU matches while reducing box counts. Its hit rate fell because some removed boxes had centers within annotated objects. In both variants, every center hit in the complete scope came from `kitchen/microwave_dial_clue/four_dial_diagram.jpg`. Repeated hits on the same annotated objects explain the gap between hit rate and coverage.

A center inside a box is an offline geometric hit. It supplies no evidence that the point is interactive or that a real tap would succeed. On partial layers, unmatched predictions may land on visible objects that were never annotated. The all-reviewed coverage denominator contains only annotated objects, so it cannot establish coverage of every visible object.

## Reproduce

The archived predictions come from `world01-qwen-dino-results.zip`, SHA-256 `4d552a0677f40c4227e297fb1c560b067e2dc7ca5778beb0df3b60a12e93988d`. The command checks that hash, verifies the 47 screenshot and annotation hashes from the archive, and reproduces the historical aggregate before reporting the new center scores. Annotation hash verification accepts LF or CRLF checkout line endings. The replay applies the existing label checks and alias deduplication to saved boxes. It runs no model inference.

```powershell
python scripts/audit_perception.py "$env:USERPROFILE/Downloads/world01-qwen-dino-results.zip" --center-metrics --output runs/world01-task1.json
```

Use a new output path for each export. The [separate Task 1 result](evaluations/world01-task1.json) contains both variants, both scopes and all per-screen counts. The original archive and historical metrics remain unchanged. The standard `scripts/evaluate_perception.py` output also reports scope totals under `world_centers` and per-screen counts under `frames.<image>.world.centers`.

The [Task 5 normalization report](world01-label-normalization.md) reuses these same prediction cohorts and class-agnostic geometry pairs.
