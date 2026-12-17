# Duplicate boxes and novelty

Issue #105. Code: `exploration/duplicates.py`, `scoring.object_groups`, `scoring.is_novel`.

## One object, several boxes

Real perception lists one object several times, often under different labels. `scoring.candidates` keeps
one box per object, so explore, the sweep, the frontier and candidate pairs see objects, not boxes.

| Two boxes are one object when | Option (default) |
|---|---|
| same label (words, kind ignored) and IoU at least | `same_label_iou` (0.3) |
| same label and this share of the smaller box is inside the larger | `nest_share` (0.7) |
| different labels and IoU at least | `cross_label_iou` (0.7) |

* A box joins one group only; groups are never joined, so a thin box over two objects cannot chain them.
* A box over `cluster_min_boxes` (3) or more separate boxes of its own label is a container, not a copy.
* The representative has the highest layout-independent score (kind, label and pickup words), then the
  larger box.
* An attempt on any member, under any of its ids (`spatial`, memory's tried places), counts for the object.
* `merge_duplicates: false` turns merging off.

## Novelty

An untapped box inside a box whose last tap changed something is "new". Two kinds of noise are left out:
a changed box that is not an object (a wall or floor behind a board), and a box that overlaps the tapped box
with IoU at least `iou_threshold` (the tapped object, detected again).

## Simulator

`perception.options.dup_noise: P` repeats a hotspot's box two or three times with probability P (the same
copies in every frame). `scenarios/dead_chain.yaml` is the chain of the phone run.

## Known limitations

* A bottle whose top is one box ("jar") and whose lower half is another ("small broom") stays two objects
  (IoU 0.57, under `cross_label_iou`).
* Nested boxes with different labels stay apart, so a detail of an object (a sub-box of a book) is tapped on
  its own, and can still count as "new".
* A part of a block with no sibling of its own label stays apart from the block.
* A screw on a bar with the bar's label is merged with the bar: tapping the screw counts for the bar.
* Grouping does not correct wrong labels.
