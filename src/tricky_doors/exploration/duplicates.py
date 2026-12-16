"""Merge boxes that show the same object (Member 3, issue #105).

On the phone one table close-up held four "small vase" and four "jar" boxes, several of them on the
same object, so exploration tapped one object again and again. ``group`` puts such boxes together;
exploration then treats a group as one object (``scoring.candidates`` keeps one box of it, and an
attempt on any member counts for the group).

Two boxes belong together when

* they have the same label (whole tokens, ``kind`` is ignored) and overlap with IoU >=
  ``same_label_iou``, or ``nest_share`` of the smaller box lies inside the larger one;
* or they have different labels and are nearly the same box (IoU >= ``cross_label_iou``).
  Nested boxes with different labels stay apart: they may be real sub-objects.

Boxes that only stand next to each other (the blocks of a board) are never merged. Two safeguards:

* Groups are never joined with each other: a box enters one group, when it matches the group's
  representative or a member with its own label. A thin box lying across two objects therefore
  cannot chain them into one.
* A box holding ``cluster_min_boxes`` or more boxes of its own label that do not touch each other
  (a "puzzle structure" box over the whole board) is a container of objects, not a copy of them:
  it only merges with a nearly identical box.

The representative is the first member in ``rank`` order (highest first), ties by larger box, then
position, so it does not depend on the order perception lists the boxes in. Pure functions.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from tricky_doors.contracts.observation import Hotspot

from .hud import is_back, is_blocked
from .words import tokens

# Merged into scoring.DEFAULTS (skills.explore options).
DUPLICATE_DEFAULTS: dict[str, Any] = {
    "merge_duplicates": True,
    "same_label_iou": 0.3,      # same label: overlap this much is the same object
    "nest_share": 0.7,          # same label: ... or this share of the smaller box inside the larger one
    "cross_label_iou": 0.7,     # different labels: only nearly identical boxes
    "cluster_min_boxes": 3,     # a box over this many separate boxes of its label is not their copy
}

Box = tuple[int, int, int, int]


def _area(b: Box) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inter(a: Box, b: Box) -> int:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _iou(a: Box, b: Box) -> float:
    inter = _inter(a, b)
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.0


def _nested(a: Box, b: Box) -> float:
    """Share of the smaller box that lies inside the other."""
    small = min(_area(a), _area(b))
    return _inter(a, b) / small if small > 0 else 0.0


def _label(h: Hotspot) -> tuple[str, ...]:
    return tuple(tokens(h.label or h.id))


def _is_cluster(box: Hotspot, spots: Sequence[Hotspot], opts: Mapping[str, Any]) -> bool:
    """``box`` covers at least ``cluster_min_boxes`` mutually separate boxes of its own label."""
    need = int(opts["cluster_min_boxes"])
    if need <= 0:
        return False
    inner = [
        s for s in spots
        if s is not box and _label(s) == _label(box) and _area(s.bbox) < _area(box.bbox)
        and _nested(s.bbox, box.bbox) >= float(opts["nest_share"])
    ]
    separate: list[Hotspot] = []                     # greedy: smallest first fits the most
    for s in sorted(inner, key=lambda s: (_area(s.bbox), s.bbox)):
        if all(_inter(s.bbox, t.bbox) == 0 for t in separate):
            separate.append(s)
    return len(separate) >= need


def group(
    spots: Sequence[Hotspot], opts: Mapping[str, Any], rank: Callable[[Hotspot], float],
) -> list[list[Hotspot]]:
    """``spots`` split into objects; each list starts with its representative.

    Back, ``ui`` and blocked controls are never merged.
    """
    alone = [h for h in spots if is_back(h) or h.kind == "ui" or is_blocked(h, opts)]
    fixed = {id(h) for h in alone}
    pool = [h for h in spots if id(h) not in fixed]
    if not opts["merge_duplicates"]:
        return [[h] for h in spots]
    clusters = {id(h) for h in pool if _is_cluster(h, pool, opts)}

    def match(a: Hotspot, b: Hotspot) -> bool:
        overlap = _iou(a.bbox, b.bbox)
        if _label(a) == _label(b) and id(a) not in clusters and id(b) not in clusters:
            return overlap >= float(opts["same_label_iou"]) or _nested(a.bbox, b.bbox) >= float(opts["nest_share"])
        return overlap >= float(opts["cross_label_iou"])

    out: list[list[Hotspot]] = []
    for h in sorted(pool, key=lambda h: (-rank(h), -_area(h.bbox), h.bbox, h.id)):
        hits = [
            g for g in out
            if match(g[0], h) or any(_label(m) == _label(h) and match(m, h) for m in g[1:])
        ]
        if hits:
            max(hits, key=lambda g: max(_iou(m.bbox, h.bbox) for m in g)).append(h)
        else:
            out.append([h])
    return out + [[h] for h in alone]
