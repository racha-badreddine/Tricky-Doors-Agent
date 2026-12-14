"""Do objects keep their hotspot id from one frame to the next? (Member 4, evaluation)

Each world object (``kind != "ui"``: HUD buttons come from a fixed detector and would inflate the
numbers) is compared with the previous observation of the *same scene* in the same run, by box
overlap (IoU >= ``MATCH_IOU``, best overlap first, one-to-one):

* ``same_id``   matched, same id                     -> ids are stable
* ``renamed``   matched, but a different id          -> memory/perception id matching failed (Member 2)
* ``unmatched`` no previous box near it              -> the detector reported something else (Member 1)

``RunRecorder`` writes these per frame into ``observations/obs_XXXX.json`` and the run totals into
``result.json``. For an existing run folder:  ``python -m tricky_doors.eval.id_stability runs/<run>``
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

MATCH_IOU = 0.5
Box = tuple[int, int, int, int]


def _iou(a: Box, b: Box) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _objects(obs: Mapping[str, Any]) -> list[tuple[str, Box]]:
    return [(h["id"], tuple(h["bbox"])) for h in obs.get("hotspots", []) if h.get("kind") != "ui"]


def compare(previous: Mapping[str, Any], current: Mapping[str, Any]) -> dict[str, int]:
    """Counts for one frame against the previous frame of the same scene."""
    prev, cur = _objects(previous), _objects(current)
    pairs = sorted(((_iou(c[1], p[1]), i, j) for i, c in enumerate(cur) for j, p in enumerate(prev)), reverse=True)
    used_c: set[int] = set()
    used_p: set[int] = set()
    same = renamed = 0
    for score, i, j in pairs:
        if score < MATCH_IOU:
            break
        if i in used_c or j in used_p:
            continue
        used_c.add(i)
        used_p.add(j)
        if cur[i][0] == prev[j][0]:
            same += 1
        else:
            renamed += 1
    return {"objects": len(cur), "same_id": same, "renamed": renamed, "unmatched": len(cur) - same - renamed}


class IdStability:
    """Running totals over a run; ``add`` returns the frame's counts (None for a scene seen first)."""

    def __init__(self) -> None:
        self._last: dict[str, Mapping[str, Any]] = {}
        self.totals = {"frames": 0, "objects": 0, "same_id": 0, "renamed": 0, "unmatched": 0}

    def add(self, obs: Mapping[str, Any]) -> dict[str, int] | None:
        scene = obs.get("scene_id")
        prev = self._last.get(scene)
        self._last[scene] = obs
        if prev is None:
            return None
        counts = compare(prev, obs)
        self.totals["frames"] += 1
        for k, v in counts.items():
            self.totals[k] += v
        return counts

    def summary(self) -> dict[str, Any]:
        t = dict(self.totals)
        matched = t["same_id"] + t["renamed"]
        t["kept_id_rate"] = round(t["same_id"] / matched, 3) if matched else None      # of re-detected objects
        t["redetected_rate"] = round(matched / t["objects"], 3) if t["objects"] else None
        return t


def from_observations(observations: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    tracker = IdStability()
    for obs in observations:
        tracker.add(obs)
    return tracker.summary()


def from_run(run_dir: str | Path) -> dict[str, Any]:
    files = sorted(Path(run_dir, "observations").glob("obs_*.json"))
    return from_observations(json.loads(f.read_text(encoding="utf-8"))["observation"] for f in files)


def main(argv: list[str] | None = None) -> int:
    for run in argv if argv is not None else sys.argv[1:]:
        print(run, json.dumps(from_run(run)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
