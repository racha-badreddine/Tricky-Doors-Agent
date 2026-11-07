"""Sanity checks on observations (Member 1) so garbage never reaches memory."""

from __future__ import annotations

from tricky_doors.contracts.observation import Observation


def validate(obs: Observation, screen: tuple[int, int] = (1080, 1920)) -> list[str]:
    """Return a list of problems (empty = fine)."""
    problems = []
    for h in obs.hotspots:
        x1, y1, x2, y2 = h.bbox
        if not (0 <= x1 < x2 <= screen[0] and 0 <= y1 < y2 <= screen[1]):
            problems.append(f"hotspot {h.id} bbox out of screen: {h.bbox}")
    ids = [h.id for h in obs.hotspots]
    if len(ids) != len(set(ids)):
        problems.append("duplicate hotspot ids")
    return problems
