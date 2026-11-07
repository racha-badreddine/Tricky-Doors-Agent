"""Heuristics that rank hotspots / (item, hotspot) pairs (Member 3 owns the heuristics)."""

from __future__ import annotations

from tricky_doors.contracts.observation import Hotspot
from tricky_doors.memory.world_model import WorldModel

_KIND_PRIOR = {"door": 0.7, "container": 0.9, "puzzle": 0.9, "item": 0.8, "unknown": 0.5, "ui": 0.1}


def hotspot_score(world: WorldModel, h: Hotspot) -> float:
    """Higher = try sooner. Replace with something smarter once real data exists."""
    return _KIND_PRIOR.get(h.kind, 0.5)


def pair_score(world: WorldModel, scene_id: str, item: str, h: Hotspot) -> float:
    """How promising is using ``item`` on ``h``? 0 = don't bother.

    Hotspots we already tapped without any effect look "locked", so they score highest.
    Hotspots that already did something (gave an item, moved us) score 0.
    """
    if world.fact(f"{scene_id}/{h.id}", "opens_with"):
        return 0.0                      # already opened with something: don't repeat
    taps = [a for a in world.attempts_on(scene_id, h.id) if a.item is None]
    if not taps:
        return 0.3                      # never tapped: Explore should look at it first
    if all(a.outcome == "no_change" for a in taps):
        return 1.0
    return 0.0
