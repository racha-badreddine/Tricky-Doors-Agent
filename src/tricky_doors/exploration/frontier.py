"""Which scenes still have untried hotspots (Member 3)."""

from __future__ import annotations

from tricky_doors.memory.world_model import WorldModel


def frontier_scenes(world: WorldModel) -> list[str]:
    return [sid for sid in world.state.scenes if world.untried_hotspots(sid)]
