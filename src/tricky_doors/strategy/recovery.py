"""Stuck detection (Member 4): STUCK event when nothing new was learned for N steps."""

from __future__ import annotations

from tricky_doors.memory.world_model import WorldModel


class StuckDetector:
    def __init__(self, patience: int = 12) -> None:
        self.patience = patience
        self._last_signature: tuple | None = None
        self._since = 0

    def update(self, world: WorldModel) -> bool:
        s = world.state
        sig = (len(s.scenes), len(s.inventory), len(s.transitions), len(s.facts), len(s.clues))
        if sig != self._last_signature:
            self._last_signature, self._since = sig, 0
            return False
        self._since += 1
        return self._since >= self.patience
