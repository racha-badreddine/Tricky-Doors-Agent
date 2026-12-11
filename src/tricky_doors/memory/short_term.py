"""Short-term memory: the last N events that went through ``WorldModel.update()``.

Working memory for the current episode only: never persisted, cleared by ``start_episode()``.
It records what happened, it decides nothing; nothing in memory reads it back.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

DEFAULT_SIZE = 20


@dataclass(frozen=True)
class MemoryEvent:
    step: int
    kind: str                  # "observation" | "feedback" | "goal_change" | "fact" | "contradiction"
    scene: str | None
    action: str | None = None  # Action.describe() for feedback, else None
    result: str | None = None  # short outcome, e.g. "moved:study", "4 hotspots", "accepted"


class ShortTermMemory:
    def __init__(self, size: int = DEFAULT_SIZE) -> None:
        if size < 1:
            raise ValueError(f"short-term memory size must be >= 1, got {size}")
        self._events: deque[MemoryEvent] = deque(maxlen=size)

    @property
    def size(self) -> int:
        return self._events.maxlen or 0

    def __len__(self) -> int:
        return len(self._events)

    def add(self, event: MemoryEvent) -> None:
        """Called by ``WorldModel.update()`` only."""
        self._events.append(event)

    def clear(self) -> None:
        self._events.clear()

    def recent(self, n: int | None = None) -> list[MemoryEvent]:
        """The last ``n`` events (all kept ones if ``n`` is None), oldest first."""
        events = list(self._events)
        if n is None:
            return events
        return events[-n:] if n > 0 else []
