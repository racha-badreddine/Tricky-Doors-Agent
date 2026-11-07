"""Interfaces between layers. Everything swappable is defined here as a Protocol."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from tricky_doors.contracts.observation import Observation


@runtime_checkable
class Device(Protocol):
    """Where frames come from and where actions go (emulator, phone, replay, simulator)."""

    def size(self) -> tuple[int, int]: ...
    def screenshot(self) -> Any: ...                       # opaque frame handed to the Perceiver
    def tap(self, x: int, y: int) -> None: ...
    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None: ...
    def reset(self) -> None: ...                           # back to a known start state
    def is_done(self) -> bool: ...                         # sim/test oracle; real devices return False


@runtime_checkable
class Perceiver(Protocol):
    def observe(self, frame: Any, step: int) -> Observation: ...


@runtime_checkable
class LLMClient(Protocol):
    def complete(self, prompt: str) -> str: ...
    def choose(self, prompt: str, options: list[str]) -> str | None:
        """Pick one of ``options`` (or None to abstain). Callers validate the answer."""
        ...
