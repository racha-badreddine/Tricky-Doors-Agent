"""Save/load WorldState as JSON (pair with an emulator snapshot when you reset the game)."""

from __future__ import annotations

from pathlib import Path

from .tables import WorldState


def save_state(state: WorldState, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(state.model_dump_json(indent=2), encoding="utf-8")


def load_state(path: str | Path) -> WorldState:
    return WorldState.model_validate_json(Path(path).read_text(encoding="utf-8"))
