"""Run N episodes of one config (Member 4)."""

from __future__ import annotations

from pathlib import Path

from tricky_doors.app.agent import Agent, EpisodeResult
from tricky_doors.app.build import build
from tricky_doors.core.config import load_config


def run_episodes(config_path: str | Path, n: int = 1, overrides: dict | None = None) -> list[EpisodeResult]:
    out = []
    for i in range(n):
        ov = {"run": {"seed": i}}
        if overrides:
            ov.update(overrides)
        cfg = load_config(config_path, ov)
        out.append(Agent(cfg, build(cfg)).run())
    return out
