"""Wiring: config -> concrete components. The only place that knows every layer."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from tricky_doors.contracts.skill import SkillContext, SolverSkill
from tricky_doors.core.config import AppConfig
from tricky_doors.core.plugins import load_components
from tricky_doors.core.protocols import Device, LLMClient, Perceiver
from tricky_doors.core.registries import DEVICES, LLMS, PERCEIVERS, SKILLS
from tricky_doors.memory.long_term import LongTermMemory
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.strategy.llm_client import BudgetedLLM
from tricky_doors.strategy.router import build_router


@dataclass
class Components:
    device: Device
    perceiver: Perceiver
    llm: LLMClient
    skills: dict[str, SolverSkill]
    router: Any
    world: WorldModel


def build(cfg: AppConfig) -> Components:
    load_components(cfg.plugins)
    device = DEVICES.create(cfg.device.kind, **cfg.device.options)
    perceiver = PERCEIVERS.create(cfg.perception.kind, **cfg.perception.options)
    llm = BudgetedLLM(LLMS.create(cfg.llm.kind, **cfg.llm.options), cfg.llm.call_budget)
    ctx = SkillContext(llm=llm, rng=random.Random(cfg.run.seed))
    skills = {name: SKILLS.create(name, ctx, **opts) for name, opts in cfg.skills.items()}
    if not skills:
        raise ValueError("config enables no skills; add at least 'explore' under skills:")
    router = build_router(cfg.router, skills, llm, cfg.memory.view_max_chars)
    mem = cfg.memory
    long_term = LongTermMemory.load(mem.long_term.path) if mem.long_term.enabled else None
    opts = {"short_term_size": mem.short_term.size, "long_term": long_term,
            "puzzle_solved_frames": mem.puzzle_solved_frames, "keep_empty_look": mem.keep_empty_look,
            "drop_taken": mem.drop_taken, "kept_max_attempts": mem.kept_max_attempts}
    world = (
        WorldModel.load(mem.path, **opts)
        if mem.load_on_start and mem.path and _exists(mem.path)
        else WorldModel(**opts)
    )
    if mem.feed_perception:
        connect_hotspot_history(perceiver, world)
    return Components(device, perceiver, llm, skills, router, world)


def connect_hotspot_history(perceiver: Any, world: WorldModel) -> None:
    """Let perception reuse memory's hotspot ids: same object on the same screen -> same id.

    * remote client (``hotspot_history_source``): sends ``world.hotspot_snapshot()`` to the server;
    * model perceiver in this process (``hotspot_history_provider``): asks memory per scene.
    Perceivers without either hook (sim, replay) are left alone.
    """
    if hasattr(perceiver, "hotspot_history_source"):
        perceiver.hotspot_history_source = world.hotspot_snapshot
    elif hasattr(perceiver, "hotspot_history_provider"):
        from tricky_doors.perception.memory_history import provider  # noqa: PLC0415 (vision extras)

        def tracks(scene_id: str):
            return [t.model_dump(mode="json") for t in world.hotspot_tracks(scene_id)], world.clock

        perceiver.hotspot_history_provider = provider(tracks)


def _exists(path: str) -> bool:
    from pathlib import Path

    return Path(path).exists()
