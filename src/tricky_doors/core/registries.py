"""The global registries. Import the registry, never instantiate components directly."""

from __future__ import annotations

from typing import Any

from .registry import Registry

DEVICES: Registry[Any] = Registry("device")          # screenshot/tap backends (sim, replay, android)
PERCEIVERS: Registry[Any] = Registry("perceiver")    # frame -> Observation
LLMS: Registry[Any] = Registry("llm")                # language-model clients
SKILLS: Registry[Any] = Registry("skill")            # SolverSkill implementations
SOLVERS: Registry[Any] = Registry("solver")          # puzzle-family solvers (pure functions)
ROUTERS: Registry[Any] = Registry("router")          # routing strategies (B1 rule, B2 llm, fixed)
