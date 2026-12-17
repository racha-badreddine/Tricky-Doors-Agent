from __future__ import annotations

import importlib

BUILTIN_MODULES = [
    "tricky_doors.sim.simulator",
    "tricky_doors.perception.observe",
    "tricky_doors.exploration.explore_skill",
    "tricky_doors.strategy.investigate_skill",
    "tricky_doors.strategy.leave_puzzle_skill",
    "tricky_doors.strategy.sweep_skill",
    "tricky_doors.strategy.leave_screen_skill",
    "tricky_doors.strategy.enter_code_skill",
    "tricky_doors.strategy.llm_direct_skill",
    "tricky_doors.strategy.llm_client",
    "tricky_doors.strategy.router",
    "tricky_doors.execution.android",
    "tricky_doors.execution.replay",
    "tricky_doors.execution.plan_skill",
    "tricky_doors.execution.solve_skill",
    "tricky_doors.execution.solvers.constraint",
    "tricky_doors.execution.solvers.sliding",
]

_loaded = False


def load_components(extra: list[str] | None = None) -> None:
    """Import modules so their ``@REGISTRY.register`` decorators run."""
    global _loaded
    if not _loaded:
        for mod in BUILTIN_MODULES:
            importlib.import_module(mod)
        _loaded = True
    for mod in extra or []:
        importlib.import_module(mod)
