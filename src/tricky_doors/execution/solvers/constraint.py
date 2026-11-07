"""Constraint-placement solvers (Member 5). Pure functions, no I/O: easy to unit-test on fixtures/boards."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tricky_doors.core.registries import SOLVERS


def solve_csp(
    domains: dict[str, list[Any]], ok: Callable[[dict[str, Any]], bool]
) -> dict[str, Any] | None:
    """Generic backtracking: assign variables in order; ``ok`` checks a partial assignment."""
    names = list(domains)

    def go(i: int, assign: dict[str, Any]) -> dict[str, Any] | None:
        if i == len(names):
            return dict(assign)
        for v in domains[names[i]]:
            assign[names[i]] = v
            if ok(assign):
                r = go(i + 1, assign)
                if r:
                    return r
            del assign[names[i]]
        return None

    return go(0, {})


@SOLVERS.register("queens")
def solve_queens(state: dict[str, Any]) -> list[str] | None:
    """state: {"n": N, "cell_xy": {"r,c": [x,y]}}. Returns cells to tap (no two queens attack)."""
    n = int(state["n"])

    def ok(a: dict[str, int]) -> bool:
        rows = list(a)
        for i, r1 in enumerate(rows):
            for r2 in rows[:i]:
                c1, c2 = a[r1], a[r2]
                if c1 == c2 or abs(c1 - c2) == abs(int(r1) - int(r2)):
                    return False
        return True

    sol = solve_csp({str(r): list(range(n)) for r in range(n)}, ok)
    return [f"{r},{c}" for r, c in sol.items()] if sol else None
