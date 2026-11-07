"""Sliding-tile solver (Member 5): BFS over board states."""

from __future__ import annotations

from collections import deque
from typing import Any

from tricky_doors.core.registries import SOLVERS


@SOLVERS.register("sliding")
def solve_sliding(state: dict[str, Any]) -> list[str] | None:
    """state: {"board": [..9 ints, 0 = blank..], "cell_xy": {"0".."8": [x, y]}}.

    Returns the cell index to tap for each move (the tile that slides into the blank).
    """
    start = tuple(state["board"])
    n = int(len(start) ** 0.5)
    goal = tuple(list(range(1, n * n)) + [0])
    queue: deque[tuple[tuple[int, ...], list[str]]] = deque([(start, [])])
    seen = {start}
    while queue:
        board, path = queue.popleft()
        if board == goal:
            return path
        z = board.index(0)
        r, c = divmod(z, n)
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n:
                t = nr * n + nc
                nb = list(board)
                nb[z], nb[t] = nb[t], nb[z]
                key = tuple(nb)
                if key not in seen:
                    seen.add(key)
                    queue.append((key, [*path, str(t)]))
    return None
