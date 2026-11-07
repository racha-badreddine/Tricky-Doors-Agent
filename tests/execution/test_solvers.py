from tricky_doors.core.plugins import load_components
from tricky_doors.core.registries import SOLVERS

load_components()


def _queens_ok(cells):
    pts = [tuple(map(int, c.split(","))) for c in cells]
    for i, (r1, c1) in enumerate(pts):
        for r2, c2 in pts[:i]:
            assert c1 != c2 and abs(c1 - c2) != abs(r1 - r2)


def test_queens_6():
    xy = {f"{r},{c}": [c, r] for r in range(6) for c in range(6)}
    sol = SOLVERS.get("queens")({"n": 6, "cell_xy": xy})
    assert len(sol) == 6
    _queens_ok(sol)


def test_sliding_solves_scrambled_board():
    board = [1, 2, 3, 4, 0, 6, 7, 5, 8]
    moves = SOLVERS.get("sliding")({"board": board})
    assert moves
    b = list(board)
    for cell in map(int, moves):                 # replay: tile at `cell` slides into the blank
        z = b.index(0)
        b[z], b[cell] = b[cell], b[z]
    assert b == [1, 2, 3, 4, 5, 6, 7, 8, 0]


def test_sliding_already_solved_returns_empty():
    assert SOLVERS.get("sliding")({"board": [1, 2, 3, 4, 5, 6, 7, 8, 0]}) == []
