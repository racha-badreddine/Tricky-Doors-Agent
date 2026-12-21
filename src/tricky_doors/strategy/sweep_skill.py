"""sweep (Member 4): tap a close-up's grid once every detected object there was tried.

Why: on the phone, perception names objects it cannot place (15 Dec: two keys in plain view, no box on
them). Sweeping finds what detection missed. It is cheap only with the agent's fast path
(``run.fast_no_change``): a tap that changes nothing costs two screenshots, not a model call.

The grid is Member 3's (``exploration/sweep.py``, docs/exploration/sweep.md): which cells, what is
masked (HUD, inventory) or already covered, and the centre-out order. This skill adds:

* **eligibility**, as suggested there: a close-up (``is_closeup``), no detected object left untried
  (``untried_objects``), no recognised puzzle (solve_puzzle / leave_puzzle handle those), cells left
  (``sweep_remaining``) and taps left (``max_taps``);
* **where in a cell to tap** (``order: detail``, needs the screenshot the agent shares): on the spot with
  the most edges in the cell, not on its centre, and cells with the most detail first. A key is smaller
  than a cell; a centre tap only hits it by chance. Cells with less detail than ``min_detail`` are
  skipped (plain wood, the dark border around a panel). Without a screenshot (simulator) it taps
  Member 3's centres in Member 3's order;
* **coverage**: each tapped cell's centre is passed back as ``tapped_points`` (``Attempt`` has no
  ``xy``), so a cell is tapped once even when the tap went to its detail spot;
* **STUCK**: dozens of no-effect taps are expected, so the stuck counter pauses while it runs
  (``pauses_stuck``, read by app/agent.py).

A tap that changes the screen ends the skill (DONE): the router re-plans on a fresh observation. When
the grid is used up, explore's leave-unproductive rule (``unproductive_wait_untried: true``) taps back.

Options: Member 3's ``sweep_*`` options (``sweep_grid``, ``sweep_passes``, ...) and explore's HUD/box
options, plus ``max_taps``, ``blind_max_taps`` (screens with no object at all), ``order`` (``detail`` |
``centre``), ``min_detail``, ``spot_px``.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Proposal, SkillContext, SolverSkill, Termination
from tricky_doors.core.registries import SKILLS
from tricky_doors.exploration.exits import likely_exit
from tricky_doors.exploration.frontier import frontier_scenes
from tricky_doors.exploration.hud import is_back
from tricky_doors.exploration.scoring import candidates
from tricky_doors.exploration.sweep import Cell, is_closeup, sweep_cells, sweep_options, untried_objects
from tricky_doors.memory.world_model import WorldModel

OWN: dict[str, Any] = {
    "max_taps": 40,          # taps per scene
    "blind_max_taps": 40,    # taps per scene while perception gives it no object at all (nothing else can act)
    "order": "detail",       # detail: most detailed cells first, tap on their detail; centre: Member 3's grid as is
    "min_detail": 0.02,      # share of edge pixels a cell needs (order: detail; 0 = tap every cell)
    "spot_px": 60,           # size of the window that finds the most detailed spot in a cell
    "closeup_spot_inner": 1.0,   # in a close-up, the spot is searched in this central share of the cell (1 = all)
    "rooms": False,          # also sweep a room once every object there was tried and no frontier is left
    "room_first_taps": 0,    # with ``rooms``: the first taps of a room sweep come as soon as its objects were tried,
                             # even while explore still has frontiers (the rest waits for "no frontier left")
    "closeup_first_taps": 0,   # a close-up whose objects were all tried gets this many sweep taps before explore
                               # may leave it (router); 0 = off
}
_SCALE = 4                   # the screenshot is shrunk this much to find detail

Point = tuple[int, int]


def edge_map(frame: Any) -> Any:
    """Edge pixels of a screenshot at 1/``_SCALE`` size (numpy bool array), or None when unavailable."""
    try:
        import numpy as np  # noqa: PLC0415 (vision extra)
        from PIL import Image, ImageFilter  # noqa: PLC0415
    except ImportError:
        return None
    try:
        if isinstance(frame, (bytes, bytearray)):
            im = Image.open(BytesIO(frame))
        elif isinstance(frame, Path):
            im = Image.open(frame)
        elif hasattr(frame, "convert") and hasattr(frame, "mode"):
            im = frame
        else:
            return None
        im = im.convert("L")
    except (OSError, ValueError):
        return None
    w, h = im.size
    small = im.resize((max(1, w // _SCALE), max(1, h // _SCALE))).filter(ImageFilter.FIND_EDGES)
    return np.asarray(small, dtype=np.uint8) > 40


def detail_spot(edges: Any, box: tuple[int, int, int, int], window_px: int) -> tuple[float, Point | None]:
    """(share of edge pixels in ``box``, centre of its most detailed ``window_px`` window) in screen px."""
    import numpy as np  # noqa: PLC0415 (edges exist, so numpy does)

    x1, y1 = max(0, box[0] // _SCALE), max(0, box[1] // _SCALE)
    x2, y2 = min(edges.shape[1], max(x1 + 1, box[2] // _SCALE)), min(edges.shape[0], max(y1 + 1, box[3] // _SCALE))
    sub = edges[y1:y2, x1:x2]
    if sub.size == 0 or not sub.any():
        return 0.0, None
    k = max(1, min(window_px // _SCALE, sub.shape[0], sub.shape[1]))
    integral = np.pad(sub.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    sums = integral[k:, k:] - integral[:-k, k:] - integral[k:, :-k] + integral[:-k, :-k]
    r, c = np.unravel_index(int(sums.argmax()), sums.shape)
    return float(sub.mean()), ((x1 + c + k / 2) * _SCALE, (y1 + r + k / 2) * _SCALE)


@SKILLS.register("sweep")
class SweepSkill(SolverSkill):
    name = "sweep"
    description = ("tap a grid over a close-up to find objects perception missed, once every detected "
                   "object there was tried")
    pauses_stuck = True      # up to max_taps taps that change nothing are expected: STUCK waits (app/agent.py)

    def __init__(self, ctx: SkillContext | None = None, **options: Any) -> None:
        super().__init__(ctx, **options)
        self.own = {**OWN, **{k: v for k, v in options.items() if k in OWN}}
        if self.own["order"] not in ("detail", "centre"):
            raise ValueError(f"sweep order must be 'detail' or 'centre', got {self.own['order']!r}")
        self.opts = sweep_options({k: v for k, v in options.items() if k not in OWN})
        self.cells_done: dict[str, list[Point]] = {}   # scene -> centres of tapped cells (tapped_points)
        self.taps: dict[str, list[Point]] = {}         # scene -> where the taps really went (logs)
        self.found: set[str] = set()                   # scenes where a sweep tap changed something
        self._edges_for: Any = None
        self._edges: Any = None

    # ------------------------------------------------------------------ helpers
    def _size(self) -> tuple[int, int] | None:
        size = self.ctx.extras.get("frame_size")
        return tuple(size) if size else None

    def _edge_map(self) -> Any:
        frame = self.ctx.extras.get("frame")
        if frame is None or self.own["order"] != "detail":
            return None
        if frame is not self._edges_for:
            self._edges_for, self._edges = frame, edge_map(frame)
        return self._edges

    def plan(self, world: WorldModel) -> list[tuple[Cell, Point]]:
        """Cells still to tap here and where to tap each, in tap order."""
        here = world.scene_id or ""
        size = self._size()
        cells = sweep_cells(world, here, self.opts, tapped_points=self.cells_done.get(here, ()), screen=size)
        edges = self._edge_map()
        closeup = is_closeup(world, here)   # rooms keep the whole cell (21 Dec: the dagger is at a cell's edge)
        if edges is None or size is None or abs(edges.shape[1] * _SCALE - size[0]) > 2 * _SCALE:
            return [(c, c.xy) for c in cells]
        scored = []
        for i, c in enumerate(cells):
            detail, spot = detail_spot(edges, c.bbox, int(self.own["spot_px"]))
            inner = float(self.own["closeup_spot_inner"]) if closeup else 1.0
            if inner < 1.0 and spot is not None:
                # 21 Dec run 081436: the ruby fills the mask's left eye; the eye's cell was tapped on the ornament
                # at its edge (most edges), 40 px from the eye. Near the centre the spot stays on what is there.
                x1, y1, x2, y2 = c.bbox
                hw, hh = (x2 - x1) * inner / 2, (y2 - y1) * inner / 2
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                core = (int(cx - hw), int(cy - hh), int(cx + hw), int(cy + hh))
                spot = detail_spot(edges, core, min(int(self.own["spot_px"]), int(2 * hw), int(2 * hh)))[1] or spot
            if detail >= float(self.own["min_detail"]):
                scored.append((-detail, i, c, (int(spot[0]), int(spot[1])) if spot else c.xy))
        scored.sort(key=lambda t: (t[0], t[1]))         # most detail first; ties keep Member 3's order
        return [(c, p) for _, _, c, p in scored]

    def _blocking_untried(self, world: WorldModel, here: str) -> list:
        """Untried objects to try before the sweep: all but the likely exits (Member 3's ``exits``: the big
        object of a close-up, doors, locks, boards...). 16 Dec: the chest was the only object of its close-up;
        tapping it opened the lock board and the key lying next to it was never tried. Sweep first."""
        fresh = untried_objects(world, here, self.opts)
        return [h for h in fresh if not likely_exit(world, here, h, self.opts, self._size())]

    def blind(self, world: WorldModel, here: str) -> bool:
        """Perception gave no object at all on this screen (18 Dec: a room boxed as empty, so the agent waited
        until the phone locked). The grid then taps it whatever kind of screen it is: in a room the big things
        (chest, fireplace, door) are hit by a few cells and open their close-ups."""
        return not [h for h in candidates(world, here, self.opts) if not is_back(h) and h.kind != "ui"]

    def _budget_left(self, scene: str, blind: bool = False) -> bool:
        """Taps left here. A blind screen has its own, larger budget: nothing but the grid can act on it.

        21 Dec run 144122 (B2 pick, step 64 on): perception boxed nothing in the main room on any look; the sweep
        stopped at its 16 taps with 21 cells left, and explore, with no object and no back control, proposed
        "wait" for the rest of the run on an unchanged screen."""
        limit = max(int(self.own["max_taps"]), int(self.own["blind_max_taps"])) if blind else int(self.own["max_taps"])
        return len(self.taps.get(scene, [])) < limit

    # ------------------------------------------------------------------ skill
    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        here = world.scene_id
        if not here or world.puzzle_kind:
            return False
        blind = self.blind(world, here)
        if not self._budget_left(here, blind):
            return False
        if not blind:
            if is_closeup(world, here) and self._blocking_untried(world, here):
                return False                          # untried non-exits: explore first
            if not is_closeup(world, here) and not self._room_done(world, here):
                return False                          # rooms: explore (and walk to frontiers) first
        return bool(self.plan(world))

    def _room_done(self, world: WorldModel, here: str) -> bool:
        """A room the sweep may tap: every object tried and explore has no frontier left (``rooms`` option).

        21 Dec run 012513: from step 181 explore said "no frontier left; retrying best hotspot" eight times in the
        room while the cobweb close-up (simple key) was never found: perception never boxed it, only a grid tap
        on that corner opens it (found that way by luck on 18 Dec, through a box around the shelf).
        """
        if not self.own["rooms"] or untried_objects(world, here, self.opts):
            return False
        # 21 Dec run 081436: the table close-up (key with monograms, small ladder) opens only from a tap on the
        # things on the table; perception's "wooden table" box was tapped at its centre (no effect) and the room
        # always had a frontier, so the room sweep never came; the close-up opened at step 250, the last one.
        return len(self.taps.get(here, [])) < int(self.own["room_first_taps"]) or not frontier_scenes(world)

    def sweep_first(self, world: WorldModel) -> bool:
        """A close-up whose objects were all tried and that got fewer than ``closeup_first_taps`` sweep taps.

        21 Dec run 012513: the mask close-up (ruby) was left after one tap on both visits; the LLM chose explore,
        which walked away, though the sweep was eligible ("all grid cells have been tapped", it wrote: none was).
        On 20 Dec the ruby came after a few taps around the mask. The router then leaves explore out.
        """
        here = world.scene_id or ""
        if here and not is_closeup(world, here) and not world.puzzle_kind and self._room_done(world, here):
            # A room where explore could only retry a tried object. 20 Dec run 190208: a room sweep tap at
            # (1298, 30) opened the knife close-up (step 97); 21 Dec 012513 never swept the room: no knife, and the
            # replay at step 198 shows taps 5 and 12 of a room sweep on the dagger and on the cobweb.
            return True
        n = int(self.own["closeup_first_taps"])
        return (n > 0 and bool(here) and is_closeup(world, here) and not world.puzzle_kind
                and len(self.taps.get(here, [])) < n and not untried_objects(world, here, self.opts))

    def estimate_cost(self, world: WorldModel, goal: Goal) -> float:
        return 4.0

    def explain(self, world: WorldModel, goal: Goal) -> str:
        return f"every detected object here was tried; {len(self.plan(world))} grid cell(s) left to tap"

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        here = world.scene_id or ""
        todo = self.plan(world)
        if not todo:                                  # can_run was checked by the router; stay safe anyway
            return Proposal(actions=[Action(kind=ActionKind.WAIT)], rationale="sweep: no cell left")
        cell, point = todo[0]
        self.cells_done.setdefault(here, []).append(cell.xy)
        self.taps.setdefault(here, []).append(point)
        return Proposal(
            actions=[Action(kind=ActionKind.TAP, xy=point)],
            rationale=(f"sweep {len(self.taps[here])}: cell r{cell.row}c{cell.col} (pass {cell.pass_no}) "
                       f"at {point}; {len(todo) - 1} left"),
            expected="usually nothing; anything that changes is new",
        )

    def status(self, world: WorldModel) -> str | None:
        """For the LLM router: what the sweep did on this screen (None if it never swept here)."""
        here = world.scene_id or ""
        n = len(self.taps.get(here, []))
        if n == 0:
            return None
        if here in self.found:
            return f"the sweep found something on this screen ({n} grid taps)"
        left = len(self.plan(world)) if self._budget_left(here, self.blind(world, here)) else 0
        if left:
            return f"sweep in progress here: {n} grid taps changed nothing, {left} cells left"
        return f"this screen was swept: {n} grid taps, nothing changed"

    def check_termination(self, world: WorldModel, feedback: Feedback) -> Termination:
        if feedback.scene_after != feedback.scene_before or feedback.changed or feedback.gained_items:
            self.found.add(feedback.scene_before)
            return Termination.DONE                   # something happened: re-plan on a fresh observation
        return Termination.CONTINUE
