"""sweep (Member 4): tap the screen where objects are likely, once every detected object here was tried.

Why: on the phone, perception names objects it cannot place (15 Dec: two keys in plain view, no box on
them). Sweeping finds what detection missed. It is cheap only with the agent's fast path
(``run.fast_no_change``): a tap that changes nothing costs two screenshots, not a model call.

* Eligible when: the frame size is known (the agent shares the perceived frame), no puzzle is
  recognised (solve_puzzle / leave_puzzle handle those), exploration has no untried object here (back
  controls aside), and this scene still has points to tap (or a back control to leave by).
* Where: the game area (above the bottom HUD strip) is cut into cells of ``cell_px``. In each cell the
  tap goes to the spot with the most detail (edges) in the screenshot, and cells are tapped from the most
  detailed to the least: objects (keys, tools, notes) have edges, plain wood and the dark border around a
  close-up panel do not, so they come last. Without the screenshot (simulator) cells go centre first.
* Skipped: cells whose point lies in a HUD control or in a small object already tried. Large boxes (a
  table, a chest) are not skipped: what perception missed lies on them.
* After ``max_taps`` points, or when none are left, it leaves once: the back control, else the back
  key. Then the scene is done for sweep.
* A tap that changes the screen ends the skill (DONE): the router re-plans with a fresh observation, so
  explore gets the objects that appeared.

Generic: nothing here knows a level. Options: ``cell_px``, ``max_taps``, ``min_detail`` (cells with less
edge detail are never tapped, 0 = tap all), ``hud_band``, ``leave``, ``small_box_cells``.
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
from tricky_doors.exploration.hud import hud_hits, is_back, is_blocked, strip_top
from tricky_doors.exploration.scoring import explore_options, untried
from tricky_doors.memory.world_model import WorldModel

DEFAULTS: dict[str, Any] = {
    "cell_px": 140,          # cell side, in screen pixels (one tap per cell)
    "max_taps": 40,          # taps per scene before leaving
    "min_detail": 0.02,      # share of edge pixels a cell needs to be tapped at all (0 = every cell)
    "hud_band": 0.17,        # bottom share kept free when the HUD strip is not found
    "leave": True,           # tap back once the scene is swept
    "small_box_cells": 2.0,  # a tried box up to this many cells counts as covered
}
_SCALE = 4                   # the screenshot is shrunk this much to find detail

Point = tuple[int, int]


def _inside(p: Point, box: tuple[int, int, int, int]) -> bool:
    return box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]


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


@SKILLS.register("sweep")
class SweepSkill(SolverSkill):
    name = "sweep"
    description = ("tap the screen where detail suggests an object perception missed, once every detected "
                   "object here was tried; then leave the screen")

    def __init__(self, ctx: SkillContext | None = None, **options: Any) -> None:
        super().__init__(ctx, **options)
        self.opts = {**DEFAULTS, **{k: v for k, v in options.items() if k in DEFAULTS}}
        self.explore_opts = explore_options({k: v for k, v in options.items() if k not in DEFAULTS})
        self.tapped: dict[str, list[Point]] = {}      # scene -> points already tapped
        self.left: set[str] = set()                   # scenes swept and left
        self._edges_for: Any = None                   # frame the cached edge map belongs to
        self._edges: Any = None

    # ------------------------------------------------------------------ geometry
    def _size(self) -> tuple[int, int] | None:
        size = self.ctx.extras.get("frame_size")
        return tuple(size) if size else None

    def _edge_map(self) -> Any:
        frame = self.ctx.extras.get("frame")
        if frame is None:
            return None
        if frame is not self._edges_for:
            self._edges_for, self._edges = frame, edge_map(frame)
        return self._edges

    def _covered(self, world: WorldModel) -> list[tuple[int, int, int, int]]:
        """Boxes whose inside needs no tap: HUD controls, and small objects already tried."""
        spots = world.hotspots()
        opts = self.explore_opts
        hud = hud_hits(spots, opts)
        cell = float(self.opts["cell_px"]) ** 2 * float(self.opts["small_box_cells"])
        fresh = {s.id for s in self._untried_objects(world)}
        out = []
        for s in spots:
            x1, y1, x2, y2 = s.bbox
            if is_blocked(s, opts) or s.id in hud or s.kind == "ui" or is_back(s):
                out.append(s.bbox)
            elif s.id not in fresh and (x2 - x1) * (y2 - y1) <= cell:
                out.append(s.bbox)
        return out

    def _cells(self, world: WorldModel, size: tuple[int, int]) -> list[tuple[Point, float]]:
        """One (point, detail) per cell of the game area; detail is None-free (0 without a screenshot)."""
        w, h = size
        bottom = strip_top(world.hotspots(), self.explore_opts) or int(h * (1 - float(self.opts["hud_band"])))
        bottom = max(1, min(bottom, h))
        step = max(20, int(self.opts["cell_px"]))
        cols, rows = max(1, round(w / step)), max(1, round(bottom / step))
        dx, dy = w / cols, bottom / rows
        edges = self._edge_map()
        if edges is not None and abs(edges.shape[1] * _SCALE - w) > _SCALE * 2:
            edges = None                               # screenshot and frame size disagree: do not trust it
        out = []
        for r in range(rows):
            for c in range(cols):
                x1, y1 = int(c * dx), int(r * dy)
                x2, y2 = int((c + 1) * dx), int((r + 1) * dy)
                centre = ((x1 + x2) // 2, (y1 + y2) // 2)
                if edges is None:
                    out.append((centre, 0.0))
                    continue
                sub = edges[y1 // _SCALE:max(y1 // _SCALE + 1, y2 // _SCALE),
                            x1 // _SCALE:max(x1 // _SCALE + 1, x2 // _SCALE)]
                detail = float(sub.mean()) if sub.size else 0.0
                if sub.size and sub.any():             # tap where the detail is, inside the cell
                    ys, xs = sub.nonzero()
                    centre = (x1 + int(xs.mean()) * _SCALE, y1 + int(ys.mean()) * _SCALE)
                out.append((centre, detail))
        return out

    def points(self, world: WorldModel) -> list[Point]:
        """Points still to tap here: most detail first (or nearest the centre without a screenshot)."""
        size = self._size()
        if size is None:
            return []
        cells = self._cells(world, size)
        with_detail = any(d > 0 for _, d in cells)
        covered = self._covered(world)
        done = self.tapped.get(world.scene_id or "", [])
        near = max(20, int(self.opts["cell_px"])) / 2
        cx, cy = size[0] / 2, size[1] / 2
        todo = [(p, d) for p, d in cells
                if not any(_inside(p, b) for b in covered)
                and not any(abs(p[0] - q[0]) < near and abs(p[1] - q[1]) < near for q in done)
                and (not with_detail or d >= float(self.opts["min_detail"]))]
        todo.sort(key=lambda pd: (-pd[1], (pd[0][0] - cx) ** 2 + (pd[0][1] - cy) ** 2, pd[0]))
        return [p for p, _ in todo]

    # ------------------------------------------------------------------ skill
    def _untried_objects(self, world: WorldModel) -> list:
        """Explore's untried hotspots here, except back controls: leaving is sweep's last step."""
        return [h for h in untried(world, world.scene_id or "", self.explore_opts) if not is_back(h)]

    def _budget_left(self, scene: str) -> bool:
        return len(self.tapped.get(scene, [])) < int(self.opts["max_taps"])

    def _back(self, world: WorldModel):
        return next((h for h in world.hotspots() if is_back(h)), None)

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        scene = world.scene_id
        if not scene or scene in self.left or world.puzzle_kind or self._size() is None:
            return False
        if self._untried_objects(world):
            return False                              # explore first: detected objects are cheaper
        if self._budget_left(scene) and self.points(world):
            return True
        return bool(self.opts["leave"]) and self._back(world) is not None

    def estimate_cost(self, world: WorldModel, goal: Goal) -> float:
        return 4.0

    def explain(self, world: WorldModel, goal: Goal) -> str:
        scene = world.scene_id or ""
        left = len(self.points(world)) if self._budget_left(scene) else 0
        if left:
            return f"every detected object here was tried; {left} spot(s) with detail left to tap"
        return "this screen is swept: leave it"

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        scene = world.scene_id or ""
        todo = self.points(world) if self._budget_left(scene) else []
        if todo:
            p = todo[0]
            self.tapped.setdefault(scene, []).append(p)
            return Proposal(actions=[Action(kind=ActionKind.TAP, xy=p)],
                            rationale=f"sweep {len(self.tapped[scene])}: spot {p} ({len(todo) - 1} left)",
                            expected="usually nothing; anything that changes is new")
        self.left.add(scene)
        back = self._back(world)
        if back is not None:
            return Proposal(actions=[Action(kind=ActionKind.TAP, target=back.id)],
                            rationale=f"screen swept ({len(self.tapped.get(scene, []))} taps): leave via '{back.id}'",
                            expected="the previous screen")
        return Proposal(actions=[Action(kind=ActionKind.BACK)],
                        rationale="screen swept: leave with the back key", expected="the previous screen")

    def check_termination(self, world: WorldModel, feedback: Feedback) -> Termination:
        if feedback.scene_after != feedback.scene_before or feedback.changed or feedback.gained_items:
            return Termination.DONE                   # something happened: re-plan on a fresh observation
        return Termination.CONTINUE
