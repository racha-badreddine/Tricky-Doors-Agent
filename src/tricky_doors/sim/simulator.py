"""Fake game (Member 3): scenario YAML -> a Device + Perceiver, so the whole agent runs offline.

Scenario schema (see scenarios/*.yaml). Every field except ``start``, ``goal_scene``, ``scenes``,
hotspot ``id`` and ``bbox`` is optional; there is no level-specific code.

Top level: ``start``, ``goal_scene``, ``scenes: {scene_id: {hotspots, keypad?, puzzle?}}``, and optionally
``screen: {size: [w, h], inventory: {bbox, first_xy, step}}``. The default is a 1080x1920 portrait screen
with the inventory strip at the bottom (``bbox [0, 1700, 1080, 1920]``, first slot at ``(60, 1750)``,
slots ``step`` 120 px apart). Hotspots, keypads and puzzle boards must lie on screen. Keypads and boards
must stay outside the strip; a hotspot may reach into it (a full-screen "room" box) but its centre, where
the agent taps, must not lie in it.

Hotspot fields:
  ``goto``          move to that scene (applied last)
  ``requires``      locked until this item is selected (then stays unlocked)
  ``locked``        locked until an ``on_success: {unlock: ...}`` opens it
  ``gives``         adds an item to the inventory, once
  ``hidden``        invisible and untappable until revealed
  ``undetected``    reacts to taps like any hotspot but is never reported in the frame (an object that
                    perception missed); only a tap at the right place finds it
  ``unseen_after_use``  reported in the frame until its first successful tap, then it keeps reacting but is no
                    longer reported (perception that loses the box the agent came through)
  ``reveals``       hotspot refs made visible by a successful tap
  ``state`` / ``state_after``  reported state before / after a successful tap (or an unlock)
  ``shows_text``    text added to this scene's persistent ``texts``
  ``hit``           [x1, y1, x2, y2] inside ``bbox``: the tap only works there (the frame still reports ``bbox``),
                    so a tap at the box centre can miss a small object, like a key in a fireplace
  ``reply``         what the game says when a tap or a wrong item does nothing here (a hotspot still locked, or one
                    without any effect); in ``texts`` only until the next tap, like the game's message strip
  ``on_item``       ``{item: <id>, goto?, gives?, unlock?, reveals?}``: using that item here does this instead of what
                    a plain tap does (a chest that opens its puzzle, unless the ruby is used on it)
  ``kind``, ``label``, ``once`` are descriptive.
Hotspots listed later are drawn on top: a tap goes to the last visible hotspot containing it.

A hotspot ref is ``id`` (same scene) or ``scene/id``.

Scene fields:
  ``keypad: {code: "1984", bbox?: [x1, y1, x2, y2], on_success}``. Digits are hotspots ``d0``..``d9``;
  with ``bbox`` they are generated as a 3x4 grid. When the last ``len(code)`` digits match, ``on_success`` runs once.
  ``puzzle: {kind: queens | sliding, board_bbox, on_success, n (queens), board (sliding)}``.
  While unsolved, the frame reports ``puzzle_kind`` and ``puzzle_state`` in the solver formats of
  ``execution/solvers``; taps inside ``board_bbox`` act on cells. Queens boards always start empty.
  ``puzzle: {kind: <any name>, board_bbox, opaque: true}`` is a board the agent cannot read: the frame
  reports ``puzzle_kind`` but no ``puzzle_state``, and taps on the board do nothing. Only an opaque board
  may have hotspots on it (decoys: the board takes the tap first).

``on_success`` supports ``goto``, ``gives``, ``unlock`` (ref or list) and ``reveals`` (list).
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any

import yaml

from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.core.registries import DEVICES, PERCEIVERS

SCENARIO_DIR = Path(__file__).parent / "scenarios"
_SIZE = (1080, 1920)
# Inventory strip at the bottom of the default screen; slot i is at first_xy + (i * step, 0).
_INVENTORY: dict[str, Any] = {"bbox": [0, 1700, 1080, 1920], "first_xy": [60, 1750], "step": 120}
_DIGITS = [f"d{i}" for i in range(10)]
_DIGIT_RE = re.compile(r"^d[0-9]$")
_HOTSPOT_KEYS = {
    "id", "bbox", "kind", "label", "goto", "requires", "locked", "gives", "once",
    "hidden", "reveals", "state", "state_after", "shows_text", "undetected", "hit",
    "unseen_after_use", "reply", "on_item",
}
_HOTSPOT_EFFECTS = ("goto", "gives", "reveals", "shows_text", "state_after")
_EFFECT_KEYS = {"goto", "gives", "unlock", "reveals"}
_PUZZLE_KINDS = {"queens", "sliding"}
_PUZZLE_KEYS = {"kind", "board_bbox", "on_success", "n", "board", "queens", "opaque"}


def _in(bbox: list[int], x: int, y: int) -> bool:
    return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]


class _SimFrame(dict[str, Any]):
    """Dict frame with dimensions read by the same path as image frames (``core.frame.frame_size``)."""

    size: tuple[int, int] = _SIZE       # class default; a scenario's ``screen.size`` sets it per frame

    def __init__(self, data: dict[str, Any], size: tuple[int, int] | None = None) -> None:
        super().__init__(data)
        if size is not None:
            self.size = size


class ScenarioError(ValueError):
    """The scenario YAML is inconsistent (bad refs, boxes off screen, unsolvable puzzle...)."""


# --------------------------------------------------------------------------- puzzle helpers
def _grid_centers(bbox: list[int], rows: int, cols: int) -> list[list[tuple[int, int]]]:
    x1, y1, x2, y2 = bbox
    return [
        [(x1 + (2 * c + 1) * (x2 - x1) // (2 * cols), y1 + (2 * r + 1) * (y2 - y1) // (2 * rows)) for c in range(cols)]
        for r in range(rows)
    ]


def _grid_cell(bbox: list[int], n: int, x: int, y: int) -> tuple[int, int] | None:
    x1, y1, x2, y2 = bbox
    if not (x1 <= x < x2 and y1 <= y < y2):
        return None
    return (y - y1) * n // (y2 - y1), (x - x1) * n // (x2 - x1)


def _queens_valid(cells: set[tuple[int, int]], n: int) -> bool:
    if len(cells) != n:
        return False
    rows, cols = {r for r, _ in cells}, {c for _, c in cells}
    diag, anti = {r - c for r, c in cells}, {r + c for r, c in cells}
    return len(rows) == len(cols) == len(diag) == len(anti) == n


def _sliding_goal(n: int) -> list[int]:
    return [*range(1, n * n), 0]


def _sliding_solvable(board: list[int], n: int) -> bool:
    """Permutation parity (blank included) must equal the parity of the blank's distance to its goal cell."""
    goal_pos = {t: i for i, t in enumerate(_sliding_goal(n))}
    perm = [goal_pos[t] for t in board]
    seen, transpositions = [False] * len(perm), 0
    for i in range(len(perm)):
        length, j = 0, i
        while not seen[j]:
            seen[j], j, length = True, perm[j], length + 1
        transpositions += max(length - 1, 0)
    z = board.index(0)
    dist = abs(z // n - (n - 1)) + abs(z % n - (n - 1))
    return transpositions % 2 == dist % 2


# --------------------------------------------------------------------------- loading + validation
def _ref_key(scene: str, ref: str) -> str:
    return ref if "/" in ref else f"{scene}/{ref}"


def _as_list(v: Any) -> list[str]:
    if v is None:
        return []
    return [v] if isinstance(v, str) else list(v)


def _is_box(bbox: Any) -> bool:
    return (isinstance(bbox, (list, tuple)) and len(bbox) == 4
            and all(isinstance(v, int) and not isinstance(v, bool) for v in bbox))


def _check_bbox(where: str, bbox: Any, size: tuple[int, int], inv_box: list[int], centre_only: bool = False) -> None:
    """On screen and clear of the inventory strip (``centre_only``: only the tap point must be clear)."""
    w, h = size
    ok = _is_box(bbox) and 0 <= bbox[0] < bbox[2] <= w and 0 <= bbox[1] < bbox[3] <= h
    if ok and centre_only:
        ok = not _in(inv_box, (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
    elif ok:
        ok = not (bbox[0] < inv_box[2] and inv_box[0] < bbox[2] and bbox[1] < inv_box[3] and inv_box[1] < bbox[3])
    if not ok:
        clear = "its centre outside" if centre_only else "outside"
        raise ScenarioError(
            f"{where}: bbox {bbox} must be 4 ints inside the {w}x{h} screen, {clear} the inventory strip {inv_box}"
        )


def _screen(spec: dict[str, Any]) -> tuple[tuple[int, int], dict[str, Any]]:
    """Screen size and inventory strip of a scenario (defaults: 1080x1920, strip at the bottom)."""
    raw = spec.get("screen") or {}
    unknown = set(raw) - {"size", "inventory"}
    if unknown:
        raise ScenarioError(f"screen: unknown fields {sorted(unknown)}")
    size = raw.get("size", list(_SIZE))
    if not (isinstance(size, list) and len(size) == 2 and all(isinstance(v, int) and v > 0 for v in size)):
        raise ScenarioError(f"screen: size must be [width, height] in px, got {size!r}")
    inv = {**_INVENTORY, **(raw.get("inventory") or {})}
    if set(inv) != set(_INVENTORY):
        raise ScenarioError(f"screen.inventory: unknown fields {sorted(set(inv) - set(_INVENTORY))}")
    box, first, step = inv["bbox"], inv["first_xy"], inv["step"]
    w, h = size
    if not (_is_box(box) and 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
        raise ScenarioError(f"screen.inventory: bbox {box!r} must be 4 ints inside the {w}x{h} screen")
    if not (isinstance(first, list) and len(first) == 2 and _in(box, *first)):
        raise ScenarioError(f"screen.inventory: first_xy {first!r} must lie in the strip {box}")
    if not (isinstance(step, int) and step > 0):
        raise ScenarioError(f"screen.inventory: step must be a positive int, got {step!r}")
    return (w, h), inv


def _overlap(a: list[int], b: list[int]) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _prepare(spec: dict[str, Any], size: tuple[int, int], inv_box: list[int]) -> dict[str, Any]:
    """Validate the scenario and return per-scene data with keypad digits generated."""
    for k in ("start", "goal_scene", "scenes"):
        if k not in spec:
            raise ScenarioError(f"scenario is missing '{k}'")
    raw_scenes: dict[str, Any] = spec["scenes"]
    if spec["start"] not in raw_scenes:
        raise ScenarioError(f"start scene '{spec['start']}' is not defined")
    scenes: dict[str, Any] = {}
    for sid, raw in raw_scenes.items():
        hotspots = [dict(h) for h in raw.get("hotspots") or []]
        keypad, puzzle = raw.get("keypad"), raw.get("puzzle")
        if keypad is not None:
            code = keypad.get("code")
            if not isinstance(code, str) or not code.isdigit():
                raise ScenarioError(f"{sid}: keypad code must be a quoted string of digits, got {code!r}")
            present = {h["id"] for h in hotspots if _DIGIT_RE.match(str(h.get("id")))}
            if "bbox" in keypad:
                _check_bbox(f"{sid}: keypad", keypad["bbox"], size, inv_box)
                if present:
                    raise ScenarioError(f"{sid}: keypad has a bbox and explicit digit hotspots {sorted(present)}")
                centers = _grid_centers(keypad["bbox"], 4, 3)
                cw = (keypad["bbox"][2] - keypad["bbox"][0]) // 3
                ch = (keypad["bbox"][3] - keypad["bbox"][1]) // 4
                slots = [*range(1, 10), None, 0, None]            # phone layout: 1-9, then 0 centered
                for i, digit in enumerate(slots):
                    if digit is None:
                        continue
                    cx, cy = centers[i // 3][i % 3]
                    hotspots.append({
                        "id": f"d{digit}", "kind": "button",
                        "bbox": [cx - cw // 2 + 4, cy - ch // 2 + 4, cx + cw // 2 - 4, cy + ch // 2 - 4],
                    })
            elif present != set(_DIGITS):
                missing = sorted(set(_DIGITS) - present)
                raise ScenarioError(f"{sid}: keypad needs a bbox or all hotspots d0..d9 (missing {missing})")
        if puzzle is not None:
            kind = puzzle.get("kind")
            unknown = set(puzzle) - _PUZZLE_KEYS
            if unknown:
                raise ScenarioError(f"{sid}: unknown puzzle fields {sorted(unknown)}")
            opaque = puzzle.get("opaque", False)
            if not isinstance(opaque, bool):
                raise ScenarioError(f"{sid}: puzzle opaque must be true or false, got {opaque!r}")
            if opaque:
                if not isinstance(kind, str) or not kind:
                    raise ScenarioError(f"{sid}: opaque puzzle needs a kind name, got {kind!r}")
            elif kind not in _PUZZLE_KINDS:
                raise ScenarioError(f"{sid}: puzzle kind {kind!r} not in {sorted(_PUZZLE_KINDS)} (or set opaque: true)")
            _check_bbox(f"{sid}: puzzle", puzzle.get("board_bbox"), size, inv_box)
            if opaque:
                pass
            elif kind == "queens":
                n = puzzle.get("n")
                if not isinstance(n, int) or not (n == 1 or n >= 4):
                    raise ScenarioError(f"{sid}: queens n must be 1 or >= 4 (smaller boards have no solution), got {n!r}")
                if puzzle.get("queens"):
                    raise ScenarioError(
                        f"{sid}: queens boards must start empty: a tap toggles a queen, so pre-placed queens "
                        "would be removed by the solver's taps"
                    )
            else:
                board = puzzle.get("board")
                n = int(len(board) ** 0.5) if isinstance(board, list) else 0
                if n < 2 or n * n != len(board) or sorted(board) != list(range(n * n)):
                    raise ScenarioError(f"{sid}: sliding board must be a permutation of 0..n*n-1, got {board!r}")
                if board == _sliding_goal(n):
                    raise ScenarioError(f"{sid}: sliding board is already solved")
                if not _sliding_solvable(board, n):
                    raise ScenarioError(f"{sid}: sliding board {board} cannot reach the goal")
        ids = [h.get("id") for h in hotspots]
        if len(ids) != len(set(ids)):
            raise ScenarioError(f"{sid}: duplicate hotspot ids {ids}")
        for h in hotspots:
            where = f"{sid}/{h.get('id')}"
            unknown = set(h) - _HOTSPOT_KEYS
            if unknown:
                raise ScenarioError(f"{where}: unknown fields {sorted(unknown)}")
            _check_bbox(where, h.get("bbox"), size, inv_box, centre_only=True)
            if "reply" in h and not (isinstance(h["reply"], str) and h["reply"]):
                raise ScenarioError(f"{where}: reply must be a non-empty text, got {h['reply']!r}")
            if "hit" in h:
                hit, box = h["hit"], h["bbox"]
                if not (_is_box(hit) and box[0] <= hit[0] < hit[2] <= box[2] and box[1] <= hit[1] < hit[3] <= box[3]):
                    raise ScenarioError(f"{where}: hit {hit!r} must be 4 ints inside the hotspot bbox {box}")
            if puzzle is not None and not puzzle.get("opaque") and _overlap(h["bbox"], puzzle["board_bbox"]):
                raise ScenarioError(f"{where}: overlaps the puzzle board_bbox")
        scenes[sid] = {"hotspots": hotspots, "keypad": keypad, "puzzle": puzzle}

    known = {f"{sid}/{h['id']}" for sid, sc in scenes.items() for h in sc["hotspots"]}
    targets = set(scenes) | {spec["goal_scene"]}

    def check_refs(where: str, scene: str, refs: list[str]) -> None:
        for r in refs:
            if _ref_key(scene, r) not in known:
                raise ScenarioError(f"{where}: unknown hotspot ref '{r}'")

    def check_effect(where: str, scene: str, eff: dict[str, Any], name: str = "on_success") -> None:
        unknown = set(eff) - _EFFECT_KEYS
        if unknown:
            raise ScenarioError(f"{where}: unknown {name} fields {sorted(unknown)}")
        if eff.get("goto") and eff["goto"] not in targets:
            raise ScenarioError(f"{where}: goto unknown scene '{eff['goto']}'")
        check_refs(where, scene, _as_list(eff.get("unlock")) + _as_list(eff.get("reveals")))

    for sid, sc in scenes.items():
        for h in sc["hotspots"]:
            if h.get("goto") and h["goto"] not in targets:
                raise ScenarioError(f"{sid}/{h['id']}: goto unknown scene '{h['goto']}'")
            check_refs(f"{sid}/{h['id']}", sid, _as_list(h.get("reveals")))
            if "on_item" in h:
                eff = h["on_item"]
                if not (isinstance(eff, dict) and isinstance(eff.get("item"), str)):
                    raise ScenarioError(f"{sid}/{h['id']}: on_item needs an item name, got {eff!r}")
                check_effect(f"{sid}/{h['id']}", sid, {k: v for k, v in eff.items() if k != "item"}, "on_item")
        for part in ("keypad", "puzzle"):
            if sc[part] is not None:
                check_effect(f"{sid}: {part}", sid, sc[part].get("on_success") or {})
    return scenes


# --------------------------------------------------------------------------- device
@DEVICES.register("sim")
class SimDevice:
    def __init__(self, scenario: str = "two_rooms", path: str | None = None, start: str | None = None, **_: Any) -> None:
        p = Path(path) if path else SCENARIO_DIR / f"{scenario}.yaml"
        self.spec: dict[str, Any] = yaml.safe_load(p.read_text(encoding="utf-8"))
        if start is not None:                    # e.g. tests that start right at a puzzle scene
            self.spec["start"] = start
        self.screen_size, self.inv = _screen(self.spec)
        self.scenes = _prepare(self.spec, self.screen_size, self.inv["bbox"])
        self.taps = 0
        self.reset()

    # --- Device protocol
    def size(self) -> tuple[int, int]:
        return self.screen_size

    def reset(self) -> None:
        self.scene: str = self.spec["start"]
        self.inventory: list[str] = []
        self.selected: str | None = None
        self.reply: str | None = None        # the game's answer to the last tap (gone after the next one)
        self.taken: set[str] = set()
        self.unlocked: set[str] = set()      # opened locks stay open
        self.history: list[str] = [self.scene]
        # (scene, x, y, hit) of every tap; hit = hotspot id, "inventory", "board" or None (nothing there)
        self.tap_log: list[tuple[str, int, int, str | None]] = []
        self.revealed: set[str] = set()
        self.activated: set[str] = set()
        self.states: dict[str, str] = {
            f"{sid}/{h['id']}": h["state"] for sid, sc in self.scenes.items() for h in sc["hotspots"] if "state" in h
        }
        self.texts: dict[str, list[str]] = {}
        self.keypad_input: dict[str, str] = {}
        self.solved: set[str] = set()        # scenes whose keypad / puzzle is solved
        self.queens: dict[str, set[tuple[int, int]]] = {}
        self.boards: dict[str, list[int]] = {
            sid: list(sc["puzzle"]["board"])
            for sid, sc in self.scenes.items() if sc["puzzle"] and sc["puzzle"]["kind"] == "sliding"
        }

    def is_done(self) -> bool:
        return self.scene == self.spec["goal_scene"]

    def _visible(self, scene: str) -> list[dict[str, Any]]:
        sc = self.scenes.get(scene)
        if sc is None:
            return []
        return [h for h in sc["hotspots"] if not h.get("hidden") or f"{scene}/{h['id']}" in self.revealed]

    def _active_puzzle(self) -> dict[str, Any] | None:
        sc = self.scenes.get(self.scene)
        if sc is None or sc["puzzle"] is None or self.scene in self.solved:
            return None
        return sc["puzzle"]

    def _puzzle_state(self, puzzle: dict[str, Any]) -> dict[str, Any] | None:
        if puzzle.get("opaque"):
            return None                     # perception could not read the board
        if puzzle["kind"] == "queens":
            n = puzzle["n"]
            centers = _grid_centers(puzzle["board_bbox"], n, n)
            return {
                "n": n,
                "cell_xy": {f"{r},{c}": list(centers[r][c]) for r in range(n) for c in range(n)},
                "queens": sorted(f"{r},{c}" for r, c in self.queens.get(self.scene, set())),
            }
        board = self.boards[self.scene]
        n = int(len(board) ** 0.5)
        centers = _grid_centers(puzzle["board_bbox"], n, n)
        return {"board": list(board), "cell_xy": {str(i): list(centers[i // n][i % n]) for i in range(n * n)}}

    def screenshot(self) -> dict[str, Any]:
        done = self.is_done()
        spots = [] if done else self._visible(self.scene)
        puzzle = None if done else self._active_puzzle()
        return _SimFrame({
            "scene": self.scene,
            "hotspots": [
                {"id": h["id"], "bbox": h["bbox"], "kind": h.get("kind", "unknown"), "label": h.get("label"),
                 "state": self.states.get(f"{self.scene}/{h['id']}")}
                for h in spots if not h.get("undetected")
                and not (h.get("unseen_after_use") and f"{self.scene}/{h['id']}" in self.activated)
            ],
            "inventory": [{"id": it, "xy": self._slot_xy(i)} for i, it in enumerate(self.inventory)],
            "puzzle_kind": puzzle["kind"] if puzzle else None,
            "puzzle_state": self._puzzle_state(puzzle) if puzzle else None,
            "texts": [*self.texts.get(self.scene, []), *([self.reply] if self.reply else [])],
        }, size=self.screen_size)

    def _slot_xy(self, i: int) -> tuple[int, int]:
        x, y = self.inv["first_xy"]
        return x + self.inv["step"] * i, y

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        self.taps += 1

    def tap(self, x: int, y: int) -> None:
        self.taps += 1
        self.reply = None
        scene = self.scene
        if _in(self.inv["bbox"], x, y):            # inventory strip: nearest slot
            self.tap_log.append((scene, x, y, "inventory"))
            step = self.inv["step"]
            slot = (x - self.inv["first_xy"][0] + step // 2) // step
            self.selected = self.inventory[slot] if 0 <= slot < len(self.inventory) else None
            return
        puzzle = self._active_puzzle()
        if puzzle and self._tap_puzzle(puzzle, x, y):
            self.tap_log.append((scene, x, y, "board"))
            self.selected = None
            return
        hit = next((h for h in reversed(self._visible(scene)) if _in(h.get("hit", h["bbox"]), x, y)), None)  # on top
        self.tap_log.append((scene, x, y, hit["id"] if hit else None))
        on_item = hit.get("on_item") if hit else None
        if on_item and self.selected == on_item["item"]:
            self._apply(scene, on_item)
        elif hit is not None:
            key = f"{scene}/{hit['id']}"
            locked = (hit.get("requires") or hit.get("locked")) and key not in self.unlocked
            if not locked:
                self._activate(scene, hit)
            elif hit.get("requires") and self.selected == hit["requires"]:
                self.unlocked.add(key)
                locked = False
                self._activate(scene, hit)
            if locked or not any(hit.get(k) for k in _HOTSPOT_EFFECTS):
                self.reply = hit.get("reply")
        self.selected = None

    # --- effects
    def _activate(self, scene: str, h: dict[str, Any]) -> None:
        key = f"{scene}/{h['id']}"
        self.activated.add(key)
        if "state_after" in h:
            self.states[key] = h["state_after"]
        self.revealed.update(_ref_key(scene, r) for r in _as_list(h.get("reveals")))
        text = h.get("shows_text")
        if text and text not in self.texts.setdefault(scene, []):
            self.texts[scene].append(text)
        if h.get("gives") and key not in self.taken:
            self.taken.add(key)
            self.inventory.append(h["gives"])
        keypad = self.scenes[scene]["keypad"]
        if keypad and _DIGIT_RE.match(h["id"]) and scene not in self.solved:
            code = keypad["code"]
            entered = (self.keypad_input.get(scene, "") + h["id"][1])[-len(code):]
            self.keypad_input[scene] = entered
            if entered == code:
                self._succeed(scene, keypad)
        if h.get("goto") and self.scene == scene:
            self._goto(h["goto"])

    def _succeed(self, scene: str, part: dict[str, Any]) -> None:
        self.solved.add(scene)
        self._apply(scene, part.get("on_success") or {})

    def _apply(self, scene: str, eff: dict[str, Any]) -> None:
        if eff.get("gives"):
            self.inventory.append(eff["gives"])
        for ref in _as_list(eff.get("unlock")):
            key = _ref_key(scene, ref)
            self.unlocked.add(key)
            target_scene, hid = key.split("/", 1)
            spec = next(h for h in self.scenes[target_scene]["hotspots"] if h["id"] == hid)
            if "state_after" in spec:
                self.states[key] = spec["state_after"]
        self.revealed.update(_ref_key(scene, r) for r in _as_list(eff.get("reveals")))
        if eff.get("goto"):
            self._goto(eff["goto"])

    def _goto(self, scene: str) -> None:
        self.scene = scene
        self.history.append(scene)

    def _tap_puzzle(self, puzzle: dict[str, Any], x: int, y: int) -> bool:
        """Apply a tap inside the board; returns False when the tap is outside it."""
        if puzzle.get("opaque"):
            return _in(puzzle["board_bbox"], x, y)     # the board takes the tap; nothing happens
        if puzzle["kind"] == "queens":
            n = puzzle["n"]
            cell = _grid_cell(puzzle["board_bbox"], n, x, y)
            if cell is None:
                return False
            queens = self.queens.setdefault(self.scene, set())
            queens.symmetric_difference_update({cell})
            if _queens_valid(queens, n):
                self._succeed(self.scene, puzzle)
            return True
        board = self.boards[self.scene]
        n = int(len(board) ** 0.5)
        cell = _grid_cell(puzzle["board_bbox"], n, x, y)
        if cell is None:
            return False
        t, z = cell[0] * n + cell[1], board.index(0)
        if abs(t // n - z // n) + abs(t % n - z % n) == 1:
            board[z], board[t] = board[t], board[z]
            if board == _sliding_goal(n):
                self._succeed(self.scene, puzzle)
        return True


# --------------------------------------------------------------------------- perceivers
@PERCEIVERS.register("sim")
class SimPerceiver:
    """Reads the simulator's ground-truth frame (replaces Member 1's vision in offline runs).

    ``unknown_kinds=True`` reports every hotspot as ``kind="unknown"``, like most real-screen
    predictions today, so exploration can be benchmarked without kind information.

    ``id_noise=P`` mimics unstable ids from real perception: in every frame each hotspot, with
    probability P, gets a fresh ``hotspot_<hex>`` id and its box is shifted by up to ``noise_shift``
    pixels (seeded by ``noise_seed``, so runs repeat). What the object *is* survives in ``label``:
    its own label, the digit for generated keypad keys, otherwise its scenario id. Taps go by
    coordinates, so the game logic is unchanged.

    ``dup_noise=P`` mimics the duplicate boxes of real perception: each non-ui hotspot, with probability P,
    is also listed two or three more times under other ids, each copy shifted by up to 10% of its sides
    (so a tap on a copy's centre still hits the object). The copies depend only on ``noise_seed``, the scene
    and the hotspot, so they are the same in every frame and do not make a tap look like a change.
    """

    def __init__(
        self, unknown_kinds: bool = False, id_noise: float = 0.0, noise_seed: int = 0, noise_shift: int = 6,
        dup_noise: float = 0.0, **_: Any,
    ) -> None:
        self.dup_noise = float(dup_noise)
        self.unknown_kinds = unknown_kinds
        self.id_noise = float(id_noise)
        self.noise_shift = int(noise_shift)
        self.noise_seed = noise_seed
        self.rng = random.Random(noise_seed)

    def _hotspot(self, h: dict[str, Any], size: tuple[int, int]) -> Hotspot:
        hid, bbox, label = h["id"], tuple(h["bbox"]), h.get("label")
        if self.id_noise > 0 and self.rng.random() < self.id_noise:
            if label is None:
                label = hid[1:] if _DIGIT_RE.match(hid) else hid
            hid = f"hotspot_{self.rng.getrandbits(32):08x}"
            w, hgt = size
            dx = min(max(self.rng.randint(-self.noise_shift, self.noise_shift), -bbox[0]), w - 1 - bbox[2])
            dy = min(max(self.rng.randint(-self.noise_shift, self.noise_shift), -bbox[1]), hgt - 1 - bbox[3])
            bbox = (bbox[0] + dx, bbox[1] + dy, bbox[2] + dx, bbox[3] + dy)   # stays on screen
        return Hotspot(
            id=hid, bbox=bbox, kind="unknown" if self.unknown_kinds else h["kind"], label=label, state=h.get("state"),
        )

    def _copies(self, scene: str, hid: str, h: Hotspot, size: tuple[int, int]) -> list[Hotspot]:
        rng = random.Random(f"{self.noise_seed}/{scene}/{hid}")
        if self.dup_noise <= 0 or h.kind == "ui" or rng.random() >= self.dup_noise:
            return []
        x1, y1, x2, y2 = h.bbox
        out = []
        for _ in range(rng.randint(2, 3)):
            rx, ry = (x2 - x1) // 10, (y2 - y1) // 10
            dx = min(max(rng.randint(-rx, rx), -x1), size[0] - 1 - x2)
            dy = min(max(rng.randint(-ry, ry), -y1), size[1] - 1 - y2)
            out.append(h.model_copy(update={"id": f"hotspot_{rng.getrandbits(32):08x}",
                                            "bbox": (x1 + dx, y1 + dy, x2 + dx, y2 + dy)}))
        return out

    def observe(self, frame: dict[str, Any], step: int) -> Observation:
        size = getattr(frame, "size", _SIZE)
        spots = [self._hotspot(h, size) for h in frame["hotspots"]]
        spots += [c for raw, h in zip(frame["hotspots"], spots, strict=True)
                  for c in self._copies(frame["scene"], raw["id"], h, size)]
        return Observation(
            step=step,
            scene_id=frame["scene"],
            hotspots=spots,
            inventory=[InventoryItem(id=i["id"], xy=tuple(i["xy"])) for i in frame["inventory"]],
            texts=list(frame.get("texts") or []),
            puzzle_kind=frame.get("puzzle_kind"),
            puzzle_state=frame.get("puzzle_state"),
            source="sim",
        )


@PERCEIVERS.register("null")
class NullPerceiver:
    """Returns an empty observation. Useful to test wiring without vision."""

    def __init__(self, **_: Any) -> None: ...

    def observe(self, frame: Any, step: int) -> Observation:
        return Observation(step=step, scene_id="unknown", source="null", confidence=0.0)
