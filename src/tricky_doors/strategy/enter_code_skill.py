"""Enter-code skill (Member 4): read a code from a clue and type it on a visible keypad.

Eligible when the current scene shows a digit keypad and memory holds a clue with a code that was not
yet tried on this keypad. Keys are recognised by id (``d0``..``d9``, the simulator), by label (``"7"``,
``"button 7"``, ``"seven"``), or, when ids and labels say nothing (real perception: hash ids, unreliable
labels), by position: a 3x3 grid of similar boxes is 1-9 in phone layout, with an optional 0 centred
below. A keypad without some digit (e.g. 3x3, no 0) is fine: only codes it can type are offered.

Codes are digit runs of ``min_len``..``max_len`` digits found in any clue. When several codes are
possible, the LLM (if any) chooses one, given the clues; otherwise the newest clue mentioning ``code``
wins. After the last digit the executor's feedback decides: accepted (the scene changed, an item was
gained, or the screen changed and the keypad closed) or rejected (try the next code, at most
``max_codes`` per keypad).
"""

from __future__ import annotations

import re

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.observation import Hotspot
from tricky_doors.contracts.skill import Proposal, SolverSkill, Termination
from tricky_doors.core.registries import SKILLS
from tricky_doors.memory.world_model import WorldModel

_DIGIT_ID = re.compile(r"^d([0-9])$")
_WORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine".split())}
_DIGIT_LABEL = re.compile(r"^(?:(?:button|key|digit|number|num|no\.?)\s*)?([0-9])(?:\s*(?:button|key))?$")
MIN_KEYS = 9                                   # fewer recognised digits is not a keypad


def _label_digit(label: str | None) -> str | None:
    text = (label or "").strip().casefold()
    if text in _WORDS:
        return _WORDS[text]
    m = _DIGIT_LABEL.match(text)
    return m.group(1) if m else None


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def _cx(h: Hotspot) -> float:
    return (h.bbox[0] + h.bbox[2]) / 2


def _cy(h: Hotspot) -> float:
    return (h.bbox[1] + h.bbox[3]) / 2


def _grid_layout(boxes: list[Hotspot]) -> dict[str, str]:
    """1-9 in a 3x3 grid (rows top-down, columns left-right) + an optional 0 centred in a 4th row."""
    mh = sorted(h.bbox[3] - h.bbox[1] for h in boxes)[len(boxes) // 2]
    mw = sorted(h.bbox[2] - h.bbox[0] for h in boxes)[len(boxes) // 2]
    rows: list[list[Hotspot]] = []
    for h in sorted(boxes, key=_cy):
        if rows and abs(_cy(h) - _cy(rows[-1][0])) <= mh / 2:
            rows[-1].append(h)
        else:
            rows.append([h])
    rows = [sorted(r, key=_cx) for r in rows]
    if len(rows) not in (3, 4) or any(len(r) != 3 for r in rows[:3]):
        return {}
    cols = [_cx(b) for b in rows[0]]
    if any(abs(_cx(b) - c) > mw / 2 for r in rows[1:3] for b, c in zip(r, cols, strict=True)):
        return {}
    out = {str(3 * i + j + 1): rows[i][j].id for i in range(3) for j in range(3)}
    if len(rows) == 4:
        last = rows[3]
        zero = last[1] if len(last) == 3 else last[0] if len(last) == 1 else None
        if zero is None or abs(_cx(zero) - cols[1]) > mw / 2:
            return {}
        out["0"] = zero.id
    return out


def _grid_keypad(hotspots: list[Hotspot]) -> dict[str, str]:
    """Find a keypad from geometry alone: 9-12 boxes of similar size forming the phone layout."""
    boxes: list[Hotspot] = []
    for h in hotspots:                                   # perception can report the same box twice
        if h.kind != "ui" and not any(_iou(h.bbox, b.bbox) > 0.8 for b in boxes):
            boxes.append(h)
    for seed in boxes:
        w0, h0 = seed.bbox[2] - seed.bbox[0], seed.bbox[3] - seed.bbox[1]
        if w0 <= 0 or h0 <= 0:
            continue
        similar = [b for b in boxes
                   if 0.7 <= (b.bbox[2] - b.bbox[0]) / w0 <= 1.43 and 0.7 <= (b.bbox[3] - b.bbox[1]) / h0 <= 1.43]
        if MIN_KEYS <= len(similar) <= 12:
            layout = _grid_layout(similar)
            if layout:
                return layout
    return {}


def keypad_buttons(hotspots: list[Hotspot]) -> dict[str, str]:
    """Map each digit to the hotspot that types it (by id, else label, else grid position); {} = no keypad."""
    out: dict[str, str] = {}
    for h in hotspots:
        m = _DIGIT_ID.match(h.id)
        digit = m.group(1) if m else _label_digit(h.label)
        if digit is not None:
            out.setdefault(digit, h.id)
    if len(out) >= MIN_KEYS:
        return out
    return _grid_keypad(hotspots)


def code_candidates(texts: list[str], min_len: int = 3, max_len: int = 8) -> list[str]:
    """Digit runs in the clues, newest clue first, clues that mention 'code' before the others."""
    pattern = re.compile(rf"(?<!\d)\d{{{min_len},{max_len}}}(?!\d)")
    ranked = sorted(enumerate(texts), key=lambda it: ("code" in it[1].lower(), it[0]), reverse=True)
    out: list[str] = []
    for _, text in ranked:
        for code in pattern.findall(text):
            if code not in out:
                out.append(code)
    return out


@SKILLS.register("enter_code")
class EnterCodeSkill(SolverSkill):
    name = "enter_code"

    def __init__(self, ctx=None, **options) -> None:
        super().__init__(ctx, **options)
        self._tried: set[tuple[str, str]] = set()      # (scene, code) already typed this episode
        self._solved: set[str] = set()                  # scenes whose keypad accepted a code
        self._rejected: dict[str, int] = {}             # scene -> codes rejected there
        self._scene = ""                                # keypad scene of the code being typed
        self._left = 0                                  # digits still to be typed
        self._echo = False                              # did an earlier digit already change the screen?
        self.verdicts: list[tuple[str, str, str]] = []  # (scene, code, accepted|rejected), for logs and tests
        self._code = ""

    def _codes(self, world: WorldModel, keys: dict[str, str] | None = None) -> list[str]:
        """Untried codes from the clues that this keypad can type (every digit has a key)."""
        keys = keypad_buttons(world.hotspots()) if keys is None else keys
        texts = [c.text for c in world.clues()]
        codes = code_candidates(texts, int(self.options.get("min_len", 3)), int(self.options.get("max_len", 8)))
        here = world.scene_id or ""
        return [c for c in codes if (here, c) not in self._tried and set(c) <= set(keys)]

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        if world.puzzle_kind not in {None, "keypad"}:
            return False
        here = world.scene_id or ""
        if here in self._solved or self._rejected.get(here, 0) >= int(self.options.get("max_codes", 3)):
            return False
        keys = keypad_buttons(world.hotspots())
        return bool(keys) and bool(self._codes(world, keys))

    def explain(self, world: WorldModel, goal: Goal) -> str:
        codes = self._codes(world)
        return f"a keypad is visible; candidate code(s) from clues: {', '.join(codes[:4])}" if codes else ""

    def estimate_cost(self, world: WorldModel, goal: Goal) -> float:
        codes = self._codes(world)
        return float(len(codes[0])) if codes else 1.0

    def _pick(self, world: WorldModel, codes: list[str]) -> tuple[str, str]:
        if len(codes) > 1 and self.ctx.llm is not None:
            clues = " | ".join(c.text for c in world.clues()[-5:])
            answer = self.ctx.llm.choose(
                f"A keypad is on screen. Clues seen so far: {clues}\nWhich code should be typed?", codes
            )
            if answer in codes:
                return answer, "llm chose among codes"
        return codes[0], "newest clue mentioning a code"

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        buttons = keypad_buttons(world.hotspots())
        code, why = self._pick(world, self._codes(world, buttons))
        self._scene, self._code = world.scene_id or "", code
        self._tried.add((self._scene, code))
        self._left, self._echo = len(code), False
        # Press keys by screen position: the keypad does not move, but real perception can give its keys
        # new ids after every press, so later presses of the same proposal could not find them by id.
        centre = {h.id: h.center for h in world.hotspots()}
        return Proposal(
            actions=[Action(kind=ActionKind.TAP, xy=centre[buttons[d]]) for d in code],
            rationale=f"type {code} ({why})",
            expected="a lock opens, here or in another scene",
        )

    def check_termination(self, world: WorldModel, feedback: Feedback) -> Termination:
        self._left -= 1
        strong = (
            feedback.scene_after != feedback.scene_before
            or bool(feedback.gained_items)
            or (feedback.changed and not keypad_buttons(world.hotspots()))   # the keypad closed
        )
        if strong:
            return self._verdict(accepted=True)
        if self._left > 0:                               # still typing
            self._echo = self._echo or feedback.changed
            return Termination.CONTINUE
        return self._verdict(accepted=feedback.changed and not self._echo)

    def _verdict(self, accepted: bool) -> Termination:
        self._left = 0
        self.verdicts.append((self._scene, self._code, "accepted" if accepted else "rejected"))
        if accepted:
            self._solved.add(self._scene)
            return Termination.DONE
        self._rejected[self._scene] = self._rejected.get(self._scene, 0) + 1
        return Termination.FAILED
