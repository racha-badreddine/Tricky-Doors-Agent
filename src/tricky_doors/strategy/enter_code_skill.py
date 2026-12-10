"""Enter-code skill (Member 4): read a code from a clue and type it on a visible keypad.

Eligible when the current scene shows a digit keypad (hotspots ``d0``..``d9``, or buttons whose label
is a single digit) and memory holds a clue with a code that was not yet tried on this keypad.
Codes are digit runs of ``min_len``..``max_len`` digits found in any clue. When several codes are
possible, the LLM (if any) chooses one, given the clues; otherwise the newest clue mentioning
``code`` wins. Spelled-out numbers ("nineteen eighty-four") are not handled yet.

The skill does not inspect the screen: it reads the Feedback the executor/verifier hands to
``check_termination`` and decides what it means for the code:

* accepted -> the keypad is marked solved here and the skill never types on it again;
* rejected -> the next candidate code may be tried, at most ``max_codes`` per keypad.

Evidence of acceptance: the scene changed, an item was gained, the keypad disappeared, or the last
digit changed something. If the earlier digits already changed the screen (a display echoing the
digits), "something changed" proves nothing, so only the stronger signals count.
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


def keypad_buttons(hotspots: list[Hotspot]) -> dict[str, str]:
    """Map each digit to the hotspot id that types it; empty unless all ten digits are present."""
    out: dict[str, str] = {}
    for h in hotspots:
        m = _DIGIT_ID.match(h.id)
        digit = m.group(1) if m else (h.label.strip() if h.label and h.label.strip().isdigit() else None)
        if digit is not None and len(digit) == 1:
            out.setdefault(digit, h.id)
    return out if len(out) == 10 else {}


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

    def _codes(self, world: WorldModel) -> list[str]:
        texts = [c.text for c in world.clues()]
        codes = code_candidates(texts, int(self.options.get("min_len", 3)), int(self.options.get("max_len", 8)))
        here = world.scene_id or ""
        return [c for c in codes if (here, c) not in self._tried]

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        here = world.scene_id or ""
        if here in self._solved or self._rejected.get(here, 0) >= int(self.options.get("max_codes", 3)):
            return False
        return bool(keypad_buttons(world.hotspots())) and bool(self._codes(world))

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
        code, why = self._pick(world, self._codes(world))
        self._scene, self._code = world.scene_id or "", code
        self._tried.add((self._scene, code))
        self._left, self._echo = len(code), False
        return Proposal(
            actions=[Action(kind=ActionKind.TAP, target=buttons[d]) for d in code],
            rationale=f"type {code} ({why})",
            expected="a lock opens, here or in another scene",
        )

    def check_termination(self, world: WorldModel, feedback: Feedback) -> Termination:
        self._left -= 1
        strong = (
            feedback.scene_after != feedback.scene_before
            or bool(feedback.gained_items)
            or not keypad_buttons(world.hotspots())         # the keypad closed or went away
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
