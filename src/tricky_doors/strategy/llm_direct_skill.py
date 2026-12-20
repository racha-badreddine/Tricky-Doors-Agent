"""B0 baseline skill (Member 4): the LLM picks what to do directly, with no other skills and no router.

The model sees the current scene as a numbered list of the objects exploration would allow (blocked
words such as menu / hint / shop and HUD controls by position are removed, see
``exploration.scoring.candidates``), each with its label, kind and screen position, plus the inventory
and its last few actions. It answers ``ANSWER: <number>`` to tap an object, or
``ANSWER: <number> with <item>`` to use an inventory item on it.

When the model gives no usable answer, a random *safe* object is tapped (counted as an abstention), so
the baseline never touches the shop or the hint button.

Options: ``history`` (last actions shown, default 5; 0 = none), ``max_objects`` (default 30).
"""

from __future__ import annotations

import re

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.observation import Hotspot
from tricky_doors.contracts.skill import Proposal, SolverSkill
from tricky_doors.core.registries import SKILLS
from tricky_doors.exploration.scoring import candidates, explore_options
from tricky_doors.memory.world_model import WorldModel

from .memory_view import game_message_context, log_game_message_prompt

_ANSWER = re.compile(r"answer\s*[:=]\s*(\d+)(?:\s+(?:with|using)\s+([\w\- ]+))?", re.IGNORECASE)


def safe_objects(world: WorldModel, limit: int = 30) -> list[Hotspot]:
    """What the baseline may tap: exploration's candidates (no blocked words, no HUD by position)."""
    here = world.scene_id or ""
    return candidates(world, here, explore_options())[:limit]


def describe(i: int, h: Hotspot, tries: int) -> str:
    x, y = h.center
    name = h.label or "unnamed object"
    tried = f", tapped {tries}x" if tries else ""
    return f"{i}. {name} ({h.kind}) at ({x}, {y}){tried}"


@SKILLS.register("llm_direct")
class LLMDirectSkill(SolverSkill):
    name = "llm_direct"

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        return bool(safe_objects(world))

    def prompt(self, world: WorldModel, objects: list[Hotspot]) -> str:
        here = world.scene_id or "?"
        labels = world.state.item_labels
        inventory = [f"{item} ({labels[item]})" if item in labels else item for item in world.inventory]
        if not world.state.inventory_known:
            inventory = ["hidden"]
        lines = [
            "You are playing an escape-room game on a phone. Choose the next action.",
            f"Inventory: {', '.join(inventory) or 'empty'}",
            "Objects on screen:",
        ]
        lines += [describe(i, h, len(world.attempts_on(here, h.id))) for i, h in enumerate(objects, 1)]
        n = int(self.options.get("history", 5))
        recent = [a for a in world.state.attempts if a.scene_id == here][-n:] if n > 0 else []
        if recent:
            names = {h.id: h.label or h.kind for h in world.hotspots(here)}
            lines.append("Your last actions here: " + "; ".join(
                f"{names.get(a.target, 'object')}{' with ' + a.item if a.item else ''} -> {a.outcome}" for a in recent))
        text_context, _ = game_message_context(world)
        if text_context:
            lines.append(text_context)
        lines.append("Reply with one line: 'ANSWER: <number>' to tap an object, "
                     "or 'ANSWER: <number> with <item>' to use an inventory item on it.")
        if labels and world.state.inventory_known:
            lines.append("Use the inventory ID in your answer.")
        return "\n".join(lines)

    def _parse(self, text: str, objects: list[Hotspot], inventory: list[str]) -> tuple[Hotspot, str | None] | None:
        m = _ANSWER.findall(text or "")
        if not m:
            return None
        num, item = m[-1]
        idx = int(num) - 1
        if not 0 <= idx < len(objects):
            return None
        item = (item or "").strip()
        if not item:
            return objects[idx], None
        match = next((i for i in inventory if i.casefold() == item.casefold()), None)
        return (objects[idx], match) if match else None   # an item we do not hold: not usable

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        objects = safe_objects(world, int(self.options.get("max_objects", 30)))
        llm = self.ctx.llm
        calls_before = getattr(llm, "calls", None)
        choice = self._parse(llm.complete(self.prompt(world, objects)), objects, world.inventory) if llm else None
        if llm is not None:
            log_game_message_prompt(world, llm, calls_before, self.name)
        if choice is None:
            if llm is not None and hasattr(llm, "record_abstention"):
                llm.record_abstention()
            pick = objects[self.ctx.rng.randrange(len(objects))]
            return Proposal(actions=[Action(kind=ActionKind.TAP, target=pick.id)],
                            rationale="llm gave no usable answer: random safe object")
        h, item = choice
        if item:
            return Proposal(actions=[Action(kind=ActionKind.USE_ITEM, item=item, target=h.id)],
                            rationale=f"llm: use {item} on {h.label or h.id}")
        return Proposal(actions=[Action(kind=ActionKind.TAP, target=h.id)], rationale=f"llm: tap {h.label or h.id}")

    def explain(self, world: WorldModel, goal: Goal) -> str:
        return f"{len(safe_objects(world))} safe object(s) on screen for the model to choose from"
