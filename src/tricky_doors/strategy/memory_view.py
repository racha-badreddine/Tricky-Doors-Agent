"""Compact, bounded text view of memory for LLM prompts (Member 4). Never dump raw state."""

from __future__ import annotations

from tricky_doors.contracts.goals import Goal
from tricky_doors.memory.world_model import WorldModel


def render(world: WorldModel, goal: Goal, max_chars: int = 1500) -> str:
    here = world.scene_id or "?"
    lines = [
        f"Goal: {goal.kind.value} {goal.target or ''} ({goal.reason})",
        f"Scene: {here}; inventory: {', '.join(world.inventory) or 'empty'}",
        "Untried here: " + (", ".join(h.id for h in world.untried_hotspots()) or "none"),
    ]
    facts = [f"{f.subject} {f.predicate} {f.value} [{f.status.value}]" for f in world.state.facts.values()]
    if facts:
        lines.append("Facts: " + "; ".join(facts[-8:]))
    clues = [c.text for c in world.clues()[-5:]]
    if clues:
        lines.append("Clues: " + " | ".join(clues))
    recent = [f"{a.scene_id}/{a.target}{'+' + a.item if a.item else ''}->{a.outcome}" for a in world.state.attempts[-6:]]
    if recent:
        lines.append("Recent: " + "; ".join(recent))
    return "\n".join(lines)[:max_chars]
