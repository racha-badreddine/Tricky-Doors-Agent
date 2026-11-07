"""Dependency planner (Member 5): chain *known* facts into the next action of a plan.

Facts used (all verified by earlier action results, so they survive a game reset when memory is
persisted):  ``<scene>/<hotspot> opens_with <item>``  and  ``<scene>/<hotspot> gives <item>``.

Plan = get the item (walk to where it is given, take it) -> walk to the lock -> use it.
Returns ONE action per call; the skill is re-asked after every step, so the plan adapts.
Extend with: items that must be combined, puzzle-gated sources, costs for choosing between plans.
"""

from __future__ import annotations

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.facts import FactStatus
from tricky_doors.exploration.navigation import first_hop
from tricky_doors.memory.world_model import WorldModel


def _walk(world: WorldModel, dst_scene: str) -> Action | None:
    hop = first_hop(world, world.scene_id or "", dst_scene)
    return Action(kind=ActionKind.TAP, target=hop) if hop else None


def next_planned_action(world: WorldModel) -> Action | None:
    here = world.scene_id or ""
    facts = world.state.facts.values()
    gives = {f.value: f.subject for f in facts if f.predicate == "gives" and f.status == FactStatus.KNOWN_TRUE}
    for f in facts:
        if f.predicate != "opens_with" or f.status != FactStatus.KNOWN_TRUE:
            continue
        if f.subject in world.state.opened:          # already unlocked in this episode
            continue
        lock_scene, lock = f.subject.split("/", 1)
        if f.value in world.inventory:
            if lock_scene == here:
                if any(h.id == lock for h in world.hotspots()):
                    return Action(kind=ActionKind.USE_ITEM, item=f.value, target=lock)
                continue
            if (a := _walk(world, lock_scene)):
                return a
        elif f.value in gives and f.value not in world.inventory:
            src_scene, src = gives[f.value].split("/", 1)
            if src_scene == here and any(h.id == src for h in world.hotspots()):
                return Action(kind=ActionKind.TAP, target=src)
            if (a := _walk(world, src_scene)):
                return a
    return None
