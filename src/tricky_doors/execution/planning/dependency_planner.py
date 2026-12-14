"""Dependency planner (Member 5): chain *known* facts into the next action of a plan.

Facts used (all verified by earlier action results, so they survive a game reset when memory is
persisted):  ``<scene>/<hotspot> opens_with <item>``  and  ``<scene>/<hotspot> gives <item>``.

Plan = get the item (walk to where it is given, take it) -> walk to the lock -> use it.
Returns ONE action per call; the skill is re-asked after every step, so the plan adapts.
Extend with: items that must be combined, puzzle-gated sources, costs for choosing between plans.
"""

from __future__ import annotations

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.exploration.navigation import first_hop
from tricky_doors.memory.world_model import WorldModel


def _walk(world: WorldModel, dst_scene: str) -> Action | None:
    hop = first_hop(world, world.scene_id or "", dst_scene)
    return Action(kind=ActionKind.TAP, target=hop) if hop else None


def next_planned_action(world: WorldModel) -> Action | None:
    # Only verified knowledge (KNOWN_TRUE facts) is planned on: memory's planning snapshot.
    plan = world.to_planning_state()
    here, inventory, visible = plan.scene_id or "", set(plan.inventory), set(plan.hotspots_here)
    for target, item in plan.pending_locks().items():      # known locks not unlocked in this episode
        lock_scene, lock = target.split("/", 1)
        if item in inventory:
            if lock_scene == here:
                if lock in visible:
                    return Action(kind=ActionKind.USE_ITEM, item=item, target=lock)
                continue
            if (a := _walk(world, lock_scene)):
                return a
        elif item in plan.sources:
            src_scene, src = plan.sources[item].split("/", 1)
            if src_scene == here and src in visible:
                return Action(kind=ActionKind.TAP, target=src)
            if (a := _walk(world, src_scene)):
                return a
    return None
