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


def _still_there(world: WorldModel, scene_id: str, hotspot_id: str) -> bool:
    """Memory's latest look at ``scene_id`` still lists ``hotspot_id``.

    21 Dec run 001047: a known lock's object came back under another id; the plan walked to its scene, found it
    "not visible", gave up there, explore walked back, and the plan walked again (steps 43-54, six round trips).
    A plan step is only proposed for an object the scene still shows; otherwise exploration and investigate
    (which match objects by place, not id) take over.
    """
    return any(h.id == hotspot_id for h in world.hotspots(scene_id))


def next_planned_action(world: WorldModel) -> Action | None:
    # Only verified knowledge (KNOWN_TRUE facts) is planned on: memory's planning snapshot.
    plan = world.to_planning_state()
    viewers = world.viewer_items()
    here, inventory, visible = plan.scene_id or "", set(plan.inventory), set(plan.hotspots_here)
    for target, item in plan.pending_locks().items():      # known locks not unlocked in this episode
        if item in viewers:
            continue            # "opened" by an item that only opens its own page (run 142123 steps 165-176)
        lock_scene, lock = target.split("/", 1)
        if item in inventory:
            if lock_scene == here:
                if lock in visible:
                    return Action(kind=ActionKind.USE_ITEM, item=item, target=lock)
                continue
            if _still_there(world, lock_scene, lock) and (a := _walk(world, lock_scene)):
                return a
        elif item in plan.sources:
            src_scene, src = plan.sources[item].split("/", 1)
            if src_scene == here and src in visible:
                return Action(kind=ActionKind.TAP, target=src)
            if src_scene != here and _still_there(world, src_scene, src) and (a := _walk(world, src_scene)):
                return a
    return None
def next_hint_step(world: WorldModel, skip: set[str] | None = None) -> tuple[Action, str, str] | None:
    """The LLM's best idea still open (``strategy.llm_pairs``, arm "hints"): (action, rationale, fact key).

    Here: use the item on the object (found again by its place if perception gave it a new id). Elsewhere:
    one hop toward its room (the rationale starts with "walk to ", so the router lets the walk finish). Ideas
    whose object is gone, or whose use is refused or was already tried in this situation, are passed over;
    ``skip`` holds ideas given up by the caller (the object was not found on arrival).
    """
    from tricky_doors.exploration.spatial import visible_hotspot  # noqa: PLC0415 (exploration imports memory)
    from tricky_doors.strategy.llm_pairs import hints  # noqa: PLC0415
    from tricky_doors.strategy.memory_view import item_name, object_name  # noqa: PLC0415

    here = world.scene_id or ""
    for f in hints(world):
        key = f"{f.subject}|{f.predicate}"
        if skip and key in skip:
            continue
        scene, _, hid = f.subject.partition("/")
        if f.subject in world.state.opened:
            continue
        h = visible_hotspot(world, scene, hid)
        if h is None or not world.pair_retry_allowed(f.value, h, scene_id=scene):
            continue
        what = f"{item_name(world, f.value)} on {object_name(world, scene, h.id)}"
        if scene == here:
            return Action(kind=ActionKind.USE_ITEM, item=f.value, target=h.id), f"try {what} (LLM idea)", key
        hop = first_hop(world, here, scene, infer_back=True)
        if hop:
            return (Action(kind=ActionKind.TAP, target=hop),
                    f"walk to {scene} via '{hop}' to try {what} (LLM idea)", key)
    return None
