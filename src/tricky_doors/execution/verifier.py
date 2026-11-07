"""Execute-and-verify (Member 5): compare observations before/after an action -> Feedback."""

from __future__ import annotations

from tricky_doors.contracts.actions import Action
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.observation import Observation


def build_feedback(step: int, action: Action, before: Observation, after: Observation) -> Feedback:
    inv_b = {i.id for i in before.inventory}
    inv_a = {i.id for i in after.inventory}
    hs_b = {(h.id, h.state) for h in before.hotspots}
    hs_a = {(h.id, h.state) for h in after.hotspots}
    gained, lost = sorted(inv_a - inv_b), sorted(inv_b - inv_a)
    changed = bool(
        before.scene_id != after.scene_id or gained or lost or hs_b != hs_a or after.puzzle_kind != before.puzzle_kind
    )
    return Feedback(
        step=step,
        action=action,
        scene_before=before.scene_id,
        scene_after=after.scene_id,
        changed=changed,
        gained_items=gained,
        lost_items=lost,
    )
