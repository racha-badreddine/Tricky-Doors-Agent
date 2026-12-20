"""Cheap evidence for post-action inventory changes using the captured frames."""

from typing import Literal

from tricky_doors.contracts.observation import Observation

from .frame_diff import _image

InventoryEffect = Literal["selection", "material", "ambiguous", "unavailable"]


def inventory_effect(before_frame, after_frame, before: Observation, item_id: str | None) -> InventoryEffect:
    """Separate a selected icon changing appearance from inventory contents changing."""
    item = next((i for i in before.inventory if i.id == item_id), None)
    if item is None or not before.inventory_known:
        return "unavailable"
    a, b = _image(before_frame), _image(after_frame)
    if a is None or b is None or a.size != b.size:
        return "unavailable"
    from tricky_doors.perception.hud import inspect_hud  # noqa: PLC0415
    from tricky_doors.perception.inventory_identity import _matches_selected_icon, _Sample  # noqa: PLC0415

    _, slots_before, visible_before = inspect_hud(a)
    _, slots_after, visible_after = inspect_hud(b)
    if not (visible_before["inventory_strip"] and visible_after["inventory_strip"]):
        return "unavailable"
    old_slots = {s.slot_index: s.bbox for s in slots_before}
    new_slots = {s.slot_index: s.bbox for s in slots_after}
    if old_slots.keys() != new_slots.keys():
        return "material"
    x, y = item.xy
    selected = next((index for index, (x1, y1, x2, y2) in old_slots.items()
                     if x1 <= x < x2 and y1 <= y < y2), None)
    if selected is None or len(old_slots) != len(before.inventory):
        return "unavailable"
    # Check all other slots before treating the selected slot as ambiguous.
    order = [index for index in old_slots if index != selected] + [selected]
    for index in order:
        old_box = old_slots[index]
        new_box = new_slots[index]
        old, new = _Sample.from_crop(a.crop(old_box)), _Sample.from_crop(b.crop(new_box))
        distance = old.distance(new)
        if index != selected and distance > 4:
            return "material"
        if index == selected and distance > 4 and not _matches_selected_icon(old, new):
            # A strong colour mismatch is material. A shape change can be
            # clipping or selection, so it needs an independently verified reply.
            if distance == 64 and old.signature is not None and new.signature is not None:
                return "material"
            return "ambiguous"
    return "selection"
