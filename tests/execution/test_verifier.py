"""build_feedback: hotspots compared as objects, so an id change alone is not a screen change."""

from __future__ import annotations

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.execution.verifier import build_feedback, hotspots_changed

TAP = Action(kind=ActionKind.TAP, target="door")
DOOR = (60, 200, 340, 500)
LAMP = (600, 200, 900, 500)


def hs(id_, bbox, state=None):
    return Hotspot(id=id_, bbox=bbox, state=state)


def obs(*spots, scene="room", items=(), puzzle=None):
    return Observation(step=0, scene_id=scene, hotspots=list(spots),
                       inventory=[InventoryItem(id=i, xy=(0, 0)) for i in items], puzzle_kind=puzzle)


def shifted(box, d=5):
    return (box[0] + d, box[1] - d, box[2] + d, box[3] - d)


def changed(before, after):
    return build_feedback(1, TAP, before, after).changed


def test_nothing_happened():
    assert not changed(obs(hs("door", DOOR, "locked"), hs("lamp", LAMP)), obs(hs("door", DOOR, "locked"), hs("lamp", LAMP)))


def test_only_ids_changed_is_not_a_change():
    before = obs(hs("door", DOOR, "locked"), hs("lamp", LAMP))
    after = obs(hs("hotspot_1a2b", shifted(DOOR), "locked"), hs("hotspot_3c4d", shifted(LAMP)))
    assert not changed(before, after)


def test_real_state_change_under_a_new_id_is_a_change():
    before = obs(hs("door", DOOR, "locked"), hs("lamp", LAMP))
    after = obs(hs("hotspot_1a2b", shifted(DOOR), "open"), hs("lamp", LAMP))
    assert changed(before, after)


def test_same_id_state_change_as_before():
    assert changed(obs(hs("drawer", DOOR, "closed")), obs(hs("drawer", DOOR, "open")))


def test_same_id_moved_box_is_not_a_change():
    """As before: hotspots with the same id are compared by state only."""
    assert not changed(obs(hs("door", DOOR)), obs(hs("door", (0, 0, 50, 50))))


def test_new_object_appears():
    before = obs(hs("drawer", DOOR, "open"))
    after = obs(hs("hotspot_d", shifted(DOOR), "open"), hs("hotspot_key", (100, 250, 150, 300)))
    assert changed(before, after)


def test_object_disappears():
    assert changed(obs(hs("key", (100, 250, 150, 300)), hs("lamp", LAMP)), obs(hs("hotspot_l", shifted(LAMP))))


def test_new_id_far_away_is_another_object():
    assert changed(obs(hs("door", DOOR)), obs(hs("hotspot_x", (600, 1200, 900, 1500))))


def test_overlap_below_threshold_is_another_object():
    moved = (DOOR[0] + 150, DOOR[1], DOOR[2] + 150, DOOR[3])           # IoU ~0.30
    assert hotspots_changed([hs("door", DOOR)], [hs("hotspot_x", moved)])
    assert not hotspots_changed([hs("door", DOOR)], [hs("hotspot_x", moved)], min_iou=0.25)


def test_best_overlap_wins_and_each_object_matches_once():
    """Two old boxes, two new ids: each pairs with its best overlap, so states are compared correctly."""
    a, b = (0, 0, 200, 200), (150, 0, 350, 200)
    before = [hs("a", a, "closed"), hs("b", b, "closed")]
    assert not hotspots_changed(before, [hs("x", shifted(b, 3), "closed"), hs("y", shifted(a, 3), "closed")])
    assert hotspots_changed(before, [hs("x", shifted(b, 3), "open"), hs("y", shifted(a, 3), "closed")])


def test_scene_inventory_and_puzzle_changes_still_count():
    o = obs(hs("door", DOOR))
    assert changed(o, obs(hs("door", DOOR), scene="hall"))
    fb = build_feedback(1, TAP, o, obs(hs("door", DOOR), items=["key"]))
    assert fb.changed and fb.gained_items == ["key"]
    assert changed(o, obs(hs("door", DOOR), puzzle="queens"))


def test_empty_screens():
    assert not hotspots_changed([], [])
    assert hotspots_changed([], [hs("a", DOOR)])


def test_item_replacement_and_movement_compare_visual_ids():
    before = obs().model_copy(update={"inventory": [
        InventoryItem(id="key", xy=(0, 0)), InventoryItem(id="broom", xy=(75, 0)),
    ]})
    after = before.model_copy(update={"inventory": [
        InventoryItem(id="broom", xy=(150, 0)), InventoryItem(id="ruby", xy=before.inventory[0].xy),
    ]})
    use = Action(kind=ActionKind.USE_ITEM, item="key", target="lock")
    fb = build_feedback(1, use, before, after)
    assert fb.changed and fb.gained_items == ["ruby"] and fb.lost_items == ["key"]
    hidden = after.model_copy(update={"inventory": [], "inventory_known": False})
    assert not build_feedback(1, use, before, hidden).changed


def test_an_item_that_stays_in_its_slot_keeps_its_id_unless_it_was_used_up():
    """Safety net behind perception's selected-icon matcher (18 Dec: _0001 <-> _0002 after every failed use)."""
    from tricky_doors.contracts.actions import Action, ActionKind
    from tricky_doors.contracts.observation import InventoryItem, Observation
    from tricky_doors.execution.verifier import build_feedback, keep_item_ids

    before = Observation(step=1, scene_id="table", inventory=[
        InventoryItem(id="item_0001", xy=(751, 993), label="doll"), InventoryItem(id="key_0003", xy=(892, 993))])
    after = Observation(step=2, scene_id="table", inventory=[
        InventoryItem(id="item_0002", xy=(751, 996)), InventoryItem(id="key_0003", xy=(892, 996))])
    kept = keep_item_ids(before, after)
    assert [(i.id, i.label) for i in kept.inventory] == [("item_0001", "doll"), ("key_0003", None)]
    fb = build_feedback(2, Action(kind=ActionKind.USE_ITEM, item="item_0001", target="bowl"), before, kept)
    assert fb.gained_items == [] and fb.lost_items == []
    # Rabia's case: the doll was used up by a use that worked, and the reward lands in its slot.
    reward = keep_item_ids(before, after, used_up="item_0001")
    assert [i.id for i in reward.inventory] == ["item_0002", "key_0003"]
    elsewhere = after.model_copy(update={"inventory": [InventoryItem(id="item_0002", xy=(1200, 993)),
                                                       InventoryItem(id="key_0003", xy=(892, 993))]})
    assert [i.id for i in keep_item_ids(before, elsewhere).inventory] == ["item_0002", "key_0003"]
    hidden = after.model_copy(update={"inventory": [], "inventory_known": False})
    assert keep_item_ids(before, hidden) is hidden


def test_a_used_item_with_the_same_name_keeps_its_id():
    """20 Dec emulator run: "broom with bristles" came back as "broom with handle" under a new id after each use."""
    from tricky_doors.contracts.observation import InventoryItem, Observation
    from tricky_doors.execution.verifier import keep_item_ids

    def seen(step, item_id, label):
        return Observation(step=step, scene_id="room", inventory=[InventoryItem(id=item_id, xy=(751, 993), label=label)])

    before, flip = seen(1, "i2", "broom with bristles"), seen(2, "i3", "broom with handle")
    assert [i.id for i in keep_item_ids(before, flip, used_up="i2").inventory] == ["i2"]
    reward = seen(2, "i3", "red gem")
    assert [i.id for i in keep_item_ids(before, reward, used_up="i2").inventory] == ["i3"]          # a new item


def test_items_right_of_a_used_up_item_keep_their_ids_when_they_move_left():
    """20 Dec emulator run: broom used up on the cobweb; the key with balls moved into its slot as a "new" item."""
    from tricky_doors.contracts.observation import InventoryItem, Observation
    from tricky_doors.execution.verifier import keep_item_ids

    before = Observation(step=1, scene_id="web", inventory=[
        InventoryItem(id="broom", xy=(751, 993), label="broom"), InventoryItem(id="kwb", xy=(892, 993))])
    after = Observation(step=2, scene_id="web", inventory=[InventoryItem(id="new1", xy=(751, 993))])
    assert [i.id for i in keep_item_ids(before, after, used_up="broom").inventory] == ["kwb"]
    # a reward that comes with it is the last item, and stays new
    both = after.model_copy(update={"inventory": [InventoryItem(id="new1", xy=(751, 993)),
                                                  InventoryItem(id="new2", xy=(892, 993))]})
    shifted = keep_item_ids(before, both.model_copy(update={"inventory": both.inventory[:1]}), used_up="broom")
    assert [i.id for i in shifted.inventory] == ["kwb"]
    assert [i.id for i in keep_item_ids(before, both, used_up="broom").inventory] == ["kwb", "new2"]
