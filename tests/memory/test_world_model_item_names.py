"""Items picked up by a coordinate tap get the name of the game's pick-up box (21 Dec run 153557).

A pick-up shows the item in a box with its name ("Potion recipe") until the next tap puts it in the inventory.
The sweep's taps have no target, so the item was "an item" for the LLM; perception had boxed the popup.
"""

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.memory.world_model import WorldModel

HUD = [Hotspot(id="back", bbox=(2106, 948, 2223, 1062), kind="ui", label="back")]
FIREPLACE = Hotspot(id="stones", bbox=(700, 80, 1650, 850), label="stone fireplace")
POPUP = Hotspot(id="popup", bbox=(921, 180, 1416, 590), kind="item", label="potion recipe")


def look(step, *spots, inv=()):
    return Observation(step=step, scene_id="fire", hotspots=[*spots, *HUD],
                       inventory=[InventoryItem(id=i, xy=(750 + 140 * n, 990)) for n, i in enumerate(inv)])


def tap(step, xy, gained=(), changed=True):
    return Feedback(step=step, action=Action(kind=ActionKind.TAP, xy=xy), scene_before="fire", scene_after="fire",
                    changed=changed, gained_items=list(gained))


def test_a_coordinate_pickup_is_named_after_its_popup():
    w = WorldModel()
    w.update(observation=look(17, FIREPLACE))
    w.update(observation=look(18, POPUP), feedback=tap(18, (1030, 282)))              # the box with the name
    w.update(observation=look(19, inv=("recipe",)), feedback=tap(19, (978, 642), gained=("recipe",)))
    assert w.item_label("recipe") == "potion recipe"


def test_no_popup_no_name_and_two_items_are_not_a_popup():
    w = WorldModel()
    w.update(observation=look(1, FIREPLACE))
    w.update(observation=look(2, inv=("thing",)), feedback=tap(2, (978, 642), gained=("thing",)))
    assert w.item_label("thing") is None                                              # step 232: nothing boxed

    two = POPUP.model_copy(update={"id": "other", "label": "ruby", "bbox": (100, 100, 200, 200)})
    w = WorldModel()
    w.update(observation=look(1, POPUP, two))
    w.update(observation=look(2, inv=("thing",)), feedback=tap(2, (978, 642), gained=("thing",)))
    assert w.item_label("thing") is None                                              # which one? say nothing


def test_the_inventory_name_still_comes_first_and_a_tapped_collectible_keeps_its_label():
    w = WorldModel()
    w.update(observation=look(1, POPUP))
    named = Observation(step=2, scene_id="fire", hotspots=HUD,
                        inventory=[InventoryItem(id="recipe", xy=(750, 990), label="old recipe")])
    w.update(observation=named, feedback=tap(2, (978, 642), gained=("recipe",)))
    assert w.item_label("recipe") == "old recipe"

    knife = Hotspot(id="knife", bbox=(914, 169, 1416, 594), kind="item", label="ritual knife")
    w = WorldModel()
    w.update(observation=look(1, knife))
    w.update(observation=look(2, inv=("k",)),
             feedback=Feedback(step=2, action=Action(kind=ActionKind.TAP, target="knife"), scene_before="fire",
                               scene_after="fire", changed=True, gained_items=["k"]))
    assert w.item_label("k") == "ritual knife"


def test_an_object_that_is_not_a_collectible_names_nothing():
    w = WorldModel()
    w.update(observation=look(1, FIREPLACE))                                          # one object, not an item
    w.update(observation=look(2, inv=("thing",)), feedback=tap(2, (978, 642), gained=("thing",)))
    assert w.item_label("thing") is None
