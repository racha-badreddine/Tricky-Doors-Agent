"""An item whose use only opens its own view does not "open" the objects it was used on (21 Dec run 153557).

The potion recipe has a "+" in the inventory: using it shows the recipe close-up. Memory wrote that it opened the
wooden puzzle piece, the metal cup and the ruby (opens_with KNOWN_TRUE, state "open"), and pair_score then let no
item be tried on those objects again, though the game had said "Some other item is needed." for two of them.
"""

from memory_helpers import fb, obs

from tricky_doors.contracts.facts import FactStatus
from tricky_doors.memory.world_model import WorldModel

SPOTS = ("piece", "cup", "back")


def use(w, step, target, item="recipe", to="recipe_view", lost=()):
    w.update(observation=obs(scene=to, step=step, inv=("recipe", "key"), hotspots=("back",)),
             feedback=fb(step, target, before="lab", after=to, changed=True, item=item, lost=lost))
    w.update(observation=obs(scene="lab", step=step, inv=("recipe", "key"), hotspots=SPOTS),
             feedback=fb(step, "back", before=to, after="lab", changed=True))


def lab(w, step=0):
    w.update(observation=obs(scene="lab", step=step, inv=("recipe", "key"), hotspots=SPOTS))


def said_needs(w, step, target):
    f = fb(step, target, before="lab", after="lab").model_copy(update={"message": "Some other item is needed."})
    w.update(observation=obs(scene="lab", step=step, inv=("recipe", "key"), hotspots=SPOTS), feedback=f)


def test_one_move_alone_still_counts_as_opening():
    """A key that stays in the inventory after a door let us through (the simulator's keys do): one use cannot
    tell a door from the item's view, so it opens, until a second object leads to the same screen."""
    w = WorldModel()
    lab(w)
    use(w, 1, "piece")
    f = w.fact("lab/piece", "opens_with")
    assert f.value == "recipe" and f.status == FactStatus.KNOWN_TRUE and "lab/piece" in w.state.opened


def test_the_same_screen_from_another_object_is_the_items_view():
    w = WorldModel()
    lab(w)
    said_needs(w, 1, "piece")
    said_needs(w, 2, "cup")
    use(w, 3, "piece")
    use(w, 4, "cup")
    assert w.fact("lab/piece", "opens_with") is None and w.fact("lab/cup", "opens_with") is None
    assert w.fact("lab/piece", "needs").value == "another item"           # still waiting for an item
    assert w.fact("lab/piece", "state").value == "locked"
    assert not w.state.opened


def test_the_view_undoes_the_state_open_the_first_use_wrote():
    w = WorldModel()
    lab(w)
    said_needs(w, 1, "piece")
    use(w, 2, "piece")
    assert w.fact("lab/piece", "state").value == "open"
    use(w, 3, "cup")
    assert w.fact("lab/piece", "state").value == "locked" and "lab/piece" not in w.state.opened


def test_a_key_used_up_on_a_door_still_opens_it():
    w = WorldModel()
    lab(w)
    use(w, 1, "piece", item="key", to="cellar", lost=("key",))
    f = w.fact("lab/piece", "opens_with")
    assert f.value == "key" and f.status == FactStatus.KNOWN_TRUE and "lab/piece" in w.state.opened


def test_two_doors_to_two_rooms_are_not_a_view():
    w = WorldModel()
    lab(w)
    use(w, 1, "piece", to="cellar")
    use(w, 2, "cup", to="attic")
    assert w.fact("lab/piece", "opens_with").value == "recipe"
    assert w.fact("lab/cup", "opens_with").value == "recipe"
