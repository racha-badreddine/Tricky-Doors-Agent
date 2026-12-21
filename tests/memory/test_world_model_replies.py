"""Memory learns from the game's replies (18 / 20 Dec runs): failed uses, remarks, locks, late pick-ups."""

from memory_helpers import fb, obs

from tricky_doors.contracts.facts import FactStatus
from tricky_doors.memory.world_model import SELECTED_ITEM, WorldModel

SHELF, JAR = (1584, 385, 1865, 472), (1645, 491, 1713, 636)


def look(w, spots, step=0, scene="hall", inv=(), labels=None, kinds=None):
    o = obs(scene=scene, hotspots=tuple(spots), boxes=spots, step=step, inv=inv)
    for h in o.hotspots:
        h.label = (labels or {}).get(h.id)
        h.kind = (kinds or {}).get(h.id, "unknown")
    return o


def act(w, step, target, after, said=None, **kw):
    f = fb(step, target, **kw)
    f.message = said
    w.update(observation=after, feedback=f)


# ------------------------------------------------------------------ failed item uses (18 Dec 2, 20 Dec 2)
def test_a_refused_use_is_never_repeated_on_that_object_under_any_id_or_inventory():
    w = WorldModel()
    w.update(observation=look(w, {"shelf": SHELF}, inv=("broom",)))
    act(w, 1, "shelf", look(w, {"shelf": SHELF}, step=1, inv=("broom",)), item="broom", changed=True,
        said="Some other item is needed.")
    assert w.fact("hall/shelf", "opens_with") is None
    # Re-detected under a new id, and the inventory changed (a usual reason to retry): still refused.
    w.update(observation=look(w, {"shelf_2": (1590, 380, 1868, 470)}, step=2, inv=("broom", "coin")))
    shelf = w.hotspots()[0]
    assert not w.pair_retry_allowed("broom", shelf)
    assert w.pair_retry_allowed("coin", shelf)


def test_a_silent_use_that_kept_the_item_opens_nothing_for_sure():
    """20 Dec step 76: no reply, the item stayed selected, nothing gained."""
    w = WorldModel()
    w.update(observation=look(w, {"wall": (1588, 0, 2336, 1078)}, inv=("knife",)))
    act(w, 1, "wall", look(w, {"wall": (1588, 0, 2336, 1078)}, step=1, inv=("knife",)), item="knife", changed=True)
    assert w.fact("hall/wall", "opens_with").status == FactStatus.HYPOTHESIS
    assert w.to_planning_state().opened == ()


def test_a_scene_remark_after_a_use_is_no_evidence_it_worked():
    """20 Dec step 33: the shelves' remark came back after a use."""
    w = WorldModel()
    w.update(observation=look(w, {"shelf": SHELF, "jar": JAR}, inv=("broom",)))
    act(w, 1, "shelf", look(w, {"shelf": SHELF, "jar": JAR}, step=1, inv=("broom",)),
        said="I wonder why there are so many different dishes here?")
    act(w, 2, "jar", look(w, {"shelf": SHELF, "jar": JAR}, step=2, inv=("broom",)), item="broom", changed=True,
        said="I wonder why there are so many different dishes here?")
    assert w.fact("hall/jar", "opens_with").status == FactStatus.HYPOTHESIS


def test_a_used_up_key_opens_its_target():
    w = WorldModel()
    w.update(observation=look(w, {"door": (0, 0, 100, 200)}, inv=("key",)))
    act(w, 1, "door", look(w, {"door": (0, 0, 100, 200)}, step=1), item="key", changed=True, lost=["key"])
    assert w.fact("hall/door", "opens_with").status == FactStatus.KNOWN_TRUE
    assert w.to_planning_state().opened == ("hall/door",)


def test_a_plain_tap_answered_as_a_use_was_a_use_of_the_selected_item():
    """20 Dec step 43: the broom was still selected; the shovel itself was never looked at."""
    w = WorldModel()
    spots = {"shovel": (933, 84, 1039, 559)}
    w.update(observation=look(w, spots))
    act(w, 1, "shovel", look(w, spots, step=1), changed=True, said="No, this item can't be used here...")
    assert w.state.attempts[-1].item == SELECTED_ITEM
    assert [h.id for h in w.untried_hotspots()] == ["shovel"]
    act(w, 2, "shovel", look(w, spots, step=2), changed=True, said="No, this item can't be used here...")
    assert w.untried_hotspots() == []        # the selection stuck: tapping again only repeats it


# ------------------------------------------------------------------ remarks (20 Dec 4)
def test_a_remark_is_no_change():
    w = WorldModel()
    w.update(observation=look(w, {"shelf": SHELF}))
    act(w, 1, "shelf", look(w, {"shelf": SHELF}, step=1), changed=True,
        said="I wonder why there are so many different dishes here?")
    assert w.state.attempts[-1].outcome == "no_change"


def test_boxes_with_the_same_reply_are_one_object():
    """Shelves of one shelf unit, each box tapped once, same reply: a new box among them is tried, a jar
    standing on them is not."""
    w = WorldModel()
    said = "I wonder why there are so many different dishes here?"
    w.update(observation=look(w, {"s1": SHELF}))
    act(w, 1, "s1", look(w, {"s2": (1588, 480, 1865, 616)}, step=1), changed=True, said=said)
    act(w, 2, "s2", look(w, {"s3": (1588, 399, 1865, 636), "jar": JAR}, step=2), changed=True, said=said)
    s3, jar = sorted(w.hotspots(), key=lambda h: h.id != "s3")
    assert w.tapped_at(s3) and not w.tapped_at(jar)
    assert len(w.reply_groups()) == 1


def test_different_replies_or_far_boxes_are_not_merged():
    w = WorldModel()
    w.update(observation=look(w, {"a": (0, 0, 100, 100)}))
    act(w, 1, "a", look(w, {"b": (500, 0, 600, 100)}, step=1), said="Nice.")
    act(w, 2, "b", look(w, {"c": (200, 0, 400, 100)}, step=2), said="Nice.")
    assert w.reply_groups() == [] and w.untried_hotspots()[0].id == "c"


# ------------------------------------------------------------------ replies as state (20 Dec 2, 18 Dec 3)
def test_locked_with_a_key_marks_the_target_locked_until_a_use_opens_it():
    w = WorldModel()
    door = {"cabinet": (769, 194, 1374, 659)}
    w.update(observation=look(w, door, inv=("key",)))
    act(w, 1, "cabinet", look(w, door, step=1, inv=("key",)), said="It is locked with a key.")
    assert w.fact("hall/cabinet", "state").value == "locked"
    assert w.fact("hall/cabinet", "needs").value == "a key"
    act(w, 2, "cabinet", look(w, door, step=2), item="key", changed=True, lost=["key"])
    assert w.fact("hall/cabinet", "state").value == "open"
    assert w.contradictions() == []


def test_a_lock_with_four_keyholes_is_open_only_after_four_keys():
    """20 Dec: the first key went in at step 15, the keyholes were read at step 16 (from the lock plate)."""
    w = WorldModel()
    spots = {"door": (671, 68, 1667, 858), "plate": (1036, 294, 1339, 517)}
    w.update(observation=look(w, spots, inv=("k1", "k2")))
    act(w, 1, "door", look(w, spots, step=1, inv=("k2",)), item="k1", changed=True, lost=["k1"])
    assert w.to_planning_state().opened == ("hall/door",)
    act(w, 2, "plate", look(w, spots, step=2, inv=("k2",)), said="The lock has four keyholes for different keys.")
    (lock,) = w.multi_locks()
    assert (lock.subject, lock.needed, lock.used) == ("hall/plate", 4, ["k1"])
    assert w.to_planning_state().opened == ()                      # one key of four: not done
    assert w.keys_wanted() == {"hall/plate": 3} == w.to_planning_state().keys_wanted
    assert w.fact("hall/plate", "keys_used").value == "1"
    act(w, 3, "plate", look(w, spots, step=3), item="k2", changed=True, lost=["k2"])
    assert w.multi_locks()[0].used == ["k1", "k2"] and w.keys_wanted() == {"hall/plate": 2}
    w.start_episode()
    assert w.keys_wanted() == {"hall/plate": 4} and w.fact("hall/plate", "keys_used").value == "0"


# ------------------------------------------------------------------ item names (20 Dec 3)
def test_a_pick_up_that_shows_one_step_late_is_named_after_the_collectible():
    """20 Dec steps 48 / 49: the key was tapped, the inventory showed it with the tap on "back"."""
    w = WorldModel()
    spots = {"key": (900, 170, 1420, 590), "back": (2100, 942, 2229, 1068)}
    kinds = {"key": "item", "back": "ui"}
    labels = {"key": "key with balls", "back": "back"}
    w.update(observation=look(w, spots, labels=labels, kinds=kinds))
    act(w, 1, "key", look(w, {"back": spots["back"]}, step=1, labels=labels, kinds=kinds), changed=True)
    act(w, 2, "back", look(w, {"back": spots["back"]}, step=2, inv=("item_7",), labels=labels, kinds=kinds),
        changed=True, gained=["item_7"])
    assert w.item_label("item_7") == "key with balls"
    assert w.fact("hall/key", "gives").value == "item_7" and w.fact("hall/back", "gives") is None


def test_a_gain_on_a_collectible_keeps_its_own_name_and_a_use_names_nothing():
    w = WorldModel()
    spots = {"knife": (900, 170, 1420, 590), "sack": (0, 0, 200, 200)}
    kinds = {"knife": "item"}
    labels = {"knife": "ritual knife", "sack": "sack"}
    w.update(observation=look(w, spots, inv=("rope",), labels=labels, kinds=kinds))
    act(w, 1, "knife", look(w, spots, step=1, inv=("rope", "i1"), labels=labels, kinds=kinds), changed=True,
        gained=["i1"])
    act(w, 2, "sack", look(w, spots, step=2, inv=("i1", "i2"), labels=labels, kinds=kinds), item="rope",
        changed=True, gained=["i2"], lost=["rope"])
    assert w.item_label("i1") == "ritual knife" and w.item_label("i2") is None



def test_unclassified_replies_are_the_ones_no_phrase_reads():
    w = WorldModel()
    for step, (target, said) in enumerate([("door", "It is locked with a key."), ("box", "So many different dishes."),
                                           ("door", "The door won't budge.")], start=1):
        w.update(observation=obs(step=step), feedback=fb(step, target).model_copy(update={"message": said}))
    assert [(a.target, a.message) for a in w.unclassified_replies()] == [
        ("box", "So many different dishes."), ("door", "The door won't budge.")]
    assert w.unclassified_replies("elsewhere") == []
