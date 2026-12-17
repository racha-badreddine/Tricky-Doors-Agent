"""World model under live-phone signals (15 Dec runs): re-detected objects, taps with no effect,
gained items perception cannot name. Memory only; exploration's use is in tests/integration."""

from memory_helpers import fb, obs

from tricky_doors.contracts.facts import FactStatus
from tricky_doors.memory.world_model import REGION_IOU, WorldModel

CHAIR, SHELF = (100, 100, 200, 200), (400, 100, 500, 200)
NUDGED = (104, 98, 203, 201)                      # the chair re-detected: IoU ~0.93


def tap(w, step, target, after_obs, **kw):
    w.update(observation=after_obs, feedback=fb(step, target, **kw))  # feedback first, as in the agent


def room(ids, boxes, step=0, scene="hall", inv=()):
    return obs(scene=scene, hotspots=ids, boxes=boxes, step=step, inv=inv)


# ------------------------------------------------------------------ tried places (point 2)
def test_attempt_records_the_box_the_target_had_when_acted_on():
    w = WorldModel()
    w.update(observation=room(("chair",), {"chair": CHAIR}))
    tap(w, 1, "chair", room(("chair",), {"chair": (0, 0, 5, 5)}, step=1))
    assert w.state.attempts[-1].box == CHAIR           # pre-action box, not the box seen afterwards


def test_reid_object_in_the_same_place_counts_as_tried_whatever_its_label():
    w = WorldModel()
    w.update(observation=room(("chair", "shelf"), {"chair": CHAIR, "shelf": SHELF}))
    after = room(("seat_x", "shelf"), {"seat_x": NUDGED, "shelf": SHELF}, step=1)
    after.hotspots[0].label = "wooden stool"          # new id, new label, same place
    tap(w, 1, "chair", after)
    stool = w.hotspots()[0]
    assert [a.target for a in w.attempts_at(stool)] == ["chair"]
    assert w.tapped_at(stool)
    assert [h.id for h in w.untried_hotspots()] == ["shelf"]
    assert not w.was_tapped("hall", "seat_x")         # the by-id query is unchanged


def test_place_match_needs_a_strong_overlap():
    w = WorldModel()
    w.update(observation=room(("chair",), {"chair": CHAIR}))
    near = (150, 100, 250, 200)                       # half overlapping: IoU 1/3, another object
    tap(w, 1, "chair", room(("lamp",), {"lamp": near}, step=1))
    assert REGION_IOU > 1 / 3
    assert w.attempts_at(w.hotspots()[0]) == []


def test_attempt_stays_with_its_own_object_while_that_is_on_screen():
    w = WorldModel()
    w.update(observation=room(("chair",), {"chair": CHAIR}))
    tap(w, 1, "chair", room(("chair", "cushion"), {"chair": CHAIR, "cushion": NUDGED}, step=1))
    cushion = next(h for h in w.hotspots() if h.id == "cushion")
    assert w.attempts_at(cushion) == []               # two objects on screen are never merged


def test_attempt_goes_to_the_visible_object_overlapping_it_best():
    w = WorldModel()
    w.update(observation=room(("chair",), {"chair": CHAIR}))
    worse = (110, 110, 210, 210)
    tap(w, 1, "chair", room(("a", "b"), {"a": worse, "b": NUDGED}, step=1))
    a, b = sorted(w.hotspots(), key=lambda h: h.id)
    assert w.attempts_at(a) == [] and len(w.attempts_at(b)) == 1


def test_places_are_per_scene_and_per_episode_and_survive_save_load(tmp_path):
    w = WorldModel()
    w.update(observation=room(("chair",), {"chair": CHAIR}))
    tap(w, 1, "chair", room(("seat",), {"seat": NUDGED}, step=1))
    w.save(tmp_path / "m.json")
    loaded = WorldModel.load(tmp_path / "m.json")
    assert loaded.tapped_at(loaded.hotspots()[0])
    assert not loaded.tapped_at(loaded.hotspots()[0], scene_id="kitchen")
    loaded.start_episode()
    loaded.update(observation=room(("seat",), {"seat": NUDGED}))
    assert not loaded.tapped_at(loaded.hotspots()[0])


# ------------------------------------------------------------------ no-effect streak (point 3)
def test_no_effect_streak_counts_taps_in_a_row_that_changed_nothing():
    w = WorldModel()
    w.update(observation=room(("a", "b", "c"), {}))
    assert w.no_effect_streak() == 0
    for i, t in enumerate(("a", "b", "c"), 1):
        tap(w, i, t, room(("a", "b", "c"), {}, step=i))
    assert w.no_effect_streak() == 3 == w.no_effect_streak("hall")


def test_no_effect_streak_ends_at_any_effect_and_ignores_executor_errors():
    w = WorldModel()
    w.update(observation=room(("a", "b"), {}))
    tap(w, 1, "a", room(("a", "b"), {}, step=1))
    tap(w, 2, "b", room(("a", "b"), {}, step=2), changed=True)
    assert w.no_effect_streak() == 0
    tap(w, 3, "a", room(("a", "b"), {}, step=3))
    tap(w, 4, "a", room(("a", "b"), {}, step=4), error="adb timeout")
    assert w.no_effect_streak() == 1
    tap(w, 5, "b", room(("a", "b"), {}, step=5), changed=True, gained=("key",))
    assert w.no_effect_streak() == 0


def test_no_effect_streak_is_per_scene_and_leaving_ends_it():
    w = WorldModel()
    w.update(observation=room(("a", "door"), {}))
    tap(w, 1, "a", room(("a", "door"), {}, step=1))
    tap(w, 2, "door", room(("x",), {}, step=2, scene="kitchen"), after="kitchen", changed=True)
    tap(w, 3, "x", room(("x",), {}, step=3, scene="kitchen"), before="kitchen", after="kitchen")
    assert w.no_effect_streak("kitchen") == 1
    assert w.no_effect_streak("hall") == 0             # the door tap moved us: an effect
    assert w.no_effect_streak("cellar") == 0


# ------------------------------------------------------------------ honest "changed" (point 1)
def test_pixel_diff_no_change_on_reid_objects_feeds_retry_rules_and_no_facts():
    """What memory does once the verifier reports ``changed=False`` for dead taps although perception
    renames the objects every frame."""
    w = WorldModel()
    w.update(observation=room(("chair", "door"), {"chair": CHAIR, "door": SHELF}, inv=("key",)))
    tap(w, 1, "chair", room(("c2", "d2"), {"c2": NUDGED, "d2": SHELF}, step=1, inv=("key",)))
    tap(w, 2, "d2", room(("c3", "d3"), {"c3": CHAIR, "d3": SHELF}, step=2, inv=("key",)), item="key")
    assert [a.outcome for a in w.state.attempts] == ["no_change", "no_change"]
    assert w.no_effect_streak() == 2
    assert [h.id for h in w.untried_hotspots()] == ["d3"]   # chair tried under an id never tapped;
                                                            # the door only had an item used on it
    door = next(h for h in w.hotspots() if h.id == "d3")
    assert [a.item for a in w.attempts_at(door)] == ["key"]
    assert w.state.facts == {} and w.contradictions() == []
    assert all(h.verified is None for h in w.state.scenes["hall"].boxes.values())
    assert not w.pair_retry_allowed("key", door)       # same key, same door, same context: not again
    w.update(observation=room(("c4", "d4"), {"c4": CHAIR, "d4": SHELF}, step=3, inv=("key", "gem")))
    assert w.pair_retry_allowed("key", w.hotspots()[1])   # the inventory changed: worth another try


def test_pixel_diff_no_change_on_a_known_unlock_still_raises_a_contradiction():
    w = WorldModel()
    w.update(observation=room(("door",), {"door": SHELF}, inv=("key",)))
    w.update(feedback=fb(1, "door", item="key", changed=True))
    w.start_episode()
    w.update(observation=room(("door",), {"door": SHELF}, inv=("key",)))
    tap(w, 1, "door", room(("door",), {"door": SHELF}, step=1, inv=("key",)), item="key")
    assert w.contradiction().kind == "unlock_failed"
    assert w.fact("hall/door", "opens_with").status == FactStatus.HYPOTHESIS


# ------------------------------------------------------------------ provisional items (point 4)
def test_gained_item_perception_does_not_list_is_kept_as_provisional():
    w = WorldModel()
    w.update(observation=room(("box",), {}))
    tap(w, 1, "box", room(("box",), {}, step=1), changed=True, gained=("new_item_1",))
    assert w.inventory == ["new_item_1"]
    assert [p.id for p in w.provisional_items()] == ["new_item_1"]
    assert w.provisional_items()[0].source == "hall/box"
    assert w.to_planning_state().inventory == ("new_item_1",)
    assert w.to_planning_state().sources == {"new_item_1": "hall/box"}
    w.update(observation=room(("box",), {}, step=2))  # still not listed: still there
    assert w.inventory == ["new_item_1"]


def test_provisional_item_is_replaced_by_the_first_new_item_perception_lists():
    w = WorldModel()
    w.update(observation=room(("box", "door"), {}, inv=("coin",)))
    tap(w, 1, "box", room(("box", "door"), {}, step=1, inv=("coin",)), changed=True, gained=("new_item_1",))
    tap(w, 2, "door", room(("box", "door"), {}, step=2, inv=("coin",)), item="new_item_1")
    w.update(observation=room(("box", "door"), {}, step=3, inv=("coin", "item_7f3a")))
    assert w.inventory == ["coin", "item_7f3a"] and w.provisional_items() == []
    assert w.fact("hall/box", "gives").value == "item_7f3a"
    assert w.state.attempts[-1].item == "item_7f3a"   # the failed use carries over to the real id


def test_an_item_perception_listed_before_does_not_take_a_provisional_place():
    w = WorldModel()
    w.update(observation=room(("box",), {}, inv=("coin",)))
    w.update(observation=room(("box",), {}, step=1))                     # coin flickers out
    tap(w, 2, "box", room(("box",), {}, step=2), changed=True, gained=("new_item_1",))
    w.update(observation=room(("box",), {}, step=3, inv=("coin",)))     # ... and back
    assert sorted(w.inventory) == ["coin", "new_item_1"]


def test_provisional_item_settles_under_its_own_name_or_goes_when_lost():
    w = WorldModel()
    w.update(observation=room(("box", "door"), {}))
    tap(w, 1, "box", room(("box", "door"), {}, step=1, inv=("key",)), changed=True, gained=("key",))
    assert w.provisional_items() == [] and w.inventory == ["key"]       # today's case: listed at once
    tap(w, 2, "box", room(("box", "door"), {}, step=2, inv=("key",)), changed=True, gained=("gem",))
    assert w.inventory == ["key", "gem"]
    tap(w, 3, "door", room(("box", "door"), {}, step=3, inv=("key",)), item="gem", changed=True,
        lost=("gem",))
    assert w.inventory == ["key"] and w.provisional_items() == []
    w.update(feedback=fb(4, "box", changed=True, gained=("orb",)))
    w.start_episode()
    assert w.provisional_items() == [] and w.inventory == []
