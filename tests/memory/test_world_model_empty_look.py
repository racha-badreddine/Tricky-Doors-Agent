"""A look at a scene with no objects keeps the scene's last objects (run 190208, obs_0027: the four-keyhole lock
close-up came back empty, the lock stopped being a target and the key with monograms was never tried on it)."""

from types import SimpleNamespace

from memory_helpers import fb, obs
from PIL import Image

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.contracts.skill import Proposal, Termination
from tricky_doors.core.config import load_config
from tricky_doors.memory.world_model import WorldModel

LOCK, BACK = (1036, 294, 1339, 517), (2100, 942, 2229, 1068)


def closeup(step, *spots, inv=()):
    o = obs(scene="lock", hotspots=tuple(spots), boxes={"lock": LOCK, "lock_2": LOCK, "back": BACK}, step=step, inv=inv)
    for h in o.hotspots:
        h.kind = "ui" if h.id == "back" else "unknown"
        h.label = h.id
    return o


def test_an_empty_look_keeps_the_last_objects():
    w = WorldModel()
    w.update(observation=closeup(0, "lock", "back"))
    w.update(observation=closeup(1, "back"))
    assert {h.id for h in w.hotspots()} == {"lock", "back"}
    assert w.objects_kept_since() == 1 and w.kept_hotspot("lock").bbox == LOCK
    assert w.kept_hotspot("back") is not None and w.kept_hotspot("nope") is None
    w.update(observation=closeup(2, "back"))
    assert w.objects_kept_since() == 1                      # still since the first empty look


def test_a_look_with_objects_replaces_the_kept_ones():
    w = WorldModel()
    w.update(observation=closeup(0, "lock", "back"))
    w.update(observation=closeup(1, "back"))
    w.update(observation=closeup(2, "lock_2", "back"))
    assert {h.id for h in w.hotspots()} == {"lock_2", "back"}
    assert w.objects_kept_since() is None and w.kept_hotspot("lock_2") is None


def test_a_scene_that_never_had_objects_keeps_nothing():
    w = WorldModel()
    w.update(observation=closeup(0, "back"))
    w.update(observation=closeup(1, "back"))
    assert w.objects_kept_since() is None


def test_kept_objects_stay_targets_and_tried_places_still_count():
    w = WorldModel()
    w.update(observation=closeup(0, "lock", "back", inv=("key",)))
    w.update(observation=closeup(1, "back", inv=("key",)), feedback=fb(1, "lock", before="lock", after="lock"))
    lock = next(h for h in w.hotspots() if h.id == "lock")
    assert w.tapped_at(lock) and w.pair_retry_allowed("key", lock)


def test_an_object_picked_up_is_not_kept():
    """The last key on the table: the tap took it, the next look shows only HUD. Memory must not keep it."""
    w = WorldModel()
    w.update(observation=closeup(0, "lock", "back"))
    w.update(observation=closeup(1, "back", inv=("key",)),
             feedback=fb(1, "lock", before="lock", after="lock", changed=True, gained=("key",)))
    assert {h.id for h in w.hotspots()} == {"back"}
    assert w.objects_kept_since() is None and w.kept_hotspot("lock") is None


def test_a_kept_object_picked_up_later_is_dropped():
    w = WorldModel()
    w.update(observation=closeup(0, "lock", "back"))
    w.update(observation=closeup(1, "back"))
    assert w.kept_hotspot("lock") is not None
    w.update(observation=closeup(2, "back", inv=("key",)),
             feedback=fb(2, "lock", before="lock", after="lock", changed=True, gained=("key",)))
    assert w.kept_hotspot("lock") is None and w.objects_kept_since() is None


def taps(w, first, n, inv=(), item=None):
    """``n`` attempts on the kept lock, each followed by another empty look; returns the next step."""
    for step in range(first, first + n):
        w.update(observation=closeup(step, "back", inv=inv),
                 feedback=fb(step, "lock", before="lock", after="lock", item=item))
    return first + n


def test_a_wrong_key_does_not_drop_a_kept_lock():
    """Run 190208: the lock is kept while a key in the inventory has not been tried on it, however often it was
    tapped; one key that did nothing is no reason to forget the lock."""
    inv = ("key", "monogram_key")
    w = WorldModel()
    w.update(observation=closeup(0, "lock", "back", inv=inv))
    step = taps(w, 1, 12, inv=inv)
    taps(w, step, 1, inv=inv, item="key")
    assert w.kept_hotspot("lock") is not None


def test_kept_objects_go_after_ten_attempts_on_each_with_every_item_tried():
    w = WorldModel()
    w.update(observation=closeup(0, "lock", "back", inv=("key",)))
    step = taps(w, 1, 8, inv=("key",))
    step = taps(w, step, 1, inv=("key",), item="key")
    assert w.kept_hotspot("lock") is not None               # 9 attempts: one tap proves little, taps miss
    taps(w, step, 1, inv=("key",))
    assert w.kept_hotspot("lock") is None and w.objects_kept_since() is None
    assert {h.id for h in w.hotspots()} == {"back"}


def test_an_untapped_kept_object_stays_after_many_empty_looks():
    w = WorldModel()
    w.update(observation=closeup(0, "lock", "back"))
    for step in range(1, 15):
        w.update(observation=closeup(step, "back"))
    assert w.kept_hotspot("lock") is not None


def test_each_rule_has_a_switch():
    off = WorldModel(keep_empty_look=False)
    off.update(observation=closeup(0, "lock", "back"))
    off.update(observation=closeup(1, "back"))
    assert off.kept_hotspot("lock") is None and off.objects_kept_since() is None

    keep_taken = WorldModel(drop_taken=False)
    keep_taken.update(observation=closeup(0, "lock", "back"))
    keep_taken.update(observation=closeup(1, "back"))
    keep_taken.update(observation=closeup(2, "back", inv=("key",)),
                      feedback=fb(2, "lock", before="lock", after="lock", changed=True, gained=("key",)))
    assert keep_taken.kept_hotspot("lock") is not None

    never = WorldModel(kept_max_attempts=0)
    never.update(observation=closeup(0, "lock", "back"))
    taps(never, 1, 15)
    assert never.kept_hotspot("lock") is not None

    three = WorldModel(kept_max_attempts=3)
    three.update(observation=closeup(0, "lock", "back"))
    taps(three, 1, 3)
    assert three.kept_hotspot("lock") is None


def test_the_agent_uses_an_item_on_a_kept_target(cfg_path):
    """End to end: the second look is empty; the skill still proposes the key on the lock, and the executor taps
    where memory last saw the lock instead of failing with "not on screen"."""
    key = InventoryItem(id="key", xy=(700, 1000))

    class Device:
        def __init__(self):
            self.inputs = []

        def screenshot(self):
            return Image.new("RGB", (2340, 1080), (60, 40, 30))

        def tap(self, x, y):
            self.inputs.append((x, y))

        def is_done(self):
            return len(self.inputs) >= 2

    class Perceiver:
        def __init__(self):
            self.looks = 0

        def observe(self, frame, step):
            self.looks += 1
            spots = [Hotspot(id="back", bbox=BACK, kind="ui", label="back")]
            if self.looks == 1:
                spots.insert(0, Hotspot(id="lock", bbox=LOCK, label="metal lock plate"))
            return Observation(step=step, scene_id="lock", hotspots=spots, inventory=[key])

    class Skill:
        name = "test_skill"

        def propose(self, world, goal):
            if not world.objects_kept_since():                  # 1st look: the lock is on screen; wait for the 2nd
                return Proposal(actions=[Action(kind=ActionKind.WAIT)])
            return Proposal(actions=[Action(kind=ActionKind.USE_ITEM, item="key", target="lock")])

        def check_termination(self, world, feedback):
            return Termination.CONTINUE

    cfg = load_config(cfg_path("default"))
    cfg.run.fast_no_change = False
    parts = build(cfg)
    device = Device()
    parts.device, parts.perceiver = device, Perceiver()
    parts.router = SimpleNamespace(
        select=lambda *args: SimpleNamespace(skill=Skill(), reason="test", eligible=["test_skill"]),
    )
    Agent(cfg, parts).run()
    assert device.inputs[:2] == [(700, 1000), (1187, 405)]
    assert parts.world.object_color("lock") == (60, 40, 30)        # record_colors: measured on the screenshot


def test_config_switches_reach_memory_and_the_agent(cfg_path):
    cfg = load_config(cfg_path("default"))
    parts = build(cfg)
    Agent(cfg, parts)
    w = parts.world
    assert (w.keep_empty_look, w.drop_taken, w.kept_max_attempts) == (True, True, 10) and w.color_source is not None
    off = {"keep_empty_look": False, "drop_taken": False, "kept_max_attempts": 0, "record_colors": False}
    cfg = load_config(cfg_path("default"), {"memory": off})
    parts = build(cfg)
    Agent(cfg, parts)
    w = parts.world
    assert (w.keep_empty_look, w.drop_taken, w.kept_max_attempts) == (False, False, 0) and w.color_source is None
