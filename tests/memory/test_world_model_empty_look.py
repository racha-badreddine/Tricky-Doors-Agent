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
