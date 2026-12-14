"""Memory APIs used by execution: the executor taps object_box(), the planner reads to_planning_state()."""

from PIL import Image

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.core.config import load_config
from tricky_doors.execution.executor import Executor
from tricky_doors.execution.planning.dependency_planner import next_planned_action
from tricky_doors.memory.world_model import WorldModel


class Phone:
    def __init__(self):
        self.taps = []

    def screenshot(self):
        return Image.new("RGB", (2400, 1080))

    def tap(self, x, y):
        self.taps.append((x, y))


def screen(box, step=0, inv=()):
    return Observation(step=step, scene_id="hall", hotspots=[Hotspot(id="door", bbox=box)],
                       inventory=[InventoryItem(id=i, xy=(50, 1000)) for i in inv])


def test_executor_taps_the_given_box_and_falls_back_to_the_observed_one():
    phone = Phone()
    ex = Executor(phone)
    obs = screen((406, 204, 606, 404))                                # this frame's (jittered) box
    ex.run(Action(kind=ActionKind.TAP, target="door"), obs, target_box=(400, 200, 600, 400))
    ex.run(Action(kind=ActionKind.TAP, target="door"), obs, target_box=(3000, 200, 3100, 400))   # off screen
    ex.run(Action(kind=ActionKind.TAP, target="door"), obs)
    ex.run(Action(kind=ActionKind.USE_ITEM, item="key", target="door"), screen((406, 204, 606, 404), inv=["key"]),
           target_box=(400, 200, 600, 400))
    assert phone.taps == [(500, 300), (506, 304), (506, 304), (50, 1000), (500, 300)]


def test_object_box_prefers_the_verified_box_for_the_next_tap():
    w = WorldModel()
    w.update(observation=screen((400, 200, 600, 400)))
    w.update(observation=screen((400, 200, 600, 400), 1), feedback=Feedback(
        step=1, action=Action(kind=ActionKind.TAP, target="door"), scene_before="hall", scene_after="hall",
        changed=True))
    w.update(observation=screen((406, 204, 606, 404), 2))             # perception jitter
    phone = Phone()
    Executor(phone).run(Action(kind=ActionKind.TAP, target="door"), screen((406, 204, 606, 404), 2),
                        target_box=w.object_box("door"))
    assert phone.taps == [(500, 300)]


def test_agent_passes_object_box_to_the_executor(cfg_path, monkeypatch):
    cfg = load_config(cfg_path("default"))
    parts = build(cfg)
    calls = []
    real = Executor.run

    def spy(self, action, obs, **kw):
        calls.append((action.target, kw.get("target_box")))
        return real(self, action, obs, **kw)

    monkeypatch.setattr(Executor, "run", spy)
    assert Agent(cfg, parts).run().solved
    boxes = {(t, b) for t, b in calls if t}
    assert boxes and all(b is not None for _, b in boxes)             # every hotspot tap got memory's box
    assert ("to_study", (500, 300, 700, 700)) in boxes


def test_planner_plans_from_the_planning_snapshot(monkeypatch):
    w = WorldModel()
    w.update(observation=screen((400, 200, 600, 400), inv=["key"]))
    w.update(observation=screen((400, 200, 600, 400), 1), feedback=Feedback(
        step=1, action=Action(kind=ActionKind.USE_ITEM, item="key", target="door"), scene_before="hall",
        scene_after="hall", changed=True))
    w.start_episode()                                                 # door is locked again after a reset
    w.update(observation=screen((400, 200, 600, 400), inv=["key"]))
    assert next_planned_action(w) == Action(kind=ActionKind.USE_ITEM, item="key", target="door")
    snapshots = []
    real = WorldModel.to_planning_state
    monkeypatch.setattr(WorldModel, "to_planning_state", lambda self, **kw: snapshots.append(1) or real(self, **kw))
    next_planned_action(w)
    assert snapshots == [1]
