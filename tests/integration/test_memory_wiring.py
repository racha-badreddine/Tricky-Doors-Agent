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
        scene_after="hall", changed=True, lost_items=["key"]))            # the key went into the lock
    w.start_episode()                                                 # door is locked again after a reset
    w.update(observation=screen((400, 200, 600, 400), inv=["key"]))
    assert next_planned_action(w) == Action(kind=ActionKind.USE_ITEM, item="key", target="door")
    snapshots = []
    real = WorldModel.to_planning_state
    monkeypatch.setattr(WorldModel, "to_planning_state", lambda self, **kw: snapshots.append(1) or real(self, **kw))
    next_planned_action(w)
    assert snapshots == [1]


def test_exploration_counts_a_tapped_place_as_tried_after_the_old_id_drifted():
    """Live case (15 Dec): perception re-uses the tapped object's id elsewhere for a frame, then shows
    the object under a new id and label. Box-history aliases miss it; the box at tap time does not."""
    from tricky_doors.exploration.scoring import explore_options, untried
    from tricky_doors.exploration.spatial import attempts_for

    def frame(step, spots):
        return Observation(step=step, scene_id="hall",
                           hotspots=[Hotspot(id=i, bbox=b, kind="container", label=lbl) for i, b, lbl in spots])

    chair, elsewhere, shelf = (100, 100, 200, 200), (600, 600, 700, 700), (400, 100, 500, 200)
    w = WorldModel()
    w.update(observation=frame(0, [("a", chair, "chair"), ("s", shelf, "shelf")]))
    tap = Feedback(step=1, action=Action(kind=ActionKind.TAP, target="a"), scene_before="hall",
                   scene_after="hall", changed=False)
    w.update(observation=frame(1, [("a", elsewhere, "chair"), ("s", shelf, "shelf")]), feedback=tap)
    w.update(observation=frame(2, [("b", (102, 101, 201, 203), "wooden stool"), ("s", shelf, "shelf")]))
    stool = next(h for h in w.hotspots() if h.id == "b")
    assert [a.target for a in attempts_for(w, "hall", stool)] == ["a"]
    assert [h.id for h in untried(w, "hall", explore_options())] == ["s"]
