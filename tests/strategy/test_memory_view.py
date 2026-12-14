from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.facts import Fact, FactStatus, Source
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.strategy import memory_view

GOAL = Goal(kind=GoalKind.EXPLORE, reason="frontier")
ROOM = [
    Hotspot(id="hotspot_a1b2", bbox=(1689, 525, 2150, 887), kind="container", label="chest"),
    Hotspot(id="hotspot_c3d4", bbox=(561, 74, 727, 355), label="window"),
    Hotspot(id="hotspot_e5f6", bbox=(900, 300, 1000, 400)),                      # no label
    Hotspot(id="hotspot_menu", bbox=(163, 939, 305, 1070), kind="ui", label="menu"),
    Hotspot(id="hotspot_hint", bbox=(1848, 939, 1989, 1070), kind="ui", label="hint"),
    Hotspot(id="hotspot_back", bbox=(2098, 939, 2235, 1070), kind="ui", label="back"),
    Hotspot(id="hotspot_badge", bbox=(1987, 967, 2087, 1045), label="small light switch"),   # HUD by position
]


def _world():
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="scene_9f8e7d_0001", hotspots=ROOM,
                                     inventory=[InventoryItem(id="key", xy=(50, 1000))]))
    return w


def test_untried_objects_by_label_without_hud_or_hash_ids():
    view = memory_view.render(_world(), GOAL)
    line = next(x for x in view.splitlines() if x.startswith("Untried here"))
    assert "chest" in line and "window" in line and "unnamed unknown" in line and "back" in line
    for hidden in ("menu", "hint", "small light switch"):
        assert hidden not in line, hidden
    assert "hotspot_" not in view


def test_actions_facts_and_surprises_are_in_words():
    w = _world()
    tap = Action(kind=ActionKind.TAP, target="hotspot_a1b2")
    w.update(feedback=Feedback(step=1, action=tap, scene_before="scene_9f8e7d_0001", scene_after="scene_9f8e7d_0002",
                               changed=True))
    w.update(facts=[Fact(subject="scene_9f8e7d_0001/hotspot_c3d4", predicate="opens_with", value="key",
                         status=FactStatus.KNOWN_TRUE, confidence=1.0, source=Source.ACTION_RESULT, step=1)])
    w.update(observation=Observation(step=1, scene_id="scene_9f8e7d_0002", hotspots=ROOM[:2]))
    view = memory_view.render(w, GOAL)
    assert "Recent actions: chest (in another room) -> moved to another room" in view
    assert "Known: window (in another room) opens with key [known_true]" in view
    assert "hotspot_" not in view


def test_tried_objects_drop_out_and_view_stays_bounded():
    w = _world()
    w.update(feedback=Feedback(step=1, action=Action(kind=ActionKind.TAP, target="hotspot_c3d4"),
                               scene_before="scene_9f8e7d_0001", scene_after="scene_9f8e7d_0001", changed=False))
    w.update(observation=Observation(step=1, scene_id="scene_9f8e7d_0001", hotspots=ROOM))
    line = next(x for x in memory_view.render(w, GOAL).splitlines() if x.startswith("Untried here"))
    assert "window" not in line and "chest" in line
    assert len(memory_view.render(w, GOAL, max_chars=80)) <= 80
