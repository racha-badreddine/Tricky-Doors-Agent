from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import GoalKind
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.strategy.classify import Situation, classify
from tricky_doors.strategy.goal_manager import GoalManager

HUD = [
    Hotspot(id="hotspot_menu", bbox=(163, 939, 305, 1070), kind="ui", label="menu"),
    Hotspot(id="hotspot_hint", bbox=(1848, 939, 1989, 1070), kind="ui", label="hint"),
    Hotspot(id="hotspot_back", bbox=(2098, 939, 2235, 1070), kind="ui", label="back"),
]
DOOR = Hotspot(id="hotspot_door", bbox=(700, 200, 1000, 800), kind="door", label="exit door")
SHELF = Hotspot(id="hotspot_shelf", bbox=(100, 200, 400, 600), label="shelf")


def _world(hotspots, inventory=(), scene="room"):
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id=scene, hotspots=list(hotspots),
                                     inventory=[InventoryItem(id=i, xy=(50, 1000)) for i in inventory]))
    return w


def _tap(w, hid, scene="room", after="room", changed=False, step=1):
    w.update(feedback=Feedback(step=step, action=Action(kind=ActionKind.TAP, target=hid), scene_before=scene,
                               scene_after=after, changed=changed))


def test_hud_buttons_are_not_untried_objects():
    w = _world([*HUD, SHELF])
    assert classify(w) == Situation.FRONTIER
    _tap(w, "hotspot_shelf")
    _tap(w, "hotspot_back", step=2)                        # back is exploration's to tap; menu/hint never are
    assert classify(w) == Situation.NOTHING_NEW            # before: always "frontier", menu and hint looked untried


def test_holding_an_item_with_only_hud_around_is_not_an_open_goal():
    w = _world([*HUD], inventory=["key"])
    assert classify(w) != Situation.ITEM_IN_HAND           # before: any item + any hotspot counted
    assert GoalManager().current(w).kind == GoalKind.EXPLORE


def test_open_goal_names_the_best_pair_in_words():
    w = _world([*HUD, DOOR], inventory=["key"])
    _tap(w, "hotspot_door")                                # nothing happened: looks locked
    goal = GoalManager().current(w)
    assert goal.kind == GoalKind.OPEN and goal.target == "key on exit door"


def test_untried_objects_in_another_room():
    w = _world([*HUD, SHELF], scene="hall")
    _tap(w, "hotspot_back", scene="hall", after="room", changed=True)
    w.update(observation=Observation(step=1, scene_id="room", hotspots=[*HUD]))
    _tap(w, "hotspot_back", scene="room", after="hall", changed=True, step=2)
    w.update(observation=Observation(step=2, scene_id="room", hotspots=[*HUD]))
    goal = GoalManager().current(w)
    assert classify(w) == Situation.FRONTIER_ELSEWHERE and goal.reason == "untried objects in another room"


def test_puzzle_goal_unchanged():
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="p", hotspots=[SHELF], puzzle_kind="queens"))
    assert GoalManager().current(w).kind == GoalKind.SOLVE
