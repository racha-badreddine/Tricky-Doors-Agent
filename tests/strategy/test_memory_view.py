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


def _tap(w, step, target, after="scene_9f8e7d_0001", changed=False, gained=()):
    w.update(feedback=Feedback(step=step, action=Action(kind=ActionKind.TAP, target=target),
                               scene_before="scene_9f8e7d_0001", scene_after=after, changed=changed,
                               gained_items=list(gained)))
    w.update(observation=Observation(step=step, scene_id=after, hotspots=ROOM))


def test_what_had_no_effect_is_spelled_out():
    w = _world()
    for step in (1, 2, 3):
        _tap(w, step, "hotspot_c3d4")                                   # window: nothing, three times
    _tap(w, 4, "hotspot_a1b2", changed=True, gained=["coin"])           # chest: an item
    _tap(w, 5, "hotspot_a1b2")                                          # chest: now empty
    _tap(w, 6, "hotspot_a1b2")
    assert memory_view.no_effect(w) == [("window", 3), ("chest", 2)]
    assert memory_view.actions_without_progress(w) == 2
    view = memory_view.render(w, GOAL)
    assert "Tapped here with no effect: window (3x), chest (2x)" in view
    assert "Actions in a row without a new room or item: 2" in view


def test_an_object_that_just_worked_is_not_listed():
    w = _world()
    _tap(w, 1, "hotspot_c3d4")
    _tap(w, 2, "hotspot_c3d4", changed=True, gained=["note"])
    assert memory_view.no_effect(w) == []
    assert memory_view.actions_without_progress(w) == 0
    assert "no effect" not in memory_view.render(w, GOAL)


def test_screen_in_words_and_screens_left_without_progress():
    w = _world()                                            # ROOM has a back control: a close-up
    assert "This screen: a close-up with chest, window" in memory_view.render(w, GOAL)
    for step, target in enumerate(["hotspot_a1b2", "hotspot_c3d4", "hotspot_e5f6", "hotspot_a1b2"], 1):
        _tap(w, step, target)                               # four taps, nothing happens
    w.update(feedback=Feedback(step=5, action=Action(kind=ActionKind.TAP, target="hotspot_back"),
                               scene_before="scene_9f8e7d_0001", scene_after="scene_9f8e7d_0002", changed=True))
    w.update(observation=Observation(step=5, scene_id="scene_9f8e7d_0002",
                                     hotspots=[Hotspot(id="hotspot_door", bbox=(10, 10, 300, 600), kind="door",
                                                       label="door")]))
    view = memory_view.render(w, GOAL)
    assert "This screen: a room with door" in view
    assert ("Screens left after taps without progress (nothing new there until an item is gained): "
            "a close-up with chest, window") in view
    assert "hotspot_" not in view


def test_a_puzzle_screen_without_solver_is_named():
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="scene_9f8e7d_0004", hotspots=[
        Hotspot(id="back", bbox=(2106, 946, 2226, 1064), kind="ui", label="back"),
        Hotspot(id="menu", bbox=(2106, 10, 2226, 120), kind="ui", label="menu"),
        Hotspot(id="hint", bbox=(1960, 10, 2080, 120), kind="ui", label="hint"),
        Hotspot(id="b", bbox=(600, 150, 1700, 850), label="large puzzle structure"),
    ]))
    assert "puzzle the agent has no solver for" in memory_view.render(w, GOAL)


def test_items_are_named_after_the_object_that_gave_them():
    """18 Dec B2 run: the LLM saw the broom as "item_0837a860835f4c9e9d5c9aceccf6b95d_0003"."""
    w = WorldModel()
    broom = Hotspot(id="hotspot_fa01", bbox=(2059, 361, 2213, 949), label="broomstick")
    w.update(observation=Observation(step=0, scene_id="scene_9f8e7d_0004", hotspots=[broom]))
    w.update(feedback=Feedback(step=1, action=Action(kind=ActionKind.TAP, target="hotspot_fa01"),
                               scene_before="scene_9f8e7d_0004", scene_after="scene_9f8e7d_0004", changed=True,
                               gained_items=["item_0837_0003"]),
             observation=Observation(step=1, scene_id="scene_9f8e7d_0004", hotspots=[],
                                     inventory=[InventoryItem(id="item_0837_0003", xy=(751, 993))]))
    assert memory_view.item_name(w, "item_0837_0003") == "broomstick"
    assert "inventory: broomstick" in memory_view.render(w, GOAL)
    assert memory_view.item_name(w, "item_unknown") == "an item"


def test_recent_actions_carry_the_game_reply_short_and_quoted():
    w = _world()
    tap = Action(kind=ActionKind.TAP, target="hotspot_a1b2")
    said = 'So many different "dishes".\nNothing useful here, it seems, at least not for now, maybe later on.'
    w.update(feedback=Feedback(step=1, action=tap, scene_before="scene_9f8e7d_0001", scene_after="scene_9f8e7d_0001",
                               changed=False, message=said))
    line = next(x for x in memory_view.render(w, GOAL).splitlines() if x.startswith("Recent actions"))
    assert "chest -> no change (game: \"So many different 'dishes'. Nothing useful here" in line
    assert line.endswith('...")') and "\n" not in line


def test_router_option_hides_replies_from_the_view():
    from tricky_doors.core.config import RouterCfg
    from tricky_doors.strategy.llm_client import MockLLM
    from tricky_doors.strategy.router import build_router

    w = _world()
    tap = Action(kind=ActionKind.TAP, target="hotspot_a1b2")
    w.update(feedback=Feedback(step=1, action=tap, scene_before="scene_9f8e7d_0001", scene_after="scene_9f8e7d_0001",
                               changed=False, message="So many different dishes."))
    with_replies = build_router(RouterCfg(kind="llm"), {}, MockLLM(), 1500).prompt(w, GOAL, [])
    without = build_router(RouterCfg(kind="llm", options={"replies": False}), {}, MockLLM(), 1500).prompt(w, GOAL, [])
    assert '(game: "So many different dishes.")' in with_replies and "(game:" not in without
