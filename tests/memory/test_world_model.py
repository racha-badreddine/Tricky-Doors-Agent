from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.facts import Fact, FactStatus, Source
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.memory.world_model import WorldModel


def obs(scene="hall", inv=(), step=0, hotspots=("door", "box")):
    return Observation(
        step=step, scene_id=scene,
        hotspots=[Hotspot(id=h, bbox=(0, 0, 10, 10)) for h in hotspots],
        inventory=[InventoryItem(id=i, xy=(5, 5)) for i in inv],
    )


def fb(step, target, before="hall", after="hall", changed=False, item=None, gained=()):
    kind = ActionKind.USE_ITEM if item else ActionKind.TAP
    return Feedback(
        step=step, action=Action(kind=kind, target=target, item=item), scene_before=before,
        scene_after=after, changed=changed, gained_items=list(gained),
    )


def test_untried_and_transitions():
    w = WorldModel()
    w.update(observation=obs())
    assert {h.id for h in w.untried_hotspots()} == {"door", "box"}
    w.update(observation=obs("study"), feedback=fb(1, "door", after="study", changed=True))
    assert w.transition("hall", "door") == "study"
    assert "study" in w.scene_graph()["hall"]
    assert {h.id for h in w.untried_hotspots("hall")} == {"box"}


def test_failed_pair_retry_only_when_context_changes():
    w = WorldModel()
    w.update(observation=obs(inv=["key"]))
    h = w.hotspots()[0]
    assert w.pair_retry_allowed("key", h)
    w.update(feedback=fb(1, "door", item="key", changed=False))
    assert not w.pair_retry_allowed("key", h)                       # same context -> no retry
    w.update(observation=obs(inv=["key", "lamp"], step=2))
    assert w.pair_retry_allowed("key", w.hotspots()[0])             # inventory changed -> retry ok


def test_successful_use_creates_verified_fact():
    w = WorldModel()
    w.update(observation=obs(inv=["key"]))
    w.update(feedback=fb(1, "door", item="key", after="exit", changed=True))
    f = w.fact("hall/door", "opens_with")
    assert f and f.value == "key" and f.status == FactStatus.KNOWN_TRUE and f.source == Source.ACTION_RESULT


def test_trust_order_blocks_llm_from_overwriting_verified_fact():
    w = WorldModel()
    verified = Fact(subject="a", predicate="p", value="1", status=FactStatus.KNOWN_TRUE, source=Source.ACTION_RESULT)
    guess = Fact(subject="a", predicate="p", value="2", status=FactStatus.HYPOTHESIS, source=Source.LLM, step=9)
    w.update(facts=[verified])
    w.update(facts=[guess])
    assert w.fact("a", "p").value == "1"
    better = Fact(subject="a", predicate="p", value="3", status=FactStatus.KNOWN_TRUE, source=Source.ACTION_RESULT, step=10)
    w.update(facts=[better])
    assert w.fact("a", "p").value == "3"


def test_persistence_roundtrip(tmp_path):
    w = WorldModel()
    w.update(observation=obs(inv=["key"]))
    w.update(feedback=fb(1, "door", item="key", after="exit", changed=True))
    p = tmp_path / "mem.json"
    w.save(p)
    w2 = WorldModel.load(p)
    assert w2.state == w.state


def test_a_use_the_game_called_failed_opens_nothing():
    """20 Dec emulator run: "Some other item is needed." was saved as opens_with, closing that target to every
    other item."""
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="room", hotspots=[Hotspot(id="plank", bbox=(0, 0, 50, 50))],
                                     inventory=[InventoryItem(id="rag", xy=(751, 993))]))
    use = Action(kind=ActionKind.USE_ITEM, target="plank", item="rag")
    w.update(feedback=Feedback(step=1, action=use, scene_before="room", scene_after="room", changed=True,
                               message="Some other item is needed."))
    assert w.fact("room/plank", "opens_with") is None
    w.update(feedback=Feedback(step=2, action=use, scene_before="room", scene_after="room", changed=True,
                               message="The plank comes loose."))
    assert w.fact("room/plank", "opens_with").value == "rag"
