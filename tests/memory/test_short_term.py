"""Short-term memory: last N update() events."""

import pytest
from memory_helpers import fb, obs

from tricky_doors.contracts.facts import Fact, FactStatus, Source
from tricky_doors.contracts.goals import Goal, GoalChange, GoalKind
from tricky_doors.memory.short_term import MemoryEvent, ShortTermMemory
from tricky_doors.memory.world_model import WorldModel


def test_buffer_keeps_last_n_oldest_first():
    st = ShortTermMemory(3)
    for i in range(5):
        st.add(MemoryEvent(step=i, kind="observation", scene="hall"))
    assert [e.step for e in st.recent()] == [2, 3, 4]
    assert [e.step for e in st.recent(2)] == [3, 4]
    assert st.recent(0) == [] and len(st.recent(99)) == 3 and st.size == 3


def test_size_must_be_positive():
    with pytest.raises(ValueError):
        ShortTermMemory(0)


def test_update_records_every_event_type():
    w = WorldModel()
    w.update(observation=obs(inv=["key"]))
    w.update(observation=obs("exit", step=1), feedback=fb(1, "door", item="key", after="exit", changed=True))
    w.update(facts=[Fact(subject="a", predicate="p", value="1", source=Source.LLM, step=1)])
    w.update(goal_change=GoalChange(add=[Goal(kind=GoalKind.ESCAPE)], drop_targets=["hall/box"]))
    ev = w.recent()
    assert [e.kind for e in ev] == ["observation", "feedback", "observation", "fact", "goal_change"]
    fb_ev = ev[1]
    assert (fb_ev.step, fb_ev.scene, fb_ev.action, fb_ev.result) == (1, "hall", "use(key -> door)", "moved:exit")
    assert ev[2].scene == "exit" and ev[2].result == "2 hotspots"
    assert ev[3].result == "a p: accepted"
    assert ev[4].result == "add=[escape:-] drop=[hall/box]"


def test_contradiction_follows_the_event_that_caused_it():
    w = WorldModel()
    known = Fact(subject="hall/door", predicate="opens_with", value="key", status=FactStatus.KNOWN_TRUE,
                 source=Source.ACTION_RESULT)
    w.update(facts=[known], observation=obs(inv=["key"]))
    w.update(observation=obs(inv=["key"], step=1), feedback=fb(1, "door", item="key"))
    kinds = [e.kind for e in w.recent(3)]
    assert kinds == ["feedback", "contradiction", "observation"]
    assert w.recent(3)[1].result.startswith("unlock_failed hall/door")


def test_size_comes_from_constructor_and_episode_reset_clears_it(tmp_path):
    w = WorldModel(short_term_size=2)
    for i in range(4):
        w.update(observation=obs(step=i))
    assert [e.step for e in w.recent()] == [2, 3]
    w.start_episode()
    assert w.recent() == []
    w.update(observation=obs(step=7))
    w.save(tmp_path / "m.json")
    assert WorldModel.load(tmp_path / "m.json", short_term_size=5).recent() == []   # never persisted
    assert WorldModel.load(tmp_path / "m.json", short_term_size=5).short_term.size == 5


def test_short_term_does_not_change_world_state():
    a, b = WorldModel(short_term_size=1), WorldModel(short_term_size=50)
    for w in (a, b):
        w.update(observation=obs(inv=["key"]))
        w.update(observation=obs(step=1), feedback=fb(1, "door", item="key"))
    assert a.state == b.state
