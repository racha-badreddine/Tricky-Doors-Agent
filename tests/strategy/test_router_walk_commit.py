"""A skill walking to the target it chose keeps the turn until it arrives (21 Dec run 012513, steps 86-106)."""

from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.skill import Event
from tricky_doors.core.config import RouterCfg
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.strategy.router import Selection, _Base


class _Skill:
    def __init__(self, name, eligible=True):
        self.name, self.eligible = name, eligible

    def can_run(self, world, goal):
        return self.eligible


class _PrefersExplore(_Base):
    def choose(self, world, goal, elig):
        return ("explore" if "explore" in elig else elig[0]), "llm"


def _router():
    skills = {name: _Skill(name) for name in ("investigate", "sweep", "explore")}
    skills["sweep"].eligible = False
    return _PrefersExplore(skills=skills, cfg=RouterCfg(skill_priority=["investigate", "sweep", "explore"]))


def test_a_committed_walk_keeps_its_skill_even_when_a_new_skill_became_eligible():
    r, w, goal = _router(), WorldModel(), Goal(kind=GoalKind.EXPLORE)
    r.current = "investigate"
    r.select(w, goal, None)                                      # remember the eligible set
    r.current, r.committed = "investigate", "investigate"
    r.skills["sweep"].eligible = True                            # the new screen makes the sweep eligible
    sel = r.select(w, goal, None)
    assert isinstance(sel, Selection) and sel.skill.name == "investigate" and sel.reason == "finishing its walk"
    assert r.committed is None                                   # used once: the agent sets it again per hop
    assert r.select(w, goal, None).skill.name == "investigate"   # sticky: nothing happened since


def test_stuck_or_new_info_ends_the_commitment():
    r, w, goal = _router(), WorldModel(), Goal(kind=GoalKind.EXPLORE)
    r.current, r.committed = "investigate", "investigate"
    r.select(w, goal, Event.STUCK)                                                # recovery decides
    assert r.committed is None
    r.current, r.committed = "investigate", "investigate"
    assert r.select(w, goal, Event.NEW_INFO).skill.name == "explore"            # the LLM decides again
