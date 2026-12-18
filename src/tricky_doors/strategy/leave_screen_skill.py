"""leave_screen (Member 4): a hard limit per screen. After ``cap`` actions here with no new screen and no
new item, tap back, whatever else still looks untried.

Why: on the 16 Dec phone run the agent spent 52 actions (~26 min) on a puzzle board it could not use
("It is currently inactive") and 30 on a table close-up with nothing left to find. Perception gave a new,
duplicated object list on every look (10x "small light switch"), so something always looked untried:
exploration's leave rule waits for untried objects and never fired, and the STUCK recovery ran explore
again. This skill counts every action of the current visit, sweep taps and coordinate taps included, and
ignores what is "untried".

* Eligible when a back control is on screen and the current visit has ``cap`` actions or more since we
  entered the screen or last made progress (a new screen or an item).
* Proposes a tap on the back control. If that tap did not move us, the next try sends the Android back key;
  after that the skill stays off on this screen until the agent makes progress somewhere.
* Rooms usually have no back control, so the agent is never pushed out of a room overview.

Put it before ``sweep`` and ``explore`` in ``router.skill_priority``; it is also a good ``stuck_skill``.
Options: ``cap`` (default 24: room for a few object taps and a sweep of ~16 taps).
"""

from __future__ import annotations

from typing import Any

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Proposal, SkillContext, SolverSkill, Termination
from tricky_doors.core.registries import SKILLS
from tricky_doors.exploration.hud import is_back
from tricky_doors.memory.world_model import WorldModel

PROGRESS = ("moved:", "gained:")


def _progress(attempts, i: int) -> bool:
    """Real progress: an item gained, or the first move ever to a screen. Going back and forth between
    known screens is not (18 Dec: viewing a note on the table and closing it reset the count every time,
    so the agent never left the table)."""
    a = attempts[i]
    if a.outcome.startswith("gained:"):
        return True
    if a.outcome.startswith("moved:"):
        return not any(b.outcome == a.outcome for b in attempts[:i])
    return False


def visit_actions(world: WorldModel) -> int:
    """Actions on this screen since the last real progress (``_progress``), counting all its visits
    since then; actions on other screens in between are skipped."""
    here = world.scene_id
    attempts = world.state.attempts
    n = 0
    for i in range(len(attempts) - 1, -1, -1):
        if _progress(attempts, i):
            break
        n += attempts[i].scene_id == here
    return n


@SKILLS.register("leave_screen")
class LeaveScreenSkill(SolverSkill):
    name = "leave_screen"
    description = "leave this screen with the back control: many actions here brought no new screen or item"

    def __init__(self, ctx: SkillContext | None = None, **options: Any) -> None:
        super().__init__(ctx, **options)
        self.cap = int(options.get("cap", 24))
        self._failed: dict[str, int] = {}             # scene -> failed leave tries in the current visit
        self._visit: dict[str, int] = {}              # scene -> attempt count when those tries were made

    def _tries(self, world: WorldModel) -> int:
        here = world.scene_id or ""
        if here in self._failed and visit_actions(world) < self._visit.get(here, 0):
            self._failed.pop(here, None)              # a new visit (we made progress since): try again
        return self._failed.get(here, 0)

    def _back(self, world: WorldModel):
        return next((h for h in world.hotspots() if is_back(h)), None)

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        if not world.scene_id or self._back(world) is None or self.cap <= 0:
            return False
        return visit_actions(world) >= self.cap and self._tries(world) < 2

    def estimate_cost(self, world: WorldModel, goal: Goal) -> float:
        return 1.0

    def explain(self, world: WorldModel, goal: Goal) -> str:
        return f"{visit_actions(world)} actions on this screen without a new screen or item (limit {self.cap})"

    def status(self, world: WorldModel) -> str | None:
        """Note for the LLM router (B2): how close this screen is to the limit."""
        n = visit_actions(world)
        if not world.scene_id or n < max(1, self.cap // 2):
            return None
        return f"{n} actions on this screen without a new screen or item (leave_screen leaves at {self.cap})"

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        n = visit_actions(world)
        back = self._back(world)
        if self._tries(world) == 0 and back is not None:
            return Proposal(actions=[Action(kind=ActionKind.TAP, target=back.id)],
                            rationale=f"{n} actions here without progress: leaving via '{back.id}'",
                            expected="the previous screen")
        return Proposal(actions=[Action(kind=ActionKind.BACK)],
                        rationale=f"{n} actions here without progress; the back control did not work: back key",
                        expected="the previous screen")

    def check_termination(self, world: WorldModel, feedback: Feedback) -> Termination:
        if feedback.scene_after != feedback.scene_before:
            self._failed.pop(feedback.scene_before, None)
            return Termination.DONE
        self._failed[feedback.scene_before] = self._failed.get(feedback.scene_before, 0) + 1
        self._visit[feedback.scene_before] = visit_actions(world)
        return Termination.FAILED
