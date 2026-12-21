"""Investigate (Member 4): try an inventory item on the most promising target, walking there if needed.

The ranking is Member 3's ``exploration.candidates.candidate_pairs``: (item, target) pairs over every
discovered scene, scored by "looks locked", item/target affinity and distance. This skill acts on it:

* best pair in the current scene -> ``USE_ITEM`` (select the item, tap the target);
* best pair in another scene -> one ``TAP`` on the first hop of the known path there (the router
  re-plans after the move, so the next step is chosen with fresh information).

Options: those of ``candidates.DEFAULTS`` (``affinity``, ``affinity_bonus``, ``locked_bonus``,
``distance_penalty``, ``min_score``, ``infer_back`` ...), plus ``walk`` (default true; false = only
targets in the current scene, the earlier behaviour) and ``min_pair_score`` (old name of ``min_score``).

B2 arm "pick" (``llm_pick: true``, strategy/llm_pairs.py): the best ``llm_pick_k`` (5) reachable pairs become a
numbered menu and the LLM picks one; the pick is kept until it is tried (or no longer allowed / reachable), so a
walk is not re-asked at every hop. Without an answer the rules' best pair is used.
"""

from __future__ import annotations

from typing import Any

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Proposal, SkillContext, SolverSkill, Termination
from tricky_doors.core.registries import SKILLS
from tricky_doors.exploration.candidates import Candidate, candidate_options, candidate_pairs
from tricky_doors.exploration.navigation import first_hop
from tricky_doors.exploration.spatial import iou
from tricky_doors.memory.world_model import WorldModel


@SKILLS.register("investigate")
class InvestigateSkill(SolverSkill):
    name = "investigate"

    def __init__(self, ctx: SkillContext | None = None, **options: Any) -> None:
        super().__init__(ctx, **options)
        opts = dict(options)
        self.walk = bool(opts.pop("walk", True))
        self.llm_pick = bool(opts.pop("llm_pick", False))
        self.llm_pick_k = int(opts.pop("llm_pick_k", 5))
        self.llm_view_chars = int(opts.pop("llm_view_chars", 1500))
        self._pick: tuple[str, str, str, tuple[int, int, int, int] | None] | None = None  # item, scene, id, box
        self._events: list[dict[str, Any]] = []         # LLM questions since the last step log
        if "min_pair_score" in opts:                    # configs written before the candidate ranking
            opts.setdefault("min_score", opts.pop("min_pair_score"))
        self.opts = candidate_options(opts)

    def _reachable(self, world: WorldModel, limit: int = 10) -> list[tuple[Candidate, str | None]]:
        """Pairs we can act on now, best first, each with the hop toward it (None = it is here)."""
        here = world.scene_id or ""
        out = []
        for c in candidate_pairs(world, limit=limit, options=self.opts):
            if c.scene_id == here:
                out.append((c, None))
                continue
            if not self.walk:
                continue
            hop = first_hop(world, here, c.scene_id, infer_back=bool(self.opts["infer_back"]))
            if hop:
                out.append((c, hop))
        return out

    def _is_pick(self, world: WorldModel, c: Candidate) -> bool:
        """``c`` is the pair the LLM picked: same item and scene, and the same object (its id, or its place)."""
        if self._pick is None:
            return False
        item, scene, target, box = self._pick
        if c.item != item or c.scene_id != scene:
            return False
        if c.target_id == target:
            return True
        now = world.object_box(c.target_id, c.scene_id)
        return box is not None and now is not None and iou(box, now) >= 0.5

    def _best(self, world: WorldModel) -> tuple[Candidate, str | None] | None:
        """Best pair we can act on now, with the hop to take toward it (None = it is here).

        Arm "pick": the LLM's pick while it is still allowed and reachable (the rules' best otherwise)."""
        options = self._reachable(world)
        if not options:
            return None
        if self.llm_pick and self._pick is not None:
            kept = next((o for o in options if self._is_pick(world, o[0])), None)
            if kept is not None:
                return kept
            self._pick = None                           # tried, refused, gone or unreachable: ask again
        return options[0]

    def _ask(self, world: WorldModel, goal: Goal) -> None:
        """Arm "pick": let the LLM choose among the best reachable pairs (only when no pick is pending)."""
        from tricky_doors.strategy.llm_pairs import ask_pick  # noqa: PLC0415 (only for the pick arm)
        from tricky_doors.strategy.memory_view import log_game_message_prompt  # noqa: PLC0415

        if not self.llm_pick or self._pick is not None or self.ctx.llm is None:
            return
        menu = self._reachable(world)[:max(1, self.llm_pick_k)]
        if len(menu) < 2:
            return
        llm = self.ctx.llm
        calls_before = getattr(llm, "calls", None)
        index, why = ask_pick(llm, world, goal, [c for c, _ in menu], self.llm_view_chars)
        log_game_message_prompt(world, llm, calls_before, self.name)
        from tricky_doors.strategy.memory_view import item_name, object_name  # noqa: PLC0415

        self._events.append({"arm": "pick", "menu": [f"{item_name(world, c.item)} on "
                                                     f"{object_name(world, c.scene_id, c.target_id)}"
                                                     for c, _ in menu],
                             "picked": None if index is None else index + 1, "justification": why})
        if index is not None:
            c = menu[index][0]
            self._pick = (c.item, c.scene_id, c.target_id, world.object_box(c.target_id, c.scene_id))

    def pop_llm_events(self) -> list[dict[str, Any]]:
        """The LLM questions this skill asked since the last call (the agent logs them with the step)."""
        out, self._events = self._events, []
        return out

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        return bool(world.inventory) and self._best(world) is not None

    def explain(self, world: WorldModel, goal: Goal) -> str:
        best = self._best(world)
        if best is None:
            return ""
        c, _ = best
        where = "here" if c.distance == 0 else f"in {c.scene_id} ({c.distance} room(s) away)"
        from tricky_doors.strategy.memory_view import item_name, object_name  # noqa: PLC0415 (no import cycle)

        target = object_name(world, c.scene_id, c.target_id)
        return f"best: {item_name(world, c.item)} on {target} {where} (score {c.score:.2f}: {c.reason})"

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        if self.llm_pick:
            self._best(world)                           # drops a pick that is no longer possible
            self._ask(world, goal)
        best = self._best(world)
        if best is None:                                # the router checked can_run; stay safe anyway
            return Proposal(actions=[Action(kind=ActionKind.WAIT)], rationale="no candidate pair")
        c, hop = best
        tag = " (LLM pick)" if self.llm_pick and self._is_pick(world, c) else ""
        if hop is None:
            return Proposal(
                actions=[Action(kind=ActionKind.USE_ITEM, item=c.item, target=c.target_id)],
                rationale=f"try {c.item} on {c.target_id} ({c.reason}){tag}",
                expected="scene change or state change",
            )
        return Proposal(
            actions=[Action(kind=ActionKind.TAP, target=hop)],
            rationale=f"walk to {c.scene_id} via '{hop}' to try {c.item} on {c.target_id} ({c.reason}){tag}",
            expected=f"scene change toward {c.scene_id}",
        )

    def check_termination(self, world: WorldModel, feedback: Feedback) -> Termination:
        if feedback.action.kind == ActionKind.USE_ITEM:
            self._pick = None                           # tried: the next investigate turn asks again
            return Termination.DONE if feedback.changed else Termination.FAILED
        if feedback.scene_after != feedback.scene_before:
            return Termination.CONTINUE                 # one hop done; the router re-plans on NEW_INFO
        return Termination.FAILED
