"""Shared world model (Member 2).

Single-writer rule: ``update()`` is the ONLY method that mutates state. Everyone else
sends Observation / Feedback / GoalChange to it and reads through the query methods.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from tricky_doors.contracts.actions import ActionKind
from tricky_doors.contracts.facts import Fact, FactStatus, Source
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import GoalChange
from tricky_doors.contracts.observation import Hotspot, Observation

from . import ids, rules
from .persistence import load_state, save_state
from .short_term import DEFAULT_SIZE, MemoryEvent, ShortTermMemory
from .tables import (
    BOX_HISTORY,
    Attempt,
    Box,
    BoxHistory,
    Clue,
    Contradiction,
    PlanFact,
    PlanningState,
    PuzzleOutcome,
    SceneRecord,
    WorldState,
)

if TYPE_CHECKING:
    from .long_term import LongTermMemory

MAX_CONTRADICTIONS = 50      # history kept in WorldState; older ones are dropped
# Board moves: how solve_puzzle acts (raw-xy taps, see execution/solve_skill.py). Hotspot taps carry a target.
_BOARD_MOVES = (ActionKind.TAP, ActionKind.SWIPE, ActionKind.WAIT)


class WorldModel:
    def __init__(
        self,
        state: WorldState | None = None,
        *,
        short_term_size: int = DEFAULT_SIZE,
        long_term: LongTermMemory | None = None,
    ) -> None:
        self.state = state or WorldState()
        self.pending_goal_changes: list[GoalChange] = []
        self._fresh: list[Contradiction] = []        # found by the latest update() call
        self._logged = 0                              # how many of _fresh are in short-term memory
        self.short_term = ShortTermMemory(short_term_size)   # last N update() events, never persisted
        # Level-independent knowledge, loaded before the episode. Read-only here: only
        # LongTermMemory.consolidate(world), called after the episode, writes it. None = disabled.
        self.long_term = long_term

    # ------------------------------------------------------------------ writes
    def update(
        self,
        observation: Observation | None = None,
        feedback: Feedback | None = None,
        goal_change: GoalChange | None = None,
        facts: list[Fact] | None = None,
    ) -> None:
        """Apply one step of evidence.

        Feedback is applied *before* the observation taken after the action, so the attempt's
        context and the verified box describe the screen the action was actually taken on.
        """
        self._fresh, self._logged = [], 0
        if feedback is not None:
            outcome = self._apply_feedback(feedback)
            self._remember("feedback", feedback.step, feedback.scene_before, feedback.action.describe(),
                           outcome or f"error: {feedback.error}")
        if observation is not None:
            self._apply_observation(observation)
            seen = f"{len(observation.hotspots)} hotspots"
            if observation.puzzle_kind:
                seen += f", puzzle {observation.puzzle_kind}"
            self._remember("observation", observation.step, observation.scene_id, None, seen)
        for f in facts or []:
            accepted = self._add_fact(f)
            self._remember("fact", f.step, self.state.scene_id, None,
                           f"{f.subject} {f.predicate}: {'accepted' if accepted else 'kept existing'}")
        if goal_change is not None:
            self.pending_goal_changes.append(goal_change)
            added = ",".join(f"{g.kind.value}:{g.target or '-'}" for g in goal_change.add)
            self._remember("goal_change", self.state.step, self.state.scene_id, None,
                           f"add=[{added}] drop=[{','.join(goal_change.drop_targets)}]")

    def _remember(self, kind: str, step: int, scene: str | None, action: str | None, result: str) -> None:
        """Short-term log of one update() event, followed by any contradiction it caused."""
        self.short_term.add(MemoryEvent(step=step, kind=kind, scene=scene, action=action, result=result))
        for c in self._fresh[self._logged:]:
            self.short_term.add(MemoryEvent(step=c.step, kind="contradiction", scene=self.state.scene_id,
                                            result=f"{c.kind} {c.subject}: {c.expected} -> {c.observed}"))
        self._logged = len(self._fresh)

    def _apply_observation(self, obs: Observation) -> None:
        s = self.state
        prev_scene, prev_kind = s.scene_id, s.puzzle_kind
        if prev_kind and prev_scene and (obs.puzzle_kind != prev_kind or obs.scene_id != prev_scene):
            # Closed while we stay in its scene = solved. Left after board moves = the solver failed.
            # Left without any board move = neutral (just looked at it): no outcome.
            solved = obs.scene_id == prev_scene and obs.puzzle_kind is None
            if solved or s.puzzle_moves:
                s.puzzle_outcomes.append(PuzzleOutcome(
                    step=obs.step, scene_id=prev_scene, kind=prev_kind, solved=solved, moves=s.puzzle_moves))
            if solved:
                s.solved_puzzles.append(f"{prev_scene}/{prev_kind}")
            s.puzzle_moves = 0
        s.step = obs.step
        s.scene_id = obs.scene_id
        rec = s.scenes.get(obs.scene_id)
        if rec is None:
            rec = s.scenes[obs.scene_id] = SceneRecord(id=obs.scene_id, first_step=obs.step)
        rec.visits += 1
        rec.hotspots = {h.id: h for h in obs.hotspots}
        rec.puzzle_kind = obs.puzzle_kind
        rec.puzzle_board = bool(obs.puzzle_kind and obs.puzzle_state and "cell_xy" in obs.puzzle_state)
        for h in obs.hotspots:
            hist = rec.boxes.setdefault(h.id, BoxHistory())
            if not hist.recent or hist.recent[-1] != h.bbox:
                hist.recent = [*hist.recent, h.bbox][-BOX_HISTORY:]
        s.inventory = [i.id for i in obs.inventory]
        s.puzzle_kind = obs.puzzle_kind
        s.puzzle_state = obs.puzzle_state
        for text in obs.texts:
            if not any(c.text == text and c.scene_id == obs.scene_id for c in s.clues):
                s.clues.append(Clue(step=obs.step, scene_id=obs.scene_id, text=text))

    def _apply_feedback(self, fb: Feedback) -> str | None:
        """Record the attempt and what it proved; returns its outcome (None for executor errors)."""
        if fb.error:            # executor/ADB failure: says nothing about the game, must not block retries
            return None
        s = self.state
        target = fb.action.target or "-"
        key = ids.target_key(fb.scene_before, target)
        if s.puzzle_kind and fb.scene_before == s.scene_id and not fb.action.target and fb.action.kind in _BOARD_MOVES:
            s.puzzle_moves += 1                      # state is still the pre-action one (feedback goes first)
        if fb.scene_after != fb.scene_before:
            outcome = f"moved:{fb.scene_after}"
            known = s.transitions.get(key)
            if fb.action.target and known is not None and known != fb.scene_after:
                self._contradict(fb.step, "transition_changed", key, known, fb.scene_after, f"step {fb.step}")
            s.transitions[key] = fb.scene_after
        elif fb.gained_items:
            outcome = f"gained:{fb.gained_items[0]}"
        elif fb.changed:
            outcome = "changed"
        else:
            outcome = "no_change"
        # Works whether the post-action observation was applied already or not.
        inv_before = sorted((set(s.inventory) - set(fb.gained_items)) | set(fb.lost_items))
        rec = s.scenes.get(fb.scene_before)
        hs = rec.hotspots.get(target) if rec else None
        s.attempts.append(
            Attempt(
                step=fb.step,
                scene_id=fb.scene_before,
                target=target,
                item=fb.action.item,
                outcome=outcome,
                context=ids.context_sig(inv_before, hs.state if hs else None),
            )
        )
        if fb.action.target and fb.changed and rec and (hist := rec.boxes.get(target)) and hist.recent:
            hist.verified, hist.verified_step = hist.recent[-1], fb.step

        if fb.action.item and fb.action.target and not fb.changed and key not in s.opened:
            self._check_failed_unlock(key, fb.action.item, fb.step)

        # Verified action results are the strongest evidence we have.
        if fb.action.item and fb.changed:
            s.opened.append(key)
            self._add_fact(
                Fact(
                    subject=key,
                    predicate="opens_with",
                    value=fb.action.item,
                    status=FactStatus.KNOWN_TRUE,
                    confidence=1.0,
                    source=Source.ACTION_RESULT,
                    evidence=f"step {fb.step}: {outcome}",
                    step=fb.step,
                )
            )

        if fb.gained_items and not fb.action.item:
            self._add_fact(
                Fact(
                    subject=key,
                    predicate="gives",
                    value=fb.gained_items[0],
                    status=FactStatus.KNOWN_TRUE,
                    confidence=1.0,
                    source=Source.ACTION_RESULT,
                    evidence=f"step {fb.step}: gained {fb.gained_items[0]}",
                    step=fb.step,
                )
            )
        return outcome

    def _check_failed_unlock(self, key: str, item: str, step: int) -> None:
        """A known unlock did nothing: report it and demote the fact so planners stop relying on it.

        The demoted fact keeps its ACTION_RESULT source, so a guess (LLM/VLM) still cannot overwrite
        it, and the next successful use promotes it back to KNOWN_TRUE.
        """
        known = self.state.facts.get(f"{key}|opens_with")
        if known is None or known.status != FactStatus.KNOWN_TRUE or known.value != item:
            return
        self._contradict(step, "unlock_failed", key, f"opens_with {item}", "no_change", f"step {step}: used {item}")
        self.state.facts[f"{key}|opens_with"] = known.model_copy(
            update={
                "status": FactStatus.HYPOTHESIS,
                "confidence": known.confidence / 2,
                "evidence": f"{known.evidence}; contradicted at step {step}".lstrip("; "),
            }
        )

    def _add_fact(self, fact: Fact) -> bool:
        key = "|".join(fact.key)
        old = self.state.facts.get(key)
        if old is not None and rules.conflicts(fact, old):
            self._contradict(
                fact.step,
                "fact_conflict",
                fact.subject,
                f"{fact.predicate}={old.value} ({old.status.value}, {old.source.name})",
                f"{fact.predicate}={fact.value} ({fact.status.value}, {fact.source.name})",
                fact.evidence,
            )
        if old is None or rules.outranks(fact, old):
            self.state.facts[key] = fact
            return True
        return False

    def _contradict(self, step: int, kind: str, subject: str, expected: str, observed: str, evidence: str = "") -> None:
        c = Contradiction(
            step=step, kind=kind, subject=subject, expected=expected, observed=observed, evidence=evidence
        )
        self._fresh.append(c)
        s = self.state
        s.contradictions = [*s.contradictions, c][-MAX_CONTRADICTIONS:]

    def start_episode(self) -> None:
        """The game was reset: keep knowledge (facts, map, clues, boxes), drop per-episode state."""
        s = self.state
        s.attempts, s.opened, s.inventory = [], [], []
        s.solved_puzzles, s.puzzle_outcomes, s.puzzle_moves = [], [], 0
        s.step, s.puzzle_kind, s.puzzle_state, s.scene_id = 0, None, None, None
        for rec in s.scenes.values():
            rec.visits = 0
        self._fresh, self._logged = [], 0
        self.short_term.clear()

    # ----------------------------------------------------------------- queries
    @property
    def step(self) -> int:
        return self.state.step

    @property
    def scene_id(self) -> str | None:
        return self.state.scene_id

    @property
    def inventory(self) -> list[str]:
        return list(self.state.inventory)

    @property
    def puzzle_kind(self) -> str | None:
        return self.state.puzzle_kind

    def hotspots(self, scene_id: str | None = None) -> list[Hotspot]:
        rec = self.state.scenes.get(scene_id or self.state.scene_id or "")
        return list(rec.hotspots.values()) if rec else []

    def attempts_on(self, scene_id: str, target: str) -> list[Attempt]:
        return [a for a in self.state.attempts if a.scene_id == scene_id and a.target == target]

    def was_tapped(self, scene_id: str, target: str) -> bool:
        return any(a.item is None for a in self.attempts_on(scene_id, target))

    def untried_hotspots(self, scene_id: str | None = None) -> list[Hotspot]:
        sid = scene_id or self.state.scene_id or ""
        return [h for h in self.hotspots(sid) if not self.was_tapped(sid, h.id)]

    def pair_retry_allowed(self, item: str, hotspot: Hotspot, scene_id: str | None = None) -> bool:
        sid = scene_id or self.state.scene_id or ""
        ctx = ids.context_sig(self.state.inventory, hotspot.state)
        return rules.retry_allowed(self.state.attempts, sid, hotspot.id, item, ctx)

    def transition(self, scene_id: str, hotspot_id: str) -> str | None:
        return self.state.transitions.get(ids.target_key(scene_id, hotspot_id))

    def scene_puzzle(self, scene_id: str) -> tuple[str | None, bool]:
        """(puzzle kind, board read?) for a scene, as last seen; (None, False) if it is not a puzzle."""
        rec = self.state.scenes.get(scene_id)
        return (rec.puzzle_kind, rec.puzzle_board) if rec else (None, False)

    def scene_graph(self) -> dict[str, set[str]]:
        g: dict[str, set[str]] = {sid: set() for sid in self.state.scenes}
        for key, dst in self.state.transitions.items():
            g.setdefault(key.split("/", 1)[0], set()).add(dst)
        return g

    def fact(self, subject: str, predicate: str) -> Fact | None:
        return self.state.facts.get(f"{subject}|{predicate}")

    def facts_about(self, subject_prefix: str) -> list[Fact]:
        return [f for f in self.state.facts.values() if f.subject.startswith(subject_prefix)]

    def clues(self) -> list[Clue]:
        return list(self.state.clues)

    def contradiction(self) -> Contradiction | None:
        """First contradiction found by the latest ``update()``, or None. The agent turns it into
        ``Event.CONTRADICTION``; the next ``update()`` clears it (history: ``contradictions()``)."""
        return self._fresh[0] if self._fresh else None

    def contradictions(self) -> list[Contradiction]:
        return list(self.state.contradictions)

    def recent(self, n: int | None = None) -> list[MemoryEvent]:
        """Last ``n`` update() events of this episode, oldest first (short-term memory)."""
        return self.short_term.recent(n)

    def box_history(self, hotspot_id: str, scene_id: str | None = None) -> BoxHistory | None:
        rec = self.state.scenes.get(scene_id or self.state.scene_id or "")
        hist = rec.boxes.get(hotspot_id) if rec else None
        return hist.model_copy(deep=True) if hist else None

    def object_box(self, hotspot_id: str, scene_id: str | None = None) -> Box | None:
        """Where to act on a hotspot: its verified box, or the latest seen box if it has moved."""
        rec = self.state.scenes.get(scene_id or self.state.scene_id or "")
        hist = rec.boxes.get(hotspot_id) if rec else None
        return rules.best_box(hist) if hist else None

    def to_planning_state(self, include_hypotheses: bool = False) -> PlanningState:
        """Snapshot of what is KNOWN (verified facts, map, inventory) for planners; a copy, never live state.

        ``include_hypotheses=True`` also lists unverified facts in ``hypotheses``, each labelled
        ``status="hypothesis"``; ``locks``/``sources`` stay KNOWN_TRUE only either way.
        """
        s = self.state
        graph: dict[str, dict[str, str]] = {sid: {} for sid in s.scenes}
        for key, dst in s.transitions.items():
            scene, hotspot = key.split("/", 1)
            if hotspot != "-":                       # untargeted actions (BACK, raw taps) are not edges
                graph.setdefault(scene, {})[hotspot] = dst
        known = [f for f in s.facts.values() if f.status == FactStatus.KNOWN_TRUE]
        return PlanningState(
            step=s.step,
            scene_id=s.scene_id,
            inventory=tuple(sorted(s.inventory)),
            hotspots_here=tuple(sorted(h.id for h in self.hotspots())),
            graph=graph,
            locks={f.subject: f.value for f in known if f.predicate == "opens_with"},
            sources={f.value: f.subject for f in known if f.predicate == "gives"},
            opened=tuple(dict.fromkeys(s.opened)),
            puzzle_kind=s.puzzle_kind,
            solved_puzzles=tuple(s.solved_puzzles),
            hypotheses=tuple(
                PlanFact(subject=f.subject, predicate=f.predicate, value=f.value, status=f.status.value)
                for f in s.facts.values() if f.status == FactStatus.HYPOTHESIS
            ) if include_hypotheses else (),
        )

    # ----------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        save_state(self.state, path)

    @classmethod
    def load(
        cls, path: str | Path, *, short_term_size: int = DEFAULT_SIZE, long_term: LongTermMemory | None = None
    ) -> WorldModel:
        return cls(load_state(path), short_term_size=short_term_size, long_term=long_term)
