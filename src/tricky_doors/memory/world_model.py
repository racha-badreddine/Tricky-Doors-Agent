"""Shared world model (Member 2).

Single-writer rule: ``update()`` is the ONLY method that mutates state. Everyone else
sends Observation / Feedback / GoalChange to it and reads through the query methods.
"""

from __future__ import annotations

from pathlib import Path

from tricky_doors.contracts.facts import Fact, FactStatus, Source
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import GoalChange
from tricky_doors.contracts.observation import Hotspot, Observation

from . import ids, rules
from .persistence import load_state, save_state
from .tables import Attempt, Clue, SceneRecord, WorldState


class WorldModel:
    def __init__(self, state: WorldState | None = None) -> None:
        self.state = state or WorldState()
        self.pending_goal_changes: list[GoalChange] = []

    # ------------------------------------------------------------------ writes
    def update(
        self,
        observation: Observation | None = None,
        feedback: Feedback | None = None,
        goal_change: GoalChange | None = None,
        facts: list[Fact] | None = None,
    ) -> None:
        if observation is not None:
            self._apply_observation(observation)
        if feedback is not None:
            self._apply_feedback(feedback)
        for f in facts or []:
            self._add_fact(f)
        if goal_change is not None:
            self.pending_goal_changes.append(goal_change)

    def _apply_observation(self, obs: Observation) -> None:
        s = self.state
        s.step = obs.step
        s.scene_id = obs.scene_id
        rec = s.scenes.get(obs.scene_id)
        if rec is None:
            rec = s.scenes[obs.scene_id] = SceneRecord(id=obs.scene_id, first_step=obs.step)
        rec.visits += 1
        rec.hotspots = {h.id: h for h in obs.hotspots}
        s.inventory = [i.id for i in obs.inventory]
        s.puzzle_kind = obs.puzzle_kind
        s.puzzle_state = obs.puzzle_state
        for text in obs.texts:
            if not any(c.text == text and c.scene_id == obs.scene_id for c in s.clues):
                s.clues.append(Clue(step=obs.step, scene_id=obs.scene_id, text=text))

    def _apply_feedback(self, fb: Feedback) -> None:
        s = self.state
        target = fb.action.target or "-"
        if fb.scene_after != fb.scene_before:
            outcome = f"moved:{fb.scene_after}"
            s.transitions[ids.target_key(fb.scene_before, target)] = fb.scene_after
        elif fb.gained_items:
            outcome = f"gained:{fb.gained_items[0]}"
        elif fb.changed:
            outcome = "changed"
        else:
            outcome = "no_change"
        inv_before = [i for i in s.inventory if i not in fb.gained_items] + fb.lost_items
        hs = s.scenes.get(fb.scene_before, SceneRecord(id=fb.scene_before)).hotspots.get(target)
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
        # Verified action results are the strongest evidence we have.
        if fb.action.item and fb.changed:
            s.opened.append(ids.target_key(fb.scene_before, target))
            self._add_fact(
                Fact(
                    subject=ids.target_key(fb.scene_before, target),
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
                    subject=ids.target_key(fb.scene_before, target),
                    predicate="gives",
                    value=fb.gained_items[0],
                    status=FactStatus.KNOWN_TRUE,
                    confidence=1.0,
                    source=Source.ACTION_RESULT,
                    evidence=f"step {fb.step}: gained {fb.gained_items[0]}",
                    step=fb.step,
                )
            )

    def _add_fact(self, fact: Fact) -> None:
        key = "|".join(fact.key)
        old = self.state.facts.get(key)
        if old is None or rules.outranks(fact, old):
            self.state.facts[key] = fact

    def start_episode(self) -> None:
        """The game was reset: keep knowledge (facts, map, clues), drop per-episode state."""
        s = self.state
        s.attempts, s.opened, s.inventory = [], [], []
        s.step, s.puzzle_kind, s.puzzle_state, s.scene_id = 0, None, None, None
        for rec in s.scenes.values():
            rec.visits = 0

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

    # ----------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        save_state(self.state, path)

    @classmethod
    def load(cls, path: str | Path) -> WorldModel:
        return cls(load_state(path))
