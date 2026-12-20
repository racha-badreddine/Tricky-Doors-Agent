"""Shared world model (Member 2).

Single-writer rule: ``update()`` is the ONLY method that mutates state. Everyone else
sends Observation / Feedback / GoalChange to it and reads through the query methods.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.facts import Fact, FactStatus, Source
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import GoalChange
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.contracts.text_feedback import ActionTextEvent
from tricky_doors.exploration.hud import is_back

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
    HotspotTrack,
    OpenPuzzle,
    PlanFact,
    PlanningState,
    Point,
    ProvisionalItem,
    PuzzleOutcome,
    SceneRecord,
    WorldState,
)

if TYPE_CHECKING:
    from .long_term import LongTermMemory

MAX_CONTRADICTIONS = 50      # history kept in WorldState; older ones are dropped
PUZZLE_SOLVED_FRAMES = 2     # observations in a row without the puzzle, in its scene, before it counts as solved
TRANSITION_CONFIRMATIONS = 2  # a transition must be seen this often before a different one is a contradiction
# An attempt's box overlapping a hotspot this much was made on that object. Live runs (15 Dec): a
# re-detected object overlaps its old box >= 0.94 (often under another label); different objects <= 0.56.
REGION_IOU = 0.7
# An inventory slot whose id changed between two looks (perception's provisional ids can) is the same
# item when the new id was never listed and its tap point is within this many px of the old one.
SLOT_PX = 24
_TAPS = (ActionKind.TAP, ActionKind.USE_ITEM)   # actions whose position is a tapped place
# Board moves: how solve_puzzle acts (raw-xy taps, see execution/solve_skill.py). Hotspot taps carry a target.
_BOARD_MOVES = (ActionKind.TAP, ActionKind.SWIPE, ActionKind.WAIT)


class WorldModel:
    def __init__(
        self,
        state: WorldState | None = None,
        *,
        short_term_size: int = DEFAULT_SIZE,
        long_term: LongTermMemory | None = None,
        puzzle_solved_frames: int = PUZZLE_SOLVED_FRAMES,
    ) -> None:
        if puzzle_solved_frames < 1:
            raise ValueError(f"puzzle_solved_frames must be >= 1, got {puzzle_solved_frames}")
        self.state = state or WorldState()
        self.puzzle_solved_frames = puzzle_solved_frames
        self.pending_goal_changes: list[GoalChange] = []
        self._fresh: list[Contradiction] = []        # found by the latest update() call
        self._logged = 0                              # how many of _fresh are in short-term memory
        self.short_term = ShortTermMemory(short_term_size)   # last N update() events, never persisted
        self._game_messages: list[ActionTextEvent] = []
        self.text_prompt_exposures: list[dict] = []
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
        attempt, used = None, None
        if feedback is not None:
            self._game_messages = [*self._game_messages, *feedback.text_events][-50:]
            outcome = self._apply_feedback(feedback, observation)
            attempt = self.state.attempts[-1] if outcome is not None else None
            used = feedback.action.item
            self._remember("feedback", feedback.step, feedback.scene_before, feedback.action.describe(),
                           outcome or f"error: {feedback.error}")
        if observation is not None:
            texts_before = self.state.screen_texts
            self._apply_observation(observation, used_item=used)
            if attempt is not None and attempt.message is None and observation.scene_id == attempt.scene_id:
                # The game's reply to a tap shows up as screen text perception had not read before it.
                said = [t for t in self.state.screen_texts if t not in texts_before]
                attempt.message = " ".join(said) or None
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

    def _track_puzzle(self, obs: Observation) -> None:
        """Open/close the puzzle being worked on. Perception can miss a puzzle for a frame, so:

        * solved  = after at least one action on it, it stayed away for ``puzzle_solved_frames``
          observations in a row of its scene, or it went away right after an action that gained
          an item (a reward is strong evidence on its own);
        * failed  = we left its scene while it was still showing, after board moves (the solver ran
          and did not finish it), or the episode ended with it on screen (see long_term.py);
        * neutral = we left without board moves, it went away before anyone acted on it, or we left
          while it was gone but not yet confirmed solved.
        A puzzle that comes back in the same scene is the same attempt (a flicker, not a new one).
        """
        s, op = self.state, self.state.open_puzzle
        if op is not None and obs.scene_id == op.scene_id:
            if obs.puzzle_kind == op.kind:
                op.missing = 0
                return
            if obs.puzzle_kind is None:
                op.missing += 1
                if op.actions and (op.rewarded or op.missing >= self.puzzle_solved_frames):
                    self._close_puzzle(obs.step, solved=True, record=True)
                elif op.missing >= self.puzzle_solved_frames:
                    self._close_puzzle(obs.step, solved=False, record=False)   # vanished untouched
                return
        if op is not None:                                   # left the scene, or another puzzle showed up
            self._close_puzzle(obs.step, solved=False, record=op.moves > 0 and op.missing == 0)
        if obs.puzzle_kind:
            s.open_puzzle = OpenPuzzle(scene_id=obs.scene_id, kind=obs.puzzle_kind, since_step=obs.step)

    def _close_puzzle(self, step: int, solved: bool, record: bool) -> None:
        s, op = self.state, self.state.open_puzzle
        assert op is not None
        if record:
            s.puzzle_outcomes.append(PuzzleOutcome(step=step, scene_id=op.scene_id, kind=op.kind, solved=solved,
                                                   moves=op.moves))
        if solved:
            s.solved_puzzles.append(f"{op.scene_id}/{op.kind}")
        s.open_puzzle = None

    def _apply_observation(self, obs: Observation, used_item: str | None = None) -> None:
        s = self.state
        self._track_puzzle(obs)
        s.clock += 1
        s.step = obs.step
        s.scene_id = obs.scene_id
        rec = s.scenes.get(obs.scene_id)
        if rec is None:
            rec = s.scenes[obs.scene_id] = SceneRecord(id=obs.scene_id, first_step=obs.step)
        rec.visits += 1
        rec.seen = [*rec.seen, s.clock][-BOX_HISTORY:]
        rec.hotspots = {h.id: h for h in obs.hotspots}
        rec.puzzle_kind = obs.puzzle_kind
        rec.puzzle_board = bool(obs.puzzle_kind and obs.puzzle_state and "cell_xy" in obs.puzzle_state)
        for h in obs.hotspots:
            hist = rec.boxes.setdefault(h.id, BoxHistory())
            hist.kind, hist.label = h.kind, h.label
            if len(hist.seen) != len(hist.recent):           # written before clocks were kept
                hist.recent, hist.seen = hist.recent[-1:], [0] * min(1, len(hist.recent))
            if hist.recent and hist.recent[-1] == h.bbox:
                hist.seen[-1] = s.clock                      # same box again: just newer
            else:
                hist.recent = [*hist.recent, h.bbox][-BOX_HISTORY:]
                hist.seen = [*hist.seen, s.clock][-BOX_HISTORY:]
        s.inventory_known = obs.inventory_known
        if obs.inventory_known:
            self._apply_inventory(obs.inventory, used_item)
        s.puzzle_kind = obs.puzzle_kind
        s.puzzle_state = obs.puzzle_state
        # The feedback strip is the game's reply to the last action: untrusted OCR evidence handled by
        # text_events (game_messages), not a clue and not part of what the screen shows.
        strip = obs.feedback_strip.text if obs.feedback_strip is not None else None
        s.screen_texts = [t for t in obs.texts if t != strip]
        for text in s.screen_texts:
            if not any(c.text == text and c.scene_id == obs.scene_id for c in s.clues):
                s.clues.append(Clue(step=obs.step, scene_id=obs.scene_id, text=text))

    def _apply_inventory(self, items: list[InventoryItem], used_item: str | None = None) -> None:
        """Inventory = what perception lists, plus provisional items it does not list (yet).

        A provisional item is settled when perception lists it under its own name, or replaced by
        the first item perception lists that it has never listed before in this episode.

        An item whose id changes between two looks (an item perception cannot name gets a fresh
        provisional id) is followed rather than dropped: a never-listed id in the slot of an item
        that just went away is that item, unless the action just used it (``used_item``).
        """
        s = self.state
        listed = [i.id for i in items]
        pending = {p.id for p in s.provisional_items}
        new = [i for i in listed if i not in s.items_seen and i not in pending]
        for item in items:
            if item.id not in new:
                continue
            gone = next((old for old, xy in s.item_xy.items()
                         if old not in listed and old != used_item
                         and abs(xy[0] - item.xy[0]) <= SLOT_PX and abs(xy[1] - item.xy[1]) <= SLOT_PX), None)
            if gone is not None:
                self._rename_item(gone, item.id)
                del s.item_xy[gone]
                new.remove(item.id)
        kept = []
        for p in s.provisional_items:
            if p.id in listed:
                continue
            if new:
                self._rename_item(p.id, new.pop(0))
                continue
            kept.append(p)
        s.provisional_items = kept
        s.items_seen = [*s.items_seen, *(i for i in listed if i not in s.items_seen)]
        s.inventory = [*listed, *(p.id for p in kept if p.id not in listed)]
        s.item_xy = {i.id: tuple(i.xy) for i in items}

    def _rename_item(self, old: str, new: str) -> None:
        """A provisional item turned out to be ``new``: what memory learned about it carries over."""
        s = self.state
        for key, f in list(s.facts.items()):
            if f.value == old:
                s.facts[key] = f.model_copy(update={"value": new, "evidence": f"{f.evidence}; {old} is {new}"})
        for a in s.attempts:
            if a.item == old:
                a.item = new

    def _apply_feedback(self, fb: Feedback, after: Observation | None) -> str | None:
        """Record the attempt and what it proved; returns its outcome (None for executor errors)."""
        s = self.state
        op = s.open_puzzle
        leaving = op is not None and fb.scene_before == op.scene_id and self.is_puzzle_exit(fb.action, fb.scene_before)
        still_in_puzzle = leaving and op is not None and after is not None and after.puzzle_kind == op.kind
        if leaving and op is not None:
            if fb.action.kind == ActionKind.BACK:
                op.exit_key_attempted = True
            else:
                op.exit_tap_attempted = True
        if fb.error:            # executor/ADB failure: says nothing about the game, must not block retries
            return None
        target = fb.action.target or "-"
        key = ids.target_key(fb.scene_before, target)
        rec = s.scenes.get(fb.scene_before)
        hs = rec.hotspots.get(target) if rec else None
        if (op := s.open_puzzle) is not None and fb.scene_before == op.scene_id:   # pre-action state
            if leaving:
                if still_in_puzzle and after is not None:
                    # A rerender can change the visual scene ID without closing the board.
                    op.scene_id = after.scene_id
                elif fb.scene_after != fb.scene_before or after is not None:
                    self._close_puzzle(fb.step, solved=False, record=op.moves > 0)
            else:
                op.actions += 1
                op.rewarded = bool(fb.gained_items)
                if not fb.action.target and fb.action.kind in _BOARD_MOVES:
                    op.moves += 1
        if fb.scene_after != fb.scene_before and not still_in_puzzle:
            outcome = f"moved:{fb.scene_after}"
            self._record_transition(key, fb)
        elif fb.gained_items:
            outcome = f"gained:{fb.gained_items[0]}"
        elif fb.changed:
            outcome = "changed"
        else:
            outcome = "no_change"
        # Works whether the post-action observation was applied already or not.
        inv_before = sorted((set(s.inventory) - set(fb.gained_items)) | set(fb.lost_items))
        s.attempts.append(
            Attempt(
                step=fb.step,
                scene_id=fb.scene_before,
                target=target,
                item=fb.action.item,
                outcome=outcome,
                context=ids.context_sig(inv_before, hs.state if hs else None),
                box=tuple(hs.bbox) if hs else None,
                xy=self._tap_point(fb, hs),
                label=hs.label if hs else None,
                message=fb.message or None,
            )
        )
        known = {p.id for p in s.provisional_items}
        s.provisional_items = [p for p in s.provisional_items if p.id not in fb.lost_items]
        for item in fb.gained_items:
            if item not in s.inventory and item not in known:
                s.provisional_items.append(ProvisionalItem(id=item, step=fb.step, scene_id=fb.scene_before,
                                                           source=key))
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

    def _tap_point(self, fb: Feedback, hs: Hotspot | None) -> Point | None:
        """Where a tap / use_item went: its xy, else the centre of the box the agent hands the executor
        (``object_box``, read before this feedback verifies a new box), else of the target's box."""
        a = fb.action
        if a.kind not in _TAPS:
            return None
        if a.xy is not None:
            return tuple(a.xy)
        box = self.object_box(a.target, fb.scene_before) if a.target else None
        box = box or (tuple(hs.bbox) if hs else None)
        return rules.centre(box) if box else None

    def _record_transition(self, key: str, fb: Feedback) -> None:
        """Remember where a tap led. Only a destination seen ``TRANSITION_CONFIRMATIONS`` times is
        trusted enough that a different one is a contradiction: with noisy scene ids a single odd
        sighting must not keep re-routing the agent."""
        s = self.state
        known = s.transitions.get(key)
        if known == fb.scene_after:
            s.transition_seen[key] = s.transition_seen.get(key, 1) + 1
            return
        confirmed = s.transition_seen.get(key, 1) >= TRANSITION_CONFIRMATIONS
        if fb.action.target and known is not None and confirmed:
            self._contradict(fb.step, "transition_changed", key, known, fb.scene_after,
                             f"step {fb.step}; seen {s.transition_seen.get(key, 1)}x before")
        s.transitions[key] = fb.scene_after
        s.transition_seen[key] = 1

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
        s.inventory_known = True
        s.solved_puzzles, s.puzzle_outcomes, s.open_puzzle = [], [], None
        s.provisional_items, s.items_seen, s.item_xy, s.screen_texts = [], [], {}, []
        s.step, s.puzzle_kind, s.puzzle_state, s.scene_id = 0, None, None, None
        for rec in s.scenes.values():
            rec.visits = 0
        self._fresh, self._logged = [], 0
        self.short_term.clear()
        self._game_messages.clear()
        self.text_prompt_exposures.clear()

    def game_messages(self, scene_id: str | None = None) -> list[ActionTextEvent]:
        """Recent episode evidence, optionally retrieved by either endpoint scene."""
        return [event for event in self._game_messages
                if scene_id is None or scene_id in (event.scene_before, event.scene_after)]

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

    def is_puzzle_exit(self, action: Action, scene_id: str | None = None) -> bool:
        if not self.puzzle_kind:
            return False
        if action.kind == ActionKind.BACK:
            return True
        return action.kind == ActionKind.TAP and any(
            hotspot.id == action.target and is_back(hotspot) for hotspot in self.hotspots(scene_id)
        )

    def hotspots(self, scene_id: str | None = None) -> list[Hotspot]:
        rec = self.state.scenes.get(scene_id or self.state.scene_id or "")
        return list(rec.hotspots.values()) if rec else []

    def item_label(self, item_id: str) -> str | None:
        """What an item is, in words: the label of the object whose tap gained it, or None.

        Perception gives inventory items hash ids (18 Dec: the broom was ``item_0837..._0003``), so word-based
        logic (investigate's item->target pairs, the LLM's prompt) needs the name of what was picked up.
        """
        for a in self.state.attempts:
            if a.outcome == f"gained:{item_id}":
                label = a.label
                if not label:
                    rec = self.state.scenes.get(a.scene_id)
                    hist = rec.boxes.get(a.target) if rec else None
                    label = hist.label if hist else None
                if label:
                    return label
        return None

    def attempts_on(self, scene_id: str, target: str) -> list[Attempt]:
        return [a for a in self.state.attempts if a.scene_id == scene_id and a.target == target]

    def was_tapped(self, scene_id: str, target: str) -> bool:
        return any(a.item is None for a in self.attempts_on(scene_id, target))

    def untried_hotspots(self, scene_id: str | None = None) -> list[Hotspot]:
        """Visible hotspots not tapped yet, under any id (see ``attempts_at``)."""
        sid = scene_id or self.state.scene_id or ""
        return [h for h in self.hotspots(sid) if not self.tapped_at(h, sid)]

    def attempts_at(self, hotspot: Hotspot, scene_id: str | None = None,
                    min_iou: float = REGION_IOU) -> list[Attempt]:
        """Attempts on the object ``hotspot`` shows, by place as well as by id; oldest first.

        Perception may re-detect an object under a new id and a new label on every look. An attempt
        made under another id, or by coordinate, still counts when it was made at this place:

        * its box overlaps ``hotspot`` (IoU >= ``min_iou``) and no other visible hotspot overlaps that
          box more; or
        * it changed nothing, and a tap on ``hotspot`` would land where it landed (``rules.tapped_there``:
          each centre in the middle half of the other box; for a coordinate tap, the point in the
          middle half of ``hotspot``). Every visible hotspot at that place gets it: duplicate boxes
          are all tried. A tap that changed something may have revealed what is there now (a key in
          the drawer just opened), so it does not count for a new box at its place.

        An attempt whose own id is on screen as a different object stays with that object. Labels
        are ignored: the place is what was tried.
        """
        sid = scene_id or self.state.scene_id or ""
        others = [v for v in self.hotspots(sid) if v.id != hotspot.id]
        other_ids = {v.id for v in others}
        box = tuple(hotspot.bbox)
        out = []
        for a in self.state.attempts:
            if a.scene_id != sid:
                continue
            if a.target == hotspot.id:
                out.append(a)
                continue
            if a.target in other_ids:
                continue
            if a.box is not None:
                score = rules.iou(a.box, box)
                if score >= min_iou and all(rules.iou(a.box, v.bbox) <= score for v in others):
                    out.append(a)
                    continue
            if a.outcome == "no_change" and rules.tapped_there(a.box, a.xy, box):
                out.append(a)
        return out

    def tapped_regions(self, scene_id: str | None = None) -> list[Attempt]:
        """Region memory: every place acted on in a scene this episode, oldest first (copies).

        Each attempt carries the box it was made on (``box``, None for a coordinate tap), where the tap
        went (``xy``), the label then, the outcome and the game's message. ``attempts_at`` matches new
        boxes against them; exploration and the sweep can read them directly.
        """
        sid = scene_id or self.state.scene_id or ""
        return [a.model_copy() for a in self.state.attempts
                if a.scene_id == sid and (a.box is not None or a.xy is not None)]

    def tapped_points(self, scene_id: str | None = None) -> list[Point]:
        """Where taps went in a scene this episode, coordinate taps included (the sweep's ``tapped_points``)."""
        sid = scene_id or self.state.scene_id or ""
        return [a.xy for a in self.state.attempts if a.scene_id == sid and a.xy is not None]

    def messages_for(self, scene_id: str | None = None) -> list[Attempt]:
        """Attempts in a scene that got a message from the game, oldest first (copies).

        E.g. "I don't think I'll need this container." (the object is useless) or "... It is currently
        inactive." (come back later). ``label`` / ``box`` / ``xy`` say what it was about.
        """
        sid = scene_id or self.state.scene_id or ""
        return [a.model_copy() for a in self.state.attempts if a.scene_id == sid and a.message]

    def tapped_at(self, hotspot: Hotspot, scene_id: str | None = None, min_iou: float = REGION_IOU) -> bool:
        """Was the place ``hotspot`` occupies tapped already (plain tap, any id or label)?"""
        return any(a.item is None for a in self.attempts_at(hotspot, scene_id, min_iou))

    def no_effect_streak(self, scene_id: str | None = None) -> int:
        """Actions in a row, most recent last, in a scene that changed nothing (outcome ``no_change``).

        Any effect there (a change, an item, leaving the scene) ends the streak; executor errors are
        not attempts and do not count. Exploration can use it to decide to leave a scene.
        """
        sid = scene_id or self.state.scene_id or ""
        n = 0
        for a in reversed(self.state.attempts):
            if a.scene_id != sid:
                continue
            if a.outcome != "no_change":
                break
            n += 1
        return n

    def provisional_items(self) -> list[ProvisionalItem]:
        """Gained items perception does not list yet; they are part of ``inventory`` meanwhile."""
        return [p.model_copy() for p in self.state.provisional_items]

    def pair_retry_allowed(self, item: str, hotspot: Hotspot, scene_id: str | None = None) -> bool:
        """May ``item`` be used on ``hotspot`` (again)? Not if it was, in the same context, on this
        object under any id (see ``attempts_at``)."""
        sid = scene_id or self.state.scene_id or ""
        ctx = ids.context_sig(self.state.inventory, hotspot.state)
        same = [a.model_copy(update={"target": hotspot.id}) for a in self.attempts_at(hotspot, sid)]
        return rules.retry_allowed(same, sid, hotspot.id, item, ctx)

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

    @property
    def clock(self) -> int:
        """Observations applied so far, across episodes. Perception's next frame is ``clock + 1``."""
        return self.state.clock

    def hotspot_tracks(self, scene_id: str) -> list[HotspotTrack]:
        """Recent boxes of the hotspots seen in the last ``BOX_HISTORY`` observations of a scene.

        Perception uses them to give a re-detected object its old id (see
        perception/memory_history.py). Older one-off detections are left out, so they cannot
        attract a match.
        """
        rec = self.state.scenes.get(scene_id)
        if rec is None or not rec.seen:
            return []
        oldest = rec.seen[0]
        out = []
        for hid, hist in rec.boxes.items():
            pairs = [(c, b) for c, b in zip(hist.seen, hist.recent, strict=False) if c > 0]
            if pairs and pairs[-1][0] >= oldest:
                out.append(HotspotTrack(id=hid, kind=hist.kind, label=hist.label, boxes=pairs))
        return out

    def hotspot_snapshot(self) -> dict:
        """Every scene's ``hotspot_tracks`` as JSON-ready data, for a perceiver in another process."""
        scenes = {sid: [t.model_dump(mode="json") for t in tracks]
                  for sid in self.state.scenes if (tracks := self.hotspot_tracks(sid))}
        return {"clock": self.state.clock, "scenes": scenes}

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
        cls, path: str | Path, *, short_term_size: int = DEFAULT_SIZE, long_term: LongTermMemory | None = None,
        puzzle_solved_frames: int = PUZZLE_SOLVED_FRAMES,
    ) -> WorldModel:
        return cls(load_state(path), short_term_size=short_term_size, long_term=long_term,
                   puzzle_solved_frames=puzzle_solved_frames)
