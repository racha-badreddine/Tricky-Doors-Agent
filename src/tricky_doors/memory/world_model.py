"""Shared world model (Member 2).

Single-writer rule: ``update()`` is the ONLY method that mutates state. Everyone else
sends Observation / Feedback / GoalChange to it and reads through the query methods.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.facts import Fact, FactStatus, Source
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import GoalChange
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.contracts.text_feedback import ActionTextEvent
from tricky_doors.exploration.hud import is_back

from . import ids, replies, rules
from .persistence import load_state, save_state
from .short_term import DEFAULT_SIZE, MemoryEvent, ShortTermMemory
from .tables import (
    BOX_HISTORY,
    Attempt,
    Box,
    BoxHistory,
    Clue,
    Color,
    Contradiction,
    HotspotTrack,
    MultiLock,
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
_TAPS = (ActionKind.TAP, ActionKind.USE_ITEM)   # actions whose position is a tapped place
# Two boxes that gave the same reply in a scene are one object when they are this close (px), e.g. the shelves
# of one shelf unit (20 Dec: "so many different dishes" at steps 18 / 62 / 72 under different ids).
REPLY_GAP_PX = 40
REPLY_MIN_IOU = 0.3          # ... and a box shares their attempts when it overlaps their hull this much
# The item of a plain tap the game answered as an item use ("No, this item can't be used here..."): an item was
# still selected, so the tap was a use of it (20 Dec steps 32, 43, 44), not a look at the object.
SELECTED_ITEM = "(selected item)"
# Kept objects (see _set_hotspots) are let go once each of them had this many attempts at its place (taps and item
# uses, any id) and no item in the inventory is left to try on it. One tap proves little: taps miss.
KEPT_MAX_ATTEMPTS = 10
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
        keep_empty_look: bool = True,
        drop_taken: bool = True,
        kept_max_attempts: int = KEPT_MAX_ATTEMPTS,
        color_source: Callable[[Observation], dict[str, Color]] | None = None,
    ) -> None:
        if puzzle_solved_frames < 1:
            raise ValueError(f"puzzle_solved_frames must be >= 1, got {puzzle_solved_frames}")
        self.state = state or WorldState()
        self.puzzle_solved_frames = puzzle_solved_frames
        # Empty looks (see _set_hotspots): keep the last objects, drop one a tap took, let all go after
        # ``kept_max_attempts`` attempts on each (0 = never).
        self.keep_empty_look, self.drop_taken, self.kept_max_attempts = keep_empty_look, drop_taken, kept_max_attempts
        # Mean RGB of each hotspot's box on the screenshot an observation came from; memory has no pixels, so the
        # agent gives this (None = colours not kept). Called by update() only: memory still writes itself.
        self.color_source = color_source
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
        attempt = None
        if feedback is not None:
            self._game_messages = [*self._game_messages, *feedback.text_events][-50:]
            outcome = self._apply_feedback(feedback, observation)
            attempt = self.state.attempts[-1] if outcome is not None else None
            self._remember("feedback", feedback.step, feedback.scene_before, feedback.action.describe(),
                           outcome or f"error: {feedback.error}")
        if observation is not None:
            texts_before = self.state.screen_texts
            self._apply_observation(observation)
            if attempt is not None and attempt.message is None and observation.scene_id == attempt.scene_id:
                # The game's reply to a tap shows up as screen text perception had not read before it.
                said = [t for t in self.state.screen_texts if t not in texts_before]
                attempt.message = " ".join(said) or None
            seen = f"{len(observation.hotspots)} hotspots"
            if observation.puzzle_kind:
                seen += f", puzzle {observation.puzzle_kind}"
            self._remember("observation", observation.step, observation.scene_id, None, seen)
        if attempt is not None:
            self._after_action(feedback, attempt)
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

    def _apply_observation(self, obs: Observation) -> None:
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
        self._set_hotspots(rec, obs)
        colors = self._colors(obs)
        rec.puzzle_kind = obs.puzzle_kind
        rec.puzzle_board = bool(obs.puzzle_kind and obs.puzzle_state and "cell_xy" in obs.puzzle_state)
        for h in obs.hotspots:
            hist = rec.boxes.setdefault(h.id, BoxHistory())
            hist.kind, hist.label = h.kind, h.label
            if h.id in colors:
                hist.color = colors[h.id]
            if len(hist.seen) != len(hist.recent):           # written before clocks were kept
                hist.recent, hist.seen = hist.recent[-1:], [0] * min(1, len(hist.recent))
            if hist.recent and hist.recent[-1] == h.bbox:
                hist.seen[-1] = s.clock                      # same box again: just newer
            else:
                hist.recent = [*hist.recent, h.bbox][-BOX_HISTORY:]
                hist.seen = [*hist.seen, s.clock][-BOX_HISTORY:]
        s.inventory_known = obs.inventory_known
        if obs.inventory_known:
            self._apply_inventory(obs.inventory)
        s.puzzle_kind = obs.puzzle_kind
        s.puzzle_state = obs.puzzle_state
        # The feedback strip is the game's reply to the last action: untrusted OCR evidence handled by
        # text_events (game_messages), not a clue and not part of what the screen shows.
        strip = obs.feedback_strip.text if obs.feedback_strip is not None else None
        s.screen_texts = [t for t in obs.texts if t != strip]
        for text in s.screen_texts:
            if not any(c.text == text and c.scene_id == obs.scene_id for c in s.clues):
                s.clues.append(Clue(step=obs.step, scene_id=obs.scene_id, text=text))

    @staticmethod
    def _is_object(h: Hotspot) -> bool:
        return h.kind != "ui" and not is_back(h)

    def _set_hotspots(self, rec: SceneRecord, obs: Observation) -> None:
        """The scene's hotspots as seen now; but a look with no objects at all (only HUD controls) keeps the
        objects of the last look that had some, next to the HUD controls seen now.

        Perception sometimes returns a close-up empty (run 190208, obs_0027: the four-keyhole lock came back
        with no objects, so the lock stopped being a target and the key with monograms was never tried on it).
        A scene id is a screen; it does not lose all its objects at once. ``kept_since`` says it happened; the
        next look with objects replaces them.

        Kept objects can be stale when the scene really emptied. Two rules let them go:
        * an object a plain tap took (it gave an item) is dropped at once (``_drop_taken``);
        * all of them go once each had ``kept_max_attempts`` attempts at its place and no inventory item is left
          to try on it (``_spent``). An untried key keeps a lock: one wrong key is not a reason to forget it.
        ``keep_empty_look``, ``drop_taken`` and ``kept_max_attempts`` (0 = never) switch them (config ``memory``).
        """
        now = {h.id: h for h in obs.hotspots}
        empty = not any(self._is_object(h) for h in obs.hotspots)
        kept = [h for h in rec.hotspots.values() if self._is_object(h) and h.id not in now] \
            if self.keep_empty_look and empty else []
        if kept and self.kept_max_attempts and all(self._spent(h, rec.id) for h in kept):
            kept = []                   # tried enough, every item too: the scene may really be empty now
        if kept:
            rec.hotspots = {**now, **{h.id: h for h in kept}}
            if rec.kept_since is None:
                rec.kept_since = obs.step
        else:
            rec.hotspots = now
            rec.kept_since = None

    def _spent(self, h: Hotspot, scene_id: str) -> bool:
        """Nothing left to try on a kept object: ``kept_max_attempts`` attempts at its place (any id, any outcome),
        and every inventory item tried on it (or refused there). A lock with a key not yet tried on it is never
        spent (run 190208)."""
        return (len(self.attempts_at(h, scene_id, any_outcome=True)) >= self.kept_max_attempts
                and not any(self.pair_retry_allowed(i, h, scene_id) for i in self.state.inventory))

    def _colors(self, obs: Observation) -> dict[str, Color]:
        if self.color_source is None:
            return {}
        try:
            return dict(self.color_source(obs) or {})
        except Exception:  # noqa: BLE001 (a colour is extra: it must never stop memory from updating)
            return {}

    def _drop_taken(self, a: Attempt) -> None:
        """A kept object whose plain tap gave an item was picked up: it is gone, not hidden by perception
        (the last key on the table: memory kept showing it and explore tapped its empty place)."""
        if not self.drop_taken or a.item is not None or not a.outcome.startswith("gained:"):
            return
        src = self._gain_source(len(self.state.attempts) - 1)
        rec = self.state.scenes.get(src.scene_id)
        if rec is None or rec.kept_since is None or src.target not in rec.hotspots:
            return
        del rec.hotspots[src.target]
        if not any(self._is_object(h) for h in rec.hotspots.values()):
            rec.kept_since = None

    def _apply_inventory(self, items: list[InventoryItem]) -> None:
        """Inventory = what perception lists, plus provisional items it does not list (yet).

        A provisional item is settled when perception lists it under its own name, or replaced by
        the first item perception lists that it has never listed before in this episode.

        Visible item identity is assigned by perception. A slot is only a tap position.
        """
        s = self.state
        listed = [i.id for i in items]
        pending = {p.id for p in s.provisional_items}
        new = [i for i in listed if i not in s.items_seen and i not in pending]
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
        s.item_labels = {i.id: label for i in items if (label := i.label or s.item_labels.get(i.id))}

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
            if target == "-" and fb.action.kind in _TAPS and fb.action.xy is not None:
                self._record_transition(ids.target_key(fb.scene_before, ids.point_target(fb.action.xy)), fb)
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
                kind=hs.kind if hs else None,
                kept_item=bool(fb.action.item) and fb.action.item not in fb.lost_items and not fb.gained_items
                and not outcome.startswith("moved:"),       # see _after_action: only a silent use is in doubt
                popup=self._popup(rec) if fb.gained_items else None,
            )
        )
        source = self._gain_source(len(s.attempts) - 1)
        source_key = ids.target_key(source.scene_id, source.target)
        known = {p.id for p in s.provisional_items}
        s.provisional_items = [p for p in s.provisional_items if p.id not in fb.lost_items]
        for item in fb.gained_items:
            if item not in s.inventory and item not in known:
                s.provisional_items.append(ProvisionalItem(id=item, step=fb.step, scene_id=fb.scene_before,
                                                           source=source_key))
        if fb.action.target and fb.changed and rec and (hist := rec.boxes.get(target)) and hist.recent:
            hist.verified, hist.verified_step = hist.recent[-1], fb.step

        if fb.action.item and fb.action.target and not fb.changed and key not in s.opened:
            self._check_failed_unlock(key, fb.action.item, fb.step)

        if fb.gained_items and not fb.action.item:
            self._add_fact(
                Fact(
                    subject=source_key,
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

    def _popup(self, rec: SceneRecord | None) -> str | None:
        """The name the game showed for an item about to be picked up: the label of the screen's only object, a
        collectible (applied before the observation after the tap, ``rec`` is still the screen tapped on).

        A pick-up shows the item in a box with its name ("Potion recipe") until the next tap puts it in the
        inventory (21 Dec run 153557, steps 18/19 and 66/67: sweep taps, so no target named it; perception had
        boxed the popup as "potion recipe" / "ruby")."""
        if rec is None:
            return None
        objects = [h for h in rec.hotspots.values() if self._is_object(h)]
        if len(objects) != 1 or objects[0].kind != "item" or not objects[0].label:
            return None
        return objects[0].label

    def _gain_source(self, i: int) -> Attempt:
        """The attempt that gave what attempt ``i`` gained. Usually itself; but a pick-up can show in the
        inventory one step late (20 Dec: the key tapped at step 48 arrived with the tap on "back" at step 49,
        and was named "back"): when ``i`` was not on a collectible and the step before was a plain tap on one
        that changed the screen without a gain, that tap gave it."""
        a = self.state.attempts[i]
        prev = self.state.attempts[i - 1] if i > 0 else None
        if (a.kind != "item" and prev is not None and prev.item is None and prev.kind == "item"
                and prev.outcome == "changed" and prev.step == a.step - 1 and prev.scene_id == a.scene_id):
            return prev
        return a

    def _after_action(self, fb: Feedback, a: Attempt) -> None:
        """What the action and the game's reply (``a.message``, known once the next screen was read) prove.

        * A plain tap the game answers as a failed item use was a use of the selected item (``SELECTED_ITEM``).
        * A reply to a plain tap with nothing gained and no move is a remark: the tap changed nothing (the
          reply and perception re-labelling the screen made such taps "changed", and explore tapped them
          again: 20 Dec steps 62 / 72, "so many different dishes").
        * An item use that worked opens its target (``opens_with``, KNOWN_TRUE), unless the reply says it
          failed, or nothing says it worked: the item stayed, nothing was gained, we did not move, and there
          was no reply or only a remark this scene made before. Then it is only a hypothesis (20 Dec step 76:
          the item just stayed selected; step 33: the shelves' "so many different dishes" again). Once an item
          (kept, nothing gained) took us to the same screen from two objects, that screen is the item's own view:
          neither use opened anything (``_item_view``, ``_forget_view_opens``).
        * "It is locked with a key." / "Some other item is needed.": the target is locked and wants an item.
        * "The lock has four keyholes ...": a lock that takes several keys (``MultiLock``).
        """
        s = self.state
        self._drop_taken(a)
        key = ids.target_key(a.scene_id, a.target)
        refused = replies.failed_use(a.message)
        if refused and a.item is None:
            a.item = SELECTED_ITEM          # a use of whatever was selected: the object itself is still untapped
        if a.message and a.item is None and a.outcome == "changed":
            a.outcome = "no_change"
        if a.item and refused and fb.changed and key not in s.opened:
            self._check_failed_unlock(key, a.item, a.step)      # not done by _apply_feedback: "changed"
        if a.item and a.outcome != "no_change" and not refused:
            remark = a.message and any(replies.same_reply(a.message, b.message) for b in s.attempts
                                        if b is not a and b.scene_id == a.scene_id and b.step < a.step)
            # Moved, the item kept, nothing gained: a door that let us through, or the item's own close-up (an item
            # with "+" opens its view when used: 21 Dec run 153557, the potion recipe). The second object that
            # leads to the same screen with the same item tells them apart.
            moved_kept = a.outcome.startswith("moved:") and a.item not in fb.lost_items and not fb.gained_items
            if moved_kept and self._item_view(a):
                self._forget_view_opens(a)
            elif a.kept_item and (not a.message or remark):
                self._add_fact(Fact(subject=key, predicate="opens_with", value=a.item, status=FactStatus.HYPOTHESIS,
                                    confidence=0.5, source=Source.ACTION_RESULT, step=a.step,
                                    evidence=f"step {a.step}: {a.outcome}, but {a.item} stayed and nothing was gained"))
            else:
                s.opened.append(key)
                self._add_fact(Fact(subject=key, predicate="opens_with", value=a.item, status=FactStatus.KNOWN_TRUE,
                                    confidence=1.0, source=Source.ACTION_RESULT, step=a.step,
                                    evidence=f"step {a.step}: {a.outcome}"))
                if s.facts.get(f"{key}|state") is not None:
                    self._note(key, "state", "open", a, Source.ACTION_RESULT)
        if a.target != "-" and (want := replies.needs(a.message)):
            self._note(key, "state", "locked", a)
            self._note(key, "needs", want, a)
        if a.target != "-" and (n := replies.keys_needed(a.message)):
            lock = next((lk for lk in s.multi_locks if lk.scene_id == a.scene_id
                         and (lk.subject == key or rules.same_spot(lk.box, a.box))), None)
            if lock is None:
                s.multi_locks.append(MultiLock(scene_id=a.scene_id, subject=key, box=a.box, needed=n, step=a.step))
            else:
                lock.needed = n
        for lock in s.multi_locks:
            if lock.scene_id == a.scene_id:
                self._sync_lock(lock, a)

    def _item_view(self, a: Attempt) -> bool:
        """``a`` (an item use that moved us, the item kept) went where the same item went from another object: that
        screen is the item's own view, not what the objects open (21 Dec run 153557: the potion recipe "opened"
        the wooden puzzle piece, the metal cup and the ruby, each time to the recipe's close-up)."""
        return any(b is not a and b.item == a.item and b.outcome == a.outcome
                   and (b.scene_id, b.target) != (a.scene_id, a.target) for b in self.state.attempts)

    def _forget_view_opens(self, a: Attempt) -> None:
        """Undo what earlier uses of ``a.item`` that only showed its view were taken to prove: ``opens_with``,
        ``opened`` and a ``state`` "open". The objects want an item again (their ``needs`` facts stay)."""
        s = self.state
        for b in s.attempts:
            if b.item != a.item or b.outcome != a.outcome:
                continue
            key = ids.target_key(b.scene_id, b.target)
            f = s.facts.get(f"{key}|opens_with")
            if f is not None and f.value == a.item:
                del s.facts[f"{key}|opens_with"]
            st = s.facts.get(f"{key}|state")
            if st is not None and st.value == "open" and st.step == b.step:
                del s.facts[f"{key}|state"]
                if (need := s.facts.get(f"{key}|needs")) is not None:     # the game's "locked" it replaced
                    s.facts[f"{key}|state"] = need.model_copy(update={"predicate": "state", "value": "locked"})
            s.opened = [k for k in s.opened if k != key]
        self._remember("fact", a.step, a.scene_id, None,
                       f"{a.item} only shows its own view ({a.outcome}): no opens_with from it")

    def _note(self, subject: str, predicate: str, value: str, a: Attempt, source: Source = Source.CV_OCR) -> None:
        """A fact the game told us (or a count memory keeps): it replaces an older value without a contradiction,
        unless that one came from a stronger source."""
        k = f"{subject}|{predicate}"
        old = self.state.facts.get(k)
        if old is not None and (old.source > source or old.value == value):
            return
        said = f'"{a.message}"' if source == Source.CV_OCR and a.message else a.outcome
        self.state.facts[k] = Fact(subject=subject, predicate=predicate, value=value, status=FactStatus.KNOWN_TRUE,
                                   confidence=0.9 if source == Source.CV_OCR else 1.0, source=source,
                                   evidence=f"step {a.step}: {said}", step=a.step)

    @staticmethod
    def _worked(a: Attempt) -> bool:
        """An item use that did something and used the item up (a key put in a lock)."""
        return bool(a.item) and a.outcome != "no_change" and not a.kept_item and not replies.failed_use(a.message)

    def _sync_lock(self, lock: MultiLock, a: Attempt) -> None:
        """Count the keys put in ``lock`` this episode; it is not opened before all of them are in."""
        s = self.state
        hid = lock.subject.split("/", 1)[1]
        uses = [u for u in s.attempts if u.scene_id == lock.scene_id and self._worked(u)
                and (u.target == hid or rules.same_spot(lock.box, u.box))]
        lock.used = [u.item for u in uses if u.item]
        if len(lock.used) < lock.needed:
            keys = {lock.subject, *(ids.target_key(u.scene_id, u.target) for u in uses)}
            s.opened = [k for k in s.opened if k not in keys]
        self._note(lock.subject, "needs_keys", str(lock.needed), a)
        self._note(lock.subject, "keys_used", str(len(lock.used)), a, Source.ACTION_RESULT)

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

    def viewer_items(self) -> set[str]:
        """Held items whose use opens a screen of their own (a note, a recipe, a map) instead of acting on the
        target: a use of the item moved to a screen with no objects, or uses on two different targets moved to
        the same screen, and the item is still held. Item skills leave them out (21 Dec run 142123: the
        "weathered map" is a recipe page; each of its 15 uses opened it, memory read "the use worked", and 46 of
        262 steps went to opening and closing it)."""
        moves: dict[str, list[tuple[str, str]]] = {}
        for a in self.state.attempts:
            if a.item and a.item != SELECTED_ITEM and a.outcome.startswith("moved:"):
                moves.setdefault(a.item, []).append((a.target, a.outcome.split(":", 1)[1]))
        out: set[str] = set()
        held = set(self.state.inventory)
        for item, went in moves.items():
            if item not in held:
                continue                     # used up: it really acted on its target (a key in a lock)
            for dest in {d for _, d in went}:
                rec = self.state.scenes.get(dest)
                empty = rec is not None and not any(self._is_object(h) for h in rec.hotspots.values())
                if empty or len({t for t, d in went if d == dest}) >= 2:
                    out.add(item)
        return out

    def add_hypothesis(self, fact: Fact) -> bool:
        """Store an unverified idea from outside memory (e.g. the LLM's "try the broom on the cobweb").

        Only hypotheses: a verified fact can only come from what the game showed. Trust order applies, so a
        known fact on the same subject and predicate is never overwritten. True when stored.
        """
        if fact.status != FactStatus.HYPOTHESIS:
            raise ValueError("add_hypothesis stores hypotheses only")
        return self._add_fact(fact)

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
        s.item_labels.clear()
        for lock in s.multi_locks:
            lock.used = []
            if (f := s.facts.get(f"{lock.subject}|keys_used")) is not None:
                s.facts[f"{lock.subject}|keys_used"] = f.model_copy(update={"value": "0"})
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
        """Prefer the visible inventory name, then the pick-up box's name (``Attempt.popup``), then the label of
        the object picked up (a plain tap that gained it, or the collectible tapped just before, see
        ``_gain_source``). An item a use gave is not named after the
        use's target (20 Dec: the key revealed by the broom on the cobweb was called "spider web")."""
        if label := self.state.item_labels.get(item_id):
            return label
        for a in self.state.attempts:                       # the game's own pick-up box, when perception boxed it
            if a.outcome == f"gained:{item_id}" and a.popup:
                return a.popup
        for i, a in enumerate(self.state.attempts):
            if a.outcome == f"gained:{item_id}" and a.item is None:
                a = self._gain_source(i)
                label = a.label
                if not label:
                    rec = self.state.scenes.get(a.scene_id)
                    hist = rec.boxes.get(a.target) if rec else None
                    label = hist.label if hist else None
                if label:
                    return label
        return None

    def wants(self, scene_id: str, hotspot_id: str) -> str | None:
        """What the game said this object wants ("a key", "another item": a KNOWN ``needs`` fact), while it is not
        open. Kept across scenes and visits: an object far away that wanted a key is worth going back to once a
        key is held (21 Dec: the agent should remember what a scene waits for)."""
        key = f"{scene_id}/{hotspot_id}"
        need = self.fact(key, "needs")
        if need is None or need.status != FactStatus.KNOWN_TRUE or key in self.state.opened:
            return None
        state = self.fact(key, "state")
        if state is not None and state.status == FactStatus.KNOWN_TRUE and state.value == "open":
            return None
        return need.value

    def wanted_by(self, item_id: str) -> list[str]:
        """Objects ("scene/hotspot") whose ``needs`` the held item fits by its name (a key for "a key"), oldest
        first. Objects the item was already used on are left out."""
        if item_id not in self.state.inventory:
            return []
        text = f"{item_id} {self.item_label(item_id) or ''}"
        used = {f"{a.scene_id}/{a.target}" for a in self.state.attempts if a.item == item_id}
        out = []
        for f in sorted(self.state.facts.values(), key=lambda f: f.step):
            if f.predicate != "needs" or f.subject in used or "/" not in f.subject:
                continue
            sid, hid = f.subject.split("/", 1)
            if replies.fits_need(self.wants(sid, hid), text):
                out.append(f.subject)
        return out

    def attempts_on(self, scene_id: str, target: str) -> list[Attempt]:
        return [a for a in self.state.attempts if a.scene_id == scene_id and a.target == target]

    def was_tapped(self, scene_id: str, target: str) -> bool:
        return any(a.item is None for a in self.attempts_on(scene_id, target))

    def untried_hotspots(self, scene_id: str | None = None) -> list[Hotspot]:
        """Visible hotspots not tapped yet, under any id (see ``attempts_at``)."""
        sid = scene_id or self.state.scene_id or ""
        return [h for h in self.hotspots(sid) if not self.tapped_at(h, sid)]

    def attempts_at(self, hotspot: Hotspot, scene_id: str | None = None,
                    min_iou: float = REGION_IOU, any_outcome: bool = False) -> list[Attempt]:
        """Attempts on the object ``hotspot`` shows, by place as well as by id; oldest first.

        Perception may re-detect an object under a new id and a new label on every look. An attempt
        made under another id, or by coordinate, still counts when it was made at this place:

        * its box overlaps ``hotspot`` (IoU >= ``min_iou``) and no other visible hotspot overlaps that
          box more; or
        * it changed nothing (or ``any_outcome``), and a tap on ``hotspot`` would land where it landed
          (``rules.tapped_there``: each centre in the middle half of the other box; for a coordinate tap,
          the point in the middle half of ``hotspot``). Every visible hotspot at that place gets it:
          duplicate boxes are all tried. A tap that changed something may have revealed what is there
          now (a key in the drawer just opened), so it does not count for a new box at its place; or
        * it is one of several taps whose boxes gave the same reply and lie together (``reply_groups``),
          and ``hotspot`` lies in their hull: one object (the shelves of one shelf unit).

        An attempt whose own id is on screen as a different object stays with that object (except in
        a reply group). Labels are ignored: the place is what was tried.
        """
        sid = scene_id or self.state.scene_id or ""
        others = [v for v in self.hotspots(sid) if v.id != hotspot.id]
        other_ids = {v.id for v in others}
        box = tuple(hotspot.bbox)
        grouped = {id(a) for g in self.reply_groups(sid) if self._in_group(box, g) for a in g}
        out = []
        for a in self.state.attempts:
            if a.scene_id != sid:
                continue
            if a.target == hotspot.id or id(a) in grouped:
                out.append(a)
                continue
            if a.target in other_ids:
                continue
            if a.box is not None:
                score = rules.iou(a.box, box)
                if score >= min_iou and all(rules.iou(a.box, v.bbox) <= score for v in others):
                    out.append(a)
                    continue
            if (any_outcome or a.outcome == "no_change") and rules.tapped_there(a.box, a.xy, box):
                out.append(a)
        return out

    def reply_groups(self, scene_id: str | None = None) -> list[list[Attempt]]:
        """Plain taps of a scene whose boxes gave the same reply and lie together (overlapping or at most
        ``REPLY_GAP_PX`` apart), two or more per group: the boxes are one object, whatever their ids."""
        sid = scene_id or self.state.scene_id or ""
        taps = [a for a in self.state.attempts if a.scene_id == sid and a.item is None and a.box is not None
                and a.message and not replies.failed_use(a.message)]
        groups: list[list[Attempt]] = []
        for a in taps:
            joined = [g for g in groups if any(replies.same_reply(a.message, b.message)
                                               and rules.near(a.box, b.box, REPLY_GAP_PX) for b in g)]
            merged = [a, *(b for g in joined for b in g)]
            groups = [g for g in groups if g not in joined] + [merged]
        return [sorted(g, key=lambda x: x.step) for g in groups if len({x.box for x in g}) >= 2]

    @staticmethod
    def _in_group(box: Box, group: list[Attempt]) -> bool:
        """``box`` lies in the group's hull and is of its size (a jar on the shelf is not the shelf)."""
        boxes = [a.box for a in group if a.box is not None]
        h = rules.hull(boxes)
        return rules.inside(rules.centre(box), h) and max(rules.iou(box, b) for b in [h, *boxes]) >= REPLY_MIN_IOU

    def refused_uses_at(self, hotspot: Hotspot, scene_id: str | None = None) -> list[Attempt]:
        """Item uses on this object (any id, at its place) that the game refused: "No, this item can't be used
        here...", "Some other item is needed.". The verifier often calls them "changed" (the item's highlight,
        the reply), so the place is matched whatever the outcome."""
        return [a for a in self.attempts_at(hotspot, scene_id, any_outcome=True)
                if a.item and replies.failed_use(a.message)]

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

    def unclassified_replies(self, scene_id: str | None = None) -> list[Attempt]:
        """Attempts (all scenes, or one) whose reply none of ``replies``' phrases matches, oldest first (copies).

        Remarks ("So many different dishes.") and sentences no run showed yet ("The door won't budge."): memory
        draws no fact from them. A classifier outside memory (e.g. an LLM, strategy's side) may send facts about
        them through ``update(facts=...)``, as hypotheses of source LLM: they never replace what the game's own
        phrases or an action proved."""
        return [a.model_copy() for a in self.state.attempts
                if (scene_id is None or a.scene_id == scene_id) and a.message and replies.classify(a.message) is None]

    def tapped_at(self, hotspot: Hotspot, scene_id: str | None = None, min_iou: float = REGION_IOU) -> bool:
        """Was the place ``hotspot`` occupies tapped already (plain tap, any id or label)?

        A tap the game answered as a use of a still-selected item does not count (the executor unselects
        first, so the next tap is a real one), unless that happened twice there: then the selection stuck,
        and tapping again would only repeat it."""
        here = self.attempts_at(hotspot, scene_id, min_iou)
        return any(a.item is None for a in here) or sum(a.item == SELECTED_ITEM for a in here) >= 2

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
        """May ``item`` be used on ``hotspot`` (again)? Not if the game refused that use on this object
        (``refused_uses_at``), nor if it was tried in the same context on this object under any id
        (``attempts_at``)."""
        sid = scene_id or self.state.scene_id or ""
        if any(a.item == item for a in self.refused_uses_at(hotspot, sid)):
            return False            # the game said so: no other inventory or state makes it work
        ctx = ids.context_sig(self.state.inventory, hotspot.state)
        same = [a.model_copy(update={"target": hotspot.id}) for a in self.attempts_at(hotspot, sid)]
        return rules.retry_allowed(same, sid, hotspot.id, item, ctx)

    def multi_locks(self, scene_id: str | None = None) -> list[MultiLock]:
        """Locks that take several keys, with the keys put in this episode (copies)."""
        return [lk.model_copy(deep=True) for lk in self.state.multi_locks if scene_id in (None, lk.scene_id)]

    def keys_wanted(self) -> dict[str, int]:
        """Multi-key lock ("scene/hotspot") -> keys still to put in; full locks are left out."""
        return {lk.subject: lk.needed - len(lk.used) for lk in self.state.multi_locks if len(lk.used) < lk.needed}

    def objects_kept_since(self, scene_id: str | None = None) -> int | None:
        """Step since which the scene's objects are the ones memory kept from an earlier look (the latest looks
        showed none), or None when the latest look showed them."""
        rec = self.state.scenes.get(scene_id or self.state.scene_id or "")
        return rec.kept_since if rec else None

    def kept_hotspot(self, hotspot_id: str, scene_id: str | None = None) -> Hotspot | None:
        """A hotspot memory kept for a scene whose latest look showed no objects (see ``_set_hotspots``): where
        to act on it, since the observation itself does not list it."""
        rec = self.state.scenes.get(scene_id or self.state.scene_id or "")
        if rec is None or rec.kept_since is None:
            return None
        return rec.hotspots.get(hotspot_id)

    def object_color(self, hotspot_id: str, scene_id: str | None = None) -> Color | None:
        """Mean RGB of the object's box when it was last seen (kept across looks that miss it), or None when
        colours are not kept (``color_source``) or it was never measured. Stored only: no rule reads it yet."""
        rec = self.state.scenes.get(scene_id or self.state.scene_id or "")
        hist = rec.boxes.get(hotspot_id) if rec else None
        return hist.color if hist else None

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
            if not ids.is_point_target(hotspot):     # untargeted actions (BACK, raw taps) are not edges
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
            keys_wanted=self.keys_wanted(),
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
        puzzle_solved_frames: int = PUZZLE_SOLVED_FRAMES, **options: Any,
    ) -> WorldModel:
        return cls(load_state(path), short_term_size=short_term_size, long_term=long_term,
                   puzzle_solved_frames=puzzle_solved_frames, **options)
