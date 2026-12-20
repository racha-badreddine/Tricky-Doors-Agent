"""Explore skill (Member 3): tap the best untried hotspot; otherwise walk to the nearest frontier.

Options (``skills.explore`` in the config) are the scoring weights in ``scoring.DEFAULTS``.
Hotspots matching ``blocked_keywords`` (menu, hint, currency, shop...) are never tapped.
A hotspot that overlaps an earlier, no longer shown id (IoU >= ``iou_threshold``) is the same object
(``spatial``), so unstable perception ids do not make a tried object look new.

When a puzzle is open that ``solve_puzzle`` cannot handle (``core.puzzles.puzzle_unsolvable``, the rule
Member 4's ``leave_puzzle`` uses), explore leaves it: it first uses an item that fits an object on that screen,
then taps the back control, else sends the back key, and never taps the board. This matters when the router
forces explore on STUCK (``router.stuck_skill``).

A pickup (``pickup_bonus``) whose tap changed nothing is tapped again at up to ``pickup_retries`` other points
inside its box (``pickup_offsets``), with ``xy`` set; the retries are exempt from the leave rule below.

After ``unproductive_taps`` plain taps in a screen without a new scene or item, explore taps its back
control (``unproductive.leave_target``); without one it keeps exploring and never sends the back key.
The frontier then skips that screen until an item is gained or no other frontier is left.
"""

from __future__ import annotations

from typing import Any

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Proposal, SkillContext, SolverSkill
from tricky_doors.core.puzzles import puzzle_unsolvable
from tricky_doors.core.registries import SKILLS
from tricky_doors.memory.world_model import WorldModel

from .breadth import breadth_leave_target
from .candidates import candidate_pairs
from .frontier import frontier_scenes
from .navigation import hop_step
from .scoring import (
    explore_options,
    hotspot_score,
    is_back,
    pickup_retry_index,
    pickup_retry_point,
    tap_candidates,
    untried,
)
from .spatial import remember
from .unproductive import leave_target


def unsolvable_open_puzzle(world: WorldModel) -> str | None:
    """Kind of the open puzzle when ``solve_puzzle`` cannot handle it, else None.

    Same inputs as Member 4's ``leave_puzzle``: the open puzzle's kind and whether a board was read
    (``puzzle_state`` with ``cell_xy``, as in ``SolvePuzzleSkill.can_run``), judged by ``puzzle_unsolvable``.
    """
    kind, state = world.puzzle_kind, world.state.puzzle_state
    return kind if puzzle_unsolvable(kind, bool(state and "cell_xy" in state)) else None


def fitting_item(world: WorldModel) -> tuple[str, str] | None:
    """(item, hotspot id) on this screen that fit by name and were not tried in this context, else None."""
    here = world.scene_id or ""
    return next(((c.item, c.target_id) for c in candidate_pairs(world, limit=1000)
                 if c.scene_id == here and c.fits), None)


def leave_puzzle_proposal(world: WorldModel, kind: str) -> Proposal:
    """Get out of an unsolvable puzzle; first use an item that fits an object on its screen.

    While such a puzzle is open the router offers only ``leave_puzzle`` and ``explore`` (both act through this
    function), so nobody else could put the ruby into the recess of the chest's board (run 190208).
    Each exit control is used at most once per encounter.
    """
    if pair := fitting_item(world):
        item, target = pair
        return Proposal(actions=[Action(kind=ActionKind.USE_ITEM, item=item, target=target)],
                        rationale=f"'{item}' fits '{target}' on the '{kind}' puzzle screen: use it before leaving",
                        expected="the puzzle opens or changes")
    attempt = world.state.open_puzzle
    if attempt is None or not attempt.exit_tap_attempted:
        back = next((h for h in world.hotspots() if is_back(h)), None)
        if back is not None:
            return Proposal(actions=[Action(kind=ActionKind.TAP, target=back.id)],
                            rationale=f"leave unsolvable '{kind}' puzzle via '{back.id}'",
                            expected="the puzzle closes")
    if attempt is None or not attempt.exit_key_attempted:
        return Proposal(actions=[Action(kind=ActionKind.BACK)],
                        rationale=f"leave unsolvable '{kind}' puzzle with the back key",
                        expected="the puzzle closes")
    return Proposal(actions=[], rationale=f"exit attempts exhausted for '{kind}' puzzle")


@SKILLS.register("explore")
class ExploreSkill(SolverSkill):
    name = "explore"

    def __init__(self, ctx: SkillContext | None = None, **options: Any) -> None:
        super().__init__(ctx, **options)
        self.opts = explore_options(self.options)

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        if kind := unsolvable_open_puzzle(world):
            return bool(leave_puzzle_proposal(world, kind).actions)
        return bool(world.hotspots())

    def only_waits(self, world: WorldModel) -> bool:
        """Nothing to tap and no back control on this screen: explore could only wait for a new look."""
        here = world.scene_id or ""
        if unsolvable_open_puzzle(world):
            return False
        return not [h for h in tap_candidates(world, here, self.opts) if not is_back(h)] and not any(
            is_back(h) for h in world.hotspots(here))

    def estimate_cost(self, world: WorldModel, goal: Goal) -> float:
        return 3.0

    def _best(self, world: WorldModel, here: str, spots: list) -> Any:
        # max() keeps the first of equal scores, so ties follow perception order (deterministic).
        return max(spots, key=lambda h: hotspot_score(world, h, self.opts, here))

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        here = world.scene_id or ""
        remember(world, here)                  # box record for re-id'd hotspots (until M2's box history)
        kind = unsolvable_open_puzzle(world)
        if kind:                               # e.g. forced on STUCK: get out instead of tapping the board
            return leave_puzzle_proposal(world, kind)
        back = leave_target(world, self.opts)
        if back is not None:                   # this screen gave nothing for a while: leave it
            n = int(self.opts["unproductive_taps"])
            return Proposal(actions=[Action(kind=ActionKind.TAP, target=back.id)],
                            rationale=f"{n}+ taps in {here} without progress; leaving via '{back.id}'",
                            expected="back to the previous screen")
        back = breadth_leave_target(world, self.opts)
        if back is not None:                   # first visit of a close-up: look at the rest of the room first
            n = int(self.opts["breadth_closeup_taps"])
            return Proposal(actions=[Action(kind=ActionKind.TAP, target=back.id)],
                            rationale=f"{n} taps in the new close-up {here}; the room has untried objects: back",
                            expected="back to the previous screen")
        fresh = untried(world, here, self.opts)
        if fresh:
            h = self._best(world, here, fresh)
            retry = pickup_retry_index(world, here, h, self.opts, float(self.opts["iou_threshold"]))
            if retry is not None:
                # A pickup tapped at its centre without effect: tap it again inside its box, off the centre.
                # The action keeps the target (so memory records the attempt on the object) and carries the point.
                xy = pickup_retry_point(world.object_box(h.id, here) or tuple(h.bbox), retry, self.opts)
                return Proposal(
                    actions=[Action(kind=ActionKind.TAP, target=h.id, xy=xy)],
                    rationale=f"retry pickup '{h.id}' in {here} at {xy}: the tap at its centre changed nothing",
                )
            return Proposal(
                actions=[Action(kind=ActionKind.TAP, target=h.id)],
                rationale=f"untried hotspot '{h.id}' in {here}",
            )
        for scene in frontier_scenes(world, self.opts):
            step = hop_step(world, here, scene, threshold=float(self.opts["iou_threshold"]),
                            avoid_unready_puzzles=True, allow_hidden=True)
            if step:
                hop, point = step
                tail = f" (not on screen: tapping its last place {point})" if point else ""
                return Proposal(
                    actions=[Action(kind=ActionKind.TAP, target=hop, xy=point)],
                    rationale=f"walking to frontier scene '{scene}' via '{hop or '-'}'{tail}",
                )
        # Nothing new: retry the best (= least tried) safe hotspot (STUCK recovery relies on this).
        safe = tap_candidates(world, here, self.opts)
        if not [h for h in safe if not is_back(h)]:
            # 18 Dec phone runs: perception returned no object (a sliding board, a room it could not box) and the
            # agent waited 12-28 times on the same screen until the phone locked. Leave a close-up instead; a room
            # with nothing on it is the sweep's (blind screen) and the next look's job.
            back = next((h for h in [*safe, *world.hotspots(here)] if is_back(h)), None)
            if back is not None:
                last = next((a for a in reversed(world.state.attempts) if a.scene_id == here), None)
                if last is not None and last.target == back.id and last.outcome == "no_change":
                    return Proposal(actions=[Action(kind=ActionKind.BACK)],
                                    rationale=f"nothing to tap on {here} and '{back.id}' did nothing: back key",
                                    expected="back to the previous screen")
                return Proposal(actions=[Action(kind=ActionKind.TAP, target=back.id)],
                                rationale=f"nothing to tap on {here}: leaving via '{back.id}'",
                                expected="back to the previous screen")
            return Proposal(actions=[Action(kind=ActionKind.WAIT)], rationale="only blocked ui on screen")
        h = self._best(world, here, safe)
        return Proposal(
            actions=[Action(kind=ActionKind.TAP, target=h.id)],
            rationale="no frontier left; retrying best hotspot",
        )
