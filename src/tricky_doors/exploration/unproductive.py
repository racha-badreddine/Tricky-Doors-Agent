"""Leave a screen after several taps without progress (Member 3, issue #87).

A live run tapped 6-7 objects of a desk close-up without effect and never pressed back, and tapped
the blocks of a board that perception did not report as a puzzle (so ``leave_puzzle``, #74, did not
fire). This rule is the same idea with another trigger: no progress instead of ``puzzle_kind``.

Progress is a tap that moved us (``moved:``) or gave an item (``gained:``); with
``unproductive_changed_is_progress`` a ``changed`` tap counts too (on the phone "changed" can be
perception noise, so it does not by default). Only plain taps count (no item, a target): item tries
are investigate's, with their own retry rules. Counted in the current visit: since we last entered
the scene, or since the last progress in it.

Everything is computed from ``world.state.attempts``: skills are read-only on the world.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from tricky_doors.contracts.observation import Hotspot
from tricky_doors.memory.tables import Attempt
from tricky_doors.memory.world_model import WorldModel

from .hud import is_back
from .puzzle_screen import unrecognized_puzzle
from .scoring import is_novel, object_attempts, pickup_retry_index, untried
from .words import has_any_phrase


def _progress(a: Attempt, opts: Mapping[str, Any]) -> bool:
    return a.outcome.startswith(("moved:", "gained:")) or (
        a.outcome == "changed" and bool(opts["unproductive_changed_is_progress"])
    )


def _count(visit: Sequence[Attempt], opts: Mapping[str, Any]) -> int:
    """Plain taps after the last progress in ``visit`` (attempts of one scene, oldest first).

    A repeated tap on a pickup already tapped since the last progress (a retry, see ``pickup_retries``)
    is not counted again: the retries must not use up the budget of other objects.
    """
    n = 0
    seen: set[str] = set()
    for a in visit:
        if _progress(a, opts):
            n = 0
            seen.clear()
        elif a.item is None and a.target != "-":
            name = a.label or a.target          # ids change between frames under noise, labels do not
            if name in seen and has_any_phrase(name, opts["pickup_words"]):
                continue
            seen.add(name)
            n += 1
    return n


def _visit_before(attempts: Sequence[Attempt], end: int, scene_id: str) -> list[Attempt]:
    """The run of ``scene_id`` attempts that ends just before index ``end``."""
    start = end
    while start > 0 and attempts[start - 1].scene_id == scene_id:
        start -= 1
    return list(attempts[start:end])


def unproductive_taps(world: WorldModel, scene_id: str, options: Mapping[str, Any]) -> int:
    """Plain taps in the current visit of ``scene_id`` with no progress since (0 if we are elsewhere)."""
    if scene_id != world.scene_id:
        return 0
    attempts = world.state.attempts
    return _count(_visit_before(attempts, len(attempts), scene_id), options)


def leave_target(world: WorldModel, options: Mapping[str, Any]) -> Hotspot | None:
    """The back control to tap because this screen gives nothing, or None (rule does not apply).

    A pickup tapped without effect keeps the screen until its retries (``pickup_retries``) are used.

    On a puzzle screen perception does not recognise (``puzzle_screen``) it does not wait: with no
    detected object left untried it leaves at once, and with some left the grace below does not apply.

    No back control on screen: None. The Android back key is never sent, because on a room
    overview it may open the game's quit menu. Not while a revealed object (``is_novel``) is still
    untried, nor (``unproductive_wait_untried``) while any detected object is untried.
    Not when exactly one detected object was never tapped: trying it costs one tap, the same as
    leaving, and it may be the way on (a door among a room's objects). Objects that only earn a
    retry (``retry_changed_once``) do not count. With none left the rule applies, so retries
    cannot keep the agent on the screen.

    These two exceptions may delay the exit by ``unproductive_grace`` taps at most: on a live run
    perception invented new boxes in every frame, so a never-tapped or "novel" object was always
    there and the agent never left. From ``unproductive_taps + unproductive_grace`` taps on, they
    are not looked at; ``unproductive_wait_untried`` (sweep) is not affected by the grace.
    """
    limit = int(options["unproductive_taps"])
    here = world.scene_id or ""
    taps = unproductive_taps(world, here, options)
    if limit <= 0:
        return None
    back = next((h for h in world.hotspots() if is_back(h)), None)
    if back is None:
        return None
    unknown_puzzle = unrecognized_puzzle(world, here, options)
    if taps < limit and not unknown_puzzle:
        return None
    fresh = [h for h in untried(world, here, options) if not is_back(h)]
    if unknown_puzzle:
        if not fresh:
            return back
        if taps < limit or options["unproductive_wait_untried"]:
            return None
        return back                 # no solver for this screen: no exceptions, no grace
    if options["unproductive_wait_untried"] and fresh:
        return None
    thr = float(options["iou_threshold"])
    if any(pickup_retry_index(world, here, h, options, thr) is not None for h in fresh):
        return None                 # a pickup that was tapped without effect still has retries (bounded)
    if taps >= limit + max(0, int(options["unproductive_grace"])):
        return back                 # the exceptions below delayed the exit long enough
    if any(is_novel(world, here, h, thr, options) for h in fresh):
        return None
    never_tapped = [h for h in fresh if not [a for a in object_attempts(world, here, h, options, thr) if a.item is None]]
    if len(never_tapped) == 1:
        return None
    return back


def left_unproductive(world: WorldModel, scene_id: str, options: Mapping[str, Any]) -> bool:
    """We last left ``scene_id`` after at least ``unproductive_taps`` taps without progress, and no
    item was gained since: going back is not worth it yet (frontier skips it while it has others)."""
    limit = int(options["unproductive_taps"])
    if limit <= 0 or scene_id == world.scene_id:
        return False
    attempts = world.state.attempts
    left = next((i for i in range(len(attempts) - 1, -1, -1)
                 if attempts[i].scene_id == scene_id and attempts[i].outcome.startswith("moved:")), None)
    if left is None:
        return False
    if any(a.outcome.startswith("gained:") for a in attempts[left + 1:]):
        return False            # the inventory grew: the scene may be worth another look
    return _count(_visit_before(attempts, left, scene_id), options) >= limit
