"""Ranked (item, target) pairs across every discovered scene (Member 3, issue #53).

``candidate_pairs`` answers "which inventory item should be tried on which hotspot, and where?".
M4's ``investigate`` skill consumes the list.

Score = ``scoring.pair_score`` (evidence that it takes an item) + ``locked_bonus`` (state is "locked")
        + ``affinity_bonus`` (item name fits the target, see ``affinity_table``)
        + ``need_bonus`` (the game said the target wants this kind of item: memory's ``needs`` fact)
        - ``distance_penalty`` * scene hops (``frontier.scene_distances``; with ``infer_back`` an
          untried back control is assumed to return to the scene we came from).

Targets in other scenes are only offered when they fit the item or look locked; an unrelated
hotspot far away is not worth walking to (exploring the new room comes first).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from tricky_doors.contracts.observation import Hotspot
from tricky_doors.memory import replies
from tricky_doors.memory.world_model import SELECTED_ITEM, WorldModel

from .affinity import (  # noqa: F401 (re-exported: callers import the tables from here)
    DEFAULT_AFFINITY,
    GENERIC_AFFINITY,
    WORLD01_AFFINITY,
    affinity_match,
    affinity_table,
    item_words,
    merge_affinity,
)
from .boxes import BOX_DEFAULTS
from .duplicates import DUPLICATE_DEFAULTS
from .frontier import frontier_scenes, scene_distances
from .hud import HUD_DEFAULTS
from .scoring import DEFAULTS as EXPLORE_DEFAULTS
from .scoring import (
    NEVER_TAPPED,
    PAIR_DEFAULTS,
    candidates,
    explore_options,
    is_back,
    object_attempts,
    pair_score,
    puzzle_entrance_fit,
    same_boxes,
    untried,
)
from .spatial import DEFAULT_IOU, same_object_ids
from .words import has_phrase, tokens  # noqa: F401 (re-exported)

DEFAULTS: dict[str, Any] = {
    "affinity": GENERIC_AFFINITY,               # always used
    "level_affinity_pairs": WORLD01_AFFINITY,   # level-specific pairs, merged in when level_affinity is on
    "level_affinity": False,    # true = also World 01 pairs; false (code default) = generic pairs only, so
                                # callers without options (goal manager, classify) carry no test-level knowledge
    # The game's reply to a tap that says the object is no use (OCR, attempt.message): never an item target.
    "useless_phrases": ["don't think i'll need", "dont think ill need", "unlikely to be of any use",
                        "won't need", "no use for"],
    "affinity_bonus": 1.0,      # item fits the target (see affinity_table); no fit stays neutral (0)
    "locked_bonus": 0.5,        # hotspot.state == "locked", or the game said it wants an item (memory: needs)
    "need_bonus": 1.0,          # the item is what the game said the object wants (a key for "locked with a key")
    "distance_penalty": 0.25,   # per scene hop from the current scene
    "min_score": 0.5,           # candidates below this are dropped
    **PAIR_DEFAULTS,            # evidence that an object takes an item (scoring.pair_score)
    "iou_threshold": DEFAULT_IOU,   # same object under an earlier id (spatial): its attempts count
    "infer_back": True,         # untried back controls count as the way back (navigation.inferred_back_edges)
    "blocked_keywords": list(EXPLORE_DEFAULTS["blocked_keywords"]),   # never a target (scoring.is_blocked)
    **HUD_DEFAULTS,             # never a target: HUD by position (exploration.hud, via scoring.candidates)
    **BOX_DEFAULTS,             # never a target: tiny / near-full-screen boxes (exploration.boxes)
    **DUPLICATE_DEFAULTS,       # one target per object (exploration.duplicates, via scoring.candidates)
}

@dataclass(frozen=True)
class Candidate:
    score: float        # higher = try sooner
    item: str           # inventory item id
    scene_id: str       # scene of the target (may differ from the current scene)
    target_id: str      # hotspot id in that scene
    distance: int       # scene hops from the current scene (0 = here)
    reason: str         # score breakdown, for logs and LLM prompts
    fits: bool = False  # the item fits the target by name (affinity)


def candidate_options(options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge options over ``DEFAULTS``; a table given in options (``affinity``, ``level_affinity_pairs``)
    replaces that default."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    out.update(options or {})
    return out


def useless(world: WorldModel, scene_id: str, h: Hotspot, opts: Mapping[str, Any]) -> bool:
    """The game answered a tap on this object (any id or box at its place) with "I don't think I'll need this
    container." or "This item is unlikely to be of any use in this situation." (18 Dec phone runs)."""
    phrases = [p.casefold() for p in opts.get("useless_phrases") or ()]
    if not phrases:
        return False
    for a in object_attempts(world, scene_id, h, opts, float(opts["iou_threshold"])):
        if getattr(a, "item", None) not in (None, SELECTED_ITEM):
            # The reply to an item use is about that item on this object, not about the object: 21 Dec run
            # 012513, "This item is unlikely to be of any use" after the key on the floor (step 213), and the
            # floor still needs "some other item" (step 35). Only plain taps say the object itself is useless.
            continue
        said = (getattr(a, "message", None) or "").casefold().replace("\u2019", "'")
        if said and any(p in said for p in phrases):
            return True
    return False


def _explored_out(world: WorldModel, here: str, opts: Mapping[str, Any], dist: Mapping[str, int]) -> bool:
    """No untried object here and no other reachable scene with one."""
    full = explore_options(opts)
    return not any(not is_back(h) for h in untried(world, here, full)) \
        and not any(s != here and s in dist for s in frontier_scenes(world, full))


def candidate_pairs(
    world: WorldModel, limit: int = 10, options: Mapping[str, Any] | None = None,
) -> list[Candidate]:
    """Best ``limit`` (item, hotspot) pairs over every discovered scene, best first.

    Attempts made under an earlier id of the same object count (``spatial``, box overlap).
    Dropped: blocked hotspots, HUD by position and non-object boxes (``scoring.candidates``), back and ``ui``,
    ``pair_score == 0`` (already opened / gave something / moved us, unless it is the way
    into an unsolvable puzzle that the item fits),
    pairs ``world.pair_retry_allowed`` refuses, unreachable scenes, targets in other scenes with
    neither an affinity nor a "locked" state, and totals below ``min_score``. Exception: an object here that was
    tapped without effect and that nothing says takes an item (``pair_no_evidence``) is offered, last, once
    there is nothing left to explore (each item at most ``pair_tries_without_affinity`` times).
    Several boxes of one object give one pair; an attempt on any of them counts.
    Ties keep (distance, discovery order), so the result is deterministic.
    """
    if not world.state.inventory_known:
        return []
    opts = candidate_options(options)
    here = world.scene_id or ""
    thr = float(opts["iou_threshold"])
    table = affinity_table(opts)
    dist = scene_distances(world, here, infer_back=bool(opts["infer_back"]))
    out: list[Candidate] = []
    explored_out: bool | None = None            # asked only when a weak pair turns up
    weak = float(opts["pair_no_evidence"])
    viewers = world.viewer_items() if hasattr(world, "viewer_items") else set()
    for item in world.inventory:
        if item in viewers:
            continue            # it opens its own page (a note, a recipe): not used on objects (run 142123)
        words = item_words(world, item)     # hash ids on the phone: the name counts too
        for sid in world.state.scenes:
            d = dist.get(sid)
            if d is None:
                continue
            for h in candidates(world, sid, opts):      # blocked, HUD by position, non-objects removed
                if is_back(h) or h.kind == "ui":
                    continue            # never a target: back controls, other ui
                if useless(world, sid, h, opts):
                    continue            # the game said so (18 Dec: items were tried on a "container" it didn't need)
                # The object may have been tried under earlier ids (spatial); pair_score is per id, so
                # combine: any 0 (opened / gave / moved / did something) wins, else the best id that was tapped.
                alias_spots = [
                    box.model_copy(update={"id": i})
                    for box in same_boxes(world, sid, h, opts) for i in same_object_ids(world, sid, box, thr)
                ]
                scores = [pair_score(world, sid, item, a, opts) for a in alias_spots]
                tapped = [s for s in scores if s != NEVER_TAPPED]
                base = 0.0 if min(scores) <= 0 else max(tapped or scores)
                if base <= 0:
                    continue
                # What the game said the object wants (memory's needs fact, any id of it): such a target counts as
                # locked in every scene, so an item that arrives later goes back to it (21 Dec).
                wants = getattr(world, "wants", None)
                want = next((w for a in alias_spots if (w := wants(sid, a.id))), None) if wants else None
                locked = (h.state or "").casefold() == "locked" or want is not None
                need = want is not None and replies.fits_need(want, words)
                fit = affinity_match(words, h, table) or next(
                    (m for a in alias_spots if (m := puzzle_entrance_fit(world, sid, item, a, table))), None)
                if d > 0 and not (fit or locked):
                    continue
                if not all(world.pair_retry_allowed(item, a, scene_id=sid) for a in alias_spots):
                    continue
                parts = [f"pair {base:.2f}"]
                score = base
                if locked:
                    score += float(opts["locked_bonus"])
                    parts.append(f"locked {float(opts['locked_bonus']):.2f}")
                if need:
                    score += float(opts["need_bonus"])
                    parts.append(f"wants {want} {float(opts['need_bonus']):.2f}")
                if fit:
                    score += float(opts["affinity_bonus"])
                    parts.append(f"affinity {fit[0]}~{fit[1]} {float(opts['affinity_bonus']):.2f}")
                if d:
                    score -= float(opts["distance_penalty"]) * d
                    parts.append(f"- distance {d}x{float(opts['distance_penalty']):.2f}")
                if score < float(opts["min_score"]):
                    if not (d == 0 and 0 < base == weak):
                        continue
                    if explored_out is None:
                        explored_out = _explored_out(world, here, opts, dist)
                    if not explored_out:
                        continue
                    parts.append("last resort")
                out.append(Candidate(round(score, 6), item, sid, h.id, d, " + ".join(parts).replace("+ -", "-"),
                                     bool(fit or need)))
    out.sort(key=lambda c: (-c.score, c.distance))
    return out[:max(0, limit)]
