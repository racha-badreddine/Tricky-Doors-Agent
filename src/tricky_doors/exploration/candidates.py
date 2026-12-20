"""Ranked (item, target) pairs across every discovered scene (Member 3, issue #53).

``candidate_pairs`` answers "which inventory item should be tried on which hotspot, and where?".
M4's ``investigate`` skill consumes the list.

Score = ``scoring.pair_score`` (looks locked) + ``locked_bonus`` (state is "locked")
        + ``affinity_bonus`` (item name fits the target, see ``affinity_table``)
        - ``distance_penalty`` * scene hops (``frontier.scene_distances``; with ``infer_back`` an
          untried back control is assumed to return to the scene we came from).

Targets in other scenes are only offered when they fit the item or look locked; an unrelated
hotspot far away is not worth walking to (exploring the new room comes first).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tricky_doors.contracts.observation import Hotspot
from tricky_doors.memory.world_model import WorldModel

from .boxes import BOX_DEFAULTS
from .duplicates import DUPLICATE_DEFAULTS
from .frontier import scene_distances
from .hud import HUD_DEFAULTS
from .scoring import DEFAULTS as EXPLORE_DEFAULTS
from .scoring import candidates, is_back, object_attempts, pair_score, same_boxes
from .spatial import DEFAULT_IOU, same_object_ids
from .words import has_phrase, tokens

# Item word -> target words. Hand-written domain knowledge; none of these pairs is a verified
# solution step. Two parts, so the level-specific one can be switched off (option ``level_affinity``).

# Common sense in any escape-room game: a player would guess these without seeing the level.
GENERIC_AFFINITY: dict[str, list[str]] = {
    "key": ["door", "lock", "keyhole", "keyholes", "key hole", "key slot", "safe", "padlock"],
    "match": ["fireplace", "candle", "stove"],
    "lighter": ["candle", "fireplace", "stove"],
    "screwdriver": ["screw", "cover"],      # not "panel": keypads are labelled "puzzle panel"
    "battery": ["remote", "flashlight"],
    "coin": ["slot"],
    # Also common sense, added after the 18 Dec phone runs (the broom and a gem were picked up, then never tried
    # where they fit): a broom or brush cleans webs and dust; a gem goes into a socket, slot or recess.
    "broom": ["cobweb", "web", "dust"],
    "broomstick": ["cobweb", "web", "dust"],
    "brush": ["cobweb", "web", "dust"],
    "gem": ["socket", "slot", "recess"],
    "jewel": ["socket", "slot", "recess"],
    "ruby": ["socket", "slot", "recess"],
    "crystal": ["socket", "slot", "recess"],
}

# Guessed from World 01 label fixtures (inventory ids, scene and object names) only.
WORLD01_AFFINITY: dict[str, list[str]] = {
    "match": ["grate", "firebox"],
    "paper": ["fireplace", "grate", "firebox"],
    "fuse": ["fuse panel", "fuse", "wiring", "socket"],
    "magnet": ["aquarium", "tank"],
    "rope": ["aquarium", "tank", "picture", "magnet"],
    "chair leg": ["fireplace", "grate"],
    "pry tool": ["window", "lid", "cover", "grate", "recess"],
    "chess piece": ["chessboard", "chess", "board"],
    "chip": ["chip board", "socket", "slot", "recess"],
    "chips": ["chip board", "socket", "slot", "recess"],
    "bottle": ["faucet", "sink", "aquarium"],
    "gloves": ["fireplace", "grate", "bin"],
}


def merge_affinity(*tables: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
    """Union per item word, in order: earlier tables' targets first, duplicates dropped."""
    out: dict[str, list[str]] = {}
    for table in tables:
        for item_word, targets in table.items():
            row = out.setdefault(item_word, [])
            row.extend(t for t in targets if t not in row)
    return out


# Both parts: the table used with ``level_affinity: true`` (configs/default.yaml sets it for development).
DEFAULT_AFFINITY: dict[str, list[str]] = merge_affinity(GENERIC_AFFINITY, WORLD01_AFFINITY)

DEFAULTS: dict[str, Any] = {
    "affinity": GENERIC_AFFINITY,               # always used
    "level_affinity_pairs": WORLD01_AFFINITY,   # level-specific pairs, merged in when level_affinity is on
    "level_affinity": False,    # true = also World 01 pairs; false (code default) = generic pairs only, so
                                # callers without options (goal manager, classify) carry no test-level knowledge
    # The game's reply to a tap that says the object is no use (OCR, attempt.message): never an item target.
    "useless_phrases": ["don't think i'll need", "dont think ill need", "unlikely to be of any use",
                        "won't need", "no use for"],
    "affinity_bonus": 1.0,      # item fits the target (see affinity_table); no fit stays neutral (0)
    "locked_bonus": 0.5,        # hotspot.state == "locked"
    "distance_penalty": 0.25,   # per scene hop from the current scene
    "min_score": 0.5,           # candidates below this are dropped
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


def candidate_options(options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge options over ``DEFAULTS``; a table given in options (``affinity``, ``level_affinity_pairs``)
    replaces that default."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    out.update(options or {})
    return out


def affinity_table(opts: Mapping[str, Any]) -> dict[str, list[str]]:
    """The table ``candidate_pairs`` uses: ``affinity``, plus ``level_affinity_pairs`` if ``level_affinity``."""
    if opts.get("level_affinity", False):
        return merge_affinity(opts["affinity"], opts.get("level_affinity_pairs") or {})
    return merge_affinity(opts["affinity"])


def useless(world: WorldModel, scene_id: str, h: Hotspot, opts: Mapping[str, Any]) -> bool:
    """The game answered a tap on this object (any id or box at its place) with "I don't think I'll need this
    container." or "This item is unlikely to be of any use in this situation." (18 Dec phone runs)."""
    phrases = [p.casefold() for p in opts.get("useless_phrases") or ()]
    if not phrases:
        return False
    for a in object_attempts(world, scene_id, h, opts, float(opts["iou_threshold"])):
        said = (getattr(a, "message", None) or "").casefold().replace("\u2019", "'")
        if said and any(p in said for p in phrases):
            return True
    return False


def affinity_match(item: str, h: Hotspot, table: Mapping[str, Sequence[str]]) -> tuple[str, str] | None:
    """First ``(item_word, target_word)`` of ``table`` that fits; ``None`` = no known fit.

    The target is matched on kind, label and id, so it still works when kind is ``unknown``.
    """
    item_toks = tokens(item)
    target_toks = tokens(f"{h.kind} {h.label or ''} {h.id}")
    for item_word, targets in table.items():
        if not has_phrase(item_toks, item_word):
            continue
        for target_word in targets:
            if has_phrase(target_toks, target_word):
                return item_word, target_word
    return None


def candidate_pairs(
    world: WorldModel, limit: int = 10, options: Mapping[str, Any] | None = None,
) -> list[Candidate]:
    """Best ``limit`` (item, hotspot) pairs over every discovered scene, best first.

    Attempts made under an earlier id of the same object count (``spatial``, box overlap).
    Dropped: blocked hotspots, HUD by position and non-object boxes (``scoring.candidates``), back and ``ui``,
    ``pair_score == 0`` (already opened / gave something / moved us),
    pairs ``world.pair_retry_allowed`` refuses, unreachable scenes, targets in other scenes with
    neither an affinity nor a "locked" state, and totals below ``min_score``.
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
    for item in world.inventory:
        # Items have hash ids on the phone: match their name (the object they came from), as well as the id.
        item_words = f"{item} {world.item_label(item) or ''}"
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
                # combine: any 0 (opened / gave / moved / did something) wins, else the best.
                alias_spots = [
                    box.model_copy(update={"id": i})
                    for box in same_boxes(world, sid, h, opts) for i in same_object_ids(world, sid, box, thr)
                ]
                scores = [pair_score(world, sid, item, a) for a in alias_spots]
                base = 0.0 if min(scores) <= 0 else max(scores)
                if base <= 0:
                    continue
                locked = (h.state or "").casefold() == "locked"
                fit = affinity_match(item_words, h, table)
                if d > 0 and not (fit or locked):
                    continue
                if not all(world.pair_retry_allowed(item, a, scene_id=sid) for a in alias_spots):
                    continue
                parts = [f"pair {base:.2f}"]
                score = base
                if locked:
                    score += float(opts["locked_bonus"])
                    parts.append(f"locked {float(opts['locked_bonus']):.2f}")
                if fit:
                    score += float(opts["affinity_bonus"])
                    parts.append(f"affinity {fit[0]}~{fit[1]} {float(opts['affinity_bonus']):.2f}")
                if d:
                    score -= float(opts["distance_penalty"]) * d
                    parts.append(f"- distance {d}x{float(opts['distance_penalty']):.2f}")
                if score < float(opts["min_score"]):
                    continue
                out.append(Candidate(round(score, 6), item, sid, h.id, d, " + ".join(parts).replace("+ -", "-")))
    out.sort(key=lambda c: (-c.score, c.distance))
    return out[:max(0, limit)]
