"""Heuristics that rank hotspots / (item, hotspot) pairs (Member 3 owns the heuristics).

``hotspot_score`` must work when perception cannot name anything: real World 01 frames come back
mostly ``kind=unknown`` with opaque ids (``hotspot_<hash>``). Kind and label are therefore only
small bonuses on top of layout signals that need no recognition (novelty, attempts, leaving).

Kind vocabulary (Member 1): door | container | item | puzzle | ui | unknown.
UI labels from Member 1's perceiver: menu | hint | back | currency_plus.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tricky_doors.contracts.facts import FactStatus
from tricky_doors.contracts.observation import Hotspot
from tricky_doors.memory.world_model import WorldModel

from .boxes import BOX_DEFAULTS, non_objects
from .hud import HUD_DEFAULTS, hud_hits, is_back, is_blocked
from .spatial import DEFAULT_IOU, attempts_for, transition_of
from .words import has_any_phrase

# Defaults for ExploreSkill options; configs/default.yaml (skills.explore) mirrors them.
DEFAULTS: dict[str, Any] = {
    # Never tapped by exploration (matched case-insensitively as a substring of id or label).
    "blocked_keywords": ["menu", "hint", "currency", "shop", "plus"],
    # Coarse-kind prior; "unknown" is neutral (0) so unrecognised hotspots are not punished.
    "kind_prior": {"item": 0.6, "container": 0.5, "puzzle": 0.4, "door": 0.2, "unknown": 0.0},
    # Label words of things that can hold items (matched as a substring of label, else id).
    "label_bonus": {
        "drawer": 0.4, "cabinet": 0.4, "box": 0.4, "chest": 0.4, "safe": 0.4,
        "compartment": 0.4, "trunk": 0.3, "cupboard": 0.3,
    },
    # Generic things a player picks up in any escape room (whole tokens, so "keyboard" / "keypad" /
    # "monkey" do not match "key"; a multi-word phrase matches as consecutive tokens). Matched on the
    # label, else the id. No level-specific objects belong here.
    "pickup_bonus": 0.5,
    # A box whose short side is below this many pixels gets no pickup bonus (it stays a candidate): on a
    # live run perception put "key" on 15-25 px rivets of a barrel while the real key was not detected.
    "pickup_min_side": 30,
    # The same small boxes also lose the "item" kind prior (perception labelled barrel rivets kind=item)
    # and get this small penalty instead; other kinds keep their prior.
    "tiny_box_penalty": 0.2,
    "pickup_words": [
        "key", "keys", "keycard", "coin", "coins", "note", "notes", "letter", "letters", "paper",
        "map", "maps", "photo", "photos", "tool", "tools", "screwdriver", "hammer", "knife",
        "scissors", "battery", "batteries", "match", "matches", "lighter", "fuse",
        "card", "cards", "playing card",
    ],
    # Words of decor and a penalty for them. Empty by default: in escape rooms something is often
    # hidden behind a painting or a book.
    "decor_penalty": 0.5,
    "decor_words": [],
    "novelty_bonus": 1.0,       # revealed by a state change (inside / overlapping a changed hotspot)
    "attempt_penalty": 0.6,     # per plain tap already made on this hotspot
    "leave_penalty": 1.5,       # back / scene-changing while the scene still has untried hotspots
    "ui_penalty": 3.0,          # non-back ui: always last
    "retry_changed_once": True, # a hotspot whose last tap "changed" counts as untried once more
    # Leave a screen that gives nothing (exploration.unproductive): after this many plain taps in the
    # current visit with no new scene or item, tap the back control (0 = off).
    "unproductive_taps": 4,
    "unproductive_changed_is_progress": False,  # true = a "changed" tap also counts as progress
    # The exceptions "a revealed object is untried" and "one object was never tapped" may delay the exit
    # by this many taps at most (perception invents new boxes in every frame, so they were always true).
    "unproductive_grace": 2,
    "unproductive_wait_untried": False,  # true = leave only once no detected object is untried (sweep skill)
    "iou_threshold": DEFAULT_IOU,   # a re-id'd hotspot overlapping an earlier one this much is the same object
    # HUD by position (exploration.hud): hud_labels, hud_overlap, hud_strip_labels,
    # hud_strip_min_controls, hud_strip_margin.
    **HUD_DEFAULTS,
    # Boxes that cannot be objects (exploration.boxes): min_box_side, max_box_area, unknown_max_box_area,
    # screen_min_controls, background_min_contained, background_contained_share.
    **BOX_DEFAULTS,
}


def explore_options(options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge skill options over ``DEFAULTS`` (one level deep for the tables)."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in (options or {}).items():
        out[k] = {**out[k], **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def leaves_scene(world: WorldModel, scene_id: str, h: Hotspot, threshold: float = DEFAULT_IOU) -> bool:
    """A back control, or a hotspot that already moved us to another scene.

    An untried ``door`` is not assumed to leave: it is often locked, and tapping it is how we
    learn that (the dependency planner needs the failed tap).
    """
    return is_back(h) or transition_of(world, scene_id, h, threshold) is not None


def _taps(world: WorldModel, scene_id: str, h: Hotspot, threshold: float = DEFAULT_IOU) -> list:
    """Plain taps on ``h``, also under earlier ids of the same object (``spatial.attempts_for``)."""
    return [a for a in attempts_for(world, scene_id, h, threshold) if a.item is None]


def retry_once(world: WorldModel, scene_id: str, h: Hotspot, threshold: float = DEFAULT_IOU) -> bool:
    """Last attempt "changed" the hotspot (e.g. a drawer opened): worth one more tap.

    Only once: two "changed" plain taps in a row (a toggle) do not earn another retry.
    """
    attempts = attempts_for(world, scene_id, h, threshold)
    if not attempts or attempts[-1].outcome != "changed":
        return False
    if attempts[-1].item is not None or len(attempts) == 1:
        return True
    prev = attempts[-2]
    return not (prev.item is None and prev.outcome == "changed")


def _dropped(spots: list[Hotspot], opts: Mapping[str, Any]) -> set[str]:
    """Ids never tapped: HUD by position (``hud.hud_hits``) and boxes that are not objects (``boxes``)."""
    return hud_hits(spots, opts) | non_objects(spots, opts)


def is_hud(world: WorldModel, scene_id: str, h: Hotspot, opts: Mapping[str, Any]) -> bool:
    """``h`` must not be tapped: blocked by text, HUD by position, or a box that is not an object."""
    return is_blocked(h, opts) or h.id in _dropped(world.hotspots(scene_id), opts)


def candidates(world: WorldModel, scene_id: str, opts: Mapping[str, Any]) -> list[Hotspot]:
    """Every hotspot exploration may tap here.

    Removed: blocked controls (by text); HUD by position: hotspots covered by a HUD control or in
    the bottom HUD strip (``exploration.hud``); boxes that are not objects: tiny or near full
    screen (``exploration.boxes``). Back and ui controls stay.
    """
    spots = world.hotspots(scene_id)
    dropped = _dropped(spots, opts)
    return [h for h in spots if not is_blocked(h, opts) and h.id not in dropped]


def untried(world: WorldModel, scene_id: str, opts: Mapping[str, Any]) -> list[Hotspot]:
    """Never tapped, or tapped once with a "changed" result (see ``retry_once``).

    Taps made under an earlier id of the same object count (``spatial``: box overlap).
    """
    thr = float(opts["iou_threshold"])
    return [
        h for h in candidates(world, scene_id, opts)
        if not _taps(world, scene_id, h, thr) or (opts["retry_changed_once"] and retry_once(world, scene_id, h, thr))
    ]


def _inside(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> bool:
    x, y = (inner[0] + inner[2]) // 2, (inner[1] + inner[3]) // 2
    return outer[0] <= x <= outer[2] and outer[1] <= y <= outer[3]


def is_novel(world: WorldModel, scene_id: str, h: Hotspot, threshold: float = DEFAULT_IOU) -> bool:
    """Untapped hotspot whose centre lies in a hotspot whose last tap changed something.

    Opening a drawer or moving a painting reveals things inside / behind it, so this needs no
    history of earlier frames (the world model keeps only the current hotspot list).
    """
    if _taps(world, scene_id, h, threshold):
        return False
    for other in world.hotspots(scene_id):
        if other.id == h.id:
            continue
        att = attempts_for(world, scene_id, other, threshold)
        if att and (att[-1].outcome == "changed" or att[-1].outcome.startswith("gained:")) \
                and _inside(h.bbox, other.bbox):
            return True
    return False


def label_bonus(h: Hotspot, opts: Mapping[str, Any]) -> float:
    text = (h.label or h.id).casefold()
    return max((float(v) for word, v in opts["label_bonus"].items() if word in text), default=0.0)


def _name(h: Hotspot) -> str:
    return h.label or h.id


def is_tiny_box(h: Hotspot, opts: Mapping[str, Any]) -> bool:
    """Short side under ``pickup_min_side`` px: too small to be a believable pickup."""
    x1, y1, x2, y2 = h.bbox
    return min(x2 - x1, y2 - y1) < int(opts["pickup_min_side"])


def pickup_bonus(h: Hotspot, opts: Mapping[str, Any]) -> float:
    """``pickup_bonus`` when the label (else id) holds a pickup word as whole tokens, else 0.

    Boxes whose short side is under ``pickup_min_side`` px are too small to be a believable pickup: no bonus.
    """
    if is_tiny_box(h, opts):
        return 0.0
    return float(opts["pickup_bonus"]) if has_any_phrase(_name(h), opts["pickup_words"]) else 0.0


def decor_penalty(h: Hotspot, opts: Mapping[str, Any]) -> float:
    """``decor_penalty`` when the label (else id) holds a decor word as whole tokens, else 0."""
    return float(opts["decor_penalty"]) if has_any_phrase(_name(h), opts["decor_words"]) else 0.0


def hotspot_score(
    world: WorldModel, h: Hotspot, options: Mapping[str, Any] | None = None, scene_id: str | None = None,
) -> float:
    """Higher = try sooner. Hotspots ``candidates`` drops score ``-inf`` (callers filter them out anyway)."""
    opts = explore_options(options)
    sid = scene_id or world.scene_id or ""
    if is_hud(world, sid, h, opts):
        return float("-inf")
    back = is_back(h)
    score = 0.0
    if h.kind == "ui" and not back:
        score -= float(opts["ui_penalty"])
    else:
        kind = "door" if back else h.kind
        tiny = not back and is_tiny_box(h, opts)
        if tiny and kind == "item":
            kind = "unknown"        # a tiny "item" box is most likely a detail (a rivet), not a pickup
        score += float(opts["kind_prior"].get(kind, 0.0))
        if tiny:
            score -= float(opts["tiny_box_penalty"])
    score += label_bonus(h, opts) + pickup_bonus(h, opts) - decor_penalty(h, opts)
    thr = float(opts["iou_threshold"])
    if is_novel(world, sid, h, thr):
        score += float(opts["novelty_bonus"])
    score -= float(opts["attempt_penalty"]) * len(_taps(world, sid, h, thr))
    if leaves_scene(world, sid, h, thr) and any(
        o.id != h.id and not leaves_scene(world, sid, o, thr) for o in untried(world, sid, opts)
    ):
        score -= float(opts["leave_penalty"])
    return score


def pair_score(world: WorldModel, scene_id: str, item: str, h: Hotspot) -> float:
    """How promising is using ``item`` on ``h``? 0 = don't bother.

    Hotspots we already tapped without any effect look "locked", so they score highest.
    Hotspots that already did something (gave an item, moved us) score 0.
    """
    opened = world.fact(f"{scene_id}/{h.id}", "opens_with")
    if opened and opened.status == FactStatus.KNOWN_TRUE:
        return 0.0                      # known to open with something: don't repeat (a doubted fact does not block)
    taps = [a for a in world.attempts_on(scene_id, h.id) if a.item is None]
    if not taps:
        return 0.3                      # never tapped: Explore should look at it first
    if all(a.outcome == "no_change" for a in taps):
        return 1.0
    return 0.0
