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
from tricky_doors.core.puzzles import puzzle_unsolvable
from tricky_doors.memory.ids import context_sig, target_key
from tricky_doors.memory.rules import inside, same_spot
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.perception.grounding_labels import is_attachment_point

from .affinity import affinity_match, affinity_table, item_words
from .background import BACKGROUND_DEFAULTS, background_ids
from .boxes import BOX_DEFAULTS, non_objects
from .duplicates import DUPLICATE_DEFAULTS, group
from .hud import HUD_DEFAULTS, hud_hits, is_back, is_blocked
from .spatial import DEFAULT_IOU, attempts_for, iou, transition_of
from .words import has_any_phrase

NEVER_TAPPED = 0.3       # ``pair_score`` of an object nobody tapped yet

# Options of ``pair_score`` (configs: skills.investigate; part of ``candidates.DEFAULTS``).
PAIR_DEFAULTS: dict[str, Any] = {
    # Words of things that take an item (whole tokens of the label, else the id; kind "door" counts as "door").
    "lock_words": [
        "lock", "locks", "keyhole", "keyholes", "padlock", "padlocks", "door", "doors", "gate", "hatch", "chest",
        "safe", "box", "trunk", "drawer", "drawers", "cabinet", "cupboard", "socket", "sockets", "slot", "slots",
        "recess", "recesses",
    ],
    # Score of an object tapped without effect that nothing says takes an item. Below ``min_score``, so
    # ``candidate_pairs`` offers it only as a last resort (nothing left to explore).
    "pair_no_evidence": 0.2,
    "pair_tries_without_affinity": 1,   # an item that does not fit such an object is used on it this often at most
}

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
    # Breadth first (issue #114): a close-up entered from a room and visited for the first time is left after
    # ``breadth_closeup_taps`` taps while the room still has objects never tapped (see breadth.py).
    "room_breadth_first": True,
    # "depth": no tap limit in a close-up entered from the room, but a close-up entered from another one is left
    # at once; "taps": every first-visit close-up is left after ``breadth_closeup_taps`` taps.
    "breadth_mode": "depth",
    "breadth_closeup_taps": 3,
    # A tap on something that can be picked up that changed nothing may have missed it: the box is loose and
    # the object sits off its centre (18 Dec: a key in a fireplace close-up). The tap is repeated at up to
    # ``pickup_retries`` other points, each (dx, dy) as a share of the box's width and height from its centre.
    "pickup_retries": 2,
    "pickup_offsets": [[-0.25, -0.25], [0.25, 0.25]],
    # No retry on a box whose centre lies in a box named like this: a "key" drawn in a lock is a keyhole.
    "pickup_retry_lock_words": ["lock", "locks", "keyhole", "keyholes", "padlock", "padlocks", "keypad"],
    "pickup_retries_per_visit": 2,      # retry taps in one visit of a scene, all its pickups together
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
    # Boxes of one object count as one (exploration.duplicates): merge_duplicates, same_label_iou,
    # nest_share, cross_label_iou, cluster_min_boxes.
    **DUPLICATE_DEFAULTS,
    **BACKGROUND_DEFAULTS,
    # Is a tap likely to lead away (exploration.exits)?
    "exit_threshold": 0.5,          # likely_exit: likelihood at or above this
    "exit_door_likelihood": 0.8,    # kind "door"
    "exit_big_likelihood": 0.7,     # the big object of a close-up
    "exit_word_likelihood": 0.6,    # a label word of something that opens its own view
    "exit_big_share": 0.08,         # big: at least this share of the screen
    "exit_dominant_share": 0.5,     # ... or this share of the detected objects' area
    "exit_dominant_min_share": 0.04,    # ... while at least this share of the screen
    "exit_words": [
        "door", "gate", "hatch", "portal", "stairs", "ladder", "lock", "padlock", "keyhole", "keypad",
        "board", "chessboard", "puzzle", "panel", "mechanism",
    ],
    # A puzzle screen perception did not report (exploration.puzzle_screen): words that name it, and words
    # that mean a thing lying around ("puzzle piece") instead.
    # Puzzles that take no items: with no solver for them an entrance is not walked into again when only the
    # inventory changed (a keypad is different: a new clue can make it worth another visit), unless a new item
    # fits the entrance or an object seen on the puzzle screen (``_new_item_fits``).
    "puzzle_no_item_kinds": ["sliding_block", "sliding", "queens", "maze", "jigsaw", "tile_swap", "lights_out", "slider"],
    "unrecognized_puzzle_words": ["puzzle", "mechanism", "board", "chessboard", "panel"],
    "unrecognized_puzzle_not_words": ["piece", "pieces"],
}


def explore_options(options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge skill options over ``DEFAULTS`` (one level deep for the tables)."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in (options or {}).items():
        out[k] = {**out[k], **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _rank(h: Hotspot, opts: Mapping[str, Any]) -> float:
    """Which box stands for a group: the layout-independent part of the score, so it never changes by
    tapping."""
    return float(opts["kind_prior"].get(h.kind, 0.0)) + label_bonus(h, opts) + pickup_bonus(h, opts) \
        - decor_penalty(h, opts)


def object_groups(world: WorldModel, scene_id: str, opts: Mapping[str, Any]) -> list[list[Hotspot]]:
    """The tappable boxes of a scene, one list per object, representative first (``duplicates.group``)."""
    full = {**DEFAULTS, **opts}
    spots = world.hotspots(scene_id)
    key = _screen_key(spots, full)
    hit = _GROUPS.get(key)
    if hit is None:
        dropped = _dropped(spots, full)
        kept = [h for h in spots if not is_blocked(h, full) and h.id not in dropped]
        hit = _remember(_GROUPS, key, group(kept, full, lambda h: _rank(h, full)))
    return hit


def same_boxes(world: WorldModel, scene_id: str, h: Hotspot, opts: Mapping[str, Any]) -> list[Hotspot]:
    """Every box of the object ``h`` shows (``h`` alone when it is in no group)."""
    return next((g for g in object_groups(world, scene_id, opts) if any(m.id == h.id for m in g)), [h])


def object_attempts(
    world: WorldModel, scene_id: str, h: Hotspot, opts: Mapping[str, Any], threshold: float = DEFAULT_IOU,
) -> list:
    """Attempts on any box of ``h``'s object, under any of their ids (``spatial``), oldest first."""
    seen: dict[int, Any] = {}
    for box in same_boxes(world, scene_id, h, opts):
        for a in attempts_for(world, scene_id, box, threshold):
            seen[id(a)] = a
    return sorted(seen.values(), key=lambda a: a.step)


def leaves_scene(
    world: WorldModel, scene_id: str, h: Hotspot, threshold: float = DEFAULT_IOU,
    opts: Mapping[str, Any] | None = None,
) -> bool:
    """A back control, or a hotspot that already moved us to another scene.

    An untried ``door`` is not assumed to leave: it is often locked, and tapping it is how we
    learn that (the dependency planner needs the failed tap).
    """
    return is_back(h) or any(
        transition_of(world, scene_id, box, threshold) is not None
        for box in same_boxes(world, scene_id, h, opts or DEFAULTS)
    )


def _taps(
    world: WorldModel, scene_id: str, h: Hotspot, threshold: float = DEFAULT_IOU,
    opts: Mapping[str, Any] | None = None,
) -> list:
    """Plain taps on ``h``'s object (``object_attempts``)."""
    return [a for a in object_attempts(world, scene_id, h, opts or DEFAULTS, threshold) if a.item is None]


def retry_once(
    world: WorldModel, scene_id: str, h: Hotspot, threshold: float = DEFAULT_IOU,
    opts: Mapping[str, Any] | None = None,
) -> bool:
    """Last attempt "changed" the hotspot (e.g. a drawer opened): worth one more tap.

    Only once: two "changed" plain taps in a row (a toggle) do not earn another retry.
    """
    attempts = object_attempts(world, scene_id, h, opts or DEFAULTS, threshold)
    if not attempts or attempts[-1].outcome != "changed":
        return False
    if attempts[-1].item is not None or len(attempts) == 1:
        return True
    prev = attempts[-2]
    return not (prev.item is None and prev.outcome == "changed")


# Both are asked many times per decision about the same screen (and cost grows fast with duplicate boxes),
# so they are cached on everything the answer depends on. Pure functions of the key: sharing is safe.
_DROPPED: dict[tuple, tuple[set[str], set[str]]] = {}            # key -> (dropped, not objects)
_GROUPS: dict[tuple, list[list[Hotspot]]] = {}


def _screen_key(spots: list[Hotspot], opts: Mapping[str, Any]) -> tuple:
    return tuple((h.id, tuple(h.bbox), h.kind, h.label, h.state) for h in spots), repr(opts)


def _remember(cache: dict, key: tuple, value: Any) -> Any:
    if len(cache) >= 256:
        cache.clear()
    cache[key] = value
    return value


def _rejected(spots: list[Hotspot], opts: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    """(ids never tapped: HUD by position or not an object, ids of boxes that are not objects)."""
    key = _screen_key(spots, opts)
    hit = _DROPPED.get(key)
    if hit is None:
        not_objects = non_objects(spots, opts)
        hit = _remember(_DROPPED, key, (hud_hits(spots, opts) | not_objects, not_objects))
    return hit


def _dropped(spots: list[Hotspot], opts: Mapping[str, Any]) -> set[str]:
    """Ids never tapped: HUD by position (``hud.hud_hits``) and boxes that are not objects (``boxes``)."""
    return _rejected(spots, opts)[0]


def is_hud(world: WorldModel, scene_id: str, h: Hotspot, opts: Mapping[str, Any]) -> bool:
    """``h`` must not be tapped: blocked by text, HUD by position, or a box that is not an object."""
    return is_blocked(h, opts) or h.id in _dropped(world.hotspots(scene_id), opts)


def candidates(world: WorldModel, scene_id: str, opts: Mapping[str, Any]) -> list[Hotspot]:
    """Every hotspot exploration may tap here.

    Removed: blocked controls (by text); HUD by position: hotspots covered by a HUD control or in
    the bottom HUD strip (``exploration.hud``); boxes that are not objects: tiny or near full
    screen (``exploration.boxes``). Back and ui controls stay. Of several boxes on one object only the
    representative stays (``object_groups``). Perception's order is kept.
    """
    reps = {g[0].id for g in object_groups(world, scene_id, opts)}
    behind = background_ids(world, scene_id, {**DEFAULTS, **opts})
    return [h for h in world.hotspots(scene_id) if h.id in reps and h.id not in behind]


def opts_no_item(opts: Mapping[str, Any]) -> list[str]:
    return list(opts.get("puzzle_no_item_kinds", DEFAULTS["puzzle_no_item_kinds"]))


def _new_item_fits(world: WorldModel, entrance: Hotspot, destination: str, opts: Mapping[str, Any]) -> bool:
    """An item that came after the last visit of the puzzle ``destination`` fits the entrance's name or an
    object seen on the puzzle screen (a gem and a "recess"). Going in again uses that up: once per item."""
    last = next((a for a in reversed(world.state.attempts) if a.outcome == f"moved:{destination}"), None)
    if last is None:
        return False
    had = set(last.context.split("|")[0].removeprefix("inv=").split(","))
    new = [i for i in world.inventory if i not in had]
    if not new:
        return False
    table = affinity_table(opts)
    places = [entrance.model_copy(update={"kind": "unknown", "id": _name(entrance)})]   # its name, not "any door"
    places += [h for h in world.hotspots(destination) if h.kind != "ui" and not is_back(h)]
    return any(affinity_match(item_words(world, i), h, table) for i in new for h in places)


def _puzzle_entry(
    world: WorldModel, scene_id: str, hotspot: Hotspot, threshold: float, opts: Mapping[str, Any] | None = None,
) -> bool | None:
    """Return whether a known unsupported puzzle entrance deserves another plain tap."""
    if is_back(hotspot):
        return None
    destination = transition_of(world, scene_id, hotspot, threshold)
    if destination is None:
        return None
    kind, board = world.scene_puzzle(destination)
    if not puzzle_unsolvable(kind, board):
        return None
    if kind in opts_no_item(opts or {}):
        # A puzzle that takes no items (a sliding board) cannot change with the inventory: with no solver there
        # is nothing new to try, so it is entered once (20 Dec: re-entered after every new item, steps 50, 66, 110).
        entered = any(a.item is None and a.outcome == f"moved:{destination}"
                      for a in attempts_for(world, scene_id, hotspot, threshold))
        return not entered or _new_item_fits(world, hotspot, destination, opts or {})
    context = context_sig(world.inventory, hotspot.state)
    visits = [a.step for a in attempts_for(world, scene_id, hotspot, threshold)
              if a.item is None and a.outcome == f"moved:{destination}" and a.context == context]
    if not visits:
        return True
    return kind == "keypad" and any(clue.step > visits[-1] for clue in world.clues())


def tap_candidates(world: WorldModel, scene_id: str, opts: Mapping[str, Any]) -> list[Hotspot]:
    """Plain exploration taps, with repeat unsupported puzzle entrances suppressed."""
    threshold = float(opts["iou_threshold"])
    return [h for h in candidates(world, scene_id, opts) if _puzzle_entry(world, scene_id, h, threshold, opts) is not False]


def untried(world: WorldModel, scene_id: str, opts: Mapping[str, Any]) -> list[Hotspot]:
    """Never tapped, tapped once with a "changed" result (see ``retry_once``), or a pickup whose taps
    changed nothing and still has retries left (see ``pickup_retry_index``).

    Taps made under an earlier id of the same object count (``spatial``: box overlap).
    """
    thr = float(opts["iou_threshold"])
    fresh = []
    for h in candidates(world, scene_id, opts):
        revisit = _puzzle_entry(world, scene_id, h, thr, opts)
        if revisit is True or (revisit is None and (
            not _taps(world, scene_id, h, thr, opts)
            or (opts["retry_changed_once"] and retry_once(world, scene_id, h, thr, opts))
            or pickup_retry_index(world, scene_id, h, opts, thr) is not None
        )):
            fresh.append(h)
    return fresh


def _inside(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]) -> bool:
    x, y = (inner[0] + inner[2]) // 2, (inner[1] + inner[3]) // 2
    return outer[0] <= x <= outer[2] and outer[1] <= y <= outer[3]


def is_novel(
    world: WorldModel, scene_id: str, h: Hotspot, threshold: float = DEFAULT_IOU,
    opts: Mapping[str, Any] | None = None,
) -> bool:
    """Untapped hotspot whose centre lies in a hotspot whose last tap changed something.

    Opening a drawer or moving a painting reveals things inside / behind it, so this needs no
    history of earlier frames (the world model keeps only the current hotspot list).

    Two sources of false novelty on real frames are left out: a box that is not an object (a wall or
    floor covering the board made every box on it "new"), and a box that overlaps the tapped box with
    IoU >= ``threshold`` (the tapped object itself, detected again under another label).
    """
    if _taps(world, scene_id, h, threshold, opts):
        return False
    spots = world.hotspots(scene_id)
    not_objects = _rejected(spots, {**DEFAULTS, **(opts or {})})[1]
    for other in spots:
        if other.id == h.id or other.id in not_objects:
            continue
        att = attempts_for(world, scene_id, other, threshold)
        if att and (att[-1].outcome == "changed" or att[-1].outcome.startswith("gained:")) \
                and _inside(h.bbox, other.bbox) and iou(h.bbox, att[-1].box or other.bbox) < threshold:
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
    if is_tiny_box(h, opts) or is_attachment_point(_name(h)):
        return 0.0
    return float(opts["pickup_bonus"]) if has_any_phrase(_name(h), opts["pickup_words"]) else 0.0


def pickup_retry_index(
    world: WorldModel, scene_id: str, h: Hotspot, opts: Mapping[str, Any], threshold: float = DEFAULT_IOU,
) -> int | None:
    """Which of ``pickup_offsets`` the next retry on ``h`` uses (0 = the first), or None: no retry pending.

    Pending: ``h`` gets the pickup bonus, every plain tap on its object (``object_attempts``, so also taps
    under other ids and memory's tapped places) changed nothing, and fewer than ``pickup_retries`` retries were
    made. Not when the game answered any action on the object (the tap arrived), not on a lock
    (``pickup_retry_lock_words``), and at most ``pickup_retries_per_visit`` times per visit of the scene.
    Bounded, so it cannot keep the agent on a screen.
    """
    retries = int(opts["pickup_retries"])
    if retries <= 0 or not opts["pickup_offsets"] or not pickup_bonus(h, opts):
        return None
    tried = object_attempts(world, scene_id, h, opts, threshold)
    taps = [a for a in tried if a.item is None]
    if not taps or len(taps) > retries or any(a.outcome != "no_change" for a in taps) or any(a.message for a in tried):
        return None
    if _on_a_lock(world, scene_id, h, opts) \
            or _visit_retries(world, scene_id, opts, threshold) >= int(opts["pickup_retries_per_visit"]):
        return None
    return len(taps) - 1


def _on_a_lock(world: WorldModel, scene_id: str, h: Hotspot, opts: Mapping[str, Any]) -> bool:
    """The centre of ``h`` lies in a box named as a lock (``h`` itself included)."""
    words = opts["pickup_retry_lock_words"]
    return any(inside(h.center, o.bbox) and has_any_phrase(_name(o), words) for o in [h, *world.hotspots(scene_id)])


def _visit_retries(world: WorldModel, scene_id: str, opts: Mapping[str, Any], threshold: float) -> int:
    """Pickup retry taps in the current visit of ``scene_id`` (0 elsewhere): a plain tap on a pickup at a place
    where an earlier plain tap changed nothing. Matched by id or box, because ids change between frames."""
    def is_tap(a: Any) -> bool:
        return a.scene_id == scene_id and a.item is None and a.target != "-"

    attempts = world.state.attempts
    n = 0
    if scene_id != world.scene_id:
        return 0
    for i in range(len(attempts) - 1, -1, -1):
        a = attempts[i]
        if a.scene_id != scene_id or a.outcome.startswith("moved:"):
            break
        if is_tap(a) and has_any_phrase(a.label or a.target, opts["pickup_words"]) and any(
            is_tap(b) and b.outcome == "no_change"
            and (b.target == a.target or (a.box and b.box and iou(a.box, b.box) >= threshold))
            for b in attempts[:i]
        ):
            n += 1
    return n


def pickup_retry_point(box: tuple[int, int, int, int], index: int, opts: Mapping[str, Any]) -> tuple[int, int]:
    """The point of retry ``index`` in ``box``: the centre moved by the offset, kept inside the box."""
    offsets = opts["pickup_offsets"]
    dx, dy = offsets[index % len(offsets)]
    dx, dy = max(-0.45, min(0.45, float(dx))), max(-0.45, min(0.45, float(dy)))
    w, h = box[2] - box[0], box[3] - box[1]
    return round((box[0] + box[2]) / 2 + dx * w), round((box[1] + box[3]) / 2 + dy * h)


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
        if kind == "item" and (tiny or is_attachment_point(_name(h))):
            kind = "unknown"        # a tiny "item" box is most likely a detail (a rivet), not a pickup
        score += float(opts["kind_prior"].get(kind, 0.0))
        if tiny:
            score -= float(opts["tiny_box_penalty"])
    score += label_bonus(h, opts) + pickup_bonus(h, opts) - decor_penalty(h, opts)
    thr = float(opts["iou_threshold"])
    if is_novel(world, sid, h, thr, opts):
        score += float(opts["novelty_bonus"])
    if pickup_retry_index(world, sid, h, opts, thr) is None:     # a pending retry keeps its rank
        score -= float(opts["attempt_penalty"]) * len(_taps(world, sid, h, thr, opts))
    if leaves_scene(world, sid, h, thr, opts) and any(
        o.id != h.id and not leaves_scene(world, sid, o, thr, opts) for o in untried(world, sid, opts)
    ):
        score -= float(opts["leave_penalty"])
    return score


def takes_an_item(world: WorldModel, scene_id: str, h: Hotspot, opts: Mapping[str, Any]) -> bool:
    """Something says that ``h`` wants an item: it is reported locked, the game said so (memory's ``state`` /
    ``needs`` facts, a ``MultiLock`` that still takes keys), or its name is one of ``lock_words``."""
    key = target_key(scene_id, h.id)

    def known(predicate: str) -> str | None:
        f = world.fact(key, predicate)
        return f.value if f and f.status == FactStatus.KNOWN_TRUE else None

    state = known("state")
    if (h.state or "").casefold() == "locked" or state == "locked" or (known("needs") and state != "open"):
        return True
    if any(len(lk.used) < lk.needed and (lk.subject == key or same_spot(lk.box, h.bbox))
           for lk in world.multi_locks(scene_id)):
        return True
    return has_any_phrase(f"{h.kind} {_name(h)}", opts["lock_words"])


def item_uses(world: WorldModel, scene_id: str, item: str, h: Hotspot) -> int:
    """How often ``item`` was used on ``h``: by id, at its place under another id, or refused there."""
    uses = [*world.attempts_on(scene_id, h.id), *world.attempts_at(h, scene_id), *world.refused_uses_at(h, scene_id)]
    return len({a.step for a in uses if a.item == item})


def puzzle_entrance_fit(
    world: WorldModel, scene_id: str, item: str, h: Hotspot, table: Mapping[str, Any],
) -> tuple[str, str] | None:
    """The affinity of ``item`` with ``h`` as the way into a puzzle the agent cannot solve: with its name, or with
    the word "puzzle". None when ``h`` does not lead into such a puzzle (as last seen) or nothing fits.

    Perception may list no object on the board itself (run 190208: HUD only), so its entrance is where an item
    can still be tried.
    """
    led_to = (a.outcome.removeprefix("moved:") for a in world.attempts_on(scene_id, h.id)
              if a.item is None and a.outcome.startswith("moved:"))
    if is_back(h) or not any(puzzle_unsolvable(*world.scene_puzzle(dst)) for dst in led_to):
        return None
    name = h.model_copy(update={"kind": "unknown", "id": _name(h), "label": f"{_name(h)} puzzle"})
    return affinity_match(item_words(world, item), name, table)


def pair_score(
    world: WorldModel, scene_id: str, item: str, h: Hotspot, options: Mapping[str, Any] | None = None,
) -> float:
    """How promising is using ``item`` on ``h``? 0 = don't bother.

    A hotspot we tapped without any effect scores 1 only when something says it takes an item
    (``takes_an_item``) or ``item`` fits it (``affinity``). Otherwise it is most likely decor (run 190208:
    every item was tried on a pot, a cup and a vase): ``pair_no_evidence``, and 0 once the item was used on it
    ``pair_tries_without_affinity`` times.
    Hotspots that already did something (gave an item, moved us) score 0, except the entrance of a puzzle we
    cannot solve: an item that fits it (``puzzle_entrance_fit``) scores 1 until it was used there once.
    An ``opens_with`` fact blocks the item it names, and every item once that use moved us or gave an item;
    otherwise the other items stay free for the same target.
    """
    opts = {**PAIR_DEFAULTS, **(options or {})}
    if puzzle_entrance_fit(world, scene_id, item, h, affinity_table(opts)):
        # Before opens_with: a use that only opens the same puzzle again looks like an unlock, but says nothing
        # about another item.
        return 0.0 if item_uses(world, scene_id, item, h) else 1.0
    opened = world.fact(f"{scene_id}/{h.id}", "opens_with")
    if opened and opened.status == FactStatus.KNOWN_TRUE:
        # A fact blocks the item it names. Other items stay free unless the opening moved us or gave an item (a
        # door or a container that was opened and used): a lock that merely changed may take more keys
        # (20 Dec: four keyholes for different keys).
        if opened.value == item or any(
            a.item == opened.value and a.outcome.startswith(("moved:", "gained:")) for a in world.attempts_on(scene_id, h.id)
        ):
            return 0.0                  # (a doubted fact does not block)
    taps = [a for a in world.attempts_on(scene_id, h.id) if a.item is None]
    if not taps:
        return NEVER_TAPPED             # never tapped: Explore should look at it first
    if any(a.outcome != "no_change" for a in taps):
        return 0.0
    if takes_an_item(world, scene_id, h, opts) or affinity_match(item_words(world, item), h, affinity_table(opts)):
        return 1.0
    if item_uses(world, scene_id, item, h) >= int(opts["pair_tries_without_affinity"]):
        return 0.0
    return float(opts["pair_no_evidence"])
