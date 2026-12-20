"""Which item fits which object, by name (Member 3). Used by ``candidates`` (ranking) and ``scoring``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from tricky_doors.contracts.observation import Hotspot
from tricky_doors.memory.world_model import WorldModel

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
    # Run 190208: the ruby ("colorful gemstone") belongs to a chest whose board perception cannot look into.
    "gem": ["socket", "slot", "recess", "chest", "puzzle"],
    "gemstone": ["socket", "slot", "recess", "chest", "puzzle"],
    "stone": ["socket", "slot", "recess"],
    "jewel": ["socket", "slot", "recess", "chest", "puzzle"],
    "ruby": ["socket", "slot", "recess", "chest", "puzzle"],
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


def affinity_table(opts: Mapping[str, Any]) -> dict[str, list[str]]:
    """The table ``candidate_pairs`` uses: ``affinity``, plus ``level_affinity_pairs`` if ``level_affinity``."""
    generic = opts.get("affinity", GENERIC_AFFINITY)
    if opts.get("level_affinity", False):
        return merge_affinity(generic, opts.get("level_affinity_pairs") or {})
    return merge_affinity(generic)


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


def item_words(world: WorldModel, item: str) -> str:
    """Text an item is matched by: its id and its name (phone items have hash ids)."""
    return f"{item} {world.item_label(item) or ''}"
