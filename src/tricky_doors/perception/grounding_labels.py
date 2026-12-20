"""Keep decoded object evidence distinct from the phrase used to request a box."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .small_objects import CLASS_ALIASES, class_key, visible_phrase

_RELATION = re.compile(r"\s+(?:on|in|inside|under|behind|near|with|of)\s+")
_ATTACHMENT = re.compile(
    r"\b(?:key ?holes?|locks?|lock plates?|padlocks?|sockets?|slots?|recess(?:es)?|mounting points?)$",
)
_AMBIGUOUS = re.compile(r"\bor\b|/")
HISTORICAL_ALIASES = {
    "fish tank": "aquarium", "fishtank": "aquarium", "refrigerator": "fridge", "microwave oven": "microwave",
    "kitchen stove": "stove", "oven": "stove", "gold key": "key", "golden key": "key", "small golden key": "key",
    "small key": "key", "metal key": "key", "small metal key": "key", "keypad": "puzzle panel", "panel": "puzzle panel",
    "square button": "button", "inventory bar": "inventory strip", "currency counter": "currency hud",
    "menu button": "menu", "hint button": "hint", "back button": "back", "cabinetry": "cabinet", "cabinets": "cabinet",
    "cupboard": "cabinet", "cupboards": "cabinet", "sink cabinet": "cabinet", "tap": "faucet", "tap faucet": "faucet",
    "cups": "cup group", "coin counter": "currency hud", "plus button": "currency plus",
}
HISTORICAL_GENERIC_KINDS = {"appliance", "container", "pickup item", "unknown object", "object", "panel"}
CORE_HUD = {"menu", "hint", "back", "inventory strip", "currency hud", "currency plus"}
HUD_ALIASES = {key: value for key, value in HISTORICAL_ALIASES.items() if value in CORE_HUD}
CANONICAL_ALIASES = {
    **{key: value for key, value in CLASS_ALIASES.items() if key not in {"cabinetry", "cabinets", "cupboards", "chairs"}},
    **{key: HISTORICAL_ALIASES[key] for key in (
        "kitchen stove", "gold key", "small golden key", "small key", "metal key", "small metal key",
        "square button", "cups",
    )},
}
WORLD_HOTSPOT_KINDS = {
    "door": "door", "locked door": "door",
    "box": "container", "cabinet": "container", "chest": "container", "drawer": "container",
    "key": "item", "magnet": "item", "fuse": "item", "rope": "item", "chess piece": "item",
    "keypad": "puzzle", "puzzle panel": "puzzle", "chessboard": "puzzle",
}
WORLD_EVALUATION_KINDS = {
    **WORLD_HOTSPOT_KINDS,
    "container": "container", "compartment": "container", "sink cabinet": "container",
    "bottle": "item", "paper": "item", "match": "item", "matchstick": "item", "pickup item": "item",
    "token": "item", "chip": "item",
    "puzzle board": "puzzle", "puzzle button": "puzzle", "keypad button": "puzzle",
}
_GENERIC_OBJECTS = HISTORICAL_GENERIC_KINDS | {"clue", "object group", "puzzle board", "surface detail", "token"}
_AMBIGUOUS_NAMES = {"panel", "tap", "control", "device"}


def label_text(value: str) -> str:
    text = " ".join(value.replace("_", " ").replace("-", " ").casefold().split())
    first, _, tail = text.partition(" ")
    return tail if first in {"a", "an", "the"} else text


def historical_label(value: str) -> str:
    text = label_text(value)
    return HISTORICAL_ALIASES.get(text, text)


@dataclass(frozen=True)
class NormalizedLabel:
    canonical: str | None
    kind: str
    status: Literal["known", "unknown", "ambiguous"]


def normalize_label(
    value: str | None, *, layer: Literal["world", "ui"], annotation_kind: str | None = None,
) -> NormalizedLabel:
    """Keep canonical object names separate from coarse roles and layer evidence."""
    text = label_text((value or "").strip().rstrip("."))
    hud_name = HUD_ALIASES.get(text, text)
    canonical = CANONICAL_ALIASES.get(text, text) if layer == "world" else hud_name
    explicit_kind = WORLD_EVALUATION_KINDS.get(label_text(annotation_kind or ""))
    kind = "ui" if layer == "ui" else explicit_kind or WORLD_EVALUATION_KINDS.get(canonical, "unknown")
    if (layer == "world" and hud_name in CORE_HUD) or text in _AMBIGUOUS_NAMES or _AMBIGUOUS.search(text):
        return NormalizedLabel(None, "ui" if layer == "ui" else "unknown", "ambiguous")
    if not visible_phrase(text) or text in _GENERIC_OBJECTS:
        return NormalizedLabel(None, kind, "unknown")
    return NormalizedLabel(canonical, kind, "known")


def normalize_world_annotation(row: dict) -> NormalizedLabel:
    kind = label_text(row["kind"])
    if kind == "unknown object":
        return normalize_label(None, layer="world")
    return normalize_label(row["id"] if kind in _GENERIC_OBJECTS else kind, layer="world", annotation_kind=kind)


def grounding_subject(value: str) -> str:
    return class_key(_RELATION.split(value.casefold(), maxsplit=1)[0])


def is_attachment_point(value: str) -> bool:
    """Recognize a fixed receiver from its subject, e.g. 'socket for a gem'."""
    subject = grounding_subject(label_text(value).partition(" for ")[0])
    return _ATTACHMENT.search(subject) is not None


def label_status(label: str, decoded: str | None, prompts: tuple[str, ...]) -> str:
    """Check the decoded subject against a requested subject without matching context nouns."""
    if not visible_phrase(label):
        return "unknown"
    if decoded is None:
        # Lightweight or custom grounders may report a label directly.
        return "reported"
    if not visible_phrase(decoded):
        return "unknown"
    subject = grounding_subject(decoded)
    return "supported" if any(
        subject == (requested := grounding_subject(prompt)) or subject.endswith(" " + requested)
        or (requested.endswith(" " + subject) and subject not in {"control", "panel", "device"})
        for prompt in prompts if visible_phrase(prompt)
    ) else "unknown"
