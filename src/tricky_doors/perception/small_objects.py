"""Carry concrete small-object mentions into grounding without guessing boxes."""

from __future__ import annotations

import re
from dataclasses import dataclass

from tricky_doors.core.geometry import PixelBox

from .scene_analysis import SceneAnalysis

_SMALL_NOUNS = r"key|screw|bolt|fuse|chip|coin|token|ring|pin|magnet|needle|bead|gem|matchstick|chess piece"
_DESCRIBERS = r"small|tiny|little|golden|gold|silver|brass|metal|red|blue|green|yellow|round|colored|wooden"
_MENTION = re.compile(rf"\b((?:(?:{_DESCRIBERS}) )*(?:{_SMALL_NOUNS}))\b", flags=re.IGNORECASE)
_PARENT = re.compile(
    r"^\s+(?:(?:is visible|is|sits|rests|lies) )?(?:inside(?: of)?|in|under|on) (?:the |an? )?([a-z][a-z -]{0,45})",
    flags=re.IGNORECASE,
)
_CLASS_ALIASES = {"cabinetry": "cabinet", "cabinets": "cabinet", "cupboards": "cabinet", "cupboard": "cabinet",
                  "refrigerator": "fridge", "fish tank": "aquarium", "fishtank": "aquarium", "golden key": "key",
                  "microwave oven": "microwave", "couch": "sofa", "bookcase": "bookshelf", "tap faucet": "faucet",
                  "chairs": "chair"}
_UNCERTAIN = re.compile(
    r"\b(?:maybe|possible|possibly|potential|probably|appears to|might|could|would|"
    r"missing|hidden|absent|need|no|not|suggests)\b",
    flags=re.IGNORECASE,
)
_PLACEHOLDERS = {"object", "item", "thing", "unknown", "unknown object", "unknown item", "none"}


def class_key(text: str) -> str:
    phrase = " ".join(text.casefold().replace("_", " ").replace("-", " ").strip(" .").split())
    phrase = re.sub(r"^(?:a|an|the) ", "", phrase)
    noun = _MENTION.fullmatch(phrase)
    if noun:
        phrase = re.sub(rf"^(?:(?:{_DESCRIBERS}) )+", "", phrase)
    else:
        phrase = re.sub(r"^(?:(?:small|tiny|little) )+", "", phrase)
    return _CLASS_ALIASES.get(phrase, phrase)


def visible_phrase(text: str) -> bool:
    key = class_key(text)
    return bool(key and key not in _PLACEHOLDERS and not _UNCERTAIN.search(text))


@dataclass(frozen=True)
class SmallCandidate:
    label: str
    parent: str | None
    source: str


def collect_candidates(scene: SceneAnalysis) -> list[SmallCandidate]:
    candidates: list[SmallCandidate] = []
    ui_classes = {class_key(ui) for ui in scene.ui_objects}

    def remember(candidate: SmallCandidate) -> None:
        label = candidate.label.strip().lower().rstrip(".")
        if not visible_phrase(label) or class_key(label) in ui_classes:
            return
        key = class_key(label)
        for index, previous in enumerate(candidates):
            if class_key(previous.label) != key:
                continue
            if previous.parent and candidate.parent and class_key(previous.parent) != class_key(candidate.parent):
                continue
            descriptive = len(label) > len(previous.label)
            candidates[index] = SmallCandidate(label if descriptive else previous.label, previous.parent or candidate.parent,
                                               candidate.source if descriptive else previous.source)
            return
        candidates.append(SmallCandidate(label, candidate.parent, candidate.source))

    for hint in scene.small_objects:
        remember(SmallCandidate(hint.label, hint.parent, "small_objects"))
    sources = (("foreground_objects", scene.foreground_objects), ("scene_description", [scene.scene_description]))
    for source, texts in sources:
        for text in texts:
            for clause in re.split(r"[.,;!?]", text.casefold()):
                if _UNCERTAIN.search(clause) or re.search(r"\b(?:inventory|hud|currency|find|use)\b", clause):
                    continue
                for match in _MENTION.finditer(clause):
                    parent = _PARENT.match(clause[match.end():])
                    name = re.split(r"\b(?:with|and|near|at|which|that)\b", parent[1])[0].strip() if parent else None
                    remember(SmallCandidate(match[1], name, source))
    return candidates


def tile_regions(region: PixelBox) -> list[PixelBox]:
    """Sweep overlapping windows around a localized parent or the scene focus."""
    x1, y1, x2, y2 = region
    width, height = x2 - x1, y2 - y1
    # Two rows and three columns, with intrinsic overlap before crop padding.
    return list(dict.fromkeys(
        (x1 + int(x * width), y1 + int(y * height), x1 + round((x + 0.50) * width), y1 + round((y + 0.65) * height))
        for y in (0.0, 0.35) for x in (0.0, 0.25, 0.50)
        if width >= 8 and height >= 8
    ))
