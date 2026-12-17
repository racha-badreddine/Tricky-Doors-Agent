"""Describe visible puzzle structure independently of game-state extraction."""

from __future__ import annotations

import re

from .scene_analysis import SceneAnalysis
from .small_objects import visible_phrase

_PATTERNS = {
    "keypad": re.compile(r"\b(?:keypad|numeric pad|number pad)\b"),
    "chessboard": re.compile(r"\b(?:chessboard|chess board|chess pieces)\b"),
    "pipe_network": re.compile(r"\b(?:pipe network|pipe puzzle|pipe rotation|pipes and valves)\b"),
}


def inspect_puzzle_type(scene: SceneAnalysis) -> tuple[str, list[str]]:
    evidence = list(scene.foreground_objects)
    if scene.grid:
        evidence.append(scene.grid.panel_label)
    families = {}
    for family, pattern in _PATTERNS.items():
        matched = [phrase for phrase in evidence if visible_phrase(phrase) and pattern.search(phrase.casefold())]
        if matched:
            families[family] = list(dict.fromkeys(matched))
    if len(families) == 1:
        return next(iter(families.items()))
    return "unknown", [phrase for matched in families.values() for phrase in matched]


_SOLVER_PATTERNS = {
    "queens": re.compile(r"\b(?:queens puzzle|n[- ]queens|non[- ]attacking queens|place (?:the )?queens)\b"),
    "sliding": re.compile(r"\b(?:sliding[- ](?:tile|number)s?|numbered[- ]tile puzzle|(?:8|eight)[- ]puzzle)\b"),
    "color_region_queens": re.compile(r"\b(?:colou?r[- ]region queens|queens(?: puzzle| board)? with colou?red regions)\b"),
    "color_chip_placement": re.compile(r"\bcolou?red[- ]chip (?:board|placement|puzzle)\b"),
}

_SLIDING_BLOCK = re.compile(
    r"\b(?:sliding[- ]blocks?|block[- ]escape(?: puzzle)?|unblock(?:ing)? puzzle|"
    r"movable rectangular blocks?|rush[- ]hour(?:[- ]style)? puzzle)\b", re.IGNORECASE,
)


def sliding_block_phrases(phrases: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(text for text in phrases if visible_phrase(text) and _SLIDING_BLOCK.search(text)))


def inspect_solver_puzzle_type(scene: SceneAnalysis) -> tuple[str, list[str]]:
    """Keep explicit solver-family cues separate from legacy layout scoring."""
    if scene.view_type not in {"puzzle", "close_up"}:
        return "unknown", []
    text = [*scene.foreground_objects, scene.scene_description]
    if scene.grid:
        text.append(scene.grid.panel_label)
    candidates = {kind: [phrase for phrase in text if visible_phrase(phrase) and pattern.search(phrase.casefold())]
                  for kind, pattern in _SOLVER_PATTERNS.items()}
    region_cues = candidates["color_region_queens"]
    if candidates["queens"]:
        region_cues.extend(phrase for phrase in text if re.search(r"\bcolou?red regions\b", phrase, re.IGNORECASE))
    if region_cues:
        return "color_region_queens", list(dict.fromkeys(region_cues))
    found = {kind: evidence for kind, evidence in candidates.items() if evidence}
    if len(found) == 1:
        return next(iter(found.items()))
    return "unknown", [phrase for phrases in found.values() for phrase in phrases]
