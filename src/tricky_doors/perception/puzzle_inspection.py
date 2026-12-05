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
