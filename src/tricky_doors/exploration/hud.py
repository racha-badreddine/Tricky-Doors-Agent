"""Keep exploration off HUD controls by position, not only by label (Member 3).

Perception may give a HUD element a wrong label (a live run tapped the hint counter as a
"small light switch"), so ``blocked_keywords`` alone is not enough. Two position rules:

a. A hotspot covered by a HUD control (``kind == "ui"``, a blocked keyword, a back control or a
   known HUD label) is part of the HUD.
b. A hotspot whose centre lies in the bottom HUD strip (the menu / hint / back row) is part of the HUD.

``Observation`` carries no screen size and ``exploration`` does not import ``perception``, so the
strip is estimated from the controls on screen: at least ``hud_strip_min_controls`` strip controls
in one row, with no hotspot below that row. Without such a row, rule (b) is off and only (a) applies.

The back control itself is never removed: exploration and navigation still use it.
Everything here reads the current hotspot list of a scene only, so it holds under new ids too.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from tricky_doors.contracts.observation import Hotspot

# Merged into scoring.DEFAULTS (ExploreSkill options) and candidates.DEFAULTS.
HUD_DEFAULTS: dict[str, Any] = {
    # Whole labels (case and "_" ignored) of HUD controls, mirroring Member 1's HUD vocabulary.
    "hud_labels": [
        "menu", "menu button", "hint", "hint button", "back", "back button", "currency", "currency hud",
        "currency counter", "coin counter", "currency plus", "hud buttons", "game overlay buttons",
        "inventory", "inventory strip", "inventory bar", "inventory tray", "inventory icon", "inventory item",
    ],
    # Rule (a): share of a hotspot's own box covered by one HUD control that makes it HUD.
    "hud_overlap": 0.2,
    # Rule (b): label/id tokens of the controls that form the bottom HUD row.
    "hud_strip_labels": ["menu", "hint", "back"],
    "hud_strip_min_controls": 2,    # fewer strip controls in one row: rule (b) is off
    "hud_strip_margin": 0,          # px above the row's top edge that still count as strip
}

_SPLIT = re.compile(r"[^0-9a-z]+")
Box = tuple[int, int, int, int]


def _tokens(text: str | None) -> list[str]:
    return [t for t in _SPLIT.split((text or "").casefold()) if t]


def _norm(text: str | None) -> str:
    return " ".join(_tokens(text))


def _area(b: Box) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _covered(inner: Box, outer: Box) -> float:
    """Share of ``inner``'s area that ``outer`` covers (0 for an empty box)."""
    w = min(inner[2], outer[2]) - max(inner[0], outer[0])
    h = min(inner[3], outer[3]) - max(inner[1], outer[1])
    area = _area(inner)
    return (w * h) / area if w > 0 and h > 0 and area else 0.0


def is_blocked(h: Hotspot, opts: Mapping[str, Any]) -> bool:
    """Block passive HUD and controls matched by a keyword in the id or label."""
    text = f"{h.id} {h.label or ''}".casefold()
    return (h.kind == "ui" and h.state == "passive") or any(
        str(word).casefold() in text for word in opts["blocked_keywords"]
    )


def is_back(h: Hotspot) -> bool:
    names = {(h.label or "").casefold().strip(), h.id.casefold()}
    return bool(names & {"back", "back button"}) or h.id.casefold().startswith("back_")


def is_hud_control(h: Hotspot, opts: Mapping[str, Any]) -> bool:
    """A HUD control by kind or text: ``ui``, a blocked keyword, a back control or a HUD label."""
    labels = {_norm(x) for x in opts["hud_labels"]}
    return h.kind == "ui" or is_blocked(h, opts) or is_back(h) or _norm(h.label) in labels


def strip_top(hotspots: Sequence[Hotspot], opts: Mapping[str, Any]) -> int | None:
    """Top y of the bottom HUD strip, or None when the controls on screen do not show one.

    The row is the lowest strip control (menu / hint / back) and every strip control whose vertical
    span overlaps it. It counts only with ``hud_strip_min_controls`` controls and nothing below it.
    """
    words = {str(w).casefold() for w in opts["hud_strip_labels"]}
    controls = [
        h for h in hotspots
        if is_hud_control(h, opts) and words & set(_tokens(h.label) + _tokens(h.id))
    ]
    if not controls:
        return None
    low = max(controls, key=lambda h: (h.bbox[1] + h.bbox[3], h.bbox[3]))
    row = [h for h in controls if h.bbox[1] < low.bbox[3] and low.bbox[1] < h.bbox[3]]
    if len(row) < int(opts["hud_strip_min_controls"]):
        return None
    bottom = max(h.bbox[3] for h in row)
    if any(h.bbox[1] >= bottom for h in hotspots):
        return None                     # something lies below the row: it is not the bottom strip
    return min(h.bbox[1] for h in row) - int(opts["hud_strip_margin"])


def hud_hits(hotspots: Sequence[Hotspot], opts: Mapping[str, Any]) -> set[str]:
    """Ids of hotspots that are HUD by position (rules a and b). Back controls are never included."""
    controls = [h for h in hotspots if is_hud_control(h, opts)]
    top = strip_top(hotspots, opts)
    limit = float(opts["hud_overlap"])
    out: set[str] = set()
    for h in hotspots:
        if is_back(h):
            continue
        if top is not None and (h.bbox[1] + h.bbox[3]) / 2 >= top:
            out.add(h.id)
        elif any(c is not h and _covered(h.bbox, c.bbox) >= limit for c in controls):
            out.add(h.id)
    return out
