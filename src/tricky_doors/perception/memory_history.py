"""Feed the world model's hotspot boxes back to perception, so a re-detected object keeps its id.

Without this, the model perceiver names every detection anew in each frame, so memory, the
verifier, the planner and the logs see a different id for the same object on the same screen.
``ModelPerceiver`` already matches detections against a caller-owned history
(``hotspot_history_provider``); the world model is that owner.

Memory hands over plain JSON-ready data (``WorldModel.hotspot_tracks`` / ``hotspot_snapshot``),
one track per hotspot: ``{"id", "kind", "label", "boxes": [[clock, [x1, y1, x2, y2]], ...]}``,
oldest box first, where ``clock`` counts observations across episodes. This module turns it into
the ``HotspotHistoryInput`` that ``match_hotspots`` expects. The same code runs next to the agent
(local model perceiver) and on the remote perception server (tracks sent over ``/history``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .hotspot_history import (
    HotspotContext,
    HotspotFrame,
    HotspotHistory,
    HotspotHistoryInput,
    HotspotHistoryProvider,
    HotspotHistoryQuery,
    HotspotSample,
)

# One context for everything memory hands over: memory does not track viewpoints or scene states,
# and the scene id is already part of the context.
VIEWPOINT = STATE = "memory"

# scene_id -> (tracks of that scene, memory clock), or None when memory has nothing to say
TrackSource = Callable[[str], "tuple[Sequence[Mapping[str, Any]], int] | None"]


def history_input(
    query: HotspotHistoryQuery, tracks: Sequence[Mapping[str, Any]], clock: int,
) -> HotspotHistoryInput | None:
    """Memory tracks of ``query.scene_id`` as matcher input; None if none of them is usable.

    The frame being perceived is the next observation memory will see, so its step is ``clock + 1``
    and every remembered box is strictly older. Boxes that do not fit the current screen (rotation,
    another device) are skipped rather than failing the frame.
    """
    context = HotspotContext(query.scene_id, VIEWPOINT, STATE)
    session_step = clock + 1
    records = []
    for track in tracks:
        samples = []
        for seen, box in track.get("boxes", ()):
            if not 0 <= int(seen) < session_step:
                continue
            try:
                frame = HotspotFrame(context, query.geometry, int(seen))
                samples.append(HotspotSample(frame, tuple(box), track.get("kind") or "unknown", track.get("label")))
            except (TypeError, ValueError):
                continue
        if not samples:
            continue
        *previous, current = samples
        try:
            records.append(HotspotHistory(str(track["id"]), current, tuple(previous)))
        except (KeyError, ValueError):
            continue
    return HotspotHistoryInput(context, tuple(records), session_step) if records else None


def provider(source: TrackSource) -> HotspotHistoryProvider:
    """A ``hotspot_history_provider`` that asks ``source`` for the queried scene's tracks."""

    def supply(query: HotspotHistoryQuery) -> HotspotHistoryInput | None:
        got = source(query.scene_id)
        if got is None:
            return None
        tracks, clock = got
        return history_input(query, tracks, clock)

    return supply


def snapshot_provider(snapshot: Mapping[str, Any]) -> HotspotHistoryProvider:
    """Provider over a whole ``WorldModel.hotspot_snapshot()`` (what a remote client sends)."""
    scenes: Mapping[str, Sequence[Mapping[str, Any]]] = snapshot.get("scenes") or {}
    clock = int(snapshot.get("clock") or 0)
    return provider(lambda scene_id: (scenes.get(scene_id, ()), clock))
