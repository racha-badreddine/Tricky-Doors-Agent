"""Stable identifiers so the same thing gets the same key across steps and runs."""

from __future__ import annotations


def target_key(scene_id: str, hotspot_id: str) -> str:
    return f"{scene_id}/{hotspot_id}"


def context_sig(inventory: list[str], target_state: str | None) -> str:
    """Signature of "what could make a failed attempt succeed now"."""
    return f"inv={','.join(sorted(inventory))}|state={target_state or '-'}"


# A tap at a point, not on a box (a sweep cell on a blind screen): "-" in attempts. Its transition is also kept
# per point, "-@x,y", so every close-up such taps found stays reachable (21 Dec run 153557: five close-ups of the
# room, one "room/-" edge, overwritten by each new one, and BACK presses share it too).
POINT_PREFIX = "-@"


def point_target(xy: tuple[int, int] | list[int]) -> str:
    return f"{POINT_PREFIX}{int(xy[0])},{int(xy[1])}"


def is_point_target(hotspot_id: str) -> bool:
    """The id is no hotspot: "-" (untargeted) or a tapped point ("-@x,y")."""
    return hotspot_id == "-" or hotspot_id.startswith(POINT_PREFIX)


def point_of(hotspot_id: str) -> tuple[int, int] | None:
    if not hotspot_id.startswith(POINT_PREFIX):
        return None
    try:
        x, y = hotspot_id[len(POINT_PREFIX):].split(",")
        return int(x), int(y)
    except ValueError:
        return None
