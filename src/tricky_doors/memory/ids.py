"""Stable identifiers so the same thing gets the same key across steps and runs."""

from __future__ import annotations


def target_key(scene_id: str, hotspot_id: str) -> str:
    return f"{scene_id}/{hotspot_id}"


def context_sig(inventory: list[str], target_state: str | None) -> str:
    """Signature of "what could make a failed attempt succeed now"."""
    return f"inv={','.join(sorted(inventory))}|state={target_state or '-'}"
