"""Reusable plan templates (Member 5), e.g. 'open container -> take item -> use item'."""

from __future__ import annotations

TEMPLATES: dict[str, list[str]] = {
    "unlock": ["find_key", "use_key"],
}
