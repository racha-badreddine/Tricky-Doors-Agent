"""Vision-language model calls (Member 1): scene description, puzzle-kind classification, symbol reading.

Keep prompts in this file, cap calls with the budget in the config, and return structured data.
"""

from __future__ import annotations

from typing import Any


def classify_puzzle(frame: Any) -> str | None:
    raise NotImplementedError("Member 1: return 'queens' | 'sliding' | ... | None")
