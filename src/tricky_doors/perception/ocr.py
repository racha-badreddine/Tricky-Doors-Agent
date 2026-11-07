"""Text reading (Member 1): clue text, codes, item labels. Return strings; memory stores them as clues."""

from __future__ import annotations

from typing import Any


def read_text(frame: Any, region: tuple[int, int, int, int] | None = None) -> list[str]:
    raise NotImplementedError("Member 1: OCR (e.g. pytesseract / easyocr) behind this function")
