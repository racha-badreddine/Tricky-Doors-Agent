"""CPU OCR for the centered Tricky Doors message strip."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from os import environ
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from tricky_doors.contracts.text_feedback import VisibleGameText

if TYPE_CHECKING:
    from tricky_doors.core.config import TextFeedbackCfg

ReadStatus = Literal["read", "clear", "unreadable", "backend_unavailable"]


@dataclass(frozen=True)
class StripRead:
    status: ReadStatus
    message: VisibleGameText | None = None
    detail: str | None = None


class StripOCR:
    def __init__(self, config: TextFeedbackCfg) -> None:
        self.cfg = config
        self._api = None
        self._unavailable = False

    def _open_backend(self) -> None:
        if self._api is not None or self._unavailable:
            return
        try:
            from tesserocr import OEM, PSM, PyTessBaseAPI  # noqa: PLC0415 (optional local dependency)

            tessdata = self.cfg.tessdata or environ.get("TESSDATA_PREFIX")
            options = {"path": tessdata} if tessdata else {}
            self._api = PyTessBaseAPI(lang=self.cfg.language, oem=OEM.LSTM_ONLY, psm=PSM.SINGLE_BLOCK, **options)
        except (ImportError, OSError, RuntimeError, ValueError):
            self._unavailable = True

    def preflight(self) -> str:
        """Open the OCR backend now; raise when it cannot load (21 Dec run 081436: after a PC restart
        TESSDATA_PREFIX was not set, every read said ``backend_unavailable`` and the agent ran 250 steps without
        the game's replies)."""
        self._open_backend()
        if self._api is None:
            raise RuntimeError("tesserocr could not load (set TESSDATA_PREFIX to the folder with "
                               f"{self.cfg.language}.traineddata, or text_feedback.tessdata in the config)")
        where = self.cfg.tessdata or environ.get("TESSDATA_PREFIX") or "default tessdata"
        return f"tesserocr ready ({self.cfg.language}, {where})"

    def read(self, frame: object) -> StripRead:
        """Distinguish a clear strip from an uncertain read, including missing dependencies."""
        self._open_backend()
        if self._api is None:
            return StripRead("backend_unavailable")
        try:
            return self._read(frame)
        except ImportError:
            self._unavailable = True
            return StripRead("backend_unavailable")
        except Exception as exc:  # noqa: BLE001 (optional OCR must not terminate a phone run)
            return StripRead("unreadable", detail=type(exc).__name__)

    def _read(self, frame: object) -> StripRead:
        from PIL import Image  # noqa: PLC0415 (optional local dependency)

        if isinstance(frame, (bytes, Path)):
            with Image.open(BytesIO(frame) if isinstance(frame, bytes) else frame) as image:
                return self._read(image)
        if not isinstance(frame, Image.Image) or not 2.14 <= frame.width / frame.height <= 2.24:
            return StripRead("unreadable")

        region = tuple(
            round(edge * side) for edge, side in zip(self.cfg.region, (*frame.size, *frame.size), strict=True)
        )
        return self._read_region(frame, region, center=frame.width / 2)

    def read_region(self, frame, region, *, center: float) -> StripRead:
        """Reuse the same OCR backend and confidence gates for a detected tooltip."""
        self._open_backend()
        if self._api is None:
            return StripRead("backend_unavailable")
        return self._read_region(frame, region, center=center)

    def _read_region(self, frame, region, *, center: float) -> StripRead:
        import cv2  # noqa: PLC0415 (optional local dependency)
        import numpy as np  # noqa: PLC0415 (optional local dependency)
        from PIL import Image, ImageOps  # noqa: PLC0415 (optional local dependency)
        from tesserocr import RIL  # noqa: PLC0415 (optional local dependency)

        left, top, right, bottom = region
        crop = frame.crop((left, top, right, bottom)).convert("RGB")
        gray = np.asarray(ImageOps.grayscale(crop))
        # The game renders near-white glyphs, including over a partially transparent banner.
        red, green, blue = map(np.asarray, crop.split())
        bright = (gray >= self.cfg.min_luma) & (
            np.maximum(np.maximum(red, green), blue) - np.minimum(np.minimum(red, green), blue) <= 40
        )
        if not bright.any():
            return StripRead("clear")
        if bright.mean() > 0.28:
            return StripRead("unreadable")

        # Remove bright connected shapes whose dimensions are inconsistent with the strip's glyphs.
        _, labels, stats, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8), connectivity=8)
        _, _, widths, heights, areas = stats.T
        glyphs = (heights >= 2 * frame.height / 720) & (heights <= 0.042 * frame.height)
        glyphs &= (widths <= 0.06 * frame.height) & (areas >= 3 * (frame.height / 720) ** 2)
        glyphs[0] = False
        if glyphs.sum() < 3:
            return StripRead("clear")
        # Invert for black-on-white OCR and retain grayscale antialiasing near the threshold.
        levels = np.where(glyphs[labels], 255 - gray, 255).astype(np.uint8)
        padded = ImageOps.expand(Image.fromarray(levels), border=8, fill=255)
        self._api.SetImage(padded.resize((padded.width * 2, padded.height * 2), Image.Resampling.LANCZOS))
        self._api.SetSourceResolution(150)
        if not self._api.Recognize(timeout=self.cfg.recognition_timeout_ms):
            return StripRead("unreadable", detail="recognition_failed_or_timed_out")
        raw = self._api.GetUTF8Text() or ""
        text = "\n".join(line.strip() for line in raw.splitlines() if line.strip())
        confidences = self._api.AllWordConfidences()
        iterator = self._api.GetIterator()
        boxes = []
        while iterator is not None:
            if box := iterator.BoundingBox(RIL.WORD):
                boxes.append(box)
            if not iterator.Next(RIL.WORD):
                break
        if not boxes or not confidences or not 3 <= len(text) <= 500:
            return StripRead("unreadable" if bright.mean() > 0.008 else "clear")
        confidence = sum(confidences) / (100 * len(confidences))
        if ("\ufffd" in text or confidence < self.cfg.min_confidence
                or min(confidences) < self.cfg.min_word_confidence * 100):
            return StripRead("unreadable")

        x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
        bbox = (left + x1 // 2 - 8, top + y1 // 2 - 8, left + (x2 + 1) // 2 - 8, top + (y2 + 1) // 2 - 8)
        center_x = (bbox[0] + bbox[2]) / 2
        if (abs(center_x - center) > 0.07 * frame.width or sum(char.isalpha() for char in text) < 3
                or bbox[0] <= left + 1 or bbox[2] >= right - 1 or bbox[3] >= bottom - 1):
            return StripRead("unreadable")
        return StripRead("read", VisibleGameText(text=text, confidence=confidence, bbox=bbox))
