"""Name the visible contents of inventory slots without participating in identity matching."""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from hashlib import blake2s
from time import perf_counter

from PIL import Image, ImageChops

from .qwen3 import Qwen3Analyzer
from .scene_analysis import _CODE_FENCE
from .small_objects import visible_phrase

MAX_CROPS = 7
MAX_CROP_EDGE = 112
MAX_NEW_TOKENS = 160
_CACHE_SIZE = 256
_MAX_PIXEL_NOISE = 3
_NAME = re.compile(r"[a-z][a-z0-9-]*(?: [a-z0-9][a-z0-9-]*){0,3}")
_NON_ITEM = re.compile(r"\b(?:empty|icon|slot|unclear|unidentified|indeterminate|uncertain|ignore|tap|press|answer|use)\b")
PROMPT = """Each image is one game inventory slot, numbered from 1 in the order shown.
Name only the visible item in each crop. Use a short English noun phrase (one to four words).
Ignore slot borders, highlights, stack counts and text. Use null for empty, blurry or ambiguous icons.
Never guess a purpose, source or hidden detail. Return only JSON as [[1,"short name"],[2,null],...],
with exactly one numbered row per input image."""


def _parse_labels(raw: str, count: int) -> list[str | None]:
    fence = _CODE_FENCE.fullmatch(raw.strip())
    if fence and fence["language"].lower() in {"", "json"}:
        raw = fence["body"]
    rows = json.loads(raw)
    if not isinstance(rows, list):
        raise ValueError("Expected an array of numbered inventory labels")
    labels: list[str | None] = [None] * count
    seen: set[int] = set()
    for row in rows:
        if not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int or not 1 <= row[0] <= count:
            continue
        index, label = row
        if index in seen:
            labels[index - 1] = None
            continue
        seen.add(index)
        if isinstance(label, str):
            name = " ".join(label.lower().split())
            if len(name) <= 40 and _NAME.fullmatch(name) and not _NON_ITEM.search(name) and visible_phrase(name):
                labels[index - 1] = name
    return labels


class InventoryLabeler:
    def __init__(self) -> None:
        self._cache: OrderedDict[tuple[str, str], tuple[Image.Image, str | None]] = OrderedDict()

    def recognize(self, crops: dict[str, Image.Image], analyzer: Qwen3Analyzer) -> tuple[dict[str, str | None], dict]:
        labels: dict[str, str | None] = {}
        pending: dict[str, Image.Image] = {}
        keys = {}
        samples = {}
        # An exact visual match can share name evidence, never identity. This also covers
        # duplicate-looking slots that get fresh provisional IDs when the HUD reappears.
        by_crop = {fingerprint: label for (_, fingerprint), (_, label) in self._cache.items()}
        last_by_id = {key[0]: key for key in self._cache}
        hits = 0
        for item_id, crop in crops.items():
            image = crop.convert("RGB")
            pixels = image.resize((32, 32), Image.Resampling.LANCZOS)
            fingerprint = blake2s(pixels.tobytes(), digest_size=16).hexdigest()
            key = keys[item_id] = (item_id, fingerprint)
            samples[item_id] = pixels
            if key in self._cache:
                labels[item_id] = self._cache[key][1]
                hits += 1
            elif fingerprint in by_crop:
                labels[item_id] = by_crop[fingerprint]
                hits += 1
            elif (prior := last_by_id.get(item_id)) is not None and max(
                high for _, high in ImageChops.difference(pixels, self._cache[prior][0]).getextrema()
            ) <= _MAX_PIXEL_NOISE:
                # Keep the original sample as the comparison anchor so small drift cannot accumulate.
                keys[item_id] = prior
                samples[item_id], labels[item_id] = self._cache[prior]
                hits += 1
            elif fingerprint not in pending:
                image.thumbnail((MAX_CROP_EDGE, MAX_CROP_EDGE), Image.Resampling.LANCZOS)
                pending[fingerprint] = image

        attempt = {"invoked": False, "crops": min(MAX_CROPS, len(pending))}
        if pending:
            batch = tuple(pending)[:MAX_CROPS]
            started = perf_counter()
            try:
                raw = analyzer.generate(tuple(pending[key] for key in batch), PROMPT, MAX_NEW_TOKENS, attempt)
                by_crop.update(zip(batch, _parse_labels(raw, len(batch)), strict=True))
            except Exception as exc:
                # Labeling is advisory. A failed batch leaves the usable inventory and IDs intact.
                attempt["error"] = type(exc).__name__
            finally:
                attempt["seconds"] = perf_counter() - started

        for item_id, key in keys.items():
            label = labels.setdefault(item_id, by_crop.get(key[1]))
            self._cache[key] = (samples[item_id], label)
            self._cache.move_to_end(key)
            if len(self._cache) > _CACHE_SIZE:
                self._cache.popitem(last=False)
        return labels, {"cache_hits": hits, "labeled": sum(label is not None for label in labels.values()),
                        "unknown": sum(label is None for label in labels.values()), "attempt": attempt}
