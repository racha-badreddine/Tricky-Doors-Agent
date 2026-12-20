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
MAX_NEW_TOKENS = 224
_CACHE_SIZE = 256
_RETRY_DELAYS = (2, 4)
_MAX_PIXEL_NOISE = 3
_NAME = re.compile(r"[a-z][a-z0-9-]*(?: [a-z0-9][a-z0-9-]*){0,3}")
_NON_ITEM = re.compile(
    r"\b(?:empty|icon|slot|unclear|unidentified|indeterminate|uncertain|ignore|tap|press|answer|use|"
    r"image|photo|screenshot|inventory|json|error|sorry|this|here|there)\b"
)
_PLAIN_NON_ITEM = re.compile(r"\b(?:i|the|is|are|has|have|see|shows?|looks?|label|unknown|null|none|hello|thanks)\b")
_INCOMPLETE_NAME = {"a", "an", "the", "with", "and", "of", "for", "or", "to", "in", "on"}
PROMPT = """Each image is one game inventory slot, numbered from 1 in the order shown.
Name only the visible item in each crop. Use a short English noun phrase (one to four words).
Ignore slot borders, highlights and stack counts. Use null for empty, blurry or ambiguous icons.
Never guess a purpose, source or hidden detail. Return only JSON as [[1,"short name"],[2,null],...],
with exactly one numbered row per input image."""


def normalize_inventory_name(label: str) -> str | None:
    name = " ".join(label.lower().split())
    if (len(name) <= 40 and _NAME.fullmatch(name) and not _NON_ITEM.search(name)
            and name.rsplit(" ", 1)[-1] not in _INCOMPLETE_NAME and visible_phrase(name)):
        return name
    return None


def _parse_labels(raw: str, count: int) -> dict[int, str | None]:
    fence = _CODE_FENCE.fullmatch(raw.strip())
    if fence and fence["language"].lower() in {"", "json"}:
        raw = fence["body"]
    try:
        rows = json.loads(raw)
    except json.JSONDecodeError as error:
        # Python versions flag either the extra comma or the closing bracket.
        end = error.pos + (raw[error.pos:error.pos + 1] == ",")
        prefix, suffix = raw[:end].rstrip(" \t\r\n"), raw[end:]
        if prefix.endswith(",") and suffix.lstrip(" \t\r\n").startswith("]"):
            # Repair only the trailing comma at the reported error.
            # Parse the whole reply again so truncated arrays and extra output still fail.
            rows = json.loads(prefix[:-1] + suffix)
        else:
            plain = raw.strip()
            if not fence and count == 1 and len(plain.splitlines()) == 1 and not _PLAIN_NON_ITEM.search(plain):
                if name := normalize_inventory_name(plain):
                    return {0: name}
            raise
    if not isinstance(rows, list):
        raise ValueError("Expected an array of numbered inventory labels")
    labels: dict[int, str | None] = {}
    seen: set[int] = set()
    for row in rows:
        if not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int or not 1 <= row[0] <= count:
            continue
        index, label = row
        if index in seen:
            labels.pop(index - 1, None)
            continue
        seen.add(index)
        if label is None:
            labels[index - 1] = None
        elif isinstance(label, str) and (name := normalize_inventory_name(label)):
            labels[index - 1] = name
    if not labels:
        raise ValueError("No usable inventory label rows")
    return labels


class InventoryLabeler:
    def __init__(self) -> None:
        self._cache: OrderedDict[tuple[str, str], tuple[Image.Image, str | None]] = OrderedDict()
        self._retries: OrderedDict[str, tuple[int, int]] = OrderedDict()
        self._observation = 0

    def recognize(self, crops: dict[str, Image.Image], analyzer: Qwen3Analyzer) -> tuple[dict[str, str | None], dict]:
        labels: dict[str, str | None] = {}
        pending: dict[str, Image.Image] = {}
        waiting: dict[str, list[str]] = {}
        keys = {}
        samples = {}
        # An exact visual match can share name evidence, never identity. This also covers
        # duplicate-looking slots that get fresh provisional IDs when the HUD reappears.
        by_crop = {fingerprint: label for (_, fingerprint), (_, label) in self._cache.items()}
        last_by_id = {key[0]: key for key in self._cache}
        hits = 0
        deferred = 0
        self._observation += 1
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
            else:
                failures, next_observation = self._retries.get(item_id, (0, 0))
                if failures > len(_RETRY_DELAYS) or self._observation < next_observation:
                    deferred += 1
                    continue
                waiting.setdefault(fingerprint, []).append(item_id)
                if fingerprint not in pending:
                    image.thumbnail((MAX_CROP_EDGE, MAX_CROP_EDGE), Image.Resampling.LANCZOS)
                    pending[fingerprint] = image

        attempt = {"invoked": False, "crops": min(MAX_CROPS, len(pending)), "max_new_tokens": MAX_NEW_TOKENS}
        if pending:
            batch = tuple(pending)[:MAX_CROPS]
            started = perf_counter()
            try:
                raw = analyzer.generate(tuple(pending[key] for key in batch), PROMPT, MAX_NEW_TOKENS, attempt)
                attempt["raw_response"] = raw[:2048]
                if attempt.get("output_limit_reached"):
                    raise ValueError("Inventory generation reached its output budget")
                parsed = _parse_labels(raw, len(batch))
                by_crop.update((batch[index], label) for index, label in parsed.items())
            except Exception as exc:
                # Labeling is advisory. A failed batch leaves the usable inventory and IDs intact.
                attempt["error"] = type(exc).__name__
            finally:
                attempt["seconds"] = perf_counter() - started
            for fingerprint in batch:
                if fingerprint not in by_crop:
                    for item_id in waiting[fingerprint]:
                        failures = self._retries.get(item_id, (0, 0))[0] + 1
                        delay = _RETRY_DELAYS[min(failures - 1, len(_RETRY_DELAYS) - 1)]
                        self._retries[item_id] = (failures, self._observation + delay)
                        self._retries.move_to_end(item_id)
                        if len(self._retries) > _CACHE_SIZE:
                            self._retries.popitem(last=False)

        for item_id, key in keys.items():
            if item_id not in labels and key[1] not in by_crop:
                labels[item_id] = None
                continue
            label = labels.setdefault(item_id, by_crop.get(key[1]))
            self._retries.pop(item_id, None)
            self._cache[key] = (samples[item_id], label)
            self._cache.move_to_end(key)
            if len(self._cache) > _CACHE_SIZE:
                self._cache.popitem(last=False)
        labeled = sum(label is not None for label in labels.values())
        return labels, {"cache_hits": hits, "deferred": deferred, "labeled": labeled,
                        "unknown": len(labels) - labeled, "attempt": attempt}
