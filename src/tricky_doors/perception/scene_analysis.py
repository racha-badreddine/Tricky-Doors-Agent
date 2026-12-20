"""Structured semantics for screenshot analysis before box grounding."""

from __future__ import annotations

import json
import re
from typing import Literal, Protocol

from PIL.Image import Image
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from .model_backend import Detection


class GridHint(BaseModel):
    rows: Literal[3]
    columns: Literal[3]
    panel_label: str = Field(min_length=1)
    cell_label: str = Field(min_length=1)


class SmallObjectHint(BaseModel):
    label: str = Field(min_length=1)
    parent: str | None = None


class SceneAnalysis(BaseModel):
    scene_description: str = Field(min_length=1)
    view_type: Literal["room", "close_up", "puzzle"]
    foreground_region: tuple[int, int, int, int] | None = None
    foreground_objects: list[str] = Field(default_factory=list)
    background_objects: list[str] = Field(default_factory=list)
    ui_objects: list[str] = Field(default_factory=list)
    puzzle_hints: list[str] = Field(default_factory=list)
    possible_interaction_targets: list[str] = Field(default_factory=list)
    small_objects: list[SmallObjectHint] = Field(default_factory=list)
    grid: GridHint | None = None
    foreground_region_invalid: bool = False
    qwen_scene_attempts: list[dict] = Field(default_factory=list, exclude=True)
    collectible_boxes: object = Field(default=None, exclude=True)
    actionable_boxes: object = Field(default=None, exclude=True)
    direct_groundings: tuple[Detection, ...] = Field(default=(), exclude=True)
    direct_grounding_audit: dict = Field(default_factory=dict, exclude=True)

    @field_validator("foreground_objects", "background_objects", "ui_objects", "puzzle_hints",
                     "possible_interaction_targets", mode="before")
    @classmethod
    def normalize_phrase_list(cls, value: object) -> list[str]:
        entries = value if isinstance(value, list) else [value]
        phrases = (item.get("label") if isinstance(item, dict) else item for item in entries)
        return [phrase.strip() for phrase in phrases if isinstance(phrase, str) and phrase.strip()]

    @field_validator("small_objects", mode="before")
    @classmethod
    def normalize_small_objects(cls, value: object) -> list:
        if not isinstance(value, list):
            return []
        hints = []
        for item in value:
            if isinstance(item, str) and item.strip():
                hints.append({"label": item.strip()})
            elif isinstance(item, dict) and isinstance(item.get("label"), str) and item["label"].strip():
                parent = item.get("parent")
                hints.append({"label": item["label"].strip(), "parent": parent if isinstance(parent, str) else None})
        return hints

    @field_validator("grid", mode="before")
    @classmethod
    def normalize_optional_grid(cls, value: object) -> GridHint | None:
        if value is not None:
            try:
                return GridHint.model_validate(value)
            except ValueError:
                pass
        return None

    @model_validator(mode="before")
    @classmethod
    def validate_optional_region(cls, data: object) -> object:
        if not isinstance(data, dict) or data.get("foreground_region") is None:
            return data
        region = data["foreground_region"]
        if isinstance(region, (tuple, list)) and len(region) == 4:
            if all(type(edge) is int and 0 <= edge <= 1000 for edge in region):
                x1, y1, x2, y2 = region
                if x1 < x2 and y1 < y2:
                    return data
        return {**data, "foreground_region": None, "foreground_region_invalid": True}


class RecoveredSceneAnalysis(SceneAnalysis):
    """Scene fields whose values survived a cutoff. A missing view is unknown."""

    scene_description: str = ""
    view_type: Literal["room", "close_up", "puzzle"] | None = None


class SceneAnalyzer(Protocol):
    model_id: str
    revision: str | None

    def analyze(self, image: Image) -> SceneAnalysis: ...


class SceneJSONError(ValueError):
    def __init__(self, kind: str, detail: str) -> None:
        super().__init__(f"Qwen response did not contain valid scene JSON ({kind}): {detail}")
        self.kind = kind


_CODE_FENCE = re.compile(
    r"^[ \t]{0,3}(?P<fence>\x60{3,}|~{3,})[ \t]*(?P<language>[\w-]*)[ \t]*\r?\n"
    r"(?P<body>.*?)(?:^[ \t]{0,3}(?P=fence)[ \t]*\r?$|\Z)",
    re.MULTILINE | re.DOTALL,
)
_JSON_START = re.compile(r"[{\[]")
_JSON_DELIMITER = re.compile(r"[{}\[\]]")
_ACTIONABLE_PREFIX = re.compile(r'^\s*\{\s*"actionable_boxes"\s*:\s*\[')


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    value: dict = {}
    for key, item in pairs:
        if key in value:
            raise SceneJSONError("malformed_json", f"duplicate object key {key!r}")
        value[key] = item
    return value


def _reject_constant(value: str) -> None:
    raise SceneJSONError("malformed_json", f"{value} is not a JSON value")


def _skip_whitespace(text: str, start: int) -> int:
    while start < len(text) and text[start] in " \t\n\r":
        start += 1
    return start


def _row_end(text: str, start: int) -> int | None:
    """Find the boundary of a broken object without interpreting braces inside strings."""
    stack: list[str] = []
    quoted = escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "{[":
            stack.append("}" if char == "{" else "]")
        elif char in "}]":
            if not stack or stack.pop() != char:
                return None
            if not stack:
                return index + 1
    return None


def recover_actionable_prefix(text: str, limit: int) -> dict:
    """Decode independent rows of a boxes-first response, including adjacent objects."""
    fence = _CODE_FENCE.fullmatch(text.strip())
    if fence and fence["language"].lower() in {"", "json"}:
        text = fence["body"]
    match = _ACTIONABLE_PREFIX.match(text)
    if match is None:
        return {}

    decoder = json.JSONDecoder(object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    rows: list[object] = []
    position = _skip_whitespace(text, match.end())
    while position < len(text) and text[position] != "]" and len(rows) < limit:
        try:
            row, end = decoder.raw_decode(text, position)
        except (ValueError, RecursionError):
            end = _row_end(text, position) if text[position] == "{" else None
            if end is None:
                break
            row = None
        rows.append(row)
        position = _skip_whitespace(text, end)
        if text[position:position + 1] == ",":
            position = _skip_whitespace(text, position + 1)
        elif text[position:position + 1] != "{":
            break

    fields = {"actionable_boxes": rows}
    if text[position:position + 1] != "]":
        return fields

    # Once the array closes, trailing scene fields can also survive the cutoff.
    position = _skip_whitespace(text, position + 1)
    while text[position:position + 1] == ",":
        try:
            key, end = decoder.raw_decode(text, _skip_whitespace(text, position + 1))
            colon = _skip_whitespace(text, end)
            if not isinstance(key, str) or key in fields:
                return {}
            if colon == len(text):
                break
            if text[colon] != ":":
                return {}
            value, end = decoder.raw_decode(text, _skip_whitespace(text, colon + 1))
        except (ValueError, RecursionError):
            break
        position = _skip_whitespace(text, end)
        # A scalar cut off mid-number can decode as a different number.
        if text[position:position + 1] not in {",", "}"} and type(value) in {int, float}:
            break
        fields[key] = value
    return fields


def parse_analysis(text: str, *, direct_grounding: bool = False, native_grounding: bool = False) -> SceneAnalysis:
    """Decode one scene object, without repairing it or searching inside invalid JSON."""
    fences = list(_CODE_FENCE.finditer(text))
    if fences:
        candidates = [match["body"].strip() for match in fences if match["language"].lower() in {"", "json"}]
        if len(candidates) != 1:
            raise SceneJSONError("invalid_envelope", "expected one JSON code block")
        payload, start = candidates[0], 0
    else:
        payload = text.rstrip()
        opening = _JSON_START.search(payload)
        if opening is None:
            raise SceneJSONError("missing_json", "no JSON object found")
        start = opening.start()

    decoder = json.JSONDecoder(object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    try:
        value, end = decoder.raw_decode(payload, start)
    except json.JSONDecodeError as exc:
        remainder = payload[exc.pos:]
        partial_literal = exc.msg == "Expecting value" and any(
            literal.startswith(remainder) for literal in ("true", "false", "null")
        )
        cutoff = not remainder or partial_literal or exc.msg.startswith("Unterminated string")
        kind = "truncated_json" if cutoff else "malformed_json"
        raise SceneJSONError(kind, str(exc)) from exc
    except SceneJSONError:
        raise
    except (RecursionError, ValueError) as exc:
        raise SceneJSONError("malformed_json", str(exc)) from exc

    trailing = payload[end:].lstrip()
    if (fences and trailing) or trailing.startswith((",", ":")) or _JSON_DELIMITER.search(trailing):
        raise SceneJSONError("invalid_envelope", "unexpected content after the JSON object")
    if not isinstance(value, dict):
        raise SceneJSONError("invalid_schema", "expected a JSON object")
    try:
        # Only the adapter can attach generation diagnostics.
        value.pop("qwen_scene_attempts", None)
        value.pop("direct_groundings", None)
        value.pop("direct_grounding_audit", None)
        if not direct_grounding:
            value.pop("collectible_boxes", None)
        if not native_grounding:
            value.pop("actionable_boxes", None)
        else:
            value.setdefault("scene_description", "Current screen")
        # Reject lone surrogate escapes before writing predictions as UTF-8.
        json.dumps(value, ensure_ascii=False).encode("utf-8")
        return SceneAnalysis.model_validate(value)
    except UnicodeEncodeError as exc:
        raise SceneJSONError("malformed_json", "unpaired Unicode surrogate") from exc
    except ValidationError as exc:
        raise SceneJSONError("invalid_schema", str(exc)) from exc
