"""Typed configuration. One YAML file = one fully specified experiment (B0/B1/B2/...)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DeviceCfg(_Cfg):
    kind: str = "sim"                       # sim | replay | android | <plugin>
    options: dict[str, Any] = Field(default_factory=dict)


class PerceptionCfg(_Cfg):
    kind: str = "sim"                       # sim | null | vision | <plugin>
    options: dict[str, Any] = Field(default_factory=dict)


class LLMCfg(_Cfg):
    kind: str = "none"                      # none | mock | anthropic | <plugin>
    options: dict[str, Any] = Field(default_factory=dict)
    call_budget: int = 0                    # max LLM calls per episode (0 = unlimited)


class RouterCfg(_Cfg):
    kind: str = "rule"                       # rule (B1) | llm (B2) | fixed (B0) | <plugin>
    skill_priority: list[str] = Field(
        default_factory=lambda: ["solve_puzzle", "plan_dependency", "investigate", "explore"]
    )
    fixed_skill: str | None = None
    stuck_skill: str = "explore"
    # LLM router (kind: llm) settings, see strategy/router.py LLMRouter:
    # prompt (rich|basic), reasoning (bool), votes (int), when (always|uncertain)
    options: dict[str, Any] = Field(default_factory=dict)


class ShortTermCfg(_Cfg):
    size: int = Field(default=20, ge=1)     # last N world-model events kept (memory/short_term.py)


class LongTermCfg(_Cfg):
    enabled: bool = False                   # off = no file read or written, behaviour unchanged
    path: str = "memory_store/long_term.json"   # level-independent knowledge (memory/long_term.py)


class MemoryCfg(_Cfg):
    path: str | None = None                 # JSON file; None = in-memory only
    load_on_start: bool = False
    save_on_end: bool = False
    view_max_chars: int = 1500              # size of the memory view fed to the LLM
    short_term: ShortTermCfg = Field(default_factory=ShortTermCfg)
    long_term: LongTermCfg = Field(default_factory=LongTermCfg)
    # Give the perceiver memory's recent hotspot boxes so a re-detected object keeps its id
    # (perceivers with hotspot_history_provider / hotspot_history_source; others ignore it).
    feed_perception: bool = True
    # Observations in a row without a puzzle, in its scene, before it counts as solved.
    puzzle_solved_frames: int = Field(default=2, ge=1)
    # A look with no objects (only HUD) keeps the scene's last objects (memory/world_model.py _set_hotspots) ...
    keep_empty_look: bool = True
    drop_taken: bool = True                 # ... but drops one a plain tap took (it gave an item) ...
    kept_max_attempts: int = Field(default=10, ge=0)   # ... and lets all go after this many attempts on each (0: never)
    # Mean colour of each object's box, measured on the screenshot and kept in memory (stored only, no rule uses it)
    record_colors: bool = True


class RunCfg(_Cfg):
    seed: int = 0
    max_steps: int = 200
    stuck_after: int = 12                   # steps without new info before STUCK event
    log_dir: str = "runs"
    perception_retries: int = 3             # failed screenshots/perceptions in a row before the run ends
    perception_retry_wait_s: float = 1.0    # pause before each retry (animations, popups, adb hiccups)
    # Fast path: after an action, compare two quick screenshots with the last perceived one
    # (execution/frame_diff.py); if nothing changed, skip perception and record "no change".
    fast_no_change: bool = False
    fast_wait_s: float = 0.8                # wait after the action before the first screenshot
    fast_animation_gap_s: float = 0.3       # gap between the two screenshots (finds animated areas)
    # The inventory strip changed but perception shows no new item: wait this long and look once more (0 = off).
    inventory_recheck_s: float = 1.5


class TextFeedbackCfg(_Cfg):
    enabled: bool = False
    language: str = "eng"
    tessdata: str | None = None
    region: tuple[float, float, float, float] = (0.07, 0.004, 0.90, 0.067)
    min_luma: int = Field(default=150, ge=1, le=254)
    min_confidence: float = Field(default=0.85, ge=0, le=1)
    min_word_confidence: float = Field(default=0.60, ge=0, le=1)
    recognition_timeout_ms: int = Field(default=250, gt=0)
    max_early_frames: int = Field(default=3, ge=0, le=5)
    sample_interval_s: float = Field(default=0.12, ge=0)
    early_budget_s: float = Field(default=5.0, gt=0)

    @model_validator(mode="after")
    def validate_region(self) -> TextFeedbackCfg:
        left, top, right, bottom = self.region
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("text_feedback.region must be a normalized, nonempty rectangle")
        return self


class AppConfig(_Cfg):
    name: str = "default"
    plugins: list[str] = Field(default_factory=list)
    device: DeviceCfg = Field(default_factory=DeviceCfg)
    perception: PerceptionCfg = Field(default_factory=PerceptionCfg)
    llm: LLMCfg = Field(default_factory=LLMCfg)
    router: RouterCfg = Field(default_factory=RouterCfg)
    # skill name -> constructor options. Only listed skills are enabled.
    skills: dict[str, dict[str, Any]] = Field(default_factory=dict)
    memory: MemoryCfg = Field(default_factory=MemoryCfg)
    run: RunCfg = Field(default_factory=RunCfg)
    text_feedback: TextFeedbackCfg = Field(default_factory=TextFeedbackCfg)


def _load_raw(path: Path, depth: int = 0) -> dict[str, Any]:
    """A config file with its ``extends`` chain merged in (a config may extend one that extends another)."""
    if depth > 8:
        raise ValueError(f"config extends chain too long at {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = data.pop("extends", None)
    if base:
        data = _deep_merge(_load_raw(path.parent / base, depth + 1), data)
    return data


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> AppConfig:
    data = _load_raw(Path(path))
    if overrides:
        data = _deep_merge(data, overrides)
    return AppConfig.model_validate(data)


def _deep_merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Dicts merge recursively; a dict containing ``_replace: true`` replaces the parent's value."""
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and v.get("_replace"):
            out[k] = {kk: vv for kk, vv in v.items() if kk != "_replace"}
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out
