"""Long-term memory: knowledge that carries over between levels (Member 2).

A separate JSON file from the world-model store. It keeps ONLY level-independent knowledge:

* ``puzzle_families``: puzzle kind -> {solver, success, fail}
* ``interface_templates``: game UI elements that look the same everywhere (kind "ui": back,
  menu, ...) -> {kind, box, episodes}

Level-specific knowledge (codes, passwords, clue texts, board arrangements, which item opens
which door, scene names) is never written here; that belongs to the world-model store.
``consolidate()`` builds the file from a whitelist and refuses to write it at all if anything
from the episode's secrets would end up inside (``EpisodeLeak``).

Lifecycle: ``load()`` before the episode -> read-only during the run (only query methods) ->
``consolidate(world)`` once, after the episode.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from .tables import Box

if TYPE_CHECKING:
    from .world_model import WorldModel

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
_CODE = re.compile(r"\d{3,}")          # digit runs this long are treated as codes
_MIN_SECRET = 3                        # shorter strings are too generic to be secrets


class PuzzleFamilyStats(BaseModel):
    solver: str | None = None          # solver that last solved this family
    success: int = 0
    fail: int = 0


class InterfaceTemplate(BaseModel):
    kind: str
    box: Box | None = None             # where it is on screen (verified box preferred)
    episodes: int = 0                  # in how many episodes it was seen


class LongTermState(BaseModel):
    version: int = SCHEMA_VERSION
    episodes: int = 0
    puzzle_families: dict[str, PuzzleFamilyStats] = Field(default_factory=dict)
    interface_templates: dict[str, InterfaceTemplate] = Field(default_factory=dict)


class EpisodeLeak(ValueError):
    """Level-specific information was about to be written to long-term memory."""


class LongTermMemory:
    def __init__(self, path: str | Path, state: LongTermState | None = None) -> None:
        self.path = Path(path)
        self._state = state or LongTermState()

    @classmethod
    def load(cls, path: str | Path) -> LongTermMemory:
        """Read the file; a missing file is an empty memory (first run)."""
        p = Path(path)
        if not p.exists():
            return cls(p)
        state = LongTermState.model_validate_json(p.read_text(encoding="utf-8"))
        if state.version != SCHEMA_VERSION:
            raise ValueError(f"{p}: long-term memory version {state.version}, expected {SCHEMA_VERSION}")
        return cls(p, state)

    # ---------------------------------------------------------- read-only queries (during the run)
    @property
    def episodes(self) -> int:
        return self._state.episodes

    def puzzle_stats(self, family: str) -> PuzzleFamilyStats | None:
        s = self._state.puzzle_families.get(family)
        return s.model_copy() if s else None

    def solver_for(self, family: str) -> str | None:
        s = self._state.puzzle_families.get(family)
        return s.solver if s else None

    def template(self, name: str) -> InterfaceTemplate | None:
        t = self._state.interface_templates.get(name)
        return t.model_copy() if t else None

    def snapshot(self) -> LongTermState:
        return self._state.model_copy(deep=True)

    # ---------------------------------------------------------- end of episode
    @staticmethod
    def summarize(world: WorldModel, solver_for: Callable[[str], str | None] | None = None) -> LongTermState:
        """This episode's level-independent summary (pure: reads ``world``, writes nothing)."""
        s = world.state
        out = LongTermState(episodes=1)
        outcomes = [(o.kind, o.solved) for o in s.puzzle_outcomes]    # neutral visits are not in there
        if s.puzzle_kind:                                  # still open when the episode ended: failed
            outcomes.append((s.puzzle_kind, False))
        for kind, solved in outcomes:
            st = out.puzzle_families.setdefault(kind, PuzzleFamilyStats())
            if solved:
                st.success += 1
                st.solver = (solver_for(kind) if solver_for else None) or st.solver
            else:
                st.fail += 1
        for sid, rec in s.scenes.items():
            if rec.visits == 0:                            # not seen in this episode
                continue
            for h in rec.hotspots.values():
                if h.kind != "ui":
                    continue
                box, hist = world.object_box(h.id, sid), rec.boxes.get(h.id)
                t = out.interface_templates.get(h.id)
                if t is None or (hist is not None and hist.verified is not None):
                    out.interface_templates[h.id] = InterfaceTemplate(kind=h.kind, box=box, episodes=1)
        return out

    def consolidate(self, world: WorldModel, solver_for: Callable[[str], str | None] | None = None) -> LongTermState:
        """Merge this episode's summary into the memory and write the file. Call once per episode."""
        ep = self.summarize(world, solver_for)
        merged = self._state.model_copy(deep=True)
        merged.episodes += ep.episodes
        for kind, st in ep.puzzle_families.items():
            m = merged.puzzle_families.setdefault(kind, PuzzleFamilyStats())
            m.success += st.success
            m.fail += st.fail
            m.solver = st.solver or m.solver
        for name, t in ep.interface_templates.items():
            m = merged.interface_templates.get(name)
            merged.interface_templates[name] = InterfaceTemplate(
                kind=t.kind, box=t.box or (m.box if m else None), episodes=(m.episodes if m else 0) + 1
            )
        text = merged.model_dump_json(indent=2)
        try:
            check_no_episode_secrets(json.loads(text), episode_secrets(world))
        except EpisodeLeak as e:
            log.warning("long-term memory write cancelled, %s left unchanged: %s", self.path, e)
            raise
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(text, encoding="utf-8")
        self._state = merged
        return merged.model_copy(deep=True)


# -------------------------------------------------------------- leak guard
class EpisodeSecrets(BaseModel):
    exact: set[str] = Field(default_factory=set)    # may not appear as a whole value / key / list
    codes: set[str] = Field(default_factory=set)    # digit runs from clues: may not appear inside any text


def episode_secrets(world: WorldModel) -> EpisodeSecrets:
    """What is specific to this level and must never reach long-term memory."""
    s = world.state
    exact: set[str] = set()
    codes: set[str] = set()
    for c in s.clues:
        exact.add(c.text)
        codes.update(_CODE.findall(c.text))
    for f in s.facts.values():
        exact.update((f.subject, f.value))
    exact.update(s.opened)
    if s.puzzle_state:
        for v in s.puzzle_state.values():              # each part of the arrangement (board, pieces ...)
            exact.add(json.dumps(v, sort_keys=True))
            exact.update(x for x in _leaves(v) if isinstance(x, str))
    return EpisodeSecrets(exact={x for x in exact if len(x) >= _MIN_SECRET}, codes=codes)


def check_no_episode_secrets(data: Any, secrets: EpisodeSecrets) -> None:
    for text, is_text in _values(data):
        if text in secrets.exact or (is_text and any(code in text for code in secrets.codes)):
            raise EpisodeLeak(f"refusing to write level-specific value {text!r} to long-term memory")


def _values(data: Any) -> Iterator[tuple[str, bool]]:
    """Every string (dict keys included) as (text, True); every list and dict as (JSON, False)."""
    if isinstance(data, str):
        yield data, True
    elif isinstance(data, dict):
        yield json.dumps(data, sort_keys=True), False
        for k, v in data.items():
            yield str(k), True
            yield from _values(v)
    elif isinstance(data, list):
        yield json.dumps(data, sort_keys=True), False
        for v in data:
            yield from _values(v)


def _leaves(data: Any) -> Iterator[Any]:
    if isinstance(data, dict):
        for v in data.values():
            yield from _leaves(v)
    elif isinstance(data, list):
        for v in data:
            yield from _leaves(v)
    else:
        yield data
