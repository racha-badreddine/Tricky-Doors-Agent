from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Event, SolverSkill
from tricky_doors.core.config import RouterCfg
from tricky_doors.core.protocols import LLMClient
from tricky_doors.core.registries import ROUTERS
from tricky_doors.exploration.explore_skill import unsolvable_open_puzzle
from tricky_doors.memory.world_model import WorldModel

from . import memory_view, skill_brief
from .llm_client import parse_choice


class NoEligibleSkill(RuntimeError):
    """Nothing can act on this screen (no hotspots: loading, black or win screen, or no skill enabled)."""


@dataclass
class Selection:
    skill: SolverSkill
    eligible: list[str]
    reason: str
    rerouted: bool = True
    detail: dict[str, Any] = field(default_factory=dict)   # e.g. the LLM's justification and votes


@dataclass
class _Base:
    skills: dict[str, SolverSkill]
    cfg: RouterCfg
    llm: LLMClient | None = None
    view_chars: int = 1500
    current: str | None = field(default=None, init=False)
    # A skill walking to a target it chose (investigate: "walk to <scene> ... to try <item> on <target>") keeps the
    # turn until it arrives: set by the agent after each hop, used once (21 Dec run 012513: the LLM switched to
    # explore mid-walk and investigate restarted the same walk, steps 86-106).
    committed: str | None = field(default=None, init=False)
    _last_eligible: set[str] = field(default_factory=set, init=False)
    history: list[tuple[str, str]] = field(default_factory=list, init=False)   # (skill, event that ended it)
    _detail: dict[str, Any] = field(default_factory=dict, init=False)

    def eligible(self, world: WorldModel, goal: Goal) -> list[str]:
        order = [n for n in self.cfg.skill_priority if n in self.skills]
        order += [n for n in self.skills if n not in order]
        eligible = [n for n in order if self.skills[n].can_run(world, goal)]
        if {"leave_puzzle", "explore"}.intersection(self.skills) and unsolvable_open_puzzle(world):
            if world.puzzle_kind == "keypad" and "enter_code" in eligible:
                return ["enter_code"]
            # Explore can also leave using the same controls when selected for stuck recovery.
            return [name for name in eligible if name in {"leave_puzzle", "explore"}]
        explore = self.skills.get("explore")
        if "sweep" in eligible and "explore" in eligible and getattr(explore, "only_waits", None) \
                and explore.only_waits(world):
            # A blind screen: explore could only wait, the sweep taps a grid. 20 Dec emulator run: B2's LLM kept
            # choosing explore here and waited 25 times; the sweep ran only when STUCK fired.
            eligible.remove("explore")
        sweep = self.skills.get("sweep")
        if "sweep" in eligible and "explore" in eligible and self.committed != "explore" \
                and getattr(sweep, "sweep_first", None) and sweep.sweep_first(world):
            # A close-up whose objects were all tried: a few grid taps before explore may walk away (21 Dec run
            # 012513: the mask close-up was left after one tap twice and the ruby was never found). Also a room
            # where explore has no object and no frontier left (it would only retry a tried object).
            eligible.remove("explore")
        return eligible

    def select(self, world: WorldModel, goal: Goal, event: Event | None) -> Selection:
        elig = self.eligible(world, goal)
        if not elig:
            raise NoEligibleSkill("no eligible skill: nothing tappable on screen, or 'explore' is not enabled")
        newly_eligible = not set(elig) <= self._last_eligible
        self._last_eligible = set(elig)
        if event is not None and self.current is not None:
            self.history = [*self.history, (self.current, event.value)][-6:]
        self._detail = {}
        committed, self.committed = self.committed, None
        if event is None and committed is not None and committed == self.current and committed in elig:
            self._last_eligible = set(elig)
            return Selection(self.skills[committed], elig, "finishing its walk", rerouted=False)
        if event is None and self.current in elig and not newly_eligible:   # sticky until something happens
            return Selection(self.skills[self.current], elig, "sticky", rerouted=False)
        if event == Event.STUCK:
            choice, why = self._recover(world, goal, elig)
        else:
            choice, why = self.choose(world, goal, elig)
        self.current = choice
        return Selection(self.skills[choice], elig, why, detail=self._detail)

    def _recover(self, world: WorldModel, goal: Goal, elig: list[str]) -> tuple[str, str]:
        """STUCK: always switch to a *different* eligible skill, so a skill can never starve the others.

        Without this, a router that picked ``explore`` stays on it forever: stuck recovery would
        "switch" to ``explore`` again and the other skills were never offered.
        """
        others = [n for n in elig if n != self.current]
        if self.cfg.stuck_skill in others:
            return self.cfg.stuck_skill, "stuck recovery"
        if others:
            choice, why = self.choose(world, goal, others)
            return choice, f"stuck recovery -> {why}"
        return self.choose(world, goal, elig)           # the current skill is the only one eligible

    def choose(self, world: WorldModel, goal: Goal, elig: list[str]) -> tuple[str, str]:
        raise NotImplementedError


@ROUTERS.register("rule")
class RuleRouter(_Base):
    def choose(self, world: WorldModel, goal: Goal, elig: list[str]) -> tuple[str, str]:
        return elig[0], "priority order"


@ROUTERS.register("fixed")
class FixedRouter(_Base):
    def choose(self, world: WorldModel, goal: Goal, elig: list[str]) -> tuple[str, str]:
        name = self.cfg.fixed_skill or elig[0]
        if name not in self.skills:
            raise KeyError(f"fixed_skill '{name}' is not enabled")
        if name not in elig and unsolvable_open_puzzle(world) and {"leave_puzzle", "explore"}.intersection(self.skills):
            return elig[0], "puzzle routing"
        return name, "fixed"


_ANSWER = re.compile(r"answer\s*[:=]\s*(.+)", re.IGNORECASE)
# replies: show the game's reply next to each recent action in the memory view
LLM_DEFAULTS: dict[str, Any] = {"prompt": "rich", "reasoning": False, "votes": 1, "when": "always", "replies": True}


@ROUTERS.register("llm")
class LLMRouter(_Base):
    """B2: the LLM picks one of the *eligible* skills; rules decide when it abstains or is not needed."""

    def _opts(self) -> dict[str, Any]:
        unknown = set(self.cfg.options) - set(LLM_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown router.options {sorted(unknown)}; allowed: {sorted(LLM_DEFAULTS)}")
        return {**LLM_DEFAULTS, **self.cfg.options}

    def prompt(self, world: WorldModel, goal: Goal, elig: list[str], style: str = "rich") -> str:
        view = memory_view.render(world, goal, self.view_chars, replies=bool(self._opts()["replies"]))
        text_context, _ = memory_view.game_message_context(world)
        view += text_context
        if style == "basic":
            return view + "\nWhich skill should run next?"
        lines = ["You decide the next step of an agent playing an escape-room game.",
                 "Prefer a skill that does something new; repeating what had no effect wastes a step. A screen "
                 "that was swept, or left after taps without progress, gives nothing new until an item is gained.",
                 "", view]
        notes = []
        for sk in self.skills.values():                 # e.g. sweep: what it already did on this screen
            status = getattr(sk, "status", None)
            try:
                note = status(world) if callable(status) else None
            except Exception:  # noqa: BLE001 (a note must never break routing)
                note = None
            if note:
                notes.append(str(note))
        if notes:
            lines.append("Notes: " + "; ".join(notes))
        if self.history:
            lines += ["", "How the last skills ended (oldest first): "
                      + "; ".join(f"{s} -> {e}" for s, e in self.history)]
        lines += ["", "Skills you can choose now:"]
        for name in elig:
            sk = self.skills[name]
            lines.append(
                f"- {name}: {skill_brief.describe(name, sk)}. Now: {skill_brief.explain(name, sk, world, goal)}"
            )
        lines += ["", "Which skill should act next?"]
        return "\n".join(lines)

    def _ask(self, prompt: str, elig: list[str], reasoning: bool) -> tuple[str | None, str]:
        """One LLM call -> (skill or None, justification)."""
        assert self.llm is not None
        if not reasoning:
            return self.llm.choose(prompt, elig), ""
        text = self.llm.complete(
            f"{prompt}\n\nThink briefly (at most three sentences), then end with one line "
            f"'ANSWER: <skill>' where <skill> is one of: {', '.join(elig)}"
        )
        matches = _ANSWER.findall(text or "")
        answer = parse_choice(matches[-1], elig) if matches else None
        justification = _ANSWER.split(text or "")[0].strip() if matches else (text or "").strip()
        if answer is None and hasattr(self.llm, "record_abstention"):
            self.llm.record_abstention()
        return answer, justification[:500]

    def choose(self, world: WorldModel, goal: Goal, elig: list[str]) -> tuple[str, str]:
        if len(elig) == 1 or self.llm is None:
            return elig[0], "only option" if len(elig) == 1 else "no llm"
        opts = self._opts()
        if opts["when"] == "uncertain" and len([n for n in elig if n != self.cfg.stuck_skill]) <= 1:
            return elig[0], "priority order (llm not needed: one clear candidate)"
        prompt = self.prompt(world, goal, elig, str(opts["prompt"]))
        calls_before = getattr(self.llm, "calls", None)
        asked = [self._ask(prompt, elig, bool(opts["reasoning"])) for _ in range(max(1, int(opts["votes"])))]
        memory_view.log_game_message_prompt(world, self.llm, calls_before, "router")
        valid = [a for a, _ in asked if a in elig]          # the LLM can only choose among eligible skills
        self._detail = {"llm_answers": [a for a, _ in asked]}
        justification = next((j for a, j in asked if j and a in elig), "") or next((j for _, j in asked if j), "")
        if justification:
            self._detail["llm_justification"] = justification
        if not valid:
            return elig[0], "llm abstained/invalid -> priority order"
        counts = Counter(valid)
        best = max(counts.values())
        choice = next(n for n in elig if counts.get(n) == best)    # ties -> priority order
        return choice, "llm" if len(asked) == 1 else f"llm vote {best}/{len(asked)}"


def build_router(cfg: RouterCfg, skills: dict[str, SolverSkill], llm: Any, view_chars: int) -> _Base:
    return ROUTERS.create(cfg.kind, skills=skills, cfg=cfg, llm=llm, view_chars=view_chars)
