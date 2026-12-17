"""Supervised (step) mode (Member 4): a person approves every action before it reaches the device.

    tricky-doors --config configs/android.yaml --run --step

Before each action the planned move is printed and the agent waits:

    Enter  run it            s  skip it (the skill gives up; the router re-plans)
    w      wait: take a new screenshot instead (e.g. after closing an ad by hand)
    a      run this and every later action without asking      q  quit the run cleanly
    d      the level is solved (you see the win screen): end the run and count it as solved

Every decision is written to the run log, so a supervised run can be read back like any other.
"""

from __future__ import annotations

import signal
from collections.abc import Callable
from contextlib import contextmanager
from enum import Enum

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.observation import Observation


class Decision(str, Enum):
    RUN = "run"
    SKIP = "skip"
    WAIT = "wait"
    QUIT = "quit"
    DONE = "done"            # a person saw the level being solved


_KEYS = {"": Decision.RUN, "s": Decision.SKIP, "w": Decision.WAIT, "q": Decision.QUIT, "d": Decision.DONE}
_PROMPT = "  [Enter] run  [s] skip  [w] new screenshot  [a] run all  [d] level solved  [q] quit > "


def describe_target(action: Action, obs: Observation) -> str:
    """Human-readable 'what will be touched', with the tap point in screenshot pixels."""
    if action.kind in (ActionKind.TAP, ActionKind.USE_ITEM) and action.target:
        h = next((h for h in obs.hotspots if h.id == action.target), None)
        where = (
            f"'{h.id}' kind={h.kind}" + (f" label={h.label!r}" if h.label else "") + f" at {h.center}"
            if h else f"'{action.target}' (not in the current observation)"
        )
        return f"use {action.item} on {where}" if action.kind == ActionKind.USE_ITEM else f"tap {where}"
    if action.xy is not None:
        return f"{action.kind.value} at {action.xy}" + (f" -> {action.xy2}" if action.xy2 else "")
    return action.kind.value


class StepSupervisor:
    def __init__(
        self, ask: Callable[[str], str] = input, say: Callable[[str], None] = print, auto: bool = False,
    ) -> None:
        self.ask, self.say, self.auto = ask, say, auto

    def review(self, step: int, skill: str, why: str, rationale: str, action: Action, obs: Observation) -> Decision:
        if self.auto:
            return Decision.RUN
        self.say(f"\n[step {step}] scene={obs.scene_id}  skill={skill} ({why})")
        if rationale:
            self.say(f"  plan: {rationale}")
        self.say(f"  next: {describe_target(action, obs)}")
        while True:
            try:
                key = self.ask(_PROMPT).strip().lower()
            except EOFError:                       # input closed (e.g. Ctrl+Z / Ctrl+D): stop safely
                return Decision.QUIT
            if key == "a":
                self.auto = True
                return Decision.RUN
            if key in _KEYS:
                return _KEYS[key]
            self.say("  ? use Enter, s, w, a, d or q")


def ask_if_solved(reason: str, ask: Callable[[str], str] = input, say: Callable[[str], None] = print) -> bool:
    """End-of-run question for real devices, which cannot tell that the level was won."""
    say(f"\nThe run ended ({reason}).")
    while True:
        try:
            answer = ask("Was the level solved on the phone? [y/n] > ").strip().lower()
        except (EOFError, KeyboardInterrupt):          # no answer: not counted as solved; the run is still saved
            return False
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False


@contextmanager
def ctrl_c_deferred(say: Callable[[str], None] = print):
    """While the run is being saved, Ctrl+C prints a note instead of stopping (16 Dec: the run's result was
    lost). Outside the main thread signals cannot be set: nothing changes there."""
    def note(signum, frame):  # noqa: ARG001 (signal handler signature)
        say("\nsaving the run, one moment (Ctrl+C is ignored until it is saved)")

    try:
        previous = signal.signal(signal.SIGINT, note)
    except ValueError:                                # not the main thread
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
