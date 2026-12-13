"""Plain state tables. Only WorldModel.update() mutates them."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from tricky_doors.contracts.facts import Fact
from tricky_doors.contracts.observation import Hotspot

Box = tuple[int, int, int, int]
BOX_HISTORY = 3                     # observed boxes kept per hotspot (the verified box is kept apart)


class BoxHistory(BaseModel):
    """Where a hotspot has been seen, plus the box a tap was *verified* to work on."""

    recent: list[Box] = Field(default_factory=list)   # oldest -> newest, at most BOX_HISTORY
    verified: Box | None = None                       # box used by the last tap that changed something
    verified_step: int | None = None


class SceneRecord(BaseModel):
    id: str
    hotspots: dict[str, Hotspot] = Field(default_factory=dict)
    boxes: dict[str, BoxHistory] = Field(default_factory=dict)   # hotspot id -> history (survives hiding)
    visits: int = 0
    first_step: int = 0
    puzzle_kind: str | None = None      # puzzle shown in this scene when last seen (None = not a puzzle)
    puzzle_board: bool = False          # ... and whether a board (puzzle_state with cell_xy) was read


class Attempt(BaseModel):
    step: int
    scene_id: str
    target: str
    item: str | None
    outcome: str               # "no_change" | "changed" | "moved:<scene>" | "gained:<item>"
    context: str               # memory.ids.context_sig at the time (state BEFORE the action)


class Clue(BaseModel):
    step: int
    scene_id: str
    text: str


class Contradiction(BaseModel):
    """New evidence that disagrees with something memory held as known."""

    step: int
    kind: str                  # "fact_conflict" | "unlock_failed" | "transition_changed"
    subject: str               # fact subject / "scene/hotspot"
    expected: str              # what memory believed
    observed: str              # what the new evidence says
    evidence: str = ""


class PuzzleOutcome(BaseModel):
    """One attempt at a puzzle. Leaving a puzzle nobody worked on is neutral and records nothing."""

    step: int                  # step at which the puzzle closed
    scene_id: str
    kind: str                  # puzzle family, e.g. "queens"
    solved: bool               # True: closed in place. False: board moves were made, then it was left unsolved
    moves: int = 0             # board moves made on it (untargeted taps/swipes/waits while it was open)


class WorldState(BaseModel):
    step: int = 0
    scene_id: str | None = None
    scenes: dict[str, SceneRecord] = Field(default_factory=dict)
    inventory: list[str] = Field(default_factory=list)
    attempts: list[Attempt] = Field(default_factory=list)
    transitions: dict[str, str] = Field(default_factory=dict)   # "scene/hotspot" -> scene
    facts: dict[str, Fact] = Field(default_factory=dict)        # "subject|predicate" -> Fact
    clues: list[Clue] = Field(default_factory=list)
    puzzle_kind: str | None = None
    puzzle_state: dict | None = None
    solved_puzzles: list[str] = Field(default_factory=list)  # "scene/kind" solved THIS episode
    opened: list[str] = Field(default_factory=list)          # targets unlocked THIS episode
    puzzle_outcomes: list[PuzzleOutcome] = Field(default_factory=list)   # THIS episode
    puzzle_moves: int = 0      # board moves on the puzzle open right now
    contradictions: list[Contradiction] = Field(default_factory=list)    # history, newest last (bounded)


class PlanFact(BaseModel):
    model_config = ConfigDict(frozen=True)

    subject: str
    predicate: str
    value: str
    status: str                # FactStatus value, e.g. "hypothesis"


class PlanningState(BaseModel):
    """Read-only snapshot for planners: only what is KNOWN, nothing perception-level.

    Built by ``WorldModel.to_planning_state()``; changing it never changes memory.
    """

    model_config = ConfigDict(frozen=True)

    step: int
    scene_id: str | None
    inventory: tuple[str, ...]                    # sorted
    hotspots_here: tuple[str, ...]                # visible hotspot ids in the current scene, sorted
    graph: dict[str, dict[str, str]]              # scene -> {hotspot -> destination scene}
    locks: dict[str, str]                         # "scene/hotspot" -> item that opens it (KNOWN_TRUE)
    sources: dict[str, str]                       # item -> "scene/hotspot" that gives it (KNOWN_TRUE)
    opened: tuple[str, ...]                       # locks already opened this episode
    puzzle_kind: str | None = None
    solved_puzzles: tuple[str, ...] = ()
    # Only with to_planning_state(include_hypotheses=True): unverified facts, each labelled
    # status="hypothesis". Never mixed into locks/sources, which stay KNOWN_TRUE only.
    hypotheses: tuple[PlanFact, ...] = ()

    def pending_locks(self) -> dict[str, str]:
        """Known locks not opened yet in this episode."""
        return {t: i for t, i in self.locks.items() if t not in self.opened}

    def atoms(self) -> frozenset[tuple[str, ...]]:
        """The same state as ground predicates (STRIPS style), e.g. ``("has", "key")``."""
        out: set[tuple[str, ...]] = {("has", i) for i in self.inventory}
        if self.scene_id:
            out.add(("at", self.scene_id))
        out |= {("link", s, h, d) for s, hs in self.graph.items() for h, d in hs.items()}
        out |= {("opens_with", t, i) for t, i in self.locks.items()}
        out |= {("gives", t, i) for i, t in self.sources.items()}
        out |= {("opened", t) for t in self.opened}
        out |= {("hypothesis", f.predicate, f.subject, f.value) for f in self.hypotheses}
        return frozenset(out)
