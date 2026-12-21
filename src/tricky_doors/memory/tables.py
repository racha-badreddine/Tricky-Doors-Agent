"""Plain state tables. Only WorldModel.update() mutates them."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from tricky_doors.contracts.facts import Fact
from tricky_doors.contracts.observation import Hotspot

Box = tuple[int, int, int, int]
Point = tuple[int, int]
Color = tuple[int, int, int]        # mean RGB of an object's box on the screenshot
BOX_HISTORY = 3                     # observed boxes kept per hotspot (the verified box is kept apart)


class BoxHistory(BaseModel):
    """Where a hotspot has been seen, plus the box a tap was *verified* to work on."""

    recent: list[Box] = Field(default_factory=list)   # oldest -> newest, at most BOX_HISTORY
    seen: list[int] = Field(default_factory=list)     # WorldState.clock of each box in ``recent`` (same order)
    verified: Box | None = None                       # box used by the last tap that changed something
    verified_step: int | None = None
    kind: str = "unknown"                             # latest kind / label perception gave it
    label: str | None = None
    color: Color | None = None                        # mean RGB of its box when last seen (None: not measured)


class HotspotTrack(BaseModel):
    """One hotspot's recent boxes, as handed to perception so it can keep the same id."""

    id: str
    kind: str = "unknown"
    label: str | None = None
    boxes: list[tuple[int, Box]]                      # (clock, box), oldest -> newest, clocks strictly increasing


class SceneRecord(BaseModel):
    id: str
    hotspots: dict[str, Hotspot] = Field(default_factory=dict)
    boxes: dict[str, BoxHistory] = Field(default_factory=dict)   # hotspot id -> history (survives hiding)
    seen: list[int] = Field(default_factory=list)     # clocks of the last BOX_HISTORY observations of this scene
    visits: int = 0
    first_step: int = 0
    puzzle_kind: str | None = None      # puzzle shown in this scene when last seen (None = not a puzzle)
    puzzle_board: bool = False          # ... and whether a board (puzzle_state with cell_xy) was read
    kept_since: int | None = None       # step of the first look with no objects while the last objects are kept


class Attempt(BaseModel):
    step: int
    scene_id: str
    target: str
    item: str | None
    outcome: str               # "no_change" | "changed" | "moved:<scene>" | "gained:<item>"
    context: str               # memory.ids.context_sig at the time (state BEFORE the action)
    box: Box | None = None     # where the target was on screen when it was acted on (None: no target box)
    xy: Point | None = None    # where the tap went: the action's xy, else the centre of the box the executor
                               # was given (None: not a tap / use_item, or no position known)
    label: str | None = None   # the target's label when it was acted on (labels change; this one is history)
    message: str | None = None  # what the game said after the action (Feedback.message, else new screen text)
    kind: str | None = None    # the target's kind when it was acted on ("item", "ui", ...)
    kept_item: bool = False    # use_item only: the item was not used up, nothing was gained, we did not move
    popup: str | None = None   # a gain only: label of the one collectible the screen showed before the tap


class ProvisionalItem(BaseModel):
    """An item the verifier says was gained but perception does not list (yet), e.g. no reliable id.

    It is kept in the inventory so item skills can plan with it, until perception shows a new item
    (which takes its place) or the verifier reports it lost.
    """

    id: str                    # the name the feedback gave it
    step: int
    scene_id: str
    source: str                # "scene/hotspot" whose action gave it


class MultiLock(BaseModel):
    """A lock the game said takes several keys ("The lock has four keyholes for different keys.").

    Uses that worked at its place count as keys put in; it is not "opened" before ``needed`` of them.
    """

    scene_id: str
    subject: str               # "scene/hotspot" the reply was about
    box: Box | None            # where that object was, to find uses on it under other ids
    needed: int
    used: list[str] = Field(default_factory=list)   # items that worked on it this episode, in order
    step: int = 0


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
    solved: bool               # True: gone for several frames in place after we acted on it.
                               # False: board moves were made, then it was left unsolved
    moves: int = 0             # board moves made on it (untargeted taps/swipes/waits while it was open)


class OpenPuzzle(BaseModel):
    """The puzzle being worked on. It closes only on solid evidence, so one missed frame changes nothing."""

    scene_id: str
    kind: str
    since_step: int
    actions: int = 0           # any action taken on it (hotspot taps included, e.g. keypad buttons)
    moves: int = 0             # board moves only (how a solver acts)
    missing: int = 0           # observations in a row of its scene that did not show it
    rewarded: bool = False     # the latest action on it gained an item (strong evidence it was solved)
    exit_tap_attempted: bool = False
    exit_key_attempted: bool = False


class WorldState(BaseModel):
    step: int = 0
    scene_id: str | None = None
    scenes: dict[str, SceneRecord] = Field(default_factory=dict)
    inventory: list[str] = Field(default_factory=list)
    inventory_known: bool = True    # inventory stores the last confirmed list across hidden views
    attempts: list[Attempt] = Field(default_factory=list)
    transitions: dict[str, str] = Field(default_factory=dict)   # "scene/hotspot" -> scene
    facts: dict[str, Fact] = Field(default_factory=dict)        # "subject|predicate" -> Fact
    clues: list[Clue] = Field(default_factory=list)
    puzzle_kind: str | None = None
    puzzle_state: dict | None = None
    solved_puzzles: list[str] = Field(default_factory=list)  # "scene/kind" solved THIS episode
    opened: list[str] = Field(default_factory=list)          # targets unlocked THIS episode
    puzzle_outcomes: list[PuzzleOutcome] = Field(default_factory=list)   # THIS episode
    open_puzzle: OpenPuzzle | None = None
    contradictions: list[Contradiction] = Field(default_factory=list)    # history, newest last (bounded)
    transition_seen: dict[str, int] = Field(default_factory=dict)        # "scene/hotspot" -> times seen, same dst
    clock: int = 0             # observations applied so far, across episodes (never reset)
    provisional_items: list[ProvisionalItem] = Field(default_factory=list)   # THIS episode, see ProvisionalItem
    items_seen: list[str] = Field(default_factory=list)  # item ids perception has listed THIS episode
    item_xy: dict[str, Point] = Field(default_factory=dict)  # item id -> its slot in the latest observation
    item_labels: dict[str, str] = Field(default_factory=dict)  # visual labels from the latest visible inventory
    screen_texts: list[str] = Field(default_factory=list)    # texts of the latest observation
    multi_locks: list[MultiLock] = Field(default_factory=list)  # locks that take several keys (knowledge)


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
    keys_wanted: dict[str, int] = Field(default_factory=dict)   # multi-key lock -> keys still to put in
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
