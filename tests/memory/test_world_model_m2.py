"""World model: update() order, context-keyed attempts, contradictions, planning state, boxes, persistence."""

import json

import pytest
from memory_helpers import fb, obs
from pydantic import ValidationError

from tricky_doors.contracts.actions import ActionKind
from tricky_doors.contracts.facts import Fact, FactStatus, Source
from tricky_doors.contracts.goals import Goal, GoalChange, GoalKind
from tricky_doors.memory import rules
from tricky_doors.memory.tables import BoxHistory
from tricky_doors.memory.world_model import MAX_CONTRADICTIONS, WorldModel


def known(subject, predicate, value, step=0, source=Source.ACTION_RESULT, status=FactStatus.KNOWN_TRUE):
    return Fact(subject=subject, predicate=predicate, value=value, status=status, source=source, confidence=1.0,
                step=step)


# ------------------------------------------------------------------ update(): the three event types
def test_goal_change_is_queued_and_does_not_touch_state():
    w = WorldModel()
    w.update(observation=obs())
    before = w.state.model_copy(deep=True)
    gc = GoalChange(add=[Goal(kind=GoalKind.OPEN, target="hall/door")], drop_targets=["hall/box"])
    w.update(goal_change=gc)
    assert w.pending_goal_changes == [gc]
    assert w.state == before


def test_update_accepts_all_three_events_in_one_call():
    w = WorldModel()
    w.update(observation=obs(inv=["key"]))
    gc = GoalChange(add=[Goal(kind=GoalKind.ESCAPE)])
    w.update(observation=obs("exit", step=1), feedback=fb(1, "door", item="key", after="exit", changed=True),
             goal_change=gc)
    assert w.scene_id == "exit" and w.transition("hall", "door") == "exit"
    assert w.fact("hall/door", "opens_with").value == "key"
    assert w.pending_goal_changes == [gc]


# ------------------------------------------------------------------ context-keyed failed attempts
def test_attempt_context_is_the_state_before_the_action():
    """Observation-after and feedback arrive together; the attempt must remember the 'locked' state."""
    w = WorldModel()
    w.update(observation=obs(inv=["key"], states={"door": "locked"}))
    w.update(observation=obs(inv=[], step=1, states={"door": "open"}),
             feedback=fb(1, "door", item="key", changed=True, lost=["key"]))
    (a,) = w.attempts_on("hall", "door")
    assert a.context == "inv=key|state=locked"


def test_failed_pair_retried_only_after_target_state_changes():
    w = WorldModel()
    w.update(observation=obs(inv=["key"], states={"door": "jammed"}))
    w.update(observation=obs(inv=["key"], step=1, states={"door": "jammed"}), feedback=fb(1, "door", item="key"))
    door = next(h for h in w.hotspots() if h.id == "door")
    assert not w.pair_retry_allowed("key", door)                      # same inventory, same state
    w.update(observation=obs(inv=["key"], step=2, states={"door": "loose"}))
    door = next(h for h in w.hotspots() if h.id == "door")
    assert w.pair_retry_allowed("key", door)                          # target state changed -> retry ok


def test_failed_pair_with_other_item_is_independent():
    w = WorldModel()
    w.update(observation=obs(inv=["key", "lamp"]))
    w.update(feedback=fb(1, "door", item="key"))
    door = w.hotspots()[0]
    assert not w.pair_retry_allowed("key", door)
    assert w.pair_retry_allowed("lamp", door)


def test_executor_error_is_not_a_failed_attempt():
    w = WorldModel()
    w.update(observation=obs(inv=["key"]))
    w.update(feedback=fb(1, "door", item="key", error="adb: device offline"))
    assert w.attempts_on("hall", "door") == []
    assert w.pair_retry_allowed("key", w.hotspots()[0])


# ------------------------------------------------------------------ contradictions
def test_no_contradiction_on_normal_progress():
    w = WorldModel()
    w.update(observation=obs(inv=["key"]))
    w.update(observation=obs("exit", step=1), feedback=fb(1, "door", item="key", after="exit", changed=True))
    assert w.contradiction() is None and w.contradictions() == []
    w.update(facts=[known("hall/door", "opens_with", "key", step=2)])          # same fact re-verified
    assert w.contradiction() is None


def test_known_unlock_that_fails_is_a_contradiction_and_is_demoted():
    w = WorldModel()
    w.update(facts=[known("hall/door", "opens_with", "key")])
    w.update(observation=obs(inv=["key"], step=1))
    w.update(observation=obs(inv=["key"], step=2), feedback=fb(2, "door", item="key", changed=False))
    c = w.contradiction()
    assert c is not None and c.kind == "unlock_failed" and c.subject == "hall/door" and c.step == 2
    f = w.fact("hall/door", "opens_with")
    assert f.status == FactStatus.HYPOTHESIS and f.source == Source.ACTION_RESULT     # planners stop using it
    assert "hall/door" not in w.to_planning_state().locks
    w.update(facts=[Fact(subject="hall/door", predicate="opens_with", value="lamp", source=Source.LLM, step=3)])
    assert w.fact("hall/door", "opens_with").value == "key"                     # a guess still cannot overwrite it
    assert w.contradiction() is None                                            # cleared by the next update()
    assert len(w.contradictions()) == 1


def test_failed_unlock_promoted_back_after_it_works():
    w = WorldModel()
    w.update(facts=[known("hall/door", "opens_with", "key")])
    w.update(observation=obs(inv=["key"], step=1), feedback=fb(1, "door", item="key"))
    w.update(observation=obs("exit", step=2), feedback=fb(2, "door", item="key", after="exit", changed=True))
    assert w.fact("hall/door", "opens_with").status == FactStatus.KNOWN_TRUE
    assert w.contradiction() is None


def test_door_already_opened_this_episode_is_not_a_contradiction():
    w = WorldModel()
    w.update(observation=obs(inv=["key"]))
    w.update(feedback=fb(1, "door", item="key", changed=True))
    w.update(feedback=fb(2, "door", item="key", changed=False))
    assert w.contradiction() is None


def test_conflicting_known_facts():
    w = WorldModel()
    w.update(facts=[known("hall/box", "gives", "key", step=1)])
    w.update(facts=[known("hall/box", "gives", "coin", step=2)])
    c = w.contradiction()
    assert c.kind == "fact_conflict" and "key" in c.expected and "coin" in c.observed
    assert w.fact("hall/box", "gives").value == "coin"                          # newer verified evidence wins
    w.update(facts=[known("hall/box", "gives", "gem", step=3, source=Source.CV_OCR)])
    assert w.contradiction() is not None                                        # reported ...
    assert w.fact("hall/box", "gives").value == "coin"                          # ... but trust order holds


def test_hypotheses_never_raise_contradictions():
    w = WorldModel()
    w.update(facts=[known("a", "p", "1")])
    w.update(facts=[Fact(subject="a", predicate="p", value="2", status=FactStatus.HYPOTHESIS, step=1)])
    assert w.contradiction() is None


def _walk(w, step, dst):
    """hall --door--> dst, then back to the hall."""
    w.update(observation=obs(dst, step=step), feedback=fb(step, "door", after=dst, changed=True))
    w.update(observation=obs(step=step + 1), feedback=fb(step + 1, "back", before=dst, after="hall", changed=True))


def test_changed_confirmed_transition_is_a_contradiction():
    w = WorldModel()
    w.update(observation=obs())
    _walk(w, 1, "study")
    _walk(w, 3, "study")                                             # confirmed: seen twice
    w.update(observation=obs("cellar", step=5), feedback=fb(5, "door", after="cellar", changed=True))
    c = w.contradiction()
    assert c.kind == "transition_changed" and c.expected == "study" and c.observed == "cellar"
    assert w.transition("hall", "door") == "cellar"


def test_unconfirmed_transition_change_is_noise_not_a_contradiction():
    """Noisy scene ids: a destination seen once may change without re-routing the agent."""
    w = WorldModel()
    w.update(observation=obs())
    _walk(w, 1, "study")
    w.update(observation=obs("study_2", step=3), feedback=fb(3, "door", after="study_2", changed=True))
    assert w.contradiction() is None and w.contradictions() == []
    assert w.transition("hall", "door") == "study_2"                 # latest sighting still wins the map
    w.update(observation=obs(step=4), feedback=fb(4, "back", before="study_2", after="hall", changed=True))
    _walk(w, 5, "study_2")                                           # now study_2 is confirmed
    w.update(observation=obs("study", step=7), feedback=fb(7, "door", after="study", changed=True))
    assert w.contradiction().expected == "study_2"


def test_untargeted_moves_never_contradict():
    w = WorldModel()
    w.update(feedback=fb(1, None, before="a", after="b", changed=True, kind=ActionKind.BACK))
    w.update(feedback=fb(2, None, before="a", after="c", changed=True, kind=ActionKind.BACK))
    assert w.contradiction() is None


def test_contradiction_history_is_bounded():
    w = WorldModel()
    for i in range(MAX_CONTRADICTIONS + 10):
        w.update(facts=[known("a", "p", str(i), step=i)])
    assert len(w.contradictions()) == MAX_CONTRADICTIONS


# ------------------------------------------------------------------ to_planning_state()
def test_planning_state_holds_only_known_facts():
    w = WorldModel()
    w.update(observation=obs())
    w.update(observation=obs("study", step=1, hotspots=("drawer", "back"), inv=["key"]),
             feedback=fb(1, "door", after="study", changed=True))
    w.update(feedback=fb(2, "drawer", before="study", after="study", changed=True, gained=["key"]))
    w.update(facts=[
        known("hall/vault", "opens_with", "gem"),
        Fact(subject="hall/box", predicate="opens_with", value="lamp", source=Source.LLM),   # guess: left out
    ])
    p = w.to_planning_state()
    assert p.scene_id == "study" and p.inventory == ("key",) and p.hotspots_here == ("back", "drawer")
    assert p.graph == {"hall": {"door": "study"}, "study": {}}
    assert p.locks == {"hall/vault": "gem"} and p.sources == {"key": "study/drawer"}
    assert p.pending_locks() == {"hall/vault": "gem"}
    assert {("at", "study"), ("has", "key"), ("link", "hall", "door", "study"),
            ("gives", "study/drawer", "key"), ("opens_with", "hall/vault", "gem")} <= p.atoms()


def test_planning_state_hypotheses_only_on_request():
    w = WorldModel()
    w.update(facts=[
        known("hall/vault", "opens_with", "gem"),
        Fact(subject="hall/box", predicate="opens_with", value="lamp", source=Source.LLM),
        Fact(subject="study/desk", predicate="gives", value="coin", source=Source.VLM),
    ])
    default = w.to_planning_state()
    assert default.hypotheses == () and default == w.to_planning_state(include_hypotheses=False)
    p = w.to_planning_state(include_hypotheses=True)
    assert {(h.subject, h.predicate, h.value, h.status) for h in p.hypotheses} == {
        ("hall/box", "opens_with", "lamp", "hypothesis"), ("study/desk", "gives", "coin", "hypothesis")}
    assert p.locks == default.locks == {"hall/vault": "gem"} and p.sources == default.sources == {}
    assert ("hypothesis", "opens_with", "hall/box", "lamp") in p.atoms()
    assert not any(a[0] == "hypothesis" for a in default.atoms())


def test_demoted_fact_shows_up_as_hypothesis():
    w = WorldModel()
    w.update(facts=[known("hall/door", "opens_with", "key")])
    w.update(observation=obs(inv=["key"], step=1), feedback=fb(1, "door", item="key"))
    (h,) = w.to_planning_state(include_hypotheses=True).hypotheses
    assert (h.subject, h.value, h.status) == ("hall/door", "key", "hypothesis")


def test_planning_state_tracks_opened_locks():
    w = WorldModel()
    w.update(observation=obs(inv=["key"]))
    w.update(observation=obs("exit", step=1), feedback=fb(1, "door", item="key", after="exit", changed=True))
    p = w.to_planning_state()
    assert p.locks == {"hall/door": "key"} and p.opened == ("hall/door",) and p.pending_locks() == {}
    assert ("opened", "hall/door") in p.atoms()


def test_planning_state_is_a_snapshot():
    w = WorldModel()
    w.update(observation=obs(inv=["key"]))
    p = w.to_planning_state()
    with pytest.raises(ValidationError):
        p.scene_id = "elsewhere"
    p.graph["hall"]["x"] = "y"
    assert w.transition("hall", "x") is None
    w.update(observation=obs("study", step=1))
    assert p.scene_id == "hall"


def test_planning_state_skips_untargeted_moves():
    w = WorldModel()
    w.update(feedback=fb(1, None, before="puzzle", after="hall", changed=True, kind=ActionKind.BACK))
    assert w.transition("puzzle", "-") == "hall"                    # still recorded for the map ...
    assert w.to_planning_state().graph.get("puzzle", {}) == {}      # ... but not a tappable edge
    assert not any(a[0] == "link" for a in w.to_planning_state().atoms())


# ------------------------------------------------------------------ box history + object_box()
def test_box_history_keeps_last_three_distinct_boxes():
    w = WorldModel()
    for i, x in enumerate([0, 0, 5, 10, 15]):
        w.update(observation=obs(step=i, boxes={"door": (x, 0, x + 100, 100)}))
    h = w.box_history("door")
    assert h.recent == [(5, 0, 105, 100), (10, 0, 110, 100), (15, 0, 115, 100)]
    assert h.verified is None
    assert w.object_box("door") == (15, 0, 115, 100)             # nothing verified -> latest


def test_verified_box_is_the_box_the_working_tap_used():
    w = WorldModel()
    w.update(observation=obs(boxes={"door": (0, 0, 100, 100)}))
    w.update(observation=obs("study", step=1), feedback=fb(1, "door", after="study", changed=True))
    h = w.box_history("door", "hall")
    assert h.verified == (0, 0, 100, 100) and h.verified_step == 1
    w.update(observation=obs(step=2, boxes={"door": (6, 4, 104, 98)}))              # jitter
    assert w.object_box("door") == (0, 0, 100, 100)                                 # keep the verified one
    w.update(observation=obs(step=3, boxes={"door": (600, 600, 700, 700)}))          # it really moved
    assert w.object_box("door") == (600, 600, 700, 700)
    assert w.box_history("door").verified == (0, 0, 100, 100)                       # kept apart, not pushed out


def test_failed_tap_does_not_verify_a_box():
    w = WorldModel()
    w.update(observation=obs(boxes={"door": (0, 0, 100, 100)}))
    w.update(observation=obs(step=1), feedback=fb(1, "door", changed=False))
    assert w.box_history("door").verified is None


def test_box_history_survives_hiding_and_episode_reset_and_is_a_copy():
    w = WorldModel()
    w.update(observation=obs(boxes={"box": (1, 1, 9, 9)}))
    w.update(observation=obs(step=1, hotspots=("door",)))
    assert w.object_box("box", "hall") == (1, 1, 9, 9)
    w.start_episode()
    assert w.object_box("box", "hall") == (1, 1, 9, 9)
    w.box_history("box", "hall").recent.clear()
    assert w.object_box("box", "hall") == (1, 1, 9, 9)
    assert w.object_box("nope", "hall") is None and w.object_box("box", "nowhere") is None


def test_best_box_policy():
    assert rules.best_box(BoxHistory()) is None
    assert rules.best_box(BoxHistory(verified=(0, 0, 10, 10))) == (0, 0, 10, 10)
    assert rules.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert rules.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


# ------------------------------------------------------------------ puzzles
def move(step, scene, kind=ActionKind.TAP):
    """A board move: an untargeted action on the open puzzle (how solve_puzzle acts)."""
    return fb(step, None, before=scene, after=scene, changed=True, kind=kind)


def test_puzzle_solved_after_several_frames_without_it():
    w = WorldModel()
    w.update(observation=obs("board", puzzle="queens"))
    w.update(observation=obs("board", step=1, puzzle="queens"), feedback=move(1, "board"))
    w.update(observation=obs("board", step=2), feedback=move(2, "board"))      # gone once: not enough yet
    assert w.state.puzzle_outcomes == [] and w.state.open_puzzle.missing == 1
    w.update(observation=obs("board", step=3))                                  # gone twice: solved
    assert [(o.kind, o.solved, o.moves) for o in w.state.puzzle_outcomes] == [("queens", True, 2)]
    assert w.state.solved_puzzles == ["board/queens"]
    assert w.to_planning_state().solved_puzzles == ("board/queens",)
    w.start_episode()
    assert w.state.puzzle_outcomes == [] and w.state.solved_puzzles == [] and w.state.open_puzzle is None


def test_one_missed_frame_is_a_flicker_not_a_solve():
    w = WorldModel()
    w.update(observation=obs("board", puzzle="sliding"))
    w.update(observation=obs("board", step=1), feedback=move(1, "board"))       # perception missed it once
    w.update(observation=obs("board", step=2, puzzle="sliding"), feedback=move(2, "board"))
    assert w.state.puzzle_outcomes == [] and w.state.solved_puzzles == []
    op = w.state.open_puzzle
    assert (op.kind, op.moves, op.missing) == ("sliding", 2, 0)               # the same attempt goes on


def test_reward_right_when_it_vanishes_is_enough():
    w = WorldModel()
    w.update(observation=obs("board", puzzle="sliding"))
    w.update(observation=obs("board", step=1, inv=["key"]),
             feedback=fb(1, None, before="board", after="board", changed=True, gained=["key"]))
    assert [(o.kind, o.solved) for o in w.state.puzzle_outcomes] == [("sliding", True)]


def test_leaving_while_it_is_gone_but_unconfirmed_is_neutral():
    w = WorldModel()
    w.update(observation=obs("board", puzzle="sliding"))
    w.update(observation=obs("board", step=1), feedback=move(1, "board"))
    w.update(observation=obs("hall", step=2), feedback=fb(2, "back", before="board", after="hall", changed=True))
    assert w.state.puzzle_outcomes == [] and w.state.open_puzzle is None


def test_puzzle_that_vanishes_untouched_is_neutral():
    w = WorldModel()
    w.update(observation=obs("board", puzzle="queens"))
    w.update(observation=obs("board", step=1))
    w.update(observation=obs("board", step=2))
    assert w.state.puzzle_outcomes == [] and w.state.solved_puzzles == [] and w.state.open_puzzle is None


def test_solved_frames_is_configurable():
    with pytest.raises(ValueError):
        WorldModel(puzzle_solved_frames=0)
    w = WorldModel(puzzle_solved_frames=1)
    w.update(observation=obs("board", puzzle="queens"))
    w.update(observation=obs("board", step=1), feedback=move(1, "board"))
    assert [o.solved for o in w.state.puzzle_outcomes] == [True]


def test_leaving_an_untouched_puzzle_is_neutral():
    w = WorldModel()
    w.update(observation=obs("board", puzzle="sliding"))
    w.update(observation=obs("hall", step=1), feedback=fb(1, "back", before="board", after="hall", changed=True))
    assert w.state.puzzle_outcomes == [] and w.state.solved_puzzles == []


def test_leaving_after_board_moves_means_the_solver_failed():
    w = WorldModel()
    w.update(observation=obs("board", puzzle="sliding"))
    w.update(observation=obs("board", step=1, puzzle="sliding"), feedback=move(1, "board", ActionKind.WAIT))
    w.update(observation=obs("hall", step=2), feedback=fb(2, "back", before="board", after="hall", changed=True))
    assert [(o.kind, o.solved, o.moves) for o in w.state.puzzle_outcomes] == [("sliding", False, 1)]
    w.update(observation=obs("board", step=3, puzzle="sliding"))                 # back again: counter restarted
    w.update(observation=obs("hall", step=4))
    assert len(w.state.puzzle_outcomes) == 1


def test_hotspot_taps_on_a_puzzle_screen_are_not_board_moves():
    w = WorldModel()
    w.update(observation=obs("board", puzzle="queens"))
    w.update(observation=obs("board", step=1, puzzle="queens"), feedback=fb(1, "box", before="board", after="board"))
    op = w.state.open_puzzle
    assert (op.moves, op.actions) == (0, 1)        # an action on it (counts as evidence), not a board move


# ------------------------------------------------------------------ save / load
def _rich_world() -> WorldModel:
    w = WorldModel()
    w.update(observation=obs(inv=["key"], states={"door": "locked"}, boxes={"door": (0, 0, 100, 100)},
                             texts=["code 12"]))
    w.update(facts=[known("hall/box", "gives", "gem")])
    w.update(observation=obs("exit", step=1), feedback=fb(1, "door", item="key", after="exit", changed=True))
    w.update(observation=obs("board", step=2, puzzle="queens", puzzle_state={"n": 4}))
    w.update(observation=obs("board", step=3), feedback=move(3, "board"))
    w.update(observation=obs("board", step=4))
    w.update(facts=[known("hall/box", "gives", "coin", step=4)])
    return w


def test_roundtrip_keeps_every_new_table(tmp_path):
    w = _rich_world()
    p = tmp_path / "mem.json"
    w.save(p)
    w2 = WorldModel.load(p)
    assert w2.state == w.state
    assert w2.object_box("door", "hall") == w.object_box("door", "hall") == (0, 0, 100, 100)
    assert w2.contradictions() == w.contradictions() and len(w2.contradictions()) == 1
    assert w2.to_planning_state() == w.to_planning_state()
    assert w2.contradiction() is None                                   # 'fresh' is per update, never saved


def test_load_file_written_before_the_new_tables(tmp_path):
    w = _rich_world()
    data = json.loads(w.state.model_dump_json())
    for k in ("contradictions", "puzzle_outcomes"):
        data.pop(k)
    for rec in data["scenes"].values():
        rec.pop("boxes")
    p = tmp_path / "old.json"
    p.write_text(json.dumps(data))
    w2 = WorldModel.load(p)
    assert w2.contradictions() == [] and w2.object_box("door", "hall") is None
    assert w2.fact("hall/door", "opens_with").value == "key"
