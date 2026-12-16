"""A puzzle screen perception does not report (exploration/puzzle_screen.py, issue #107)."""

from __future__ import annotations

import pytest
from explore_helpers import hs, see, tap

from tricky_doors.exploration.puzzle_screen import unrecognized_puzzle
from tricky_doors.exploration.scoring import explore_options
from tricky_doors.exploration.sweep import sweep_remaining
from tricky_doors.exploration.unproductive import leave_target
from tricky_doors.memory.world_model import WorldModel

HUD = [hs("menu", "ui", "menu", (160, 940, 300, 1070)), hs("hint", "ui", "hint", (1850, 940, 1990, 1070)),
       hs("back", "ui", "back", (2100, 940, 2235, 1070)), hs("plus", "ui", "currency_plus", (2250, 0, 2340, 74))]
BOARD = hs("p", label="large puzzle structure", bbox=(500, 120, 1930, 450))


def closeup(*spots):
    w = WorldModel()
    see(w, "c", *HUD, *spots)
    return w


def test_a_dominant_puzzle_box_or_its_parts_name_the_screen():
    assert unrecognized_puzzle(closeup(BOARD), "c")
    parts = [hs(f"m{i}", label="puzzle mechanism", bbox=(500 + 300 * i, 300, 650 + 300 * i, 480)) for i in range(5)]
    assert unrecognized_puzzle(closeup(*parts), "c")                      # each ~1% of the screen
    assert not unrecognized_puzzle(closeup(parts[0]), "c")                # one small part: not the screen


def test_a_puzzle_piece_is_a_thing_and_a_room_is_not_a_puzzle_screen():
    assert not unrecognized_puzzle(closeup(hs("w", label="wooden puzzle piece", bbox=BOARD.bbox)), "c")
    room = WorldModel()
    see(room, "r", HUD[0], HUD[1], HUD[3], BOARD)                          # no back control
    assert not unrecognized_puzzle(room, "r")


def test_words_are_an_option():
    assert not unrecognized_puzzle(closeup(BOARD), "c", {"unrecognized_puzzle_words": ["riddle"]})


def test_no_sweep_there():
    assert sweep_remaining(closeup(BOARD), "c") == 0
    assert sweep_remaining(closeup(hs("t", label="table", bbox=BOARD.bbox)), "c") > 0


@pytest.mark.parametrize("wait", [False, True])
def test_leaves_as_soon_as_nothing_is_untried(wait):
    w = closeup(BOARD)
    opts = explore_options({"unproductive_wait_untried": wait})
    assert leave_target(w, opts) is None                                   # the board itself is untried
    tap(w, 1, "p", "c")
    assert leave_target(w, opts).id == "back"                              # one tap, not four


def test_no_grace_on_a_puzzle_screen():
    """With one object never tapped the normal rule delays the exit; here it does not."""
    spots = [hs(f"m{i}", label="puzzle mechanism", bbox=(500 + 250 * i, 300, 650 + 250 * i, 480)) for i in range(6)]
    plain = [s.model_copy(update={"label": "switch"}) for s in spots[:5]]
    for shown, leaves in ((spots, True), ([*plain, spots[5].model_copy(update={"label": "switch"})], False)):
        w = closeup(*shown)
        for step, s in enumerate(shown[:5], 1):
            tap(w, step, s.id, "c")
        assert (leave_target(w, explore_options()) is not None) is leaves

