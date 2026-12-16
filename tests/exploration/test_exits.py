"""How likely a box leads away from the screen (exploration/exits.py, issue #105)."""

from __future__ import annotations

from explore_helpers import hs, see, tap

from tricky_doors.exploration.exits import exit_likelihood, likely_exit
from tricky_doors.memory.world_model import WorldModel

HUD = [hs("menu", "ui", "menu", (160, 940, 300, 1070)), hs("back", "ui", "back", (2100, 940, 2235, 1070)),
       hs("plus", "ui", "currency_plus", (2250, 0, 2340, 74))]


def closeup(*spots):
    w = WorldModel()
    see(w, "c", *HUD, *spots)
    return w


def test_back_and_a_known_transition_are_certain():
    stairs = hs("s", label="thing", bbox=(100, 100, 200, 200))
    w = closeup(stairs)
    assert exit_likelihood(w, "c", HUD[1]) == 1.0
    assert exit_likelihood(w, "c", stairs) == 0.0
    tap(w, 1, "s", "c", after="d")
    see(w, "c", *HUD, stairs, step=1)
    assert exit_likelihood(w, "c", stairs) == 1.0


def test_door_kind_and_exit_words():
    door = hs("d", "door", "thing", (100, 100, 200, 200))
    lock = hs("l", label="rusty padlock", bbox=(400, 100, 500, 200))
    keyboard = hs("k", label="keyboard", bbox=(700, 100, 800, 200))
    w = closeup(door, lock, keyboard)
    assert exit_likelihood(w, "c", door) == 0.8
    assert exit_likelihood(w, "c", lock) == 0.6
    assert exit_likelihood(w, "c", keyboard) == 0.0           # whole words only
    assert not likely_exit(w, "c", lock, {"exit_threshold": 0.7})


def test_the_big_object_of_a_closeup_only():
    barrel = hs("b", label="wooden barrel", bbox=(700, 130, 1620, 430))
    assert exit_likelihood(closeup(barrel), "c", barrel) == 0.7
    room = WorldModel()
    see(room, "r", HUD[0], HUD[2], barrel)                     # no back control: a room
    assert exit_likelihood(room, "r", barrel) == 0.0


def test_a_big_pickup_is_not_an_exit_and_no_screen_means_no_size_signal():
    paper = hs("m", "item", "old map", (700, 130, 1620, 530))
    assert exit_likelihood(closeup(paper), "c", paper) == 0.0
    barrel = hs("b", label="wooden barrel", bbox=(700, 130, 1620, 430))
    blind = WorldModel()
    see(blind, "c", HUD[1], barrel)                            # one HUD control: the screen is unknown
    assert exit_likelihood(blind, "c", barrel) == 0.0
    assert exit_likelihood(blind, "c", barrel, screen=(2340, 1080)) == 0.7
