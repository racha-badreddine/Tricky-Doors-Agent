"""Grid cells and coverage for a close-up sweep (issue #89)."""

from __future__ import annotations

import pytest
from explore_helpers import hs, see, tap

from tricky_doors.exploration.sweep import (
    SWEEP_DEFAULTS,
    game_area,
    is_closeup,
    sweep_cells,
    sweep_grid,
    sweep_options,
    sweep_remaining,
    untried_objects,
)
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.sim.simulator import SimDevice, SimPerceiver

# Landscape HUD row and currency corner, as in the phone / live_like scenario.
HUD = [
    hs("menu", "ui", "menu", (170, 946, 290, 1064)),
    hs("hint", "ui", "hint", (1854, 945, 1970, 1065)),
    hs("back", "ui", "back", (2106, 946, 2226, 1064)),
    hs("currency", "ui", "currency", (2126, 0, 2324, 75)),
    hs("plus", "ui", "+", (2251, 4, 2317, 72)),
]
# Game area 2324 x 945; 6 x 4 cells: centres x 194 581 968 1356 1743 2130, y 118 354 591 827.
CENTRE = (968, 354)         # the first cell of the order
PEN = (900, 300, 1040, 400)         # contains CENTRE
LAMP = (1300, 300, 1420, 400)       # contains (1356, 354)


def closeup(*extra, hud=HUD) -> WorldModel:
    w = WorldModel()
    see(w, "c", *extra, *hud)
    return w


def by_xy(cells):
    return {c.xy: c for c in cells}


# ------------------------------------------------------------------ game area
def test_game_area_is_the_screen_above_the_hud_row():
    w = closeup()
    assert game_area(w, "c") == (0, 0, 2324, 945)
    assert is_closeup(w, "c")
    assert not is_closeup(closeup(hud=[]), "c")             # no back control: an overview


def test_no_screen_estimate_means_no_cells():
    w = closeup(hud=[HUD[2]])                               # one HUD control: the estimate is not trusted
    assert game_area(w, "c") is None
    assert sweep_grid(w, "c") == [] and sweep_cells(w, "c") == [] and sweep_remaining(w, "c") == 0
    assert sweep_cells(WorldModel(), "nowhere") == []


def test_known_screen_replaces_the_estimate():
    w = closeup(hud=[])
    cells = sweep_cells(w, "c", screen=(2340, 1080))        # the caller knows the frame size
    assert len(cells) == 24 and max(c.xy[1] for c in cells) < 1080


def test_options_are_checked():
    with pytest.raises(ValueError, match="sweep_grid"):
        sweep_options({"sweep_grid": [6]})
    with pytest.raises(ValueError, match="sweep_passes"):
        sweep_options({"sweep_passes": 3})
    assert sweep_options()["sweep_grid"] == SWEEP_DEFAULTS["sweep_grid"]
    assert sweep_options({"sweep_grid": [3, 2]})["attempt_penalty"] == 0.6      # explore's options are kept


# ------------------------------------------------------------------ masks
def test_open_cells_avoid_hud_and_currency():
    w = closeup()
    boxes = [h.bbox for h in HUD]
    for grid in ([6, 4], [24, 12]):
        cells = sweep_cells(w, "c", {"sweep_grid": grid})
        assert cells
        assert not [c for c in cells if any(b[0] <= c.xy[0] <= b[2] and b[1] <= c.xy[1] <= b[3] for b in boxes)]
        assert all(c.xy[1] < 945 for c in cells)            # nothing in the bottom HUD row


def test_hud_controls_inside_the_area_are_masked_with_a_margin():
    w = closeup(hs("shop_btn", "unknown", "shop", (950, 340, 990, 370)))        # blocked word, not a strip control
    c = by_xy(sweep_grid(w, "c"))[CENTRE]
    assert (c.status, c.reason) == ("masked", "HUD 'shop'")
    near = closeup(hs("shop_btn", "unknown", "shop", (1010, 340, 1050, 370)))     # 20 px right of the cell's centre
    assert by_xy(sweep_grid(near, "c"))[CENTRE].status == "open"                  # beyond the 12 px margin
    assert by_xy(sweep_grid(near, "c", {"sweep_mask_margin": 60}))[CENTRE].status == "masked"


def test_inventory_points_are_masked():
    w = closeup()
    assert by_xy(sweep_grid(w, "c"))[CENTRE].status == "open"
    c = by_xy(sweep_grid(w, "c", inventory_points=[(990, 380)]))[CENTRE]
    assert (c.status, c.reason) == ("masked", "inventory")


def test_currency_corner_is_masked_even_without_a_currency_control():
    w = closeup(hud=HUD[:3])                                # menu, hint, back only
    cells = sweep_grid(w, "c", {"sweep_grid": [24, 12]})
    fixed = [c for c in cells if c.reason == "fixed HUD area"]
    assert fixed and all(c.xy[0] > 0.88 * 2226 and c.xy[1] < 0.09 * 1065 for c in fixed)


# ------------------------------------------------------------------ coverage
def test_cells_under_tried_boxes_are_skipped_and_untried_ones_are_left_to_explore():
    w = closeup(hs("pen", bbox=PEN), hs("lamp", bbox=LAMP))
    cells = by_xy(sweep_grid(w, "c"))
    assert cells[CENTRE].status == "detected" and "untried object 'pen'" in cells[CENTRE].reason
    assert cells[(1356, 354)].status == "detected"
    tap(w, 1, "pen", "c")                                   # no effect, but tried
    cells = by_xy(sweep_grid(w, "c"))
    assert (cells[CENTRE].status, cells[CENTRE].reason) == ("covered", "inside tried 'pen'")
    assert cells[(1356, 354)].status == "detected"
    assert [h.id for h in untried_objects(w, "c")] == ["lamp"]          # back is not an object
    assert CENTRE not in {c.xy for c in sweep_cells(w, "c")}


def test_a_re_id_d_or_vanished_object_still_covers_its_cell():
    w = closeup(hs("pen", bbox=PEN))
    tap(w, 1, "pen", "c")
    see(w, "c", hs("hotspot_9f2a", bbox=(902, 302, 1042, 402)), *HUD, step=2)    # same object, new id, 2 px off
    assert by_xy(sweep_grid(w, "c"))[CENTRE].status == "covered"
    see(w, "c", *HUD, step=3)                                                    # gone from the screen
    assert by_xy(sweep_grid(w, "c"))[CENTRE].status == "covered"


def test_a_big_tried_box_covers_only_the_cell_holding_its_centre():
    desk = (200, 100, 2000, 900)                            # centre (1100, 500) lies in the cell at (968, 591)
    # kind "container": an "unknown" box this large (57% of the screen) is dropped by the box rules (#92)
    w = closeup(hs("desk", kind="container", bbox=desk))
    assert by_xy(sweep_grid(w, "c"))[(581, 354)].status == "detected"            # untried: explore's job
    tap(w, 1, "desk", "c")
    cells = sweep_grid(w, "c")
    covered = [c for c in cells if c.status == "covered"]
    assert [c.xy for c in covered] == [(968, 591)]
    assert covered[0].reason == "holds the centre of tried 'desk'"
    assert not [c for c in cells if c.status == "detected"]
    assert len(sweep_cells(w, "c")) == 24 - 1 - len([c for c in cells if c.status == "masked"])


def test_tapped_points_cover_nearby_cells():
    w = closeup()
    assert by_xy(sweep_grid(w, "c", tapped_points=[(1100, 500)]))[CENTRE].status == "open"     # between cells
    near = by_xy(sweep_grid(w, "c", tapped_points=[(1060, 354)]))[CENTRE]                       # 92 px: within 0.25 cell
    assert (near.status, near.reason) == ("covered", "tap near (1060, 354)")
    far = by_xy(sweep_grid(w, "c", tapped_points=[(1070, 354)]))[CENTRE]                        # 102 px: beyond it
    assert far.status == "open"
    assert sweep_remaining(w, "c", tapped_points=[CENTRE]) == sweep_remaining(w, "c") - 1


# ------------------------------------------------------------------ order, grid shape, passes
def test_order_is_centre_out_and_deterministic():
    w = closeup()
    cells = sweep_cells(w, "c")
    assert [c.xy for c in cells[:4]] == [(968, 354), (1356, 354), (968, 591), (1356, 591)]
    assert cells == sweep_cells(w, "c")
    d = [(c.col + 0.5 - 3) ** 2 + (c.row + 0.5 - 2) ** 2 for c in cells]      # distance from the middle, in cells
    assert d == sorted(d)


def test_portrait_area_swaps_the_grid():
    hud = [hs("menu", "ui", "menu", (60, 1760, 200, 1880)), hs("hint", "ui", "hint", (400, 1760, 540, 1880)),
           hs("back", "ui", "back", (880, 1760, 1020, 1880))]
    cells = sweep_cells(closeup(hud=hud), "c")
    assert len(cells) == 24 and len({c.xy[0] for c in cells}) == 4 and len({c.xy[1] for c in cells}) == 6


def test_second_pass_adds_a_half_cell_shifted_grid_after_the_first():
    w = closeup()
    one, two = sweep_grid(w, "c"), sweep_grid(w, "c", {"sweep_passes": 2})
    assert len(one) == 24 and len(two) == 24 + 5 * 3
    assert [c.pass_no for c in two] == [1] * 24 + [2] * 15
    assert two[:24] == one
    assert {c.xy for c in two if c.pass_no == 2} >= {(387, 236), (775, 473), (1937, 709)}      # interior corners
    # a one-row grid has no interior corners
    assert not [c for c in sweep_grid(w, "c", {"sweep_passes": 2, "sweep_grid": [6, 1]}) if c.pass_no == 2]


def test_first_pass_taps_do_not_cover_second_pass_cells():
    w = closeup()
    firsts = [c.xy for c in sweep_cells(w, "c")]
    left = sweep_cells(w, "c", {"sweep_passes": 2}, tapped_points=firsts)
    assert left and all(c.pass_no == 2 for c in left) and len(left) == 15


def test_a_small_object_between_first_pass_centres_is_met_in_the_second_pass():
    small = (745, 445, 805, 500)
    hit = lambda c: small[0] <= c.xy[0] <= small[2] and small[1] <= c.xy[1] <= small[3]       # noqa: E731
    w = closeup()
    assert not [c for c in sweep_cells(w, "c") if hit(c)]
    second = [c for c in sweep_cells(w, "c", {"sweep_passes": 2}) if hit(c)]
    assert [c.pass_no for c in second] == [2]


# ------------------------------------------------------------------ unstable ids
def test_coverage_holds_when_every_hotspot_gets_a_new_id_each_frame():
    dev = SimDevice("sweep_closeup")
    dev.scene = "desk_closeup"
    w = WorldModel()

    def cells() -> dict[tuple[int, int], str]:
        return {(c.row, c.col): c.status for c in sweep_grid(w, "desk_closeup")}

    obs = SimPerceiver(id_noise=1.0, noise_seed=0).observe(dev.screenshot(), 0)
    w.update(observation=obs)
    before = cells()
    lamp = next(h for h in obs.hotspots if h.label == "lamp")
    dev.tap(*lamp.center)
    tap(w, 0, lamp.id, "desk_closeup")
    after = [cells()]
    for step in range(1, 4):                                    # new ids and up to 6 px of shift every frame
        w.update(observation=SimPerceiver(id_noise=1.0, noise_seed=step).observe(dev.screenshot(), step))
        after.append(cells())
    assert before[(1, 2)] == "detected"                         # the lamp's cell (row 1, column 2), before the tap
    assert all(a == after[0] for a in after)
    assert after[0][(1, 2)] == "covered"
    assert [k for k, v in after[0].items() if v == "covered"] == [(1, 2)]


def test_point_cover_lets_the_cell_under_a_big_box_centre_be_swept():
    """21 Dec run 081436: the ruby lies in the cell that the mask close-up's centre tap had covered."""
    desk = (200, 100, 2000, 900)                            # centre (1100, 500), 132 px from the cell's (968, 591)
    w = closeup(hs("desk", kind="container", bbox=desk))
    tap(w, 1, "desk", "c")
    cell = by_xy(sweep_grid(w, "c", {"sweep_big_box_cover": "point"}))[(968, 591)]
    assert cell.status == "open"
    near = by_xy(sweep_grid(w, "c", {"sweep_big_box_cover": "point"}))[CENTRE]
    assert near.status in ("open", "covered")
    import pytest
    with pytest.raises(ValueError):
        sweep_grid(w, "c", {"sweep_big_box_cover": "box"})
