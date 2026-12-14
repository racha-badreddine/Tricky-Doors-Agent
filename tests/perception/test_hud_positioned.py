from pathlib import Path

import pytest
from PIL import Image

from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.hotspot_history import HotspotContext, HotspotFrame, HotspotHistory, HotspotSample
from tricky_doors.perception.hud import inspect_hud, inspect_positioned_hud
from tricky_doors.perception.hud_guard import hud_box_rejection
from tricky_doors.perception.tap_candidates import TapPointEvidence, generate_tap_candidates

SHOTS = Path(__file__).resolve().parents[2] / "fixtures/screenshots/world01"
KITCHEN = SHOTS / "kitchen/overview/fridge_closed.jpg"
DARK = SHOTS / "living_room/overview/dark_empty_inventory.jpg"
LIGHT_SWITCH = (1987, 967, 2087, 1045)


@pytest.mark.parametrize("size", [(1600, 720), (2340, 1080), (2400, 1080), (1170, 540)])
def test_positioned_hud_reports_hint_badge_shop_entry_and_inventory_at_phone_sizes(size):
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    with Image.open(KITCHEN) as picture:
        frame = picture.convert("RGB").resize(size)
    ui, items, visible = inspect_positioned_hud(frame)
    roles = {row.label: row for row in ui}
    assert set(roles) == {"menu", "hint", "hint_counter", "back", "currency_hud", "currency_plus", "inventory_strip"}
    _, legacy_items, _ = inspect_hud(frame)
    assert items == legacy_items and [row.slot_index for row in items] == [0, 1]
    assert visible["hint_counter"] and visible["currency_hud"]
    geometry = ScreenGeometry(size)
    reported = geometry.denormalize_bbox(ScreenGeometry((2340, 1080)).normalize_bbox(LIGHT_SWITCH))
    rejection = hud_box_rejection(reported, (roles["hint_counter"].bbox,), 0.50, source="test")
    assert rejection["reason"] == "center_in_hud"
    assert rejection["overlap_fraction"] >= 0.90
    assert ScreenGeometry(size, roles["currency_hud"].bbox).contains_bbox(roles["currency_plus"].bbox)


def test_empty_strip_and_dimmed_controls_are_protected_without_creating_items():
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    with Image.open(DARK) as picture:
        ui, items, visible = inspect_positioned_hud(picture.convert("RGB"))
    roles = {row.label: row for row in ui}
    assert not items and visible["inventory_strip"]
    assert {"hint_counter", "currency_hud", "back_inactive", "shop_inactive"} <= roles.keys()
    assert {"currency_plus", "back"}.isdisjoint(roles)
    assert hud_box_rejection((495, 635, 535, 680), (roles["inventory_strip"].bbox,), 0.50, source="test")


def test_overlap_uses_union_and_allows_small_boundary_contact():
    regions = ((20, 0, 40, 20), (25, 0, 40, 20))
    assert hud_box_rejection((0, 0, 30, 20), regions, 0.50, source="test") is None
    disjoint = ((0, 0, 16, 20), (29, 0, 40, 20))
    result = hud_box_rejection((0, 0, 40, 20), disjoint, 0.50, source="test")
    assert result["reason"] == "hud_overlap" and result["overlap_fraction"] == 0.675


def test_candidate_points_and_history_respect_current_hud_but_ui_can_be_tapped():
    context = HotspotContext("scene", "room", "same")
    geometry = ScreenGeometry((1600, 720))
    counter = (1340, 640, 1432, 696)
    current = HotspotFrame(context, geometry, 2, (counter,), 0.50)
    earlier = HotspotFrame(context, geometry, 1)
    sample = HotspotSample(current, (1340, 600, 1420, 643), "unknown")
    stale = HotspotSample(earlier, (1340, 618, 1420, 674), "unknown")
    rejected = []
    taps = generate_tap_candidates(sample, HotspotHistory("stale", stale),
                                   verified=(TapPointEvidence(earlier, (1380, 650), "tap"),), action_context="tap",
                                   hud_rejections=rejected)
    assert [tap.point for tap in taps] == [(1380, 621)]
    assert {row["source"] for row in rejected} == {"history_current_hud", "tap_candidate"}
    back = HotspotSample(current, counter, "ui", "back")
    assert generate_tap_candidates(back)[0].point == (1386, 668)
