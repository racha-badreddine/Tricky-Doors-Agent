"""The HUD detector uses visual evidence at the current screenshot resolution."""

from PIL import Image, ImageDraw

from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.hud import inspect_hud


def test_layout_scales_and_reports_noncontiguous_slots_independently():
    image = Image.new("RGB", (400, 180), "black")
    draw = ImageDraw.Draw(image)
    draw.rectangle((112, 150, 286, 179), fill=(110, 110, 110))
    draw.rectangle((115, 152, 283, 179), fill=(36, 24, 16))
    draw.rectangle((121, 159, 127, 167), fill="white")
    draw.rectangle((169, 159, 176, 170), fill="white")
    draw.rectangle((31, 160, 47, 174), fill=(20, 130, 175))
    draw.rectangle((120, 24, 289, 145), fill=(20, 130, 175))

    ui, items, visible = inspect_hud(image.resize((800, 540)))

    assert visible["menu"] and visible["inventory_strip"]
    assert {obj.label for obj in ui} == {"menu", "inventory_strip"}
    strip = next(obj for obj in ui if obj.label == "inventory_strip")
    assert strip.bbox[:2] == (224, 450) and 570 <= strip.bbox[2] <= 576 and strip.bbox[3] == 540
    assert [item.slot_index for item in items] == [0, 2]
    geometry = ScreenGeometry((800, 540), strip.bbox)
    assert all(geometry.contains_bbox(item.bbox) for item in items)
    assert all(obj.record()["confidence"] is None and obj.record()["tap_verified"] is False for obj in ui + items)


def test_center_panel_does_not_create_ui_and_missing_hud_stays_absent():
    image = Image.new("RGB", (100, 70), "black")
    ImageDraw.Draw(image).rectangle((27, 7, 73, 59), fill=(20, 130, 175))
    ui, slots, visible = inspect_hud(image)
    assert ui == slots == [] and not any(visible.values())
