import sys
from pathlib import Path

import pytest

from tricky_doors.core.config import TextFeedbackCfg
from tricky_doors.perception.action_text import StripOCR


@pytest.fixture(scope="module")
def reader():
    import os

    pytest.importorskip("tesserocr")
    pytest.importorskip("cv2")
    ocr = StripOCR(TextFeedbackCfg(tessdata=os.environ.get("TD_TEST_TESSDATA")))
    ocr._open_backend()
    if ocr._unavailable:
        pytest.skip("English Tesseract language data unavailable")
    return ocr


@pytest.mark.parametrize(("relative", "expected"), [
    ("kitchen/table_cups/cups_glued_message.jpg", "The cups are glued to the table."),
    ("living_room/sofa_pillows/pillow_message.jpg", "There's something in the pillow."),
    ("kitchen/under_sink/water_supply/pipes_and_valves.jpg", "Something is missing for the water supply."),
    ("living_room/chessboard/instructions.jpg", None),
    ("kitchen/microwave_dial_clue/four_dial_diagram.jpg", None),
    ("living_room/window_box/open_recess_covered.jpg", None),
])
def test_golden_strip(reader, relative, expected):
    result = reader.read(Path("fixtures/screenshots/world01") / relative)
    if expected is None:
        assert result.message is None
    else:
        assert result.message.text == expected
        assert result.message.confidence >= 0.85
        assert result.message.bbox[3] < 50


@pytest.mark.parametrize("width", [1600, 1560])
def test_synthetic_multiline_and_hud(reader, width):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (width, 720), (20, 20, 20))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=19)
    draw.text((width - 60, 8), "250", font=font, fill="white")
    draw.text((width // 2, 300), "Puzzle instructions", font=font, fill="white", anchor="mt")
    assert reader.read(image).message is None

    draw.text((width // 2, 5), "Try slot 2.", font=font, fill="white", anchor="mt")
    draw.text((width // 2, 26), "Keep 3 pieces.", font=font, fill="white", anchor="mt")
    result = reader.read(image)
    assert result.message.text == "Try slot 2.\nKeep 3 pieces."


def test_low_contrast_rejected(reader):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1600, 720), (35, 35, 35))
    ImageDraw.Draw(image).text((800, 12), "There is something inside.", fill=(110, 110, 110),
                              font=ImageFont.load_default(size=28), anchor="mt")
    assert reader.read(image).message is None


def test_unavailable_backend_degrades():
    ocr = StripOCR(TextFeedbackCfg(tessdata="/unlikely-to-exist/tessdata"))
    assert ocr.read(b"invalid").status == "backend_unavailable"
    assert ocr.read(b"invalid again").status == "backend_unavailable"


def test_missing_native_ocr_package_degrades(monkeypatch):
    monkeypatch.setitem(sys.modules, "tesserocr", None)
    assert StripOCR(TextFeedbackCfg()).read(b"invalid").status == "backend_unavailable"
