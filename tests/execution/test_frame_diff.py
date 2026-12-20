"""frame_diff: a cheap 'did the screen change' check on screenshots (fast path of the agent)."""

from io import BytesIO

import pytest

Image = pytest.importorskip("PIL.Image")
pytest.importorskip("numpy")

from tricky_doors.execution.frame_diff import compare  # noqa: E402

W, H = 2340, 1080


def _room(seed=0):
    """A textured landscape screen (noise-free, like a game frame)."""
    im = Image.new("RGB", (W, H), (90, 60, 30))
    px = im.load()
    for x in range(0, W, 7):
        for y in range(0, H, 9):
            px[x, y] = (110 + (x * 7 + y * 3 + seed) % 40, 70, 40)
    return im


def _png(im):
    buf = BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _paint(im, box, colour):
    out = im.copy()
    out.paste(colour, box)
    return out


def test_identical_frames_did_not_change():
    a = _room()
    c = compare(_png(a), _png(a), _png(a))
    assert c is not None and not c.changed and c.game_blocks == 0


def test_an_object_taken_from_the_scene_is_a_change():
    a = _room()
    b = _paint(a, (1700, 590, 1790, 740), (200, 200, 220))          # a key-sized object disappears / appears
    c = compare(a, b, b)
    assert c.changed and c.game_blocks >= 3


def test_animated_areas_are_ignored():
    a = _room()
    b = _paint(a, (400, 200, 900, 600), (20, 90, 200))               # "water" differs from the reference ...
    b2 = _paint(a, (400, 200, 900, 600), (40, 140, 230))             # ... and keeps moving between the two shots
    assert compare(a, b).changed                                      # without the second shot: a change
    c = compare(a, b, b2)
    assert not c.changed and c.animated_blocks > 0


def test_a_screen_still_in_transition_counts_as_changed():
    """A zoom still running moves most of the screen between the two shots: we cannot tell, so perceive."""
    a = _room()
    mid = _paint(a, (0, 0, 2340, 880), (20, 20, 20))                  # most of the game area, still moving ...
    later = _paint(a, (0, 0, 2340, 880), (60, 60, 60))
    c = compare(a, mid, later)
    assert c.changed and c.animated_blocks > 0


def test_hud_band_is_ignored_but_the_inventory_strip_counts():
    a = _room()
    hint = _paint(a, (1850, 945, 1970, 1065), (255, 255, 0))          # the hint button glows: not a change
    assert not compare(a, hint, hint).changed
    item = _paint(a, (700, 920, 860, 1060), (230, 230, 230))          # an item lands in the inventory strip
    c = compare(a, item, item)
    assert c.changed and c.inventory_blocks >= 3 and c.game_blocks == 0


def test_inventory_animation_forces_fresh_perception_even_if_first_shot_is_unchanged():
    from tricky_doors.execution.frame_diff import looks_stable

    before = _room()
    landed = _paint(before, (700, 920, 860, 1060), (230, 230, 230))
    for first, second in ((before, landed), (landed, before)):
        diff = compare(before, first, second)
        assert diff.changed and diff.unsettled and diff.game_blocks == 0
        assert not looks_stable(first, second)


def test_unsupported_frames_give_none():
    assert compare({"scene": "a"}, {"scene": "a"}) is None             # simulator frames
    assert compare(_room(), Image.new("RGB", (1600, 720))) is None    # different sizes


def test_looks_stable_tolerates_animated_scenery_but_not_a_transition():
    from tricky_doors.execution.frame_diff import looks_stable

    a = _room()
    flicker = _paint(a, (400, 200, 520, 300), (20, 90, 200))          # a small animated patch (water, a flame)
    assert looks_stable(a, flicker) is True
    zoom = _paint(a, (0, 0, 2340, 880), (20, 20, 20))                 # most of the screen still changing
    assert looks_stable(a, zoom) is False
    assert looks_stable({"a": 1}, {"a": 1}) is None                     # simulator frames: unknown


def test_stable_frame_stops_at_a_visually_stable_pair():
    from tricky_doors.execution.capture import stable_frame

    a = _room()
    frames = [_png(_paint(a, (400, 200, 520, 300), c)) for c in [(20, 90, 200), (40, 140, 230), (20, 90, 200)] * 3]

    class Animated:
        def __init__(self):
            self.shots = 0

        def screenshot(self):
            self.shots += 1
            return frames[self.shots - 1]

    dev = Animated()
    stable_frame(dev)
    assert dev.shots == 2                                               # was 5: the water never stops moving


def test_a_message_line_at_the_top_is_not_a_change():
    """After a tap the game often prints a line at the top ("What an impressive magic book.")."""
    a = _room()
    text = _paint(a, (700, 10, 1600, 75), (240, 240, 240))           # a line of text and its shadow (7% high)
    c = compare(a, text, text)
    assert not c.changed and c.message_blocks >= 3 and c.game_blocks == 0


def test_a_two_line_message_banner_is_not_a_change():
    """18 Dec phone run: the banner of a longer reply covers ~12% of the height (4 block rows); with a 9%
    band its last row (34-36 blocks) counted as a change and sent a perception after every such tap."""
    a = _room()
    banner = _paint(a, (240, 0, 2100, 128), (60, 40, 20))
    c = compare(a, banner, banner)
    assert not c.changed and c.game_blocks == 0 and c.message_blocks > 0
