"""Coordinate geometry and real frame-size integration without captured fixtures."""

from io import BytesIO
from pathlib import Path
from struct import pack
from zlib import compress, crc32

import pytest

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.core.frame import frame_size, png_size
from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.execution.android import AdbDevice
from tricky_doors.execution.executor import Executor
from tricky_doors.execution.replay import ReplayDevice
from tricky_doors.perception.interface import PartialObservation
from tricky_doors.perception.observe import VisionPerceiver
from tricky_doors.perception.validator import validate


def _png(w: int, h: int) -> bytes:
    def chunk(name: bytes, content: bytes) -> bytes:
        return pack(">I", len(content)) + name + content + pack(">I", crc32(name + content))

    header = pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", compress(bytes(h * (w + 1)))) + chunk(b"IEND", b"")


@pytest.mark.parametrize("size", [(1600, 720), (2400, 1080), (1920, 1080)])
def test_round_trip_for_points_and_boxes(size):
    w, h = size
    geometry = ScreenGeometry(size)
    for point in [(0, 0), (1, 1), (w // 2, h // 2), (w - 1, h - 1)]:
        assert geometry.denormalize_point(geometry.normalize_point(point)) == point
    for bbox in [(0, 0, w, h), (1, 1, 2, 2), (73, 29, 391, 333), (w - 1, h - 1, w, h)]:
        assert geometry.denormalize_bbox(geometry.normalize_bbox(bbox)) == bbox


def test_resolution_and_aspect_ratio_mapping():
    ref = ScreenGeometry((1600, 720))
    scaled = ScreenGeometry((2400, 1080))
    taller = ScreenGeometry((1600, 900))
    bbox = ref.normalize_bbox((400, 180, 800, 360))
    assert scaled.denormalize_bbox(bbox) == (600, 270, 1200, 540)
    assert taller.denormalize_bbox(bbox) == (400, 225, 800, 450)
    assert scaled.denormalize_point(ref.normalize_point((800, 360))) == (1200, 540)
    assert scaled.denormalize_bbox(ref.normalize_bbox((1, 1, 2, 2))) == (1, 1, 3, 3)


def test_letterboxing_and_explicit_viewport_offsets():
    pillarbox = ScreenGeometry.letterboxed((2400, 1080), (16, 9))
    letterbox = ScreenGeometry.letterboxed((1600, 901), (1600, 720))
    assert pillarbox.bounds == (240, 0, 2160, 1080)
    assert letterbox.bounds == (0, 90, 1600, 810)
    assert pillarbox.denormalize_bbox((0.25, 0.25, 0.5, 0.5)) == (720, 270, 1200, 540)
    assert letterbox.denormalize_point((0, 1)) == (0, 809)

    custom = ScreenGeometry((2400, 1080), (121, 44, 2201, 1010))
    assert custom.normalize_point((2200, 1009)) == (2079.5 / 2080, 965.5 / 966)
    assert custom.normalize_bbox(custom.bounds) == (0, 0, 1, 1)
    assert custom.denormalize_bbox((0, 0, 1, 1)) == custom.bounds
    point = (317, 833)
    assert custom.denormalize_point(custom.normalize_point(point)) == point
    with pytest.raises(ValueError, match="outside the viewport"):
        custom.normalize_point((120, 44))
    with pytest.raises(ValueError, match="outside the viewport"):
        custom.normalize_bbox((122, 43, 221, 90))


def test_boundary_and_rounding_policy():
    small = ScreenGeometry((5, 5))
    assert small.denormalize_point((0.2, 0.8)) == (1, 4)
    assert small.denormalize_point((0.125, 0.875)) == (0, 4)
    assert small.denormalize_bbox((0.1, 0.1, 0.9, 0.9)) == (0, 0, 5, 5)
    single = ScreenGeometry((1, 1))
    assert single.denormalize_point((1, 1)) == (0, 0)
    assert single.denormalize_bbox((0.9999999999999999, 0, 1, 1)) == (0, 0, 1, 1)
    for point in [(-1, 0), (5, 0), (0, 5), (True, 1)]:
        with pytest.raises(ValueError):
            small.normalize_point(point)
    for point in [(1.01, 0), (-0.01, 0), (0, float("nan"))]:
        with pytest.raises(ValueError):
            small.denormalize_point(point)
    with pytest.raises(ValueError):
        small.denormalize_bbox((0.5, 0, 0.5, 1))
    with pytest.raises(ValueError):
        ScreenGeometry((0, 720))
    with pytest.raises(ValueError):
        ScreenGeometry((1600, 720), (0, 0, 1601, 720))


def test_reads_dimensions_for_png_and_array_style_frames():
    class ArrayFrame:
        shape = (720, 1600, 3)

    assert frame_size(_png(2400, 1080)) == (2400, 1080)
    assert frame_size(ArrayFrame()) == (1600, 720)
    assert frame_size(object()) is None


def test_pillow_frames_and_encoded_jpegs(tmp_path):
    image = pytest.importorskip("PIL.Image")
    frame = image.new("RGB", (1600, 720))
    data = BytesIO()
    frame.save(data, format="JPEG")
    path = tmp_path / "image.jpg"
    path.write_bytes(data.getvalue())
    for value in (frame, data.getvalue(), path):
        assert frame_size(value) == (1600, 720)


def test_vision_validates_the_original_frame_dimension():
    class GeometryExtractor:
        name = "synthetic_geometry"

        def extract(self, frame):
            assert isinstance(frame, bytes)
            return PartialObservation(
                hotspots=[Hotspot(id="right", bbox=(2000, 1010, 2400, 1080))],
                inventory=[InventoryItem(id="key", xy=(2399, 1079))],
                puzzle_state={"cell_xy": {"0": [2200, 1020]}},
            )

    perceiver = VisionPerceiver([GeometryExtractor()])
    valid = perceiver.observe(_png(2400, 1080), step=0)
    invalid = perceiver.observe(_png(1600, 720), step=1)
    assert valid.texts == [] and valid.confidence == 1
    assert invalid.confidence == 0.3
    assert "hotspot right" in invalid.texts[0]
    assert "inventory item key" in invalid.texts[0]
    assert "puzzle cell 0" in invalid.texts[0]


def test_validator_distinguishes_exclusive_box_edges_from_tap_pixels():
    obs = Observation(
        step=0, scene_id="screen",
        hotspots=[Hotspot(id="screen", bbox=(0, 0, 1600, 720))],
        inventory=[InventoryItem(id="past_edge", xy=(1600, 720))],
        puzzle_state={"cell_xy": {"valid": [1599, 719], "past_edge": [0, 720], "float": [0.5, 0]}},
    )
    problems = validate(obs, (1600, 720))
    assert len(problems) == 3 and all("bbox" not in p for p in problems)
    assert validate(obs.model_copy(update={"puzzle_state": {"cell_xy": []}})) == [
        "puzzle cell_xy must be a mapping of cell keys to pixel points",
    ]


def test_adb_reports_latest_png_size_and_keeps_pixel_execution():
    landscape = _png(2400, 1080)
    frames = iter([landscape, _png(1080, 2400)])   # the executor reuses the size of the recent screenshot
    commands = []

    def runner(cmd):
        commands.append(cmd)
        if "size" in cmd:
            return b"Physical size: 1080x2400\n"
        if "screencap" in cmd:
            return next(frames)
        return b""

    adb = AdbDevice(runner=runner)
    assert adb.size() == (1080, 2400)
    adb.screenshot()
    assert adb.size() == (2400, 1080)
    geometry = ScreenGeometry.letterboxed(adb.size(), (16, 9))
    hotspot = Hotspot(id="door", bbox=geometry.denormalize_bbox((0.25, 0.25, 0.5, 0.5)))
    item_xy = geometry.denormalize_point((0, 1))
    cell_xy = geometry.denormalize_point((1, 0))
    obs = Observation(
        step=0, scene_id="screen", hotspots=[hotspot], inventory=[InventoryItem(id="key", xy=item_xy)],
        puzzle_state={"cell_xy": {"0": list(cell_xy)}},
    )
    assert validate(obs, adb.size()) == []
    executor = Executor(adb)
    executor.run(Action(kind=ActionKind.USE_ITEM, item="key", target="door"), obs)
    executor.run(Action(kind=ActionKind.TAP, xy=tuple(obs.puzzle_state["cell_xy"]["0"])), obs)
    executor.run(Action(kind=ActionKind.SWIPE, xy=item_xy, xy2=cell_xy), obs)
    taps = [c[-2:] for c in commands if "tap" in c]
    assert taps == [["240", "1079"], ["960", "405"], ["2159", "0"]]
    assert commands[-1][-5:] == ["240", "1079", "2159", "0", "300"]
    assert sum("screencap" in c for c in commands) == 1           # no screenshot per action only for the size

    adb.screenshot()
    assert adb.size() == (1080, 2400)


def test_replay_uses_the_current_frames_dimensions(tmp_path: Path):
    (tmp_path / "01.png").write_bytes(_png(1600, 720))
    (tmp_path / "02.png").write_bytes(_png(2400, 1080))
    replay = ReplayDevice(folder=str(tmp_path))
    assert replay.size() == (1600, 720)
    replay.tap(10, 10)
    assert replay.size() == (2400, 1080)
    replay.reset()
    assert replay.size() == (1600, 720)


def test_downscaling_tap_stays_inside_its_single_pixel_target():
    source = ScreenGeometry((2400, 1080))
    target = ScreenGeometry((1080, 720))
    scaled_box = target.denormalize_bbox(source.normalize_bbox((19, 0, 20, 1)))
    scaled_point = target.denormalize_point(source.normalize_point((19, 0)))
    assert scaled_box == (8, 0, 9, 1)
    assert scaled_point == (8, 0)
    for x in range(source.size[0]):
        left, _, right, _ = target.denormalize_bbox(source.normalize_bbox((x, 0, x + 1, 1)))
        tap_x, _ = target.denormalize_point(source.normalize_point((x, 0)))
        assert left <= tap_x < right


def test_missing_unreadable_and_empty_replay(tmp_path: Path):
    unreadable = tmp_path / "invalid.png"
    assert frame_size(unreadable) is None
    assert frame_size(tmp_path) is None
    replay = ReplayDevice(folder=str(tmp_path))
    assert replay.screenshot() is None
    with pytest.raises(ValueError, match="no readable frame dimensions"):
        replay.size()

    unreadable.write_bytes(_png(1600, 720)[:24])
    assert frame_size(unreadable) is None
    corrupt = ReplayDevice(folder=str(tmp_path))
    with pytest.raises(ValueError, match="no readable frame dimensions"):
        corrupt.size()


def test_malformed_and_truncated_png_do_not_yield_dimensions():
    data = _png(1600, 720)
    bad_checksum = data[:32] + bytes([data[32] ^ 1]) + data[33:]
    for invalid in (b"PNG", data[:24], data[:33], data[:-12], data[:-1], bad_checksum):
        assert png_size(invalid) is None
        assert frame_size(invalid) is None


def test_adb_does_not_reuse_nominal_or_stale_size_after_bad_capture():
    frames = iter([_png(1600, 720), _png(1600, 720)[:24], _png(2400, 1080)])

    def runner(command):
        return next(frames) if "screencap" in command else b"Physical size: 720x1600\n"

    adb = AdbDevice(runner=runner)
    assert adb.size() == (720, 1600)
    adb.screenshot()
    assert adb.size() == (1600, 720)
    adb.screenshot()
    with pytest.raises(ValueError, match="last ADB capture"):
        adb.size()
    adb.screenshot()
    assert adb.size() == (2400, 1080)
