"""Object colours: measured by the agent on the screenshot, kept in memory per object (stored only)."""

from memory_helpers import obs
from PIL import Image

from tricky_doors.app.agent import box_colors
from tricky_doors.contracts.observation import Hotspot
from tricky_doors.memory.world_model import WorldModel


def test_memory_keeps_each_objects_last_colour():
    seen = {1: {"door": (200, 30, 30), "box": (10, 10, 10)}, 2: {"box": (12, 11, 10)}}
    w = WorldModel(color_source=lambda o: seen.get(o.step, {}))
    w.update(observation=obs(step=1))
    w.update(observation=obs(step=2))
    assert w.object_color("door") == (200, 30, 30)        # not measured this time: the last colour stays
    assert w.object_color("box") == (12, 11, 10) and w.object_color("nope") is None


def test_no_source_or_a_failing_one_keeps_no_colour_and_memory_still_updates():
    w = WorldModel()
    w.update(observation=obs(step=1))
    assert w.object_color("door") is None

    def broken(o):
        raise ValueError("bad frame")

    w = WorldModel(color_source=broken)
    w.update(observation=obs(step=1))
    assert w.object_color("door") is None and {h.id for h in w.hotspots()} == {"door", "box"}


def test_colours_survive_save_and_load(tmp_path):
    w = WorldModel(color_source=lambda o: {"door": (1, 2, 3)})
    w.update(observation=obs(step=1))
    w.save(tmp_path / "m.json")
    assert WorldModel.load(tmp_path / "m.json").object_color("door", "hall") == (1, 2, 3)


def test_box_colors_is_the_mean_of_the_box_clipped_to_the_image():
    im = Image.new("RGB", (100, 50), (0, 0, 0))
    im.paste((255, 0, 0), (0, 0, 50, 50))                 # left half red
    spots = [Hotspot(id="left", bbox=(0, 0, 50, 50)), Hotspot(id="half", bbox=(25, 0, 75, 50)),
             Hotspot(id="out", bbox=(90, 40, 300, 300)), Hotspot(id="none", bbox=(200, 200, 300, 300))]
    got = box_colors(im, spots)
    assert got["left"] == (255, 0, 0) and abs(got["half"][0] - 128) <= 2 and got["out"] == (0, 0, 0)
    assert "none" not in got and box_colors(None, spots) == {}
