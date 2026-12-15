"""Fast path (run.fast_no_change): a tap that changes nothing on screen costs no perception call."""

import json
from io import BytesIO

import pytest

Image = pytest.importorskip("PIL.Image")
pytest.importorskip("numpy")

from tricky_doors.app.agent import Agent  # noqa: E402
from tricky_doors.app.build import build  # noqa: E402
from tricky_doors.contracts.observation import Hotspot, Observation  # noqa: E402
from tricky_doors.core.config import load_config  # noqa: E402
from tricky_doors.strategy.episode_log import RunRecorder  # noqa: E402

LAMP = (300, 300, 500, 500)       # tapping it does nothing
DOOR = (1500, 200, 1800, 800)     # tapping it opens the next room


def _png(colour):
    im = Image.new("RGB", (2340, 1080), colour)
    buf = BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class Phone:
    """Two screens: a room (lamp + door) and a hall. Only the door changes anything."""

    def __init__(self):
        self.screens = {"room": _png((90, 60, 30)), "hall": _png((20, 40, 90))}
        self.screen, self.taps = "room", []

    def size(self):
        return (2340, 1080)

    def screenshot(self):
        return self.screens[self.screen]

    def tap(self, x, y):
        self.taps.append((x, y))
        if DOOR[0] <= x <= DOOR[2] and DOOR[1] <= y <= DOOR[3]:
            self.screen = "hall"

    def swipe(self, *a, **k):
        pass

    def reset(self):
        pass

    def is_done(self):
        return False


class CountingPerceiver:
    def __init__(self, phone):
        self.phone, self.calls = phone, 0

    def observe(self, frame, step):
        self.calls += 1
        if frame == self.phone.screens["hall"]:
            return Observation(step=step, scene_id="hall", hotspots=[Hotspot(id="x", bbox=(10, 10, 60, 60))])
        return Observation(step=step, scene_id="room", hotspots=[
            Hotspot(id="lamp", bbox=LAMP, kind="container", label="lamp"),
            Hotspot(id="door", bbox=DOOR, kind="door", label="door")])


def _run(tmp_path, cfg_path, fast):
    cfg = load_config(cfg_path("default"), {"run": {
        "max_steps": 2, "fast_no_change": fast, "fast_wait_s": 0, "fast_animation_gap_s": 0}})
    parts = build(cfg)
    parts.device = phone = Phone()
    parts.perceiver = seen = CountingPerceiver(phone)
    rec = RunRecorder(tmp_path / f"run{fast}", cfg, save_frames=False)
    Agent(cfg, parts, recorder=rec).run()
    steps = [json.loads(x) for x in (rec.dir / "steps.jsonl").read_text().splitlines()]
    return seen, [s for s in steps if "changed" in s], parts


def test_no_effect_tap_skips_perception(tmp_path, cfg_path):
    seen, steps, parts = _run(tmp_path, cfg_path, fast=True)
    assert [s["target"]["id"] for s in steps] == ["lamp", "door"]
    assert steps[0]["quick_check"]["changed"] is False and steps[0]["changed"] is False
    assert steps[1]["quick_check"]["changed"] is True and steps[1]["scene"] == "hall"
    assert seen.calls == 2                                    # start + after the door; none after the lamp
    assert parts.world.state.attempts[0].outcome == "no_change"
    assert parts.skills["explore"].ctx.extras["frame_size"] == (2340, 1080)


def test_off_by_default_perceives_after_every_action(tmp_path, cfg_path):
    seen, steps, _ = _run(tmp_path, cfg_path, fast=False)
    assert seen.calls == 3 and not any("quick_check" in s for s in steps)
