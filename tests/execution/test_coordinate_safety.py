"""Reject unsafe coordinate actions before calling device input methods."""

from types import SimpleNamespace

import pytest

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.execution.executor import ExecutionError, Executor, FrameGeometryError


class RecordingDevice:
    def __init__(self, frame: object):
        self.frame = frame
        self.inputs = []

    def size(self):
        raise AssertionError("execution must not use a nominal or cached device size")

    def screenshot(self):
        return self.frame

    def tap(self, x, y):
        self.inputs.append(("tap", x, y))

    def swipe(self, x1, y1, x2, y2):
        self.inputs.append(("swipe", x1, y1, x2, y2))

    def key(self, keycode):
        self.inputs.append(("key", keycode))


def _observation():
    return Observation(
        step=0, scene_id="test",
        inventory=[InventoryItem(id="key", xy=(7, 9)), InventoryItem(id="bad_key", xy=(0, 720))],
        hotspots=[
            Hotspot(id="door", bbox=(1560, 680, 1600, 720)),
            Hotspot(id="bad_door", bbox=(1500, 600, 1601, 720)),
        ],
    )


@pytest.mark.parametrize(("action", "error"), [
    (Action(kind=ActionKind.TAP, xy=(1600, 0)), "target point"),
    (Action(kind=ActionKind.TAP, xy=(-1, 0)), "target point"),
    (Action(kind=ActionKind.TAP, target="bad_door"), "hotspot.*box"),
    (Action(kind=ActionKind.SWIPE, xy=(0, 720), xy2=(0, 0)), "swipe start"),
    (Action(kind=ActionKind.SWIPE, xy=(0, 0), xy2=(0, 720)), "swipe end"),
    (Action(kind=ActionKind.SWIPE, xy=(0, 0)), "swipe end"),
    (Action(kind=ActionKind.USE_ITEM, item="bad_key", target="door"), "inventory point"),
    (Action(kind=ActionKind.USE_ITEM, item="key", target="missing"), "not on screen"),
    (Action(kind=ActionKind.USE_ITEM, item="key", xy=(1600, 0)), "target point"),
])
def test_invalid_action_sends_no_device_input(action, error):
    device = RecordingDevice(SimpleNamespace(size=(1600, 720)))
    with pytest.raises(ExecutionError, match=error):
        Executor(device).run(action, _observation())
    assert device.inputs == []


def test_valid_pixel_coordinates_are_sent_unchanged():
    device = RecordingDevice(SimpleNamespace(size=(1600, 720)))
    executor = Executor(device)
    obs = _observation()
    executor.run(Action(kind=ActionKind.TAP, xy=(1599, 719)), obs)
    executor.run(Action(kind=ActionKind.SWIPE, xy=(0, 0), xy2=(1599, 719)), obs)
    executor.run(Action(kind=ActionKind.USE_ITEM, item="key", target="door"), obs)
    assert device.inputs == [
        ("tap", 1599, 719), ("swipe", 0, 0, 1599, 719), ("tap", 7, 9), ("tap", 1580, 700),
    ]


def test_recovered_collectible_taps_current_center_even_with_previously_verified_box():
    from tricky_doors.app.agent import Agent
    from tricky_doors.core.config import AppConfig

    device = RecordingDevice(SimpleNamespace(size=(1600, 720)))
    current = (250, 210, 270, 230)
    historical = (245, 205, 261, 221)
    perceiver = SimpleNamespace(last_inference={"collectible_recovery": {
        "accepted": [{"proposal": {"label": "key", "bbox": list(current)}}],
    }})
    agent = Agent(AppConfig(), SimpleNamespace(perceiver=perceiver, device=device))
    world = SimpleNamespace(object_box=lambda _: historical)
    obs = Observation(step=0, scene_id="test", hotspots=[Hotspot(id="tracked", kind="item", label="key", bbox=current)])
    action = Action(kind=ActionKind.TAP, target="tracked")
    target = agent._target(obs, action)
    agent.executor.run(action, obs, target_box=agent._target_box(world, target))
    perceiver.last_inference = {}
    agent.executor.run(action, obs, target_box=agent._target_box(world, target))
    assert device.inputs == [("tap", 260, 220), ("tap", 253, 213)]


@pytest.mark.parametrize("action", [
    Action(kind=ActionKind.TAP, xy=(4, 5)),
    Action(kind=ActionKind.SWIPE, xy=(4, 5), xy2=(5, 6)),
    Action(kind=ActionKind.USE_ITEM, item="key", target="door"),
])
def test_unknown_current_or_observed_dimensions_fail_before_input(action):
    device = RecordingDevice(None)
    executor = Executor(device)
    with pytest.raises(FrameGeometryError, match="current frame dimensions are unknown"):
        executor.run(action, _observation(), observed_size=(1600, 720))
    device.frame = SimpleNamespace(size=(1600, 720))
    with pytest.raises(FrameGeometryError, match="observation frame dimensions are unknown"):
        executor.run(action, _observation(), observed_size=None)
    assert device.inputs == []
    executor.run(Action(kind=ActionKind.WAIT), _observation(), observed_size=None)
    assert device.inputs == []


def test_stale_observation_is_rejected_even_if_point_fits_in_both_frames():
    device = RecordingDevice(SimpleNamespace(size=(720, 1600)))
    with pytest.raises(FrameGeometryError, match="frame size changed"):
        Executor(device).run(Action(kind=ActionKind.TAP, xy=(4, 5)), _observation(), observed_size=(1600, 720))
    assert device.inputs == []


def test_back_sends_the_android_back_key():
    device = RecordingDevice(frame=None)         # BACK must not need a frame
    executor = Executor(device)
    executor.run(Action(kind=ActionKind.BACK), _observation())
    assert device.inputs == [("key", 4)]
    assert executor.sent == [{"key": 4}]


def test_back_on_a_device_without_keys_is_an_execution_error():
    class NoKeys:
        def tap(self, x, y): ...

    with pytest.raises(ExecutionError, match="BACK"):
        Executor(NoKeys()).run(Action(kind=ActionKind.BACK), _observation())


def test_a_recent_screenshot_size_saves_a_new_screenshot_before_the_tap():
    """16 Dec: every action took a full screenshot only to read the size (~4 s on the phone)."""
    class Recent(RecordingDevice):
        shots = 0

        def screenshot(self):
            self.shots += 1
            return self.frame

        def recent_size(self):
            return (1600, 720)

    device = Recent(b"not read")
    Executor(device).run(Action(kind=ActionKind.TAP, xy=(4, 5)), _observation(), observed_size=(1600, 720))
    assert device.inputs == [("tap", 4, 5)] and device.shots == 0
    with pytest.raises(FrameGeometryError):                   # a different size still stops the tap
        Executor(device).run(Action(kind=ActionKind.TAP, xy=(4, 5)), _observation(), observed_size=(720, 1600))
