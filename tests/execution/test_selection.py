"""The selected item's name box (20 Dec emulator run: a selected key turned every room tap into a use)."""

from PIL import Image, ImageDraw

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.execution.executor import Executor
from tricky_doors.execution.selection import TOOLTIP_RGB, selected_slot, tooltip_box

INVENTORY = [InventoryItem(id="kwb", xy=(751, 993)), InventoryItem(id="key", xy=(892, 993))]


def _frame(tooltip_at: int | None) -> Image.Image:
    im = Image.new("RGB", (2340, 1080), (60, 40, 30))
    if tooltip_at is not None:
        d = ImageDraw.Draw(im)
        d.rectangle((tooltip_at - 175, 820, tooltip_at + 175, 884), fill=TOOLTIP_RGB)
        d.text((tooltip_at - 100, 840), "Key with balls", fill=(220, 220, 220))
    return im


def test_the_name_box_tells_which_item_is_selected():
    assert tooltip_box(_frame(None)) is None
    assert selected_slot(_frame(757), INVENTORY) == (751, 993)
    assert selected_slot(_frame(890), INVENTORY) == (892, 993)
    assert selected_slot(_frame(1800), INVENTORY) is None            # no item under it


class _Phone:
    def __init__(self):
        self.taps = []

    def tap(self, x, y):
        self.taps.append((x, y))

    def screenshot(self):
        return _frame(None)


def _obs():
    return Observation(step=1, scene_id="room", inventory=INVENTORY,
                       hotspots=[Hotspot(id="wall", bbox=(1000, 100, 1200, 300))])


def test_a_selected_item_is_unselected_before_a_tap_and_not_tapped_again_for_its_own_use():
    phone = _Phone()
    ex = Executor(phone)
    ex.run(Action(kind=ActionKind.TAP, target="wall"), _obs(), observed_size=(2340, 1080), selected=(751, 993))
    assert phone.taps[0] == (751, 993) and len(phone.taps) == 2           # unselect, then the tap
    phone.taps.clear()
    ex.run(Action(kind=ActionKind.USE_ITEM, item="kwb", target="wall"), _obs(), observed_size=(2340, 1080),
           selected=(751, 993))
    assert len(phone.taps) == 1                                          # only the target: the key stays selected
    phone.taps.clear()
    ex.run(Action(kind=ActionKind.USE_ITEM, item="key", target="wall"), _obs(), observed_size=(2340, 1080),
           selected=(751, 993))
    assert phone.taps[:2] == [(751, 993), (892, 993)] and len(phone.taps) == 3   # unselect, select, target
    phone.taps.clear()
    ex.run(Action(kind=ActionKind.WAIT), _obs(), selected=(751, 993))
    assert phone.taps == [(751, 993)]
