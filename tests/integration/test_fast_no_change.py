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


def test_message_only_change_keeps_ocr_without_an_extra_model_call(tmp_path, cfg_path):
    from types import SimpleNamespace

    from tricky_doors.contracts.text_feedback import VisibleGameText
    from tricky_doors.perception.action_text import StripRead

    cfg = load_config(cfg_path("default"), {"run": {
        "max_steps": 1, "fast_no_change": True, "fast_wait_s": 0, "fast_animation_gap_s": 0}})
    parts = build(cfg)
    parts.device = phone = Phone()
    parts.perceiver = seen = CountingPerceiver(phone)
    with Image.open(BytesIO(phone.screens["room"])) as image:
        image.paste((235, 235, 235), (900, 20, 1350, 39))
        out = BytesIO()
        image.save(out, format="PNG")
    message_frame = out.getvalue()
    phone.tap = lambda x, y: phone.screens.update(room=message_frame)
    message = VisibleGameText(text="The lamp is locked.", bbox=(900, 20, 1350, 39), confidence=0.99)
    recorder = RunRecorder(tmp_path / "ocr-fast", cfg, save_frames=False)
    agent = Agent(cfg, parts, recorder=recorder)
    agent._ocr = SimpleNamespace(
        cfg=cfg.text_feedback,
        read=lambda frame: StripRead("read", message) if frame == message_frame else StripRead("clear"),
    )
    agent.run()
    steps = [json.loads(line) for line in (recorder.dir / "steps.jsonl").read_text().splitlines()]
    action = next(step for step in steps if "feedback" in step)
    assert seen.calls == 1
    assert action["feedback"]["message"] == message.text


def test_sweep_pauses_the_stuck_counter(tmp_path, cfg_path):
    """A long sweep of no-effect taps must not trigger STUCK half way (stuck_after is 12 by default)."""
    cfg = load_config(cfg_path("default"), {
        "run": {"max_steps": 20, "stuck_after": 3, "fast_no_change": True, "fast_wait_s": 0,
                "fast_animation_gap_s": 0},
        "router": {"skill_priority": ["sweep", "explore"]},
        "skills": {"sweep": {"max_taps": 15, "min_detail": 0}},
    })
    parts = build(cfg)
    parts.device = phone = Phone()
    parts.perceiver = closeup = CountingPerceiver(phone)
    phone.tap = lambda x, y: phone.taps.append((x, y))        # nothing on this screen does anything
    closeup.observe = lambda frame, step: Observation(step=step, scene_id="closeup", hotspots=[
        Hotspot(id="lamp", bbox=LAMP, kind="container", label="lamp"),
        Hotspot(id="menu", bbox=(170, 946, 290, 1064), kind="ui", label="menu"),
        Hotspot(id="back", bbox=(2106, 946, 2226, 1064), kind="ui", label="back")])
    rec = RunRecorder(tmp_path / "run", cfg, save_frames=False)
    Agent(cfg, parts, recorder=rec).run()
    steps = [json.loads(x) for x in (rec.dir / "steps.jsonl").read_text().splitlines() if '"skill"' in x]
    sweeps = [s for s in steps if s["skill"] == "sweep"]
    assert len(sweeps) >= 10                                    # well past stuck_after: 3
    assert not any(s.get("trigger") == "stuck" for s in sweeps)


def test_sim_sweep_closeup_is_solved_with_the_sweep(cfg_path):
    """Member 3's scenario: a key perception never reports, found only by tapping where it lies."""
    from pathlib import Path

    import yaml

    from tricky_doors.sim.bench import run_scenario

    path = Path(cfg_path("default")).parent / "_sweep_on_test.yaml"
    path.write_text(yaml.safe_dump({
        "extends": "default.yaml", "name": "sweep_on",
        "router": {"skill_priority": ["solve_puzzle", "leave_puzzle", "enter_code", "plan_dependency",
                                      "investigate", "sweep", "explore"]},
        "skills": {"explore": {"unproductive_wait_untried": True}, "sweep": {}}}))
    try:
        r = run_scenario(path, "sweep_closeup", None, False)
    finally:
        path.unlink()
    assert r.solved and r.skill_counts.get("sweep", 0) >= 1


def _png_with_strip(colour, strip):
    im = Image.new("RGB", (2340, 1080), colour)
    im.paste(strip, (700, 920, 1600, 1060))                  # the inventory strip (bottom middle)
    buf = BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_a_missed_pickup_is_looked_at_once_more(tmp_path, cfg_path):
    """The strip changed after the tap, but the first perception shows no item (mid-animation): look again."""
    from tricky_doors.contracts.observation import InventoryItem

    cfg = load_config(cfg_path("default"), {"run": {
        "max_steps": 1, "fast_no_change": True, "fast_wait_s": 0, "fast_animation_gap_s": 0,
        "inventory_recheck_s": 0.01}})
    parts = build(cfg)
    parts.device = phone = Phone()
    phone.screens = {"room": _png_with_strip((90, 60, 30), (40, 30, 20)),
                     "taken": _png_with_strip((90, 60, 30), (230, 230, 230))}      # the key lands in the strip

    def take(x, y):
        phone.taps.append((x, y))
        phone.screen = "taken"
    phone.tap = take
    looks = []

    def observe(frame, step):
        looks.append(frame == phone.screens["taken"])
        late = looks.count(True) >= 2                                  # the second look sees the item
        return Observation(step=step, scene_id="room",
                           hotspots=[Hotspot(id="lamp", bbox=LAMP, kind="container", label="lamp")],
                           inventory=[InventoryItem(id="key", xy=(800, 990))] if late else [])
    parts.perceiver = type("P", (), {"observe": staticmethod(observe)})()
    rec = RunRecorder(tmp_path / "run", cfg, save_frames=False)
    Agent(cfg, parts, recorder=rec).run()
    (step,) = [json.loads(x) for x in (rec.dir / "steps.jsonl").read_text().splitlines() if '"changed"' in x]
    assert step["quick_check"]["inventory_blocks"] >= 3
    assert step["inventory_recheck"] == {"items_before": [], "items_after": ["key"]}
    assert step["feedback"]["gained_items"] == ["key"] and parts.world.inventory == ["key"]
    assert looks == [False, True, True]                                # start, after the tap, once more


def test_no_second_look_when_the_strip_did_not_change(tmp_path, cfg_path):
    seen, steps, _ = _run(tmp_path, cfg_path, fast=True)
    assert not any("inventory_recheck" in s for s in steps)



def test_a_settled_change_is_perceived_on_the_quick_screenshot(tmp_path, cfg_path):
    """After the door opens, the fast path's second screenshot is final: perception gets it, no new shots."""
    cfg = load_config(cfg_path("default"), {"run": {
        "max_steps": 2, "fast_no_change": True, "fast_wait_s": 0, "fast_animation_gap_s": 0}})
    parts = build(cfg)
    parts.device = phone = Phone()
    shots = []
    original = phone.screenshot
    phone.screenshot = lambda: shots.append(phone.screen) or original()
    parts.perceiver = seen = CountingPerceiver(phone)
    frames = []
    inner = seen.observe
    seen.observe = lambda frame, step: frames.append(frame) or inner(frame, step)
    Agent(cfg, parts, recorder=None).run()
    # start: stable_frame (2 shots); lamp: geometry + quick check (3), no change, no perception;
    # door: geometry + quick check (3), changed and settled -> perception on the quick check's last shot
    assert len(shots) == 8 and seen.calls == 2
    assert frames[-1] == phone.screens["hall"]


def test_a_small_world_change_can_be_ignored_only_with_stable_inventory():
    from types import SimpleNamespace

    from tricky_doors.app.agent import Agent
    from tricky_doors.contracts.actions import Action, ActionKind
    from tricky_doors.execution.frame_diff import FrameChange

    me = SimpleNamespace(USE_MIN_GAME_BLOCKS=Agent.USE_MIN_GAME_BLOCKS, FAILED_USE_WORDS=Agent.FAILED_USE_WORDS)
    me._says_failed = lambda window: Agent._says_failed(me, window)
    use = Action(kind=ActionKind.USE_ITEM, item="doll", target="bowl")
    failed = FrameChange(changed=True, game_blocks=6, inventory_blocks=0, animated_blocks=0, game_total=1752,
                         unsettled=False, message_blocks=115)
    assert Agent._failed_use(me, use, failed)
    opened = FrameChange(changed=True, game_blocks=80, inventory_blocks=13, animated_blocks=0, game_total=1752,
                         unsettled=False, message_blocks=0)
    assert not Agent._failed_use(me, use, opened)                                   # the lock opened
    assert not Agent._failed_use(me, Action(kind=ActionKind.TAP, target="bowl"), failed)   # plain taps: as before
    assert not Agent._failed_use(me, use, None)


@pytest.mark.parametrize("reward", [[], ["ruby"]])
def test_use_with_only_inventory_change_perceives_consumption_and_reward(tmp_path, cfg_path, reward):
    from tricky_doors.contracts.observation import InventoryItem

    cfg = load_config(cfg_path("default"), {
        "router": {"skill_priority": ["investigate"]},
        "run": {"max_steps": 1, "fast_no_change": True, "fast_wait_s": 0,
                "fast_animation_gap_s": 0, "inventory_recheck_s": 0},
    })
    parts = build(cfg)
    parts.device = phone = Phone()
    phone.screens = {"room": _png_with_strip((90, 60, 30), (190, 175, 30)),
                     "hall": _png_with_strip((90, 60, 30), (40, 30, 20) if not reward else (230, 40, 40))}
    item_xy = (800, 990)
    lock = Hotspot(id="lock", bbox=DOOR, kind="door", label="lock")
    looks = []

    def observe(frame, step):
        looks.append(frame)
        inventory = ["key"] if frame == phone.screens["room"] else reward
        return Observation(step=step, scene_id="room", hotspots=[lock],
                           inventory=[InventoryItem(id=item, xy=item_xy) for item in inventory])

    parts.perceiver = type("P", (), {"observe": staticmethod(observe)})()
    rec = RunRecorder(tmp_path / "inventory-use", cfg, save_frames=False)
    Agent(cfg, parts, recorder=rec).run()
    (step,) = [json.loads(line) for line in (rec.dir / "steps.jsonl").read_text().splitlines() if '"feedback"' in line]
    assert step["action_detail"]["kind"] == "use_item"
    assert step["quick_check"]["game_blocks"] == 0 and step["quick_check"]["inventory_blocks"] >= 3
    assert step["feedback"]["changed"] and step["feedback"]["lost_items"] == ["key"]
    assert step["feedback"]["gained_items"] == reward
    assert looks == [phone.screens["room"], phone.screens["hall"]]


def test_a_failed_use_the_game_called_failed_needs_no_perception():
    """The highlight changes the strip (11-15 blocks); the game's reply says the use failed: no perception."""
    from types import SimpleNamespace

    from tricky_doors.app.agent import Agent
    from tricky_doors.contracts.actions import Action, ActionKind
    from tricky_doors.execution.frame_diff import FrameChange

    me = SimpleNamespace(USE_MIN_GAME_BLOCKS=Agent.USE_MIN_GAME_BLOCKS, FAILED_USE_WORDS=Agent.FAILED_USE_WORDS)
    me._says_failed = lambda window: Agent._says_failed(me, window)
    use = Action(kind=ActionKind.USE_ITEM, item="doll", target="bowl")
    highlight = FrameChange(changed=True, game_blocks=6, inventory_blocks=13, animated_blocks=0, game_total=1752,
                            unsettled=False, message_blocks=115)

    def said(text):
        return SimpleNamespace(latest_text=lambda: text)

    assert Agent._failed_use(me, use, highlight, said("No, this item can\u2019t be used here..."))
    assert Agent._failed_use(me, use, highlight, said("Some other item is needed."))
    assert not Agent._failed_use(me, use, highlight, said("The lock clicks open."))     # may have used it up
    assert not Agent._failed_use(me, use, highlight)                                    # no OCR: perceive


def test_a_use_that_leaves_the_item_selected_failed_and_needs_no_perception():
    """20 Dec emulator run: a failed use with no reply left the item selected (its name box shown) and counted
    as "changed", so memory noted that the target opens with it and never offered it another item."""
    from types import SimpleNamespace

    from PIL import Image, ImageDraw

    from tricky_doors.app.agent import Agent
    from tricky_doors.contracts.actions import Action, ActionKind
    from tricky_doors.contracts.observation import InventoryItem, Observation
    from tricky_doors.execution.frame_diff import FrameChange
    from tricky_doors.execution.selection import TOOLTIP_RGB

    shown = Image.new("RGB", (2340, 1080), (60, 40, 30))
    ImageDraw.Draw(shown).rectangle((582, 820, 933, 884), fill=TOOLTIP_RGB)
    me = SimpleNamespace(USE_MIN_GAME_BLOCKS=Agent.USE_MIN_GAME_BLOCKS, FAILED_USE_WORDS=Agent.FAILED_USE_WORDS,
                         USE_SELECTED_MAX_GAME_BLOCKS=Agent.USE_SELECTED_MAX_GAME_BLOCKS,
                         _quick_frame=shown, last_frame=None)
    me._says_failed = lambda window: Agent._says_failed(me, window)
    me._selected = lambda obs, frame=None: Agent._selected(me, obs, frame)
    me._still_selected = lambda before, item, after, frame=None: Agent._still_selected(me, before, item, after, frame)
    me._selected_later = lambda obs, item: False
    obs = Observation(step=1, scene_id="room", inventory=[InventoryItem(id="kwb", xy=(751, 993))])
    use = Action(kind=ActionKind.USE_ITEM, item="kwb", target="wall")
    highlight = FrameChange(changed=True, game_blocks=4, inventory_blocks=14, animated_blocks=0, game_total=1752,
                            unsettled=False, message_blocks=0)
    assert Agent._failed_use(me, use, highlight, None, obs)
    me._quick_frame = Image.new("RGB", (2340, 1080), (60, 40, 30))           # unselected: may have worked
    assert not Agent._failed_use(me, use, highlight, None, obs)


def test_a_failed_use_with_the_item_still_selected_needs_no_perception_even_when_unsettled():
    """20 Dec run 190208: the name box and the reply made 25 failed uses "unsettled" (or over 12 blocks); each
    cost 40-80 s of perception and was saved as opens_with."""
    from types import SimpleNamespace

    from PIL import Image, ImageDraw

    from tricky_doors.app.agent import Agent
    from tricky_doors.contracts.actions import Action, ActionKind
    from tricky_doors.contracts.observation import InventoryItem, Observation
    from tricky_doors.execution.frame_diff import FrameChange
    from tricky_doors.execution.selection import TOOLTIP_RGB

    shown = Image.new("RGB", (2340, 1080), (60, 40, 30))
    ImageDraw.Draw(shown).rectangle((582, 820, 933, 884), fill=TOOLTIP_RGB)
    me = SimpleNamespace(USE_MIN_GAME_BLOCKS=Agent.USE_MIN_GAME_BLOCKS, FAILED_USE_WORDS=Agent.FAILED_USE_WORDS,
                         USE_SELECTED_MAX_GAME_BLOCKS=Agent.USE_SELECTED_MAX_GAME_BLOCKS,
                         _quick_frame=None, _quick_last=shown, _newest=shown, last_frame=None)
    me._says_failed = lambda window: Agent._says_failed(me, window)
    me._selected = lambda obs, frame=None: Agent._selected(me, obs, frame)
    me._still_selected = lambda before, item, after, frame=None: Agent._still_selected(me, before, item, after, frame)
    me._selected_later = lambda obs, item: False
    obs = Observation(step=1, scene_id="shelf", inventory=[InventoryItem(id="stick", xy=(751, 993))])
    use = Action(kind=ActionKind.USE_ITEM, item="stick", target="pot")
    shaky = FrameChange(changed=True, game_blocks=17, inventory_blocks=23, animated_blocks=0, game_total=1752,
                        unsettled=True, message_blocks=30)
    assert Agent._failed_use(me, use, shaky, None, obs)
    opened = FrameChange(changed=True, game_blocks=1100, inventory_blocks=23, animated_blocks=0, game_total=1752,
                         unsettled=True, message_blocks=0)
    assert not Agent._failed_use(me, use, opened, None, obs)                 # a new view: perceive


def test_only_a_hop_of_a_target_walk_that_moved_and_found_nothing_is_committed():
    from types import SimpleNamespace

    from tricky_doors.app.agent import Agent
    from tricky_doors.contracts.skill import Event, Termination

    me = SimpleNamespace(WALK_PREFIX=Agent.WALK_PREFIX, MAX_COMMITTED_HOPS=Agent.MAX_COMMITTED_HOPS, _hops=0)
    walk = SimpleNamespace(rationale="walk to s7 via 'back' to try key on safe (pair 1.00)")
    moved, there = SimpleNamespace(scene_id="s2"), SimpleNamespace(scene_id="s1")
    found_nothing, gained = SimpleNamespace(gained_items=[]), SimpleNamespace(gained_items=["coin"])
    goes_on = Agent._walk_goes_on
    assert goes_on(me, None, walk, Termination.CONTINUE, Event.NEW_INFO, "s1", moved, found_nothing)
    assert not goes_on(me, None, walk, Termination.CONTINUE, Event.NEW_INFO, "s1", there, found_nothing)
    assert not goes_on(me, None, walk, Termination.CONTINUE, Event.NEW_INFO, "s1", moved, gained)
    assert not goes_on(me, None, walk, Termination.CONTINUE, Event.CONTRADICTION, "s1", moved, found_nothing)
    other = SimpleNamespace(rationale="walking to frontier scene 's3' via 'back'")
    assert not goes_on(me, None, other, Termination.CONTINUE, Event.NEW_INFO, "s1", moved, found_nothing)
    me._hops = 0
    assert [goes_on(me, None, walk, Termination.CONTINUE, None, "s1", moved, found_nothing)
            for _ in range(7)] == [True] * 6 + [False]                     # a walk that never arrives


def test_a_failed_use_whose_name_box_comes_back_a_moment_later_needs_no_perception(monkeypatch):
    """21 Dec run 012513: the quick screenshots did not show the name box (hidden under the game's reply); one
    more screenshot a second later did. 43 of 44 failed uses were perceived for 19-64 s each."""
    from types import SimpleNamespace

    from PIL import Image, ImageDraw

    from tricky_doors.app import agent as agent_module
    from tricky_doors.app.agent import Agent
    from tricky_doors.contracts.actions import Action, ActionKind
    from tricky_doors.contracts.observation import InventoryItem, Observation
    from tricky_doors.execution.frame_diff import FrameChange
    from tricky_doors.execution.selection import TOOLTIP_RGB

    plain = Image.new("RGB", (2340, 1080), (60, 40, 30))
    later = plain.copy()
    ImageDraw.Draw(later).rectangle((582, 820, 933, 884), fill=TOOLTIP_RGB)
    monkeypatch.setattr(agent_module.time, "sleep", lambda s: None)
    phone = SimpleNamespace(screenshot=lambda: later)
    me = SimpleNamespace(USE_MIN_GAME_BLOCKS=Agent.USE_MIN_GAME_BLOCKS, FAILED_USE_WORDS=Agent.FAILED_USE_WORDS,
                         USE_SELECTED_MAX_GAME_BLOCKS=Agent.USE_SELECTED_MAX_GAME_BLOCKS,
                         USE_TOOLTIP_RECHECK_S=Agent.USE_TOOLTIP_RECHECK_S, p=SimpleNamespace(device=phone),
                         _quick_frame=None, _quick_last=plain, _newest=plain, last_frame=None)
    me._says_failed = lambda window: Agent._says_failed(me, window)
    me._selected = lambda obs, frame=None: Agent._selected(me, obs, frame)
    me._still_selected = lambda before, item, after, frame=None: Agent._still_selected(me, before, item, after, frame)
    me._selected_later = lambda obs, item: Agent._selected_later(me, obs, item)
    obs = Observation(step=1, scene_id="room", inventory=[InventoryItem(id="stick", xy=(751, 993))])
    use = Action(kind=ActionKind.USE_ITEM, item="stick", target="floor")
    shaky = FrameChange(changed=True, game_blocks=9, inventory_blocks=11, animated_blocks=0, game_total=1752,
                        unsettled=True, message_blocks=141)
    assert Agent._failed_use(me, use, shaky, None, obs) and me._newest is later
    phone.screenshot = lambda: plain                                         # it really worked: no name box
    me._quick_last = me._newest = plain
    assert not Agent._failed_use(me, use, shaky, None, obs)


def test_an_unselect_tap_gives_the_quick_check_a_new_reference(monkeypatch):
    """21 Dec run 012513: after an unselect the strip had changed, so the check perceived the screen (and then
    rechecked the inventory): ~74 s per plain tap, 41 times."""
    from types import SimpleNamespace

    from tricky_doors.app import agent as agent_module
    from tricky_doors.app.agent import Agent
    from tricky_doors.contracts.actions import Action, ActionKind
    from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
    from tricky_doors.execution.executor import Executor

    monkeypatch.setattr(agent_module.time, "sleep", lambda s: None)
    shots = iter(["after-unselect"])
    phone = SimpleNamespace(taps=[], tap=lambda x, y: phone.taps.append((x, y)), screenshot=lambda: next(shots),
                            recent_size=lambda: (2340, 1080))
    me = SimpleNamespace(UNSELECT_SETTLE_S=0, cfg=SimpleNamespace(run=SimpleNamespace(fast_no_change=True)),
                         p=SimpleNamespace(device=phone), _rebase=None)
    ex = Executor(phone)
    ex.after_unselect = lambda: Agent._rebase_after_unselect(me)
    obs = Observation(step=1, scene_id="room", inventory=[InventoryItem(id="stick", xy=(751, 993))],
                      hotspots=[Hotspot(id="jar", bbox=(1000, 100, 1200, 300))])
    ex.run(Action(kind=ActionKind.TAP, target="jar"), obs, observed_size=(2340, 1080), selected=(751, 993))
    assert phone.taps == [(751, 993), (1100, 200)] and me._rebase == "after-unselect"


def test_a_failed_use_the_game_replied_to_needs_no_perception_even_with_a_shaky_check():
    """21 Dec run 012513: 21 failed uses had 12-31 changed blocks or an unsettled check, so the reply
    ("This item is unlikely to be of any use...") was never read before perceiving."""
    from types import SimpleNamespace

    from tricky_doors.app.agent import Agent
    from tricky_doors.contracts.actions import Action, ActionKind
    from tricky_doors.contracts.observation import InventoryItem, Observation
    from tricky_doors.execution.frame_diff import FrameChange

    me = SimpleNamespace(USE_MIN_GAME_BLOCKS=Agent.USE_MIN_GAME_BLOCKS, FAILED_USE_WORDS=Agent.FAILED_USE_WORDS,
                         USE_SELECTED_MAX_GAME_BLOCKS=Agent.USE_SELECTED_MAX_GAME_BLOCKS, _quick_last=None)
    me._says_failed = lambda window: Agent._says_failed(me, window)
    me._still_selected = lambda before, item, after, frame=None: False
    me._selected_later = lambda obs, item: False
    obs = Observation(step=1, scene_id="room", inventory=[InventoryItem(id="stick", xy=(751, 993))])
    use = Action(kind=ActionKind.USE_ITEM, item="stick", target="floor")
    shaky = FrameChange(changed=True, game_blocks=16, inventory_blocks=13, animated_blocks=0, game_total=1752,
                        unsettled=True, message_blocks=141)
    said = SimpleNamespace(latest_text=lambda: "This item is unlikely to be of any use in this situation.")
    quiet = SimpleNamespace(latest_text=lambda: None)
    assert Agent._failed_use(me, use, shaky, said, obs)
    assert not Agent._failed_use(me, use, shaky, quiet, obs)


def test_ocr_preflight_names_the_missing_tessdata(monkeypatch):
    """21 Dec run 081436: TESSDATA_PREFIX was not set after a restart and 250 steps ran without the replies."""
    import pytest

    from tricky_doors.core.config import TextFeedbackCfg
    from tricky_doors.perception.action_text import StripOCR

    ocr = StripOCR(TextFeedbackCfg(enabled=True))
    monkeypatch.setattr(ocr, "_open_backend", lambda: None)
    with pytest.raises(RuntimeError, match="TESSDATA_PREFIX"):
        ocr.preflight()
    ocr._api = object()
    assert ocr.preflight().startswith("tesserocr ready")


def test_no_inventory_recheck_after_a_use_that_kept_its_item():
    """21 Dec run 081436: 26 failed uses were looked at twice (the item's highlight changed the strip)."""
    from types import SimpleNamespace

    from tricky_doors.app.agent import Agent
    from tricky_doors.contracts.actions import Action, ActionKind
    from tricky_doors.contracts.observation import InventoryItem, Observation
    from tricky_doors.execution.frame_diff import FrameChange

    me = SimpleNamespace(cfg=SimpleNamespace(run=SimpleNamespace(inventory_recheck_s=1.5)))
    inv = [InventoryItem(id="stick", xy=(751, 993))]
    obs = Observation(step=1, scene_id="room", inventory=inv, inventory_known=True)
    strip = FrameChange(changed=True, game_blocks=12, inventory_blocks=14, animated_blocks=0, game_total=1752)
    use = Action(kind=ActionKind.USE_ITEM, item="stick", target="floor")
    tap = Action(kind=ActionKind.TAP, target="floor")
    assert not Agent._item_maybe_missed(me, strip, obs, obs, use)
    assert Agent._item_maybe_missed(me, strip, obs, obs, tap)
    assert Agent._item_maybe_missed(me, strip, obs, obs)
