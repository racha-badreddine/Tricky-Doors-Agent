from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from tricky_doors.app.build import Components
from tricky_doors.app.supervisor import Decision, StepSupervisor, ctrl_c_deferred
from tricky_doors.contracts.actions import ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.observation import Observation
from tricky_doors.contracts.skill import Event, Termination
from tricky_doors.core.config import AppConfig
from tricky_doors.core.frame import frame_size
from tricky_doors.core.registries import SOLVERS
from tricky_doors.execution import frame_diff
from tricky_doors.execution.capture import stable_frame
from tricky_doors.execution.executor import ExecutionError, Executor, FrameGeometryError
from tricky_doors.execution.selection import selected_slot
from tricky_doors.execution.text_capture import ActionTextWindow
from tricky_doors.execution.verifier import build_feedback, keep_item_ids
from tricky_doors.memory.long_term import EpisodeLeak
from tricky_doors.perception.action_text import StripOCR
from tricky_doors.perception.inventory_tooltip import InventoryTooltip
from tricky_doors.strategy.episode_log import EpisodeLog
from tricky_doors.strategy.goal_manager import GoalManager
from tricky_doors.strategy.recovery import StuckDetector
from tricky_doors.strategy.router import NoEligibleSkill

SCENE_CHANGE_BLOCKS = 300     # changed game-area blocks above this = a new screen (15 Dec: 550-1930; a key: ~10)


class PerceptionGaveUp(RuntimeError):
    """Screenshot or perception failed ``perception_retries`` times in a row; the run ends cleanly."""


@dataclass
class EpisodeResult:
    solved: bool
    steps: int
    taps: int
    scenes_seen: int
    llm_calls: int
    skill_counts: dict[str, int]
    llm_abstentions: int = 0                 # LLM answers that were missing/invalid -> router used its rules
    llm_model: str = ""                     # which model produced the LLM decisions (for fair comparisons)
    solved_by: str = ""                     # "device" (simulator oracle) | "human" (judged on a real phone) | ""
    llm_errors: int = 0                      # LLM calls that failed (server down, timeout...): rules decided
    llm_last_error: str = ""



def box_colors(image, hotspots) -> dict[str, tuple[int, int, int]]:
    """Mean RGB of each hotspot's box (clipped to the image) on a PIL RGB image; {} without one."""
    if image is None:
        return {}
    w, h = image.size
    out = {}
    for spot in hotspots:
        x1, y1, x2, y2 = (max(0, min(v, lim)) for v, lim in zip(spot.bbox, (w, h, w, h), strict=True))
        if x2 > x1 and y2 > y1:
            # resample 4 = PIL Image.Resampling.BOX: the 1x1 pixel is the box mean (PIL stays an optional extra)
            r, g, b = image.crop((x1, y1, x2, y2)).resize((1, 1), resample=4).getpixel((0, 0))[:3]
            out[spot.id] = (int(r), int(g), int(b))
    return out

class Agent:
    def __init__(
        self, cfg: AppConfig, parts: Components, log_path: Path | None = None, recorder: EpisodeLog | None = None,
        supervisor: StepSupervisor | None = None, judge: Callable[[str], bool] | None = None,
    ) -> None:
        self.cfg, self.p = cfg, parts
        self.goals = GoalManager()
        self.executor = Executor(parts.device)
        self.stuck = StuckDetector(cfg.run.stuck_after)
        self.log = recorder if recorder is not None else EpisodeLog(log_path)
        run_dir = getattr(self.log, "dir", None)
        if run_dir is not None and hasattr(parts.perceiver, "session_file"):
            # the remote perceiver keeps the server's identity session here (survives a Colab restart)
            parts.perceiver.session_file = Path(run_dir) / "perception_session.json"
        self.obs_ref: str | None = None          # recorder id of the latest observation
        self.supervisor = supervisor              # None = autonomous; otherwise a person approves each action
        self.judge = judge                        # asked "was the level solved?" when a run ends unsolved
        self._t0 = time.monotonic()
        self._ocr = StripOCR(cfg.text_feedback) if cfg.text_feedback.enabled and cfg.device.kind == "android" else None
        self._inventory_tooltip = InventoryTooltip(self._ocr) if self._ocr is not None else None
        self.last_frame = None                    # screenshot of the latest perceived observation
        self._quick_frame = None                  # the fast path's last screenshot, when it showed a settled change
        self._quick_last = None                   # the fast path's last screenshot, settled or not
        self._rebase = None                       # screenshot taken right after an unselect tap (quick check reference)
        self.executor.after_unselect = self._rebase_after_unselect
        self._newest = None                       # the newest screenshot of either kind (selected-item check)
        self._decoded: tuple = (None, None)       # (frame, RGB image) of the last colour measurement
        if cfg.memory.record_colors and getattr(parts, "world", None) is not None:
            parts.world.color_source = self._box_colors

    def _selected(self, obs: Observation, frame=None) -> tuple[int, int] | None:
        """Inventory point of the item the game shows selected on the newest frame (its name box), or ``None``."""
        if frame is None:
            frame = getattr(self, "_newest", None)
        if frame is None:
            frame = self._quick_frame if self._quick_frame is not None else getattr(self, "last_frame", None)
        if frame is None or not obs.inventory_known:
            return None
        try:
            return selected_slot(frame, obs.inventory)
        except Exception:  # noqa: BLE001 (a detector problem must not stop a run; the action runs as before)
            return None

    def _still_selected(self, before: Observation, item: str | None, after: Observation, frame=None) -> bool:
        """The game still shows the used item selected after the use: it did not work, the item is still there."""
        old = next((i for i in before.inventory if i.id == item), None)
        now = self._selected(after, frame)
        return old is not None and now is not None and abs(now[0] - old.xy[0]) <= 40

    WALK_PREFIX = "walk to "                # investigate's walk to a scene holding the target it chose
    MAX_COMMITTED_HOPS = 6

    def _walk_goes_on(self, sel, proposal, term, event, scene_before, world, fb=None) -> bool:
        if not (getattr(proposal, "rationale", "") or "").startswith(self.WALK_PREFIX) or fb is None \
                or fb.gained_items:
            self._hops = 0
            return False
        moved = world.scene_id is not None and world.scene_id != scene_before
        if term != Termination.CONTINUE or event not in (None, Event.NEW_INFO) or not moved:
            self._hops = 0
            return False
        self._hops = getattr(self, "_hops", 0) + 1
        if self._hops > self.MAX_COMMITTED_HOPS:              # a walk that never arrives: let the router decide
            self._hops = 0
            return False
        return True

    def _box_colors(self, obs: Observation) -> dict[str, tuple[int, int, int]]:
        """Mean RGB of each hotspot's box on the latest perceived screenshot, for memory (``record_colors``).
        Frames without pixels (the simulator's) give none."""
        frame = self.last_frame
        if frame is None:
            return {}
        if self._decoded[0] is not frame:
            self._decoded = (frame, frame_diff._image(frame))
        return box_colors(self._decoded[1], obs.hotspots)

    def _share_frame(self, frame) -> tuple[int, int] | None:
        """Remember the perceived frame (fast path) and give it and its size to skills (e.g. sweep)."""
        self.last_frame = self._newest = frame
        size = frame_size(frame)
        for skill in self.p.skills.values():
            skill.ctx.extras["frame_size"] = size
            skill.ctx.extras["frame"] = frame
        return size

    def _item_maybe_missed(self, quick, before, after, action=None) -> bool:
        """The fast path saw the inventory strip change, but perception reports no new item (once per step).

        On the phone an item flies into the strip after a pick-up; a screenshot taken during that animation
        can show neither the item in the scene nor in the strip. Losing the first item would hide the whole
        item path (investigate, goals), so the agent looks once more (``run.inventory_recheck_s``, 0 = off).
        """
        if quick is None or self.cfg.run.inventory_recheck_s <= 0 or not (before.inventory_known and after.inventory_known):
            return False
        if quick.inventory_blocks < frame_diff.DEFAULTS["min_blocks"]:
            return False
        if after.scene_id != before.scene_id or quick.game_blocks > SCENE_CHANGE_BLOCKS:
            return False                       # a new screen repaints the strip too (15 Dec: 15-39 strip blocks)
        if action is not None and action.kind == ActionKind.USE_ITEM \
                and any(i.id == action.item for i in after.inventory):
            # The used item is still there: the strip changed by its selection highlight (21 Dec run 081436: 26
            # failed uses were looked at twice, ~40 s each, and no recheck found an item).
            return False
        return {i.id for i in after.inventory} <= {i.id for i in before.inventory}

    USE_MIN_GAME_BLOCKS = 12      # ignore small world changes only when the inventory strip is also stable
    USE_SELECTED_MAX_GAME_BLOCKS = 80   # item still selected: up to this much change is its name box and the reply
                                        # (20 Dec failed uses: 4-34 blocks; a scene change: about 1100)

    FAILED_USE_WORDS = ("can't be used", "cant be used", "can not be used", "cannot be used", "some other item",
                        "won't work", "doesn't fit", "does not fit", "not like this", "nothing happens",
                        "unlikely to be of any use")

    def _failed_use(self, action, quick, window=None, obs: Observation | None = None) -> bool:
        """A use_item that changed nothing in the scene: no full perception needed.

        The scene changed by fewer than ``USE_MIN_GAME_BLOCKS`` (the reply's edge) and either the inventory strip
        is unchanged, or the game's reply says the use failed ("No, this item can't be used here...", "Some other
        item is needed."): then the strip only shows the item's highlight (11-15 blocks on 18 Dec, which made every
        failed use cost 50-100 s of perception). A use that works changes the scene or says nothing of the kind.
        The game also keeps an item selected (its name box shown) only when the use did not work (20 Dec).
        """
        if quick is None or action.kind != ActionKind.USE_ITEM:
            return False
        # The item is still selected (its name box is on the newest screenshot) and the scene changed little: the
        # use did not work, whatever the strip shows. 20 Dec run 190208: the name box and the game's reply made the
        # check "unsettled" or over USE_MIN_GAME_BLOCKS on 25 failed uses; each then cost 40-80 s of perception and
        # was saved as "opens_with" (the pot "opened" with four different items).
        # Or the game's reply already says it failed (OCR of the quick screenshots). 21 Dec run 012513: 21 failed
        # uses had game_blocks 12-31 or an unsettled check, so the reply was never looked at.
        if (obs is not None and quick.game_blocks < self.USE_SELECTED_MAX_GAME_BLOCKS
                and (self._says_failed(window)
                     or self._still_selected(obs, action.item, obs, getattr(self, "_quick_last", None))
                     or self._selected_later(obs, action.item))):
            return True
        if quick.unsettled or quick.game_blocks >= self.USE_MIN_GAME_BLOCKS:
            return False
        if quick.inventory_blocks < frame_diff.DEFAULTS["min_blocks"]:
            return True
        return self._says_failed(window) or (obs is not None and self._still_selected(obs, action.item, obs))

    def _says_failed(self, window) -> bool:
        """The game's reply on the newest screenshot says an item use failed (OCR; False without OCR)."""
        said = (window.latest_text() if window is not None else None) or ""
        said = said.casefold().replace("\u2019", "'")
        return any(word in said for word in self.FAILED_USE_WORDS)

    def _wake(self) -> None:
        """Turn the phone screen on and dismiss a swipe lock screen, if the device can (adb)."""
        wake = getattr(self.p.device, "wake", None)
        if callable(wake):
            try:
                wake()
            except Exception:  # noqa: BLE001 (waking is best effort)
                pass

    def _quick_check(self, window: ActionTextWindow | None = None):
        """Fast path (``run.fast_no_change``): two quick screenshots compared with the last perceived one.

        Returns a ``frame_diff.FrameChange``, or None when the check is off or cannot be made (then the
        caller perceives as usual). Costs two screenshots (~2-3 s on a phone) instead of a model call.
        """
        run = self.cfg.run
        self._quick_frame = self._quick_last = None
        if not run.fast_no_change or self.last_frame is None:
            return None
        try:
            if run.fast_wait_s > 0:
                time.sleep(run.fast_wait_s)            # let the game react to the tap
            started = time.monotonic()
            first = self.p.device.screenshot()
            if window is not None:
                window.sample(first, started, time.monotonic())
            if run.fast_animation_gap_s > 0:
                time.sleep(run.fast_animation_gap_s)
            started = time.monotonic()
            second = self.p.device.screenshot()
            if window is not None:
                window.sample(second, started, time.monotonic())
        except Exception:  # noqa: BLE001 (a failed quick check just means: perceive normally)
            return None
        # After an unselect tap the strip changed on purpose: compare with the screen as it was then.
        base, self._rebase = (self._rebase if self._rebase is not None else self.last_frame), None
        change = frame_diff.compare(base, first, second)
        self._quick_frame = second if change is not None and not change.unsettled else None
        self._quick_last = self._newest = second  # the newest screenshot, settled or not (selected-item check)
        return change

    UNSELECT_SETTLE_S = 0.4                 # the item's highlight and name box go away

    def _rebase_after_unselect(self) -> None:
        """The quick check's reference after an unselect tap: the same screen with the item unselected."""
        self._rebase = None
        if not self.cfg.run.fast_no_change:
            return
        try:
            time.sleep(self.UNSELECT_SETTLE_S)
            self._rebase = self.p.device.screenshot()
        except Exception:  # noqa: BLE001 (no reference: the check compares with the last perceived screen)
            self._rebase = None

    # The game hides the item's name box while its reply is up (21 Dec runs: the reply stays 2-6 s; the name box
    # was back on the perception screenshot every time, never on a screenshot 1 s after the quick check).
    USE_TOOLTIP_RECHECK_S = (1.5, 1.5, 2.0)

    def _selected_later(self, obs: Observation, item: str | None) -> bool:
        """A few more screenshots, up to 5 s: is the used item still selected (its name box back)?

        21 Dec run 012513: on 43 of 44 failed uses the quick screenshots, taken right after the tap, did not show
        the name box (the game hides it while its reply is up); the perception screenshot a few seconds later did,
        on 41 of them. Each of those uses cost 19-64 s of perception.
        """
        device = getattr(getattr(self, "p", None), "device", None)
        if device is None or item is None:
            return False
        for pause in self.USE_TOOLTIP_RECHECK_S:
            try:
                time.sleep(pause)
                shot = device.screenshot()
            except Exception:  # noqa: BLE001 (no screenshot: perceive as usual)
                return False
            if self._still_selected(obs, item, obs, shot):
                self._quick_last = self._newest = shot
                return True
        return False

    def _elapsed(self) -> float:
        return round(time.monotonic() - self._t0, 2)

    @staticmethod
    def _target(obs, action) -> dict | None:
        """What the action aims at, as perception described it (id, label, kind, box) - for the logs."""
        if not action.target:
            return None
        h = next((h for h in obs.hotspots if h.id == action.target), None)
        if h is None:
            return {"id": action.target, "on_screen": False}
        return {"id": h.id, "label": h.label, "kind": h.kind, "bbox": list(h.bbox), "state": h.state}

    def _target_box(self, world, target):
        if target is None:
            return None
        inference = getattr(self.p.perceiver, "last_inference", None) or {}
        recovery = inference.get("collectible_recovery", {})
        if target.get("kind") == "item" and any(
            tuple(entry.get("proposal", entry)["bbox"]) == tuple(target["bbox"])
            and entry.get("proposal", entry)["label"] == target["label"]
            for entry in recovery.get("accepted", ())
        ):
            # History can keep the ID, but a verified historical box can move the tap off the current item.
            return None
        return world.object_box(target["id"])

    def _explain(self, skill, world, goal) -> str | None:
        explain = getattr(skill, "explain", None)
        if explain is None:
            return None
        try:
            return explain(world, goal) or None
        except Exception:  # noqa: BLE001 (an explanation must never break a run)
            return None

    def _observe(self, step: int, text_window: ActionTextWindow | None = None, *, frame_hint=None):
        """Screenshot + perception, retried on failure (ads, animations, adb hiccups, model abstentions).

        Each failure is logged with its error (and its screenshot when the recorder keeps frames).
        ``NotImplementedError`` and errors marked ``fatal`` (e.g. a wrong perception token) are not
        retried: they will never succeed. A perceiver that waits for its server itself (remote) only
        raises once that wait is over, so the retries here are for bad frames, not for disconnects.
        """
        retries = max(1, self.cfg.run.perception_retries)
        window = text_window or (ActionTextWindow(self._ocr) if self._ocr is not None else None)
        for attempt in range(1, retries + 1):
            frame, t0, capture_s = None, time.monotonic(), 0.0
            try:
                if frame_hint is not None and attempt == 1:
                    frame = frame_hint
                else:
                    frame = stable_frame(self.p.device, on_capture=window.sample) if window else stable_frame(self.p.device)
                capture_s = time.monotonic() - t0
                t0 = time.monotonic()
                obs = self.p.perceiver.observe(frame, step)
            except NotImplementedError as e:
                self.log.failure(frame, f"NotImplementedError: {e}", time.monotonic() - t0, step, attempt)
                raise PerceptionGaveUp(f"perception not implemented: {e}") from e
            except Exception as e:  # noqa: BLE001 (any perception/device error must not crash a phone run)
                error = f"{type(e).__name__}: {e}"
                inference = getattr(self.p.perceiver, "last_inference", None) if frame is not None else None
                metadata = {"inference": inference} if inference is not None else {}
                self.log.failure(frame, error, time.monotonic() - t0, step, attempt, **metadata)
                if getattr(e, "fatal", False):
                    raise PerceptionGaveUp(f"cannot continue: {error}") from e
                if attempt == retries:
                    raise PerceptionGaveUp(f"{retries} failed observations in a row; last: {error}") from e
                if self.cfg.run.perception_retry_wait_s > 0:
                    time.sleep(self.cfg.run.perception_retry_wait_s)
                self._wake()                      # a locked phone was the commonest bad frame (18 Dec)
                continue
            server_s = getattr(self.p.perceiver, "last_seconds", None)
            perception_s = time.monotonic() - t0
            if window is not None:
                obs = window.visible(frame, obs)
            if self._inventory_tooltip is not None:
                obs = self._inventory_tooltip.apply(frame, obs)
            metadata = {}
            if (reuse := getattr(self.p.perceiver, "last_prediction_reuse", None)) is not None:
                metadata["prediction_reuse"] = reuse
            if (inference := getattr(self.p.perceiver, "last_inference", None)) is not None:
                metadata["inference"] = inference
            self.obs_ref = self.log.observation(frame, obs, perception_s, extra={
                "step": step, "t": self._elapsed(), "attempt": attempt, "capture_seconds": round(capture_s, 3),
                **({"strip_ocr_seconds": round(window.ocr_seconds, 4)} if window is not None else {}),
                **({"server_seconds": server_s} if server_s is not None else {}),
            }, **metadata)
            return obs, self._share_frame(frame)
        raise AssertionError("unreachable")

    def run(self) -> EpisodeResult:
        p, world = self.p, self.p.world
        counts: dict[str, int] = {}
        event: Event | None = Event.START
        step = 0
        quit_requested, failure, human_done, interrupted = False, "", False, False
        idle = 0                                  # screens in a row where no skill could act
        self._t0 = time.monotonic()
        episode = uuid4().hex
        self._wake()
        try:
            world.start_episode()
            obs, observed_size = self._observe(step)
            world.update(observation=obs)
            while step < self.cfg.run.max_steps and not p.device.is_done() and not quit_requested:
                goal = self.goals.current(world)
                trigger = event.value if event is not None else None    # why the router is asked now
                t_decide = time.monotonic()
                try:
                    sel = p.router.select(world, goal, event)
                except NoEligibleSkill as e:      # e.g. loading / black / win screen: wait and look again
                    idle += 1
                    self.log.write(step=step, idle=idle, error=str(e), obs_before=self.obs_ref)
                    if idle >= max(1, self.cfg.run.perception_retries):
                        failure = f"nothing to do: {e} ({idle} screens in a row)"
                        break
                    if self.cfg.run.perception_retry_wait_s > 0:
                        time.sleep(self.cfg.run.perception_retry_wait_s)
                    obs, observed_size = self._observe(step)
                    world.update(observation=obs)
                    event = Event.NEW_INFO
                    continue
                idle = 0
                proposal = sel.skill.propose(world, goal)
                if world.text_prompt_exposures:
                    self.log.write(step=step, text_prompt_exposures=world.text_prompt_exposures.copy())
                    world.text_prompt_exposures.clear()
                decide_s = round(time.monotonic() - t_decide, 3)        # router (incl. LLM) + skill
                explanation = self._explain(sel.skill, world, goal)
                proposal_size = observed_size
                counts[sel.skill.name] = counts.get(sel.skill.name, 0) + 1
                event, term, fb, scene_before = None, Termination.CONTINUE, None, world.scene_id
                for action in proposal.actions:
                    obs_before = self.obs_ref
                    if self.supervisor is not None:
                        decision = self.supervisor.review(
                            step + 1, sel.skill.name, sel.reason, getattr(proposal, "rationale", ""), action, obs,
                        )
                        if decision != Decision.RUN:      # nothing is sent to the device
                            self.log.write(step=step + 1, skill=sel.skill.name, action=action.describe(),
                                           supervisor=decision.value, obs_before=obs_before)
                            if decision in (Decision.QUIT, Decision.DONE):
                                quit_requested = True
                                human_done = decision == Decision.DONE
                            elif decision == Decision.WAIT:
                                obs, observed_size = self._observe(step)
                                world.update(observation=obs)
                                event = Event.NEW_INFO
                            else:                         # SKIP: this skill gives up, the router re-plans
                                event = Event.SKILL_FAILED
                            break
                    step += 1
                    scene_before, puzzle_before = world.scene_id, world.puzzle_kind
                    target = self._target(obs, action)
                    tapped_before = len(world.attempts_on(scene_before, action.target)) \
                        if action.target and scene_before else None
                    t_act = time.monotonic()
                    window = None
                    if self._ocr is not None:
                        previous = obs.feedback_strip.text if obs.feedback_strip else None
                        window = ActionTextWindow(self._ocr, previous)
                    selected = self._selected(obs)
                    self._rebase = None
                    # The screen showed no objects; memory kept the scene's last ones (run 190208, obs_0027): the
                    # executor taps a kept target where memory last saw it.
                    kept = world.kept_hotspot(action.target, obs.scene_id) \
                        if action.target and target is not None and target.get("on_screen") is False else None
                    acted_on = obs.model_copy(update={"hotspots": [*obs.hotspots, kept]}) if kept else obs
                    try:
                        self.executor.run(action, acted_on, observed_size=proposal_size,
                                          target_box=self._target_box(world, target), selected=selected,
                                          **({"on_before": window.before} if window is not None else {}))
                    except FrameGeometryError as e:
                        self.log.write(step=step, skill=sel.skill.name, action=action.describe(), error=str(e),
                                       obs_before=self.obs_ref)
                        obs, observed_size = self._observe(step)
                        world.update(observation=obs)
                        event = Event.NEW_INFO
                        break
                    except (ExecutionError, NotImplementedError) as e:
                        if world.is_puzzle_exit(action):
                            world.update(feedback=Feedback(step=step, action=action, scene_before=obs.scene_id,
                                                           scene_after=obs.scene_id, changed=False, error=str(e)))
                        self.log.write(step=step, skill=sel.skill.name, action=action.describe(), error=str(e),
                                       obs_before=self.obs_ref)
                        event = Event.SKILL_FAILED
                        break
                    act_s = round(time.monotonic() - t_act, 3)
                    t_see = time.monotonic()
                    if window is not None:
                        window.origin = t_see
                    recheck = None
                    try:
                        # A wait changes nothing on purpose: look again for real (18 Dec: the same empty
                        # observation was reused 28 times).
                        if action.kind == ActionKind.WAIT:
                            self._quick_frame, quick = None, None
                        else:
                            quick = self._quick_check(window)
                        if quick is not None and (not quick.changed or self._failed_use(action, quick, window, obs)):
                            after = obs.model_copy(update={"step": step})
                            if window is not None:
                                previous = obs.feedback_strip.text if obs.feedback_strip else None
                                after = after.model_copy(update={"feedback_strip": None,
                                                                 "texts": [t for t in obs.texts if t != previous]})
                                if self._quick_frame is not None:
                                    after = window.visible(self._quick_frame, after)
                            shot = self._quick_frame if self._quick_frame is not None else getattr(self, "_quick_last", None)
                            if self._inventory_tooltip is not None and shot is not None:
                                # a failed use leaves the item selected: its name box is on this screenshot
                                after = self._inventory_tooltip.apply(shot, after)
                        else:
                            after, observed_size = self._observe(step, window, frame_hint=self._quick_frame)
                        self._quick_frame = None
                        if self._item_maybe_missed(quick, obs, after, action):
                            time.sleep(self.cfg.run.inventory_recheck_s)
                            again, size_again = self._observe(step, window)
                            recheck = {"items_before": [i.id for i in after.inventory],
                                       "items_after": [i.id for i in again.inventory]}
                            after, observed_size = again, size_again
                    except PerceptionGaveUp:
                        if window is not None:
                            texts, text_audit = window.finish(episode, step, action, obs, None, target)
                            self.log.write(step=step, text_feedback=text_audit,
                                           unapplied_text_events=[event.model_dump(mode="json") for event in texts])
                        raise
                    texts, text_audit = window.finish(episode, step, action, obs, after, target) if window else ([], None)
                    perceive_s = round(time.monotonic() - t_see, 3)
                    # Safety net behind perception's selected-icon matcher: an item that stays in its slot keeps its
                    # id. The used item itself only when the game said the use failed; otherwise it may have been
                    # used up and a new item put in its slot (perception's identity decides).
                    used_up = action.item if action.kind == ActionKind.USE_ITEM and not self._says_failed(window) \
                        and not self._still_selected(obs, action.item, after) else None
                    after = keep_item_ids(obs, after, used_up=used_up)
                    fb = build_feedback(step, action, obs, after, text_events=texts)
                    world.update(observation=after, feedback=fb)
                    contradiction = world.contradiction()
                    term = sel.skill.check_termination(world, fb)
                    llm_arms = [e for sk in p.skills.values()
                                for e in (getattr(sk, "pop_llm_events", None) or (lambda: []))()]
                    self.log.write(
                        step=step, skill=sel.skill.name, goal=goal.kind.value, action=action.describe(),
                        scene=after.scene_id, changed=fb.changed, why=sel.reason, eligible=sel.eligible,
                        rerouted=getattr(sel, "rerouted", None), rationale=getattr(proposal, "rationale", ""),
                    router_detail=getattr(sel, "detail", None) or None,
                        termination=term.value,
                        action_detail=action.model_dump(mode="json"),
                        feedback=fb.model_dump(mode="json", exclude={"action"}),
                        **({"text_feedback": text_audit} if text_audit is not None else {}),
                        obs_before=obs_before, obs_after=self.obs_ref,
                        **({"contradiction": contradiction.model_dump(mode="json")} if contradiction else {}),
                        # for analysing runs (python -m tricky_doors.eval.run_report runs/<run>)
                        t=self._elapsed(), trigger=trigger, goal_target=goal.target, goal_reason=goal.reason or None,
                        skill_explain=explanation, scene_before=scene_before, puzzle=puzzle_before,
                        target=target, tapped_before=tapped_before, sent=self.executor.sent,
                        inventory=world.inventory, stuck_for=self.stuck._since,
                        timing={"decide_s": decide_s, "act_s": act_s, "perceive_s": perceive_s},
                        **({"quick_check": quick.as_log()} if quick is not None else {}),
                        **({"inventory_recheck": recheck} if recheck is not None else {}),
                        **({"llm_arms": llm_arms} if llm_arms else {}),
                    )
                    if fb.scene_after != fb.scene_before or fb.gained_items:
                        event = Event.NEW_INFO
                    if contradiction is not None:             # memory disagrees with itself: re-route
                        event = Event.CONTRADICTION
                    obs = after
                    if p.device.is_done():
                        break
                    if observed_size != proposal_size:
                        event = Event.NEW_INFO
                        break
                if term == Termination.FAILED:
                    event = event or Event.SKILL_FAILED
                elif term == Termination.DONE and event is None:
                    event = Event.PUZZLE_DONE
                # A walk to a chosen target that moved as planned (and found nothing on the way) is finished by the
                # same skill: the next screen is not a reason to ask the router again (21 Dec run 012513).
                if self._walk_goes_on(sel, proposal, term, event, scene_before, world, fb):
                    event = None
                    if hasattr(p.router, "committed"):
                        p.router.committed = sel.skill.name
                # A skill with its own tap budget (sweep: dozens of taps that usually change nothing) pauses
                # the stuck counter while it runs, so STUCK does not cut it off half way.
                paused = getattr(sel.skill, "pauses_stuck", False) and term == Termination.CONTINUE
                if not quit_requested and not paused and self.stuck.update(world):
                    event = Event.STUCK
        except PerceptionGaveUp as e:
            failure = str(e)
        except KeyboardInterrupt:                 # Ctrl+C: stop now, but still record the run
            interrupted = True
        with ctrl_c_deferred():                   # a second Ctrl+C must not cut the saving of the run
            if self.cfg.memory.save_on_end and self.cfg.memory.path:
                world.save(self.cfg.memory.path)
            if world.long_term is not None:                   # memory.long_term.enabled
                try:
                    world.long_term.consolidate(world, solver_for=lambda kind: kind if kind in SOLVERS else None)
                except EpisodeLeak as e:                      # nothing was written (memory logged a warning)
                    self.log.write(step=step, warning=f"long-term memory write cancelled: {e}")
            taps = getattr(p.device, "taps", step)
            reason = (
                "solved" if p.device.is_done() else "level marked solved" if human_done
                else (failure if failure.startswith("nothing to do") else f"perception_failed: {failure}") if failure
                else "interrupted" if interrupted
                else "quit" if quit_requested
                else "max_steps" if step >= self.cfg.run.max_steps else "stopped"
            )
            solved_by = "device" if p.device.is_done() else "human" if human_done else ""
            if not solved_by and self.judge is not None and self.judge(reason):
                solved_by = "human"
            result = EpisodeResult(
                solved=bool(solved_by), solved_by=solved_by, steps=step, taps=taps, scenes_seen=len(world.state.scenes),
                llm_calls=getattr(p.llm, "calls", 0), skill_counts=counts,
                llm_model=str(getattr(p.llm, "model", "")), llm_abstentions=getattr(p.llm, "abstentions", 0),
                llm_errors=int(getattr(p.llm, "errors", 0) or 0), llm_last_error=str(getattr(p.llm, "last_error", "") or ""),
            )
            self.log.finish(result, world, reason)
            return result
