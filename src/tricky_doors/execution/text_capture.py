"""Sample the existing screenshot stream and attribute new strip text conservatively."""

from __future__ import annotations

import re
from dataclasses import dataclass
from time import monotonic
from typing import Literal

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.observation import Observation
from tricky_doors.contracts.text_feedback import ActionTextEvent, TextCapture
from tricky_doors.perception.action_text import StripOCR, StripRead
from tricky_doors.perception.hud_guard import hud_box_rejection

_FAILED_USE = re.compile(
    r"\b(?:can(?:'t|not) be used here|some other item is needed|"
    r"no,? this item (?:does(?:n't| not) (?:fit|work)|is(?:n't| not) (?:needed|suitable)))\b",
    re.IGNORECASE,
)

@dataclass(frozen=True)
class _Frame:
    image: object
    completed: float
    seconds: float


def _same_text(left: str, right: str) -> bool:
    def tokens(text: str) -> str:
        return " ".join(re.findall(r"\w+", text.casefold()))

    a, b = tokens(left), tokens(right)
    if not a or not b:
        return left == right
    shorter, longer = sorted((a, b), key=len)
    return a == b or (len(shorter) >= 8 and f" {shorter} " in f" {longer} ")


def _same_frame(left: object, right: object) -> bool:
    return left is right or (isinstance(left, bytes) and isinstance(right, bytes) and left == right)


class ActionTextWindow:
    """An action-local window. No screenshot calls, sleeps, or background workers."""

    def __init__(self, ocr: StripOCR, previous_text: str | None = None) -> None:
        self.ocr = ocr
        self.previous_text = previous_text
        self.origin = monotonic()
        self._before: _Frame | None = None
        self._early: list[_Frame] = []
        self._last: _Frame | None = None
        self._reads: list[tuple[object, StripRead]] = []
        self.ocr_seconds = 0.0

    def before(self, image: object) -> None:
        self._before = _Frame(image, monotonic(), 0.0)  # existing executor geometry screenshot

    def sample(self, image: object, started: float, completed: float) -> None:
        frame = self._last = _Frame(image, completed, completed - started)
        cfg = self.ocr.cfg
        if (len(self._early) < cfg.max_early_frames and started - self.origin <= cfg.early_budget_s
                and (not self._early or completed - self._early[-1].completed >= cfg.sample_interval_s)):
            self._early.append(frame)

    def _read(self, frame: _Frame) -> StripRead:
        for image, result in self._reads:
            if _same_frame(image, frame.image):
                return result
        started = monotonic()
        result = self.ocr.read(frame.image)
        self.ocr_seconds += monotonic() - started
        self._reads.append((frame.image, result))
        return result

    def visible(self, frame: object, obs: Observation) -> Observation:
        stable = self._stable(frame)
        result = self._read(stable)
        if result.message is None or self._in_hud(result, obs):
            return obs
        return obs.model_copy(update={
            "texts": list(dict.fromkeys([*obs.texts, result.message.text])),
            "feedback_strip": result.message,
        })

    def _stable(self, frame: object) -> _Frame:
        if self._last is not None and self._last.image is frame:
            return self._last
        return _Frame(frame, monotonic(), 0.0)

    def confirms_failed_use(self, before: Observation) -> bool:
        """Look only at fresh, in-window replies against the actual pre-action capture."""
        if self._before is None:
            return False
        baseline = self._read(self._before)
        if baseline.status not in {"clear", "read"}:
            return False
        previous = baseline.message.text if baseline.message else None
        stale_texts = (previous, self.previous_text)
        for frame in (*self._early, self._last):
            if frame is None or not 0 <= frame.completed - self.origin <= self.ocr.cfg.early_budget_s:
                continue
            result = self._read(frame)
            message = result.message
            if (result.status == "read" and message is not None and message.confidence >= self.ocr.cfg.min_confidence
                    and not self._in_hud(result, before)
                    and not any(text and _same_text(text, message.text) for text in stale_texts)
                    and _FAILED_USE.search(" ".join(message.text.replace("’", "'").split()))):
                return True
        return False

    def finish(
        self, episode: str, step: int, action: Action, before: Observation, after: Observation | None,
        target: dict | None,
    ) -> tuple[list[ActionTextEvent], dict]:
        baseline = self._read(self._before) if self._before else StripRead("unreadable")
        baseline_text = baseline.message.text if baseline.message else (
            self.previous_text if baseline.status != "clear" else None
        )
        events: list[ActionTextEvent] = []
        audits: list[dict] = []
        if self._before is not None:
            audits.append(self._audit(self._before, baseline, "before", "baseline"))
        samples: list[tuple[_Frame, Literal["early", "stable"]]] = [
            (sample, "early") for sample in self._early if after is None or sample is not self._last
        ]
        if after is not None and self._last is not None:
            samples.append((self._last, "stable"))
        selected = None
        if action.kind == ActionKind.TAP and action.xy is not None:
            selected = next((item.id for item in before.inventory if item.xy == action.xy), None)
        for sample, source in samples:
            result = self._read(sample)
            status = result.status
            if result.message is None:
                audits.append(self._audit(sample, result, source, status))
                continue
            if self._in_hud(result, after if source == "stable" and after is not None else before):
                audits.append(self._audit(sample, result, source, "hud_overlap"))
                continue
            text = result.message.text
            if baseline_text and _same_text(text, baseline_text):
                audits.append(self._audit(sample, result, source, "stale_or_partial"))
                continue
            match = next((event for event in events if _same_text(text, event.capture.text)), None)
            if match is not None:
                if (match.capture.text in text and len(text) > len(match.capture.text)
                        and sample.completed - self.origin <= self.ocr.cfg.early_budget_s):
                    # The fuller read is stronger evidence; keep the original sample in the audit.
                    match.capture = self._capture(sample, result, source)
                audits.append(self._audit(sample, result, source, "duplicate_or_partial"))
                continue

            offset = sample.completed - self.origin
            reason = "fresh_strip_change"
            if after is None:
                reason = "post_observation_unavailable"
            elif offset > self.ocr.cfg.early_budget_s:
                reason = "outside_attribution_window"
            elif baseline.status not in {"clear", "read"}:
                reason = "pre_action_strip_unverified"
            elif action.kind == ActionKind.WAIT or (target and target.get("kind") == "ui"):
                reason = "non_world_action"
            elif after.scene_id != before.scene_id or after.puzzle_kind != before.puzzle_kind:
                reason = "scene_or_puzzle_transition"
            elif action.kind == ActionKind.USE_ITEM:
                reason = "inventory_use_sequence"
            elif selected is not None:
                reason = "inventory_selection"

            events.append(ActionTextEvent(
                episode=episode, step=step, action_kind=action.kind.value,
                target_id=action.target, target_label=target.get("label") if target else None,
                item_id=action.item or selected, scene_before=before.scene_id, scene_after=after.scene_id if after else None,
                capture=self._capture(sample, result, source),
                attribution="likely" if reason in {
                    "fresh_strip_change", "inventory_use_sequence", "inventory_selection",
                } else "uncertain",
                reason=reason,
            ))
            audits.append(self._audit(sample, result, source, reason))
        return events, {
            "samples": audits, "ocr_seconds": round(self.ocr_seconds, 4),
            "sampled_screenshot_seconds": round(sum(sample.seconds for sample, _ in samples), 4),
            "extra_screenshot_seconds": 0.0,
        }

    @staticmethod
    def _in_hud(result: StripRead, obs: Observation) -> bool:
        regions = tuple(h.bbox for h in obs.hotspots if h.kind == "ui")
        return result.message is not None and hud_box_rejection(
            result.message.bbox, regions, 0.5, source="action_text",
        ) is not None

    def _capture(self, frame: _Frame, result: StripRead, source: Literal["early", "stable"]) -> TextCapture:
        assert result.message is not None
        return TextCapture(
            **result.message.model_dump(), source=source, offset_s=round(frame.completed - self.origin, 4),
            capture_seconds=round(frame.seconds, 4),
        )

    def _audit(
        self, frame: _Frame, result: StripRead, source: Literal["before", "early", "stable"], decision: str,
    ) -> dict:
        return {
            "source": source, "offset_s": round(frame.completed - self.origin, 4),
            "capture_seconds": round(frame.seconds, 4), "decision": decision,
            **({"detail": result.detail} if result.detail else {}),
            **(result.message.model_dump(mode="json") if result.message else {}),
        }
