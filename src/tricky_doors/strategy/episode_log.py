from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from tricky_doors.eval.id_stability import IdStability

_PNG = b"\x89PNG\r\n\x1a\n"
_JPEG = b"\xff\xd8\xff"


class EpisodeLog:
    """One JSON line per step in a single file (or in memory only when ``path`` is None)."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.records: list[dict[str, Any]] = []
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")

    def write(self, **record: Any) -> None:
        self.records.append(record)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")

    # Hooks the agent calls on every log; a plain EpisodeLog keeps nothing extra.
    def observation(
        self, frame: Any, obs: Any, seconds: float, extra: dict[str, Any] | None = None, *,
        prediction_reuse: dict | None = None, inference: dict | None = None,
    ) -> str | None:
        return None

    def failure(
        self, frame: Any, error: str, seconds: float, step: int, attempt: int, *, inference: dict | None = None,
    ) -> str | None:
        """A screenshot or perception attempt that failed; logged as its own line."""
        metadata = {"inference": inference} if inference is not None else {}
        self.write(step=step, perception_error=error, attempt=attempt, **metadata)
        return None

    def finish(self, result: Any, world: Any = None, reason: str = "") -> None:
        return None


class RunRecorder(EpisodeLog):
    """Everything about one run in one folder (see the module docstring)."""

    def __init__(self, run_dir: Path, config: Any = None, save_frames: bool = True) -> None:
        self.dir = Path(run_dir)
        (self.dir / "observations").mkdir(parents=True, exist_ok=True)
        self.save_frames = save_frames
        if save_frames:
            (self.dir / "frames").mkdir(exist_ok=True)
        super().__init__(self.dir / "steps.jsonl")
        self._count = 0
        self._failures = 0
        self.ids = IdStability()                        # do objects keep their id between frames?
        self._started = time.monotonic()
        if config is not None:
            dump = config.model_dump(mode="json") if hasattr(config, "model_dump") else config
            _write_json(self.dir / "config.json", dump)

    @classmethod
    def new(cls, log_dir: str | Path, name: str, config: Any = None, save_frames: bool = True) -> RunRecorder:
        """A fresh folder ``<log_dir>/<name>-<timestamp>`` (suffixed if two runs start in the same second)."""
        base = Path(log_dir) / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
        run_dir, n = base, 1
        while run_dir.exists():
            n += 1
            run_dir = base.with_name(f"{base.name}-{n}")
        return cls(run_dir, config, save_frames)

    def observation(
        self, frame: Any, obs: Any, seconds: float, extra: dict[str, Any] | None = None, *,
        prediction_reuse: dict | None = None, inference: dict | None = None,
    ) -> str:
        """Save one perceived screenshot and its observation; returns the id used in steps.jsonl.

        ``extra``: timings and context from the agent (step, t, capture_seconds, server_seconds, attempt).
        ``prediction_reuse`` / ``inference``: the model perceiver's telemetry (cache hit, hybrid path, filters).
        """
        ref = f"obs_{self._count:04d}"
        self._count += 1
        record: dict[str, Any] = {"id": ref, "perception_seconds": round(seconds, 4), **(extra or {})}
        if prediction_reuse is not None:
            record["prediction_reuse"] = prediction_reuse
        if inference is not None:
            record["inference"] = inference
        if self.save_frames:
            record["frame"] = self._save_frame(frame, ref)
        data = obs.model_dump(mode="json") if hasattr(obs, "model_dump") else obs
        stability = self.ids.add(data)
        if stability is not None:
            record["id_stability"] = stability
        _write_json(self.dir / "observations" / f"{ref}.json", {**record, "observation": data})
        return ref

    def failure(
        self, frame: Any, error: str, seconds: float, step: int, attempt: int, *, inference: dict | None = None,
    ) -> str:
        """Keep the screenshot perception choked on (as ``failed_0000``), next to the error."""
        ref = f"failed_{self._failures:04d}"
        self._failures += 1
        record: dict[str, Any] = {"id": ref, "step": step, "attempt": attempt, "error": error,
                                  "perception_seconds": round(seconds, 4)}
        if inference is not None:
            record["inference"] = inference
        if self.save_frames and frame is not None:
            record["frame"] = self._save_frame(frame, ref)
        _write_json(self.dir / "observations" / f"{ref}.json", record)
        self.write(step=step, perception_error=error, attempt=attempt, failed_ref=ref)
        return ref

    def _save_frame(self, frame: Any, ref: str) -> str | None:
        target = self.dir / "frames" / ref
        try:
            if isinstance(frame, bytes):
                ext = ".png" if frame.startswith(_PNG) else ".jpg" if frame.startswith(_JPEG) else ".bin"
                target = target.with_suffix(ext)
                target.write_bytes(frame)
            elif isinstance(frame, Path):
                target = target.with_suffix(frame.suffix or ".bin")
                shutil.copyfile(frame, target)
            elif hasattr(frame, "save") and hasattr(frame, "mode"):       # a PIL image
                target = target.with_suffix(".png")
                frame.save(target)
            else:                                                         # simulator frames have no image
                return None
        except OSError:
            return None
        return str(target.relative_to(self.dir).as_posix())

    def meta(self, **info: Any) -> None:
        """``meta.json``: what was run, where and why (code version, machine, note, preflight answers)."""
        _write_json(self.dir / "meta.json", {**run_metadata(), **info})

    def finish(self, result: Any, world: Any = None, reason: str = "") -> None:
        data = result.__dict__ if hasattr(result, "__dict__") else dict(result)
        _write_json(self.dir / "result.json", {
            **data, "end_reason": reason, "wall_seconds": round(time.monotonic() - self._started, 2),
            "ended_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "observations": self._count, "failed_observations": self._failures,
            "id_stability": self.ids.summary(),
        })
        if world is not None and hasattr(world, "save"):
            world.save(self.dir / "memory.json")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=5, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return out.rstrip()          # not strip(): `git status --porcelain` lines start with a space


def run_metadata() -> dict[str, Any]:
    """Code version and machine, so a run can be tied to the exact code that produced it."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": None if status is None else [line[3:] for line in status.splitlines()],
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.release()} ({platform.node()})",
    }


def _write_json(path: Path, data: Any) -> None:
    """Write via a temporary file: a run stopped during the write keeps no empty or half file (16 Dec: an
    empty result.json, so no outcome and no report)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)
