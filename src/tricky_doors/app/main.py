"""CLI.  tricky-doors --config configs/default.yaml --check | --run"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.app.supervisor import StepSupervisor, ask_if_solved
from tricky_doors.core.config import load_config
from tricky_doors.core.registries import DEVICES, LLMS, PERCEIVERS, SKILLS, SOLVERS
from tricky_doors.eval.run_report import report as run_report
from tricky_doors.strategy.episode_log import RunRecorder


def check(config_path: str) -> int:
    """Validate that a config builds and every layer is wired. Cheap enough for CI."""
    cfg = load_config(config_path)
    parts = build(cfg)
    print(f"config      : {cfg.name} ({config_path})")
    print(f"device      : {cfg.device.kind}   perceiver: {cfg.perception.kind}   llm: {cfg.llm.kind}")
    print(f"router      : {cfg.router.kind}   skills: {', '.join(parts.skills)}")
    print(f"registered  : devices={DEVICES.names()} perceivers={PERCEIVERS.names()}")
    print(f"              skills={SKILLS.names()} solvers={SOLVERS.names()} llms={LLMS.names()}")
    missing = [n for n in cfg.router.skill_priority if n not in parts.skills]
    if missing:
        print(f"note        : priority lists skills that are not enabled: {missing}")
    print("OK")
    return 0


def preflight(parts, ok: list[str] | None = None) -> list[str]:
    """Ask the device and the perceiver whether they are ready (adb + phone, server + token).

    Parts without a ``preflight()`` (simulator, replay, local models) are skipped. Prints each OK line
    and returns the problems, so a phone run stops in seconds instead of at the first screenshot.
    """
    problems = []
    # The LLM is checked only when the run uses it (B2 router, B0 llm_direct) and its client can be asked.
    llm = getattr(parts, "llm", None)
    llm_used = (type(getattr(parts, "router", None)).__name__ == "LLMRouter"
                or "llm_direct" in (getattr(parts, "skills", None) or {}))
    llm_checkable = callable(getattr(getattr(llm, "inner", llm), "preflight", None))
    checks = [("device", parts.device), ("perception", parts.perceiver)]
    if llm_used and llm_checkable:
        checks.append(("llm", llm))
    for name, part in checks:
        check = getattr(part, "preflight", None)
        if check is None:
            continue
        try:
            line = f"{name}: {check()}"
            print(f"preflight   : {line}")
            if ok is not None:
                ok.append(line)
        except Exception as e:  # noqa: BLE001 (report every problem, then stop)
            problems.append(f"{name}: {e}")
    return problems


def write_replay(run_dir, config_path: str):
    """``replay.html`` in the run folder: per step, what was tapped vs what exploration proposes now.

    It links the screenshots by relative path, so it works inside the run folder (or a copy of the whole
    folder). Returns the path, or None when the run has no step to replay.
    """
    from tricky_doors.sim.replay import replay_run, write_html  # noqa: PLC0415 (only after a recorded run)

    rr = replay_run(run_dir, config_path)
    if not rr.steps:
        return None
    return write_html(rr, run_dir / "replay.html")


def run(config_path: str, log: bool, frames: bool = True, step: bool = False, judge: bool = False,
        note: str = "", max_steps: int | None = None) -> int:
    # --max-steps overrides the config for this run only (it is saved with the run's config): the configs keep
    # their step limit, which the simulator tests rely on.
    cfg = load_config(config_path, {"run": {"max_steps": max_steps}} if max_steps else None)
    parts = build(cfg)
    ready: list[str] = []
    problems = preflight(parts, ready)
    if cfg.text_feedback.enabled:
        from tricky_doors.perception.action_text import StripOCR  # noqa: PLC0415 (optional OCR dependency)

        try:
            line = f"ocr: {StripOCR(cfg.text_feedback).preflight()}"
            print(f"preflight   : {line}")
            ready.append(line)
        except Exception as e:  # noqa: BLE001 (stop before the run, as for the other parts)
            problems.append(f"ocr: {e}")
    if problems:
        for p in problems:
            print(f"preflight   : FAILED {p}", file=sys.stderr)
        return 2
    recorder = RunRecorder.new(cfg.run.log_dir, cfg.name, cfg, save_frames=frames) if log else None
    if recorder is not None:
        recorder.meta(config_path=config_path, note=note, preflight=ready, step_mode=step, judge=judge,
                      device=cfg.device.kind, perceiver=cfg.perception.kind, router=cfg.router.kind,
                      llm=cfg.llm.kind, skills=list(parts.skills))
    supervisor = StepSupervisor() if step else None
    result = Agent(cfg, parts, recorder=recorder, supervisor=supervisor,
                   judge=ask_if_solved if judge else None).run()
    print(json.dumps(asdict(result), indent=2))
    if recorder is not None:
        try:
            replay = write_replay(recorder.dir, config_path)
            if replay is not None:
                print(f"decision viewer: {replay}")
        except Exception as e:  # noqa: BLE001 (the run is recorded; the viewer can be redone)
            print(f"decision viewer failed: {e}; retry: python -m tricky_doors.sim.replay {recorder.dir} "
                  f"--config {config_path} --html {recorder.dir / 'replay.html'}")
        try:
            run_report(recorder.dir)          # report.md + summary.json next to the logs
            print(f"run recorded in {recorder.dir}  (report: {recorder.dir / 'report.md'})")
        except Exception as e:  # noqa: BLE001 (the run itself is recorded; the report can be redone)
            print(f"run recorded in {recorder.dir}  (report failed: {e}; "
                  f"retry: python -m tricky_doors.eval.run_report {recorder.dir})")
    return 0 if result.solved else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tricky-doors")
    ap.add_argument("--config", default="configs/default.yaml")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate wiring and exit")
    mode.add_argument("--run", action="store_true", help="run one episode (default)")
    ap.add_argument("--no-log", action="store_true", help="record nothing")
    ap.add_argument("--no-frames", action="store_true", help="record the run but not its screenshots")
    ap.add_argument("--step", action="store_true", help="supervised: approve every action before it is sent")
    ap.add_argument("--judge", action="store_true",
                    help="real phone: when the run ends unsolved, ask whether the level was solved")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="step limit for this run (default: the config's run.max_steps), e.g. 5000 for a long run")
    ap.add_argument("--note", default="", help='why this run, stored in meta.json (e.g. "level 1, after HUD fix")')
    args = ap.parse_args(argv)
    if args.check:
        return check(args.config)
    return run(args.config, log=not args.no_log, frames=not args.no_frames, step=args.step, judge=args.judge,
               note=args.note, max_steps=args.max_steps)


if __name__ == "__main__":
    sys.exit(main())
