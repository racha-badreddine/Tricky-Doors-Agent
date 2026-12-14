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


def preflight(parts) -> list[str]:
    """Ask the device and the perceiver whether they are ready (adb + phone, server + token).

    Parts without a ``preflight()`` (simulator, replay, local models) are skipped. Prints each OK line
    and returns the problems, so a phone run stops in seconds instead of at the first screenshot.
    """
    problems = []
    for name, part in (("device", parts.device), ("perception", parts.perceiver)):
        check = getattr(part, "preflight", None)
        if check is None:
            continue
        try:
            print(f"preflight   : {check()}")
        except Exception as e:  # noqa: BLE001 (report every problem, then stop)
            problems.append(f"{name}: {e}")
    return problems


def run(config_path: str, log: bool, frames: bool = True, step: bool = False, judge: bool = False) -> int:
    cfg = load_config(config_path)
    parts = build(cfg)
    problems = preflight(parts)
    if problems:
        for p in problems:
            print(f"preflight   : FAILED {p}", file=sys.stderr)
        return 2
    recorder = RunRecorder.new(cfg.run.log_dir, cfg.name, cfg, save_frames=frames) if log else None
    supervisor = StepSupervisor() if step else None
    result = Agent(cfg, parts, recorder=recorder, supervisor=supervisor,
                   judge=ask_if_solved if judge else None).run()
    print(json.dumps(asdict(result), indent=2))
    if recorder is not None:
        print(f"run recorded in {recorder.dir}")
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
    args = ap.parse_args(argv)
    if args.check:
        return check(args.config)
    return run(args.config, log=not args.no_log, frames=not args.no_frames, step=args.step, judge=args.judge)


if __name__ == "__main__":
    sys.exit(main())
