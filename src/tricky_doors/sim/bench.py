"""Run the agent on every simulator scenario and print one row per scenario (Member 3).

    python -m tricky_doors.sim.bench --config configs/default.yaml [--scenario far_key ...] [--log-dir runs/bench]
                                     [--unknown-kinds] [--id-noise P] [--noise-seed N]

The config is used as-is except ``device.options.scenario``; episode logs go to ``<log-dir>/<scenario>.jsonl``.
``--unknown-kinds`` makes the sim perceiver report every hotspot as ``kind="unknown"`` (like real screens).
``--id-noise P`` gives each hotspot, in each frame, a fresh ``hotspot_<hex>`` id (and a few pixels of box shift)
with probability P, like unstable ids from real perception; ``--noise-seed`` makes it repeatable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from tricky_doors.app.agent import Agent, EpisodeResult
from tricky_doors.app.build import build
from tricky_doors.core.config import load_config
from tricky_doors.sim.simulator import SCENARIO_DIR


def scenario_names() -> list[str]:
    return sorted(p.stem for p in SCENARIO_DIR.glob("*.yaml"))


def run_scenario(
    config: str | Path, scenario: str, log_dir: Path | None = None, unknown_kinds: bool = False,
    id_noise: float = 0.0, noise_seed: int = 0,
) -> EpisodeResult:
    overrides: dict[str, Any] = {"device": {"kind": "sim", "options": {"scenario": scenario}}}
    sim_opts: dict[str, Any] = {}
    if unknown_kinds:
        sim_opts["unknown_kinds"] = True
    if id_noise:
        sim_opts.update(id_noise=id_noise, noise_seed=noise_seed)
    if sim_opts:
        overrides["perception"] = {"kind": "sim", "options": sim_opts}
    cfg = load_config(config, overrides)
    log_path = log_dir / f"{scenario}.jsonl" if log_dir else None
    return Agent(cfg, build(cfg), log_path).run()


def format_table(rows: list[tuple[str, EpisodeResult]]) -> str:
    header = ("scenario", "solved", "steps", "taps", "skill_counts")
    body = [
        (name, "yes" if r.solved else "no", str(r.steps), str(r.taps),
         ", ".join(f"{k}={v}" for k, v in sorted(r.skill_counts.items())))
        for name, r in rows
    ]
    widths = [max(len(row[i]) for row in [header, *body]) for i in range(len(header))]

    def line(cells: tuple[str, ...]) -> str:
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True)) + " |"

    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    return "\n".join([line(header), sep, *(line(row) for row in body)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tricky_doors.sim.bench")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenario", action="append", help="run only these scenarios (repeatable)")
    ap.add_argument("--log-dir", default="runs/bench", help="episode logs; '' disables logging")
    ap.add_argument("--unknown-kinds", action="store_true", help="report every hotspot kind as 'unknown'")
    ap.add_argument("--id-noise", type=float, default=0.0, help="per-frame probability of a fresh hotspot id")
    ap.add_argument("--noise-seed", type=int, default=0, help="seed for --id-noise")
    args = ap.parse_args(argv)
    names = args.scenario or scenario_names()
    unknown = sorted(set(names) - set(scenario_names()))
    if unknown:
        ap.error(f"unknown scenarios: {unknown}")
    log_dir = Path(args.log_dir) if args.log_dir else None
    if not 0.0 <= args.id_noise <= 1.0:
        ap.error("--id-noise must be between 0 and 1")
    rows = [
        (name, run_scenario(args.config, name, log_dir, args.unknown_kinds, args.id_noise, args.noise_seed))
        for name in names
    ]
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
