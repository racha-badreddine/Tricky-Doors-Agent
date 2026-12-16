"""Compare baselines over many recorded runs (Member 4): the tables and charts for the final report.

    python -m tricky_doors.eval.aggregate runs/<run> [runs/<run> ...] [--out evaluation] [--group baseline|config|note]

Every run folder is read with ``eval.run_report`` (the same numbers as its ``report.md``). Runs are
grouped by baseline (default), by config name, or by the ``--note`` given at the run (``--group note``,
the text before the first comma: ``--note "B1 hybrid, try 2"`` groups as ``B1 hybrid``).

Baseline, from the recorded config: ``B0`` = the LLM picks every action (router ``fixed``), ``B1`` =
rule router, ``B2`` = LLM router. Writes into ``--out``:

* ``runs.csv``: one row per run (outcome, progress, time, perception, decisions);
* ``baselines.csv`` and ``baselines.md``: one row per group (rates, means, medians);
* ``chart_*.png``: one bar chart per headline metric (needs Pillow; skipped without it).

Protocol: docs/evaluation-protocol.md.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

from .run_report import load_run, summarize_run

# (key, header, how to aggregate over a group, chart?)
GROUP_METRICS: list[tuple[str, str, str, bool]] = [
    ("solved", "solve rate", "rate", True),
    ("got_item", "runs with an item", "rate", True),
    ("items", "items per run", "mean", True),
    ("first_item_step", "steps to first item (median)", "median", False),
    ("first_item_min", "minutes to first item (median)", "median", True),
    ("scenes", "scenes reached", "mean", True),
    ("steps", "steps", "mean", False),
    ("changed_rate", "actions that changed the screen", "mean", False),
    ("loops", "loops", "mean", False),
    ("s_per_step", "seconds per step", "mean", True),
    ("perception_calls", "perception calls", "mean", False),
    ("perception_skipped", "perception skipped (fast path)", "mean", False),
    ("perception_failed", "failed perceptions", "mean", False),
    ("llm_calls", "LLM calls", "mean", False),
    ("llm_abstentions", "LLM abstentions", "mean", False),
]

RUN_COLUMNS = [
    "run", "group", "baseline", "config", "note", "commit", "solved", "solved_by", "end_reason", "steps", "wall_min",
    "s_per_step", "items", "got_item", "first_item_step", "first_item_min", "scenes", "scene_changes", "actions",
    "changed_rate", "loops", "perception_calls", "perception_skipped", "perception_failed", "llm_calls",
    "llm_abstentions", "skills",
]


def baseline_of(config: dict[str, Any]) -> str:
    router = (config.get("router") or {}).get("kind")
    return {"fixed": "B0", "rule": "B1", "llm": "B2"}.get(router or "", router or "?")


def run_row(run_dir: str | Path) -> dict[str, Any]:
    """One run as a flat row (the numbers of its report.md, plus time to the first item)."""
    run = load_run(run_dir)
    s = summarize_run(run)
    o, tm, pc, dc, ef, pg = s["outcome"], s["time"], s["perception"], s["decisions"], s["effect"], s["progress"]
    first = pg["items_gained"][0] if pg["items_gained"] else None
    first_t = None
    if first is not None:
        first_t = next((r.get("t") for r in run["steps"] if r.get("step") == first["step"] and "changed" in r), None)
    cfg = run["config"]
    wall = tm.get("wall_s")
    return {
        "run": s["run"], "baseline": baseline_of(cfg), "config": cfg.get("name") or "", "note": s["note"],
        "commit": (s["code"] or {}).get("git_commit") or "",
        "solved": bool(o.get("solved")), "solved_by": o.get("solved_by") or "", "end_reason": o.get("end_reason") or "",
        "steps": o.get("steps") or 0, "wall_min": round(wall / 60, 1) if wall else None,
        "s_per_step": tm.get("per_step_s"),
        "items": len(pg["items_gained"]), "got_item": bool(pg["items_gained"]),
        "first_item_step": first["step"] if first else None,
        "first_item_min": round(first_t / 60, 1) if isinstance(first_t, (int, float)) else None,
        "scenes": len(pc["frames_per_scene"]) or (o.get("scenes_seen") or 0),
        "scene_changes": len(pg["scene_changes"]), "actions": ef["actions"], "changed_rate": ef["changed_rate"],
        "loops": len(ef["loops"]), "perception_calls": pc["frames"], "perception_skipped": tm.get("perception_skipped", 0),
        "perception_failed": pc["failed"], "llm_calls": o.get("llm_calls") or 0,
        "llm_abstentions": o.get("llm_abstentions") or 0,
        "skills": " ".join(f"{k}={v.get('actions', 0)}" for k, v in dc["skills"].items()),
    }


def _group_key(row: dict[str, Any], by: str) -> str:
    if by == "config":
        return row["config"] or "?"
    if by == "note":
        return (row["note"].split(",")[0].strip() or row["baseline"]) if row["note"] else row["baseline"]
    return row["baseline"]


def _agg(values: list[Any], how: str) -> float | None:
    vals = [v for v in values if v is not None and v != ""]
    if how == "rate":
        return round(sum(bool(v) for v in values) / len(values), 2) if values else None
    nums = [float(v) for v in vals]
    if not nums:
        return None
    return round(median(nums) if how == "median" else mean(nums), 2)


def summarize_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    out = []
    for name in sorted(groups):
        rs = groups[name]
        g: dict[str, Any] = {"group": name, "runs": len(rs), "baseline": ",".join(sorted({r["baseline"] for r in rs}))}
        for key, _, how, _ in GROUP_METRICS:
            g[key] = _agg([r[key] for r in rs], how)
        out.append(g)
    return out


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float) and 0 <= v <= 1 and v != int(v):
        return f"{v:.2f}"
    return str(v)


def markdown(groups: list[dict[str, Any]], rows: list[dict[str, Any]]) -> str:
    head = ["group", "runs"] + [h for _, h, _, _ in GROUP_METRICS]
    lines = ["# Baselines", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for g in groups:
        lines.append("| " + " | ".join([g["group"], str(g["runs"])] + [_fmt(g[k]) for k, _, _, _ in GROUP_METRICS]) + " |")
    lines += ["", "Rates are shares of runs; steps / minutes to the first item are medians over the runs that got one;",
              "the other numbers are means per run. One row per run is in runs.csv.", "", "## Runs", "",
              "| run | group | solved | end | steps | items | first item (step) | scenes | s/step | note |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['run']} | {r['group']} | {r['solved']} | {r['end_reason'][:30]} | {r['steps']} | {r['items']} | "
                     f"{_fmt(r['first_item_step'])} | {r['scenes']} | {_fmt(r['s_per_step'])} | {r['note'][:40]} |")
    return "\n".join(lines) + "\n"


def bar_chart(groups: list[dict[str, Any]], key: str, title: str, path: Path) -> Path | None:
    """A plain bar chart, one bar per group, value written on each bar. None without Pillow."""
    try:
        from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415 (optional)
    except ImportError:
        return None
    try:
        font, small = ImageFont.load_default(size=22), ImageFont.load_default(size=16)
    except TypeError:                                   # Pillow < 10.1: one fixed small font
        font = small = ImageFont.load_default()
    values = [(g["group"], g[key], g["runs"]) for g in groups]
    w, h, left, bottom, top = 160 * max(2, len(values)) + 120, 440, 70, 70, 85
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    d.text((left, 16), title, fill=(20, 20, 20), font=font)
    nums = [float(v) for _, v, _ in values if v is not None]
    peak = max(nums + [1e-9]) if key not in ("solved", "got_item") else 1.0
    d.line([(left, h - bottom), (w - 30, h - bottom)], fill=(120, 120, 120), width=1)
    colours = [(60, 110, 180), (220, 130, 40), (70, 150, 90), (170, 70, 140), (120, 120, 120)]
    slot = (w - left - 30) / max(1, len(values))
    for i, (name, v, n) in enumerate(values):
        x1 = left + i * slot + slot * 0.2
        x2 = left + (i + 1) * slot - slot * 0.2
        height = 0 if v is None else (h - bottom - top) * float(v) / peak
        y1 = h - bottom - height
        d.rectangle([x1, y1, x2, h - bottom], fill=colours[i % len(colours)])
        d.text((x1, y1 - 24), "-" if v is None else _fmt(v), fill=(20, 20, 20), font=font)
        d.text((x1, h - bottom + 8), name[:18], fill=(20, 20, 20), font=font)
        d.text((x1, h - bottom + 36), f"{n} run(s)", fill=(110, 110, 110), font=small)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


def aggregate(run_dirs: list[str | Path], out: str | Path, group_by: str = "baseline") -> dict[str, Any]:
    rows, skipped = [], []
    for d in run_dirs:
        try:
            row = run_row(d)
        except (FileNotFoundError, KeyError, ValueError) as e:
            skipped.append(f"{d}: {e}")
            continue
        row["group"] = _group_key(row, group_by)
        rows.append(row)
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = summarize_groups(rows)
    with (out_dir / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RUN_COLUMNS)
        w.writeheader()
        w.writerows([{k: r.get(k) for k in RUN_COLUMNS} for r in rows])
    with (out_dir / "baselines.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["group", "runs", "baseline"] + [k for k, _, _, _ in GROUP_METRICS]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(groups)
    (out_dir / "baselines.md").write_text(markdown(groups, rows), encoding="utf-8")
    charts = [p for key, title, _, chart in GROUP_METRICS if chart and groups
              if (p := bar_chart(groups, key, title, out_dir / f"chart_{key}.png")) is not None]
    return {"rows": rows, "groups": groups, "skipped": skipped, "charts": charts, "out": out_dir}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tricky_doors.eval.aggregate", description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="run folders (runs/<name>)")
    ap.add_argument("--out", default="evaluation", help="folder for runs.csv, baselines.csv/.md and charts")
    ap.add_argument("--group", choices=["baseline", "config", "note"], default="baseline")
    args = ap.parse_args(argv)
    result = aggregate(args.runs, args.out, args.group)
    for s in result["skipped"]:
        print(f"skipped {s}", file=sys.stderr)
    if not result["rows"]:
        print("no run could be read", file=sys.stderr)
        return 1
    print((result["out"] / "baselines.md").read_text(encoding="utf-8"))
    print(f"written to {result['out']}: runs.csv, baselines.csv, baselines.md, {len(result['charts'])} chart(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
