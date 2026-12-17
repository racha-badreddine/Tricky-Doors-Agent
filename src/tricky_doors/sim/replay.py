"""Replay a real phone run through exploration and show what it would have proposed (Member 3, issue #95).

    python -m tricky_doors.sim.replay <run_dir> [--config configs/default.yaml] [--html out.html]

A run directory holds ``steps.jsonl``, ``observations/obs_XXXX.json`` (key ``observation``) and, for the
HTML report, ``frames/obs_XXXX.png``. For every step of the run:

1. the observation the phone saw before the step is loaded into the world model (``WorldModel.update``);
2. ``ExploreSkill`` (options from ``skills.explore`` of the config) is asked what it would propose now;
3. what really happened on the phone (the logged action and feedback, and the observation after it) is
   written to the world model, so the next step sees the same memory the phone run had.

The question is a single counterfactual step: the replay never follows the proposal, because the screens
that would come after a different tap are unknown.

Steps are skipped, and reported, when their observation file is missing or broken, when perception failed
(``failed_XXXX.json`` rows), or when the row has no action to compare with.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, Observation
from tricky_doors.core.config import load_config
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.memory.world_model import WorldModel


@dataclass
class StepReplay:
    step: int
    scene: str
    obs_ref: str
    phone_kind: str                          # tap | use_item | back | ...
    phone_target: str | None
    phone_label: str
    proposal_kind: str | None
    proposal_target: str | None
    proposal_label: str
    rationale: str
    same: bool
    hotspots: list[Hotspot] = field(default_factory=list)
    note: str = ""                           # e.g. the phone action failed


@dataclass
class Skipped:
    step: int | None
    reason: str


@dataclass
class RunReplay:
    run_dir: Path
    meta: dict[str, Any]
    steps: list[StepReplay]
    skipped: list[Skipped]

    @property
    def same_count(self) -> int:
        return sum(s.same for s in self.steps)


# ------------------------------------------------------------------ loading
def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_observation(run_dir: Path, ref: str) -> Observation:
    """``observations/<ref>.json`` -> Observation. Raises ``ValueError`` when missing or broken."""
    path = run_dir / "observations" / f"{ref}.json"
    if not path.is_file():
        raise ValueError(f"observation file {ref}.json is missing")
    try:
        return Observation.model_validate(_read_json(path)["observation"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"observation file {ref}.json is broken ({type(e).__name__})") from e


def read_rows(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "steps.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                rows.append({"_broken": line[:80]})
    return rows


def _phone_action(row: dict[str, Any]) -> Action | None:
    detail = row.get("action_detail")
    if isinstance(detail, dict):
        try:
            return Action.model_validate(detail)
        except ValueError:
            return None
    text = str(row.get("action") or "")                        # failed action: "tap(hotspot_x)"
    if text.startswith("tap(") and text.endswith(")") and "," not in text:
        return Action(kind=ActionKind.TAP, target=text[4:-1])
    return None


def _label(spots: list[Hotspot], target: str | None) -> str:
    h = next((s for s in spots if s.id == target), None)
    return (h.label or h.id) if h else (target or "")


def _name(kind: str | None, target: str | None, label: str) -> str:
    if kind in (None, ""):
        return "-"
    if kind == ActionKind.BACK.value:
        return "BACK"
    if kind == ActionKind.TAP.value:
        return label or target or "tap(xy)"
    return f"{kind} {label or target or ''}".strip()


def display(step: StepReplay, side: str) -> str:
    """Human name of the phone's or the proposed action: the hotspot label, ``BACK``, or ``kind target``."""
    if side == "phone":
        return _name(step.phone_kind, step.phone_target, step.phone_label)
    return _name(step.proposal_kind, step.proposal_target, step.proposal_label)


# ------------------------------------------------------------------ replay
def replay_run(run_dir: str | Path, config: str | Path = "configs/default.yaml") -> RunReplay:
    run = Path(run_dir)
    cfg = load_config(config)
    options = dict(cfg.skills.get("explore") or {})
    meta: dict[str, Any] = {}
    if (run / "meta.json").is_file():
        try:
            meta = _read_json(run / "meta.json")
        except ValueError:
            meta = {}
    world = WorldModel()
    world.start_episode()
    goal = Goal(kind=GoalKind.EXPLORE)
    steps: list[StepReplay] = []
    skipped: list[Skipped] = []
    loaded: str | None = None                                  # obs ref the world model currently shows
    for row in read_rows(run):
        if "_broken" in row:
            skipped.append(Skipped(None, f"unreadable line in steps.jsonl: {row['_broken']!r}"))
            continue
        step = row.get("step")
        if "perception_error" in row:
            skipped.append(Skipped(step, f"perception failed ({row.get('failed_ref', '?')}): "
                                         f"{str(row['perception_error'])[:90]}"))
            continue
        ref, action = row.get("obs_before"), _phone_action(row)
        if not ref or action is None:
            skipped.append(Skipped(step, "no observation reference or no action in the row"))
            continue
        try:
            obs = load_observation(run, ref)
        except ValueError as e:
            skipped.append(Skipped(step, str(e)))
            continue
        if loaded != ref:
            world.update(observation=obs)                      # the first step, or a gap in the run
            loaded = ref
        skill = ExploreSkill(**options)
        proposal = skill.propose(world, goal)
        first = proposal.actions[0] if proposal.actions else None
        p_kind = first.kind.value if first else None
        p_target = first.target if first else None
        same = bool(first) and first.kind == action.kind and first.target == action.target
        spots = list(obs.hotspots)
        phone_label = _label(spots, action.target) or str((row.get("target") or {}).get("label") or "")
        steps.append(StepReplay(
            step=int(step or 0), scene=obs.scene_id, obs_ref=ref, phone_kind=action.kind.value,
            phone_target=action.target, phone_label=phone_label, proposal_kind=p_kind,
            proposal_target=p_target, proposal_label=_label(spots, p_target),
            rationale=str(getattr(proposal, "rationale", "") or ""), same=same, hotspots=spots,
            note=str(row.get("error") or ""),
        ))
        # What happened on the phone goes into the memory, as the agent did (feedback + the next screen).
        fb = row.get("feedback")
        after_ref = row.get("obs_after")
        if isinstance(fb, dict) and after_ref:
            try:
                after = load_observation(run, after_ref)
                feedback = Feedback.model_validate({**fb, "action": action})
            except ValueError as e:
                skipped.append(Skipped(step, f"memory not updated after the step: {e}"))
                continue
            world.update(observation=after, feedback=feedback)
            loaded = after_ref
    return RunReplay(run, meta, steps, skipped)


# ------------------------------------------------------------------ console table
def format_table(rr: RunReplay) -> str:
    header = ("step", "scene", "phone tapped", "exploration proposes", "same", "rationale")
    body = [
        (str(s.step), s.scene[-12:], display(s, "phone"), display(s, "proposal"), "yes" if s.same else "NO",
         (re.sub(r" in scene_\S+", "", s.rationale) + (f" [{s.note}]" if s.note else ""))[:90])
        for s in rr.steps
    ]
    widths = [max(len(r[i]) for r in [header, *body]) for i in range(len(header))]

    def line(cells: tuple[str, ...]) -> str:
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True)) + " |"

    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    out = [line(header), sep, *(line(r) for r in body)]
    out.append(f"\n{rr.same_count}/{len(rr.steps)} proposals equal the phone's choice")
    for sk in rr.skipped:
        out.append(f"skipped step {sk.step if sk.step is not None else '?'}: {sk.reason}")
    return "\n".join(out)


# ------------------------------------------------------------------ HTML report
def png_size(path: Path) -> tuple[int, int] | None:
    """Width and height from the PNG header (no image library)."""
    try:
        with path.open("rb") as f:
            head = f.read(24)
        if head[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        w, h = struct.unpack(">II", head[16:24])
        return int(w), int(h)
    except OSError:
        return None


_COLOURS = {"box": "#3b82f6", "ui": "#f59e0b", "phone": "#ef4444", "proposal": "#22c55e"}


def _rect(h: Hotspot, colour: str, width: int, dash: str = "", label: str | None = None) -> str:
    x1, y1, x2, y2 = h.bbox
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    out = (f'<rect x="{x1}" y="{y1}" width="{x2 - x1}" height="{y2 - y1}" fill="none" '
           f'stroke="{colour}" stroke-width="{width}"{dash_attr}/>')
    if label:
        out += (f'<text x="{x1 + 4}" y="{max(y1 - 6, 24)}" font-size="26" fill="{colour}" '
                f'stroke="#000" stroke-width="0.6">{html.escape(label)}</text>')
    return out


def _step_section(s: StepReplay, run_dir: Path, out_dir: Path) -> str:
    frame = run_dir / "frames" / f"{s.obs_ref}.png"
    size = png_size(frame) if frame.is_file() else None
    ext_w = max([h.bbox[2] for h in s.hotspots] + [1])
    ext_h = max([h.bbox[3] for h in s.hotspots] + [1])
    w, h = size or (ext_w, ext_h)
    by_id = {x.id: x for x in s.hotspots}
    shapes = [_rect(x, _COLOURS["ui" if x.kind == "ui" else "box"], 3) for x in s.hotspots]
    phone, prop = by_id.get(s.phone_target or ""), by_id.get(s.proposal_target or "")
    if prop is not None:
        shapes.append(_rect(prop, _COLOURS["proposal"], 8, "24 12", "exploration"))
    if phone is not None:
        shapes.append(_rect(phone, _COLOURS["phone"], 8, "", "phone"))
    img = ""
    if size:
        rel = os.path.relpath(frame, out_dir)
        img = f'<img src="{html.escape(rel.replace(os.sep, "/"))}" alt="frame {s.obs_ref}">'
    svg = f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">{"".join(shapes)}</svg>'
    verdict = "same choice" if s.same else "different choice"
    text = (f"<p>Phone tapped <b>{html.escape(display(s, 'phone'))}</b>; exploration would "
            f"<b>{html.escape(display(s, 'proposal'))}</b>. {html.escape(s.rationale)}"
            f"{' Phone action failed: ' + html.escape(s.note) if s.note else ''}</p>")
    if phone is None and s.phone_kind == "tap":
        text += "<p><i>The tapped box is not in this observation.</i></p>"
    return (f'<section id="step{s.step}" class="{"same" if s.same else "diff"}">'
            f"<h2>Step {s.step} &middot; {html.escape(s.scene)} &middot; {verdict}</h2>"
            f'<div class="frame" style="aspect-ratio:{w}/{h}">{img}{svg}</div>{text}</section>')


_CSS = """
body{font-family:system-ui,sans-serif;margin:1.5rem auto;max-width:1100px;padding:0 1rem;color:#111}
section{margin:2rem 0;padding-bottom:1rem;border-bottom:1px solid #ddd}
h2{font-size:1.05rem} .same h2{color:#15803d} .diff h2{color:#b91c1c}
.frame{position:relative;width:100%;background:#eee}
.frame img,.frame svg{position:absolute;inset:0;width:100%;height:100%}
.legend span{display:inline-block;margin-right:1rem}
table{border-collapse:collapse;font-size:.85rem} td,th{border:1px solid #ccc;padding:.2rem .5rem;text-align:left}
"""


def render_html(rr: RunReplay, out_path: str | Path) -> str:
    """One-file report; frames are referenced by a path relative to ``out_path`` (nothing is copied)."""
    out_dir = Path(out_path).resolve().parent
    run_dir = rr.run_dir.resolve()
    legend = "".join(f'<span><b style="color:{c}">&#9632;</b> {n}</span>' for n, c in (
        ("detected box", _COLOURS["box"]), ("ui box", _COLOURS["ui"]),
        ("tapped on the phone", _COLOURS["phone"]), ("proposed by exploration (dashed)", _COLOURS["proposal"])))
    rows = "".join(
        f'<tr><td><a href="#step{s.step}">{s.step}</a></td><td>{html.escape(display(s, "phone"))}</td>'
        f'<td>{html.escape(display(s, "proposal"))}</td><td>{"yes" if s.same else "NO"}</td></tr>'
        for s in rr.steps)
    skipped = "".join(f"<li>step {sk.step if sk.step is not None else '?'}: {html.escape(sk.reason)}</li>"
                      for sk in rr.skipped)
    meta = rr.meta
    head = (f"<p>{html.escape(str(meta.get('started_at', '')))} &middot; config "
            f"{html.escape(str(meta.get('config_path', '')))} &middot; commit "
            f"{html.escape(str(meta.get('git_commit', '')))}</p>") if meta else ""
    body = "".join(_step_section(s, run_dir, out_dir) for s in rr.steps)
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f"<title>Replay {html.escape(rr.run_dir.name)}</title><style>{_CSS}</style></head><body>"
        f"<h1>Replay: {html.escape(rr.run_dir.name)}</h1>{head}"
        f"<p>{rr.same_count} of {len(rr.steps)} proposals equal the phone's choice. Exploration is asked one "
        "step at a time; the run is never continued with its proposal.</p>"
        f'<p class="legend">{legend}</p>'
        f"<table><tr><th>step</th><th>phone</th><th>exploration</th><th>same</th></tr>{rows}</table>"
        f"{('<h3>Skipped</h3><ul>' + skipped + '</ul>') if skipped else ''}{body}</body></html>"
    )


def write_html(rr: RunReplay, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(rr, path), encoding="utf-8")
    return path


# ------------------------------------------------------------------ command line
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Replay a real phone run through exploration.")
    ap.add_argument("run_dir", help="run folder with steps.jsonl and observations/")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--html", default=None, help="write a one-file HTML report here")
    args = ap.parse_args(argv)
    try:
        rr = replay_run(args.run_dir, args.config)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not rr.steps:
        print(f"{Path(args.run_dir).name}: no replayable step")
        for sk in rr.skipped:
            print(f"skipped step {sk.step if sk.step is not None else '?'}: {sk.reason}")
        return 1
    print(format_table(rr))
    if args.html:
        print(f"report: {write_html(rr, args.html)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
