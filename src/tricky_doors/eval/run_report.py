"""What worked and what did not in recorded runs (Member 4).

    python -m tricky_doors.eval.run_report runs/<run> [runs/<run2> ...]

Reads a run folder written by ``RunRecorder`` (meta.json, config.json, steps.jsonl, observations/,
result.json), prints a report and writes ``report.md`` and ``summary.json`` next to it. With several runs
it also prints one comparison table (e.g. before/after a fix). Older runs work too: fields they did not
record yet are just left out.

Sections: outcome, where the time went, perception (failures by cause, hotspots per frame, scenes,
puzzles, id stability), decisions (skills, router, triggers such as STUCK), effect of actions (taps that
changed something, targets tapped again and again without effect), progress (scene changes, items) and a
step-by-step timeline with links to the screenshots.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

LOOP_TAPS = 3          # a target tapped this often without any change is reported as a loop


# ------------------------------------------------------------------------------------------- loading


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_run(run_dir: str | Path) -> dict[str, Any]:
    d = Path(run_dir)
    if not (d / "steps.jsonl").exists():
        raise FileNotFoundError(f"{d} is not a run folder (no steps.jsonl)")
    steps = []
    for line in (d / "steps.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            steps.append(json.loads(line))
        except ValueError:
            continue                              # a line cut off by a crash
    observations = [o for p in sorted((d / "observations").glob("*.json")) if (o := _read_json(p))]
    return {"dir": d, "meta": _read_json(d / "meta.json") or {}, "config": _read_json(d / "config.json") or {},
            "result": _read_json(d / "result.json") or {}, "steps": steps, "observations": observations}


# --------------------------------------------------------------------------------------- summarising


def _stats(values: list[float]) -> dict[str, float] | None:
    values = [float(v) for v in values if isinstance(v, (int, float))]
    if not values:
        return None
    return {"n": len(values), "mean": round(mean(values), 2), "median": round(median(values), 2),
            "max": round(max(values), 2), "total": round(sum(values), 1)}


def failure_cause(error: str) -> str:
    """Group perception errors: what to fix differs (network vs model vs setup)."""
    e = error.lower()
    if "cannot reach" in e or "still unreachable" in e:
        return "server unreachable (network / tunnel / Colab)"
    if "401" in e or "403" in e or "no token" in e:
        return "token missing or wrong"
    if "abstained" in e or "scene identification" in e:
        return "scene not recognised"
    if "aspect" in e or "20:9" in e or "landscape" in e:
        return "screenshot shape rejected"
    if "422" in e or "500" in e:
        return "perception failed on the frame"
    if "screencap" in e or "adb" in e or "calledprocesserror" in e:
        return "screenshot (adb) failed"
    return "other"


def _target_name(rec: dict[str, Any]) -> str:
    t = rec.get("target") or {}
    detail = rec.get("action_detail") or {}
    ident = t.get("id") or detail.get("target")
    label = t.get("label")
    if ident and label and label != ident:
        return f"{label} [{ident}]"
    return str(ident or label or rec.get("action", "?"))


def short_scene(scene: str | None) -> str:
    """``scene_<hash>_0004`` -> ``#0004`` (the screen's number in this run)."""
    if not scene:
        return "?"
    tail = scene.rsplit("_", 1)[-1]
    return f"#{tail}" if tail.isdigit() else scene


def _scene_of(r: dict[str, Any]) -> str:
    return r.get("scene_before") or (r.get("feedback") or {}).get("scene_before") or r.get("scene") or "?"


def _left_how(r: dict[str, Any]) -> str:
    """Which rule took us off a screen with this action."""
    skill, why = r.get("skill", "?"), r.get("rationale") or ""
    if skill == "explore" and "without progress; leaving" in why:
        return "explore: leave rule (taps without progress)"
    if skill == "explore" and "leave unsolvable" in why:
        return "explore: unsolvable puzzle"
    if skill == "explore" and why.startswith("walking to frontier"):
        return "explore: walking to another screen"
    return skill


def screen_visits(acted: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The run as a list of visits: consecutive actions on one screen, and how each visit ended."""
    visits: list[dict[str, Any]] = []
    for r in acted:
        scene = _scene_of(r)
        if not visits or visits[-1]["scene"] != scene or visits[-1].get("_closed"):
            visits.append({"scene": scene, "first_step": r.get("step"), "obs": r.get("obs_before"),
                           "actions": 0, "changed": 0, "items": [], "skills": Counter(), "sweep_taps": 0,
                           "stuck": 0, "t0": r.get("t"), "t1": r.get("t"), "ended": "run ended here"})
        v = visits[-1]
        fb = r.get("feedback") or {}
        v["actions"] += 1
        v["changed"] += bool(r.get("changed"))
        v["items"] += list(fb.get("gained_items") or [])
        v["skills"][r.get("skill", "?")] += 1
        v["sweep_taps"] += r.get("skill") == "sweep"
        v["stuck"] += r.get("trigger") == "stuck"
        v["last_step"], v["t1"] = r.get("step"), r.get("t", v["t1"])
        after = fb.get("scene_after")
        if after and after != scene:
            v["ended"] = f"to {short_scene(after)} via {_target_name(r)} ({_left_how(r)})"
            v["_closed"] = True
    out = []
    for i, v in enumerate(visits):           # time on a screen: until the next screen's first action
        t0, t1 = v.pop("t0"), v.pop("t1")
        if i + 1 < len(visits):
            t1 = visits[i + 1]["t0"]
        v.pop("_closed", None)
        v["seconds"] = round(t1 - t0, 1) if isinstance(t0, (int, float)) and isinstance(t1, (int, float)) else None
        v["skills"] = dict(v["skills"].most_common())
        out.append(v)
    return out


def rules_fired(acted: list[dict[str, Any]]) -> dict[str, Any]:
    """How often the rules made for the 16 Dec problems acted, and whether it worked."""
    def moved(r: dict[str, Any]) -> bool:
        fb = r.get("feedback") or {}
        return bool(fb.get("scene_after")) and fb.get("scene_after") != fb.get("scene_before")

    leave = [r for r in acted if r.get("skill") == "leave_screen"]
    explore_leave = [r for r in acted if r.get("skill") == "explore"
                     and "without progress; leaving" in (r.get("rationale") or "")]
    sweep = [r for r in acted if r.get("skill") == "sweep"]
    stuck = [r for r in acted if r.get("trigger") == "stuck"]
    return {
        "leave_screen": {"actions": len(leave), "left": sum(map(moved, leave)),
                         "back_key": sum(1 for r in leave if (r.get("action_detail") or {}).get("kind") == "back")},
        "explore_leave_rule": {"actions": len(explore_leave), "left": sum(map(moved, explore_leave))},
        "sweep": {"taps": len(sweep), "changed": sum(1 for r in sweep if r.get("changed")),
                  "items": sum(len((r.get("feedback") or {}).get("gained_items") or []) for r in sweep),
                  "screens": len({_scene_of(r) for r in sweep})},
        "stuck": {"events": len(stuck), "recovery_skills": dict(Counter(r.get("skill") for r in stuck))},
    }


def llm_use(acted: list[dict[str, Any]], result: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Was the LLM asked, and when not, why (16 Dec: never called, one skill was eligible at every choice)."""
    router = (cfg.get("router") or {}).get("kind")
    direct = sum(1 for r in acted if r.get("skill") == "llm_direct")
    if router != "llm" and not direct:
        return None
    asked = [r for r in acted if _router_kind(r.get("why", "")) in ("llm", "llm abstained -> priority")]
    choices = [r for r in acted if r.get("why") != "sticky"]
    return {
        "calls": result.get("llm_calls"), "errors": result.get("llm_errors"), "last_error": result.get("llm_last_error"),
        "decisions_by_llm": sum(1 for r in asked if _router_kind(r.get("why", "")) == "llm"),
        "abstained": sum(1 for r in asked if _router_kind(r.get("why", "")) != "llm"),
        "choices": len(choices),
        "one_option": sum(1 for r in choices if _router_kind(r.get("why", "")) == "only option"),
        "stuck_recovery": sum(1 for r in choices if _router_kind(r.get("why", "")) == "stuck recovery"),
        "llm_direct_actions": direct,
        "picked": dict(Counter(r.get("skill") for r in asked if _router_kind(r.get("why", "")) == "llm")),
    }


def _fallback_result(acted: list[dict[str, Any]]) -> dict[str, Any]:
    """Outcome from steps.jsonl when result.json is missing or empty (the run was killed before saving)."""
    scenes = {s for r in acted for s in (_scene_of(r), (r.get("feedback") or {}).get("scene_after")) if s}
    last_t = next((r["t"] for r in reversed(acted) if isinstance(r.get("t"), (int, float))), None)
    return {"solved": None, "end_reason": "not saved (the run was stopped before saving its result)",
            "steps": len(acted), "scenes_seen": len(scenes), "wall_seconds": last_t,
            "taps": sum(1 for r in acted if (r.get("action_detail") or {}).get("kind") in ("tap", "use_item"))}


def summarize_run(run: dict[str, Any]) -> dict[str, Any]:
    meta, result, cfg = run["meta"], run["result"], run["config"]
    steps = run["steps"]
    acted = [r for r in steps if "changed" in r and "skill" in r]                     # actions sent and seen
    if not result:
        result = _fallback_result(acted)
    good_obs = [o for o in run["observations"] if "observation" in o]
    failed_obs = [o for o in run["observations"] if "error" in o and "observation" not in o]

    # perception ------------------------------------------------------------------------------------
    hotspots = [len(o["observation"].get("hotspots") or []) for o in good_obs]
    scenes = Counter(o["observation"].get("scene_id") for o in good_obs)
    puzzles = Counter(p for o in good_obs if (p := o["observation"].get("puzzle_kind")))
    kinds = Counter(h.get("kind", "unknown") for o in good_obs for h in o["observation"].get("hotspots") or [])
    failures = Counter(failure_cause(o.get("error", "")) for o in failed_obs)
    model = _model_telemetry(good_obs)
    failure_examples: dict[str, str] = {}
    for o in failed_obs:
        failure_examples.setdefault(failure_cause(o.get("error", "")), str(o.get("error", ""))[:200])

    # decisions -------------------------------------------------------------------------------------
    per_skill: dict[str, Counter] = defaultdict(Counter)
    for r in acted:
        c = per_skill[r["skill"]]
        c["actions"] += 1
        c["changed"] += bool(r.get("changed"))
        c["gained_item"] += bool((r.get("feedback") or {}).get("gained_items"))
        c[str(r.get("termination", "continue")).lower()] += 1
    for r in steps:
        if "error" in r and "skill" in r and "changed" not in r:
            per_skill[r["skill"]]["exec_errors"] += 1
    triggers = Counter(r.get("trigger") for r in acted if r.get("trigger"))
    router_reasons = Counter(_router_kind(r.get("why", "")) for r in acted)
    supervisor = Counter(r["supervisor"] for r in steps if r.get("supervisor"))
    idle = sum(1 for r in steps if "idle" in r)
    contradictions = sum(1 for r in acted if r.get("contradiction"))

    # effect of actions -----------------------------------------------------------------------------
    by_target: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for r in acted:
        if (r.get("action_detail") or {}).get("kind") in ("tap", "use_item") or r.get("target"):
            scene = r.get("scene_before") or (r.get("feedback") or {}).get("scene_before") or "?"
            c = by_target[(scene, _target_name(r))]
            c["taps"] += 1
            c["changed"] += bool(r.get("changed"))
    top_targets = sorted(by_target.items(), key=lambda kv: -kv[1]["taps"])[:12]
    loops = [{"scene": s, "target": t, "taps": c["taps"]} for (s, t), c in by_target.items()
             if c["taps"] >= LOOP_TAPS and c["changed"] == 0]

    # progress --------------------------------------------------------------------------------------
    moves, items = [], []
    for r in acted:
        fb = r.get("feedback") or {}
        if fb.get("scene_before") and fb.get("scene_after") and fb["scene_before"] != fb["scene_after"]:
            moves.append({"step": r.get("step"), "from": fb["scene_before"], "to": fb["scene_after"],
                          "via": _target_name(r)})
        for item in fb.get("gained_items") or []:
            items.append({"step": r.get("step"), "item": item, "via": _target_name(r)})

    # time ------------------------------------------------------------------------------------------
    timing = [r.get("timing") or {} for r in acted]
    wall = result.get("wall_seconds")
    n_steps = result.get("steps", len(acted))
    quick = [r["quick_check"] for r in acted if r.get("quick_check")]
    time_info = {
        "fast_checks": len(quick),
        "perception_skipped": sum(1 for q in quick if not q.get("changed")),
        "wall_s": wall,
        "per_step_s": round(wall / n_steps, 1) if wall and n_steps else None,
        "perception_s": _stats([o.get("perception_seconds") for o in good_obs]),
        "server_model_s": _stats([o.get("server_seconds") for o in good_obs]),
        "screenshot_s": _stats([o.get("capture_seconds") for o in good_obs]),
        "decide_s": _stats([t.get("decide_s") for t in timing]),
        "act_s": _stats([t.get("act_s") for t in timing]),
        "failed_perception_s": _stats([o.get("perception_seconds") for o in failed_obs]),
    }
    text_steps = [r for r in run["steps"] if r.get("text_feedback") is not None]
    exposures = [e for r in run["steps"] for e in r.get("text_prompt_exposures", [])]
    exposed_keys = {key for e in exposures for key in e["event_keys"]}
    messages = []
    for row in text_steps:
        for event in (row.get("feedback") or {}).get("text_events", []) + row.get("unapplied_text_events", []):
            key = f"{event['episode']}/{event['step']}/{event['capture']['offset_s']}"
            messages.append({**event, "exposed_to_planner": key in exposed_keys})
    text_summary = {
        "actions": len(text_steps), "events": messages, "prompt_exposures": exposures,
        "sample_decisions": dict(Counter(
            s["decision"] for r in text_steps for s in r["text_feedback"]["samples"]
        )),
        "ocr_s": _stats([r["text_feedback"]["ocr_seconds"] for r in text_steps]),
        "sampled_screenshot_s": _stats([r["text_feedback"]["sampled_screenshot_seconds"] for r in text_steps]),
        "extra_screenshot_s": _stats([r["text_feedback"]["extra_screenshot_seconds"] for r in text_steps]),
    }

    return {
        "run": run["dir"].name,
        "note": meta.get("note") or "",
        "code": {k: meta.get(k) for k in ("git_commit", "git_branch", "git_dirty", "started_at", "machine")
                 if meta.get(k) is not None},
        "setup": {"config": cfg.get("name"), "device": (cfg.get("device") or {}).get("kind"),
                  "perceiver": (cfg.get("perception") or {}).get("kind"),
                  "router": (cfg.get("router") or {}).get("kind"), "llm_model": result.get("llm_model") or None,
                  "step_mode": meta.get("step_mode")},
        "outcome": {k: result.get(k) for k in ("solved", "solved_by", "end_reason", "steps", "taps", "scenes_seen",
                                               "llm_calls", "llm_abstentions", "llm_errors", "llm_last_error")},
        "llm": llm_use(acted, result, cfg),
        "time": time_info,
        **({"text_feedback": text_summary} if text_steps else {}),
        "perception": {
            "frames": len(good_obs), "failed": len(failed_obs), "failures_by_cause": dict(failures),
            "failure_examples": failure_examples,
            "hotspots_per_frame": _stats(hotspots), "empty_frames": sum(1 for h in hotspots if h == 0),
            "hotspot_kinds": dict(kinds.most_common()), "frames_per_scene": dict(scenes.most_common()),
            "puzzles_seen": dict(puzzles), "id_stability": result.get("id_stability"),
            "model": model,
        },
        "decisions": {
            "skills": {k: dict(v) for k, v in sorted(per_skill.items(), key=lambda kv: -kv[1]["actions"])},
            "router": dict(router_reasons), "triggers": dict(triggers), "idle_screens": idle,
            "contradictions": contradictions, "supervisor": dict(supervisor),
        },
        "effect": {
            "actions": len(acted), "changed": sum(1 for r in acted if r.get("changed")),
            "changed_rate": round(sum(1 for r in acted if r.get("changed")) / len(acted), 2) if acted else None,
            "top_targets": [{"scene": s, "target": t, **dict(c)} for (s, t), c in top_targets],
            "loops": loops,
        },
        "progress": {"scene_changes": moves, "items_gained": items},
        "screens": screen_visits(acted),
        "rules": rules_fired(acted),
    }


def _model_telemetry(good_obs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Member 1's server telemetry: prediction reuse, inference path (cache / generic DINO / Qwen+DINO),
    fallback reasons, per-model time and box-filter counts. None for runs without it."""
    infos = [(o, o.get("inference") or {}) for o in good_obs]
    if not any(i for _, i in infos) and not any(o.get("prediction_reuse") for o in good_obs):
        return None
    by_path: dict[str, list[float]] = defaultdict(list)
    for o, i in infos:
        if i.get("path"):
            by_path[i["path"]].append(o.get("perception_seconds"))
    boxes_in = sum((i.get("box_filter") or {}).get("input_count", 0) for _, i in infos)
    boxes_out = sum((i.get("box_filter") or {}).get("output_count", 0) for _, i in infos)
    return {
        "reuse": dict(Counter((o.get("prediction_reuse") or {}).get("outcome") for o in good_obs
                              if o.get("prediction_reuse"))),
        "paths": dict(Counter(i["path"] for _, i in infos if i.get("path"))),
        "perception_s_by_path": {p: _stats(v) for p, v in by_path.items()},
        "fallbacks": dict(Counter(i["fallback_reason"] for _, i in infos if i.get("fallback_reason"))),
        "qwen_s": _stats([i.get("qwen_seconds") for _, i in infos if i.get("qwen_seconds")]),
        "dino_s": _stats([i.get("dino_seconds") for _, i in infos if i.get("dino_seconds")]),
        "generic_dino_s": _stats([i.get("generic_dino_seconds") for _, i in infos if i.get("generic_dino_seconds")]),
        "box_filter": {"in": boxes_in, "out": boxes_out} if boxes_in else None,
    }


def _router_kind(why: str) -> str:
    w = (why or "").lower()
    if "stuck" in w:
        return "stuck recovery"
    if w.startswith("llm vote") or w == "llm":
        return "llm"
    if "abstain" in w or "invalid" in w:
        return "llm abstained -> priority"
    if "only option" in w:
        return "only option"
    if "priority" in w or "rule" in w:
        return "priority/rules"
    return w[:40] or "?"


def timeline(run: dict[str, Any]) -> list[str]:
    """One line per step: when, where, which skill did what to which object, and what happened."""
    obs_files = {o.get("id"): o.get("frame") for o in run["observations"]}
    lines = []
    for r in run["steps"]:
        t = f"{r['t']:>6.0f}s " if isinstance(r.get("t"), (int, float)) else ""
        if "perception_error" in r:
            lines.append(f"{t}step {r.get('step')}: perception failed (attempt {r.get('attempt')}): "
                         f"{str(r['perception_error'])[:120]}")
            continue
        if "idle" in r:
            lines.append(f"{t}step {r.get('step')}: no skill can act ({r.get('error', '')[:80]})")
            continue
        if r.get("supervisor"):
            lines.append(f"{t}step {r.get('step')}: {r.get('skill')} wanted {r.get('action')} -> "
                         f"supervisor {r['supervisor']}")
            continue
        if "skill" not in r:
            if r.get("warning"):
                lines.append(f"{t}warning: {r['warning']}")
            continue
        fb = r.get("feedback") or {}
        if "changed" not in r:
            lines.append(f"{t}step {r.get('step')}: {r['skill']} {r.get('action')} -> ERROR {r.get('error', '')[:100]}")
            continue
        scene = fb.get("scene_before") or r.get("scene_before") or "?"
        effect = []
        if fb.get("scene_after") and fb.get("scene_after") != scene:
            effect.append(f"now in {fb['scene_after']}")
        if fb.get("gained_items"):
            effect.append(f"+{','.join(fb['gained_items'])}")
        if fb.get("lost_items"):
            effect.append(f"-{','.join(fb['lost_items'])}")
        if not effect:
            effect.append("changed" if r.get("changed") else "no change")
        extra = []
        if r.get("trigger") and r["trigger"] not in ("new_info", "start"):
            extra.append(r["trigger"])
        if r.get("tapped_before"):
            extra.append(f"tapped {r['tapped_before']}x before")
        frame = obs_files.get(r.get("obs_before"))
        lines.append(
            f"{t}step {r.get('step')}: [{scene}] {r['skill']}: {r.get('action_detail', {}).get('kind', 'act')} "
            f"{_target_name(r)} -> {' '.join(effect)}"
            + (f"  ({'; '.join(extra)})" if extra else "")
            + (f"  [{frame}]" if frame else "")
        )
    return lines


# ----------------------------------------------------------------------------------------- rendering


def _fmt_stats(s: dict[str, float] | None) -> str:
    return "-" if not s else f"mean {s['mean']} / median {s['median']} / max {s['max']} (n={s['n']}, total {s['total']})"


def render(summary: dict[str, Any], lines: list[str]) -> str:
    s, out = summary, []
    o, tm, pc, dc, ef, pg = (s["outcome"], s["time"], s["perception"], s["decisions"], s["effect"], s["progress"])
    out.append(f"# Run {s['run']}")
    if s["note"]:
        out.append(f"_Note: {s['note']}_")
    code = s["code"]
    if code:
        dirty = code.get("git_dirty")
        out.append(f"Code: {code.get('git_branch', '?')} @ {code.get('git_commit', '?')}"
                   + (f" (uncommitted changes in {len(dirty)} files)" if dirty else "")
                   + f" - {code.get('started_at', '')} - {code.get('machine', '')}")
    st = s["setup"]
    out.append("Setup: " + ", ".join(f"{k}={v}" for k, v in st.items() if v not in (None, "")))

    if s.get("replay"):
        out.append(f"Decision viewer: [{s['replay']}]({s['replay']}), open it inside this folder (red box: what was "
                   "tapped; green dashed box: what exploration proposes now)")
    out.append("\n## Outcome")
    out.append(f"- solved: **{o.get('solved')}** {('(' + o['solved_by'] + ')') if o.get('solved_by') else ''}"
               f" - end: `{o.get('end_reason')}`")
    out.append(f"- steps {o.get('steps')}, taps {o.get('taps')}, scenes seen {o.get('scenes_seen')}, "
               f"LLM calls {o.get('llm_calls')} (abstained {o.get('llm_abstentions')})")
    lm = s.get("llm")
    if lm:
        out.append(f"- LLM: {lm['calls']} calls, {lm['errors'] or 0} failed"
                   + (f" (last: `{lm['last_error']}`)" if lm.get("last_error") else "")
                   + f"; of {lm['choices']} skill choices: {lm['decisions_by_llm']} by the LLM {lm['picked'] or ''}, "
                   f"{lm['abstained']} abstained, {lm['one_option']} had one option, "
                   f"{lm['stuck_recovery']} stuck recovery"
                   + (f"; llm_direct actions {lm['llm_direct_actions']}" if lm["llm_direct_actions"] else ""))
    out.append(f"- actions that changed the screen: {ef['changed']}/{ef['actions']}"
               + (f" ({ef['changed_rate']:.0%})" if ef["changed_rate"] is not None else ""))

    out.append("\n## Where the time went (seconds)")
    out.append(f"- wall {tm.get('wall_s')} s, {tm.get('per_step_s')} s per step")
    if tm.get("fast_checks"):
        out.append(f"- fast no-change checks: {tm['fast_checks']}, perception skipped {tm['perception_skipped']} times")
    for key, name in (("perception_s", "perception per frame (upload + model)"), ("server_model_s", "  model on server"),
                      ("screenshot_s", "screenshot (adb)"), ("decide_s", "decide (router + LLM + skill)"),
                      ("act_s", "act (adb taps)"), ("failed_perception_s", "failed perception attempts")):
        if tm.get(key):
            out.append(f"- {name}: {_fmt_stats(tm[key])}")

    out.append("\n## Perception")
    out.append(f"- frames {pc['frames']}, failed {pc['failed']}, empty (no hotspot) {pc['empty_frames']}")
    for cause, n in pc["failures_by_cause"].items():
        out.append(f"  - {n} x {cause}: `{pc['failure_examples'].get(cause, '')}`")
    out.append(f"- hotspots per frame: {_fmt_stats(pc['hotspots_per_frame'])}")
    out.append(f"- hotspot kinds: {pc['hotspot_kinds']}")
    out.append(f"- frames per scene: {pc['frames_per_scene']}")
    if pc["puzzles_seen"]:
        out.append(f"- puzzles seen (frames): {pc['puzzles_seen']}")
    if pc.get("id_stability"):
        out.append(f"- id stability: {pc['id_stability']}")
    m = pc.get("model")
    if m:
        out.append("- model server (Member 1 telemetry):")
        if m["reuse"]:
            out.append(f"  - prediction reuse: {m['reuse']}")
        if m["paths"]:
            out.append(f"  - inference path: {m['paths']}")
        for path, st in m["perception_s_by_path"].items():
            out.append(f"  - perception per frame on {path}: {_fmt_stats(st)}")
        if m["fallbacks"]:
            out.append(f"  - hybrid fell back to Qwen+DINO because: {m['fallbacks']}")
        for key, name in (("qwen_s", "Qwen"), ("dino_s", "DINO"), ("generic_dino_s", "generic DINO")):
            if m.get(key):
                out.append(f"  - {name} time: {_fmt_stats(m[key])}")
        if m.get("box_filter"):
            out.append(f"  - box filter kept {m['box_filter']['out']} of {m['box_filter']['in']} boxes")

    if text := s.get("text_feedback"):
        out.append("\n## Game message OCR\n")
        out.append(f"{len(text['events'])} events across {text['actions']} action windows.")
        out.append(f"OCR time per action (seconds) {_fmt_stats(text['ocr_s'])}.")
        out.append(f"Additional screenshot time (seconds) {_fmt_stats(text['extra_screenshot_s'])}.")
        out.append(f"Sample decisions {text['sample_decisions']}.")
        for event in text["events"]:
            out.extend(["", "    " + json.dumps(event)])

    out.append("\n## Decisions")
    out.append("| skill | actions | changed | item | done | failed | exec errors |")
    out.append("|---|---|---|---|---|---|---|")
    for name, c in dc["skills"].items():
        out.append(f"| {name} | {c.get('actions', 0)} | {c.get('changed', 0)} | {c.get('gained_item', 0)} | "
                   f"{c.get('done', 0)} | {c.get('failed', 0)} | {c.get('exec_errors', 0)} |")
    out.append(f"- router decided by: {dc['router']}")
    out.append(f"- triggers: {dc['triggers']}; idle screens {dc['idle_screens']}; "
               f"contradictions {dc['contradictions']}")
    if dc["supervisor"]:
        out.append(f"- supervisor (step mode): {dc['supervisor']}")

    if s.get("screens"):
        out.append("\n## Screens (each visit, in order)")
        out.append("| # | screen | steps | actions | seconds | changed | items | sweep taps | stuck | skills | ended |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for i, v in enumerate(s["screens"], 1):
            skills = ", ".join(f"{k} {n}" for k, n in v["skills"].items())
            out.append(f"| {i} | {short_scene(v['scene'])} ({v.get('obs') or '-'}) | {v['first_step']}-{v.get('last_step')} "
                       f"| {v['actions']} | {v['seconds']} | {v['changed']} | {', '.join(v['items']) or '-'} "
                       f"| {v['sweep_taps']} | {v['stuck']} | {skills} | {v['ended']} |")
    rl = s.get("rules")
    if rl:
        ls, el, sw, sk = rl["leave_screen"], rl["explore_leave_rule"], rl["sweep"], rl["stuck"]
        out.append("\n## Rules for the 16 Dec problems")
        out.append(f"- leave_screen (24 actions without progress): {ls['actions']} actions, left the screen "
                   f"{ls['left']} times, back key {ls['back_key']} times")
        out.append(f"- explore's leave rule: {el['actions']} actions, left {el['left']} times")
        out.append(f"- sweep: {sw['taps']} taps on {sw['screens']} screens, {sw['changed']} changed the screen, "
                   f"{sw['items']} items")
        out.append(f"- STUCK: {sk['events']} times, recovery ran {sk['recovery_skills'] or '-'}")

    out.append("\n## Effect of actions")
    out.append("| scene | target | taps | changed |")
    out.append("|---|---|---|---|")
    for t in ef["top_targets"]:
        out.append(f"| {t['scene']} | {t['target']} | {t['taps']} | {t.get('changed', 0)} |")
    if ef["loops"]:
        out.append(f"- **loops** (tapped >= {LOOP_TAPS}x, never changed anything): "
                   + "; ".join(f"{x['target']} in {x['scene']} ({x['taps']}x)" for x in ef["loops"]))

    out.append("\n## Progress")
    out.append("- scene changes: " + ("; ".join(f"step {m['step']}: {m['from']} -> {m['to']} via {m['via']}"
                                                 for m in pg["scene_changes"]) or "none"))
    out.append("- items gained: " + ("; ".join(f"step {i['step']}: {i['item']} via {i['via']}"
                                                for i in pg["items_gained"]) or "none"))

    out.append("\n## Timeline")
    out.append("```")
    out.extend(lines)
    out.append("```")
    return "\n".join(out) + "\n"


def compare(summaries: list[dict[str, Any]]) -> str:
    head = ("| run | note | solved | end | steps | s/step | perception s | reused | changed | failed frames | "
            "loops | scenes | items |")
    rows = [head, "|" + "---|" * 13]
    for s in summaries:
        o, tm, pc, ef, pg = s["outcome"], s["time"], s["perception"], s["effect"], s["progress"]
        perc = tm["perception_s"]["mean"] if tm.get("perception_s") else "-"
        model = pc.get("model") or {}
        reused = (model.get("reuse") or {}).get("hit", 0) if model else "-"
        rows.append(
            f"| {s['run']} | {s['note'][:30]} | {o.get('solved')} | {str(o.get('end_reason'))[:30]} | {o.get('steps')} | "
            f"{tm.get('per_step_s')} | {perc} | {reused} | {ef['changed']}/{ef['actions']} | {pc['failed']} | "
            f"{len(ef['loops'])} | {len(pc['frames_per_scene'])} | {len(pg['items_gained'])} |")
    return "\n".join(rows) + "\n"


def report(run_dir: str | Path, write: bool = True) -> tuple[dict[str, Any], str]:
    run = load_run(run_dir)
    summary = summarize_run(run)
    if (run["dir"] / "replay.html").is_file():
        summary["replay"] = "replay.html"
    text = render(summary, timeline(run))
    if write:
        (run["dir"] / "report.md").write_text(text, encoding="utf-8")
        (run["dir"] / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary, text


def main(argv: list[str] | None = None) -> int:
    paths = argv if argv is not None else sys.argv[1:]
    if not paths:
        print(__doc__)
        return 2
    summaries = []
    for p in paths:
        try:
            summary, text = report(p)
        except FileNotFoundError as e:
            print(f"skipped: {e}", file=sys.stderr)
            continue
        summaries.append(summary)
        print(text)
    if len(summaries) > 1:
        print("# Comparison\n")
        print(compare(summaries))
    return 0 if summaries else 1


if __name__ == "__main__":
    sys.exit(main())
