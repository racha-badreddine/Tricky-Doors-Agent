"""Score benchmark observations and export restorable CPU-generated results."""

from __future__ import annotations

import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from math import ceil
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from evaluate_perception import _center_counts, _center_summary, _match, _summary, _truth
from evaluate_world01_colab import IOU, LABELS, read_json
from PIL import Image, ImageDraw
from world01_experiment_protocol import fingerprint
from world01_live_benchmark import SCHEMA, SCOPES, _safe_path, block_path, blocks, frame_bytes, progress, workload

_HUD_ROLES = {"menu", "hint", "back", "currency_hud", "currency_plus", "inventory_strip"}
_INACTIVE = {"back_inactive": "back", "shop_inactive": "currency_plus"}


def latency(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"count": len(values), "mean": mean(values), "p50": median(values),
            "p95": sorted(values)[ceil(0.95 * len(values)) - 1], "min": min(values), "max": max(values)}


def summarize(rows: list[dict]) -> dict:
    calls, paths, cache, fallback, failures, rejection, hud_roles = (Counter() for _ in range(7))
    generic_then_full = 0
    successes = [row for row in rows if row["observation"] is not None]
    for row in rows:
        calls.update(row["model_calls"])
        cache_record = row["cache"] or {}
        cache[f'{cache_record.get("outcome", "unavailable")}/{cache_record.get("reason", "no_lookup")}'] += 1
        infer = row["inference"] or {}
        paths[infer.get("path", "unavailable")] += 1
        if reason := infer.get("fallback_reason"):
            fallback[reason] += 1
            generic_then_full += bool(row["model_calls"].get("generic_dino"))
        if error := row["error"]:
            failures[f'{error["type"]}: {error["message"]}'] += 1
        hud_roles.update(detection["label"] for detection in row["hud"]["detections"])
        for key in ("hud_filter", "generic_hud_filter", "cache_hud_filter", "hud_history"):
            audit = infer.get(key, {})
            if not audit.get("reused"):
                rejection.update(f'{key}/{item["reason"]}' for item in audit.get("rejections", ()))
    times = [row["profile"]["total_seconds"] for row in rows]
    count = len(rows)
    hybrid_attempts = calls.get("generic_dino", 0)
    return {
        "observations": count, "successes": len(successes), "failure_reasons": dict(failures),
        "latency_seconds": latency(times),
        "successful_latency_seconds": latency([row["profile"]["total_seconds"] for row in successes]),
        "model_calls": dict(calls), "paths": dict(paths), "cache": dict(cache), "fallback_reasons": dict(fallback),
        "rates": {key: value / count if count else None for key, value in {
            "cache_hit": paths["cache_hit"], "generic_selected": paths["generic_dino"],
            "generic_attempted": hybrid_attempts, "full_selected": paths["qwen_dino"],
            "full_fallback": fallback.total(), "failed": count - len(successes),
        }.items()},
        "fallback_given_generic_attempt": generic_then_full / hybrid_attempts if hybrid_attempts else None,
        "model_seconds": {
            key: {"total": sum(values), "per_frame": latency(values)}
            for key in ("qwen_seconds", "dino_seconds", "generic_dino_seconds")
            if (values := [(row["inference"] or {}).get(key, 0.0) for row in rows])
        },
        "cache_check_seconds": latency([row["cache"]["check_seconds"] for row in rows if row["cache"]]),
        "gpu_peaks_bytes": {key: max((row["profile"][key] for row in rows if row["profile"][key] is not None), default=None)
                            for key in ("peak_allocated_bytes", "peak_reserved_bytes")},
        "hud_roles": dict(hud_roles), "hud_spatial_rejections": dict(rejection),
    }


def _world(row: dict) -> list[dict]:
    return [dict(hotspot, label=hotspot["label"] or "unknown")
            for hotspot in (row["observation"] or {}).get("hotspots", ()) if hotspot["kind"] != "ui"]


def quality(root: Path, originals: list[dict]) -> dict:
    centers = {scope: Counter() for scope in ("all_reviewed", "complete_world", "partial_world")}
    geometry = {scope: Counter() for scope in centers}
    ui_counts = Counter()
    slots = Counter()
    for row in originals:
        gold = read_json(root / LABELS / Path(row["input"]["image"]).with_suffix(".json"))
        if gold["coverage"]["objects"] in {"complete", "partial"}:
            expected, predicted = _truth(gold, "world"), _world(row)
            counts, _ = _match(predicted, expected, IOU, semantic=False)
            tap = _center_counts(predicted, expected)
            tap["screens"] = 1
            for scope in ("all_reviewed", gold["coverage"]["objects"] + "_world"):
                centers[scope].update(tap)
                geometry[scope].update(counts)
        if gold["coverage"]["ui_elements"] in {"complete", "partial"}:
            expected = [obj for obj in _truth(gold, "ui") if obj["id"] in _HUD_ROLES]
            detected = [dict(obj, label=_INACTIVE.get(obj["label"], obj["label"]))
                        for obj in row["hud"]["detections"] if _INACTIVE.get(obj["label"], obj["label"]) in _HUD_ROLES]
            counts, _ = _match(detected, expected, IOU, semantic=True)
            ui_counts.update(counts)
            ui_counts["screens"] += 1
        if gold["coverage"]["inventory_detections"] in {"complete", "partial"}:
            counts, _ = _match(row["hud"]["inventory_slots"], _truth(gold, "inventory"), IOU, semantic=False)
            slots.update(counts)
            slots["screens"] += 1
    return {
        "world": {scope: {"screens": centers[scope]["screens"], **_center_summary(centers[scope]),
                          "geometry": _summary(geometry[scope])} for scope in centers},
        "reviewed_phone_hud": {"screens": ui_counts["screens"], **_summary(ui_counts)},
        "reviewed_inventory_geometry": {"screens": slots["screens"], **_summary(slots)},
    }


def identity(blocks_for_mode: list[dict]) -> dict:
    pairs = []
    for block in blocks_for_mode:
        rows = block["frames"]
        for current in rows:
            entry = current["input"]
            step = entry["step"]
            reference = entry.get("reference_step", step - 1)
            if reference < 0:
                continue
            previous = rows[reference]
            expected_same = entry["annotated_scene"] == previous["input"]["annotated_scene"]
            prior_obs, current_obs = previous["observation"], current["observation"]
            info = {"scenario": block["scenario"], "step": step, "reference_step": reference,
                    "kind": entry["kind"], "expected_same_scene": expected_same,
                    "comparable": prior_obs is not None and current_obs is not None}
            if info["comparable"]:
                prior_world, current_world = _world(previous), _world(current)
                same_scene = prior_obs["scene_id"] == current_obs["scene_id"]
                _, matched = _match(current_world, prior_world, IOU, semantic=False)
                matches = matched["matches"] if expected_same else ()
                info.update(same_scene=same_scene, prior_world=len(prior_world), current_world=len(current_world),
                            matched_boxes=len(matches), same_ids=sum(
                                same_scene and m["prediction"]["id"] == m["truth"]["id"] for m in matches
                            ), same_labels=sum(m["prediction"]["label"] == m["truth"]["label"] for m in matches),
                            identical_boxes=sum(m["prediction"]["bbox"] == m["truth"]["bbox"] for m in matches),
                            inventory_ids_equal=[i["id"] for i in prior_obs["inventory"]] == [
                                i["id"] for i in current_obs["inventory"]
                            ])
            pairs.append(info)
    groups = {}
    for kind in ("exact_repeat", "synthetic_near", "revisit", "fixture"):
        selected = [row for row in pairs if row["kind"] == kind]
        comparable = [row for row in selected if row["comparable"]]
        same = [row for row in comparable if row["expected_same_scene"]]
        different = [row for row in comparable if not row["expected_same_scene"]]
        groups[kind] = {
            "attempted_pairs": len(selected), "comparable_pairs": len(comparable),
            "same_scene": {"expected": len(same), "observed": sum(row["same_scene"] for row in same)},
            "transition": {"expected": len(different), "observed": sum(not row["same_scene"] for row in different)},
            **{key: sum(row[key] for row in same)
               for key in ("prior_world", "current_world", "matched_boxes", "same_ids", "same_labels", "identical_boxes")},
            "inventory_id_matches": sum(row["inventory_ids_equal"] for row in same),
        }
    return {"summary": groups, "pairs": pairs}


def paired_compact(done: dict, modes: dict) -> dict:
    def attempts(mode: str) -> dict:
        return {(scenario, row["input"]["step"]): row
                for (key, scenario), block in done.items() if key == mode for row in block["frames"]}

    baseline = attempts("B0")
    paired = {}
    for mode in modes:
        if mode == "B0":
            continue
        comparison = attempts(mode)
        shared = [(row, comparison[key]) for key, row in baseline.items() if key in comparison]
        if any(first["input_sha256"] != second["input_sha256"] for first, second in shared):
            raise ValueError("Compact replay pairs have different input pixels.")
        successful = [(first["profile"]["total_seconds"], second["profile"]["total_seconds"])
                      for first, second in shared if first["observation"] is not None and second["observation"] is not None]
        paired[mode] = {
            "paired_attempts": len(shared), "paired_successes": len(successful),
            "baseline_seconds": latency([first for first, _ in successful]),
            "comparison_seconds": latency([second for _, second in successful]),
            "difference_seconds": latency([second - first for first, second in successful]),
        }
    return paired


def report(root: Path, results: Path, manifest: dict) -> dict:
    comparison = {"geometry_iou": IOU, "median_target_seconds": manifest["median_target_seconds"],
                  "primary_workload": "Stage B compact paired fixture replay",
                  "progress": progress(results, manifest), "splits": {}, "warmup_sessions": []}
    for path in sorted((results / "sessions").glob("*.json")):
        session = read_json(path)
        comparison["warmup_sessions"].append({
            "session": session["session"], "ready": session["ready"],
            "profiles": [{key: row[key] for key in ("phase", "image", "profile", "error", "model_calls")}
                         for row in session["profiles"]],
        })
    for scope in manifest["replay"]:
        done = blocks(results, manifest, scope)
        comparison["splits"][scope] = summaries = {}
        required = manifest["stage_configurations"][scope]
        available = dict.fromkeys(mode for mode, _ in workload(scope, manifest, selection="all"))
        for mode in available:
            selected = [block for (key, _), block in done.items() if key == mode]
            if mode not in required and not selected:
                continue
            rows = [row for block in selected for row in block["frames"]]
            original = [row for row in rows if row["input"]["kind"] == "fixture"]
            primary = [row for row in rows if row["input"]["kind"] != "synthetic_near"]
            primary_metrics = summarize(primary)
            successful = primary_metrics["successful_latency_seconds"]
            complete = len(selected) == len(manifest["replay"][scope])
            target = "not_applicable"
            if scope == "compact":
                if not complete:
                    target = "pending"
                elif successful is None:
                    target = "no_successful_observation"
                else:
                    target = "met" if successful["p50"] <= manifest["median_target_seconds"] else "not_met"
            summaries[mode] = {
                "complete": complete, "optional_ablation": mode not in required,
                "target": target, "primary_replay": primary_metrics,
                "all_inputs": summarize(rows), "original_fixtures": summarize(original),
                "synthetic_near": summarize([row for row in rows if row["input"]["kind"] == "synthetic_near"]),
                "quality_on_original_fixtures": quality(root, original), "identity": identity(selected),
            }
        if scope == "compact":
            comparison["compact_paired_vs_b0"] = paired_compact(done, summaries)
    return comparison


def markdown(comparison: dict) -> str:
    def fmt(value):
        return f"{value:.2f}" if value is not None else "-"

    lines = ["# World 01 ModelPerceiver T4 benchmark", "", comparison["primary_workload"] + ".",
             "The latency target uses successful compact observations. The report gives all-attempt latency and failures.",
             ""]
    if comparison["warmup_sessions"]:
        lines.extend(["## Cold start and warm-up", "", "| CUDA session | Phase | Seconds | Outcome |", "|---|---|---:|---|"])
        for session in comparison["warmup_sessions"]:
            for profile in session["profiles"]:
                values = [session["session"], profile["phase"], fmt(profile["profile"]["total_seconds"]),
                          profile["error"]["type"] if profile["error"] else "success"]
                lines.append("| " + " | ".join(values) + " |")
        lines.append("")
    titles = {"development": "Stage A · Development smoke and cache controls",
              "compact": "Stage B · Compact paired fixture replay",
              "retrospective": "Stage C · Retrospective detection quality"}
    for scope, modes in comparison["splits"].items():
        lines.extend([f"## {titles[scope]}", "", "Rows marked optional are Stage D ablations on this workload.", "",
                      "| Mode | Complete | Success / attempts | Mean s | p50 s | p95 s | Min s | Max s | "
                      "All p50 s | Qwen calls | DINO forwards | Cache hit % | Generic % | Fallback % | "
                      "Peak alloc GiB | Peak reserved GiB | Target |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
        for mode, row in modes.items():
            primary = row["primary_replay"]
            successful = primary["successful_latency_seconds"] or {}
            count = primary["model_calls"]
            rates = primary["rates"]
            peaks = primary["gpu_peaks_bytes"]
            name = f"{mode} (optional)" if row["optional_ablation"] else mode
            data = [name, "yes" if row["complete"] else "no", f'{primary["successes"]}/{primary["observations"]}',
                    *(fmt(successful.get(key)) for key in ("mean", "p50", "p95", "min", "max")),
                    fmt((primary["latency_seconds"] or {}).get("p50")), str(count.get("qwen", 0)),
                    str(count.get("dino_forwards", 0)), *(fmt(100 * rates[key] if rates[key] is not None else None)
                    for key in ("cache_hit", "generic_selected", "full_fallback")),
                    *(fmt(value / 2**30 if value is not None else None) for value in peaks.values()), row["target"]]
            lines.append("| " + " | ".join(data) + " |")
        if scope == "compact":
            lines.extend([
                "", "Paired latency uses only identical scenario steps that succeeded in both modes.", "",
                "| Mode vs B0 | Paired successes / attempts | B0 p50 s | Mode p50 s | Median paired difference s |",
                "|---|---:|---:|---:|---:|",
            ])
            for mode, row in comparison["compact_paired_vs_b0"].items():
                values = [mode, f'{row["paired_successes"]}/{row["paired_attempts"]}',
                          *(fmt((row[key] or {}).get("p50")) for key in (
                              "baseline_seconds", "comparison_seconds", "difference_seconds",
                          ))]
                lines.append("| " + " | ".join(values) + " |")
        lines.extend([
            "",
            "World scoring uses one original observation per fixture. Failed calls contribute empty world predictions.",
            "",
            "| Mode | World annotations | Screens | Candidates | Coverage % | Precision % | Recall % | Tap hit % |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for mode, row in modes.items():
            for group, q in row["quality_on_original_fixtures"]["world"].items():
                percentages = [fmt(100 * value if value is not None else None) for value in (
                    q["object_coverage"], q["geometry"]["precision"], q["geometry"]["recall"], q["tap_hit_rate"],
                )]
                data = [mode, group, str(q["screens"]), str(q["prediction_count"]), *percentages]
                lines.append("| " + " | ".join(data) + " |")
        lines.extend(["", "| Mode | Qwen total s | DINO total s | Generic DINO s | Reviewed HUD precision % | "
                      "HUD recall % | Spatial rejections | Exact repeat scene IDs | Exact repeat hotspot IDs |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for mode, row in modes.items():
            primary = row["primary_replay"]
            models = primary["model_seconds"]
            hud = row["quality_on_original_fixtures"]["reviewed_phone_hud"]
            repeat = row["identity"]["summary"]["exact_repeat"]
            data = [mode, *(fmt(models.get(key, {}).get("total"))
                            for key in ("qwen_seconds", "dino_seconds", "generic_dino_seconds")),
                    *(fmt(100 * hud[key] if hud[key] is not None else None) for key in ("precision", "recall")),
                    str(sum(primary["hud_spatial_rejections"].values())),
                    f'{repeat["same_scene"]["observed"]}/{repeat["same_scene"]["expected"]}',
                    f'{repeat["same_ids"]}/{repeat["matched_boxes"]}']
            lines.append("| " + " | ".join(data) + " |")
        lines.append("")
    return "\n".join(lines)


def _overlay(raw: bytes, row: dict) -> bytes:
    if sha256(raw).hexdigest() != row["input_sha256"]:
        raise ValueError("Replay pixels changed since the recorded observation.")
    with Image.open(BytesIO(raw)) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    for hotspot in (row["observation"] or {}).get("hotspots", ()):
        x1, y1, x2, y2 = hotspot["bbox"]
        color = "#63f5ff" if hotspot["kind"] == "ui" else "#ffc13b"
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=3)
        draw.text((x1 + 2, max(0, y1 - 13)), hotspot["label"] or hotspot["kind"], fill=color, stroke_width=1)
    for slot in (row["observation"] or {}).get("inventory", ()):
        x, y = slot["xy"]
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline="#76ff62", width=3)
    image.thumbnail((800, 450))
    stream = BytesIO()
    image.save(stream, format="JPEG", quality=82)
    return stream.getvalue()


def export(
    root: Path, results: Path, manifest: dict, archive: Path, *, final: bool = False, checkpoint_only: bool = False,
) -> dict:
    comparison = report(root, results, manifest)
    if final and (checkpoint_only or not all(
        row["complete"] for modes in comparison["splits"].values() for row in modes.values() if not row["optional_ablation"]
    )):
        raise ValueError("Finish required Stages A–C before exporting a final benchmark.")
    if archive.exists():
        raise FileExistsError("Choose a new export ZIP filename.")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=archive.parent) as temporary:
        staged = Path(temporary) / "benchmark.zip"
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as out:
            out.write(results / "manifest.json", "manifest.json")
            if not checkpoint_only:
                out.writestr("comparison.json", json.dumps(comparison, ensure_ascii=False, indent=2))
                out.writestr("comparison.md", markdown(comparison))
            out.writestr("export.json", json.dumps({
                "final": final, "checkpoint_only": checkpoint_only, "progress": comparison["progress"],
            }, indent=2))
            for path in sorted((results / "sessions").glob("*.json")):
                out.write(path, f"sessions/{path.name}")
            journal = []
            for scope in manifest["replay"]:
                for (mode, scenario), block in blocks(results, manifest, scope).items():
                    path = block_path(results, scope, mode, scenario)
                    out.write(path, path.relative_to(results).as_posix())
                    if checkpoint_only:
                        continue
                    identifier = f"{scope}/{mode}/{scenario}"
                    for row in block["frames"]:
                        entry = row["input"]
                        journal.append(json.dumps({"block": identifier, "session": block["session"], "input": entry,
                                                   "error": row["error"], "profile": row["profile"],
                                                   "model_calls": row["model_calls"], "cache": row["cache"],
                                                   "inference": row["inference"]}))
                        if entry["kind"] == "fixture":
                            out.writestr(f'visualizations/{identifier}/{entry["step"]:02d}.jpg',
                                         _overlay(frame_bytes(root, entry), row))
            if not checkpoint_only:
                out.writestr("logs/observations.jsonl", "\n".join(journal) + ("\n" if journal else ""))
        staged.rename(archive)
    return comparison


def restore(archive: Path, results: Path) -> None:
    """Restore resumable state from a partial/final ZIP, leaving generated reports in the ZIP."""
    if results.exists():
        raise FileExistsError("Restore to a new output directory.")
    results.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as saved, TemporaryDirectory(dir=results.parent) as temporary:
        names = saved.namelist()
        if len(set(names)) != len(names) or any(not _safe_path(name) for name in names):
            raise ValueError("Unsafe or duplicate ZIP paths.")
        manifest = json.loads(saved.read("manifest.json"))
        if manifest.get("schema") != SCHEMA:
            raise ValueError("Checkpoint requires the same benchmark schema. Use the matching staged input bundle.")
        if set(manifest["replay"]) != set(SCOPES) or any(
            not name.replace("_", "").isalnum()
            for name in [*manifest["configurations"],
                         *(mode for configs in manifest["stage_configurations"].values() for mode in configs),
                         *(scenario for scope in manifest["replay"].values() for scenario in scope)]
        ):
            raise ValueError("Invalid benchmark checkpoint names.")
        stage = Path(temporary) / "restore"
        expected = {block_path(stage, scope, mode, scenario).relative_to(stage).as_posix()
                    for scope in manifest["replay"] for mode, scenario in workload(scope, manifest, selection="all")}
        checkpoints = {name for name in names if name.startswith("blocks/")}
        if not checkpoints <= expected:
            raise ValueError("Checkpoint contains blocks outside the replay plan.")
        sessions = {
            name for name in names if name.startswith("sessions/") and name.count("/") == 1 and name.endswith(".json")
        }
        for name in sorted({"manifest.json", *checkpoints, *sessions}):
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = saved.read(name)
            if name in sessions and json.loads(payload)["manifest_sha256"] != fingerprint(manifest):
                raise ValueError(f"Session belongs to a different benchmark: {name}")
            path.write_bytes(payload)
        progress(stage, manifest)
        if read_json(stage / "manifest.json") != manifest:
            raise ValueError("Invalid restored manifest.")
        stage.rename(results)
