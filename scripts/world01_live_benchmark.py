"""Run checkpointed World 01 benchmarks through the production ModelPerceiver."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Literal
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from evaluate_world01_colab import LABELS, SCREENSHOTS, read_json, split, write_json
from PIL import Image
from world01_experiment_protocol import dataset_lock, fingerprint

from tricky_doors.core.config import load_config
from tricky_doors.perception.experiments import FrameProfiler
from tricky_doors.perception.model_observe import ModelPerceiver
from tricky_doors.perception.small_objects import tile_regions

ROOT = Path(__file__).resolve().parents[1]
PLAN = Path("configs/world01_live_benchmark.json")
STAMP = Path("world01-live-input.json")
RUNTIME_CONFIG = Path("configs/model_perception.yaml")
SCHEMA = 2
SCOPES = ("development", "compact", "retrospective")
STAGES = {
    "A_smoke": ("development", "core"),
    "B_paired_replay": ("compact", "core"),
    "C_retrospective_quality": ("retrospective", "core"),
    "D_compact_ablation": ("compact", "optional"),
    "D_retrospective_ablation": ("retrospective", "optional"),
}
BENCHMARK_FILES = ("scripts/world01_live_benchmark.py", "scripts/world01_live_benchmark_report.py", PLAN.as_posix())
PINNED_PATHS = (
    "README.md", "pyproject.toml", "configs/default.yaml", RUNTIME_CONFIG.as_posix(), "src",
    SCREENSHOTS.as_posix(), LABELS.as_posix(), "scripts/evaluate_world01_colab.py", "scripts/evaluate_perception.py",
    "scripts/world01_experiment_protocol.py", "scripts/audit_perception.py", "scripts/run_world01_experiments.py",
)


def _safe_path(name: str) -> bool:
    return bool(name) and "\\" not in name and ":" not in name and not name.startswith("/") and all(
        part not in {"", ".", ".."} for part in name.split("/")
    )


def pack(root: Path, archive: Path) -> dict:
    """Bundle the exact committed runtime and the current benchmark harness."""
    plan = read_json(root / PLAN)
    commit = plan["runtime_commit"]
    payload = subprocess.check_output(
        ["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "archive", "--format=zip", commit, "--", *PINNED_PATHS],
        cwd=root,
    )
    entries = {}
    with ZipFile(BytesIO(payload)) as pinned:
        entries.update((name, pinned.read(name)) for name in pinned.namelist() if not name.endswith("/"))
    entries.update((name, (root / name).read_bytes().replace(b"\r\n", b"\n")) for name in BENCHMARK_FILES)
    stamp = {"schema": SCHEMA, "runtime_commit": commit, "sha256": {
        name: sha256(raw).hexdigest() for name, raw in sorted(entries.items())
    }}
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "x") as bundle:
        for name, raw in sorted(entries.items()):
            bundle.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)
        bundle.writestr(ZipInfo(STAMP.as_posix()), json.dumps(stamp, indent=2), compress_type=ZIP_DEFLATED)
    return stamp


def verify_source(root: Path) -> dict:
    stamp = read_json(root / STAMP)
    if stamp["schema"] != SCHEMA or stamp["runtime_commit"] != read_json(root / PLAN)["runtime_commit"]:
        raise ValueError("Benchmark bundle names a different schema or runtime commit.")
    for name, digest in stamp["sha256"].items():
        if not _safe_path(name) or sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed benchmark bundle file: {name}")
    return stamp


def replay_plan(root: Path) -> dict:
    spec = read_json(root / PLAN)
    development, retrospective = split(root)
    built = {}
    for scope in SCOPES:
        expected = development if scope == "development" else retrospective
        built[scope] = groups = {}
        originals = []
        for scenario, entries in spec[scope].items():
            rows = groups[scenario] = []
            prior = {}
            for step, entry in enumerate(entries):
                key, kind = (entry, "fixture") if isinstance(entry, str) else (entry["image"], entry["kind"])
                if key not in expected:
                    raise ValueError(f"Frame outside the {scope} split: {key}")
                if (scope == "retrospective" and kind != "fixture") or (scope == "compact" and kind == "synthetic_near"):
                    raise ValueError(f"{kind} is not part of the {scope} workload.")
                gold = read_json(root / LABELS / Path(key).with_suffix(".json"))
                row = {"step": step, "image": key, "kind": kind, "annotated_scene": gold["scene_id"],
                       "annotated_view": gold["view_type"], "annotated_inventory": gold["inventory"]}
                if kind == "fixture":
                    originals.append(key)
                    prior[key] = step
                elif kind in {"exact_repeat", "synthetic_near", "revisit"} and key in prior:
                    row["reference_step"] = prior[key]
                    adjacent = bool(rows and rows[-1]["image"] == key and rows[-1]["kind"] != "synthetic_near")
                    if adjacent == (kind == "revisit") or (kind == "synthetic_near" and gold["view_type"] != "room"):
                        raise ValueError(f"Invalid {kind} placement: {scenario} step {step}")
                else:
                    raise ValueError(f"Invalid replay entry: {entry}")
                rows.append(row)
        if scope == "compact" and (not originals or len(set(originals)) != len(originals)):
            raise ValueError("Expected unique original fixtures in the compact replay.")
        if scope != "compact" and sorted(originals) != expected:
            raise ValueError(f"Expected every {scope} screenshot exactly once.")
    return built


def model_options(root: Path, configuration: list) -> dict:
    inference, reuse, boxes, hud = configuration
    base = load_config(root / RUNTIME_CONFIG).perception.options
    return {**base, "device": "cuda", "inference_mode": inference, "prediction_reuse": reuse,
            "box_filter": {**base["box_filter"], "enabled": boxes}, "hud_filter": {**base["hud_filter"], "enabled": hud}}


def workload(
    scope: str, manifest: dict, *, selection: Literal["core", "optional", "all"] = "core",
) -> list[tuple[str, str]]:
    core = manifest["stage_configurations"][scope]
    remaining = [mode for mode in manifest["configurations"] if mode not in core] if scope != "development" else []
    configs = {"core": core, "optional": remaining, "all": [*core, *remaining]}[selection]
    return [(mode, scenario) for scenario in manifest["replay"][scope] for mode in configs]


def invocation_budget(manifest: dict) -> dict:
    report = {}
    full_dino_ceiling = 2 + 4 + 8 + 2 * len(tile_regions((0, 0, 1600, 720)))
    for stage, (scope, selection) in STAGES.items():
        scenarios = manifest["replay"][scope]
        configurations = {}
        for mode, scenario in workload(scope, manifest, selection=selection):
            counts = configurations.setdefault(mode, Counter())
            rows = scenarios[scenario]
            settings = manifest["configurations"][mode]
            counts.update(observations=len(rows), exact_opportunities=sum(
                row["kind"] == "exact_repeat" for row in rows if settings["prediction_reuse"] != "off"
            ), near_opportunities=sum(
                row["kind"] == "synthetic_near" for row in rows if settings["prediction_reuse"] == "near"
            ), generic_attempt_ceiling=len(rows) - 1 if settings["inference_mode"] == "hybrid" else 0)
        report[stage] = {}
        for mode, counts in configurations.items():
            frames = counts["observations"]
            cache_opportunities = counts["exact_opportunities"] + counts["near_opportunities"]
            report[stage][mode] = {
                **dict(counts), "qwen_analysis_ceiling": frames, "qwen_generation_ceiling": 2 * frames,
                "qwen_analyses_if_only_planned_cache_hits": frames - cache_opportunities,
                "dino_forward_ceiling": full_dino_ceiling * frames + 3 * counts["generic_attempt_ceiling"],
            }
    return report


def prepare(root: Path, results: Path, archive: Path, environment: dict) -> dict:
    source = verify_source(root)
    spec = read_json(root / PLAN)
    manifest = {
        "schema": SCHEMA, "source": source, "dataset": dataset_lock(root, archive), "environment": environment,
        "workload": "fixture_replay", "live_recording": None,
        "median_target_seconds": spec["median_target_seconds"],
        "configurations": {name: model_options(root, row) for name, row in spec["configurations"].items()},
        "stage_configurations": spec["stage_configurations"], "warmup_images": spec["warmup_images"],
        "replay": replay_plan(root),
    }
    manifest["budget"] = invocation_budget(manifest)
    path = results / "manifest.json"
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError("Resume requires the same source, settings, replay, fixture lock and T4 environment.")
    else:
        if results.exists() and any(results.iterdir()):
            raise ValueError("Use an empty benchmark results directory.")
        write_json(path, manifest)
    return manifest


def frame_bytes(root: Path, row: dict) -> bytes:
    raw = (root / SCREENSHOTS / row["image"]).read_bytes()
    if row["kind"] != "synthetic_near":
        return raw
    with Image.open(BytesIO(raw)) as source:
        image = source.convert("RGB")
    # One LSB in one channel, with a lossless PNG encoding. No label geometry changes.
    x, y = image.width // 2, image.height // 3
    r, g, b = image.getpixel((x, y))
    image.putpixel((x, y), (r - 1 if r == 255 else r + 1, g, b))
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


class Runtime:
    """Share warmed resident DINO across fresh ModelPerceivers, as the Colab server does."""

    def __init__(self, cuda=None):
        self.profiler = FrameProfiler(cuda)
        self.counts = Counter()
        self.backends = None
        self.hud = None
        self.session = uuid4().hex

    def _instrument(self, analyzer, grounder) -> None:
        generation = analyzer._generation_session
        load = grounder._load

        @contextmanager
        def counted_generation(image):
            with generation(image) as generate:
                def counted(prompt, limit):
                    self.counts["qwen_generation_requests"] += 1
                    return generate(prompt, limit)
                yield counted

        def count_forward(*_args):
            self.counts["dino_forwards"] += 1

        def counted_load():
            self.counts["dino_loads"] += 1
            load()
            grounder._model.register_forward_pre_hook(count_forward)

        analyzer._generation_session = counted_generation
        grounder._load = counted_load

    def adapter(self, options: dict) -> ModelPerceiver:
        adapter = ModelPerceiver(**options)
        pipeline = adapter.pipeline
        if self.backends is None:
            self.backends = pipeline.analyzer, pipeline.grounder
            self._instrument(*self.backends)
        else:
            pipeline.analyzer, pipeline.grounder = self.backends
        inspect = pipeline._inspect_hud

        def capture(image):
            self.hud = inspect(image)
            return self.hud

        pipeline._inspect_hud = capture
        pipeline.stage = self.stage
        return adapter

    @contextmanager
    def stage(self, name: str):
        if name in {"qwen", "dino", "generic_dino"}:
            self.counts[name] += 1
        yield

    def observe(self, adapter: ModelPerceiver, data: bytes, step: int) -> dict:
        self.counts.clear()
        self.hud = None
        self.profiler.last_profile = None
        observation, error = None, None
        try:
            observation, _ = self.profiler.measure(lambda: adapter.observe(data, step))
        except Exception as exc:
            if self.profiler.last_profile is None:
                raise
            error = {"type": type(exc).__name__, "message": str(exc)}
            if hasattr(exc, "attempts"):
                error["attempts"] = exc.attempts
        ui, slots, visibility, _ = self.hud or ([], [], {}, [])
        return {
            "observation": observation.model_dump(mode="json") if observation is not None else None,
            "error": error, "profile": self.profiler.last_profile, "model_calls": dict(self.counts),
            "inference": adapter.last_inference, "cache": adapter.last_prediction_reuse,
            "identity": asdict(adapter.last_identity_evidence) if adapter.last_identity_evidence else None,
            "puzzle": asdict(adapter.last_puzzle_extraction) if adapter.last_puzzle_extraction else None,
            "hud": {"detections": [obj.record() for obj in ui], "inventory_slots": [obj.record() for obj in slots],
                    "visibility": visibility},
            "input_sha256": sha256(data).hexdigest(),
        }

    def warmup(self, root: Path, results: Path, manifest: dict) -> dict:
        path = results / "sessions" / f"{self.session}.json"
        if path.exists():
            existing = read_json(path)
            if existing["ready"]:
                return existing
            raise RuntimeError("Warm-up failed in this process. Inspect its session log and restart the runtime.")
        profiles = []
        for phase, image in zip(("cold_first_observation", "warmup"), manifest["warmup_images"], strict=True):
            adapter = self.adapter(manifest["configurations"]["B0"])
            data = frame_bytes(root, {"image": image, "kind": "fixture"})
            profiles.append({"phase": phase, "image": image, **self.observe(adapter, data, 0)})
        ready = self.backends[1]._model is not None and any(record["observation"] for record in profiles)
        entry = {"manifest_sha256": fingerprint(manifest), "session": self.session, "ready": ready, "profiles": profiles}
        write_json(path, entry)
        if not ready:
            raise RuntimeError(f"No successful warm-up with loaded DINO. See {path}.")
        return entry


def block_path(results: Path, scope: str, mode: str, scenario: str) -> Path:
    return results / "blocks" / scope / mode / f"{scenario}.json"


def blocks(results: Path, manifest: dict, scope: str) -> dict:
    completed = {}
    stamp = fingerprint(manifest)
    for mode, scenario in workload(scope, manifest, selection="all"):
        path = block_path(results, scope, mode, scenario)
        if not path.exists():
            continue
        block = read_json(path)
        expected = manifest["replay"][scope][scenario]
        if (block["manifest_sha256"] != stamp or block["configuration"] != mode or block["scenario"] != scenario
                or block["scope"] != scope or len(block["frames"]) != len(expected)
                or any(row["input"] != entry for row, entry in zip(block["frames"], expected, strict=True))):
            raise ValueError(f"Invalid benchmark checkpoint: {path}")
        completed[mode, scenario] = block
    return completed


def progress(results: Path, manifest: dict) -> dict:
    report, completed = {}, {scope: blocks(results, manifest, scope) for scope in SCOPES}
    for stage, (scope, selection) in STAGES.items():
        jobs = workload(scope, manifest, selection=selection)
        done = [completed[scope][job] for job in jobs if job in completed[scope]]
        report[stage] = {"completed_blocks": len(done), "total_blocks": len(jobs),
                         "completed_frames": sum(len(block["frames"]) for block in done)}
    return report


def run_batch(
    root: Path, results: Path, manifest: dict, runtime: Runtime, scope: str, max_blocks: int, *, optional: bool = False,
) -> dict:
    if max_blocks < 1:
        raise ValueError("Run at least one scenario block per batch.")
    done = blocks(results, manifest, scope)
    jobs = workload(scope, manifest, selection="optional" if optional else "core")
    pending = [job for job in jobs if job not in done][:max_blocks]
    if not pending:
        return progress(results, manifest)
    runtime.warmup(root, results, manifest)
    for mode, scenario in pending:
        adapter = runtime.adapter(manifest["configurations"][mode])
        rows = manifest["replay"][scope][scenario]
        observations = []
        for entry in rows:
            record = runtime.observe(adapter, frame_bytes(root, entry), entry["step"])
            observations.append({"input": entry, **record})
            status = record["error"]["type"] if record["error"] else record["inference"]["path"]
            print(f"{scope} {mode} {scenario} {entry['step'] + 1}/{len(rows)} {status} "
                  f"{record['profile']['total_seconds']:.2f}s", flush=True)
        block = {"manifest_sha256": fingerprint(manifest), "configuration": mode, "scope": scope,
                 "scenario": scenario, "session": runtime.session, "frames": observations}
        write_json(block_path(results, scope, mode, scenario), block)
    return progress(results, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pack", "plan"))
    parser.add_argument("archive", type=Path, nargs="?")
    args = parser.parse_args()
    if args.command == "pack":
        if args.archive is None:
            parser.error("pack needs a new ZIP filename")
        stamp = pack(ROOT, args.archive)
        print(f"{args.archive}: {stamp['runtime_commit']} ({len(stamp['sha256'])} files)")
    else:
        spec = read_json(ROOT / PLAN)
        print(json.dumps(invocation_budget({
            "replay": replay_plan(ROOT), "stage_configurations": spec["stage_configurations"],
            "configurations": {name: model_options(ROOT, row) for name, row in spec["configurations"].items()},
        }), indent=2))


if __name__ == "__main__":
    main()
