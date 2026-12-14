import json
import subprocess
import sys
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from PIL import Image, ImageChops

from tricky_doors.perception.model_backend import Detection

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def benchmark(monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import world01_live_benchmark as runner
    import world01_live_benchmark_report as reporting

    return runner, reporting


def test_fixed_split_replay_cache_controls_and_invocation_budget(benchmark):
    runner, _ = benchmark
    plan = runner.replay_plan(ROOT)
    assert [item["image"] for rows in plan["development"].values() for item in rows if item["kind"] == "fixture"] == [
        "kitchen/overview/fridge_closed.jpg", "kitchen/microwave_keypad/nine_button_panel.jpg",
        "living_room/aquarium/three_chips_in_inventory.jpg",
    ]
    retrospective = [item for rows in plan["retrospective"].values() for item in rows]
    assert len(retrospective) == 47 and all(item["kind"] == "fixture" for item in retrospective)
    compact = [item for rows in plan["compact"].values() for item in rows]
    assert len(compact) == 11
    assert {kind: sum(row["kind"] == kind for row in compact) for kind in ("fixture", "exact_repeat", "revisit")} == {
        "fixture": 8, "exact_repeat": 1, "revisit": 2,
    }
    assert any(row["annotated_view"] == "puzzle" for row in compact)
    assert any(
        first["annotated_scene"] == second["annotated_scene"]
        and first["annotated_inventory"] != second["annotated_inventory"]
        for rows in plan["compact"].values() for first, second in zip(rows[:-1], rows[1:], strict=True)
    )
    for rows in [*plan["development"].values(), *plan["compact"].values()]:
        for entry in rows:
            if entry["kind"] not in {"exact_repeat", "synthetic_near"}:
                continue
            current = runner.frame_bytes(ROOT, entry)
            reference = runner.frame_bytes(ROOT, rows[entry["reference_step"]])
            if entry["kind"] == "exact_repeat":
                assert current == reference
            else:
                with Image.open(BytesIO(reference)) as first, Image.open(BytesIO(current)) as second:
                    delta = ImageChops.difference(first.convert("RGB"), second.convert("RGB"))
                    assert max(high for _, high in delta.getextrema()) == 1
                    bounds = delta.getbbox()
                    assert (bounds[2] - bounds[0], bounds[3] - bounds[1]) == (1, 1)
    spec = runner.read_json(ROOT / runner.PLAN)
    configs = {key: runner.model_options(ROOT, row) for key, row in spec["configurations"].items()}
    assert [(r["inference_mode"], r["prediction_reuse"], r["box_filter"]["enabled"], r["hud_filter"]["enabled"])
            for r in configs.values()] == [
        ("qwen_dino", "off", False, False), ("qwen_dino", "exact", False, False), ("qwen_dino", "near", False, False),
        ("hybrid", "off", False, False), ("hybrid", "exact", False, False), ("hybrid", "exact", True, False),
        ("hybrid", "exact", True, True), ("hybrid", "near", True, True),
    ]
    manifest = {"replay": plan, "configurations": configs, "stage_configurations": spec["stage_configurations"]}
    assert [(len(runner.workload(scope, manifest)), len(runner.workload(scope, manifest, selection="optional")))
            for scope in runner.SCOPES] == [(2, 0), (10, 6), (14, 42)]
    budget = runner.invocation_budget(manifest)
    assert {stage: sum(row["qwen_analysis_ceiling"] for row in modes.values()) for stage, modes in budget.items()} == {
        "A_smoke": 10, "B_paired_replay": 55, "C_retrospective_quality": 94,
        "D_compact_ablation": 33, "D_retrospective_ablation": 282,
    }
    assert set(budget["B_paired_replay"]) == {"B0", "B1", "B3", "B6", "B7"}
    assert budget["B_paired_replay"]["B7"]["qwen_analyses_if_only_planned_cache_hits"] == 10


@pytest.fixture
def mocked_backends(monkeypatch):
    from tricky_doors.perception.grounding_dino import GroundingDinoBackend
    from tricky_doors.perception.qwen_scene import QwenSceneAnalyzer

    class FakeDino:
        def register_forward_pre_hook(self, hook):
            self.hook = hook

    def load(self):
        self._model = FakeDino()

    def ground(self, image, prompts, **thresholds):
        if self._model is None:
            self._load()
        for _ in range(0, len(prompts), 8):
            self._model.hook(self._model, ())
        return (Detection("door", (400, 200, 600, 400), 0.9, "door"),)

    @contextmanager
    def generation(self, image):
        yield lambda prompt, limit: (json.dumps({
            "scene_description": "A room with a door", "view_type": "room", "foreground_objects": ["door"],
        }), 30)

    monkeypatch.setattr(GroundingDinoBackend, "_load", load)
    monkeypatch.setattr(GroundingDinoBackend, "ground", ground)
    monkeypatch.setattr(QwenSceneAnalyzer, "_generation_session", generation)


def test_cpu_runtime_smoke_checkpoint_partial_export_and_resume(benchmark, mocked_backends, monkeypatch, tmp_path):
    runner, reporting = benchmark
    monkeypatch.setattr(runner, "verify_source", lambda root: {"runtime_commit": "cpu-test"})
    monkeypatch.setattr(runner, "dataset_lock", lambda root, archive: {"fixture": "cpu-test"})
    results = tmp_path / "results"
    manifest = runner.prepare(ROOT, results, tmp_path / "unused.zip", {"gpu": "CPU fake"})
    runtime = runner.Runtime()
    status = runner.run_batch(ROOT, results, manifest, runtime, "development", 1)
    assert status["A_smoke"]["completed_frames"] == 5
    saved = runner.blocks(results, manifest, "development")["B0", "smoke"]
    assert saved["frames"][0]["model_calls"] == {"qwen": 1, "qwen_generation_requests": 1, "dino": 1, "dino_forwards": 1}
    session = runner.read_json(results / "sessions" / f"{runtime.session}.json")
    assert session["profiles"][0]["model_calls"]["dino_loads"] == 1
    assert not session["profiles"][1]["model_calls"].get("dino_loads")
    assert session["profiles"][0]["observation"]["scene_id"] != saved["frames"][0]["observation"]["scene_id"]

    archive = tmp_path / "partial.zip"
    report = reporting.export(ROOT, results, manifest, archive)
    assert report["splits"]["compact"]["B0"]["target"] == "pending"
    assert report["splits"]["retrospective"]["B0"]["target"] == "not_applicable"
    with ZipFile(archive) as zipped:
        assert "logs/observations.jsonl" in zipped.namelist()
        assert "comparison.md" in zipped.namelist()
        assert "visualizations/development/B0/smoke/00.jpg" in zipped.namelist()
    archive_hash = sha256(archive.read_bytes()).hexdigest()
    restored = tmp_path / "restored"
    reporting.restore(archive, restored)
    assert runner.blocks(restored, manifest, "development")["B0", "smoke"] == saved
    assert runner.prepare(ROOT, restored, tmp_path / "unused.zip", {"gpu": "CPU fake"}) == manifest
    with pytest.raises(ValueError, match="same source"):
        runner.prepare(ROOT, restored, tmp_path / "unused.zip", {"gpu": "different GPU"})
    new_runtime = runner.Runtime()
    runner.run_batch(ROOT, restored, manifest, new_runtime, "development", 2)
    replay = runner.blocks(restored, manifest, "development")
    assert replay["B0", "smoke"] == saved and replay["B7", "smoke"]["session"] == new_runtime.session
    cache = [row["cache"]["outcome"] if row["cache"] else None for row in replay["B7", "smoke"]["frames"]]
    assert cache[:3] == ["miss", "hit", "hit"]
    assert sha256(archive.read_bytes()).hexdigest() == archive_hash
    with pytest.raises(ValueError, match="Stages A–C"):
        reporting.export(ROOT, restored, manifest, tmp_path / "final.zip", final=True)

    runner.run_batch(ROOT, restored, manifest, new_runtime, "compact", 1)
    first_compact = runner.blocks(restored, manifest, "compact")["B0", "kitchen_revisit"]
    light = tmp_path / "local-upload-checkpoint.zip"
    reporting.export(ROOT, restored, manifest, light, checkpoint_only=True)
    with ZipFile(light) as zipped:
        assert "blocks/compact/B0/kitchen_revisit.json" in zipped.namelist()
        assert "comparison.md" not in zipped.namelist()
    reconnected = _direct_notebook_restore(light, monkeypatch, tmp_path)
    next_runtime = runner.Runtime()
    runner.run_batch(ROOT, reconnected, manifest, next_runtime, "compact", 1)
    runner.run_batch(ROOT, reconnected, manifest, next_runtime, "compact", 1, optional=True)
    compact_blocks = runner.blocks(reconnected, manifest, "compact")
    assert compact_blocks["B0", "kitchen_revisit"] == first_compact
    assert compact_blocks["B1", "kitchen_revisit"]["session"] == next_runtime.session
    assert compact_blocks["B2", "kitchen_revisit"]["session"] == next_runtime.session
    comparison = reporting.report(ROOT, reconnected, manifest)
    assert comparison["compact_paired_vs_b0"]["B1"]["paired_attempts"] == 6
    assert comparison["compact_paired_vs_b0"]["B1"]["paired_successes"] > 0
    assert comparison["splits"]["compact"]["B2"]["optional_ablation"]
    assert "Median paired difference" in reporting.markdown(comparison)

def _direct_notebook_restore(checkpoint, monkeypatch, tmp_path):
    import run_world01_experiments

    doc = json.loads((ROOT / "notebooks/world01_live_t4_benchmark.ipynb").read_bytes())
    cells = {cell["id"]: "".join(cell["source"]) for cell in doc["cells"] if cell["cell_type"] == "code"}
    google = ModuleType("google")
    colab = ModuleType("google.colab")
    colab.drive = Mock()
    colab.files = SimpleNamespace(upload=Mock(side_effect=[
        {"world01-live-t4-e8fee3f-input.zip": b"test input", "world01-qwen-dino-results.zip": b"test fixtures"},
        {checkpoint.name: checkpoint.read_bytes()},
    ]))
    google.colab = colab
    torch = ModuleType("torch")
    torch.cuda = None
    namespace = {"SOURCE": ROOT, "json": json}  # The CPU test skips the install cell.
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "google", google)
        patch.setitem(sys.modules, "google.colab", colab)
        patch.setitem(sys.modules, "torch", torch)
        patch.setattr(subprocess, "check_output", lambda *args, **kwargs: "Tesla T4")
        patch.setattr(run_world01_experiments, "_environment", lambda: {"gpu": "CPU fake"})
        setup = cells["setup"].replace("USE_DRIVE = True", "USE_DRIVE = False")
        for directory in ("tricky-doors-uploads", "tricky-doors-live-t4-staged"):
            setup = setup.replace(f"/content/{directory}", (tmp_path / directory).as_posix())
        exec(compile(setup, "colab:setup", "exec"), namespace)
        prepare = cells["prepare"].replace("UPLOAD_RESTORE = False", "UPLOAD_RESTORE = True")
        exec(compile(prepare, "colab:prepare", "exec"), namespace)
    assert namespace["DOWNLOAD_CHECKPOINTS"]
    assert colab.files.upload.call_count == 2
    colab.drive.mount.assert_not_called()
    return namespace["RESULTS"]


def test_new_notebook_cells_compile_and_do_not_include_outputs():
    path = ROOT / "notebooks/world01_live_t4_benchmark.ipynb"
    notebook = json.loads(path.read_bytes())
    assert notebook["metadata"]["colab"]["gpuType"] == "T4"
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert [cell["id"] for cell in code] == [
        "setup", "install", "prepare", "budget", "smoke", "run", "quality", "ablation", "compare", "partial", "final",
    ]
    for cell in code:
        assert cell["outputs"] == [] and cell["execution_count"] is None
        compile("".join(cell["source"]), f"{path.name}:{cell['id']}", "exec")
