"""Exercise the Colab workflow with small images and a mock perception pipeline."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from PIL import Image

from tricky_doors.perception.qwen_scene import QwenSceneResponseError

ROOT = Path(__file__).resolve().parents[2]
BOX = [1, 2, 12, 16]


@pytest.fixture
def workflow(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("evaluate_world01_colab")


@pytest.fixture
def dataset(tmp_path, workflow):
    development, held_out = workflow.split(ROOT)
    root = tmp_path / "bundle"
    for relative in workflow.source_files(ROOT):
        copy = root / relative.relative_to(ROOT)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(relative.read_bytes())
    canvas = Image.new("RGB", (24, 20))
    for key in development + held_out:
        image = root / workflow.SCREENSHOTS / key
        image.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(image)
    return root, development, held_out


class MockPerceiver:
    def __init__(self, calls):
        self.calls = calls

    def run(self, screenshot, output):
        self.calls.append(screenshot)
        prediction = output / "prediction.json"
        overlay = output / "annotated.png"
        with Image.open(screenshot) as image:
            image.save(overlay)
            prediction.write_text(json.dumps({
                "image": str(screenshot),
                "image_size": {"width": image.width, "height": image.height},
                "detections": [{"label": "key", "bbox": BOX}],
                "inventory_detections": [{"label": "inventory_item", "bbox": BOX}],
                "ui_detections": [],
            }), encoding="utf-8")
        return prediction, overlay


def test_notebook_upload_setup_without_drive(monkeypatch, tmp_path):
    notebook = json.loads((ROOT / "docs/perception/archive/world01_qwen_dino_colab.ipynb").read_text(encoding="utf-8"))
    setup = next(cell for cell in notebook["cells"] if cell["id"] == "load-inputs")

    def new_workspace(*, prefix, dir):
        assert prefix == "world01-"
        assert dir == "/content"
        return str(tmp_path)

    def upload(path):
        assert Path(path) == tmp_path / "world01-perception-review-input.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr("README.md", "mock bundle")

    monkeypatch.setattr("tempfile.mkdtemp", new_workspace)
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(files=SimpleNamespace(upload_file=upload)))
    namespace = {}
    exec(compile("".join(setup["source"]), "Colab setup", "exec"), namespace)

    assert namespace["STORAGE"] == "upload"
    assert namespace["output_dir"] == Path("/content/world01-perception-review-development")
    assert (tmp_path / "source/README.md").read_text() == "mock bundle"


def test_bundle_has_all_fixtures(workflow, tmp_path):
    archive = tmp_path / "world01.zip"
    workflow.pack(ROOT, archive)
    development, held_out = workflow.split(ROOT)
    assert len(development) == 3
    assert len(held_out) == 47
    assert not set(development) & set(held_out)
    with ZipFile(archive) as bundle:
        names = set(bundle.namelist())
        assert sum(name.endswith(".jpg") for name in names) == 50
        assert sum(name.endswith(".json") for name in names) == 50
        assert "scripts/evaluate_world01_colab.py" in names
        assert "src/tricky_doors/perception/two_stage.py" in names


def test_interrupted_evaluation_resumes_without_labels_and_exports(workflow, dataset, tmp_path):
    root, development, held_out = dataset
    output = tmp_path / "output"
    calls = []
    batches = []

    def factory():
        batches.append(len(calls))
        return MockPerceiver(calls)

    def interrupted_factory():
        perceiver = factory()

        class InterruptedPerceiver:
            def run(self, screenshot, folder):
                if len(calls) == 2:
                    raise RuntimeError("simulated interruption")
                return perceiver.run(screenshot, folder)

        return InterruptedPerceiver()

    environment = {"gpu": "mock"}
    with pytest.raises(RuntimeError, match="simulated interruption"):
        workflow.predict_pending(root, output, environment, interrupted_factory, 3, None)
    with pytest.raises(ValueError, match="45 retrospective predictions are pending"):
        workflow.score(root, output)
    with pytest.raises(ValueError, match="Run configuration changed"):
        workflow.predict_pending(root, output, {"gpu": "changed"}, factory, 3, 1)

    damaged = output / "predictions" / Path(held_out[1]).with_suffix("") / "annotated.png"
    damaged.write_bytes(b"incomplete overlay")
    assert workflow.predict_pending(root, output, environment, factory, 2, 3) == 4
    assert batches == [0, 2, 4]
    assert workflow.predict_pending(root, output, environment, factory, 3, None) == 47
    inferred = [path.relative_to(root / workflow.SCREENSHOTS).as_posix() for path in calls]
    assert inferred == [held_out[0], held_out[1], *held_out[1:]]
    assert not (root / workflow.LABELS).exists()

    for index, key in enumerate(held_out):
        workflow.write_json(root / workflow.LABELS / Path(key).with_suffix(".json"), {
            "image": (workflow.SCREENSHOTS / key).as_posix(),
            "image_size": [24, 20],
            "coverage": {"objects": "complete" if index == 0 else "partial", "inventory_detections": "complete",
                         "ui_elements": "not_reviewed", "interaction_targets": "partial", "notes": ["mock review"]},
            "objects": [{"id": "lock", "kind": "lock", "bbox": BOX}],
            "inventory_detections": [{"id": "slot", "item_id": None, "bbox": BOX}],
            "ui_elements": [],
            "interaction_targets": [{"ref": "lock", "status": "candidate"}],
        })
    workflow.score(root, output)
    report = workflow.read_json(output / "metrics.json")
    assert report["development"] == development
    assert report["held_out"] == held_out
    world = report["aggregate"]["world"]
    assert world["label_complete"] == {"tp": 0, "fp": 1, "fn": 1, "precision": 0, "recall": 0, "mean_iou": None}
    assert world["label"]["fp"] == 47
    assert world["geometry_complete"]["mean_iou"] == 1
    assert report["label_conflict_pairs"]["world"] == {"complete": 1, "all_reviewed": 47}
    assert report["complete_world_by_kind"]["lock"]["fn"] == 1
    assert report["annotation_review"][held_out[0]]["candidate_interaction_targets"] == [
        {"ref": "lock", "status": "candidate"},
    ]
    inventory = report["aggregate"]["inventory"]
    assert inventory["label"]["recall"] is None
    assert inventory["geometry"]["recall"] == 1
    assert "Scored 47 retrospective screenshots" in (output / "summary.md").read_text(encoding="utf-8")
    with Image.open(output / "contact_sheet.png") as sheet:
        sheet.verify()
    final = tmp_path / "world01-qwen-dino-results.zip"
    assert workflow.write_checkpoint(root, output, final, final=True) == 47
    with ZipFile(final) as bundle:
        assert set(workflow.REPORTS) <= set(bundle.namelist())
    assert workflow.restore_checkpoint(root, tmp_path / "restored-final", final) == 47


def test_checkpoint_restores_completed_pairs_and_resumes(workflow, dataset, tmp_path):
    root, _, held_out = dataset
    previous = tmp_path / "previous-runtime"
    output = tmp_path / "new-runtime"
    checkpoint = tmp_path / "checkpoint.zip"
    calls = []
    environment = {"gpu": "mock"}

    def factory():
        return MockPerceiver(calls)

    assert workflow.predict_pending(root, previous, environment, factory, 3, 3) == 3
    interrupted = previous / workflow.prediction_folder(held_out[3])
    interrupted.mkdir(parents=True)
    (interrupted / "annotated.png").write_bytes(b"unfinished")
    assert workflow.write_checkpoint(root, previous, checkpoint) == 3
    with ZipFile(checkpoint) as bundle:
        assert set(bundle.namelist()) == {
            "run.json",
            *((workflow.prediction_folder(key) / name).as_posix()
              for key in held_out[:3] for name in ("prediction.json", "annotated.png")),
        }
    with pytest.raises(ValueError, match="inference and scoring to completion"):
        workflow.write_checkpoint(root, previous, checkpoint, final=True)

    assert workflow.restore_checkpoint(root, output, checkpoint) == 3
    with pytest.raises(ValueError, match="fresh output folder"):
        workflow.restore_checkpoint(root, output, checkpoint)
    calls.clear()
    assert workflow.predict_pending(root, output, environment, factory, 3, 3) == 6
    assert calls == [root / workflow.SCREENSHOTS / key for key in held_out[3:6]]


def test_development_split_checkpoints_and_scores_only_development(workflow, dataset, tmp_path):
    root, development, _ = dataset
    output = tmp_path / "dev"
    restored = tmp_path / "restored-dev"
    checkpoint = tmp_path / "development.zip"
    calls = []
    environment = {"gpu": "mock"}

    def factory():
        return MockPerceiver(calls)

    assert workflow.predict_pending(root, output, environment, factory, 2, 1, development_only=True) == 1
    assert workflow.write_checkpoint(root, output, checkpoint) == 1
    assert workflow.restore_checkpoint(root, restored, checkpoint) == 1
    with pytest.raises(ValueError, match="separate output directory"):
        workflow.predict_pending(root, restored, environment, factory, 2, None)
    assert workflow.predict_pending(root, restored, environment, factory, 2, None, development_only=True) == 3
    assert calls == [root / workflow.SCREENSHOTS / key for key in development]
    for key in development:
        workflow.write_json(root / workflow.LABELS / Path(key).with_suffix(".json"), {
            "image": (workflow.SCREENSHOTS / key).as_posix(),
            "image_size": [24, 20],
            "coverage": dict.fromkeys(("objects", "inventory_detections", "ui_elements"), "complete"),
            "objects": [], "inventory_detections": [], "ui_elements": [], "interaction_targets": [],
        })
    workflow.score(root, restored)
    report = workflow.read_json(restored / "metrics.json")
    assert report["evaluation_split"] == "development"
    assert report["evaluated_images"] == development and "held_out" not in report
    assert "Scored 3 development screenshots" in (restored / "summary.md").read_text(encoding="utf-8")


def test_scene_failure_does_not_stop_batch_and_survives_checkpoint(workflow, dataset, tmp_path):
    root, _, held_out = dataset
    failed_key = held_out[0]
    previous = tmp_path / "old-runtime"
    output = tmp_path / "new-runtime"
    checkpoint = tmp_path / "checkpoint.zip"
    environment = {"gpu": "mock"}
    calls = []
    attempts = [
        {"raw_response": "{", "error": {"kind": "truncated_json", "message": "incomplete object"}},
        {"raw_response": "{x}", "error": {"kind": "malformed_json", "message": "unquoted key"}},
    ]

    class SceneFailurePerceiver(MockPerceiver):
        def run(self, screenshot, folder):
            if screenshot == root / workflow.SCREENSHOTS / failed_key:
                raise QwenSceneResponseError(attempts)
            return super().run(screenshot, folder)

    assert workflow.predict_pending(root, previous, environment, lambda: SceneFailurePerceiver(calls), 3, 3) == 2
    assert calls == [root / workflow.SCREENSHOTS / key for key in held_out[1:3]]
    assert not (previous / workflow.prediction_folder(failed_key)).exists()
    failure = workflow.failure_file(failed_key)
    assert workflow.read_json(previous / failure) == {
        "image": (workflow.SCREENSHOTS / failed_key).as_posix(),
        "stage": "qwen_scene_json",
        "failed_runs": [{"attempts": attempts}],
    }
    assert workflow.write_checkpoint(root, previous, checkpoint) == 2
    assert workflow.restore_checkpoint(root, output, checkpoint) == 2
    assert (output / failure).read_bytes() == (previous / failure).read_bytes()

    calls.clear()
    assert workflow.predict_pending(root, output, environment, lambda: MockPerceiver(calls), 3, 3) == 5
    assert calls == [root / workflow.SCREENSHOTS / key for key in held_out[3:6]]
    calls.clear()
    assert workflow.predict_pending(root, output, environment, lambda: MockPerceiver(calls), 3, None) == 47
    assert calls[-1] == root / workflow.SCREENSHOTS / failed_key
    assert workflow.completed_prediction(output, failed_key) is not None
    assert (output / failure).is_file()


@pytest.mark.parametrize("damage", ["unexpected", "missing", "corrupt", "source"])
def test_checkpoint_restore_rejects_invalid_archive(workflow, dataset, tmp_path, damage):
    root, _, held_out = dataset
    output = tmp_path / "restored"
    checkpoint = tmp_path / "damaged.zip"
    key = held_out[0]
    folder = workflow.prediction_folder(key)
    overlay = b"mock image content"
    prediction = {
        "image": (workflow.SCREENSHOTS / key).as_posix(),
        "annotated_sha256": "invalid",
    }
    manifest = workflow.run_manifest(root, {"gpu": "mock"})
    if damage == "source":
        manifest["source_sha256"]["README.md"] = "changed"

    with ZipFile(checkpoint, "w") as bundle:
        bundle.writestr("run.json", json.dumps(manifest))
        bundle.writestr((folder / "prediction.json").as_posix(), json.dumps(prediction))
        if damage != "missing":
            bundle.writestr((folder / "annotated.png").as_posix(), overlay)
        if damage == "unexpected":
            bundle.writestr("../outside.txt", "unexpected")

    expected = {
        "unexpected": "unexpected files",
        "missing": "Incomplete prediction pair",
        "corrupt": "failed validation",
        "source": "Run configuration changed",
    }
    with pytest.raises(ValueError, match=expected[damage]):
        workflow.restore_checkpoint(root, output, checkpoint)
    assert not output.exists()
    assert not (tmp_path / "outside.txt").exists()


@pytest.mark.parametrize("runner_hash", [
    "d756dfc38b23660c5c17ea9c461d06527fc8ad1d67ca58f07a059ddfd02e83e1",
    "f0fea3ad0328e82434661ae2aa31d23e51a78b8de4bae539ad3adff3405848c8",
])
def test_legacy_manifest_remains_compatible(workflow, dataset, tmp_path, runner_hash):
    root, _, held_out = dataset
    output = tmp_path / "drive-results"
    environment = {"gpu": "mock"}
    calls = []

    def factory():
        return MockPerceiver(calls)

    workflow.predict_pending(root, output, environment, factory, 1, 1)
    manifest = workflow.read_json(output / "run.json")
    manifest["source_sha256"].update({
        workflow.RUNNER: runner_hash,
        "src/tricky_doors/perception/scene_analysis.py": "2ef297bd0853afa162052bb2553e39cc236aca0732f0f57391224db13926ce53",
        "src/tricky_doors/perception/qwen_scene.py": "c4c2b98bc82d45e1efd130d5ad9c0ad034ba601b5661136ef83e76d9bef4cbd2",
        "src/tricky_doors/perception/two_stage.py": "0fffa962c07b426ce83e8ce47f2ec0058f99c0cff241c47c13d6ca0346c4ad41",
    })
    workflow.write_json(output / "run.json", manifest)

    exported = tmp_path / "legacy.zip"
    assert workflow.write_checkpoint(root, output, exported) == 1
    restored = tmp_path / "restored-legacy"
    assert workflow.restore_checkpoint(root, restored, exported) == 1
    calls.clear()
    assert workflow.predict_pending(root, restored, environment, factory, 1, 1) == 2
    assert calls == [root / workflow.SCREENSHOTS / held_out[1]]
    assert workflow.read_json(restored / "run.json")["previous_source_sha256"] == [manifest["source_sha256"]]


def test_pre_observation_manifest_remains_compatible(workflow, dataset):
    root, _, _ = dataset
    environment = {"gpu": "mock"}
    current = workflow.run_manifest(root, environment)
    saved = {**current, "source_sha256": {
        **current["source_sha256"],
        workflow.RUNNER: "a4fd28573aad7d19ae9ae1a9671b10520b8ea5e625fe916a0001892c412c6548",
        "src/tricky_doors/perception/two_stage.py": "1271ae7493b2ad85c4f1ad0f81e964a264b2d126eed751b5517622f8254f4240",
    }}
    assert workflow.AGENT_ADAPTER.as_posix() not in current["source_sha256"]
    assert workflow.validate_manifest(root, saved, environment) == {
        **current, "previous_source_sha256": [saved["source_sha256"]],
    }


def test_pre_center_scoring_manifest_remains_compatible(workflow, dataset):
    root, _, _ = dataset
    environment = {"gpu": "mock"}
    current = workflow.run_manifest(root, environment)
    saved = {**current, "source_sha256": {
        **current["source_sha256"],
        workflow.RUNNER: "514e6fcf7a64661315c9832324ad8c0d6c9b2919dd5353718fc90dde31401390",
        workflow.SCORER: "31f639dd870e9a29d47b4dce1759f48e8f1aad311d2de343b0725d18fdcc87a9",
    }}
    assert workflow.validate_manifest(root, saved, environment) == {
        **current, "previous_source_sha256": [saved["source_sha256"]],
    }


def test_pre_inventory_hash_manifest_remains_compatible(workflow, dataset):
    root, _, _ = dataset
    environment = {"gpu": "mock"}
    current = workflow.run_manifest(root, environment)
    saved = {**current, "source_sha256": {
        **current["source_sha256"],
        workflow.RUNNER: "78264c6ecbf94ca9c0941fb9f1a0a33cc979a06918f9ab2df9029bd9b1314f6a",
        "src/tricky_doors/perception/inventory_identity.py":
            "ddbf24d302dbbbf04bb52e1e8a5ef3711651e0663592395928785e488d459ebd",
    }}
    assert workflow.validate_manifest(root, saved, environment) == {
        **current, "previous_source_sha256": [saved["source_sha256"]],
    }


def test_pre_label_metrics_manifest_remains_compatible(workflow, dataset):
    root, _, _ = dataset
    environment = {"gpu": "mock"}
    current = workflow.run_manifest(root, environment)
    saved = {**current, "source_sha256": {
        **current["source_sha256"],
        workflow.RUNNER: "47e66b747615e9db8679862ea9ffd3d8b6c54d4482d3f05298f2870bf510b01e",
        workflow.SCORER: "54e82af23192d6aea5daa2a06de6bd23d1f93ecb22d52d4faa673425fa3ed876",
        "src/tricky_doors/perception/grounding_labels.py":
            "35a52b40bd7de2026fcabec9ff0dd31fd33ac83da80380356ef0624cab7fadd5",
        "src/tricky_doors/perception/small_objects.py": "ba95c28a8b1aaf8eb6eafe7f3848efbf006a078aa7df77e4b34ace6858c9b468",
    }}
    assert workflow.validate_manifest(root, saved, environment) == {
        **current, "previous_source_sha256": [saved["source_sha256"]],
    }
