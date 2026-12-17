import ast
import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import pytest
from PIL import Image

from tricky_doors.perception.model_backend import Detection
from tricky_doors.perception.qwen_scene import QwenSceneResponseError
from tricky_doors.perception.scene_analysis import SceneAnalysis
from tricky_doors.perception.two_stage import GroundedObject

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def tools(monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_world01_experiments as runner
    import world01_experiment_protocol as protocol

    from tricky_doors.perception import experiments

    return runner, protocol, experiments


@pytest.fixture
def config():
    return json.loads((ROOT / "configs/world01_experiments.json").read_bytes())


class FakeGrounder:
    model_id = "mock-dino"
    revision = None

    def __init__(self):
        self.prompts = []

    def ground(self, image, prompts):
        self.prompts.append(prompts)
        assert image.getpixel((20, 235)) == (96, 96, 96)
        return (
            Detection("door", (12, 12, 22, 22), 0.8, "door"),
            Detection("box", (13, 220, 30, 239), 0.9, "box"),
            Detection("door", (0, 0, 400, 240), 0.8, "door"),
            Detection("inventory", (20, 25, 40, 45), 0.9, "inventory"),
            Detection("key", (45, 35, 48, 37), 0.6, "key"),
        )


def test_generic_proposals_use_fixed_prompts_and_keep_small_world_boxes(tools, config):
    _, protocol, exp = tools
    image = Image.new("RGB", (400, 240), "black")
    grounder = FakeGrounder()
    perceiver = exp.ExperimentPerceiver("v1", config, exp.FrameProfiler(), grounder=grounder, analyzer=object())
    records, proposals = perceiver.predict(image)
    assert records["variant"] == "v1"
    assert grounder.prompts == [tuple(config["v1"]["prompts"])]
    assert set(("door", "drawer", "cabinet", "container", "key", "lock", "button",
                "panel", "handle", "picture")) <= set(grounder.prompts[0])
    assert {obj.bbox for obj in proposals} == {(12, 12, 22, 22), (45, 35, 48, 37)}
    assert all(obj.provenance == "grounding_dino" for obj in proposals)
    with pytest.raises(ValueError, match="v0 is read"):
        protocol.settings_for(config, "v0")


def test_sam_masks_remap_to_original_pixels_and_keep_unknown_labels(tools, config):
    _, _, exp = tools
    np = pytest.importorskip("numpy")
    mask = np.zeros((60, 100), dtype=bool)
    mask[5:10, 8:17] = True
    hud = np.zeros_like(mask)
    hud[53:58, 10:26] = True

    def sam(image, **options):
        assert image.getpixel((15, 235)) == (96, 96, 96)
        assert options["crops_n_layers"] == 0
        return {"masks": [mask, hud, np.zeros_like(mask)], "scores": [0.92, 0.93, 0.99]}

    adapter = exp.ExperimentPerceiver("v2", config, exp.FrameProfiler(), segmenter=sam)
    _, [proposal] = adapter.predict(Image.new("RGB", (400, 240)))
    assert proposal.bbox == (32, 20, 68, 40)
    assert proposal.label == proposal.label_status == "unknown"
    assert proposal.confidence == 0.92 and proposal.provenance == "sam_mask"
    assert not proposal.record()["tap_verified"]
    with pytest.raises(ValueError, match="two-dimensional"):
        exp.mask_proposals([[[[1]]]], [0.9], exp.ScreenGeometry((400, 240)))


def test_updated_mode_reuses_two_stage_and_times_model_stages(tools, config):
    _, _, exp = tools

    class Analyzer:
        model_id = "mock-qwen"
        revision = None

        def analyze(self, image):
            assert image.getpixel((10, 235)) == (0, 0, 0)
            return SceneAnalysis(scene_description="Room", view_type="room", foreground_objects=["door"])

    profiler = exp.FrameProfiler()
    runtime = exp.ExperimentPerceiver("updated", config, profiler, grounder=FakeGrounder(), analyzer=Analyzer())
    (records, found), profile = profiler.measure(lambda: runtime.predict(Image.new("RGB", (400, 240))))
    assert records["analyzer"]["model"] == "mock-qwen"
    assert any(proposal.label == "door" for proposal in found)
    assert {"qwen", "dino", "hud_inventory", "image_preprocessing", "combination_deduplication", "other"} <= (
        set(profile["stages_seconds"])
    )


def test_union_preserves_independent_provenance_and_semantic_precedence(tools):
    _, _, exp = tools
    door = GroundedObject("door", (0, 0, 10, 10), 0.1)
    duplicate = GroundedObject("unknown", (0, 0, 10, 10), 0.99, provenance="sam_mask")
    novel = GroundedObject("unknown", (14, 14, 17, 17), 0.6, provenance="sam_mask")
    assert exp.combine_proposals([door], [novel, duplicate], 0.65) == [door, novel]
    assert exp.combine_proposals([door], [duplicate, novel], 0.65) == [door, novel]


def test_profile_separates_stages_and_reset_peaks(tools):
    _, _, exp = tools

    class FakeCuda:
        calls = []

        def synchronize(self):
            self.calls.append("synchronize")

        def reset_peak_memory_stats(self):
            self.calls.append("reset")

        def memory_allocated(self):
            return 20

        def memory_reserved(self):
            return 40

        def max_memory_allocated(self):
            return 55

        def max_memory_reserved(self):
            return 75

    cuda = FakeCuda()
    ticks = iter([0, 1, 3, 4, 5, 8])
    profiler = exp.FrameProfiler(cuda, clock=lambda: next(ticks))

    def operation():
        with profiler.stage("dino"):
            pass
        with profiler.stage("dino"):
            pass
        return "result"

    result, profile = profiler.measure(operation)
    assert result == "result"
    assert profile["stages_seconds"] == {"dino": 3, "other": 5}
    assert profile["peak_allocated_bytes"] == 55 and profile["peak_reserved_bytes"] == 75
    assert cuda.calls == ["synchronize", "reset", *(["synchronize"] * 5)]
    assert exp.runtime_summary([profile, {**profile, "total_seconds": 10}])["total_seconds"] == {
        "mean": 9, "median": 9, "p95": 10,
    }


@pytest.fixture
def dataset(tools, config, tmp_path, monkeypatch):
    runner, protocol, _ = tools
    root = tmp_path / "source"
    root.mkdir()
    (root / "pyproject.toml").write_text("# fixture", encoding="utf-8")
    protocol_file = root / protocol.CONFIG
    protocol_file.parent.mkdir()
    protocol_file.write_text(json.dumps(config), encoding="utf-8")
    development = sorted([runner.WARMUP_IMAGE, "old/a.jpg", "old/b.jpg"])
    reviewed = ["other/a.jpg"]
    shots, labels = {}, {}
    for key in development + reviewed:
        path = root / protocol.SCREENSHOTS / key
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 30), "red").save(path)
        shots[key] = sha256(path.read_bytes()).hexdigest()
        annotation = root / protocol.LABELS / Path(key).with_suffix(".json")
        annotation.parent.mkdir(parents=True, exist_ok=True)
        annotation.write_bytes(json.dumps({
            "image_size": [40, 30], "image": (protocol.SCREENSHOTS / key).as_posix(),
            "objects": [{"kind": "door", "id": "door", "bbox": [2, 2, 12, 12]}],
            "ui_elements": [], "inventory_detections": [], "interaction_targets": [],
            "coverage": {"objects": "complete", "ui_elements": "complete", "inventory_detections": "complete"},
        }).encode())
        labels[key] = sha256(annotation.read_bytes()).hexdigest()
    monkeypatch.setattr(protocol, "split", lambda root: (development, reviewed))
    lock = {"archive_sha256": protocol.FROZEN_ARCHIVE_SHA256, "development": development, "reviewed": reviewed,
            "screenshots_sha256": shots, "labels_sha256_lf": labels}
    return root, tmp_path / "results", lock


class MockRuntime:
    def __init__(self, mode):
        self.mode = mode

    def predict(self, image):
        obj = (GroundedObject("unknown", (15, 15, 19, 19), 0.8, provenance="sam_mask", label_status="unknown")
               if self.mode == "v2" else GroundedObject("door", (2, 2, 12, 12), 0.9))
        return {"detections": [obj.record()], "ui_detections": [], "variant": self.mode,
                "image_size": {"width": image.width, "height": image.height}}, [obj]


def mock_factory(mode, config, profiler, stack):
    return MockRuntime(mode)


def test_resume_restore_and_score_exact_settings(tools, dataset, config, tmp_path):
    runner, protocol, _ = tools
    root, results, lock = dataset
    environment = {"gpu": "mock"}
    manifest, sources = runner.manifest_for(root, results, "v1", "development", "trial", config, lock, environment, None)
    output = runner.variant_path(results, "development", "trial", "v1")
    assert runner.run(root, output, manifest, config, sources, factory=mock_factory, max_images=1) == 1
    checkpoint = tmp_path / "checkpoint.zip"
    assert runner.write_checkpoint(root, output, checkpoint) == 1
    restored = tmp_path / "restored"
    assert runner.restore_checkpoint(root, restored, checkpoint) == 1
    assert runner.run(root, restored, manifest, config, sources, factory=mock_factory) == 3
    scores = runner.score(root, restored)
    assert scores["world_labels"]["scopes"]["complete"]["centers"]["covered_object_count"] == 3
    profiles = protocol.read(restored / "profiles.json")
    assert profiles["frames"] == 3
    assert len(profiles["sessions"]) == 2 and len(profiles["sessions"][0]["warmup"]) == 1
    with pytest.raises(ValueError, match="environment changed"):
        protocol.validate_run(root, manifest, {"gpu": "different"})
    changed = {**manifest, "settings": {**manifest["settings"], "warmup_frames": 2}}
    with pytest.raises(ValueError, match="fresh output"):
        runner.run(root, restored, changed, config, sources, factory=mock_factory)
    annotation = root / protocol.LABELS / Path(lock["reviewed"][0]).with_suffix(".json")
    annotation.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Dataset lock mismatch"):
        protocol.validate_run(root, manifest, environment)


def test_freeze_requires_dev_scoring_and_combines_saved_independent_sources(tools, dataset, config):
    runner, _, _ = tools
    root, results, lock = dataset
    env = {"gpu": "mock"}
    with pytest.raises(ValueError, match="frozen development plan"):
        runner.manifest_for(root, results, "v1", "retrospective", "trial", config, lock, env, None)
    active = ["v1", "v2", "v3"]
    for mode in active:
        dev, sources = runner.manifest_for(root, results, mode, "development", "trial", config, lock, env, None)
        output = runner.variant_path(results, "development", "trial", mode)
        assert runner.run(root, output, dev, config, sources, factory=mock_factory) == 3
        runner.score(root, output)
    plan = runner.freeze(root, results, "trial", config, lock, active, {"updated": "unavailable in test"})
    for mode in active:
        manifest, sources = runner.manifest_for(root, results, mode, "retrospective", "trial", config, lock, env, plan)
        output = runner.variant_path(results, "retrospective", "trial", mode)
        assert runner.run(root, output, manifest, config, sources, factory=mock_factory) == 1
    combined = runner.completed(output, lock["reviewed"][0], manifest)
    assert {row["provenance"] for row in combined["detections"]} == {"grounding_dino", "sam_mask"}
    assert combined["profile"]["peak_allocated_bytes"] is None
    assert combined["profile"]["serial_source_work_seconds"] >= combined["profile"]["total_seconds"]


def test_failed_frame_keeps_earlier_predictions_and_failure_checkpoint(tools, dataset, config, tmp_path):
    runner, protocol, _ = tools
    root, results, lock = dataset
    manifest, sources = runner.manifest_for(root, results, "updated", "development", "trial", config, lock, {}, None)

    class BrokenRuntime(MockRuntime):
        calls = 0

        def predict(self, image):
            self.calls += 1
            if self.calls == 3:
                raise QwenSceneResponseError([{"error": {"message": "malformed"}}])
            if self.calls == 4:
                raise RuntimeError("mock CUDA out of memory")
            return super().predict(image)

    output = runner.variant_path(results, "development", "trial", "updated")
    with pytest.raises(RuntimeError, match="mock CUDA out of memory"):
        runner.run(root, output, manifest, config, sources, factory=lambda *args: BrokenRuntime("updated"))
    assert protocol.read(output / "status.json")["sessions"][-1]["state"] == "failed"
    assert runner.completed(output, lock["development"][0], manifest) is not None
    assert all((output / runner.failure_file(key)).is_file() for key in lock["development"][1:])
    checkpoint = tmp_path / "failed.zip"
    assert runner.write_checkpoint(root, output, checkpoint) == 1
    restored = tmp_path / "failure-restored"
    assert runner.restore_checkpoint(root, restored, checkpoint) == 1
    assert all((restored / runner.failure_file(key)).is_file() for key in lock["development"][1:])
    assert runner.run(root, restored, manifest, config, sources, factory=mock_factory) == 3


def test_experiment_notebook_has_twelve_compilable_clean_steps():
    notebook = json.loads((ROOT / "notebooks/world01_experiments_colab.ipynb").read_bytes())
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code) == 12
    for cell in code:
        ast.parse("".join(cell["source"]))
        assert cell["execution_count"] is None and cell["outputs"] == []


def test_smoke_journals_resume_and_round_trip_separately(tools, dataset, tmp_path, monkeypatch):
    import world01_observation_smoke as smoke

    runner, protocol, experiments = tools
    root, results, lock = dataset
    runner.write_json(results / "dataset.json", lock)
    loaded = []
    adapters = []

    @contextmanager
    def runtime(root, config):
        loaded.append(object())
        yield loaded[-1], experiments.FrameProfiler(), {}

    def exercise(root, case, adapter, profiler, save):
        assert adapter._session.next_scene == adapter._session.next_item == 1
        assert adapter._session.allocate_scene().endswith("0001")
        adapters.append(adapter)
        save({"image": case})
        if case == "revisits" and len(loaded) == 1:
            raise KeyboardInterrupt
        return {"outcome": "inconclusive"}

    monkeypatch.setattr(smoke, "exercise", exercise)
    with pytest.raises(KeyboardInterrupt):
        smoke.smoke(root, results, {}, ["registration", "revisits"], runtime=runtime)
    assert adapters[0]._session.namespace != adapters[1]._session.namespace

    archive = tmp_path / "export.zip"
    runner.export(root, results, archive)
    resumed = tmp_path / "resumed"
    runner.write_json(resumed / "dataset.json", lock)
    assert smoke.restore_smoke(root, resumed, archive) == 3
    assert smoke.restore_smoke(root, resumed, archive) == 0
    assert protocol.read(resumed / "smoke/revisits/attempt-0001.json")["status"] == "interrupted"
    smoke.smoke(root, resumed, {}, ["registration", "revisits"], runtime=runtime)
    assert protocol.read(resumed / "smoke/revisits/attempt-0002.json")["status"] == "complete"
    smoke.smoke(root, resumed, {}, ["registration", "revisits"], runtime=runtime)
    assert len(loaded) == 2
    assert not (resumed / "freeze.json").exists()


def test_smoke_records_hidden_inventory_and_keeps_classical_controls_separate(tools, monkeypatch):
    pytest.importorskip("cv2")
    import world01_observation_smoke as smoke

    _, _, experiments = tools
    adapter = smoke.ModelPerceiver(identity_mode="online")
    scene = SceneAnalysis(
        view_type="puzzle", scene_description="A queens puzzle on a chessboard", foreground_objects=["chessboard"],
    )
    monkeypatch.setattr(adapter.pipeline.analyzer, "analyze", lambda image: scene)
    monkeypatch.setattr(adapter.pipeline.grounder, "ground", lambda image, prompts: ())
    events = []
    result = smoke.exercise(ROOT, "puzzle", adapter, experiments.FrameProfiler(), events.append)
    assert events[0]["status"] == "observed"
    assert not events[0]["observation"]["inventory_known"]
    assert events[0]["observation"]["puzzle_kind"] == "queens"
    assert events[0]["identity"]["inventory"]["visibility"] == "unavailable"
    assert events[0]["puzzle"]["reason"] == "occupied_queens_layout"
    assert result["checks"]["hidden_queens_inventory_safe"]
    assert result["checks"]["synthetic_sliding_control_ready"]
    assert not result["checks"]["synthetic_sliding_observation_ready"]
