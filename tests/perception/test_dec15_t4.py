import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from PIL import Image

from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.two_stage import GroundedObject


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("dec15_t4")


def test_resume_skips_completed_cases_and_rejects_another_bundle(runner, monkeypatch, tmp_path):
    identity = {"bundle_sha256": "verified", "gpu": "T4"}
    checkpoint = runner.Checkpoint(tmp_path / "first.json", identity)
    session = object.__new__(runner.GroundingSession)
    session.pipeline = object()
    session.cuda = SimpleNamespace(synchronize=lambda: None)
    session.memory = None
    evaluate = Mock(side_effect=lambda pipeline, row, *args: {"case": row["id"]})
    monkeypatch.setattr(runner, "evaluate_recording", evaluate)
    cases = [{"id": f"B:{i}", "key_visibility": "clear"} for i in (0, 1, 2)]
    assert session.run(cases, ("key",), checkpoint, "grounding", 1) == (1, 3)
    partial = tmp_path / "partial.zip"
    with ZipFile(partial, "w") as archive:
        archive.write(checkpoint.path, "checkpoint.json")
    restored = runner.Checkpoint(tmp_path / "restored.json", identity)
    restored.restore(partial)
    assert session.run(cases, ("key",), restored, "grounding", 3) == (3, 3)
    assert [call.args[1]["id"] for call in evaluate.call_args_list] == ["B:0", "B:1", "B:2"]
    incompatible = runner.Checkpoint(tmp_path / "incompatible.json", {**identity, "bundle_sha256": "other"})
    with pytest.raises(ValueError, match="does not match"):
        incompatible.restore(partial)


def test_export_separates_presence_absence_and_occlusion(runner, tmp_path):
    evaluation = importlib.import_module("evaluate_collectible_recovery")
    frame = tmp_path / "recordings" / "frame.png"
    frame.parent.mkdir()
    Image.new("RGB", (200, 100)).save(frame)
    box = (30, 30, 60, 55)
    target = ScreenGeometry((200, 100), box)
    hit = GroundedObject("key", box, 0.9)
    false = GroundedObject("key", (110, 10, 135, 25), 0.5)
    shared = {"image": "frame.png", "puzzle_replay": False, "visible_key_fragment_bbox": None}
    cases = [
        {**shared, "id": "B:clear", "four_way": True, "key_visibility": "clear",
         "collectibles": [{"label": "key", "bbox": box}]},
        {**shared, "id": "B:absent", "four_way": True, "key_visibility": "absent", "collectibles": []},
        {**shared, "id": "C:occluded", "four_way": False, "key_visibility": "occluded",
         "collectibles": [], "visible_key_fragment_bbox": box},
    ]
    (frame.parent / "manifest.json").write_text(json.dumps(
        {"schema_version": 1, "query_labels": ["key"], "cases": cases},
    ), encoding="utf-8")
    checkpoint = runner.Checkpoint(tmp_path / "checkpoint.json", {"bundle_sha256": "verified"})
    for case, content, targets in zip(cases, ([hit, false], [], [hit]), ((target,), (), None), strict=True):
        score = evaluation.score(content, ("key",), targets, 1.0)
        arm = {**score, "calls": {"qwen_generations": 1, "dino_batches": 0},
               "gpu_peak_bytes": {"allocated": 123, "reserved": 456}}
        visibility = case["key_visibility"]
        result = {"target_bboxes": [box] if visibility == "clear" else [], "key_visibility": visibility,
                  **{name: arm for name in runner.ARMS}}
        checkpoint.done("occlusion" if targets is None else "grounding", case["id"], result)
    destination = tmp_path / "review.zip"
    runner.export(checkpoint, tmp_path, destination)
    with ZipFile(destination) as archive:
        report = {row["cohort"]: row for row in json.loads(archive.read("metrics.json")) if row["arm"] == "direct_qwen"}
        assert "review/B-clear.png" in archive.namelist()
        assert "review/C-occluded.png" in archive.namelist()
    assert report["clear_key"]["top_ranked_tap_accuracy"] == report["clear_key"]["collectible_recall"] == 1
    assert report["clear_key"]["false_actionable_key_detections"] == 1
    assert report["key_absent"]["correct_abstention"] == 1
    assert report["occluded_key"]["occlusion_key_candidates"] == 1
    assert report["occluded_key"]["correct_abstention"] is None
    assert report["clear_key"]["peak_reserved_bytes"] == 456
