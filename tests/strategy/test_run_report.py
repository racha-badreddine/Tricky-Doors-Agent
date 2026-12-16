"""Run logs hold what is needed to analyse a run, and run_report turns them into a report."""

import json

from tricky_doors.contracts.observation import Hotspot, Observation
from tricky_doors.eval.run_report import compare, failure_cause, load_run, main, report, summarize_run
from tricky_doors.strategy.episode_log import RunRecorder


def test_cli_run_records_meta_details_and_a_report(tmp_path, cfg_path, monkeypatch):
    from tricky_doors.app.main import main as cli

    monkeypatch.chdir(tmp_path)
    assert cli(["--config", cfg_path("default"), "--run", "--note", "baseline before fix"]) == 0
    (run_dir,) = (tmp_path / "runs").iterdir()
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["note"] == "baseline before fix" and "git_commit" in meta and meta["device"] == "sim"
    steps = [json.loads(line) for line in (run_dir / "steps.jsonl").read_text().splitlines()]
    acted = [s for s in steps if "changed" in s]
    first = acted[0]
    assert first["trigger"] == "start" and first["sent"] and set(first["timing"]) == {"decide_s", "act_s", "perceive_s"}
    assert first["target"]["id"] and "label" in first["target"] and first["scene_before"]
    obs = json.loads((run_dir / "observations" / "obs_0001.json").read_text())
    assert obs["step"] == 1 and "capture_seconds" in obs and "t" in obs
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["outcome"]["solved"] is True and summary["note"] == "baseline before fix"
    assert summary["progress"]["items_gained"] or summary["progress"]["scene_changes"]
    report_md = (run_dir / "report.md").read_text()
    assert report_md.startswith(f"# Run {run_dir.name}")
    page = (run_dir / "replay.html").read_text(encoding="utf-8")              # decision viewer, next to the logs
    assert page.startswith("<!DOCTYPE html>") and page.count("<section ") == len(acted)
    assert "Decision viewer: [replay.html](replay.html)" in report_md


def test_a_failing_decision_viewer_does_not_break_the_run(tmp_path, cfg_path, monkeypatch, capsys):
    from tricky_doors.app.main import main as cli

    def boom(*a, **k):
        raise RuntimeError("viewer broke")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("tricky_doors.sim.replay.replay_run", boom)
    assert cli(["--config", cfg_path("default"), "--run"]) == 0
    out = capsys.readouterr().out
    assert "decision viewer failed: viewer broke" in out and "report:" in out
    (run_dir,) = (tmp_path / "runs").iterdir()
    assert (run_dir / "report.md").exists() and not (run_dir / "replay.html").exists()


def _fake_run(tmp_path, name="run"):
    rec = RunRecorder(tmp_path / name, {"name": "colab_perception", "device": {"kind": "android"}})
    rec.meta(note="phone, level 1")
    room = Observation(step=0, scene_id="room", hotspots=[Hotspot(id="h1", bbox=(0, 0, 10, 10), label="lamp"),
                                                          Hotspot(id="h2", bbox=(20, 0, 30, 10), label="door")])
    rec.observation(None, room, 40.0, extra={"server_seconds": 35.0, "capture_seconds": 1.0},
                    prediction_reuse={"outcome": "miss", "reason": "first_frame"},
                    inference={"path": "qwen_dino", "reason": "new_scene", "qwen_seconds": 30.0, "dino_seconds": 5.0,
                               "box_filter": {"input_count": 12, "output_count": 9}})
    rec.failure(None, "RemotePerceptionError: cannot reach perception server at x: answered 530", 120.0, 1, 1)
    for step in (1, 2, 3):                                  # the lamp, three times, nothing happens
        ref = rec.observation(None, room, 2.0, prediction_reuse={"outcome": "hit", "reason": "exact"},
                              inference={"path": "cache_hit", "reason": "exact"})
        rec.write(step=step, skill="explore", action="tap h1", changed=False, termination="continue",
                  action_detail={"kind": "tap", "target": "h1"}, target={"id": "h1", "label": "lamp"},
                  feedback={"scene_before": "room", "scene_after": "room"}, obs_after=ref,
                  timing={"decide_s": 0.1, "act_s": 0.5, "perceive_s": 40.0}, trigger="new_info", t=40.0 * step)
    rec.write(step=4, skill="investigate", action="tap h2", changed=True, termination="done",
              action_detail={"kind": "tap", "target": "h2"}, target={"id": "h2", "label": "door"},
              feedback={"scene_before": "room", "scene_after": "hall", "gained_items": ["key"]}, trigger="stuck")
    rec.finish({"solved": False, "steps": 4, "taps": 4}, reason="max_steps")
    return rec.dir


def test_summary_finds_failures_loops_and_progress(tmp_path):
    s = summarize_run(load_run(_fake_run(tmp_path)))
    assert s["note"] == "phone, level 1" and s["outcome"]["end_reason"] == "max_steps"
    assert s["perception"]["failures_by_cause"] == {"server unreachable (network / tunnel / Colab)": 1}
    assert s["time"]["server_model_s"]["mean"] == 35.0
    assert s["effect"]["loops"] == [{"scene": "room", "target": "lamp [h1]", "taps": 3}]
    assert s["effect"]["changed"] == 1 and s["decisions"]["triggers"] == {"new_info": 3, "stuck": 1}
    assert s["decisions"]["skills"]["investigate"]["done"] == 1
    assert s["progress"]["scene_changes"][0]["to"] == "hall"
    assert s["progress"]["items_gained"] == [{"step": 4, "item": "key", "via": "door [h2]"}]
    m = s["perception"]["model"]
    assert m["reuse"] == {"miss": 1, "hit": 3} and m["paths"] == {"qwen_dino": 1, "cache_hit": 3}
    assert m["perception_s_by_path"]["cache_hit"]["mean"] == 2.0 and m["box_filter"] == {"in": 12, "out": 9}


def test_report_files_and_comparison(tmp_path, capsys):
    a, b = _fake_run(tmp_path, "a"), _fake_run(tmp_path, "b")
    summary, text = report(a)
    assert "loops" in text and "server unreachable" in text and "now in hall +key" in text
    assert "perception per frame on cache_hit" in text and "box filter kept 9 of 12" in text
    assert (a / "report.md").exists() and (a / "summary.json").exists()
    assert main([str(a), str(b), str(tmp_path / "missing")]) == 0
    assert "# Comparison" in capsys.readouterr().out
    assert compare([summary]).count("\n") == 3


def test_failure_causes():
    assert failure_cause("server answered 401: wrong token").startswith("token")
    assert failure_cause("server answered 422: RuntimeError: Scene identification abstained") == "scene not recognised"
    assert failure_cause("server answered 422: ValueError: boom") == "perception failed on the frame"
    assert failure_cause("CalledProcessError: adb exec-out screencap") == "screenshot (adb) failed"
