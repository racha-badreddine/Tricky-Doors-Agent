import json

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.contracts.observation import Observation
from tricky_doors.core.config import load_config
from tricky_doors.strategy.episode_log import RunRecorder

PNG = b"\x89PNG\r\n\x1a\n" + b"fake-png-body"
JPEG = b"\xff\xd8\xff\xe0" + b"fake-jpeg-body"


def test_sim_run_is_recorded_in_its_own_folder(tmp_path, cfg_path):
    cfg = load_config(cfg_path("default"))
    rec = RunRecorder.new(tmp_path, cfg.name, cfg)
    result = Agent(cfg, build(cfg), recorder=rec).run()

    assert rec.dir.parent == tmp_path and rec.dir.name.startswith("default-")
    assert json.loads((rec.dir / "config.json").read_text())["name"] == "default"
    steps = [json.loads(line) for line in (rec.dir / "steps.jsonl").read_text().splitlines()]
    assert len(steps) == result.steps
    first = steps[0]
    for key in ("skill", "why", "eligible", "action_detail", "feedback", "rationale", "termination"):
        assert key in first
    # every step points at the observations before and after it, and those files exist
    for s in steps:
        assert (rec.dir / "observations" / f"{s['obs_before']}.json").exists()
        assert (rec.dir / "observations" / f"{s['obs_after']}.json").exists()
    done = json.loads((rec.dir / "result.json").read_text())
    assert done["solved"] is True and done["end_reason"] == "solved" and done["steps"] == result.steps
    assert (rec.dir / "memory.json").exists()


def test_screenshots_are_saved_with_the_right_extension(tmp_path):
    rec = RunRecorder(tmp_path / "run")
    obs = Observation(step=0, scene_id="room")
    png_ref = rec.observation(PNG, obs, 0.5)
    jpg_ref = rec.observation(JPEG, obs, 0.1)
    src = tmp_path / "shot.jpg"
    src.write_bytes(JPEG)
    path_ref = rec.observation(src, obs, 0.1)
    sim_ref = rec.observation({"scene": "room"}, obs, 0.0)              # simulator frame: no image

    assert (tmp_path / "run/frames/obs_0000.png").read_bytes() == PNG
    assert (tmp_path / "run/frames/obs_0001.jpg").read_bytes() == JPEG
    assert (tmp_path / "run/frames/obs_0002.jpg").read_bytes() == JPEG
    saved = json.loads((tmp_path / f"run/observations/{png_ref}.json").read_text())
    assert saved["frame"] == "frames/obs_0000.png" and saved["perception_seconds"] == 0.5
    assert saved["observation"]["scene_id"] == "room"
    assert json.loads((tmp_path / f"run/observations/{sim_ref}.json").read_text())["frame"] is None
    assert [png_ref, jpg_ref, path_ref, sim_ref] == ["obs_0000", "obs_0001", "obs_0002", "obs_0003"]


def test_frames_can_be_switched_off(tmp_path):
    rec = RunRecorder(tmp_path / "run", save_frames=False)
    rec.observation(PNG, Observation(step=0, scene_id="room"), 0.0)
    assert not (tmp_path / "run/frames").exists()
    assert "frame" not in json.loads((tmp_path / "run/observations/obs_0000.json").read_text())


def test_two_runs_in_the_same_second_get_separate_folders(tmp_path):
    assert RunRecorder.new(tmp_path, "x").dir != RunRecorder.new(tmp_path, "x").dir


def test_cli_records_a_run(tmp_path, cfg_path, monkeypatch):
    from tricky_doors.app.main import main

    monkeypatch.chdir(tmp_path)
    assert main(["--config", cfg_path("default"), "--run"]) == 0
    (run_dir,) = (tmp_path / "runs").iterdir()
    assert (run_dir / "result.json").exists()
