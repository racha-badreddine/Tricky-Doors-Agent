import json

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.core.config import load_config
from tricky_doors.eval.id_stability import compare, from_observations, from_run
from tricky_doors.strategy.episode_log import RunRecorder


def _obs(scene, *objects, ui=()):
    hs = [{"id": i, "bbox": list(b), "kind": "unknown"} for i, b in objects]
    hs += [{"id": i, "bbox": list(b), "kind": "ui"} for i, b in ui]
    return {"scene_id": scene, "hotspots": hs}


CHEST, LAMP, RUG = (100, 100, 300, 300), (500, 100, 600, 400), (100, 600, 900, 800)


def test_same_renamed_and_unmatched():
    before = _obs("room", ("a", CHEST), ("b", LAMP), ui=[("menu", (0, 900, 100, 1000))])
    after = _obs("room", ("a", (104, 102, 304, 301)),          # same object, jittered, same id
                 ("x", LAMP),                                  # same object, new id
                 ("y", RUG),                                   # something the detector did not report before
                 ui=[("menu2", (0, 900, 100, 1000))])          # ui is ignored
    assert compare(before, after) == {"objects": 3, "same_id": 1, "renamed": 1, "unmatched": 1}


def test_only_frames_of_the_same_scene_are_compared():
    frames = [_obs("room", ("a", CHEST)), _obs("closeup", ("q", LAMP)), _obs("room", ("a", CHEST)),
              _obs("room", ("z", CHEST))]
    s = from_observations(frames)
    assert (s["frames"], s["same_id"], s["renamed"]) == (2, 1, 1)
    assert s["kept_id_rate"] == 0.5 and s["redetected_rate"] == 1.0


def _record(tmp_path, cfg_path, scenario, **perception):
    cfg = load_config(cfg_path("default"), {"device": {"options": {"scenario": scenario}},
                                            "perception": {"options": perception}, "run": {"max_steps": 20}})
    rec = RunRecorder(tmp_path / "run", cfg)
    Agent(cfg, build(cfg), recorder=rec).run()
    return rec, json.loads((rec.dir / "result.json").read_text())["id_stability"]


def test_recorder_writes_per_frame_and_run_totals(tmp_path, cfg_path):
    rec, totals = _record(tmp_path, cfg_path, "far_key")
    assert totals["frames"] > 0 and totals["renamed"] == 0 and totals["kept_id_rate"] == 1.0   # sim ids are fixed
    files = sorted((rec.dir / "observations").glob("obs_*"))
    per_frame = [json.loads(f.read_text()).get("id_stability") for f in files]
    assert any(per_frame) and per_frame[0] is None            # first sighting of a scene: nothing to compare
    assert from_run(rec.dir) == totals                         # the offline command agrees


def test_unstable_ids_show_up_as_renamed(tmp_path, cfg_path):
    _, totals = _record(tmp_path, cfg_path, "far_key", id_noise=0.6, noise_seed=1)
    assert totals["renamed"] > 0 and totals["kept_id_rate"] < 1.0
