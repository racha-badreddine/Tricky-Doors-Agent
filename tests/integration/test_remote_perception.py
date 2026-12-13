"""Remote perception over real HTTP: the server runs a perceiver, the agent uses it through `kind: remote`."""

import json
import threading
from http.server import HTTPServer

import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.contracts.observation import Hotspot, Observation
from tricky_doors.core.config import load_config
from tricky_doors.perception.remote import (
    PerceptionService,
    RemotePerceiver,
    RemotePerceptionError,
    make_handler,
)
from tricky_doors.strategy.episode_log import RunRecorder

TOKEN = "test-token"


class FakeModel:
    """Stands in for Qwen + DINO: one room with two objects; counts what it saw."""

    instances = 0

    def __init__(self, fail=False):
        FakeModel.instances += 1
        self.fail, self.seen, self.pipeline = fail, [], object()

    def observe(self, frame, step):
        assert isinstance(frame, bytes)
        self.seen.append((len(frame), step))
        if self.fail:
            raise RuntimeError("Scene identification abstained: unknown")
        return Observation(step=step, scene_id="room", source="fake", hotspots=[
            Hotspot(id="drawer", bbox=(100, 100, 200, 200), kind="container"),
            Hotspot(id="lamp", bbox=(300, 100, 400, 200))])


@pytest.fixture
def server():
    started = []

    def start(fail=False):
        service = PerceptionService(lambda: FakeModel(fail), TOKEN, "fake")
        httpd = HTTPServer(("127.0.0.1", 0), make_handler(service))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        started.append(httpd)
        return service, f"http://127.0.0.1:{httpd.server_address[1]}"

    yield start
    for httpd in started:
        httpd.shutdown()


def test_observation_round_trip(server):
    service, url = server()
    client = RemotePerceiver(url=url, token=TOKEN)
    obs = client.observe(b"\x89PNG fake screenshot", 7)
    assert obs.scene_id == "room" and [h.id for h in obs.hotspots] == ["drawer", "lamp"] and obs.step == 7
    assert service.perceiver.seen == [(20, 7)] and client.last_seconds is not None
    assert client.health()["requests"] == 1


def test_first_frame_resets_identities_but_keeps_the_models(server):
    service, url = server()
    loaded = service.perceiver.pipeline
    client = RemotePerceiver(url=url, token=TOKEN)
    client.observe(b"a", 0)
    first = service.perceiver
    client.observe(b"b", 1)
    assert service.perceiver is first                     # reset only once per run
    assert first.pipeline is loaded                       # models were not reloaded


def test_wrong_token_and_unreachable_server(server):
    _, url = server()
    with pytest.raises(RemotePerceptionError, match="401"):
        RemotePerceiver(url=url, token="wrong").observe(b"x", 0)
    with pytest.raises(RemotePerceptionError, match="no token"):
        RemotePerceiver(url=url, token="", token_env="TD_UNSET_FOR_TEST").observe(b"x", 0)
    with pytest.raises(RemotePerceptionError, match="cannot reach"):
        RemotePerceiver(url="http://127.0.0.1:9", token=TOKEN, timeout=2).observe(b"x", 0)


def test_server_side_failure_reaches_the_client(server):
    _, url = server(fail=True)
    with pytest.raises(RemotePerceptionError, match="422: RuntimeError: Scene identification abstained"):
        RemotePerceiver(url=url, token=TOKEN).observe(b"x", 0)


def _replay_config(tmp_path, url, cfg_path):
    image = pytest.importorskip("PIL.Image")
    folder = tmp_path / "shots"
    folder.mkdir()
    for i in range(4):
        image.new("RGB", (1600, 720), (i * 40, 80, 120)).save(folder / f"{i}.png")
    return load_config(cfg_path("default"), {
        "device": {"kind": "replay", "options": {"_replace": True, "folder": str(folder)}},
        "perception": {"kind": "remote", "options": {"url": url, "token": TOKEN}},
        "plugins": ["tricky_doors.perception.remote"],
        "run": {"max_steps": 3, "perception_retry_wait_s": 0},
    })


def test_agent_plays_through_the_remote_perceiver(tmp_path, server, cfg_path):
    service, url = server()
    cfg = _replay_config(tmp_path, url, cfg_path)
    parts = build(cfg)
    rec = RunRecorder(tmp_path / "run", cfg)
    result = Agent(cfg, parts, recorder=rec).run()
    assert result.steps == 3 and len(parts.device.taps) == 3     # real taps from remote observations
    assert parts.device.taps[0] == (150, 150)                     # the drawer's centre, from the server
    assert len(service.perceiver.seen) == 4                       # start + one frame after each tap
    assert (rec.dir / "frames" / "obs_0000.png").exists()        # screenshots still recorded locally


def test_agent_ends_cleanly_when_the_server_keeps_failing(tmp_path, server, cfg_path):
    _, url = server(fail=True)
    cfg = _replay_config(tmp_path, url, cfg_path)
    rec = RunRecorder(tmp_path / "run", cfg)
    result = Agent(cfg, build(cfg), recorder=rec).run()
    assert result.steps == 0
    reason = json.loads((rec.dir / "result.json").read_text())["end_reason"]
    assert reason.startswith("perception_failed") and "abstained" in reason


def test_server_needs_a_real_perceiver_config(cfg_path):
    from tricky_doors.perception.remote import build_perceiver

    with pytest.raises(ValueError, match="not 'remote'"):
        build_perceiver(cfg_path("colab_perception"))


def test_colab_notebook_is_valid_and_its_paths_exist():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    nb = json.loads((root / "notebooks/colab_perception_server.ipynb").read_text(encoding="utf-8"))
    source = "".join("".join(c["source"]) for c in nb["cells"])
    for path in ("configs/model_perception.yaml", "fixtures/screenshots/world01/kitchen/microwave/door_closed.jpg"):
        assert path in source and (root / path).exists(), path
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":           # every code cell is valid Python once Colab's ! and % lines are removed
            lines = [ln for ln in "".join(cell["source"]).splitlines() if not ln.lstrip().startswith(("!", "%"))]
            compile("\n".join(lines), "cell", "exec")
