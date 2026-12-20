"""A Colab restart in the middle of a run (20 Dec run 190208 stopped at step 153): the run waits, moves to the
new server written to the switch file, and gives it the identity session it kept, so rooms and items keep IDs."""

import json
import threading
from http.server import HTTPServer
from pathlib import Path

import pytest

from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.perception.remote import PerceptionService, RemotePerceiver, make_handler

KITCHEN = Path(__file__).resolve().parents[2] / "fixtures/screenshots/world01/kitchen/overview/fridge_closed.jpg"


class CountingModel:
    """Fake server perceiver with an identity session: every frame is a new scene id from a counter."""

    def __init__(self):
        self.pipeline, self.next_scene, self.hotspot_history_provider = object(), 1, None

    def observe(self, frame, step):
        scene = f"scene_{self.next_scene:04d}"
        self.next_scene += 1
        return Observation(step=step, scene_id=scene, hotspots=[Hotspot(id="h0", bbox=(10, 10, 50, 50))],
                           inventory=[InventoryItem(id="item_0001", xy=(751, 993))])

    def export_identity(self):
        return {"version": 1, "next_scene": self.next_scene}

    def import_identity(self, payload):
        self.next_scene = payload["next_scene"]


@pytest.fixture
def servers():
    started = []

    def start():
        service = PerceptionService(CountingModel, "t", "test")
        httpd = HTTPServer(("127.0.0.1", 0), make_handler(service))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        started.append(httpd)
        return service, httpd, f"http://127.0.0.1:{httpd.server_address[1]}"

    yield start
    for httpd in started:
        try:
            httpd.shutdown()
        except Exception:  # noqa: BLE001
            pass


def test_the_session_is_fetched_only_when_it_changed_and_kept_in_the_run_folder(servers, tmp_path, monkeypatch):
    monkeypatch.setenv("TD_PERCEPTION_SWITCH", str(tmp_path / "switch.txt"))
    service, _, url = servers()
    client = RemotePerceiver(url=url, token="t", url_env="")
    client.session_file = tmp_path / "perception_session.json"
    sent = []
    real = client._request
    client._request = lambda method, path, body=None: (sent.append(path), real(method, path, body))[1]
    client.observe(b"frame", 0)
    client.observe(b"frame", 1)
    assert json.loads(client.session_file.read_text())["next_scene"] == 3
    assert sent.count("/session/export") == 2
    hashes = client._session_hash
    service.perceiver.next_scene = 3                                  # nothing new: only the hash comes back
    assert service.export_session(hashes) == {"hash": hashes, "unchanged": True}


def test_a_run_moves_to_a_restarted_server_and_keeps_its_ids(servers, tmp_path, monkeypatch):
    switch = tmp_path / "switch.txt"
    monkeypatch.setenv("TD_PERCEPTION_SWITCH", str(switch))
    _, old, url = servers()
    client = RemotePerceiver(url=url, token="t", url_env="", reconnect_s=20, reconnect_wait_s=0.05)
    assert [client.observe(b"frame", s).scene_id for s in (0, 1)] == ["scene_0001", "scene_0002"]
    old.shutdown()
    old.server_close()                                                # Colab is gone
    new_service, _, new_url = servers()                               # Colab restarted: a new URL and token
    new_service.token = "t2"

    def write_switch():
        switch.write_text(f"{new_url}\nt2\n", encoding="utf-8")       # remote switch --url ... --token ...

    threading.Timer(0.3, write_switch).start()
    obs = client.observe(b"frame", 2)
    assert client.url == new_url and client.token == "t2"
    assert obs.scene_id == "scene_0003"                               # the old server's counter, not scene_0001


def test_an_old_switch_file_is_not_followed(tmp_path, monkeypatch):
    switch = tmp_path / "switch.txt"
    switch.write_text("https://old.trycloudflare.com\nold\n", encoding="utf-8")
    monkeypatch.setenv("TD_PERCEPTION_SWITCH", str(switch))
    client = RemotePerceiver(url="https://now.trycloudflare.com", token="now", url_env="")
    assert not client._check_switch() and client.url == "https://now.trycloudflare.com"


def test_the_switch_command_writes_url_and_token(tmp_path, monkeypatch):
    from tricky_doors.perception.remote import main

    switch = tmp_path / "switch.txt"
    monkeypatch.setenv("TD_PERCEPTION_SWITCH", str(switch))
    assert main(["switch", "--url", "https://new.trycloudflare.com/", "--token", "abc"]) == 0
    assert switch.read_text().splitlines() == ["https://new.trycloudflare.com", "abc"]


def test_identity_session_round_trip():
    from tricky_doors.perception.identity_session import OnlineIdentitySession

    session = OnlineIdentitySession()
    first = session.allocate_scene()
    session.allocate_item()
    again = OnlineIdentitySession.from_payload(json.loads(json.dumps(session.to_payload())))
    assert again.namespace == session.namespace and again.allocate_scene() != first
    assert (again.next_scene, again.next_item) == (3, 2)


def test_a_new_model_perceiver_with_the_imported_session_gives_the_same_room_id(cfg_path, monkeypatch):
    pytest.importorskip("cv2")
    from tricky_doors.app.build import build
    from tricky_doors.core.config import load_config
    from tricky_doors.perception import model_observe
    from tricky_doors.perception.model_backend import Detection
    from tricky_doors.perception.scene_analysis import SceneAnalysis

    scene = SceneAnalysis(scene_description="Visible game screenshot.", view_type="room",
                          foreground_region=None, foreground_objects=["door"])
    monkeypatch.setattr(model_observe.QwenSceneAnalyzer, "analyze", lambda self, image: scene)
    monkeypatch.setattr(model_observe.GroundingDinoBackend, "ground", lambda self, image, prompts: (
        Detection("door", (400, 200, 600, 400), 0.9, "door"),) if "door" in prompts else ())
    cfg = load_config(cfg_path("model_perception"))
    old = build(cfg).perceiver
    first = old.observe(KITCHEN.read_bytes(), 0)
    payload = json.loads(json.dumps(old.export_identity()))           # as it travels to the laptop and back
    fresh = build(cfg).perceiver
    assert fresh.observe(KITCHEN.read_bytes(), 0).scene_id != first.scene_id      # a restart, nothing kept
    fresh = build(cfg).perceiver
    fresh.import_identity(payload)
    assert fresh.observe(KITCHEN.read_bytes(), 1).scene_id == first.scene_id
