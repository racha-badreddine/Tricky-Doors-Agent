"""Memory -> perception: a re-detected object keeps its hotspot id (local model, remote server, bridge)."""

import json
import logging
import threading
from http.server import HTTPServer
from pathlib import Path

import pytest
from PIL import Image

from tricky_doors.app.build import build, connect_hotspot_history
from tricky_doors.contracts.observation import Hotspot, Observation
from tricky_doors.core.config import load_config
from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.perception.hotspot_history import HotspotHistoryQuery
from tricky_doors.perception.memory_history import history_input, provider, snapshot_provider
from tricky_doors.perception.remote import PerceptionService, RemotePerceiver, RemotePerceptionError, make_handler

GEOMETRY = ScreenGeometry((2400, 1080))
KITCHEN = Path(__file__).resolve().parents[2] / "fixtures/screenshots/world01/kitchen/overview/fridge_closed.jpg"
DARK_ROOM = KITCHEN.parents[2] / "living_room/overview/dark_empty_inventory.jpg"


def seen(world, scene, step, *boxes, kind="door", label="door"):
    world.update(observation=Observation(step=step, scene_id=scene, hotspots=[
        Hotspot(id=f"h{i}", bbox=b, kind=kind, label=label) for i, b in enumerate(boxes)]))


def query(scene="room", step=0):
    return HotspotHistoryQuery(scene, GEOMETRY, step)


# ------------------------------------------------------------------ memory side
def test_tracks_carry_clock_kind_label_and_only_recent_hotspots():
    w = WorldModel()
    seen(w, "room", 0, (10, 10, 50, 50), (100, 100, 150, 150))
    seen(w, "room", 1, (12, 10, 52, 50))                              # h1 not seen any more
    seen(w, "room", 2, (12, 10, 52, 50))                              # same box: clock refreshed, not repeated
    tracks = {t.id: t for t in w.hotspot_tracks("room")}
    assert tracks["h0"].boxes == [(1, (10, 10, 50, 50)), (3, (12, 10, 52, 50))]
    assert (tracks["h0"].kind, tracks["h0"].label) == ("door", "door")
    assert "h1" in tracks                                             # still within the last 3 room visits
    seen(w, "room", 3, (12, 10, 52, 50))
    assert "h1" not in {t.id for t in w.hotspot_tracks("room")}       # older than the last 3 visits: dropped
    assert w.hotspot_tracks("nowhere") == []


def test_clock_keeps_growing_across_episodes():
    w = WorldModel()
    seen(w, "room", 0, (10, 10, 50, 50))
    w.start_episode()
    seen(w, "room", 0, (10, 10, 50, 50))                              # step restarts, clock does not
    assert w.clock == 2 and w.hotspot_tracks("room")[0].boxes == [(2, (10, 10, 50, 50))]
    snap = w.hotspot_snapshot()
    assert snap["clock"] == 2 and json.loads(json.dumps(snap)) == snap


# ------------------------------------------------------------------ bridge
def test_history_input_builds_matcher_records():
    w = WorldModel()
    seen(w, "room", 0, (10, 10, 50, 50))
    seen(w, "room", 1, (14, 10, 54, 50))
    tracks = [t.model_dump(mode="json") for t in w.hotspot_tracks("room")]
    hist = history_input(query(), tracks, w.clock)
    assert hist.session_step == 3 and hist.context.scene_id == "room"
    (rec,) = hist.records
    assert rec.hotspot_id == "h0" and rec.current.bbox == (14, 10, 54, 50) and rec.current.frame.step == 2
    assert [s.bbox for s in rec.previous] == [(10, 10, 50, 50)] and rec.current.kind == "door"


def test_history_input_skips_unusable_boxes():
    off_screen = {"id": "a", "boxes": [[1, [3000, 10, 3100, 50]]]}               # another, larger device
    from_future = {"id": "b", "boxes": [[9, [10, 10, 50, 50]]]}
    no_boxes = {"id": "c", "boxes": []}
    assert history_input(query(), [off_screen, from_future, no_boxes], clock=2) is None
    mixed = {"id": "d", "kind": "item", "boxes": [[1, [3000, 10, 3100, 50]], [2, [10, 10, 50, 50]]]}
    (rec,) = history_input(query(), [mixed], clock=2).records
    assert rec.previous == () and rec.current.kind == "item"


def test_provider_and_snapshot_provider_agree():
    w = WorldModel()
    seen(w, "room", 0, (10, 10, 50, 50))
    seen(w, "hall", 1, (500, 500, 600, 600))
    local = provider(lambda sid: ([t.model_dump(mode="json") for t in w.hotspot_tracks(sid)], w.clock))
    remote = snapshot_provider(json.loads(json.dumps(w.hotspot_snapshot())))
    for scene in ("room", "hall", "nowhere"):
        assert local(query(scene)) == remote(query(scene))
    assert remote(query("nowhere")) is None and provider(lambda sid: None)(query()) is None


def test_build_wires_only_perceivers_that_have_a_hook(cfg_path):
    parts = build(load_config(cfg_path("default")))                   # sim perceiver: no hook
    assert not hasattr(parts.perceiver, "hotspot_history_provider")

    class Local:
        hotspot_history_provider = None

    class Remote:
        hotspot_history_source = None
        hotspot_history_provider = None                               # a remote client never gets a provider

    w = WorldModel()
    local, remote = Local(), Remote()
    connect_hotspot_history(local, w)
    connect_hotspot_history(remote, w)
    assert callable(local.hotspot_history_provider)
    assert remote.hotspot_history_source == w.hotspot_snapshot and remote.hotspot_history_provider is None


# ------------------------------------------------------------------ remote server
class HistoryModel:
    """Fake server-side perceiver: records which history it was given."""

    def __init__(self):
        self.hotspot_history_provider, self.pipeline, self.histories = None, object(), []

    def observe(self, frame, step):
        p = self.hotspot_history_provider
        self.histories.append(p(query("room")) if p else None)
        return Observation(step=step, scene_id="room", hotspots=[Hotspot(id="h0", bbox=(10, 10, 50, 50))])


@pytest.fixture
def remote():
    servers = []

    def start(factory=HistoryModel):
        service = PerceptionService(factory, "t", "test")
        httpd = HTTPServer(("127.0.0.1", 0), make_handler(service))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return service, RemotePerceiver(url=f"http://127.0.0.1:{httpd.server_address[1]}", token="t")

    yield start
    for httpd in servers:
        httpd.shutdown()


def test_remote_server_gets_memory_history(remote):
    service, client = remote()
    w = WorldModel()
    connect_hotspot_history(client, w)
    sent = []
    real = client._request
    client._request = lambda method, path, body=None: (sent.append(path), real(method, path, body))[1]
    w.update(observation=client.observe(b"frame", 0))
    w.update(observation=client.observe(b"frame", 1))
    w.update(observation=client.observe(b"frame", 2))
    model = service.perceiver
    assert model.histories[0] is None                                 # nothing remembered yet
    assert model.histories[1].records[0].hotspot_id == "h0" and model.histories[1].session_step == 2
    assert sent.count("/history") == 3                                # empty, then each new clock
    client.observe(b"frame", 3)
    assert sent.count("/history") == 3 + 1


def test_unchanged_history_is_not_sent_again(remote):
    _, client = remote()
    client.hotspot_history_source = lambda: {"clock": 0, "scenes": {}}
    sent = []
    real = client._request
    client._request = lambda method, path, body=None: (sent.append(path), real(method, path, body))[1]
    client.observe(b"a", 0)
    client.observe(b"b", 1)
    assert sent.count("/history") == 1


def test_older_server_without_history_is_tolerated(remote, caplog):
    _, client = remote()
    client.hotspot_history_source = lambda: {"clock": 0, "scenes": {}}
    real = client._request

    def old_server(method, path, body=None):
        if path == "/history":
            raise RemotePerceptionError("server answered 404: not found", 404)
        return real(method, path, body)

    client._request = old_server
    with caplog.at_level(logging.WARNING, logger="tricky_doors.perception.remote"):
        assert client.observe(b"a", 0).scene_id == "room"
        assert client.observe(b"b", 1).scene_id == "room"
    assert sum("no /history endpoint" in r.getMessage() for r in caplog.records) == 1


def test_server_rejects_bad_history_and_reset_forgets_it(remote):
    service, client = remote()
    with pytest.raises(RemotePerceptionError) as e:
        client._request("POST", "/history", b"[1, 2]")
    assert e.value.status == 400
    client._request("POST", "/history", json.dumps({"clock": 1, "scenes": {"room": []}}).encode())
    assert service.history is not None
    service.reset()
    assert service.history is None


# ------------------------------------------------------------------ real model perceiver (fake backends)
@pytest.fixture
def model_perceiver(cfg_path, monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    from tricky_doors.perception import model_observe
    from tricky_doors.perception.model_backend import Detection
    from tricky_doors.perception.scene_analysis import SceneAnalysis

    boxes = {"door": (400, 200, 600, 400)}
    scene = SceneAnalysis(scene_description="Visible game screenshot.", view_type="room",
                          foreground_region=None, foreground_objects=["door"])
    monkeypatch.setattr(model_observe.QwenSceneAnalyzer, "analyze", lambda self, image: scene)
    monkeypatch.setattr(model_observe.GroundingDinoBackend, "ground", lambda self, image, prompts: (
        Detection("door", boxes["door"], 0.9, "door"),) if "door" in prompts else ())

    def make(feed=True):
        cfg = load_config(cfg_path("model_perception"), {"memory": {"feed_perception": feed}})
        return build(cfg), boxes

    return make


def _door(obs):
    return next(h for h in obs.hotspots if h.kind == "door")


def test_model_perceiver_keeps_the_id_of_a_jittered_object(model_perceiver):
    parts, boxes = model_perceiver(feed=True)
    p, w = parts.perceiver, parts.world
    first = p.observe(KITCHEN, 0)
    w.update(observation=first)
    boxes["door"] = (412, 206, 611, 405)                              # the detector box moved a little
    second = p.observe(KITCHEN, 1)
    w.update(observation=second)
    assert second.scene_id == first.scene_id
    assert _door(second).id == _door(first).id and _door(second).bbox == (412, 206, 611, 405)
    assert p.last_hotspot_match.frame.step == w.clock                 # perceived as memory's next observation
    assert w.box_history(_door(first).id).recent == [_door(first).bbox, _door(second).bbox]
    w.start_episode()                                                 # a new episode in the same room
    boxes["door"] = (405, 203, 606, 402)
    assert _door(p.observe(KITCHEN, 0)).id == _door(first).id


def test_without_memory_the_jittered_object_gets_a_new_id(model_perceiver):
    parts, boxes = model_perceiver(feed=False)
    p, w = parts.perceiver, parts.world
    assert p.hotspot_history_provider is None
    first = p.observe(KITCHEN, 0)
    w.update(observation=first)
    boxes["door"] = (412, 206, 611, 405)
    assert _door(p.observe(KITCHEN, 1)).id != _door(first).id         # the problem seen on the phone


@pytest.mark.parametrize("over_http", [False, True], ids=["local", "remote"])
def test_history_with_hybrid_reuse_and_filters(over_http, remote, monkeypatch):
    pytest.importorskip("cv2")
    from tricky_doors.perception.grounding_dino import GroundingDinoBackend
    from tricky_doors.perception.model_backend import Detection
    from tricky_doors.perception.model_observe import ModelPerceiver, QwenSceneAnalyzer
    from tricky_doors.perception.scene_analysis import SceneAnalysis

    door = (400, 200, 600, 400)
    tiny = (650, 200, 654, 209)
    hint_counter = (1987, 967, 2087, 1045)
    room = SceneAnalysis(view_type="room", scene_description="A room with a door.", foreground_objects=["door"])

    def ground(self, image, prompts, **settings):
        return tuple(Detection("door", box, 0.9, "door") for box in (door, tiny, hint_counter))

    def factory():
        return ModelPerceiver(inference_mode="hybrid", prediction_reuse="exact", box_filter={"enabled": True},
                              hud_filter={"enabled": True})

    monkeypatch.setattr(QwenSceneAnalyzer, "analyze", lambda self, image: room)
    monkeypatch.setattr(GroundingDinoBackend, "ground", ground)
    service, perceiver = remote(factory) if over_http else (None, factory())
    world = WorldModel()
    connect_hotspot_history(perceiver, world)

    with Image.open(KITCHEN) as original:
        kitchen = original.convert("RGB").resize((2340, 1080))
    with Image.open(DARK_ROOM) as original:
        other_room = original.convert("RGB").resize(kitchen.size)
    changed = kitchen.copy()
    changed.putpixel((490, 260), (255, 0, 255))

    first = perceiver.observe(kitchen, 0)
    assert perceiver.last_inference["path"] == "qwen_dino"
    original_door = _door(first)
    stale = [
        Hotspot(id="tiny", bbox=tiny, kind="door", label="door"),
        Hotspot(id="old-hint-counter", bbox=hint_counter, kind="door", label="door"),
    ]
    world.update(observation=first.model_copy(update={"hotspots": [*first.hotspots, *stale]}))
    door = (412, 206, 611, 405)

    second = perceiver.observe(changed, 1)
    assert second.scene_id == first.scene_id and second.inventory == first.inventory
    stats = perceiver.last_inference
    assert stats["path"] == "generic_dino" and stats["qwen_seconds"] == 0 < stats["dino_seconds"]
    assert stats["box_filter"]["decisions"][0]["reason"] == "below_minimum_edges"
    assert stats["hud_history"]["rejections"][0]["hotspot_id"] == "old-hint-counter"
    assert [(h.id, h.bbox) for h in second.hotspots if h.kind != "ui"] == [(original_door.id, door)]
    world.update(observation=second)

    repeated = perceiver.observe(changed, 2)
    assert repeated == second.model_copy(update={"step": 2})
    assert perceiver.last_inference["path"] == "cache_hit"
    assert perceiver.last_inference["box_filter"]["reused"] and perceiver.last_inference["hud_filter"]["reused"]
    assert perceiver.last_inference["dino_seconds"] == perceiver.last_inference["qwen_seconds"] == 0
    world.update(observation=repeated)

    away = perceiver.observe(other_room, 3)
    assert away.scene_id != first.scene_id
    world.update(observation=away)
    revisit = perceiver.observe(changed, 4)
    assert revisit == second.model_copy(update={"step": 4})
    assert perceiver.last_inference["path"] == "generic_dino"

    if service is None:
        fresh = factory()
        connect_hotspot_history(fresh, world)
    else:
        assert service.history["scenes"][first.scene_id]
        loaded = service.perceiver.pipeline
        fresh = RemotePerceiver(url=perceiver.url, token="t")
    after_reset = fresh.observe(changed, 0)
    assert after_reset.scene_id not in {first.scene_id, away.scene_id}
    assert _door(after_reset).id != original_door.id
    assert fresh.last_prediction_reuse["reason"] == "empty_cache"
    assert fresh.last_inference["reason"] == "new_scene"
    if service is not None:
        assert service.history is None and service.perceiver.pipeline is loaded
