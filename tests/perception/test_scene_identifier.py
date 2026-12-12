"""Exercise scene identity using synthetic frames and a real CPU registry."""

from __future__ import annotations

from io import BytesIO

import pytest
from PIL import Image

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from tricky_doors.perception.identity_session import OnlineIdentitySession  # noqa: E402
from tricky_doors.perception.scene_identifier import SceneIdentifier  # noqa: E402


def room(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frame = np.full((144, 320, 3), 35, dtype=np.uint8)
    for _ in range(60):
        x, y = map(int, rng.integers((0, 0), (320, 120)))
        color = tuple(map(int, rng.integers(50, 255, size=3)))
        cv2.rectangle(frame, (x, y), (x + 14, y + 10), color, thickness=-1)
    return frame


@pytest.fixture
def identifier():
    return SceneIdentifier()


def test_unpopulated_registry_abstains(identifier):
    result = identifier.identify(room(1))
    assert result.status == "empty_registry"
    assert result.scene_id is None
    assert result.candidates == ()


def test_revisit_survives_object_collection_and_lighting_change(identifier):
    frame = room(1)
    scene_id = identifier.register(frame)
    revisit = cv2.convertScaleAbs(frame, alpha=0.57, beta=14)
    revisit[42:60, 135:159] = (19, 19, 19)
    assert identifier.identify(frame).scene_id == scene_id
    assert identifier.identify(revisit).scene_id == scene_id


def test_inventory_changes_do_not_change_id(identifier):
    frame = room(1)
    identifier.register(frame, "room")
    changed = frame.copy()
    changed[125:143, 48:246] = room(2)[8:26, 48:246]
    assert identifier.identify(changed).scene_id == "room"


def test_fixed_hud_changes_do_not_change_id(identifier):
    frame = room(1)
    identifier.register(frame, "room")
    changed = frame.copy()
    changed[:8, 291:319] = 255
    changed[127:, 10:40] = 243
    changed[127:, 268:315] = 251
    assert identifier.identify(changed).scene_id == "room"


def test_different_rooms_are_separate_and_unseen_room_abstains(identifier):
    first, second = room(1), room(2)
    identifier.register(first, "first")
    assert identifier.identify(second).status == "unknown"
    identifier.register(second, "second")
    assert identifier.identify(first).scene_id == "first"
    assert identifier.identify(second).scene_id == "second"


def test_zoomed_view_has_a_separate_id(identifier):
    overview = room(1)
    close_up = cv2.resize(overview[25:97, 80:240], (320, 144), interpolation=cv2.INTER_LINEAR)
    identifier.register(overview, "overview")
    assert identifier.identify(close_up).status == "unknown"
    identifier.register(close_up, "close-up")
    assert identifier.identify(overview).scene_id == "overview"
    assert identifier.identify(close_up).scene_id == "close-up"


def test_ambiguous_match_preserves_candidates_and_returns_no_id(identifier):
    reference = room(1)
    identifier.register(reference, "first")
    identifier.register(reference, "second")
    result = identifier.identify(reference)
    assert result.status == "ambiguous"
    assert result.scene_id is None
    assert [candidate.scene_id for candidate in result.candidates] == ["first", "second"]
    assert result.candidates[0].similarity == result.candidates[1].similarity


def test_registry_round_trip_preserves_generated_id_and_multiple_exemplars(identifier, tmp_path):
    first, variant = room(1), room(2)
    scene_id = identifier.register(first)
    identifier.register(variant, scene_id)
    path = tmp_path / "scenes.json"
    identifier.save(path)
    identifier.save(path)
    loaded = SceneIdentifier.load(path)
    assert loaded.identify(first) == identifier.identify(first)
    assert loaded.identify(variant).scene_id == scene_id
    assert len(loaded.identify(variant).candidates) == 1


def test_path_bytes_pillow_and_scaled_array_inputs(identifier, tmp_path):
    image = Image.fromarray(cv2.cvtColor(room(1), cv2.COLOR_BGR2RGB))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    reference = tmp_path / "scene.png"
    reference.write_bytes(buffer.getvalue())
    identifier.register(reference, "room")
    assert identifier.identify(buffer.getvalue()).scene_id == "room"
    assert identifier.identify(image).scene_id == "room"
    assert identifier.identify(room(1).repeat(2, axis=0).repeat(2, axis=1)).scene_id == "room"


def test_low_detail_and_unsupported_layout(identifier):
    identifier.register(room(1), "room")
    blank = np.zeros((144, 320), dtype=np.uint8)
    assert identifier.identify(blank).status == "unknown"
    with pytest.raises(ValueError, match="too little visible detail"):
        identifier.register(blank)
    with pytest.raises(ValueError, match="landscape 20:9"):
        identifier.identify(np.zeros((320, 144), dtype=np.uint8))


def test_online_scene_registration_revisits_and_checkpoints(tmp_path):
    session = OnlineIdentitySession()
    overview = room(1)
    first = session.scenes.resolve(overview, session.allocate_scene)
    assert first.status == "registered" and first.match.status == "empty_registry"

    revisit = cv2.convertScaleAbs(overview, alpha=0.75, beta=14)
    revisit[42:60, 135:159] = 19
    revisit[122:] = 250
    known = session.scenes.resolve(revisit, session.allocate_scene)
    assert known.status == "matched" and known.scene_id == first.scene_id
    assert len(session.scenes.to_payload()["scenes"][first.scene_id]) == 2

    close_up = cv2.resize(overview[25:97, 80:240], (320, 144), interpolation=cv2.INTER_LINEAR)
    second = session.scenes.resolve(close_up, session.allocate_scene)
    assert second.status == "registered" and second.scene_id != first.scene_id

    path = tmp_path / "identities.json"
    session.save(path)
    resumed = OnlineIdentitySession.load(path)
    assert resumed.scenes.resolve(revisit, resumed.allocate_scene).scene_id == first.scene_id
    assert resumed.scenes.resolve(close_up, resumed.allocate_scene).scene_id == second.scene_id
    third = resumed.scenes.resolve(room(2), resumed.allocate_scene)
    assert third.scene_id.endswith("_0003") and third.scene_id.startswith(f"scene_{session.namespace}_")
    independent = OnlineIdentitySession()
    assert independent.scenes.resolve(overview, independent.allocate_scene).scene_id != first.scene_id


def test_online_ambiguous_and_low_detail_views_reuse_provisional_ids(tmp_path):
    session = OnlineIdentitySession()
    image = room(1)
    first, second = session.allocate_scene(), session.allocate_scene()
    session.scenes.register(image, first)
    session.scenes.register(image, second)
    unresolved = session.scenes.resolve(image, session.allocate_scene)
    assert unresolved.status == "provisional" and unresolved.match.status == "ambiguous"
    assert {candidate.scene_id for candidate in unresolved.match.candidates} == {first, second}
    assert unresolved.scene_id not in {first, second}
    hud_change = image.copy()
    hud_change[125:] = 255
    hud_change[:8, 291:319] = 255
    assert session.scenes.resolve(hud_change, session.allocate_scene) == unresolved

    blank = np.full((144, 320, 3), 100, dtype=np.uint8)
    weak = session.scenes.resolve(blank, session.allocate_scene)
    assert weak.status == "provisional" and weak.scene_id != unresolved.scene_id
    assert session.scenes.resolve(blank, session.allocate_scene) == weak
    path = tmp_path / "identities.json"
    session.save(path)
    resumed = OnlineIdentitySession.load(path)
    assert resumed.scenes.resolve(hud_change, resumed.allocate_scene) == unresolved
    assert resumed.scenes.resolve(blank, resumed.allocate_scene) == weak
    assert resumed.next_scene == 5
