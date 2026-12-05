import pytest

from tricky_doors.perception.grounding_labels import historical_label, normalize_label, normalize_world_annotation


@pytest.mark.parametrize(("value", "canonical"), [
    ("  THE\tFISH-TANK. ", "aquarium"),
    ("  refrigerator  ", "fridge"),
    ("a microwave_oven", "microwave"),
    ("BOOKCASE", "bookshelf"),
    ("small metal key", "key"),
    ("oven", "oven"),
    ("keypad", "keypad"),
    ("cabinets", "cabinets"),
    ("tank lid", "tank lid"),
])
def test_canonical_names(value, canonical):
    assert normalize_label(value, layer="world").canonical == canonical


def test_historical_aliases_remain_distinct_from_canonical_rules():
    assert historical_label("An  OVEN") == "stove"
    assert historical_label("A panel") == historical_label("keypad") == "puzzle panel"
    assert historical_label("tap") == "faucet"
    assert normalize_label("panel", layer="world").status == "ambiguous"


def test_layer_evidence_distinguishes_hud_and_world_controls():
    assert normalize_label("button", layer="ui").kind == "ui"
    assert normalize_label("button", layer="world").kind == "unknown"
    assert normalize_label("keypad button", layer="world").kind == "puzzle"
    assert normalize_label("puzzle panel", layer="world").kind == "puzzle"
    assert normalize_label("menu button", layer="ui").canonical == "menu"
    assert normalize_label("menu button", layer="world").status == "ambiguous"
    assert normalize_label("panel", layer="ui").kind == "ui"


def test_annotations_keep_coarse_kind_separate_from_semantic_identity():
    key = normalize_world_annotation({"id": "aquarium_key", "kind": "key"})
    bottle = normalize_world_annotation({"id": "bottle", "kind": "pickup_item"})
    assert key.kind == bottle.kind == "item"
    assert (key.canonical, bottle.canonical) == ("key", "bottle")
    assert normalize_world_annotation({"id": "fuse_panel", "kind": "panel"}).canonical == "fuse panel"
    unknown = normalize_world_annotation({"id": "blue_disc", "kind": "unknown_object"})
    assert unknown.canonical is None and unknown.kind == unknown.status == "unknown"


@pytest.mark.parametrize("value", [None, "", "unknown", "maybe a key", "item"])
def test_unknown_names_do_not_resolve(value):
    mapped = normalize_label(value, layer="world")
    assert mapped.canonical is None and mapped.status == "unknown"


def test_ambiguous_labels_do_not_choose_an_alternative():
    assert normalize_label("key or bottle", layer="world").status == "ambiguous"
    assert normalize_label("key/bottle", layer="world").canonical is None
