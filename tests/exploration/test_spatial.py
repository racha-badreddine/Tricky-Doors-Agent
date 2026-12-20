"""Unstable hotspot ids: the same object under a new id keeps its attempts (issue #64)."""

from __future__ import annotations

from types import SimpleNamespace

from explore_helpers import hs, see, tap

from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.exploration.candidates import candidate_pairs
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.navigation import first_hop, inferred_back_edges
from tricky_doors.exploration.scoring import explore_options, is_novel, leaves_scene, untried
from tricky_doors.exploration.spatial import aliases, attempts_for, iou, remember, visible_id
from tricky_doors.memory.world_model import WorldModel

OPTS = explore_options()
DRAWER = (100, 600, 400, 800)


def shifted(box, dx=5, dy=-4):
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def look(w: WorldModel, scene: str, *spots: Hotspot, step: int = 0, items=()) -> None:
    """New frame, then let exploration see it (what ExploreSkill.propose does each step)."""
    w.update(observation=Observation(step=step, scene_id=scene, hotspots=list(spots),
                                     inventory=[InventoryItem(id=i, xy=(0, 0)) for i in items]))
    remember(w, scene)


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert round(iou((0, 0, 10, 10), (5, 0, 15, 10)), 3) == 0.333
    assert iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0


def test_re_id_overlapping_hotspot_counts_as_tried():
    w = WorldModel()
    look(w, "study", hs("drawer", bbox=DRAWER), hs("lamp", bbox=(600, 200, 900, 500)))
    tap(w, 1, "drawer", "study")                                    # no effect
    look(w, "study", hs("hotspot_9f3a", bbox=shifted(DRAWER)), hs("lamp", bbox=(600, 200, 900, 500)), step=1)
    new = w.hotspots("study")[0]
    assert aliases(w, "study", new) == ["drawer"]
    assert [a.target for a in attempts_for(w, "study", new)] == ["drawer"]
    assert [h.id for h in untried(w, "study", OPTS)] == ["lamp"]


def test_non_overlapping_new_object_stays_untried():
    w = WorldModel()
    look(w, "study", hs("drawer", bbox=DRAWER))
    tap(w, 1, "drawer", "study")
    look(w, "study", hs("hotspot_77aa", bbox=(600, 1200, 900, 1500)), step=1)     # elsewhere: really new
    assert [h.id for h in untried(w, "study", OPTS)] == ["hotspot_77aa"]


def test_threshold_is_an_option():
    w = WorldModel()
    look(w, "study", hs("drawer", bbox=DRAWER))
    tap(w, 1, "drawer", "study")
    look(w, "study", hs("hotspot_9f3a", bbox=shifted(DRAWER, dx=120, dy=0)), step=1)   # IoU ~0.43
    assert [h.id for h in untried(w, "study", OPTS)] == ["hotspot_9f3a"]      # 0.43 < 0.5: another object
    assert untried(w, "study", explore_options({"iou_threshold": 0.4})) == []   # looser: same object


def test_still_visible_ids_are_never_merged():
    """An object shown inside another is its own object (box in a cabinet); only nearly identical boxes
    (IoU >= ``cross_label_iou``, ``duplicates``) count as one."""
    w = WorldModel()
    look(w, "room", hs("cabinet", bbox=(0, 0, 400, 400)))
    tap(w, 1, "cabinet", "room")
    look(w, "room", hs("cabinet", bbox=(0, 0, 400, 400)), hs("panel", bbox=(10, 10, 390, 250)), step=1)
    panel = w.hotspots("room")[1]
    assert aliases(w, "room", panel) == []
    assert "panel" in {h.id for h in untried(w, "room", OPTS)}


def test_old_id_goes_to_best_overlap_only():
    w = WorldModel()
    look(w, "room", hs("box", bbox=(0, 0, 200, 200)))
    tap(w, 1, "box", "room")
    look(w, "room", hs("h_a", bbox=(4, 4, 204, 204)), hs("h_b", bbox=(60, 0, 260, 200)), step=1)
    a, b = w.hotspots("room")
    assert aliases(w, "room", a) == ["box"] and aliases(w, "room", b) == []


def test_item_revealed_in_opened_drawer_is_still_novel():
    """Drawer opened ("changed"), then re-id'd; the key that appeared inside it is new."""
    w = WorldModel()
    look(w, "study", hs("drawer", bbox=DRAWER))
    tap(w, 1, "drawer", "study", changed=True)
    key = hs("hotspot_k3y", bbox=(200, 650, 280, 720))
    look(w, "study", hs("hotspot_d1", bbox=shifted(DRAWER)), key, step=1)
    assert is_novel(w, "study", w.hotspots("study")[1])
    assert "hotspot_k3y" in {h.id for h in untried(w, "study", OPTS)}
    assert not is_novel(w, "study", w.hotspots("study")[0])         # the drawer itself was tapped


def test_transition_under_old_id_still_leaves_scene():
    w = WorldModel()
    look(w, "hall", hs("to_study", "door", bbox=(500, 300, 700, 700)))
    tap(w, 1, "to_study", "hall", after="study")
    look(w, "hall", hs("hotspot_e1", "door", bbox=(503, 296, 703, 696)), step=2)
    assert leaves_scene(w, "hall", w.hotspots("hall")[0])


def test_first_hop_returns_the_id_on_screen_now():
    w = WorldModel()
    look(w, "hall", hs("to_study", "door", bbox=(500, 300, 700, 700)))
    tap(w, 1, "to_study", "hall", after="study")
    look(w, "study", hs("back", "ui", bbox=(700, 900, 1000, 1100)), step=1)
    look(w, "hall", hs("hotspot_e1", "door", bbox=(503, 296, 703, 696)), step=2)
    assert visible_id(w, "hall", "to_study") == "hotspot_e1"
    assert first_hop(w, "hall", "study") == "hotspot_e1"
    look(w, "hall", hs("hotspot_zz", bbox=(0, 1500, 100, 1600)), step=3)          # door not on screen
    assert first_hop(w, "hall", "study") is None


def test_back_control_with_new_id_still_counts_as_back():
    w = WorldModel()
    look(w, "hall", hs("to_b", "door", bbox=(500, 300, 700, 700)))
    tap(w, 1, "to_b", "hall", after="b")
    look(w, "b", hs("back", "ui", bbox=(700, 900, 1000, 1100)), step=1)
    tap(w, 2, "back", "b", after="hall")
    look(w, "b", hs("hotspot_q", "ui", label="back", bbox=(703, 904, 1003, 1104)), step=3)
    # b's back is known (tapped under its old id): nothing left to infer, and hall keeps one entrance
    assert inferred_back_edges(w) == {}


def test_explore_does_not_retap_re_id_object():
    w = WorldModel()
    see(w, "study", hs("drawer", bbox=DRAWER), hs("lamp", bbox=(600, 200, 900, 500)))
    skill = ExploreSkill()
    first = skill.propose(w, None).actions[0].target
    tap(w, 1, first, "study")
    renamed = [hs("hotspot_" + h.id, bbox=shifted(h.bbox)) if h.id == first else h for h in w.hotspots("study")]
    see(w, "study", *renamed, step=1)
    second = skill.propose(w, None).actions[0].target
    assert second != "hotspot_" + first and second in {"drawer", "lamp"} - {first}


def test_candidates_count_pair_attempts_under_old_ids():
    w = WorldModel()
    door = Hotspot(id="door", bbox=(60, 200, 340, 500), state="locked")
    look(w, "room", door, items=["key"])
    tap(w, 1, "door", "room", item="key")                            # failed
    look(w, "room", door.model_copy(update={"id": "hotspot_d", "bbox": shifted(door.bbox)}), step=1, items=["key"])
    assert candidate_pairs(w) == []                                  # same context: no retry


def test_candidates_see_plain_taps_under_old_ids():
    w = WorldModel()
    look(w, "room", hs("statue", bbox=(60, 200, 340, 500)), items=["key"])
    tap(w, 1, "statue", "room")                                      # looks locked
    look(w, "room", hs("hotspot_s", bbox=shifted((60, 200, 340, 500))), step=1, items=["key"])
    (c,) = candidate_pairs(w)
    assert c.target_id == "hotspot_s" and c.score == 0.2             # no evidence (not 0.3 "never tapped")


class _WorldWithHistory(WorldModel):
    """Stand-in for M2's world model: ``box_history(id, scene)`` -> object with ``recent`` / ``verified``."""

    def __init__(self, boxes):
        super().__init__()
        self.boxes = boxes

    def box_history(self, hotspot_id, scene_id=None):
        box = self.boxes.get((scene_id, hotspot_id))
        return SimpleNamespace(recent=[box], verified=None) if box else None


def test_uses_world_box_history_when_available():
    w = _WorldWithHistory({("study", "drawer"): DRAWER})
    see(w, "study", hs("drawer", bbox=DRAWER))
    tap(w, 1, "drawer", "study")
    see(w, "study", hs("hotspot_9f3a", bbox=shifted(DRAWER)), step=1)     # no remember(): M2 has the boxes
    assert untried(w, "study", OPTS) == []
    remember(w, "study")                                             # no-op with M2's history
    from tricky_doors.exploration import spatial
    assert w not in spatial._SEEN
