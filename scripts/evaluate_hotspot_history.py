"""Score cross-frame association on saved annotations and synthetic boxes, separately."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.hotspot_history import (
    HotspotContext,
    HotspotFrame,
    HotspotHistory,
    HotspotSample,
    match_hotspots,
)

LABELS = Path(__file__).resolve().parents[1] / "fixtures/labels/world01"


@dataclass(frozen=True)
class Case:
    name: str
    frame: HotspotFrame
    detections: tuple[HotspotSample, ...]
    history: tuple[HotspotHistory, ...]
    expected: tuple[str | None, ...]


def fixture_cases() -> Iterable[Case]:
    cohorts = (
        ("lit living-room overview", "living_room/overview", (
            "lit_bottle_and_chair_leg", "lit_with_rope", "four_chips_and_pry_tool",
        ), ("left_door", "right_door", "pillows", "rug_corner", "chair", "picture", "aquarium", "window",
            "fireplace", "sofa_box")),
        ("aquarium housing", "living_room/aquarium", ("three_chips_in_inventory", "key_in_inventory"),
         ("tank", "tank_lid")),
        ("door lock housing", "living_room/door_lock", ("key_not_in_inventory", "key_in_inventory"),
         ("lock_plate", "handle", "lock_cylinder")),
    )
    for name, folder, files, shared_ids in cohorts:
        keys = {key: f"{folder}/hotspot_{index:02d}" for index, key in enumerate(shared_ids, 1)}
        observed: dict[str, list[HotspotSample]] = {key: [] for key in shared_ids}
        for step, file in enumerate(files):
            row = json.loads((LABELS / folder / f"{file}.json").read_text(encoding="utf-8"))
            frame = HotspotFrame(
                HotspotContext(row["scene_id"], row["view_type"], name), ScreenGeometry(tuple(row["image_size"])), step,
            )
            objects = {obj["id"]: obj for obj in row["objects"] if obj["visibility"] == "clear"}
            samples = tuple(
                HotspotSample(frame, tuple(objects[key]["bbox"]), label=objects[key]["kind"], source="fixture_annotation")
                for key in shared_ids
            )
            if step:
                history = tuple(HotspotHistory(keys[key], boxes[-1], tuple(boxes[:-1])) for key, boxes in observed.items())
                yield Case(f"{name}/{file}", frame, samples, history, tuple(keys[key] for key in shared_ids))
            for key, sample in zip(shared_ids, samples, strict=True):
                observed[key].append(sample)


def synthetic_cases() -> Iterable[Case]:
    context = HotspotContext("synthetic_scene", "overview", "unchanged")
    geometry = ScreenGeometry((1000, 600))
    frame = HotspotFrame(context, geometry, 4)

    def old(step, bbox):
        return HotspotSample(HotspotFrame(context, geometry, step), bbox, "door", "door")

    yield Case(
        "jitter, size change, nearby identical label and novel object", frame,
        tuple(HotspotSample(frame, box, "door", label) for box, label in (
            ((105, 97, 174, 175), "door"), ((187, 108, 237, 156), "cabinet"), ((460, 200, 540, 270), "door"),
        )),
        (
            HotspotHistory("jitter", old(3, (100, 100, 170, 170)), (old(2, (103, 100, 173, 171)),)),
            HotspotHistory("b", old(3, (178, 100, 248, 170))),
            HotspotHistory("missing", old(3, (300, 320, 370, 390))),
        ),
        ("jitter", "b", None),
    )
    yield Case(
        "ambiguous location between known objects", frame,
        (HotspotSample(frame, (120, 100, 200, 180), "door", "door"),),
        (
            HotspotHistory("left", old(3, (100, 100, 180, 180))),
            HotspotHistory("right", old(3, (140, 100, 220, 180))),
        ),
        ("left",),
    )
    yield Case(
        "multiple older boxes outweigh one shifted latest box", frame,
        (HotspotSample(frame, (100, 100, 170, 170), "door", "door"),),
        (HotspotHistory("prior", old(3, (210, 100, 280, 170)), (
            old(2, (102, 100, 172, 170)), old(1, (99, 100, 169, 170)),
        )),),
        ("prior",),
    )


def evaluate(cases: Iterable[Case]) -> dict:
    matched = correct = expected_count = false_merges = false_splits = abstentions = ambiguous = 0
    recurring_abstentions = 0
    tracks: dict[tuple[str, str], list[bool]] = defaultdict(list)
    rows = []
    for case in cases:
        result = match_hotspots(case.frame, case.detections, case.history)
        rows.append({
            "case": case.name, "current_detections": len(case.detections),
            "ambiguous": sum(association.status == "ambiguous" for association in result.associations),
            "reinspection": len(result.reinspection),
        })
        for association, truth in zip(result.associations, case.expected, strict=True):
            actual = association.hotspot_id
            matched += actual is not None
            expected_count += truth is not None
            correct += actual is not None and actual == truth
            false_merges += actual is not None and actual != truth
            false_splits += truth is not None and actual != truth
            abstentions += actual is None
            recurring_abstentions += truth is not None and actual is None
            ambiguous += association.status == "ambiguous"
            if truth is not None:
                tracks[case.frame.context.scene_id, truth].append(actual == truth)
    return {
        "case_results": rows, "correct": correct, "assigned": matched, "expected": expected_count,
        "precision": correct / matched if matched else None,
        "recall": correct / expected_count if expected_count else None,
        "consistent_tracks": sum(all(steps) for steps in tracks.values()), "tracks": len(tracks),
        "false_merges": false_merges, "false_splits": false_splits, "unassigned": abstentions, "ambiguous": ambiguous,
        "recurring_abstentions": recurring_abstentions,
    }


if __name__ == "__main__":
    print(json.dumps({"fixture_annotations": evaluate(fixture_cases()), "synthetic": evaluate(synthetic_cases())}, indent=2))
