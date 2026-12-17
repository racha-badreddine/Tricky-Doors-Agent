"""CPU replay of the December phone puzzle and curated fixture controls."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from statistics import median
from time import perf_counter
from zipfile import ZipFile

from PIL import Image

from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Observation
from tricky_doors.core.plugins import load_components
from tricky_doors.execution.solve_skill import SolvePuzzleSkill
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.perception.puzzle_recognition import recognize_puzzle
from tricky_doors.perception.puzzle_state import PuzzleEvidence, extract_puzzle
from tricky_doors.strategy.leave_puzzle_skill import LeavePuzzleSkill

ROOT = Path(__file__).resolve().parents[1]
RUNS = (
    ("eval_phone_b1-20261216-154459.zip", "eval_phone_b1-20261216-155853", range(8, 18), (0, 1, 3, 5, 6, 7)),
    ("deneme-2.zip", "colab_perception-20261215-164855", range(9, 11), (0, 7, 8)),
    ("runs.zip", "colab_b2-20261215-173230", range(2, 8), ()),
)
FIXTURES = (
    ("living_room/chessboard/active", "queens", "An active queens puzzle on a chessboard"),
    ("kitchen/microwave_keypad/nine_button_panel", "keypad", "A numeric keypad"),
    ("living_room/colored_chip_board/active", "color_chip_placement", "A colored-chip placement board"),
    ("kitchen/under_sink/water_supply/pipes_and_valves", "pipe_network", "A pipe rotation puzzle"),
    ("living_room/chessboard/instructions", None, "Instructions over the chessboard"),
    ("living_room/colored_chip_board/instructions", None, "Instructions over the colored-chip board"),
    ("living_room/aquarium/key_in_inventory", None, "A blue aquarium in close-up"),
    ("kitchen/microwave_dial_clue/four_dial_diagram", None, "A printed diagram"),
    ("kitchen/overview/fridge_closed", None, "A kitchen room overview with cabinets and a refrigerator"),
)


def member(archive: ZipFile, suffix: str) -> bytes:
    names = [name for name in archive.namelist() if name == suffix or name.endswith("/" + suffix)]
    if len(names) != 1:
        raise ValueError(f"Expected one archive member ending in {suffix}, found {names}")
    return archive.read(names[0])


def phone_cases(dataset: Path):
    for filename, run, positives, negatives in RUNS:
        with ZipFile(dataset / "live-runs" / filename) as archive:
            for step in (*positives, *negatives):
                expected = "sliding_block" if step in positives else None
                name = f"obs_{step:04d}"
                record = json.loads(member(archive, f"{run}/observations/{name}.json"))
                labels = tuple(row["label"] for row in record.get("observation", record).get("hotspots", ())
                               if row.get("label") and row.get("kind") != "ui")
                with Image.open(BytesIO(member(archive, f"{run}/frames/{name}.png"))) as source:
                    yield f"{run}/{name}", source.convert("RGB"), expected, labels


def evaluate(case, image, expected, mode, records, labels=()):
    start = perf_counter()
    recognition = recognize_puzzle(image, records, labels)
    latency = (perf_counter() - start) * 1000
    extraction = extract_puzzle(image, PuzzleEvidence(recognition.kind, recognition.region)) if recognition.kind else None
    state = extraction.state if extraction and extraction.status == "ready" else None
    kind = recognition.kind if not extraction or extraction.status != "finished" else None
    world = WorldModel()
    world.update(observation=Observation(step=0, scene_id=case, puzzle_kind=kind, puzzle_state=state))
    goal = Goal(kind=GoalKind.SOLVE)
    solves = SolvePuzzleSkill().can_run(world, goal)
    leaves = LeavePuzzleSkill().can_run(world, goal)
    return {
        "case": case, "mode": mode, "expected": expected, "recognized": recognition.kind,
        "recognition_ms": latency, "evidence": recognition.evidence, "reason": recognition.reason,
        "visual": asdict(recognition.visual) if recognition.visual else None,
        "extraction_status": extraction.status if extraction else None,
        "extraction_reason": extraction.reason if extraction else None,
        "solve_eligible": solves, "leave_eligible": leaves,
        "correct": recognition.kind == expected and not solves and leaves == (expected is not None),
    }


def replay(dataset: Path):
    load_components()
    data = defaultdict(list)
    for name, image, kind, labels in phone_cases(dataset):
        data["phone_pixels"].append(evaluate(name, image, kind, "phone_pixels", {}))
        data["phone_recorded_labels"].append(evaluate(name, image, kind, "phone_recorded_labels", {}, labels))
    for name, kind, text in FIXTURES:
        # Manual scene semantics drive only the other families. This is not a measured model output.
        records = {"view_type": "puzzle" if kind or "Instructions" in text else "close_up",
                   "scene_description": text, "foreground_objects": [text],
                   "puzzle": {"type": kind or "unknown", "type_evidence": [text]}}
        with Image.open(ROOT / "fixtures/screenshots/world01" / f"{name}.jpg") as source:
            image = source.convert("RGB")
        data["fixture_stub_semantics"].append(evaluate(name, image, kind, "fixture_stub_semantics", records))
        if kind is None:
            data["phone_pixels"].append(evaluate(name, image, kind, "phone_pixels", {}))
    summary = {}
    for mode, rows in data.items():
        positive = [row for row in rows if row["expected"] is not None]
        negative = [row for row in rows if row["expected"] is None]
        summary[mode] = {
            "puzzle_recall": [sum(row["recognized"] is not None for row in positive), len(positive)],
            "family_accuracy": [sum(row["recognized"] == row["expected"] for row in positive), len(positive)],
            "false_puzzles_on_negatives": [sum(row["recognized"] is not None for row in negative), len(negative)],
            "solver_eligibility_correct": [sum(not row["solve_eligible"] for row in rows), len(rows)],
            "leave_eligibility_correct": [
                sum(row["leave_eligible"] == (row["expected"] is not None) for row in rows), len(rows),
            ],
            "median_recognition_ms": round(median(row["recognition_ms"] for row in rows), 2),
            "failures": [row["case"] for row in rows if not row["correct"]],
        }
    return {"summary": summary, "observations": dict(data)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = replay(args.dataset)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    raise SystemExit(any(row["failures"] for row in result["summary"].values()))
