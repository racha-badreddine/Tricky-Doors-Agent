"""CPU-only screenshot regression. Run from the repository root."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from zipfile import ZipFile

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.observation import Observation
from tricky_doors.core.config import TextFeedbackCfg
from tricky_doors.execution.text_capture import ActionTextWindow
from tricky_doors.perception.action_text import StripOCR

REFERENCE = {
    "kitchen/table_cups/cups_glued_message.jpg": "The cups are glued to the table.",
    "kitchen/under_sink/water_supply/pipes_and_valves.jpg": "Something is missing for the water supply.",
    "living_room/fireplace/match_use_message.jpg": "This item is unlikely to be of any use in this situation.",
    "living_room/fireplace/paper_in_grate_match_selected.jpg": "There is nothing to ignite, so the paper will just burn.",
    "living_room/overview/dark_empty_inventory.jpg": "The room is dark.",
    "living_room/sofa_pillows/pillow_message.jpg": "There's something in the pillow.",
    "living_room/wall_picture/rope_use_message.jpg": "Some other item is needed.",
    "living_room/window_box/closed_five_chips.jpg": "There is no lock on the box. There are only five identical recesses.",
}


def edit_distance(expected: Sequence[str], actual: Sequence[str]) -> int:
    row = list(range(len(actual) + 1))
    for i, left in enumerate(expected, 1):
        current = [i]
        for j, right in enumerate(actual, 1):
            current.append(min(row[j] + 1, current[-1] + 1, row[j - 1] + (left != right)))
        row = current
    return row[-1]


def timing(samples: list[float]) -> dict:
    return {"median_ms": round(median(samples) * 1000, 1), "max_ms": round(max(samples) * 1000, 1)}


def evaluate(reader: StripOCR, images: list[tuple[str, bytes, str]]) -> dict:
    results, elapsed, status = [], [], Counter()
    for name, frame, expected in images:
        started = perf_counter()
        read = reader.read(frame)
        elapsed.append(perf_counter() - started)
        status[read.status] += 1
        actual = read.message.text if read.message else ""
        results.append({"image": name, "expected": expected, "actual": actual})
    positives = [r for r in results if r["expected"]]
    negatives = [r for r in results if not r["expected"]]
    return {
        "true_positives": sum(bool(r["actual"]) for r in positives),
        "positive_frames": len(positives),
        "negative_frames": len(negatives),
        "false_positives": sum(bool(r["actual"]) for r in negatives),
        "character_error_rate": (
            sum(edit_distance(r["expected"], r["actual"]) for r in positives)
            / sum(len(r["expected"]) for r in positives) if positives else None
        ),
        "word_error_rate": (
            sum(edit_distance(r["expected"].split(), r["actual"].split()) for r in positives)
            / sum(len(r["expected"].split()) for r in positives) if positives else None
        ),
        "status_counts": status,
        "warm_read": timing(elapsed),
        "mismatches": [r for r in results if r["expected"] != r["actual"]],
    }


def replay_windows(reader: StripOCR, images: list[tuple[str, bytes, str]], clean: bytes) -> dict:
    latencies, correct, duplicates, early_only, expected_events = [], 0, 0, 0, 0
    for step, (_, frame, expected) in enumerate((row for row in images if row[2]), 1):
        action = Action(kind=ActionKind.TAP, target=f"target_{step}")
        before = Observation(step=step - 1, scene_id="replay")
        after = Observation(step=step, scene_id="replay")
        window = ActionTextWindow(reader)
        window.before(clean)
        for sample, offset in ((frame, 0.2), (frame, 0.4), (clean, 0.6)):
            window.sample(sample, window.origin + offset - 0.05, window.origin + offset)
        stable = window.visible(clean, after)
        events, audit = window.finish("offline-replay", step, action, before, stable, None)
        matching = [
            e for e in events if e.capture.text == expected and e.step == step and e.target_id == action.target
            and e.attribution == "likely"
        ]
        expected_events += 1
        correct += bool(matching)
        duplicates += len(events) - len({e.capture.text for e in events})
        early_only += bool(matching) and stable.feedback_strip is None and matching[0].capture.source == "early"
        latencies.append(audit["ocr_seconds"])
    return {
        "correct_action_attributions": correct, "expected_events": expected_events,
        "duplicate_events": duplicates, "early_only_recoveries": early_only,
        "warm_ocr_per_action": timing(latencies), "extra_screenshot_calls_per_action": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=Path("fixtures/screenshots/world01"))
    parser.add_argument("--golden-archive", type=Path, help="Original screenshot ZIP, optional")
    parser.add_argument("--live-extracted", type=Path, help="December 15 extracted recordings, optional")
    parser.add_argument("--tessdata", type=Path)
    args = parser.parse_args()
    images = []
    for path in sorted(args.fixtures.rglob("*.jpg")):
        name = path.relative_to(args.fixtures).as_posix()
        images.append((name, path.read_bytes(), REFERENCE.get(name, "")))
    if not REFERENCE.keys() <= {name for name, _, _ in images}:
        parser.error("Missing expected golden screenshot fixtures")
    if args.golden_archive:
        fixture_hashes = {sha256(frame).digest() for _, frame, _ in images}
        with ZipFile(args.golden_archive) as archive:
            for name in archive.namelist():
                if name.lower().endswith((".jpg", ".jpeg", ".png")):
                    frame = archive.read(name)
                    if sha256(frame).digest() not in fixture_hashes:
                        images.append((name, frame, ""))

    reader = StripOCR(TextFeedbackCfg(tessdata=str(args.tessdata) if args.tessdata else None))
    clean = (args.fixtures / "living_room/fireplace/chess_piece_visible_in_ashes.jpg").read_bytes()
    start = perf_counter()
    if reader.read(clean).status == "backend_unavailable":
        parser.error("CPU OCR unavailable. Install the text-feedback extra and supply Tesseract English data")
    result = {
        "cold_first_read_ms": round((perf_counter() - start) * 1000, 1),
        "real_golden_screenshots": evaluate(reader, images),
        "synthetic_action_order_with_real_screenshots": replay_windows(reader, images, clean),
    }
    if args.live_extracted:
        live = sorted(args.live_extracted.rglob("frames/obs_*.png"))
        if not live:
            parser.error("No December 15 recording frames found")
        negative_images = [(p.relative_to(args.live_extracted).as_posix(), p.read_bytes(), "") for p in live]
        result["december_15_recorded_stable_frames"] = evaluate(reader, negative_images)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
