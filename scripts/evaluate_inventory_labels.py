"""Audit genuine inventory crops, optionally running semantic labeling on CUDA."""

from __future__ import annotations

import argparse
import json
from collections import Counter

from evaluate_inventory_identity import LABELS, ROOT, SCREENSHOTS, _matched_slot
from PIL import Image

from tricky_doors.perception.hud import inspect_positioned_hud
from tricky_doors.perception.identity_session import OnlineIdentitySession
from tricky_doors.perception.inventory_labels import InventoryLabeler
from tricky_doors.perception.qwen3 import QWEN3_REVISIONS, Qwen3Analyzer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=QWEN3_REVISIONS, help="run the selected Qwen3-VL checkpoint on CUDA")
    parser.add_argument("--frame", action="append", help="fixture path relative to fixtures/screenshots/world01")
    args = parser.parse_args()
    analyzer = Qwen3Analyzer(args.model, "cuda", 640) if args.model else None
    labeler = InventoryLabeler()
    session = OnlineIdentitySession()
    counts = Counter()
    rows = []
    frames = args.frame or [
        p.relative_to(ROOT / SCREENSHOTS).as_posix() for p in sorted((ROOT / SCREENSHOTS).rglob("*.jpg"))
    ]
    for frame in frames:
        with Image.open(ROOT / SCREENSHOTS / frame) as source:
            image = source.convert("RGB")
        annotation = json.loads((ROOT / LABELS / frame).with_suffix(".json").read_text(encoding="utf-8"))
        _, slots, visibility = inspect_positioned_hud(image)
        counts["frames"] += 1
        counts["strips_found"] += visibility["inventory_strip"]
        crops = {slot.slot_index: image.crop(slot.bbox) for slot in slots}
        assigned = session.inventory.assign(crops, session.allocate_item)
        ids = {item.slot_index: item.item_id for item in assigned}
        labels = {}
        if analyzer is not None:
            labels, telemetry = labeler.recognize({ids[i]: crop for i, crop in crops.items()}, analyzer)
            counts["model_calls"] += telemetry["attempt"]["invoked"]
            rows.append({"frame": frame, "telemetry": telemetry})
        for item in annotation["inventory_detections"]:
            if item["visibility"] != "clear":
                continue
            counts["clear_annotations"] += 1
            slot = _matched_slot(item, slots)
            if slot is None:
                continue
            counts["matched_crops"] += 1
            expected = item["item_id"]
            counts["matched_named" if expected else "matched_unidentified"] += 1
            if analyzer is not None:
                label = labels.get(ids[slot.slot_index])
                counts["labeled_crops"] += label is not None
                counts["labeled_unidentified"] += label is not None and expected is None
                rows.append({"frame": frame, "slot": slot.slot_index, "bbox": slot.bbox, "expected": expected,
                             "label": label, "id": ids[slot.slot_index]})
    # Predicted names are reported alongside annotations for review of synonyms and ambiguity.
    print(json.dumps({"model": args.model, "counts": counts, "observations": rows}, indent=2))


if __name__ == "__main__":
    main()
