"""Score saved screenshot predictions against the reviewed #40 annotation layers."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path, PurePosixPath

from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.grounding_labels import (
    CANONICAL_ALIASES,
    CORE_HUD,
    HISTORICAL_GENERIC_KINDS,
    NormalizedLabel,
    label_text,
    normalize_label,
    normalize_world_annotation,
)
from tricky_doors.perception.grounding_labels import historical_label as _label

CATEGORIES = {"world": "objects", "ui": "ui_elements", "inventory": "inventory_detections", "puzzle_cells": "objects"}


def _iou(a: list[int], b: list[int]) -> float:
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return intersection / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection)


def _truth(gold: dict, category: str) -> list[dict]:
    rows = []
    for item in gold[CATEGORIES[category]]:
        if category in {"world", "puzzle_cells"}:
            indexed = "row" in item and "col" in item
            if indexed != (category == "puzzle_cells"):
                continue
        labels = {item["id"]}
        if category == "world":
            kind = item["kind"]
            if kind == "unknown_object":
                labels = set()
            elif kind.replace("_", " ") not in HISTORICAL_GENERIC_KINDS:
                labels.add(kind)
        elif category == "inventory":
            labels = {item["item_id"]} if item["item_id"] else set()
        elif category == "puzzle_cells":
            labels = {item["kind"]}
        rows.append({**item, "labels": sorted({_label(value) for value in labels})})
    return rows


def _predictions(result: dict) -> dict[str, list[dict]]:
    layers = {category: [] for category in CATEGORIES}
    layers["ui"].extend(result.get("ui_detections", ()))
    layers["inventory"].extend(result.get("inventory_detections", ()))
    layers["puzzle_cells"].extend(result.get("grid_geometry", {}).get("cells", ()))
    for item in result["detections"]:
        # The Florence schema is flat. Route only labels that explicitly name a fixed HUD role.
        category = "ui" if "ui_detections" not in result and _label(item["label"]) in CORE_HUD else "world"
        layers[category].append(item)
    return layers


def _summary(counts: Counter) -> dict:
    tp, fp, fn = (counts[name] for name in ("tp", "fp", "fn"))
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "mean_iou": counts["iou"] / tp if tp else None,
    }


def _center_counts(guesses: list[dict], truth: list[dict]) -> Counter:
    """Count integer tap candidates and distinct annotations reached by them."""
    hits = 0
    covered: set[int] = set()
    for guess in guesses:
        left, top, right, bottom = guess["bbox"]
        x, y = (left + right) // 2, (top + bottom) // 2
        matches = {
            index for index, row in enumerate(truth)
            if row["bbox"][0] <= x < row["bbox"][2] and row["bbox"][1] <= y < row["bbox"][3]
        }
        hits += bool(matches)
        covered.update(matches)
    return Counter(predictions=len(guesses), annotations=len(truth), hit_centers=hits, covered_objects=len(covered))


def _center_summary(counts: Counter) -> dict:
    predictions, annotations = counts["predictions"], counts["annotations"]
    return {
        "prediction_count": predictions,
        "annotation_count": annotations,
        "hit_center_count": counts["hit_centers"],
        "covered_object_count": counts["covered_objects"],
        "tap_hit_rate": counts["hit_centers"] / predictions if predictions else None,
        "object_coverage": counts["covered_objects"] / annotations if annotations else None,
    }


def _match(guesses: list[dict], truth: list[dict], cutoff: float, semantic: bool) -> tuple[Counter, dict]:
    pairs = []
    ambiguous = []
    for pi, predicted in enumerate(guesses):
        possible = []
        incompatible = []
        for gi, golden in enumerate(truth):
            iou = _iou(predicted["bbox"], golden["bbox"])
            if iou < cutoff:
                continue
            if "row" in golden and (predicted.get("row"), predicted.get("column")) != (golden["row"], golden["col"]):
                continue
            if semantic and _label(predicted.get("item_id") or predicted["label"]) not in golden["labels"]:
                incompatible.append({"truth": golden["id"], "accepted_labels": golden["labels"], "iou": iou})
                continue
            pairs.append((iou, pi, gi))
            possible.append(golden["id"])
        if incompatible or len(possible) > 1:
            ambiguous.append({"prediction": predicted, "label_conflicts": incompatible, "possible_matches": possible})

    used_predictions, used_truth, matches = set(), set(), []
    for iou, pi, gi in sorted(pairs, key=lambda pair: (-pair[0], pair[1], pair[2])):
        if pi in used_predictions or gi in used_truth:
            continue
        used_predictions.add(pi)
        used_truth.add(gi)
        matches.append({"prediction": guesses[pi], "truth": truth[gi], "iou": iou})
    fp = [row for i, row in enumerate(guesses) if i not in used_predictions]
    fn = [row for i, row in enumerate(truth) if i not in used_truth]
    counts = Counter(tp=len(matches), fp=len(fp), fn=len(fn), iou=sum(pair["iou"] for pair in matches))
    return counts, {"metrics": _summary(counts), "matches": matches, "false_positives": fp,
                    "unmatched_truth": fn, "ambiguous_labels": ambiguous}


def _score_model(predictions: dict, truth: dict, selected: set[str], cutoff: float) -> dict:
    aggregate = {category: {name: Counter() for name in ("label", "geometry", "label_complete", "geometry_complete")}
                 for category in CATEGORIES}
    frames = {}
    centers = {"complete": Counter(), "all_reviewed": Counter()}
    for key in sorted(selected):
        result, gold = predictions[key], truth[key]
        size = result["image_size"]
        if size != {"width": gold["image_size"][0], "height": gold["image_size"][1]}:
            raise ValueError(f"prediction image size does not match the annotation for {key}")
        bounds = ScreenGeometry((size["width"], size["height"]))
        frames[key] = {}
        for category, guesses in _predictions(result).items():
            coverage = gold["coverage"][CATEGORIES[category]]
            if coverage in {"occluded", "not_reviewed"}:
                frames[key][category] = {"coverage": coverage, "scored": False}
                continue
            expected = _truth(gold, category)
            # A comparable cell task requires annotated indices, even on a reviewed room frame.
            if category == "puzzle_cells" and not expected:
                frames[key][category] = {"coverage": coverage, "scored": False,
                                         "unscored_predictions": guesses}
                continue
            if not all(bounds.contains_bbox(row.get("bbox")) for row in guesses + expected):
                raise ValueError(f"invalid {category} box for {key}")
            scored = {"coverage": coverage, "scored": True}
            if category == "world":
                center_counts = _center_counts(guesses, expected)
                scored["centers"] = _center_summary(center_counts)
                center_counts["screens"] = 1
                centers["all_reviewed"].update(center_counts)
                if coverage == "complete":
                    centers["complete"].update(center_counts)
            for name, semantic in (("label", True), ("geometry", False)):
                # Unknown inventory identities remain eligible for geometry scoring.
                eligible = [row for row in expected if row["labels"]] if semantic else expected
                unknown = [row for row in expected if not row["labels"]] if semantic else []
                considered = [guess for guess in guesses if not any(
                    _iou(guess["bbox"], row["bbox"]) >= cutoff for row in unknown
                ) or any(_iou(guess["bbox"], row["bbox"]) >= cutoff for row in eligible)]
                counts, detail = _match(considered, eligible, cutoff, semantic)
                detail["unknown_truth_identity"] = unknown
                scored[name] = detail
                aggregate[category][name].update(counts)
                if coverage == "complete":
                    aggregate[category][f"{name}_complete"].update(counts)
            frames[key][category] = scored
    return {
        "aggregate": {category: {name: _summary(counts) for name, counts in modes.items()}
                      for category, modes in aggregate.items()},
        "frames": frames,
        "world_centers": {
            scope: {
                "screen_count": counts["screens"],
                **_center_summary(counts),
                "average_boxes_per_screen": counts["predictions"] / counts["screens"] if counts["screens"] else None,
            }
            for scope, counts in centers.items()
        },
    }


def _prediction_label(row: dict) -> NormalizedLabel:
    value = None if row.get("label_status") == "unknown" else row.get("label")
    return normalize_label(value, layer="world")


def _normalization_frame(geometry: dict) -> tuple[Counter, dict[str, list[dict]]]:
    counts: Counter = Counter(screens=1, geometry_pairs=len(geometry["matches"]))
    examples: dict[str, list[dict]] = {}

    def record_mapping(side: str, name: NormalizedLabel) -> None:
        counts[side] += 1
        counts[f"{side}_{name.status}_label"] += 1
        counts[f"{side}_unknown_kind"] += name.kind == "unknown"

    def example(category: str, detail: dict) -> None:
        examples.setdefault(category, []).append(detail)

    for pair in geometry["matches"]:
        prediction, annotation = pair["prediction"], pair["truth"]
        guessed = _prediction_label(prediction)
        expected = normalize_world_annotation(annotation)
        record_mapping("prediction", guessed)
        record_mapping("annotation", expected)
        labels_known = guessed.canonical is not None and expected.canonical is not None
        kinds_known = guessed.kind != "unknown" and expected.kind != "unknown"
        same_label = labels_known and guessed.canonical == expected.canonical
        same_kind = kinds_known and guessed.kind == expected.kind
        counts.update(label_pairs_known=labels_known, kind_pairs_known=kinds_known, same_label=same_label,
                      same_kind=same_kind)
        detail = {
            "prediction": prediction["label"], "proposed_label": prediction.get("proposed_label"),
            "decoded_label": prediction.get("model_label"), "annotation_id": annotation["id"],
            "annotation_kind": annotation["kind"], "iou": pair["iou"],
            "predicted_mapping": asdict(guessed), "annotation_mapping": asdict(expected),
        }
        if same_label and label_text(prediction["label"].rstrip(".")) in CANONICAL_ALIASES:
            example("synonym_match", detail)
        if labels_known and not same_label:
            example("semantic_mismatch", detail)
            if same_kind:
                example("same_kind_wrong_label", detail)
        if not labels_known:
            example("unresolved_pair", detail)

    for prediction in geometry["false_positives"]:
        mapped = _prediction_label(prediction)
        record_mapping("prediction", mapped)
        if mapped.status != "known":
            example("unresolved_prediction", {
                "prediction": prediction["label"], "proposed_label": prediction.get("proposed_label"),
                "decoded_label": prediction.get("model_label"), "predicted_mapping": asdict(mapped),
            })
    for annotation in geometry["unmatched_truth"]:
        expected = normalize_world_annotation(annotation)
        record_mapping("annotation", expected)
        example("missed_annotation", {"annotation_id": annotation["id"], "annotation_kind": annotation["kind"],
                                      "annotation_mapping": asdict(expected)})
    return counts, examples


def _fraction(numerator: int, denominator: int) -> dict:
    return {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator if denominator else None}


def _normalization_summary(counts: Counter) -> dict:
    def metrics(matches: str, pairs_known: str) -> dict:
        return {
            "precision": _fraction(counts[matches], counts["prediction"]),
            "recall": _fraction(counts[matches], counts["annotation"]),
            "agreement": _fraction(counts[matches], counts["geometry_pairs"]),
            "agreement_when_mapped": _fraction(counts[matches], counts[pairs_known]),
        }

    return {
        "screen_count": counts["screens"],
        "canonical_label": metrics("same_label", "label_pairs_known"),
        "coarse_kind": metrics("same_kind", "kind_pairs_known"),
        "mappings": {
            side: {field: _fraction(counts[f"{side}_{field}"], counts[side])
                   for field in ("unknown_label", "ambiguous_label", "unknown_kind")}
            for side in ("prediction", "annotation")
        },
    }


def world_label_report(score: dict) -> dict:
    """Score label and kind agreement on the historical scorer's fixed world pairs."""
    scopes = {"complete": Counter(), "all_reviewed": Counter()}
    samples: dict[str, dict[str, list[dict]]] = {scope: {} for scope in scopes}
    for image, layers in score["frames"].items():
        world = layers["world"]
        if not world["scored"]:
            continue
        counts, examples = _normalization_frame(world["geometry"])
        for scope in ("all_reviewed", "complete") if world["coverage"] == "complete" else ("all_reviewed",):
            scopes[scope].update(counts)
            for category, records in examples.items():
                chosen = samples[scope].setdefault(category, [])
                # Keep at most one example of a category per screen.
                if len(chosen) < 3:
                    chosen.append({"image": image, **records[0]})
    results = {}
    world_aggregate = score["aggregate"]["world"]
    for scope, counts in scopes.items():
        suffix = "_complete" if scope == "complete" else ""
        results[scope] = {**_normalization_summary(counts), "historical_label": world_aggregate[f"label{suffix}"],
                          "geometry": world_aggregate[f"geometry{suffix}"], "centers": score["world_centers"][scope]}
    return {"scopes": results, "examples": samples}


def _image_key(path: str) -> str:
    prefix = "fixtures/screenshots/world01/"
    normalized = path.replace("\\", "/")
    if prefix not in normalized:
        raise ValueError(f"prediction does not identify a #40 screenshot: {path}")
    return PurePosixPath(normalized.split(prefix, 1)[1]).as_posix()


def _load_predictions(root: Path) -> dict:
    predictions = {}
    for path in sorted(root.rglob("prediction.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        key = _image_key(value["image"])
        if key in predictions:
            raise ValueError(f"duplicate prediction for {key} in {root}")
        predictions[key] = value
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, action="append", metavar="NAME=DIRECTORY")
    parser.add_argument("--labels-dir", type=Path, default=Path("fixtures/labels/world01"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--label-metrics", action="store_true", help="add canonical label and coarse-kind world metrics")
    args = parser.parse_args()
    try:
        if not 0 < args.iou <= 1:
            raise ValueError("IoU cutoff must be greater than zero and at most one")
        labels = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(args.labels_dir.rglob("*.json"))]
        truth = {_image_key(item["image"]): item for item in labels}
        models = {}
        for spec in args.predictions:
            name, sep, directory = spec.partition("=")
            if not sep or not name or not directory or name in models:
                raise ValueError("use unique NAME=DIRECTORY prediction arguments")
            models[name] = _load_predictions(Path(directory))
        selected = set(truth).intersection(*models.values())
        if not selected:
            raise ValueError("no reviewed screenshots have predictions from every model")
        report = {"iou": args.iou, "fixture_count": len(truth), "compared_images": sorted(selected), "models": {}}
        for name, items in models.items():
            score = _score_model(items, truth, selected, args.iou)
            if args.label_metrics:
                score["world_labels"] = world_label_report(score)
            report["models"][name] = {"missing": sorted(set(truth) - set(items)), **score}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    print(f"Scored {len(selected)} of {len(truth)} fixture screenshots across {len(models)} model runs")


if __name__ == "__main__":
    main()
