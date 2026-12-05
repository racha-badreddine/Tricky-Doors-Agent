"""Opt-in agent adapter for the Qwen and Grounding DINO screenshot pipeline."""

from __future__ import annotations

from hashlib import blake2s
from itertools import chain
from pathlib import Path

from PIL import Image

from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.core.geometry import PixelBox, ScreenGeometry
from tricky_doors.core.registries import PERCEIVERS

from .grounding_dino import GroundingDinoBackend
from .hotspot_diff import probe_image
from .inventory_identity import InventoryRecognizer, PerceptualHashInventoryRecognizer, TemplateInventoryRecognizer
from .qwen_scene import QwenSceneAnalyzer
from .refinement import RefinementConfig
from .scene_identifier import Frame, SceneIdentifier
from .small_objects import class_key
from .two_stage import GroundedObject, TwoStagePerceiver, TwoStagePrediction
from .validator import validate

_WORLD_KINDS = {
    "door": "door", "locked door": "door",
    "box": "container", "cabinet": "container", "chest": "container", "drawer": "container",
    "key": "item", "magnet": "item", "fuse": "item", "rope": "item", "chess piece": "item",
    "keypad": "puzzle", "puzzle panel": "puzzle", "chessboard": "puzzle",
}
_UI_CONTROLS = {"menu", "hint", "back", "currency_plus"}


class ObservationUnavailable(RuntimeError):
    """The frame cannot be represented safely in the existing Observation."""


def _inventory(prediction: TwoStagePrediction, geometry: ScreenGeometry) -> list[InventoryItem]:
    if not prediction.records["ui_visibility"]["inventory_strip"]:
        raise ObservationUnavailable("Inventory strip is not visible.")
    items: dict[str, InventoryItem] = {}
    for slot in prediction.records["inventory_detections"]:
        item_id = slot["item_id"]
        if slot["identity_status"] != "recognized" or not item_id:
            raise ObservationUnavailable("An occupied inventory slot has no recognized item ID.")
        if item_id in items:
            raise ObservationUnavailable(f"Inventory item ID appears in multiple slots: {item_id!r}.")
        if not geometry.contains_point(slot["tap_point"]):
            raise ObservationUnavailable("An inventory slot center is outside the screenshot.")
        items[item_id] = InventoryItem(id=item_id, xy=slot["tap_point"])
    return list(items.values())


def _hotspots(prediction: TwoStagePrediction, geometry: ScreenGeometry) -> list[Hotspot]:
    world = map(_world_hotspot, prediction.world)
    controls = ((obj.bbox, obj.label, "ui") for obj in prediction.ui if obj.label in _UI_CONTROLS)
    result: dict[str, Hotspot] = {}
    for bbox, label, kind in chain(world, controls):
        if not geometry.contains_bbox(bbox):
            continue
        edges = tuple(round(edge, 4) for edge in geometry.normalize_bbox(bbox))
        key = (kind, class_key(label) if label else None, edges)
        hotspot_id = "hotspot_" + blake2s(repr(key).encode("utf-8"), digest_size=12).hexdigest()
        result.setdefault(hotspot_id, Hotspot(id=hotspot_id, bbox=bbox, kind=kind, label=label))
    return list(result.values())


def _world_hotspot(obj: GroundedObject) -> tuple[PixelBox, str | None, str]:
    label = obj.label if obj.label_status != "unknown" and obj.label != "unknown" else None
    kind = _WORLD_KINDS.get(class_key(label), "unknown") if label else "unknown"
    return obj.bbox, label, kind


def _recognizer(templates: dict[str, list[str]] | None, method: str) -> InventoryRecognizer | None:
    methods = {"template": TemplateInventoryRecognizer, "phash": PerceptualHashInventoryRecognizer}
    if method not in methods:
        raise ValueError("inventory_method must be 'template' or 'phash'.")
    if not templates:
        return None
    crops: dict[str, list[Image.Image]] = {}
    for item_id, paths in templates.items():
        crops[item_id] = []
        for path in paths:
            with Image.open(path) as image:
                crops[item_id].append(image.convert("RGB"))
    return methods[method](crops)


@PERCEIVERS.register("qwen_dino")
class ModelPerceiver:
    """Produce contract observations only for resolved scenes and readable inventory."""

    def __init__(
        self, scene_registry: str | None = None, inventory_templates: dict[str, list[str]] | None = None,
        device: str = "auto", visual_tokens: int = 640, inventory_method: str = "template",
    ) -> None:
        self.scenes = SceneIdentifier.load(Path(scene_registry)) if scene_registry else SceneIdentifier()
        self.pipeline = TwoStagePerceiver(
            QwenSceneAnalyzer(device, visual_tokens), GroundingDinoBackend(device), RefinementConfig(24),
            retry_missed=2, inventory_recognizer=_recognizer(inventory_templates, inventory_method),
        )

    def observe(self, frame: Frame, step: int) -> Observation:
        try:
            # Device PNG bytes, replay paths and BGR arrays use the same decoder.
            image = Image.fromarray(probe_image(frame)[:, :, ::-1])
            scene = self.scenes.identify(image)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ObservationUnavailable(f"Cannot identify scene from frame: {exc}") from exc
        if scene.status != "matched" or scene.scene_id is None:
            raise ObservationUnavailable(f"Scene identification abstained: {scene.status}.")

        prediction = self.pipeline.predict(image)
        geometry = ScreenGeometry(image.size)
        analyzer = prediction.records["analyzer"]["model"]
        grounder = prediction.records["grounder"]["model"]
        observation = Observation(
            step=step,
            scene_id=scene.scene_id,
            hotspots=_hotspots(prediction, geometry),
            inventory=_inventory(prediction, geometry),
            source=f"{analyzer} + {grounder}",
            # The contract requires a number. No observation-wide score has been calibrated.
            confidence=0.0,
        )
        if problems := validate(observation, geometry.size):
            raise ObservationUnavailable("; ".join(problems))
        return observation
