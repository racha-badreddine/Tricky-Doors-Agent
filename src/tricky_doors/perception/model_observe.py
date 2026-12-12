"""Opt-in agent adapter for the Qwen and Grounding DINO screenshot pipeline."""

from __future__ import annotations

from contextlib import nullcontext
from hashlib import blake2s
from itertools import chain
from pathlib import Path
from typing import Literal

from PIL import Image

from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.core.geometry import PixelBox, ScreenGeometry
from tricky_doors.core.registries import PERCEIVERS

from .grounding_dino import GroundingDinoBackend
from .grounding_labels import WORLD_HOTSPOT_KINDS
from .hotspot_diff import probe_image
from .identity_session import IdentityEvidence, InventoryEvidence, OnlineIdentitySession
from .inventory_identity import InventoryRecognizer, PerceptualHashInventoryRecognizer, TemplateInventoryRecognizer
from .qwen_scene import QwenSceneAnalyzer
from .refinement import RefinementConfig
from .scene_identifier import Frame, SceneIdentifier
from .small_objects import class_key
from .two_stage import GroundedObject, TwoStagePerceiver, TwoStagePrediction
from .validator import validate

_UI_CONTROLS = {"menu", "hint", "back", "currency_plus"}


class ObservationUnavailable(RuntimeError):
    """The frame cannot be represented safely in the existing Observation."""

    def __init__(self, message: str, inventory: InventoryEvidence | None = None) -> None:
        super().__init__(message)
        self.inventory = inventory


def _manual_inventory(prediction: TwoStagePrediction, geometry: ScreenGeometry) -> list[InventoryItem]:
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


def _online_inventory(
    image: Image.Image, prediction: TwoStagePrediction, geometry: ScreenGeometry, session: OnlineIdentitySession,
) -> tuple[list[InventoryItem], InventoryEvidence]:
    visibility = prediction.records["ui_visibility"]
    if not visibility["inventory_strip"]:
        raise ObservationUnavailable("Inventory strip is not visible.", InventoryEvidence("unavailable"))
    slots = {slot.slot_index: slot for slot in prediction.inventory}
    if (not visibility.get("inventory_complete", True) or len(slots) != len(prediction.inventory)
            or any(
                type(index) is not int or index < 0 or not geometry.contains_bbox(slot.bbox)
                for index, slot in slots.items()
            ) or len({slot.tap_point for slot in slots.values()}) != len(slots)):
        raise ObservationUnavailable("Inventory coverage or slot geometry is incomplete.", InventoryEvidence("partial"))
    assignments = session.inventory.assign(
        {index: image.crop(slot.bbox) for index, slot in slots.items()}, session.allocate_item,
    )
    items = [InventoryItem(id=item.item_id, xy=slots[item.slot_index].tap_point) for item in assignments]
    return items, InventoryEvidence("visible_items" if items else "visible_empty", assignments)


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
    kind = WORLD_HOTSPOT_KINDS.get(class_key(label), "unknown") if label else "unknown"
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
    """Observe game frames using online identities or explicit evaluation references."""

    def __init__(
        self, scene_registry: str | None = None, inventory_templates: dict[str, list[str]] | None = None,
        device: str = "auto", visual_tokens: int = 640, inventory_method: str = "template",
        identity_mode: Literal["online", "manual"] | None = None, identity_session_path: str | None = None,
        resume_identity_session: bool = False,
    ) -> None:
        if identity_mode is None:
            identity_mode = "manual" if scene_registry or inventory_templates else "online"
        if identity_mode not in {"online", "manual"}:
            raise ValueError("identity_mode must be 'online' or 'manual'.")
        if identity_mode == "online" and (scene_registry or inventory_templates):
            raise ValueError("Use manual identity mode for pre-enrolled references.")
        if identity_mode == "manual" and (identity_session_path or resume_identity_session):
            raise ValueError("An identity session checkpoint requires online identity mode.")
        self._session_path = Path(identity_session_path) if identity_session_path else None
        self._checkpoint_exists = resume_identity_session
        self._session = self._load_session(resume_identity_session) if identity_mode == "online" else None
        if identity_mode == "manual":
            self.scenes = SceneIdentifier.load(Path(scene_registry)) if scene_registry else SceneIdentifier()
        self.last_identity_evidence: IdentityEvidence | None = None
        self.stage = nullcontext
        self.pipeline = TwoStagePerceiver(
            QwenSceneAnalyzer(device, visual_tokens), GroundingDinoBackend(device), RefinementConfig(24),
            retry_missed=2, inventory_recognizer=_recognizer(inventory_templates, inventory_method),
        )

    def _load_session(self, resume: bool) -> OnlineIdentitySession:
        if resume:
            if self._session_path is None:
                raise ValueError("Set identity_session_path to resume an identity session.")
            return OnlineIdentitySession.load(self._session_path)
        if self._session_path and self._session_path.exists():
            raise FileExistsError("Identity checkpoint exists. Use a new path or set resume_identity_session.")
        return OnlineIdentitySession()

    def save_identity_session(self, path: Path) -> None:
        """Write a new snapshot of the committed online identities."""
        if self._session is None:
            raise ValueError("Manual identity mode has no online session to save.")
        self._session.save(path, create=True)

    def observe(self, frame: Frame, step: int) -> Observation:
        self.last_identity_evidence = None
        if self._session is None:
            return self._observe(frame, step, None)
        session = self._session.fork()
        try:
            return self._observe(frame, step, session)
        except ObservationUnavailable as exc:
            if exc.inventory is not None:
                self.last_identity_evidence = IdentityEvidence(None, exc.inventory)
            raise
        finally:
            if self._session is not session:
                # Identity references survive. The failed frame interrupts adjacency evidence.
                self._session.inventory.previous.clear()

    def _observe(self, frame: Frame, step: int, session: OnlineIdentitySession | None) -> Observation:
        try:
            # Device PNG bytes, replay paths and BGR arrays use the same decoder.
            with self.stage("image_preprocessing"):
                image = Image.fromarray(probe_image(frame)[:, :, ::-1])
            with self.stage("scene_identification"):
                scene = session.scenes.resolve(image, session.allocate_scene) if session else self.scenes.identify(image)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ObservationUnavailable(f"Cannot identify scene from frame: {exc}") from exc
        if scene.scene_id is None:
            raise ObservationUnavailable(f"Scene identification abstained: {scene.status}.")

        prediction = self.pipeline.predict(image)
        with self.stage("observation_construction"):
            geometry = ScreenGeometry(image.size)
            if session is None:
                items = _manual_inventory(prediction, geometry)
                return _observation(prediction, geometry, scene.scene_id, step, items)
            items, inventory = _online_inventory(image, prediction, geometry, session)
            observation = _observation(prediction, geometry, scene.scene_id, step, items)
        if self._session_path:
            try:
                session.save(self._session_path, create=not self._checkpoint_exists)
            except OSError as exc:
                raise ObservationUnavailable(f"Could not save the identity checkpoint: {exc}") from exc
            self._checkpoint_exists = True
        self._session = session
        self.last_identity_evidence = IdentityEvidence(scene, inventory)
        return observation


def _observation(
    prediction: TwoStagePrediction, geometry: ScreenGeometry, scene_id: str, step: int, inventory: list[InventoryItem],
) -> Observation:
    analyzer = prediction.records["analyzer"]["model"]
    grounder = prediction.records["grounder"]["model"]
    observation = Observation(
        step=step,
        scene_id=scene_id,
        hotspots=_hotspots(prediction, geometry),
        inventory=inventory,
        source=f"{analyzer} + {grounder}",
        # The contract requires a number. No observation-wide score has been calibrated.
        confidence=0.0,
    )
    if problems := validate(observation, geometry.size):
        raise ObservationUnavailable("; ".join(problems))
    return observation
