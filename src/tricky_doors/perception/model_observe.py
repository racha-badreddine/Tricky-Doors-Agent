"""Opt-in agent adapter for the Qwen and Grounding DINO screenshot pipeline."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import blake2s
from itertools import chain
from pathlib import Path
from time import perf_counter
from typing import Literal

from PIL import Image, ImageChops

from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.core.geometry import PixelBox, ScreenGeometry
from tricky_doors.core.registries import PERCEIVERS

from .grounding_dino import GroundingDinoBackend
from .grounding_labels import WORLD_HOTSPOT_KINDS
from .hotspot_diff import probe_image
from .hotspot_history import (
    HotspotFrame,
    HotspotHistoryProvider,
    HotspotHistoryQuery,
    HotspotMatchConfig,
    HotspotMatchResult,
    HotspotSample,
    match_hotspots,
)
from .identity_session import IdentityEvidence, InventoryEvidence, OnlineIdentitySession
from .inventory_identity import InventoryRecognizer, PerceptualHashInventoryRecognizer, TemplateInventoryRecognizer
from .puzzle_state import PuzzleEvidence, PuzzleExtraction, extract_puzzle
from .qwen_scene import QwenSceneAnalyzer
from .refinement import RefinementConfig
from .scene_identifier import Frame, SceneIdentifier
from .small_objects import class_key
from .targeted_inspection import InspectionRequest, InspectionResult, inspect_target
from .two_stage import GroundedObject, TwoStagePerceiver, TwoStagePrediction
from .validator import validate

_UI_CONTROLS = {"menu", "hint", "back", "currency_plus"}
_MAX_NOISE_PER_CHANNEL = 2
PredictionReuseMode = Literal["off", "exact", "near"]


@dataclass(frozen=True)
class _InferredFrame:
    image: Image.Image
    scene_id: str
    prediction: TwoStagePrediction
    world_ids: tuple[str, ...]

    def compare(self, image: Image.Image, scene_id: str, allow_near: bool) -> tuple[bool, str]:
        if self.image.size != image.size:
            return False, "geometry_changed"
        if self.scene_id != scene_id:
            return False, "scene_changed"
        # A full-resolution channel maximum prevents small changes from being averaged away.
        delta = max(high for _, high in ImageChops.difference(self.image, image).getextrema())
        if delta == 0:
            return True, "exact_frame"
        if delta > _MAX_NOISE_PER_CHANNEL:
            return False, "pixels_changed"
        records = self.prediction.records
        if (not allow_near or records["view_type"] != "room"
                or records["puzzle"]["type_evidence"] or records["puzzle_hints"]
                or records["grid_geometry"]["status"] != "not_requested"):
            return False, "exact_required"
        return True, "minor_noise"


def _world_ids(hotspots: list[Hotspot]) -> tuple[str, ...]:
    return tuple(hotspot.id for hotspot in hotspots if hotspot.kind != "ui")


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


def _hotspots(prediction: TwoStagePrediction, geometry: ScreenGeometry) -> list[tuple[Hotspot, str, float | None]]:
    world = ((*_world_hotspot(obj), obj.provenance, obj.confidence) for obj in prediction.world)
    controls = ((obj.bbox, obj.label, "ui", obj.provenance, None) for obj in prediction.ui if obj.label in _UI_CONTROLS)
    result: dict[str, tuple[Hotspot, str, float | None]] = {}
    for bbox, label, kind, source, score in chain(world, controls):
        if not geometry.contains_bbox(bbox):
            continue
        edges = tuple(round(edge, 4) for edge in geometry.normalize_bbox(bbox))
        key = (kind, class_key(label) if label else None, edges)
        hotspot_id = "hotspot_" + blake2s(repr(key).encode("utf-8"), digest_size=12).hexdigest()
        result.setdefault(hotspot_id, (Hotspot(id=hotspot_id, bbox=bbox, kind=kind, label=label), source, score))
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
        hotspot_history_provider: HotspotHistoryProvider | None = None,
        hotspot_match_config: HotspotMatchConfig | None = None,
        prediction_reuse: PredictionReuseMode = "off",
    ) -> None:
        if prediction_reuse not in ("off", "exact", "near"):
            raise ValueError("prediction_reuse must be 'off', 'exact' or 'near'.")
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
        self.last_puzzle_extraction: PuzzleExtraction | None = None
        self.hotspot_history_provider = hotspot_history_provider
        self.hotspot_match_config = hotspot_match_config or HotspotMatchConfig()
        self.last_hotspot_match: HotspotMatchResult | None = None
        self.prediction_reuse = prediction_reuse
        self.last_prediction_reuse: dict[str, str | float] | None = None
        self._inferred_frame: _InferredFrame | None = None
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

    def inspect_target(self, frame: Frame, request: InspectionRequest) -> InspectionResult:
        """Ground a requested target without advancing the observation or identity registries."""
        try:
            with self.stage("image_preprocessing"):
                image = Image.fromarray(probe_image(frame)[:, :, ::-1])
        except (OSError, ValueError, Image.DecompressionBombError):
            return InspectionResult("invalid_request", ("unreadable_screenshot",))
        return inspect_target(self.pipeline, image, request)

    def observe(self, frame: Frame, step: int) -> Observation:
        self.last_identity_evidence = None
        self.last_hotspot_match = None
        self.last_puzzle_extraction = None
        self.last_prediction_reuse = None
        started = perf_counter()
        session = self._session.fork() if self._session is not None else None
        observation = None
        try:
            observation = self._observe(frame, step, session)
            return observation
        except ObservationUnavailable as exc:
            if session is not None and exc.inventory is not None:
                self.last_identity_evidence = IdentityEvidence(None, exc.inventory)
            raise
        finally:
            if observation is None:
                self._inferred_frame = None
            if self._session is not None and self._session is not session:
                # Identity references survive. The failed frame interrupts adjacency evidence.
                self._session.inventory.previous.clear()
            if self.last_prediction_reuse is not None:
                self.last_prediction_reuse["observation_seconds"] = perf_counter() - started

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

        geometry = ScreenGeometry(image.size)
        allow_near = self.prediction_reuse == "near" and scene.status != "provisional"
        prediction, association = self._predict(image, geometry, scene.scene_id, step, allow_near)
        with self.stage("puzzle_extraction"):
            self.last_puzzle_extraction = _puzzle_from_prediction(image, prediction)
        with self.stage("observation_construction"):
            if session is None:
                items, inventory = _manual_inventory(prediction, geometry), None
            else:
                items, inventory = _online_inventory(image, prediction, geometry, session)
            hotspots, matching = association if association is not None else self._associate_hotspots(
                prediction, geometry, scene.scene_id, step,
            )
            observation = _observation(prediction, geometry, scene.scene_id, step, items, hotspots,
                                       self.last_puzzle_extraction)
        if session is not None:
            if self._session_path:
                try:
                    session.save(self._session_path, create=not self._checkpoint_exists)
                except OSError as exc:
                    raise ObservationUnavailable(f"Could not save the identity checkpoint: {exc}") from exc
                self._checkpoint_exists = True
            self._session = session
            self.last_identity_evidence = IdentityEvidence(scene, inventory)
        self.last_hotspot_match = matching
        if self._inferred_frame is None and self.prediction_reuse != "off":
            self._inferred_frame = _InferredFrame(image, scene.scene_id, prediction, _world_ids(hotspots))
        return observation

    def _predict(
        self, image: Image.Image, geometry: ScreenGeometry, scene_id: str, step: int, allow_near: bool,
    ) -> tuple[TwoStagePrediction, tuple[list[Hotspot], HotspotMatchResult | None] | None]:
        cached = self._inferred_frame
        started = perf_counter()
        outcome, reason = "miss", "empty_cache"
        if self.prediction_reuse == "off":
            outcome, reason = "disabled", "disabled"
        elif cached is not None:
            with self.stage("prediction_reuse"):
                reusable, reason = cached.compare(image, scene_id, allow_near)
                if reusable:
                    refreshed = self.pipeline.refresh_hud(image, cached.prediction)
                    if refreshed is None:
                        reason = "hud_changed"
                    else:
                        hotspots, matching = self._associate_hotspots(refreshed, geometry, scene_id, step)
                        if _world_ids(hotspots) == cached.world_ids:
                            self.last_prediction_reuse = {
                                "outcome": "hit", "reason": reason, "check_seconds": perf_counter() - started,
                                "pipeline_seconds": 0.0,
                            }
                            return refreshed, (hotspots, matching)
                        reason = "hotspot_ids_changed"

        # Only a successfully published observation can populate a new anchor.
        self._inferred_frame = None
        inference_started = perf_counter()
        self.last_prediction_reuse = {
            "outcome": outcome, "reason": reason, "check_seconds": inference_started - started,
        }
        try:
            prediction = self.pipeline.predict(image)
        finally:
            self.last_prediction_reuse["pipeline_seconds"] = perf_counter() - inference_started
        return prediction, None

    def _associate_hotspots(
        self, prediction: TwoStagePrediction, geometry: ScreenGeometry, scene_id: str, step: int,
    ) -> tuple[list[Hotspot], HotspotMatchResult | None]:
        detections = _hotspots(prediction, geometry)
        ordinary = [hotspot for hotspot, _, _ in detections]
        if self.hotspot_history_provider is None:
            return ordinary, None
        query = HotspotHistoryQuery(scene_id, geometry, step, prediction.records.get("view_type"))
        history = self.hotspot_history_provider(query)
        if history is None or history.context.scene_id != scene_id:
            return ordinary, None

        excluded = tuple(dict.fromkeys((
            *(tuple(box) for box in prediction.records.get("excluded_ui_regions", ())),
            *(slot.bbox for slot in prediction.inventory),
        )))
        session_step = step if history.session_step is None else history.session_step
        frame = HotspotFrame(history.context, geometry, session_step, excluded)
        samples = [
            HotspotSample(frame, hotspot.bbox, hotspot.kind, hotspot.label, source, score)
            for hotspot, source, score in detections
        ]
        matching = match_hotspots(frame, samples, history.records, config=self.hotspot_match_config)
        # Reserve IDs even when the current association is ambiguous or the
        # history belongs to another state of the same scene.
        used = {row.hotspot_id for row in history.records if row.current.frame.context.scene_id == scene_id}
        defaults = {hotspot.id for hotspot in ordinary}
        output = []
        for hotspot, association in zip(ordinary, matching.associations, strict=True):
            hotspot_id = association.hotspot_id
            if hotspot_id is None:
                hotspot_id = hotspot.id
                if hotspot_id in used:
                    seed = repr((frame.context, frame.step, hotspot_id)).encode("utf-8")
                    base = "hotspot_" + blake2s(seed, digest_size=12).hexdigest()
                    hotspot_id = base
                    suffix = 0
                    while hotspot_id in used or hotspot_id in defaults:
                        suffix += 1
                        hotspot_id = f"{base}_{suffix}"
            used.add(hotspot_id)
            output.append(hotspot.model_copy(update={"id": hotspot_id}))
        return output, matching


def _puzzle_from_prediction(image: Image.Image, prediction: TwoStagePrediction) -> PuzzleExtraction | None:
    records = prediction.records
    if records.get("view_type") not in {"puzzle", "close_up"}:
        return None
    puzzle = records["puzzle"]
    grid = records["grid_geometry"]
    kind = puzzle.get("solver_kind_candidate", puzzle["type"])
    if kind == "unknown" and grid["status"] == "located":
        kind = "keypad"
    if kind == "unknown" and records["view_type"] != "puzzle":
        return None
    panel = puzzle.get("panel")
    region = panel["bbox"] if panel else records.get("foreground_bbox")
    # A full-frame foreground fallback does not locate a sliding panel.
    if region == (0, 0, *image.size):
        region = None
    boxes = ()
    if kind in {"queens", "chessboard"}:
        boxes = tuple(obj.bbox for obj in prediction.world if obj.label_status != "unknown"
                      and class_key(obj.label) in {"queen", "chess queen", "chess piece"})
    evidence = PuzzleEvidence(kind, region, tuple(row["bbox"] for row in grid["cells"]), boxes)
    return extract_puzzle(image, evidence)


def _observation(
    prediction: TwoStagePrediction, geometry: ScreenGeometry, scene_id: str, step: int,
    inventory: list[InventoryItem], hotspots: list[Hotspot], puzzle: PuzzleExtraction | None,
) -> Observation:
    analyzer = prediction.records["analyzer"]["model"]
    grounder = prediction.records["grounder"]["model"]
    observation = Observation(
        step=step,
        scene_id=scene_id,
        hotspots=hotspots,
        inventory=inventory,
        puzzle_kind=puzzle.kind if puzzle and puzzle.status == "ready" else None,
        puzzle_state=puzzle.state if puzzle and puzzle.status == "ready" else None,
        source=f"{analyzer} + {grounder}",
        # The contract requires a number. No observation-wide score has been calibrated.
        confidence=0.0,
    )
    if problems := validate(observation, geometry.size):
        raise ObservationUnavailable("; ".join(problems))
    return observation
