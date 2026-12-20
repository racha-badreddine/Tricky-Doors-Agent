"""Opt-in agent adapter for the Qwen and Grounding DINO screenshot pipeline."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from hashlib import blake2s
from itertools import chain
from pathlib import Path
from time import perf_counter
from typing import Literal

from PIL import Image, ImageChops

from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.core.geometry import PixelBox, ScreenGeometry
from tricky_doors.core.registries import PERCEIVERS

from .box_filter import BoxFilterConfig, filter_world
from .closeup_panel import closeup_panel
from .collectibles import (
    CONFIRMED_COLLECTIBLE_PROVENANCE,
    NATIVE_COLLECTIBLE_PROVENANCE,
    CollectibleRecoveryConfig,
    InferenceBudget,
)
from .grounding_dino import DINO_BATCH_SIZE, GENERIC_V1_PROMPTS, GroundingDinoBackend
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
from .hud import POSITIONED_HUD_LABELS
from .hud_guard import HudFilterConfig
from .hybrid import RoomReference
from .identity_session import IdentityEvidence, InventoryEvidence, OnlineIdentitySession
from .inventory_identity import InventoryRecognizer, PerceptualHashInventoryRecognizer, TemplateInventoryRecognizer
from .inventory_labels import InventoryLabeler
from .puzzle_recognition import PuzzleRecognition, recognize_puzzle
from .puzzle_state import PuzzleEvidence, PuzzleExtraction, extract_puzzle
from .qwen3 import QWEN3_REVISIONS, Qwen3Analyzer, Qwen3Pipeline
from .qwen_scene import QwenSceneAnalyzer, QwenSceneResponseError
from .refinement import RefinementConfig
from .scene_identifier import Frame, SceneIdentifier
from .small_objects import class_key
from .targeted_inspection import InspectionRequest, InspectionResult, inspect_target
from .two_stage import GroundedObject, TwoStagePerceiver, TwoStagePrediction, collectible_object_key
from .validator import validate

_UI_CONTROLS = {"menu", "hint", "back", "currency_plus"}
_MAX_NOISE_PER_CHANNEL = 2
_MAX_ROOM_REFERENCES = 16
PredictionReuseMode = Literal["off", "exact", "near"]
InferenceMode = Literal["qwen_dino", "hybrid"]
InferenceStats = dict[str, str | float | dict]


@dataclass(frozen=True)
class _InferredFrame:
    image: Image.Image
    scene_id: str
    prediction: TwoStagePrediction
    world_ids: tuple[str, ...]
    puzzle_kind: str | None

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
        if (not allow_near or self.puzzle_kind is not None or records["view_type"] != "room" or records.get("closeup_panel")
                or records["puzzle"]["type_evidence"] or records["puzzle_hints"]
                or records["grid_geometry"]["status"] != "not_requested"
                or records.get("collectible_recovery", {}).get("accepted")):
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
    kinds = prediction.world_kinds if prediction.world_kinds is not None else (None,) * len(prediction.world)
    world = ((*_world_hotspot(obj, kind), obj.provenance, obj.confidence)
             for obj, kind in zip(prediction.world, kinds, strict=True))
    positioned = POSITIONED_HUD_LABELS if "hud_filter" in prediction.records else set()
    controls = ((obj.bbox, obj.label, "ui", obj.provenance, None)
                for obj in prediction.ui if obj.label in _UI_CONTROLS or obj.label in positioned)
    result: dict[str, tuple[Hotspot, str, float | None]] = {}
    for bbox, label, kind, source, score in chain(world, controls):
        if not geometry.contains_bbox(bbox):
            continue
        edges = tuple(round(edge, 4) for edge in geometry.normalize_bbox(bbox))
        key = (kind, class_key(label) if label else None, edges)
        hotspot_id = "hotspot_" + blake2s(repr(key).encode("utf-8"), digest_size=12).hexdigest()
        state = "passive" if kind == "ui" and label in positioned else None
        hotspot = Hotspot(id=hotspot_id, bbox=bbox, kind=kind, label=label, state=state)
        result.setdefault(hotspot_id, (hotspot, source, score))
    return list(result.values())


def _world_hotspot(obj: GroundedObject, kind: str | None = None) -> tuple[PixelBox, str | None, str]:
    label = obj.label if obj.label_status != "unknown" and obj.label != "unknown" else None
    if kind is None:
        kind = WORLD_HOTSPOT_KINDS.get(class_key(label), "unknown") if label else "unknown"
        if label and obj.provenance in {CONFIRMED_COLLECTIBLE_PROVENANCE, NATIVE_COLLECTIBLE_PROVENANCE}:
            kind = "item"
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
        inference_mode: InferenceMode = "qwen_dino",
        box_filter: dict | None = None,
        hud_filter: dict | None = None,
        direct_grounding: bool = False,
        collectible_recovery: dict | None = None,
        model: str = QwenSceneAnalyzer.model_id,
        live_telemetry: bool = False,
        inventory_labels: bool = False,
    ) -> None:
        if prediction_reuse not in ("off", "exact", "near"):
            raise ValueError("prediction_reuse must be 'off', 'exact' or 'near'.")
        if inference_mode not in ("qwen_dino", "hybrid"):
            raise ValueError("inference_mode must be 'qwen_dino' or 'hybrid'.")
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
        self.inference_mode = inference_mode
        self.live_telemetry = live_telemetry or model in QWEN3_REVISIONS
        self.box_filter = BoxFilterConfig(**(box_filter or {}))
        self.last_inference: InferenceStats | None = None
        self._room_references: dict[str, RoomReference] = {}
        self.stage = nullcontext
        self._inventory_labeler: InventoryLabeler | None = None
        settings = dict(
            inventory_recognizer=_recognizer(inventory_templates, inventory_method),
            hud_filter=HudFilterConfig(**(hud_filter or {})),
            collectible_recovery=CollectibleRecoveryConfig(**(collectible_recovery or {})),
        )
        if model in QWEN3_REVISIONS:
            analyzer = Qwen3Analyzer(model, device, visual_tokens)
            self.pipeline = Qwen3Pipeline(analyzer, box_filter=self.box_filter, **settings)
            if inventory_labels:
                self._inventory_labeler = InventoryLabeler()
        elif model == QwenSceneAnalyzer.model_id:
            self.pipeline = TwoStagePerceiver(
                QwenSceneAnalyzer(device, visual_tokens, direct_grounding=direct_grounding),
                GroundingDinoBackend(device), RefinementConfig(24), retry_missed=2, **settings,
            )
        else:
            raise ValueError(f"Unsupported live perception model: {model!r}")

    def profile(self) -> dict:
        analyzer = self.pipeline.analyzer
        native = isinstance(self.pipeline, Qwen3Pipeline)
        grounder = None if native else self.pipeline.grounder
        runtime = getattr(analyzer, "_runtime", None)
        precision = getattr(analyzer, "runtime_info", {})
        if runtime and not native:
            precision = {"device": str(runtime[3]), "dtype": str(runtime[2].dtype)}
        return {
            "model": analyzer.model_id, "revision": analyzer.revision,
            "grounder": grounder.model_id if grounder else None,
            "grounder_revision": grounder.revision if grounder else None,
            "inference_mode": "native" if native else self.inference_mode,
            "visual_tokens": analyzer.visual_tokens,
            "direct_grounding": native or analyzer.direct_grounding,
            "collectible_recovery": asdict(self.pipeline.collectible_recovery),
            "box_filter": asdict(self.box_filter), "hud_filter": asdict(self.pipeline.hud_filter),
            "prediction_reuse": self.prediction_reuse, **precision,
            "inventory_labels": self._inventory_labeler is not None,
        }

    @contextmanager
    def live_resident(self):
        """Load the exact selected pipeline before serving any live requests."""
        if isinstance(self.pipeline, Qwen3Pipeline):
            self.pipeline.analyzer.load()
            yield
        else:
            with self.pipeline.analyzer.resident():
                self.pipeline.grounder._load()
                yield

    def _load_session(self, resume: bool) -> OnlineIdentitySession:
        if resume:
            if self._session_path is None:
                raise ValueError("Set identity_session_path to resume an identity session.")
            return OnlineIdentitySession.load(self._session_path)
        if self._session_path and self._session_path.exists():
            raise FileExistsError("Identity checkpoint exists. Use a new path or set resume_identity_session.")
        return OnlineIdentitySession()

    def export_identity(self) -> dict | None:
        """The identity session (scene and item IDs) as data, or ``None`` without online identities."""
        return self._session.to_payload() if self._session is not None else None

    def import_identity(self, payload: dict) -> None:
        """Continue an exploration started on another server: the same scenes and items get the same IDs."""
        if self._session is None:
            raise ValueError("importing identities needs identity_mode online")
        self._session = OnlineIdentitySession.from_payload(payload)
        self._inferred_frame = None
        self._room_references.clear()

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
        if isinstance(self.pipeline, Qwen3Pipeline):
            request = replace(request, budget=replace(request.budget, max_calls=min(1, request.budget.max_calls)))
            return inspect_target(self.pipeline, image, request, foreground_panel=closeup_panel(image))
        return inspect_target(self.pipeline, image, request)

    def _gpu_snapshot(self, *, reset=False):
        runtime = getattr(self.pipeline.analyzer, "_runtime", None)
        if runtime is None or not str(runtime[3]).startswith("cuda"):
            return None
        torch, _, _, device = runtime
        cuda_device = torch.device(device)
        torch.cuda.synchronize(cuda_device)
        if reset:
            torch.cuda.reset_peak_memory_stats(cuda_device)
        return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(cuda_device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(cuda_device)}

    def observe(self, frame: Frame, step: int) -> Observation:
        self.last_identity_evidence = None
        self.last_hotspot_match = None
        self.last_puzzle_extraction = None
        self.last_prediction_reuse = None
        self.last_inference = None
        started = perf_counter()
        session = self._session.fork() if self._session is not None else None
        observation = None
        if self.live_telemetry:
            self._gpu_snapshot(reset=True)
        try:
            observation = self._observe(frame, step, session)
            return observation
        except ObservationUnavailable as exc:
            if session is not None and exc.inventory is not None:
                self.last_identity_evidence = IdentityEvidence(None, exc.inventory)
            raise
        finally:
            if self.live_telemetry and self.last_inference is not None:
                self.last_inference["backend"] = self.profile()
                self.last_inference["perception_seconds"] = perf_counter() - started
                if memory := self._gpu_snapshot():
                    self.last_inference["gpu_memory"] = memory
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
        prediction, association = self._predict(image, geometry, scene.scene_id, scene.status, step, allow_near)
        started = perf_counter()
        with self.stage("puzzle_recognition"):
            recognition = _recognize_prediction(image, prediction)
        recognition_seconds = perf_counter() - started
        with self.stage("puzzle_extraction"):
            puzzle = self.last_puzzle_extraction = _puzzle_from_prediction(image, prediction, recognition)
        if self.last_inference is not None:
            self.last_inference["puzzle"] = {
                **asdict(recognition), "confidence": recognition.confidence, "recognition_seconds": recognition_seconds,
                "extraction_status": puzzle.status if puzzle else "not_attempted",
                "extraction_reason": puzzle.reason if puzzle else None,
                "extraction_source": puzzle.provenance if puzzle else None,
            }
        with self.stage("observation_construction"):
            hidden = puzzle is not None and not prediction.records["ui_visibility"]["inventory_strip"]
            if hidden:
                items, inventory = [], InventoryEvidence("unavailable")
                if session is not None:
                    session.inventory.previous.clear()
            elif session is None:
                items, inventory = _manual_inventory(prediction, geometry), None
            else:
                items, inventory = _online_inventory(image, prediction, geometry, session)
            if self._inventory_labeler is not None:
                if hidden:
                    self.last_inference["inventory_labels"] = {"status": "hidden", "attempt": {"invoked": False}}
                else:
                    items = self._label_inventory(image, prediction, items)
            hotspots, matching = association if association is not None else self._associate_hotspots(
                prediction, geometry, scene.scene_id, step,
            )
            if matching and matching.hud_rejections and self.last_inference is not None:
                self.last_inference["hud_history"] = {"rejections": matching.hud_rejections}
            observation = _observation(prediction, geometry, scene.scene_id, step, items, hotspots, puzzle,
                                       inventory_known=not hidden)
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
            self._inferred_frame = _InferredFrame(image, scene.scene_id, prediction, _world_ids(hotspots), recognition.kind)
        if (self.inference_mode == "hybrid" and scene.status != "provisional"
                and self.last_inference is not None and self.last_inference["path"] == "qwen_dino"):
            self._room_references.pop(scene.scene_id, None)
            self._room_references[scene.scene_id] = RoomReference(image, prediction, recognition.kind)
            if len(self._room_references) > _MAX_ROOM_REFERENCES:
                del self._room_references[next(iter(self._room_references))]
        return observation

    def _label_inventory(self, image: Image.Image, prediction: TwoStagePrediction,
                         items: list[InventoryItem]) -> list[InventoryItem]:
        slots = {slot.tap_point: slot.bbox for slot in prediction.inventory}
        crops = {item.id: image.crop(slots[item.xy]) for item in items if item.xy in slots}
        labels, audit = self._inventory_labeler.recognize(crops, self.pipeline.analyzer)
        stats = self.last_inference
        stats["inventory_labels"] = audit
        if audit["attempt"]["invoked"]:
            calls = stats.setdefault("model_calls", {"qwen_generations": 0, "dino_batches": 0, "recovery_batches": 0})
            calls["qwen_generations"] += 1
            stats["qwen_seconds"] += audit["attempt"]["seconds"]
        return [item.model_copy(update={"label": labels.get(item.id)}) for item in items]

    def _predict(
        self, image: Image.Image, geometry: ScreenGeometry, scene_id: str, scene_status: str, step: int, allow_near: bool,
    ) -> tuple[TwoStagePrediction, tuple[list[Hotspot], HotspotMatchResult | None] | None]:
        cached = self._inferred_frame
        started = perf_counter()
        outcome, reason = "miss", "empty_cache"
        cache_hud_rejections: list[dict] = []
        if self.prediction_reuse == "off":
            outcome, reason = "disabled", "disabled"
        elif cached is not None:
            with self.stage("prediction_reuse"):
                reusable, reason = cached.compare(image, scene_id, allow_near)
                if reusable and reason == "minor_noise" and isinstance(self.pipeline, Qwen3Pipeline):
                    if closeup_panel(image) is not None:
                        reusable, reason = False, "closeup_panel_present"
                if reusable:
                    options = {"rejections": cache_hud_rejections} if self.pipeline.hud_filter.enabled else {}
                    refreshed = self.pipeline.refresh_hud(image, cached.prediction, **options)
                    if refreshed is None:
                        reason = "hud_changed"
                    else:
                        hotspots, matching = self._associate_hotspots(refreshed, geometry, scene_id, step)
                        if _world_ids(hotspots) == cached.world_ids:
                            self.last_inference = {
                                "path": "cache_hit", "reason": reason,
                                "qwen_seconds": 0.0, "dino_seconds": 0.0, "generic_dino_seconds": 0.0,
                            }
                            if audit := refreshed.records.get("box_filter"):
                                self.last_inference["box_filter"] = {**audit, "reused": True}
                            if audit := refreshed.records.get("hud_filter"):
                                self.last_inference["hud_filter"] = {**audit, "reused": True}
                            for name in ("direct_grounding", "collectible_recovery"):
                                if audit := refreshed.records.get(name):
                                    self.last_inference[name] = {**audit, "reused": True}
                            config = self.pipeline.collectible_recovery
                            if config.enabled:
                                self.last_inference["model_calls"] = InferenceBudget(
                                    config.max_model_calls, config.max_recovery_calls,
                                ).record()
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
            prediction = self._run_models(image, geometry, scene_id, scene_status)
        finally:
            self.last_prediction_reuse["pipeline_seconds"] = perf_counter() - inference_started
            if cache_hud_rejections and self.last_inference is not None:
                self.last_inference["cache_hud_filter"] = {"rejections": cache_hud_rejections}
        return prediction, None

    def _run_models(
        self, image: Image.Image, geometry: ScreenGeometry, scene_id: str, scene_status: str,
    ) -> TwoStagePrediction:
        stats: InferenceStats = {
            "path": "qwen_dino", "qwen_seconds": 0.0, "dino_seconds": 0.0, "generic_dino_seconds": 0.0,
        }
        self.last_inference = stats
        if isinstance(self.pipeline, Qwen3Pipeline):
            stats.update(path="qwen3_native", reason="native_grounding",
                         fallback_reason="hybrid_uses_native_only" if self.inference_mode == "hybrid" else None)
            with self._time_model_stages(stats, None):
                try:
                    prediction = self.pipeline.predict(image)
                finally:
                    attempts = self.pipeline.attempts
                    stats["qwen_attempts"] = attempts
                    stats["model_calls"] = {
                        "qwen_generations": sum(bool(row.get("invoked")) for row in attempts),
                        "dino_batches": 0,
                        "recovery_batches": sum(row["stage"] == "recovery" and bool(row.get("invoked")) for row in attempts),
                    }
            return self._record_prediction(prediction, geometry, stats)
        config = self.pipeline.collectible_recovery
        budget = InferenceBudget(config.max_model_calls, config.max_recovery_calls) if config.enabled else None
        collectible_hints: tuple[str, ...] = ()
        with self._time_model_stages(stats, budget):
            if self.inference_mode == "qwen_dino":
                stats["reason"] = "baseline_mode"
            elif scene_status == "registered":
                stats["reason"] = "new_scene"
            elif scene_status == "provisional":
                stats["reason"] = "provisional_scene"
            else:
                stats["reason"] = "known_scene"
                reference = self._room_references.get(scene_id)
                fallback = reference.fallback_reason(geometry) if reference else "missing_scene_semantics"
                if budget is not None and reference is not None:
                    collectible_hints = tuple(dict.fromkeys(
                        key for obj in reference.prediction.world
                        if obj.label_status == "supported" and (key := collectible_object_key(obj))
                    ))
                    generic_batches = (len(GENERIC_V1_PROMPTS) + DINO_BATCH_SIZE - 1) // DINO_BATCH_SIZE
                    if collectible_hints:
                        fallback = "collectibles_need_fresh_check"
                    elif budget.remaining < generic_batches + 4:
                        fallback = fallback or "collectible_budget_reserved"
                if reference is not None and fallback is None:
                    stats["path"] = "generic_dino"
                    generic = self._model_prediction(image, geometry, stats, generic=True, budget=budget)
                    if budget is not None:
                        collectible_hints = tuple(dict.fromkeys(
                            key for obj in generic.puzzle_world or generic.world if (key := collectible_object_key(obj))
                        ))
                    if collectible_hints:
                        fallback = "generic_collectibles_need_confirmation"
                    else:
                        prediction, fallback = reference.corroborate(image, generic, scene_id, self.hotspot_match_config)
                        if prediction is not None:
                            return prediction
                    if "box_filter" in stats:
                        stats["generic_box_filter"] = stats.pop("box_filter")
                    if "hud_filter" in stats:
                        stats["generic_hud_filter"] = stats.pop("hud_filter")
                    stats["path"] = "qwen_dino"
                if fallback is not None:
                    stats["fallback_reason"] = fallback
            return self._model_prediction(image, geometry, stats, budget=budget, collectible_hints=collectible_hints)

    def _model_prediction(
        self, image: Image.Image, geometry: ScreenGeometry, stats: InferenceStats, *, generic: bool = False,
        budget: InferenceBudget | None = None, collectible_hints: tuple[str, ...] = (),
    ) -> TwoStagePrediction:
        predict = self.pipeline.predict_generic if generic else self.pipeline.predict
        options = {"deduplicate_world": False} if self.box_filter.enabled else {}
        if budget is not None:
            options["budget"] = budget
        if collectible_hints:
            options["collectible_hints"] = collectible_hints
        try:
            prediction = predict(image, **options)
        except QwenSceneResponseError as exc:
            if self.live_telemetry:
                stats["qwen_attempts"] = exc.attempts
            raise
        if self.live_telemetry:
            stats["qwen_attempts"] = prediction.records.get("qwen_scene_attempts", [])
        return self._record_prediction(prediction, geometry, stats)

    def _record_prediction(
        self, prediction: TwoStagePrediction, geometry: ScreenGeometry, stats: InferenceStats,
    ) -> TwoStagePrediction:
        for name in ("direct_grounding", "collectible_recovery"):
            if audit := prediction.records.get(name):
                stats[name] = {**audit, "reused": False}
        if audit := prediction.records.get("hud_filter"):
            stats["hud_filter"] = {**audit, "reused": False}
        if not self.box_filter.enabled:
            return prediction
        with self.stage("box_filter"):
            prediction = filter_world(prediction, geometry, self.box_filter)
        stats["box_filter"] = {**prediction.records["box_filter"], "reused": False}
        return prediction

    @contextmanager
    def _time_model_stages(self, stats: InferenceStats, budget: InferenceBudget | None = None) -> Iterator[None]:
        stage = self.pipeline.stage

        @contextmanager
        def timed(name: str) -> Iterator[None]:
            with stage(name):
                started = perf_counter()
                try:
                    yield
                finally:
                    if name == "qwen":
                        stats["qwen_seconds"] += perf_counter() - started
                    elif name in {"dino", "generic_dino"}:
                        elapsed = perf_counter() - started
                        stats["dino_seconds"] += elapsed
                        if name == "generic_dino":
                            stats["generic_dino_seconds"] = elapsed

        self.pipeline.stage = timed
        try:
            yield
        finally:
            self.pipeline.stage = stage
            if budget is not None:
                stats["model_calls"] = budget.record()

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
        hud_overlap = prediction.records.get("hud_filter", {}).get("overlap_fraction")
        frame = HotspotFrame(history.context, geometry, session_step, excluded, hud_overlap,
                             foreground_panel=prediction.records.get("closeup_panel"))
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


def _recognize_prediction(image: Image.Image, prediction: TwoStagePrediction) -> PuzzleRecognition:
    world = prediction.world if prediction.puzzle_world is None else prediction.puzzle_world
    return recognize_puzzle(image, prediction.records, (part.label for part in world if part.label_status != "unknown"))


def _puzzle_from_prediction(
    image: Image.Image, prediction: TwoStagePrediction, recognition: PuzzleRecognition | None = None,
) -> PuzzleExtraction | None:
    recognition = recognition or _recognize_prediction(image, prediction)
    kind = recognition.kind
    if kind is None:
        return None
    boxes = ()
    if kind in {"queens", "chessboard"}:
        puzzle_world = prediction.puzzle_world if prediction.puzzle_world is not None else prediction.world
        boxes = tuple(obj.bbox for obj in puzzle_world if obj.label_status != "unknown"
                      and class_key(obj.label) in {"queen", "chess queen", "chess piece"})
    grid_cells = prediction.records.get("grid_geometry", {}).get("cells", ())
    cells = tuple(row["bbox"] for row in grid_cells) if kind == "keypad" else ()
    evidence = PuzzleEvidence(kind, recognition.region, cells, boxes)
    return extract_puzzle(image, evidence)


def _observation(
    prediction: TwoStagePrediction, geometry: ScreenGeometry, scene_id: str, step: int,
    inventory: list[InventoryItem], hotspots: list[Hotspot], puzzle: PuzzleExtraction | None,
    *, inventory_known: bool,
) -> Observation:
    analyzer = prediction.records["analyzer"]["model"]
    grounder = prediction.records["grounder"]["model"]
    source = analyzer if analyzer == grounder else f"{analyzer} + {grounder}" if analyzer else f"{grounder} (generic v1)"
    observation = Observation(
        step=step,
        scene_id=scene_id,
        hotspots=hotspots,
        inventory=inventory,
        inventory_known=inventory_known,
        puzzle_kind=puzzle.kind if puzzle and puzzle.status != "finished" else None,
        puzzle_state=puzzle.state if puzzle and puzzle.status == "ready" else None,
        source=source,
        # The contract requires a number. No observation-wide score has been calibrated.
        confidence=0.0,
    )
    if problems := validate(observation, geometry.size):
        raise ObservationUnavailable("; ".join(problems))
    return observation
