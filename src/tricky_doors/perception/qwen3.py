"""Resident Qwen3-VL direct grounding for the live phone pipeline."""
from __future__ import annotations

import json
import re
from time import perf_counter

from PIL import ImageDraw
from PIL.Image import Image
from pydantic import ValidationError

from tricky_doors.core.geometry import PixelBox, ScreenGeometry

from .box_filter import BoxFilterConfig, filter_world
from .closeup_panel import closeup_panel
from .collectibles import NATIVE_COLLECTIBLE_PROVENANCE, collectible_key
from .grounding_labels import grounding_subject, is_attachment_point
from .hud import is_hud_label
from .puzzle_inspection import inspect_puzzle_type, inspect_solver_puzzle_type
from .refinement import RefinementConfig
from .scene_analysis import RecoveredSceneAnalysis, SceneAnalysis, SceneJSONError, parse_analysis, recover_actionable_prefix
from .small_objects import class_key, visible_phrase
from .two_stage import GroundedObject, PredictionHUD, TwoStagePrediction, _focus, _iou, _non_hud_label, _same_instance

QWEN3_REVISIONS = {
    "Qwen/Qwen3-VL-4B-Instruct": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
    "Qwen/Qwen3-VL-8B-Instruct": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
}
NORMALIZED = ScreenGeometry((1000, 1000))
MAX_GENERATIONS = 2
MAX_WORLD_BOXES = 10
MAX_DECODED_ROWS = 64
_COLLECTIBLE_SCOPE_IOU = 0.85
_LOCK_TARGET = re.compile(r"\b(?:lock|lock plate|padlock)$")
_KEYHOLE_MENTION = re.compile(r"\b(?:key[ -]?holes?|key slots?)\b", re.IGNORECASE)
# The prompt of the 20 Dec emulator run (5 failed answers in 103 frames). A tighter wording tried later that day
# made the model answer in other shapes (rows with scene fields mixed in) on both Colab smoke frames.
BOX_FORMAT = """Return one compact JSON object, with "actionable_boxes" first. Each row is
{"label":"short object name","collectible":false,"bbox_2d":[x1,y1,x2,y2]}.
Use tight integer XYXY edges normalized 0–1000 on the supplied image. Mark visible loose pickable
items collectible=true. Ignore HUD, inventory icons, printed symbols, and hidden objects.
Use [] only when no candidate can be localized. Never guess coordinates. No Markdown or prose."""
FULL_PROMPT = BOX_FORMAT + """
Give up to 14 visible interaction candidates, one box per physical instance. Put loose items first,
including tiny keys, notes, or tools, then controls and objects the player could interact with.
Next give "view_type": "room", "close_up", or "puzzle". For a framed close-up or puzzle only, give
"foreground_region" as its outer XYXY box in the same units; omit it if the view fills the image.
For a puzzle give up to two short "puzzle_hints" on its family and structure. Use "scene_description"
(up to eight words) only to clarify the view or identify reference sheets or instructions.
If a visible candidate cannot be localized, name it once in "foreground_objects" (up to 6), or in
"small_objects" as {"label":"short loose item name","parent":"visible containing object name"}.
Omit empty optional fields. Do not repeat boxed names in lists or describe background scenery."""
NAMED_PROMPT = BOX_FORMAT + """
Return at most 10 boxes and then "view_type":"close_up". Localize only visibly matching objects: """
CROP_PROMPT = BOX_FORMAT + """
In this crop, return at most 6 boxes for visible loose collectibles only, then "view_type":"close_up"."""
OUTPUT_LIMITS = {"full": 832, "retry": 576, "named": 640, "recovery": 384}


def _lock_slot_aliases(
    objects: list[GroundedObject], scene: SceneAnalysis, geometry: ScreenGeometry,
) -> dict[GroundedObject, GroundedObject]:
    """Use the grounded lock as the target when its slots get boxed as a cluster of generic keys."""
    if not any(_KEYHOLE_MENTION.search(hint) for hint in (*scene.puzzle_hints, scene.scene_description)):
        return {}
    generic_keys = [obj for obj in objects if obj.label in {"key", "keys"}
                    and obj.provenance == NATIVE_COLLECTIBLE_PROVENANCE]
    aliases = {}
    for lock in objects:
        if lock.provenance == NATIVE_COLLECTIBLE_PROVENANCE or not _LOCK_TARGET.search(grounding_subject(lock.label)):
            continue
        target = ScreenGeometry(geometry.size, lock.bbox)
        contained = [key for key in generic_keys if key.bbox != lock.bbox and target.contains_bbox(key.bbox)]
        # Multiple distinct key boxes confined to a lock with reported keyholes are weak pickup evidence.
        # A lone or specifically named key can still be a separate object on the plate.
        if len(contained) >= 3:
            aliases.update((key, lock) for key in contained)
    return aliases


def _target_names(scene: SceneAnalysis) -> tuple[str, ...]:
    candidates = [hint.label for hint in scene.small_objects] + scene.foreground_objects + scene.possible_interaction_targets
    return tuple(dict.fromkeys(
        name[:96] for name in candidates if visible_phrase(name) and not is_hud_label(name)
    ))[:10]


_SCENE_KEYS = ("view_type", "scene_description", "foreground_region", "foreground_objects", "background_objects",
               "ui_objects", "puzzle_hints", "possible_interaction_targets", "small_objects", "grid")
_ROW_KEYS = ("label", "collectible", "bbox_2d")


_PANEL_LABEL_DROP = re.compile(r"^(?:a |an |the )?(?:close[- ]?up|view|image|picture)(?: of)?\s+", re.IGNORECASE)


_PANEL_LABEL_TAIL = {"a", "an", "the", "and", "with", "of", "for", "on", "in", "to", "or"}


def _panel_label(*scenes: SceneAnalysis) -> str:
    """A short name for a close-up's main object, from the model's own words about the view: hints and named
    objects first ("metal plate with keyholes"), then the description, the first look before the second."""
    texts = [text for scene in scenes for text in (*scene.foreground_objects, *scene.puzzle_hints)]
    texts += [scene.scene_description for scene in scenes]
    for text in texts:
        name = _PANEL_LABEL_DROP.sub("", " ".join(str(text or "").replace(",", " ").split())).strip(" .").casefold()
        words = name.split()[:6]
        while words and words[-1] in _PANEL_LABEL_TAIL:
            words.pop()
        if words and "room" not in words and visible_phrase(" ".join(words)):
            return " ".join(words)
    return "close-up object"


def _first_object(text: str) -> str | None:
    """The answer as one scene object: the first complete scene object of ``text``, or one rebuilt from box rows
    (a top-level array of rows, rows one after another, rows carrying scene fields). ``None`` if nothing usable."""
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        return None
    decoder, values, i = json.JSONDecoder(), [], min(starts)
    while i < len(text):
        try:
            value, i = decoder.raw_decode(text, i)
        except (ValueError, RecursionError):
            break
        values.append(value)
        while i < len(text) and text[i] in " \t\r\n,":
            i += 1
        if i < len(text) and text[i] not in "{[":
            break
    if not values:
        return None
    if isinstance(values[0], dict) and isinstance(values[0].get("actionable_boxes"), list):
        return json.dumps(values[0])                       # a complete answer: what follows it is ignored
    rows: list[dict] = []
    scene: dict = {}
    for value in values:
        for entry in value if isinstance(value, list) else [value]:
            if not isinstance(entry, dict):
                continue
            if isinstance(entry.get("actionable_boxes"), list):
                rows += entry["actionable_boxes"]
            elif "bbox_2d" in entry:
                rows.append({key: entry[key] for key in _ROW_KEYS if key in entry})
            scene.update({key: entry[key] for key in _SCENE_KEYS if key in entry and key not in scene})
    if not rows:
        return None
    if scene.get("view_type") not in ("room", "close_up", "puzzle"):
        scene["view_type"] = "room"
    if not isinstance(scene.get("scene_description"), str):
        scene.pop("scene_description", None)
    return json.dumps({"actionable_boxes": rows, **scene})


def parse_native(text: str, geometry: ScreenGeometry, *, recovery: bool = False, allow_empty: bool = False,
                 attempt: dict | None = None):
    """Validate each complete row before mapping it to screenshot pixels."""
    parse_status = "complete"
    try:
        try:
            scene = parse_analysis(text, native_grounding=True)
        except SceneJSONError as exc:
            # 20 Dec Colab smoke tests: a complete answer followed by more output ("unexpected content after the
            # JSON object"), and answers made of box rows with scene fields mixed in ("view_type: Field required").
            if exc.kind not in {"invalid_envelope", "invalid_schema"} or (first := _first_object(text)) is None:
                raise
            scene = parse_analysis(first, native_grounding=True)
            parse_status = "reshaped" if exc.kind == "invalid_schema" else "trailing_content"
    except SceneJSONError as exc:
        if exc.kind not in {"truncated_json", "malformed_json"}:
            raise
        fields = recover_actionable_prefix(text, MAX_DECODED_ROWS)
        if not fields or not (fields["actionable_boxes"] or fields.get("foreground_objects")
                              or fields.get("small_objects")):
            raise
        if fields.get("view_type") not in ("room", "close_up", "puzzle"):
            fields.pop("view_type", None)
        description = fields.get("scene_description")
        if not isinstance(description, str) or not description.strip():
            fields.pop("scene_description", None)
        # Keep independently decoded rows even if an optional scene field is unusable.
        semantics = {}
        for key, value in fields.items():
            if key not in {
                "view_type", "scene_description", "foreground_region", "foreground_objects",
                "background_objects", "ui_objects", "puzzle_hints", "possible_interaction_targets", "small_objects", "grid",
            }:
                continue
            try:
                json.dumps(value, ensure_ascii=False).encode("utf-8")
            except UnicodeEncodeError:
                continue
            semantics[key] = value
        try:
            scene = RecoveredSceneAnalysis.model_validate(semantics)
        except ValidationError as error:
            raise SceneJSONError("invalid_schema", str(error)) from error
        scene.actionable_boxes = fields["actionable_boxes"]
        parse_status = "truncated_prefix" if exc.kind == "truncated_json" else "malformed_prefix"
        if attempt is not None:
            attempt["recovered_error"] = {"kind": exc.kind, "message": str(exc)}
    if attempt is not None:
        attempt["parse_status"] = parse_status
    payload = scene.actionable_boxes
    if not isinstance(payload, list):
        if allow_empty and _target_names(scene):
            rejected = [{"reason": "invalid_actionable_box_array"}]
            if attempt is not None:
                attempt["rejections"] = rejected
            return scene, [], rejected
        raise SceneJSONError("invalid_native_boxes", "expected actionable_boxes array")
    objects, rejected, attachment_targets = [], [], []
    seen = set()
    if attempt is not None:
        attempt["decoded_rows"] = len(payload)
    for index, entry in enumerate(payload[:MAX_DECODED_ROWS]):
        if not isinstance(entry, dict):
            rejected.append({"index": index, "reason": "invalid_entry"})
            continue
        label, box, item = entry.get("label"), entry.get("bbox_2d"), entry.get("collectible")
        if (not isinstance(label, str) or not 1 <= len(label.strip()) <= 96 or not visible_phrase(label)
                or type(item) is not bool or not NORMALIZED.contains_bbox(box) or (recovery and not item)):
            rejected.append({"index": index, "reason": "invalid_label_flag_or_box"})
            continue
        label = " ".join(label.split()).casefold()
        try:
            label.encode("utf-8")
        except UnicodeError:
            rejected.append({"index": index, "reason": "invalid_label_flag_or_box"})
            continue
        signature = (label, tuple(box))
        if signature in seen:
            rejected.append({"index": index, "reason": "duplicate_native_row"})
            continue
        seen.add(signature)
        if item and is_attachment_point(label):
            if recovery:
                rejected.append({"index": index, "reason": "attachment_point_in_collectible_crop"})
                continue
            item = False
            attachment_targets.append(index)
        objects.append(GroundedObject(
            label, geometry.denormalize_bbox(tuple(edge / 1000 for edge in box)), None,
            stage="small_crop" if recovery else "first_pass",
            provenance=NATIVE_COLLECTIBLE_PROVENANCE if item else "qwen3_vl",
            grounding_input_bbox=geometry.bounds, model_label=label, label_status="supported",
        ))
    if attempt is not None:
        attempt["rejections"] = rejected
        if attachment_targets:
            attempt["attachment_targets"] = attachment_targets
    if payload and not objects and not allow_empty:
        raise SceneJSONError("invalid_native_boxes", "no actionable box survived validation")
    return scene, objects, rejected


class Qwen3Analyzer:
    def __init__(self, model: str, device: str, visual_tokens: int) -> None:
        if not 128 <= visual_tokens <= 1280:
            raise ValueError("Qwen3-VL visual_tokens must be in 128..1280")
        self.model_id = model
        self.revision = QWEN3_REVISIONS[model]
        self.device = device
        self.visual_tokens = visual_tokens
        self._runtime = None
        self.runtime_info = {}

    def load(self):
        if self._runtime is not None:
            return self._runtime
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for Qwen3-VL but is unavailable")
        bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        dtype = torch.bfloat16 if bf16 else torch.float16 if device.type == "cuda" else torch.float32
        processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision, use_fast=True)
        vision = processor.image_processor
        vision.size = {**vision.size, "longest_edge": self.visual_tokens * (vision.patch_size * vision.merge_size) ** 2}
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_id, revision=self.revision, dtype=dtype, device_map={"": str(device)},
            use_safetensors=True, attn_implementation="sdpa",
        ).eval()
        self._runtime = (torch, processor, model, device)
        self.runtime_info = {"device": str(device), "dtype": str(dtype)}
        return self._runtime

    def generate(self, image: Image | tuple[Image, ...], prompt: str, limit: int, attempt: dict) -> str:
        torch, processor, model, device = self.load()
        images = list(image) if isinstance(image, tuple) else [image]
        content = [{"type": "image"} for _ in images]
        messages = [{"role": "user", "content": [*content, {"type": "text", "text": prompt}]}]
        template = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[template], images=images, return_tensors="pt")
        input_tokens = inputs["input_ids"].shape[1]
        attempt["input_tokens"] = input_tokens
        merge_area = processor.image_processor.merge_size**2
        attempt["image_tokens"] = inputs["image_grid_thw"].prod(dim=1).sum().item() // merge_area
        inputs = inputs.to(device)
        attempt["invoked"] = True
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=limit)
        generated = output[:, input_tokens:]
        attempt["output_tokens"] = generated.shape[1]
        attempt["output_limit_reached"] = generated.shape[1] == limit
        text, = processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return text


def _hide_hud(image: Image, masks) -> Image:
    """The frame the model sees, with the HUD and inventory strip painted over (same size, same coordinates).

    20 Dec emulator run: with keys in the inventory, the room answer boxed only those inventory icons ("Key with
    balls" x2), the HUD filter removed them and the room was blind for 25 looks in a row, retry included. The
    model cannot box what it cannot see. Inventory names are read from the original frame (inventory_labels).
    """
    if not masks:
        return image
    view = image.copy()
    draw = ImageDraw.Draw(view)
    for box in masks:
        draw.rectangle(tuple(int(v) for v in box), fill=(0, 0, 0))
    return view


class Qwen3Pipeline(PredictionHUD):
    def __init__(self, analyzer: Qwen3Analyzer, *, box_filter: BoxFilterConfig | None = None, **hud_options):
        super().__init__(**hud_options)
        self.analyzer = analyzer
        self.box_filter = box_filter or BoxFilterConfig()
        self.attempts: list[dict] = []
        self.inspection_attempts: list[dict] = []
        self.refinement = RefinementConfig(24)

    def _ground(self, image, prompts, region=None, *, suppress=False):
        """One native call for the existing targeted inspection path."""
        viewport = self.refinement.crop_bounds(image.size, region) if region else None
        geometry = ScreenGeometry(image.size, viewport)
        self.inspection_attempts = []
        _, objects = self._generate(image.crop(viewport) if viewport else image, geometry,
                                    "named", hints=prompts, attempts=self.inspection_attempts)
        return objects[:MAX_WORLD_BOXES]

    def _generate(self, image: Image, viewport: ScreenGeometry, stage: str, *, hints=(), attempts=None):
        attempts = self.attempts if attempts is None else attempts
        if len(attempts) >= MAX_GENERATIONS:
            raise RuntimeError("Qwen3 generation budget exhausted")
        prompt = {"named": NAMED_PROMPT, "recovery": CROP_PROMPT}.get(stage, FULL_PROMPT)
        if stage == "named":
            prompt += ", ".join(hints)
        elif hints:
            prompt += "\nInspect visible candidates with these names, and omit anything you cannot see: " + ", ".join(hints)
        if stage == "retry":
            prompt += ("\nPrevious output could not be used. Return only the strongest candidates with complete boxes."
                       "\nA game screen always shows things the player can tap: furniture, containers, doors,"
                       " devices, loose items. Box up to 12 of them, the most distinct first, each object once;"
                       " do not return an empty array. Answer with one JSON object as described above.")
        limit = OUTPUT_LIMITS[stage]
        attempt = {"input_bbox": viewport.bounds, "stage": stage,
                   "max_new_tokens": limit, "invoked": False}
        attempts.append(attempt)
        started = perf_counter()
        try:
            with self.stage("qwen"):
                attempt["raw_response"] = self.analyzer.generate(image, prompt, limit, attempt)
        except Exception as exc:
            attempt["error"] = {"kind": "generation_failed", "message": str(exc)}
            raise
        finally:
            attempt["seconds"] = perf_counter() - started
        try:
            scene, objects, _ = parse_native(attempt["raw_response"], viewport, recovery=stage == "recovery",
                                             allow_empty=True, attempt=attempt)
            attempt["valid_boxes"] = len(objects)
        except SceneJSONError as exc:
            attempt["error"] = {"kind": exc.kind, "message": str(exc)}
            raise
        return scene, objects

    def predict(self, image: Image) -> TwoStagePrediction:
        self.attempts = []
        geometry = ScreenGeometry(image.size)
        ui, inventory, visibility, masks = self._inspect_hud(image)
        original, image = image, _hide_hud(image, masks)
        # A framed close-up, from its border (closeup_panel): boxes outside it are the room behind (20 Dec).
        panel = closeup_panel(original)
        try:
            scene, objects = self._generate(image, geometry, "full")
        except SceneJSONError:
            scene, objects = self._generate(image, geometry, "retry")
        first_scene = scene
        focus = panel or _focus(scene, geometry)
        scoped = ScreenGeometry(image.size, focus)
        rejects: list[dict] = []
        scope_rejections: list[dict] = []
        panel_rejections: list[dict] = []
        clear = self._world_clearance(image.size, masks, rejects, "qwen3_vl")

        def clear_scope(obj, *, rechecked=False):
            if panel is not None and not scoped.contains_point(obj.tap_point):
                panel_rejections.append({"reason": "tap_outside_closeup_panel", **obj.record()})
                return False
            if (focus is not None and obj.provenance == NATIVE_COLLECTIBLE_PROVENANCE
                    and _iou(obj.bbox, focus) >= _COLLECTIBLE_SCOPE_IOU
                    and (rechecked or collectible_key(obj.label) or any(
                        class_key(hint.label) == class_key(obj.label) for hint in scene.small_objects
                    ))):
                scope_rejections.append({"reason": "collectible_matches_foreground_frame", **obj.record()})
                return False
            return clear(obj)

        def usable(detections):
            return [obj for obj in detections
                    if _non_hud_label(obj) and (panel is not None or scoped.contains_point(obj.tap_point))
                    and clear_scope(obj)]

        world = usable(objects)
        if len(self.attempts) < MAX_GENERATIONS and not (scope_rejections and self.collectible_recovery.enabled):
            names = _target_names(scene)
            # The size filter can remove every geometrically valid box, leaving the agent with only names.
            unfiltered = TwoStagePrediction({"view_type": scene.view_type, "foreground_bbox": focus,
                                             "closeup_panel": panel},
                                            world, ui, inventory, [])
            actionable = filter_world(unfiltered, geometry, self.box_filter).world
            if names and not actionable:
                try:
                    _, grounded = self._generate(image, geometry, "named", hints=names)
                    world = usable(grounded)
                except SceneJSONError:
                    pass
            elif not world or (not actionable and self.attempts[0].get("parse_status") != "complete"):
                # 20 Dec emulator run: the room came back as "actionable_boxes": [] (33 tokens) on every look, a
                # room with a fireplace, a chest and a table. One more call, told that a screen has things to tap.
                scene, objects = self._generate(image, geometry, "retry")
                focus = panel or _focus(scene, geometry)
                scoped = ScreenGeometry(image.size, focus)
                world = usable(objects)
        recovery = {"accepted": [], "reason": "disabled"}
        if self.collectible_recovery.enabled:
            recovery["reason"] = "generation_budget_spent"
            if len(self.attempts) < MAX_GENERATIONS:
                recheck_scope = bool(scope_rejections)
                recovery = self._recover(image, geometry, scene, world, focus,
                                         lambda obj: clear_scope(obj, rechecked=recheck_scope),
                                         recheck_scope=recheck_scope)
        accepted = [*world, *recovery["accepted"]]
        unique = []
        duplicates = []
        for obj in sorted(accepted, key=lambda row: row.provenance != NATIVE_COLLECTIBLE_PROVENANCE):
            subject = collectible_key(obj.label) or class_key(obj.label)
            if any(_iou(obj.bbox, other.bbox) >= 0.86 or (
                subject == (collectible_key(other.label) or class_key(other.label)) and _same_instance(obj, other)
            ) for other in unique):
                duplicates.append(obj.record())
            else:
                unique.append(obj)
        lock_aliases = _lock_slot_aliases(unique, scene, geometry) if panel is not None else {}
        if lock_aliases:
            unique = [obj for obj in unique if obj not in lock_aliases]
            world = [obj for obj in world if obj not in lock_aliases]
            recovery["accepted"] = [obj for obj in recovery["accepted"] if obj not in lock_aliases]
        puzzle_scene = scene.model_copy(update={"foreground_objects": list(dict.fromkeys((
            *scene.foreground_objects, *scene.puzzle_hints, *(obj.label for obj in world),
        )))})
        puzzle_kind, puzzle_evidence = inspect_puzzle_type(puzzle_scene)
        solver_kind, _ = inspect_solver_puzzle_type(puzzle_scene)
        puzzle = {"type": puzzle_kind, "type_evidence": puzzle_evidence}
        if solver_kind != "unknown":
            puzzle["solver_kind_candidate"] = solver_kind
        # Deduplicate and apply existing guards before trimming. This lets nearby
        # aliases and HUD/background boxes fall out without taking a slot from a distinct target.
        overflow = []
        if len(unique) > MAX_WORLD_BOXES:
            preview = TwoStagePrediction(
                {"view_type": scene.view_type, "foreground_bbox": focus, "puzzle": puzzle, "closeup_panel": panel,
                 "small_objects": [hint.model_dump() for hint in scene.small_objects]}, unique, ui, inventory, [],
            )
            publishable = {obj.bbox for obj in filter_world(preview, geometry, self.box_filter).world}
            ranked = sorted(unique, key=lambda obj: obj.bbox not in publishable)
            overflow = [obj.record() for obj in ranked[MAX_WORLD_BOXES:]]
            unique = ranked[:MAX_WORLD_BOXES]
        panel_target = None
        if panel is not None and not unique and not scope_rejections and puzzle_kind == "unknown":
            # A framed close-up where the model boxed nothing but described it (20 Dec run 190208: the 4-keyhole
            # lock, "metal plate with keyholes", came back with no box; memory then lost the lock and the next key
            # was never tried on it). The panel's picture is the object the player came to look at.
            panel_target = GroundedObject(
                _panel_label(first_scene, scene), panel, None, provenance="closeup_panel",
                grounding_input_bbox=geometry.bounds, model_label=None, label_status="supported",
            )
            unique = [panel_target]
        records = {
            **puzzle_scene.model_dump(mode="json"),
            "view_type": "close_up" if panel is not None and scene.view_type != "puzzle" else scene.view_type,
            "analyzer": {"model": self.analyzer.model_id, "revision": self.analyzer.revision},
            "grounder": {"model": self.analyzer.model_id, "revision": self.analyzer.revision},
            "foreground_bbox": focus,
            "closeup_panel": panel,
            "closeup_panel_target": panel_target.record() if panel_target else None,
            "grid_geometry": {"status": "not_requested", "cells": []},
            "puzzle": puzzle,
            **self._hud_records(original, ui, inventory, visibility, masks),
            **self._hud_audit(rejects, masks),
            "direct_grounding": {"detections": [obj.record() for obj in unique], "duplicates": duplicates,
                                 "scope_rejections": scope_rejections, "panel_rejections": panel_rejections,
                                 "lock_slot_rejections": [
                                     {"reason": "generic_key_cluster_inside_lock", **obj.record(), "lock_bbox": lock.bbox}
                                     for obj, lock in lock_aliases.items()
                                 ],
                                 "over_box_budget": overflow},
            "collectible_recovery": {**recovery, "accepted": [obj.record() for obj in recovery["accepted"]]},
        }
        return TwoStagePrediction(records, unique, ui, inventory, [])

    def _recover(self, image, geometry, scene, world, focus: PixelBox | None, clear, *, recheck_scope: bool):
        items = [obj for obj in world if obj.provenance == NATIVE_COLLECTIBLE_PROVENANCE]
        found = {collectible_key(obj.label) or class_key(obj.label) for obj in items}
        missing = [hint for hint in scene.small_objects if visible_phrase(hint.label)
                   and (collectible_key(hint.label) or class_key(hint.label)) not in found]
        parent = next((obj.bbox for hint in missing if hint.parent for obj in world
                       if class_key(obj.label) == class_key(hint.parent)), None)
        # A frame-shaped collectible is weak evidence for the reported name. Reinspect only
        # the foreground pixels, without repeating the possibly HUD-derived item name.
        box = focus if recheck_scope else parent or (focus if scene.view_type == "close_up" else None)
        if box is None or (not recheck_scope and not missing and items):
            return {"accepted": [], "reason": "no_unresolved_scoped_collectible"}
        w, h = image.size
        x1, y1, x2, y2 = box
        pad = 0 if recheck_scope else max(4, round(min(w, h) * .025))
        box = (max(0, x1-pad), max(0, y1-pad), min(w, x2+pad), min(h, y2+pad))
        x1, y1, x2, y2 = box
        if not .02 <= (x2-x1)*(y2-y1)/(w*h) <= .72:
            return {"accepted": [], "reason": "crop_outside_area_budget"}
        hints = () if recheck_scope else tuple(dict.fromkeys(hint.label[:72] for hint in missing))[:4]
        try:
            _, proposed = self._generate(image.crop(box), ScreenGeometry(geometry.size, box), "recovery", hints=hints)
        except SceneJSONError:
            return {"accepted": [], "reason": "invalid_crop_response", "crop": box}
        keep = [obj for obj in proposed if _non_hud_label(obj) and clear(obj)][:6]
        return {"accepted": keep, "reason": "targeted_crop", "crop": box}
