"""Resident Qwen3-VL direct grounding for the live phone pipeline."""
from __future__ import annotations

from PIL.Image import Image

from tricky_doors.core.geometry import PixelBox, ScreenGeometry

from .collectibles import NATIVE_COLLECTIBLE_PROVENANCE, collectible_key
from .puzzle_inspection import inspect_puzzle_type, inspect_solver_puzzle_type
from .qwen_scene import SCENE_PROMPT
from .refinement import RefinementConfig
from .scene_analysis import SceneJSONError, parse_analysis
from .small_objects import class_key, visible_phrase
from .two_stage import GroundedObject, PredictionHUD, TwoStagePrediction, _focus, _iou, _non_hud_label, _same_instance

QWEN3_REVISIONS = {
    "Qwen/Qwen3-VL-4B-Instruct": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
    "Qwen/Qwen3-VL-8B-Instruct": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
}
NORMALIZED = ScreenGeometry((1000, 1000))
FULL_PROMPT = SCENE_PROMPT.replace("using these exact fields", "using these fields and actionable_boxes") + """
Add "actionable_boxes": [{"label": "short object name", "collectible": true, "bbox_2d": [x1,y1,x2,y2]}].
The array has at most 14 actionable objects, one tight box per physical instance. Use integer XYXY
edges normalized independently from 0 to 1000 on the current image. Put visible loose items first,
including tiny keys, coins, notes, and tools. Mark objects collectible only if they are visible,
loose, and plausibly pickable. Give foreground puzzle pieces and controls descriptive labels.
Exclude inventory icons, HUD, scenery behind the panel, printed symbols and hidden objects.
Include visible small-object names even when you cannot localize them. Never guess a location.
Always fill actionable_boxes with every visible actionable object (up to 14). possible_interaction_targets may
be an empty array [], because actionable_boxes already lists them.
"""
CROP_PROMPT = """
This is a crop of a game screenshot. Look only for visible loose actionable collectibles, especially
small keys, coins, notes or tools. Return a single JSON object with scene_description (short string),
view_type ("close_up"), and actionable_boxes (array of at most 6 entries, empty when none are visible).
Each entry has label, collectible (true), and bbox_2d (tight integer XYXY edges in the current crop
normalized 0–1000 on each axis). Ignore background, printed details, empty slots and inventory icons.
"""


def parse_native(text: str, geometry: ScreenGeometry, *, recovery: bool = False, allow_empty: bool = False):
    """``allow_empty``: every box rejected gives no objects instead of an error. Used on the retry: a puzzle
    board can have nothing to tap that passes validation (18 Dec smoke frame ``puzzle.png``), and the
    screen is still read from its pixels (puzzle recognition, HUD)."""
    scene = parse_analysis(text, native_grounding=True)
    payload = scene.actionable_boxes
    limit = 6 if recovery else 14
    if not isinstance(payload, list) or len(payload) > limit:
        raise SceneJSONError("invalid_native_boxes", f"expected actionable_boxes array of at most {limit} entries")
    objects, rejected = [], []
    for index, entry in enumerate(payload):
        if not isinstance(entry, dict):
            rejected.append({"index": index, "reason": "invalid_entry"})
            continue
        label, box, item = entry.get("label"), entry.get("bbox_2d"), entry.get("collectible")
        if (not isinstance(label, str) or not 1 <= len(label.strip()) <= 96 or not visible_phrase(label)
                or type(item) is not bool or not NORMALIZED.contains_bbox(box) or (recovery and not item)):
            rejected.append({"index": index, "reason": "invalid_label_flag_or_box"})
            continue
        label = " ".join(label.split()).casefold()
        objects.append(GroundedObject(
            label, geometry.denormalize_bbox(tuple(edge / 1000 for edge in box)), None,
            stage="small_crop" if recovery else "first_pass",
            provenance=NATIVE_COLLECTIBLE_PROVENANCE if item else "qwen3_vl",
            grounding_input_bbox=geometry.bounds, model_label=label, label_status="supported",
        ))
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

    def generate(self, image: Image, prompt: str, limit: int, attempt: dict) -> str:
        torch, processor, model, device = self.load()
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        template = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[template], images=[image], return_tensors="pt").to(device)
        input_tokens = inputs["input_ids"].shape[1]
        attempt["input_tokens"] = input_tokens
        attempt["invoked"] = True
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=limit)
        generated = output[:, input_tokens:]
        attempt["output_tokens"] = generated.shape[1]
        text, = processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return text


class Qwen3Pipeline(PredictionHUD):
    def __init__(self, analyzer: Qwen3Analyzer, **hud_options):
        super().__init__(**hud_options)
        self.analyzer = analyzer
        self.attempts: list[dict] = []
        self.refinement = RefinementConfig(24)

    def _ground(self, image, prompts, region=None, *, suppress=False):
        """One native call for the existing targeted inspection path."""
        viewport = self.refinement.crop_bounds(image.size, region) if region else None
        geometry = ScreenGeometry(image.size, viewport)
        attempt: dict = {}
        with self.stage("qwen"):
            raw = self.analyzer.generate(
                image.crop(viewport) if viewport else image,
                FULL_PROMPT + "\nLocalize only visibly matching objects: " + ", ".join(prompts),
                1536, attempt,
            )
        _, objects, _ = parse_native(raw, geometry)
        return objects

    def _generate(self, image: Image, viewport: ScreenGeometry, *, recovery=False, retry=False, hints=()):
        prompt = CROP_PROMPT if recovery else FULL_PROMPT
        if hints:
            prompt += "\nInspect visible candidates with these names, and omit anything you cannot see: " + ", ".join(hints)
        if retry:
            prompt += "\nReturn exactly one compact, complete JSON object without surrounding prose."
        # 18 Dec phone run: a busy table close-up used all 896 / 1024 tokens listing every object three times
        # before its boxes, so the JSON was cut off on every try. Shorter lists (prompt) and more room here.
        limit = 320 if recovery else 2048 if retry else 1536
        attempt = {"input_bbox": viewport.bounds, "stage": "recovery" if recovery else "retry" if retry else "full",
                   "max_new_tokens": limit, "invoked": False}
        self.attempts.append(attempt)
        with self.stage("qwen"):
            attempt["raw_response"] = self.analyzer.generate(image, prompt, limit, attempt)
        try:
            scene, objects, rejects = parse_native(attempt["raw_response"], viewport, recovery=recovery,
                                                   allow_empty=retry)
        except SceneJSONError as exc:
            attempt["error"] = {"kind": exc.kind, "message": str(exc)}
            raise
        attempt["rejections"] = rejects
        return scene, objects

    def predict(self, image: Image) -> TwoStagePrediction:
        self.attempts = []
        geometry = ScreenGeometry(image.size)
        ui, inventory, visibility, masks = self._inspect_hud(image)
        try:
            scene, objects = self._generate(image, geometry)
        except SceneJSONError:
            scene, objects = self._generate(image, geometry, retry=True)
        if not objects and scene.foreground_objects:
            # 18 Dec phone runs: rooms answered with object names but no boxes, the agent saw nothing to tap and
            # waited until the phone locked. Ask once more for boxes of exactly the objects it named.
            try:
                objects = self._ground(image, list(scene.foreground_objects)[:10])
            except SceneJSONError:
                objects = []
        focus = _focus(scene, geometry)
        scoped = ScreenGeometry(image.size, focus)
        rejects: list[dict] = []
        clear = self._world_clearance(image.size, masks, rejects, "qwen3_vl")
        world = [obj for obj in objects if _non_hud_label(obj) and scoped.contains_point(obj.tap_point) and clear(obj)]
        recovery = {"accepted": [], "reason": "disabled"}
        if self.collectible_recovery.enabled:
            recovery["reason"] = "generation_budget_spent"
            if len(self.attempts) == 1:
                recovery = self._recover(image, geometry, scene, world, focus, clear)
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
        puzzle_kind, puzzle_evidence = inspect_puzzle_type(scene)
        solver_kind, _ = inspect_solver_puzzle_type(scene)
        puzzle = {"type": puzzle_kind, "type_evidence": puzzle_evidence}
        if solver_kind != "unknown":
            puzzle["solver_kind_candidate"] = solver_kind
        records = {
            **scene.model_dump(mode="json"),
            "analyzer": {"model": self.analyzer.model_id, "revision": self.analyzer.revision},
            "grounder": {"model": self.analyzer.model_id, "revision": self.analyzer.revision},
            "foreground_bbox": focus,
            "grid_geometry": {"status": "not_requested", "cells": []},
            "puzzle": puzzle,
            **self._hud_records(image, ui, inventory, visibility, masks),
            **self._hud_audit(rejects, masks),
            "direct_grounding": {"detections": [obj.record() for obj in unique], "duplicates": duplicates},
            "collectible_recovery": {**recovery, "accepted": [obj.record() for obj in recovery["accepted"]]},
        }
        return TwoStagePrediction(records, unique, ui, inventory, [])

    def _recover(self, image, geometry, scene, world, focus: PixelBox | None, clear):
        items = [obj for obj in world if obj.provenance == NATIVE_COLLECTIBLE_PROVENANCE]
        found = {collectible_key(obj.label) or class_key(obj.label) for obj in items}
        missing = [hint for hint in scene.small_objects if visible_phrase(hint.label)
                   and (collectible_key(hint.label) or class_key(hint.label)) not in found]
        parent = next((obj.bbox for hint in missing if hint.parent for obj in world
                       if class_key(obj.label) == class_key(hint.parent)), None)
        box = parent or (focus if scene.view_type == "close_up" else None)
        if box is None or (not missing and items):
            return {"accepted": [], "reason": "no_unresolved_scoped_collectible"}
        w, h = image.size
        x1, y1, x2, y2 = box
        pad = max(4, round(min(w, h) * .025))
        box = (max(0, x1-pad), max(0, y1-pad), min(w, x2+pad), min(h, y2+pad))
        x1, y1, x2, y2 = box
        if not .02 <= (x2-x1)*(y2-y1)/(w*h) <= .72:
            return {"accepted": [], "reason": "crop_outside_area_budget"}
        hints = tuple(dict.fromkeys(hint.label[:72] for hint in missing))[:4]
        try:
            _, proposed = self._generate(image.crop(box), ScreenGeometry(geometry.size, box), recovery=True, hints=hints)
        except SceneJSONError:
            return {"accepted": [], "reason": "invalid_crop_response", "crop": box}
        keep = [obj for obj in proposed if _non_hud_label(obj) and clear(obj)]
        return {"accepted": keep, "reason": "targeted_crop", "crop": box}
