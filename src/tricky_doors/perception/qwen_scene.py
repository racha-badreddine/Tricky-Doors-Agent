"""Qwen2.5-VL adapter. The model is released after each scene analysis."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext

from PIL.Image import Image

from tricky_doors.core.geometry import PixelBox, PixelPoint, ScreenGeometry

from .model_backend import Detection
from .scene_analysis import SceneAnalysis, SceneJSONError, parse_analysis

SCENE_PROMPT = """Analyze only visible pixels in this game screenshot. Return one JSON object using these exact fields:
{
  "scene_description": "one short sentence",
  "view_type": "room",
  "foreground_region": null,
  "foreground_objects": [],
  "background_objects": [],
  "ui_objects": [],
  "puzzle_hints": [],
  "possible_interaction_targets": [],
  "small_objects": [],
  "grid": null
}
view_type must be room, close_up, or puzzle. Use puzzle for a prominent playable panel or board, and close_up for a
prominent zoomed object. If a framed close-up or puzzle is in front of the room, foreground_region is the outer
frame [left, top, right, bottom], normalized to integer 0–1000 relative to the whole screenshot on each axis.
Use the JSON value null, without quotes, for an ordinary room or a close-up/puzzle that fills the entire image.
Use an array of four integers for a framed foreground. Never use a position word or coordinate string.
When there is a framed foreground,
list the scenery behind that frame only in background_objects. For a room put visible room objects in foreground_objects.
Use short, concrete noun phrases for object lists, up to 10 foreground, 6 background, and 6 UI phrases. Put the
visible panel or primary object first. Omit objects you cannot see, affordance guesses and incidental scenery. Include small
visible physical objects, especially potential items or controls. Fixed HUD, inventory bar and game overlay buttons
belong only in ui_objects. Physical puzzle buttons and panels belong in foreground_objects. Keep hints factual and
list possible interaction targets as short visible object names. Copy visibly small physical objects mentioned anywhere
in the response to small_objects as {"label": "descriptive object name", "parent": "visible containing object name"}.
Use a null parent if unknown, and omit inventory icons, hidden items, and guesses from small_objects.
For a visible 3 by 3 grid only, use
"grid": {"rows": 3, "columns": 3, "panel_label": "short name for whole panel", "cell_label": "short name for one cell"}.
For all other layouts use null. Omit guesses about hidden contents. Return JSON only."""

RETRY_PROMPT = SCENE_PROMPT + """
Output one compact JSON object. Begin with { and finish with }. Use double quotes for every key and string.
Use valid JSON arrays, commas and nulls. Do not use Markdown, comments, trailing commas or text outside the object.
Keep every entry brief, omit incidental details, and close all arrays and objects within the answer."""
FIRST_TOKEN_LIMIT = 640
RETRY_TOKEN_LIMIT = 896
DIRECT_BOX_LIMIT = 8
DIRECT_PROMPT = """
Also add "collectible_boxes": {"space": "model_pixels", "boxes": [{"label": "key", "bbox_2d": [x1,y1,x2,y2]}]}.
Use integer XYXY edges in the resized image you see, with x horizontal and y vertical. The model image dimensions
are MODEL_WIDTH by MODEL_HEIGHT pixels. Do not use the 0–1000 convention of foreground_region for bbox_2d.
Include at most eight visible physical collectibles, such as keys, magnets, fuses, coins, and loose pieces.
Give one tight box per visible instance. Ignore HUD, inventory, printed icons, and hidden objects. Use [] for boxes
if there are no visible collectibles. The key shown in the schema is only an example."""


def parse_direct_boxes(
    payload: object, model_size: PixelPoint, image_size: PixelPoint, crop: PixelBox | None = None,
) -> tuple[tuple[Detection, ...], dict]:
    """Validate model-space edges and scale them into the screenshot or its crop viewport."""
    model = ScreenGeometry(model_size)
    destination = ScreenGeometry(image_size, crop)
    audit: dict = {"model_size": model_size, "input_bbox": destination.bounds, "model_boxes": [], "rejections": []}
    if not isinstance(payload, dict) or payload.get("space") != "model_pixels" or not isinstance(
        rows := payload.get("boxes"), list,
    ):
        audit["rejections"].append({"reason": "invalid_coordinate_envelope"})
        return (), audit
    if len(rows) > DIRECT_BOX_LIMIT:
        audit["rejections"].append({"reason": "candidate_limit", "count": len(rows) - DIRECT_BOX_LIMIT})
    detections = []
    for index, row in enumerate(rows[:DIRECT_BOX_LIMIT]):
        if not isinstance(row, dict) or not isinstance(label := row.get("label"), str) or not 1 <= len(label.strip()) <= 96:
            audit["rejections"].append({"index": index, "reason": "invalid_label"})
            continue
        box = row.get("bbox_2d")
        if not model.contains_bbox(box):
            audit["rejections"].append({"index": index, "reason": "invalid_model_bbox", "label": label, "bbox_2d": box})
            continue
        mapped = destination.denormalize_bbox(model.normalize_bbox(box))
        detections.append(Detection(label.strip(), mapped, model_label=label.strip()))
        audit["model_boxes"].append({"label": label.strip(), "bbox_2d": box})
    return tuple(detections), audit


class QwenSceneResponseError(ValueError):
    """The original and retry responses both failed scene validation."""

    def __init__(self, attempts: list[dict]) -> None:
        self.attempts = attempts
        super().__init__(f"Qwen scene JSON failed after {len(attempts)} attempts. {attempts[-1]['error']['message']}")


class QwenSceneAnalyzer:
    model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    revision = "66285546d2b821cf421d4f5eb2576359d3770cd3"

    def __init__(self, device: str = "auto", visual_tokens: int = 1280, direct_grounding: bool = False) -> None:
        if visual_tokens < 4:
            raise ValueError("Qwen visual token budget must be at least 4")
        self.device = device
        self.visual_tokens = visual_tokens
        if type(direct_grounding) is not bool:
            raise ValueError("direct_grounding must be a boolean.")
        self.direct_grounding = direct_grounding
        self._runtime = None

    def analyze(self, image: Image) -> SceneAnalysis:
        attempts = []
        with self._generation_session(image) as generate:
            for index, (prompt, limit) in enumerate(((SCENE_PROMPT, FIRST_TOKEN_LIMIT), (RETRY_PROMPT, RETRY_TOKEN_LIMIT))):
                request_boxes = self.direct_grounding and index == 0
                if request_boxes:
                    prompt = prompt.replace("using these exact fields", "with these fields and collectible_boxes")
                    prompt += DIRECT_PROMPT
                    limit += 224
                generated = generate(prompt, limit)
                text, token_count = generated[:2]
                attempt = {"raw_response": text, "generated_tokens": token_count, "max_new_tokens": limit}
                attempts.append(attempt)
                try:
                    scene = parse_analysis(text, direct_grounding=request_boxes)
                except SceneJSONError as exc:
                    attempt["error"] = {"kind": exc.kind, "message": str(exc)}
                else:
                    scene.qwen_scene_attempts = attempts
                    if request_boxes:
                        boxes, audit = parse_direct_boxes(scene.collectible_boxes, generated[2], image.size)
                        scene.direct_groundings = boxes
                        scene.direct_grounding_audit = audit
                    elif self.direct_grounding:
                        scene.direct_grounding_audit = {"rejections": [{"reason": "scene_only_retry"}]}
                    return scene
        raise QwenSceneResponseError(attempts)

    def generate_analysis_text(self, image: Image) -> str:
        """Generate the original response without parsing or retrying."""
        with self._generation_session(image) as generate:
            answer, _ = generate(SCENE_PROMPT, FIRST_TOKEN_LIMIT)[:2]
            return answer

    @contextmanager
    def resident(self) -> Iterator[None]:
        """Hold the same checkpoint in memory across an opt-in experiment batch."""
        if self._runtime is not None:
            raise RuntimeError("Qwen is already loaded.")
        try:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError('Install the two-stage runtime with pip install -e ".[qwen-dino]"') from exc

        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Select a GPU runtime or pass --device cpu.")
        dtype = torch.float16 if device == "cuda" else torch.bfloat16
        # Load the processor and model from the same local snapshot, including the chat template.
        snapshot = snapshot_download(
            self.model_id, revision=self.revision, allow_patterns=("*.json", "*.safetensors", "*.txt", "*.jinja"),
        )
        processor = AutoProcessor.from_pretrained(snapshot, max_pixels=self.visual_tokens * 28**2, use_fast=True)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            snapshot, dtype=dtype, device_map={"": device},
            attn_implementation="sdpa", use_safetensors=True,
        ).eval()
        self._runtime = torch, processor, model, device
        try:
            yield
        finally:
            self._runtime = None
            del model
            if device == "cuda":
                torch.cuda.empty_cache()

    @contextmanager
    def _generation_session(self, image: Image) -> Iterator[Callable[[str, int], tuple[str, int, PixelPoint]]]:
        with self.resident() if self._runtime is None else nullcontext():
            torch, processor, model, device = self._runtime
            visual = processor.image_processor(images=[image], return_tensors="pt") if self.direct_grounding else None
            model_size = image.size
            if visual is not None:
                _, grid_h, grid_w = visual["image_grid_thw"][0].tolist()
                patch = processor.image_processor.patch_size
                model_size = (grid_w * patch, grid_h * patch)

            def generate(instructions: str, limit: int) -> tuple[str, int, PixelPoint]:
                instructions = instructions.replace("MODEL_WIDTH", str(model_size[0]))
                instructions = instructions.replace("MODEL_HEIGHT", str(model_size[1]))
                messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instructions}]}]
                prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[prompt], images=[image], return_tensors="pt")
                if visual is not None and not inputs["image_grid_thw"].equal(visual["image_grid_thw"]):
                    raise ValueError("Qwen grounding dimensions differ from the generation input.")
                with torch.inference_mode():
                    tokens = model.generate(**inputs.to(device), max_new_tokens=limit, do_sample=False)
                generated = tokens[:, inputs.input_ids.shape[1]:]
                answer, = processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                return answer, generated.shape[1], model_size

            yield generate
