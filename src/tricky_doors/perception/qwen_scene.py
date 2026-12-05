"""Qwen2.5-VL adapter. The model is released after each scene analysis."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext

from PIL.Image import Image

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


class QwenSceneResponseError(ValueError):
    """The original and retry responses both failed scene validation."""

    def __init__(self, attempts: list[dict]) -> None:
        self.attempts = attempts
        super().__init__(f"Qwen scene JSON failed after {len(attempts)} attempts. {attempts[-1]['error']['message']}")


class QwenSceneAnalyzer:
    model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    revision = "66285546d2b821cf421d4f5eb2576359d3770cd3"

    def __init__(self, device: str = "auto", visual_tokens: int = 1280) -> None:
        if visual_tokens < 4:
            raise ValueError("Qwen visual token budget must be at least 4")
        self.device = device
        self.visual_tokens = visual_tokens
        self._runtime = None

    def analyze(self, image: Image) -> SceneAnalysis:
        attempts = []
        with self._generation_session(image) as generate:
            for prompt, limit in ((SCENE_PROMPT, FIRST_TOKEN_LIMIT), (RETRY_PROMPT, RETRY_TOKEN_LIMIT)):
                text, token_count = generate(prompt, limit)
                attempt = {"raw_response": text, "generated_tokens": token_count, "max_new_tokens": limit}
                attempts.append(attempt)
                try:
                    scene = parse_analysis(text)
                except SceneJSONError as exc:
                    attempt["error"] = {"kind": exc.kind, "message": str(exc)}
                else:
                    scene.qwen_scene_attempts = attempts
                    return scene
        raise QwenSceneResponseError(attempts)

    def generate_analysis_text(self, image: Image) -> str:
        """Generate the original response without parsing or retrying."""
        with self._generation_session(image) as generate:
            answer, _ = generate(SCENE_PROMPT, FIRST_TOKEN_LIMIT)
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
    def _generation_session(self, image: Image) -> Iterator[Callable[[str, int], tuple[str, int]]]:
        def generate(instructions: str, limit: int) -> tuple[str, int]:
            torch, processor, model, device = self._runtime
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instructions}]}]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(device)
            with torch.inference_mode():
                tokens = model.generate(**inputs, max_new_tokens=limit, do_sample=False)
            generated = tokens[:, inputs.input_ids.shape[1]:]
            answer, = processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            return answer, generated.shape[1]

        with self.resident() if self._runtime is None else nullcontext():
            yield generate
