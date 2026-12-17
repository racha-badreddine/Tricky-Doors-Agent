"""Grounding DINO adapter for short object descriptions in an RGB image."""

from __future__ import annotations

from typing import Protocol

from PIL.Image import Image

from .model_backend import Detection

# Frozen World 01 Colab v1 retrospective profile (trial "initial", source 60d54c0).
GENERIC_V1_PROMPTS = (
    "door", "drawer", "cabinet", "box", "container", "key", "lock", "button",
    "panel", "handle", "picture", "lid", "switch", "lever", "valve", "slot",
    "bottle", "tool", "rope", "magnet", "puzzle board", "chest", "book", "lamp",
)
GENERIC_V1_BOX_THRESHOLD = 0.28
GENERIC_V1_TEXT_THRESHOLD = 0.24
DINO_BATCH_SIZE = 8


class Grounder(Protocol):
    model_id: str
    revision: str | None

    def ground(
        self, image: Image.Image, prompts: tuple[str, ...], *,
        box_threshold: float | None = None, text_threshold: float | None = None,
    ) -> tuple[Detection, ...]: ...


class GroundingDinoBackend:
    model_id = "IDEA-Research/grounding-dino-tiny"
    revision = "a2bb814dd30d776dcf7e30523b00659f4f141c71"

    def __init__(self, device: str = "auto", box_threshold: float = 0.30, text_threshold: float = 0.25) -> None:
        if not (0 < box_threshold <= 1 and 0 < text_threshold <= 1):
            raise ValueError("DINO thresholds must be greater than zero and at most one")
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self._model = None

    def _load(self) -> None:
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise RuntimeError('Install the two-stage runtime with pip install -e ".[qwen-dino]"') from exc
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Select a GPU runtime or pass --device cpu.")
        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision, use_fast=True)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.model_id, revision=self.revision, use_safetensors=True,
        ).to(self.device).eval()

    def ground(
        self, image: Image.Image, prompts: tuple[str, ...], *,
        box_threshold: float | None = None, text_threshold: float | None = None,
    ) -> tuple[Detection, ...]:
        if not prompts:
            return ()
        if self._model is None:
            self._load()
        detections = []
        for start in range(0, len(prompts), DINO_BATCH_SIZE):
            phrases = list(prompts[start:start + DINO_BATCH_SIZE])
            inputs = self._processor(images=image, text=[phrases], return_tensors="pt").to(self.device)
            with self._torch.inference_mode():
                outputs = self._model(**inputs)
            result, = self._processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=self.box_threshold if box_threshold is None else box_threshold,
                text_threshold=self.text_threshold if text_threshold is None else text_threshold,
                target_sizes=[(image.height, image.width)],
            )
            for label, box, score in zip(result["text_labels"], result["boxes"], result["scores"], strict=True):
                if not label.strip():
                    continue
                model_label = label
                if len(phrases) == 1:
                    label = phrases[0]
                detections.append(Detection(label, tuple(box.tolist()), score.item(), model_label))
        return tuple(detections)
