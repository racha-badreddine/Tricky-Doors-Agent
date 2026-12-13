"""Microsoft Florence-2 captioning and object detection adapter."""

from __future__ import annotations

from PIL.Image import Image

from .model_backend import Detection, ModelPrediction

CAPTION_TASK = "<DETAILED_CAPTION>"
DETECTION_TASK = "<OD>"


class FlorenceBackend:
    model_id = "microsoft/Florence-2-base-ft"
    revision = "f6c1a25888ffc1d945ee8a1a77ac833c7303d46e"

    def __init__(self, device: str = "auto") -> None:
        try:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import AutoModelForCausalLM, AutoProcessor
        except ImportError as exc:
            raise RuntimeError('Install the Florence runtime with pip install -e ".[florence]"') from exc

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Select a GPU runtime or pass --device cpu.")

        self.device = device
        self._torch = torch
        self._dtype = torch.float16 if device == "cuda" else torch.float32
        # Load both components from one snapshot so nested processor lookups stay on the pinned revision.
        snapshot = snapshot_download(
            self.model_id, revision=self.revision, allow_patterns=("*.json", "*.py", "model.safetensors"),
        )
        self._processor = AutoProcessor.from_pretrained(snapshot, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            snapshot, trust_remote_code=True, torch_dtype=self._dtype, use_safetensors=True,
            attn_implementation="eager",
        ).to(self.device).eval()

    def _run_task(self, image: Image, task: str):
        inputs = self._processor(text=task, images=image, return_tensors="pt")
        with self._torch.inference_mode():
            tokens = self._model.generate(
                input_ids=inputs["input_ids"].to(self.device),
                pixel_values=inputs["pixel_values"].to(device=self.device, dtype=self._dtype),
                max_new_tokens=1024,
                num_beams=3,
                do_sample=False,
            )
        text, = self._processor.batch_decode(tokens, skip_special_tokens=False)
        return self._processor.post_process_generation(text, task=task, image_size=image.size)[task]

    def predict(self, image: Image) -> ModelPrediction:
        caption = self._run_task(image, CAPTION_TASK)
        objects = self._run_task(image, DETECTION_TASK)
        # The pinned processor returns labels and boxes only.
        detections = tuple(
            Detection(label, tuple(box))
            for label, box in zip(objects["labels"], objects["bboxes"], strict=True)
        )
        return ModelPrediction(caption, detections)
