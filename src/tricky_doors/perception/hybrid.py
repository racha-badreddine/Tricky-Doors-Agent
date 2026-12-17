"""Check whether fresh generic grounding can support a known room observation."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from PIL import Image, ImageChops, ImageDraw

from tricky_doors.core.geometry import ScreenGeometry

from .grounding_labels import label_status, label_text
from .hotspot_diff import DifferenceConfig
from .hotspot_history import HotspotContext, HotspotFrame, HotspotHistory, HotspotMatchConfig, HotspotSample, match_hotspots
from .small_objects import class_key
from .two_stage import GroundedObject, TwoStagePrediction

_PUZZLE_CUE = re.compile(r"\b(?:puzzle|keypad|panel|board|grid|button|chess|chessboard|slot|dial|clue)\b")


def _puzzle_cue(objects: Sequence[GroundedObject]) -> bool:
    return any(
        _PUZZLE_CUE.search(label_text(label))
        for obj in objects for label in (obj.label, obj.model_label, obj.proposed_label) if label
    )


@dataclass(frozen=True)
class RoomReference:
    """Use one successful full inference per scene as visual and semantic evidence."""

    image: Image.Image
    prediction: TwoStagePrediction
    puzzle_kind: str | None = None

    def fallback_reason(self, geometry: ScreenGeometry) -> str | None:
        records = self.prediction.records
        if self.image.size != geometry.size:
            return "geometry_changed"
        if (self.puzzle_kind is not None or records["view_type"] != "room"
                or records["puzzle_hints"] or records["puzzle"]["type_evidence"]
                or records["grid_geometry"]["status"] != "not_requested"
                or _puzzle_cue(self.prediction.puzzle_world or self.prediction.world)
                or any(_PUZZLE_CUE.search(label_text(label)) for label in records["foreground_objects"])):
            return "reference_needs_scene_analysis"
        if not any(obj.label_status != "unknown" for obj in self.prediction.world):
            return "missing_reference_hotspot_semantics"
        return None

    def corroborate(
        self, image: Image.Image, prediction: TwoStagePrediction, scene_id: str, config: HotspotMatchConfig,
    ) -> tuple[TwoStagePrediction | None, str | None]:
        """Retain only semantics that current boxes and labels can corroborate."""
        masks = prediction.records["excluded_ui_regions"]
        if masks != self.prediction.records["excluded_ui_regions"]:
            return None, "hud_layout_changed"
        if _puzzle_cue(prediction.puzzle_world or prediction.world):
            return None, "possible_puzzle"
        if not any(obj.label_status != "unknown" for obj in prediction.world):
            return None, "missing_generic_hotspot_semantics"

        geometry = ScreenGeometry(image.size)
        context = HotspotContext(scene_id, "room", "reference_comparison")
        hud_overlap = prediction.records.get("hud_filter", {}).get("overlap_fraction")
        exclusions = tuple(masks) if hud_overlap is not None else ()
        earlier = HotspotFrame(context, geometry, 0, exclusions, hud_overlap)
        current = HotspotFrame(context, geometry, 1, exclusions, hud_overlap)
        historical = {str(i): obj for i, obj in enumerate(self.prediction.world) if obj.label_status != "unknown"}
        history = [HotspotHistory(key, HotspotSample(earlier, obj.bbox, label=obj.label)) for key, obj in historical.items()]
        samples = [
            HotspotSample(current, obj.bbox, label=obj.label if obj.label_status != "unknown" else None)
            for obj in prediction.world
        ]
        matching = match_hotspots(current, samples, history, config=config)
        red, green, blue = ImageChops.difference(self.image, image).split()
        changes = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        draw = ImageDraw.Draw(changes)
        for left, top, right, bottom in masks:
            draw.rectangle((left, top, right - 1, bottom - 1), fill=0)
        area = image.width * image.height
        if area - changes.histogram()[0] > DifferenceConfig().max_local_fraction * area:
            return None, "broad_world_change"

        confirmed = False
        world = []
        for obj, association in zip(prediction.world, matching.associations, strict=True):
            prior = historical.get(association.hotspot_id) if association.hotspot_id is not None else None
            if (prior is not None and obj.label_status != "unknown" and class_key(prior.label) == class_key(obj.label)
                    and label_status(obj.label, obj.model_label, (prior.label,)) != "unknown"):
                confirmed = True
                left, top = (max(a, b) for a, b in zip(prior.bbox[:2], obj.bbox[:2], strict=True))
                right, bottom = (min(a, b) for a, b in zip(prior.bbox[2:], obj.bbox[2:], strict=True))
                if left < right and top < bottom:
                    draw.rectangle((left, top, right - 1, bottom - 1), fill=0)
                # Keep the old name only if the current label supports the same level of detail.
                if label_text(prior.label) in {label_text(obj.label), label_text(obj.model_label or "")}:
                    obj = replace(obj, label=prior.label)
            world.append(obj)
        if not confirmed:
            return None, "unconfirmed_hotspot_associations"
        if changes.getbbox() is not None:
            return None, "unexplained_world_change"
        return replace(prediction, world=world), None
