"""Recognize an open puzzle from screen pixels and optional scene evidence."""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from PIL.Image import Image

from tricky_doors.core.geometry import PixelBox, ScreenGeometry

from .puzzle_inspection import sliding_block_phrases
from .sliding_block import BlockBoard, inspect_block_board
from .small_objects import visible_phrase

_REFERENCE = re.compile(
    r"\b(?:instructions? (?:over|for|sheet|card|dialog|overlay|popup)|"
    r"rule sheet|reference diagram|printed diagram|poster|recipe)\b", re.I,
)
_BOARD = re.compile(r"\b(?:board|grid|tracks?|playing field|puzzle panel|puzzle structure|puzzle mechanism)\b", re.I)
_BLOCKS = re.compile(r"\b(?:blocks|rectangular pieces|puzzle pieces|sliders)\b", re.I)
_TARGET = re.compile(r"\b(?:target block|goal block|exit (?:slot|gap|opening)|opening in (?:the )?(?:frame|board))\b", re.I)
_ROOM = re.compile(r"\b(?:cabinet|cupboard|sofa|tabletop|bookshelf|fireplace|refrigerator|aquarium)\b", re.I)
_PIPE_PUZZLE = re.compile(r"\b(?:pipe[- ](?:rotation|puzzle)|rotat\w* (?:the )?pipes|pipes? (?:rotation|puzzle))\b", re.I)
_FAMILIES = {"queens", "sliding", "keypad", "chessboard", "color_region_queens", "color_chip_placement", "pipe_network"}


@dataclass(frozen=True)
class PuzzleRecognition:
    kind: str | None
    reason: str
    evidence: tuple[str, ...] = ()
    region: PixelBox | None = None
    visual: BlockBoard | None = None

    @property
    def confidence(self) -> Literal["high", "insufficient"]:
        return "high" if self.kind is not None else "insufficient"


def recognize_puzzle(image: Image, records: dict, labels: Iterable[str] = ()) -> PuzzleRecognition:
    """Use the shared scene record and current pixels; model or extraction state is optional."""
    geometry = ScreenGeometry(image.size)
    puzzle = records.get("puzzle", {})
    panel = (puzzle.get("panel") or {}).get("bbox")
    frame_box = records.get("foreground_bbox")
    region = next((tuple(box) for box in (panel, frame_box) if geometry.contains_bbox(box)
                   and tuple(box) != geometry.bounds), None)
    foreground = records.get("foreground_objects", ())
    description = records.get("scene_description", "")
    scene_text = (description, *foreground)
    semantic = list(dict.fromkeys(text for text in (
        *scene_text, *records.get("puzzle_hints", ()), *puzzle.get("type_evidence", ()), *labels,
    ) if visible_phrase(text)))
    block_text = sliding_block_phrases(semantic)
    target_cues = tuple(text for text in semantic if _TARGET.search(text))
    view = records.get("view_type")
    ordinary = ("room overview" in description.casefold()
                or sum(bool(_ROOM.search(text)) for text in foreground) >= 2)
    reference = any(_REFERENCE.search(text) or text.casefold().strip() == "instructions"
                    for text in (description, *foreground[:1]))

    visual = inspect_block_board(image)
    if visual is None and region is not None and block_text:
        area = (region[2] - region[0]) * (region[3] - region[1])
        if area >= 0.18 * image.width * image.height:
            visual = inspect_block_board(image, region)
    if visual is not None:
        evidence = ("prominent_grid_or_tracks", "aligned_rectangular_blocks")
        if visual.distinctive_block:
            evidence += ("distinctive_block",)
        if semantic and not ordinary:
            evidence += ("no_ordinary_room_content_reported",)
        strong = visual.blocks >= 4 and visual.orientations == 2 and (visual.distinctive_block or visual.blocks >= 6)
        corroborated = bool(block_text and view in {"puzzle", "close_up"} and not ordinary
                            and (visual.distinctive_block or target_cues or visual.blocks >= 3))
        if not reference and (strong or corroborated):
            return PuzzleRecognition("sliding_block", "board_geometry", (*evidence, *block_text, *target_cues),
                                     visual.region, visual)

    candidate = puzzle.get("solver_kind_candidate", puzzle.get("type", "unknown"))
    grid = records.get("grid_geometry", {})
    if candidate == "unknown" and grid.get("status") == "located":
        candidate = "keypad"
    if reference:
        return PuzzleRecognition(None, "instructions_or_reference_view", tuple(semantic), visual=visual)
    if view not in {"puzzle", "close_up"} or ordinary:
        return PuzzleRecognition(None, "ordinary_or_ambiguous_view", visual=visual)
    if block_text:
        board_cues = tuple(text for text in semantic if _BOARD.search(text))
        piece_cues = tuple(text for text in semantic if _BLOCKS.search(text))
        # A model's family label alone can describe a puzzle hidden in an ordinary close-up.
        if view == "puzzle" and candidate in {"unknown", "sliding"} and board_cues and piece_cues and target_cues:
            return PuzzleRecognition("sliding_block", "corroborated_scene_evidence",
                                     tuple(dict.fromkeys((*block_text, *board_cues, *piece_cues, *target_cues))), region)
        return PuzzleRecognition(None, "insufficient_block_board_evidence", block_text, visual=visual)
    if candidate not in _FAMILIES:
        return PuzzleRecognition(None, "no_supported_family_evidence", visual=visual)
    if candidate == "pipe_network" and not (
        any(_PIPE_PUZZLE.search(text) for text in semantic)
        or (view == "puzzle" and region is not None and any(_BOARD.search(text) for text in semantic))
    ):
        return PuzzleRecognition(None, "ordinary_pipework", visual=visual)
    # For close-ups require a panel as the main subject or independently located keypad geometry.
    if view == "close_up" and not (
        grid.get("status") == "located" or (region is not None and candidate != "chessboard")
        or (foreground and any(text in (foreground[0], description) for text in puzzle.get("type_evidence", ())))
    ):
        return PuzzleRecognition(None, "no_prominent_puzzle", visual=visual)
    evidence = tuple(puzzle.get("type_evidence") or ()) or tuple(text for text in scene_text if text)
    if grid.get("status") == "located":
        evidence = (*evidence, "located_keypad_geometry")
    return PuzzleRecognition(candidate, "scene_family", evidence, region, visual)
