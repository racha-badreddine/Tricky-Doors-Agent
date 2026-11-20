"""Render local review images for the issue #40 screenshot fixtures. Requires Pillow."""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import fill

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "fixtures" / "labels" / "world01"
OUTPUT = ROOT / "fixtures" / "review_visualizations"
BACKGROUND = "#171b22"
FOREGROUND = "#f5f7fa"


def render_frame(label: dict, box_font: ImageFont.FreeTypeFont, panel_font: ImageFont.FreeTypeFont) -> Image.Image:
    with Image.open(ROOT / label["image"]) as source:
        frame = source.convert("RGB")
    width, height = frame.size
    overlay = ImageDraw.Draw(frame)
    targets = {target["ref"]: target["status"] for target in label["interaction_targets"]}
    styles = {
        "objects": "#54d6ff",
        "inventory_detections": "#b2f567",
        "ui_elements": "#ff72c5",
    }
    tags: list[tuple[str, int, int, int, str, str]] = []
    for layer in ("ui_elements", "objects", "inventory_detections"):
        for annotation in label[layer]:
            x1, y1, x2, y2 = annotation["bbox"]
            id_ = annotation["id"]
            status = targets.get(id_)
            color = styles[layer]
            if layer == "ui_elements" and annotation["role"] != "control":
                color = "#9a96b8"
            partial = annotation.get("visibility") == "partial"
            overlay.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=1 if partial else 2)
            name = (annotation["item_id"] or "unknown item") if layer == "inventory_detections" else id_
            if partial:
                name += " ~"
            if status:
                name += " *" if status == "candidate" else " +"
            tag_width = int(overlay.textlength(name, font=box_font)) + 8
            tag_x = min(x1, width - tag_width)
            if annotation.get("kind") in ("board_cell", "pipe_cell"):
                tag_y = min(y2 - 16, height - 16)
            else:
                tag_y = y1 - 17 if y1 >= 17 else min(y2, height - 17)
            text_color = "#ffbe55" if status == "candidate" else FOREGROUND
            tags.append((name, tag_x, tag_y, tag_width, color, text_color))

    occupied: list[tuple[int, int, int, int]] = []
    for name, x, preferred_y, tag_width, color, text_color in tags:
        right = x + tag_width
        y = preferred_y
        for offset in (0, -17, 17, -34, 34, -51, 51):
            trial = preferred_y + offset
            if 0 <= trial <= height - 17 and all(
                right <= left or x >= end or trial + 17 <= top or trial >= bottom
                for left, top, end, bottom in occupied
            ):
                y = trial
                break
        occupied.append((x, y, right, y + 17))
        overlay.rectangle((x, y, right - 1, y + 16), fill=BACKGROUND, outline=color)
        overlay.text((x + 4, y + 1), name, fill=text_color, font=box_font)

    inventory = label["inventory_detections"]
    item_names = [item["item_id"] or f"unknown ({item['appearance']})" for item in inventory]
    inventory_text = ", ".join(
        f"{name} x{item['count']}" if "count" in item else name
        for name, item in zip(item_names, inventory, strict=True)
    )
    if not inventory_text:
        inventory_text = "Hidden" if label["coverage"]["inventory_detections"] == "occluded" else "Empty"
    coverage = ", ".join(f"{layer}: {status}" for layer, status in label["coverage"].items() if layer != "notes")
    notes = " ".join(filter(None, [*label["coverage"]["notes"], label["review"].get("state")]))
    details = (
        f"Scene: {label['scene_id']}\n"
        f"View: {label['view_type']}    Puzzle: {label['puzzle_kind'] or 'None'}\n"
        + (f"Observed state: {label['view_state']}\n" if "view_state" in label else "")
        + fill(f"Inventory: {inventory_text}", width=105, subsequent_indent="    ")
        + "\nBlue: object | Green: inventory | Pink: control | Gray: UI region | * candidate | + confirmed | ~ partial"
        + "\n" + fill(f"Coverage: {coverage}", width=105, subsequent_indent="    ")
        + ("\n" + fill(f"Review: {notes}", width=105, subsequent_indent="    ") if notes else "")
    )
    canvas = Image.new("RGB", (width, height + 36 + 30 * len(details.splitlines())), BACKGROUND)
    canvas.paste(frame, (0, 0))
    ImageDraw.Draw(canvas).multiline_text((18, height + 12), details, fill=FOREGROUND, font=panel_font, spacing=6)
    return canvas


def main() -> None:
    annotations = sorted(LABELS.rglob("*.json"))
    if not annotations:
        raise SystemExit(f"No screenshot annotations under {LABELS}")

    box_font = ImageFont.load_default(size=12)
    panel_font = ImageFont.load_default(size=23)
    caption_font = ImageFont.load_default(size=14)
    columns = 5
    tile_width, tile_height = 336, 202
    rows = (len(annotations) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), BACKGROUND)
    captions = ImageDraw.Draw(sheet)

    for index, path in enumerate(annotations):
        label = json.loads(path.read_text(encoding="utf-8"))
        review = render_frame(label, box_font, panel_font)
        destination = OUTPUT / path.relative_to(LABELS).with_suffix(".png")
        destination.parent.mkdir(parents=True, exist_ok=True)
        review.save(destination)

        width, height = label["image_size"]
        thumbnail = review.crop((0, 0, width, height))
        thumbnail.thumbnail((320, 144), Image.Resampling.LANCZOS)
        x, y = (index % columns) * tile_width + 8, (index // columns) * tile_height + 8
        sheet.paste(thumbnail, (x, y))
        captions.multiline_text(
            (x, y + 148),
            f"{Path(label['image']).name}\n{label['scene_id']}",
            fill=FOREGROUND,
            font=caption_font,
            spacing=4,
        )

    contact_sheet = OUTPUT / "contact_sheet.png"
    sheet.save(contact_sheet)
    print(f"Rendered {len(annotations)} review images in {OUTPUT}")
    print(f"Contact sheet: {contact_sheet}")


if __name__ == "__main__":
    main()
