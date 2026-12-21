"""Pillow drawing shared by evaluation (galleries) and inference (annotated copies)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from parasite_eggs.detections import Detection

GROUND_TRUTH_COLOR = "#00b050"
PREDICTION_COLOR = "#e00000"
GRID_COLUMNS = 4
MAX_GALLERY_TILES = 16
TILE_SIZE_PX = 320
CAPTION_HEIGHT_PX = 40
CAPTION_FONT_PX = 12
MIN_LABEL_FONT_PX = 10
LABEL_FONT_DIVISOR = 60  # label height = image width / 60, so full-size annotations stay readable
LINE_WIDTH_DIVISOR = 400
BACKGROUND_COLOR = "white"
CAPTION_COLOR = "black"
GALLERY_JPEG_QUALITY = 90
NO_ERRORS_MESSAGE = "no errors"


@dataclass(frozen=True)
class LabelledBox:
    x1: float
    y1: float
    x2: float
    y2: float
    label: str


@dataclass(frozen=True)
class GalleryTile:
    image_path: Path
    ground_truth: Sequence[LabelledBox]
    detections: Sequence[Detection]
    caption: str


def detection_label(detection: Detection) -> str:
    return f"{detection.species} {detection.confidence:.2f}"


def labelled_boxes_of(detections: Iterable[Detection]) -> list[LabelledBox]:
    return [
        LabelledBox(d.x1, d.y1, d.x2, d.y2, detection_label(d)) for d in detections
    ]


def draw_boxes(
    image: Image.Image, boxes: Iterable[LabelledBox], color: str, *, scale: float = 1.0
) -> None:
    """Draw boxes (given in source pixels) onto image, which is `scale` times the source size."""
    draw = ImageDraw.Draw(image)
    font_px = max(MIN_LABEL_FONT_PX, image.width // LABEL_FONT_DIVISOR)
    font = ImageFont.load_default(size=font_px)
    line_width = max(1, image.width // LINE_WIDTH_DIVISOR)
    for box in boxes:
        x1, y1, x2, y2 = (value * scale for value in (box.x1, box.y1, box.x2, box.y2))
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        if box.label:
            draw.text((x1, max(0.0, y1 - font_px - 2)), box.label, fill=color, font=font)


def annotated_copy(source: Path, detections: Iterable[Detection]) -> Image.Image:
    """A full-size RGB copy of the image with the predictions drawn; the source is untouched."""
    with Image.open(source) as opened:
        image = opened.convert("RGB")
    draw_boxes(image, labelled_boxes_of(detections), PREDICTION_COLOR)
    return image


def save_gallery(tiles: Sequence[GalleryTile], out_path: Path) -> Path:
    """Write a grid of up to MAX_GALLERY_TILES tiles, or a single "no errors" tile when empty."""
    rendered = [_render_tile(tile) for tile in tiles[:MAX_GALLERY_TILES]]
    grid = _grid_of(rendered) if rendered else _message_tile(NO_ERRORS_MESSAGE)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path, quality=GALLERY_JPEG_QUALITY)
    return out_path


def _render_tile(tile: GalleryTile) -> Image.Image:
    with Image.open(tile.image_path) as opened:
        image = opened.convert("RGB")
    scale = min(TILE_SIZE_PX / image.width, TILE_SIZE_PX / image.height)
    image = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    draw_boxes(image, tile.ground_truth, GROUND_TRUTH_COLOR, scale=scale)
    draw_boxes(image, labelled_boxes_of(tile.detections), PREDICTION_COLOR, scale=scale)
    canvas = Image.new("RGB", (TILE_SIZE_PX, TILE_SIZE_PX + CAPTION_HEIGHT_PX), BACKGROUND_COLOR)
    canvas.paste(image, ((TILE_SIZE_PX - image.width) // 2, (TILE_SIZE_PX - image.height) // 2))
    ImageDraw.Draw(canvas).multiline_text(
        (4, TILE_SIZE_PX + 4),
        tile.caption,
        fill=CAPTION_COLOR,
        font=ImageFont.load_default(size=CAPTION_FONT_PX),
    )
    return canvas


def _grid_of(tiles: Sequence[Image.Image]) -> Image.Image:
    columns = min(GRID_COLUMNS, len(tiles))
    rows = math.ceil(len(tiles) / columns)
    tile_width, tile_height = tiles[0].size
    grid = Image.new("RGB", (columns * tile_width, rows * tile_height), BACKGROUND_COLOR)
    for position, tile in enumerate(tiles):
        grid.paste(tile, ((position % columns) * tile_width, (position // columns) * tile_height))
    return grid


def _message_tile(message: str) -> Image.Image:
    tile = Image.new("RGB", (TILE_SIZE_PX, CAPTION_HEIGHT_PX * 2), BACKGROUND_COLOR)
    ImageDraw.Draw(tile).text(
        (8, CAPTION_HEIGHT_PX // 2),
        message,
        fill=CAPTION_COLOR,
        font=ImageFont.load_default(size=CAPTION_FONT_PX * 2),
    )
    return tile
