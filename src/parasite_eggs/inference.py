"""Detect eggs in new images and write predictions.csv, summary.json and optional annotated copies."""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from parasite_eggs.detections import DEFAULT_CONF_THRESHOLD, Detection
from parasite_eggs.galleries import annotated_copy
from parasite_eggs.yolo_adapter import YoloDetector

logger = logging.getLogger("parasite_eggs.inference")

IMAGE_SUFFIXES: tuple[str, ...] = (".jpg", ".jpeg", ".png")
PREDICTION_COLUMNS: tuple[str, ...] = (
    "image", "x1", "y1", "x2", "y2", "class_id", "species", "confidence",
)
PREDICT_REPORTS_ROOT = Path("reports/predict")
ANNOTATED_DIR = "annotated"
ANNOTATED_JPEG_QUALITY = 95


def list_images(source: Path) -> list[Path]:
    source = Path(source)
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"Image source not found: {source}")
    return sorted(
        (path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: path.name,
    )


def is_readable_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return False
    return True


def default_predict_dir(source: Path) -> Path:
    source = Path(source)
    return PREDICT_REPORTS_ROOT / (source.stem if source.suffix.lower() in IMAGE_SUFFIXES else source.name)


def run_inference(
    detector: Any,
    source: Path,
    out_dir: Path,
    *,
    conf: float = DEFAULT_CONF_THRESHOLD,
    save_annotated: bool = False,
    weights_label: str | None = None,
) -> dict:
    candidates = list_images(source)
    readable = [path for path in candidates if _readable_or_warn(path)]
    skipped = [path.name for path in candidates if path not in readable]
    detections = detector.predict(readable, conf) if readable else {}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    found = {path: detections[str(path)] for path in readable}
    _write_predictions(out_dir / "predictions.csv", found)
    if save_annotated:
        _write_annotated_copies(out_dir / ANNOTATED_DIR, found)

    summary = {
        "n_images": len(readable),
        "n_detections": sum(len(items) for items in found.values()),
        "n_images_without_detection": sum(not items for items in found.values()),
        "n_skipped": len(skipped),
        "skipped": skipped,
        "conf_threshold": conf,
        "weights": weights_label,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_cli(args) -> int:
    out_dir = args.out if args.out is not None else default_predict_dir(args.source)
    try:
        with YoloDetector(args.weights, args.device) as detector:
            summary = run_inference(
                detector, args.source, out_dir,
                conf=args.conf, save_annotated=args.save_annotated, weights_label=str(args.weights),
            )
    except FileNotFoundError as error:
        logger.error("%s", error)
        return 1
    logger.info(
        "Predicted %d images (%d detections, %d without detection, %d skipped). Output in %s",
        summary["n_images"], summary["n_detections"], summary["n_images_without_detection"],
        summary["n_skipped"], out_dir,
    )
    return 0


def _readable_or_warn(path: Path) -> bool:
    if is_readable_image(path):
        return True
    logger.warning("Skipping unreadable image: %s", path.name)
    return False


def _write_predictions(path: Path, found: dict[Path, Sequence[Detection]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(PREDICTION_COLUMNS)
        for image, detections in found.items():
            if not detections:
                writer.writerow([image.name, *([""] * (len(PREDICTION_COLUMNS) - 1))])
            writer.writerows(_row_of(image.name, detection) for detection in detections)


def _row_of(image_name: str, detection: Detection) -> list[str | int]:
    return [
        image_name,
        f"{detection.x1:.1f}", f"{detection.y1:.1f}", f"{detection.x2:.1f}", f"{detection.y2:.1f}",
        detection.class_id, detection.species, f"{detection.confidence:.4f}",
    ]


def _write_annotated_copies(folder: Path, found: dict[Path, Sequence[Detection]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for image_path, detections in found.items():
        annotated_copy(image_path, detections).save(folder / image_path.name, quality=ANNOTATED_JPEG_QUALITY)
