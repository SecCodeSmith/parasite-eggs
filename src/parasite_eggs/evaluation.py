"""Score a detector on a held-out split and write a report whose layout is the same for any detector."""

from __future__ import annotations

import csv
import json
import logging
import shutil
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from parasite_eggs.dataset import majority_class
from parasite_eggs.detections import (
    DEFAULT_CONF_THRESHOLD,
    NO_DETECTION,
    NO_DETECTION_LABEL,
    Detection,
    ImageLevelMetrics,
    image_level_metrics,
    image_prediction,
)
from parasite_eggs.galleries import MAX_GALLERY_TILES, GalleryTile, LabelledBox, save_gallery
from parasite_eggs.plotting import new_figure, save_figure
from parasite_eggs.yolo_adapter import DetectionScores, YoloDetector

logger = logging.getLogger("parasite_eggs.evaluation")

METRICS_KEYS: tuple[str, ...] = (
    "detector", "weights", "split", "n_images", "conf_threshold",
    "map50", "map50_95", "precision", "recall", "accuracy", "macro_f1", "no_detection_rate",
    "speed_ms", "device", "per_class", "per_group",
)
REPORT_FILES: tuple[str, ...] = (
    "metrics.json", "per_class.csv", "confusion_matrix.csv", "confusion_matrix.png",
    "pr_curve.png", "gallery_correct.jpg", "gallery_errors.jpg", "report.md",
)
EVAL_REPORTS_ROOT = Path("reports/eval")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
MANIFEST_NAME = "manifest.csv"
UNKNOWN_RESOLUTION = "unknown"
ALL_CLASSES_LABEL = "all"
PER_CLASS_COLUMNS = (
    "class_id", "species", "precision", "recall", "map50", "map50_95",
    "image_precision", "image_recall", "image_f1", "support",
)
LABEL_FIELD_COUNT = 5  # class cx cy w h
BAR_HEIGHT = 0.4

LabelRow = tuple[int, float, float, float, float]


class ClassMismatchError(ValueError):
    """The detector's class names differ from the dataset's, in content or order."""


@dataclass(frozen=True)
class _Sample:
    image: Path
    true_class: int | None  # None: unlabelled image, excluded from image-level metrics
    ground_truth: tuple[LabelRow, ...]
    resolution: str
    detections: tuple[Detection, ...]
    predicted: int

    @property
    def top_confidence(self) -> float:
        return max((d.confidence for d in self.detections), default=0.0)

    @property
    def is_correct(self) -> bool:
        return self.true_class is not None and self.predicted == self.true_class

    @property
    def is_error(self) -> bool:
        return self.true_class is not None and self.predicted != self.true_class


def default_eval_dir(weights: Path) -> Path:
    return EVAL_REPORTS_ROOT / weights.parent.parent.name


def evaluate(
    detector: Any,
    data_yaml: Path,
    out_dir: Path,
    *,
    weights_label: str,
    split: str = "test",
    conf: float = DEFAULT_CONF_THRESHOLD,
    detector_name: str = "yolo",
) -> dict:
    data_yaml = Path(data_yaml)
    root, class_names = load_dataset(data_yaml)
    require_same_classes(detector.class_names(), class_names)
    images = split_images(root, split)

    scores = detector.score(data_yaml, split)
    samples = _predict_samples(detector, images, root, split, conf, resolutions(root, images))
    labelled = [sample for sample in samples if sample.true_class is not None]
    image_metrics = image_level_metrics(
        [sample.true_class for sample in labelled],
        [sample.predicted for sample in labelled],
        class_names,
    )
    metrics = {
        "detector": detector_name,
        "weights": weights_label,
        "split": split,
        "n_images": len(samples),
        "conf_threshold": conf,
        "map50": scores.map50,
        "map50_95": scores.map50_95,
        "precision": scores.precision,
        "recall": scores.recall,
        "accuracy": image_metrics.accuracy,
        "macro_f1": image_metrics.macro_f1,
        "no_detection_rate": image_metrics.no_detection_rate,
        "speed_ms": scores.speed_ms,
        "device": detector.device_name(),
        "per_class": _per_class(class_names, scores, image_metrics),
        "per_group": _per_group(detector, data_yaml, split, samples),
    }
    _write_report(out_dir, metrics, scores, image_metrics, samples, class_names)
    return metrics


def run_cli(args) -> int:
    out_dir = args.out if args.out is not None else default_eval_dir(args.weights)
    try:
        with YoloDetector(args.weights, args.device) as detector:
            metrics = evaluate(
                detector, args.data, out_dir,
                weights_label=str(args.weights), split=args.split, conf=args.conf,
            )
    except (FileNotFoundError, ClassMismatchError) as error:
        logger.error("%s", error)
        return 1
    logger.info(
        "Evaluated %d %s images: mAP@0.5 %.3f, accuracy %.3f. Report in %s",
        metrics["n_images"], args.split, metrics["map50"], metrics["accuracy"], out_dir,
    )
    return 0


def load_dataset(data_yaml: Path) -> tuple[Path, list[str]]:
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset descriptor not found: {data_yaml}")
    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(config.get("path", "."))
    if not root.is_absolute():
        root = data_yaml.parent / root
    names = config["names"]
    if isinstance(names, dict):
        names = [names[class_id] for class_id in sorted(names)]
    return root, list(names)


def require_same_classes(detector_names: Sequence[str], dataset_names: Sequence[str]) -> None:
    if list(detector_names) != list(dataset_names):
        raise ClassMismatchError(
            "The classes of the weights do not match the dataset's. "
            f"Weights: {list(detector_names)}. Dataset: {list(dataset_names)}."
        )


def split_images(root: Path, split: str) -> list[Path]:
    if split != Path(split).name or split in ("", ".", ".."):
        raise ValueError(f"Split must be a plain name, got {split!r}")
    folder = root / "images" / split
    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder for split '{split}' not found: {folder}")
    images = sorted(
        (path for path in folder.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: path.name,
    )
    if not images:
        raise FileNotFoundError(f"Image folder for split '{split}' has no images: {folder}")
    return images


def resolutions(root: Path, images: Sequence[Path]) -> dict[str, str]:
    """Source resolution per file name, "unknown" for images the manifest lacks. Names are only looked up."""
    manifest = root / MANIFEST_NAME
    known: dict[str, str] = {}
    if manifest.is_file():
        with manifest.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                known[row["file_name"]] = f"{row['source_width']}x{row['source_height']}"
    return {image.name: known.get(image.name, UNKNOWN_RESOLUTION) for image in images}


def _predict_samples(
    detector: Any, images: Sequence[Path], root: Path, split: str, conf: float,
    resolutions: dict[str, str],
) -> list[_Sample]:
    detections = detector.predict(images, conf)
    samples = []
    for image in images:
        found = detections[str(image)]
        ground_truth = read_label_file(root / "labels" / split / f"{image.stem}.txt")
        samples.append(
            _Sample(
                image=image,
                true_class=majority_class([row[0] for row in ground_truth]) if ground_truth else None,
                ground_truth=ground_truth,
                resolution=resolutions[image.name],
                detections=tuple(found),
                predicted=image_prediction(found, conf),
            )
        )
    return samples


def read_label_file(path: Path) -> tuple[LabelRow, ...]:
    if not path.is_file():
        return ()
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != LABEL_FIELD_COUNT:
            raise ValueError(f"{path}:{number}: expected {LABEL_FIELD_COUNT} fields, got {len(fields)}")
        rows.append((int(fields[0]), *(float(value) for value in fields[1:])))
    return tuple(rows)



def _per_class(
    class_names: Sequence[str], scores: DetectionScores, image_metrics: ImageLevelMetrics
) -> dict[str, dict[str, float]]:
    return {
        name: {
            **scores.per_class[name],
            "image_precision": image_metrics.per_class[name]["precision"],
            "image_recall": image_metrics.per_class[name]["recall"],
            "image_f1": image_metrics.per_class[name]["f1"],
            "support": image_metrics.per_class[name]["support"],
        }
        for name in class_names
    }


def _per_group(detector: Any, data_yaml: Path, split: str, samples: Sequence[_Sample]) -> list[dict]:
    by_resolution: dict[str, list[_Sample]] = defaultdict(list)
    for sample in samples:
        by_resolution[sample.resolution].append(sample)
    return [
        {
            "resolution": resolution,
            "n_images": len(group),
            "accuracy": _accuracy(group),
            "map50": detector.score(data_yaml, split, image_list=[s.image for s in group]).map50,
        }
        for resolution, group in sorted(by_resolution.items())
    ]


def _accuracy(samples: Sequence[_Sample]) -> float:
    labelled = [sample for sample in samples if sample.true_class is not None]
    if not labelled:
        return 0.0
    return sum(sample.is_correct for sample in labelled) / len(labelled)


def _write_report(
    out_dir: Path, metrics: dict, scores: DetectionScores, image_metrics: ImageLevelMetrics,
    samples: Sequence[_Sample], class_names: Sequence[str],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_per_class_csv(out_dir / "per_class.csv", metrics)
    write_confusion_csv(out_dir / "confusion_matrix.csv", image_metrics)
    write_confusion_png(out_dir / "confusion_matrix.png", image_metrics)
    _write_pr_curve(out_dir / "pr_curve.png", scores, metrics)
    _write_galleries(out_dir, samples, class_names)
    (out_dir / "report.md").write_text(_report_markdown(metrics), encoding="utf-8")


def write_per_class_csv(path: Path, metrics: dict) -> None:
    per_class = metrics["per_class"]
    overall = {
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "map50": metrics["map50"],
        "map50_95": metrics["map50_95"],
        "image_precision": _mean_of(per_class, "image_precision"),
        "image_recall": _mean_of(per_class, "image_recall"),
        "image_f1": metrics["macro_f1"],
        "support": sum(row["support"] for row in per_class.values()),
    }
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PER_CLASS_COLUMNS)
        writer.writeheader()
        for class_id, (name, row) in enumerate(per_class.items()):
            writer.writerow({"class_id": class_id, "species": name, **row})
        writer.writerow({"class_id": "", "species": ALL_CLASSES_LABEL, **overall})


def _mean_of(per_class: dict[str, dict[str, float]], key: str) -> float:
    return float(np.mean([row[key] for row in per_class.values()]))


def write_confusion_csv(path: Path, image_metrics: ImageLevelMetrics) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true \\ predicted", *image_metrics.labels])
        for name, counts in zip(image_metrics.labels, image_metrics.confusion, strict=False):
            writer.writerow([name, *counts])


def write_confusion_png(path: Path, image_metrics: ImageLevelMetrics) -> None:
    counts = np.array(image_metrics.confusion)
    fig, ax = new_figure(11.0, 9.0)
    ax.grid(False)
    image = ax.imshow(counts, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(range(len(image_metrics.labels)), image_metrics.labels, rotation=45, ha="right")
    ax.set_yticks(range(counts.shape[0]), image_metrics.labels[: counts.shape[0]])
    ax.set_xlabel("predicted species")
    ax.set_ylabel("true species")
    ax.set_title("Image-level confusion matrix")
    dark_threshold = counts.max() / 2
    for row, column in np.ndindex(counts.shape):
        ax.text(
            column, row, str(counts[row, column]), ha="center", va="center",
            color="white" if counts[row, column] > dark_threshold else "black",
        )
    save_figure(fig, path)


def _write_pr_curve(path: Path, scores: DetectionScores, metrics: dict) -> None:
    if scores.pr_curve_png is not None:
        shutil.copyfile(scores.pr_curve_png, path)
        return
    per_class = metrics["per_class"]
    positions = np.arange(len(per_class))
    fig, ax = new_figure(9.0, 6.0)
    ax.barh(positions - BAR_HEIGHT / 2, [row["precision"] for row in per_class.values()], BAR_HEIGHT, label="precision")
    ax.barh(positions + BAR_HEIGHT / 2, [row["recall"] for row in per_class.values()], BAR_HEIGHT, label="recall")
    ax.set_yticks(positions, list(per_class))
    ax.set_xlim(0, 1)
    ax.set_title("Per-class precision and recall")
    ax.legend()
    save_figure(fig, path)


def _write_galleries(out_dir: Path, samples: Sequence[_Sample], class_names: Sequence[str]) -> None:
    """Correct gallery: least confident hits first. Error gallery: most confident mistakes first."""
    correct = sorted((s for s in samples if s.is_correct), key=lambda s: s.top_confidence)
    errors = sorted((s for s in samples if s.is_error), key=lambda s: -s.top_confidence)
    for name, ranked in (("gallery_correct.jpg", correct), ("gallery_errors.jpg", errors)):
        tiles = [_tile_of(sample, class_names) for sample in _cover_species(ranked)]
        save_gallery(tiles, out_dir / name)


def _cover_species(ranked: Sequence[_Sample]) -> list[_Sample]:
    """Keep ranking order, but let the first example of every species in before the rest."""
    first_per_species: dict[int | None, int] = {}
    for position, sample in enumerate(ranked):
        first_per_species.setdefault(sample.true_class, position)
    leading = set(first_per_species.values())
    order = sorted(leading) + [p for p in range(len(ranked)) if p not in leading]
    return [ranked[position] for position in sorted(order[:MAX_GALLERY_TILES])]


def _tile_of(sample: _Sample, class_names: Sequence[str]) -> GalleryTile:
    with Image.open(sample.image) as image:
        width, height = image.size
    ground_truth = [
        LabelledBox(
            (cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height, ""
        )
        for _, cx, cy, w, h in sample.ground_truth
    ]
    predicted = (
        NO_DETECTION_LABEL
        if sample.predicted == NO_DETECTION
        else f"{class_names[sample.predicted]} {sample.top_confidence:.2f}"
    )
    return GalleryTile(
        sample.image, ground_truth, sample.detections,
        f"true: {class_names[sample.true_class]}\npred: {predicted}",
    )


def _report_markdown(metrics: dict) -> str:
    lines = [
        f"# Evaluation of {metrics['detector']}", "",
        f"- weights: {metrics['weights']}",
        f"- split: {metrics['split']}",
        f"- images: {metrics['n_images']}",
        f"- confidence threshold (image-level): {metrics['conf_threshold']}", "",
        "## Detection and image-level scores", "",
        "| metric | value |", "|---|---|",
        *(
            f"| {key} | {metrics[key]:.4f} |"
            for key in ("map50", "map50_95", "precision", "recall", "accuracy", "macro_f1", "no_detection_rate")
        ),
        "", "## Per class", "",
        "| species | precision | recall | mAP@0.5 | mAP@0.5:0.95 | image F1 | support |",
        "|---|---|---|---|---|---|---|",
        *(
            f"| {name} | {r['precision']:.3f} | {r['recall']:.3f} | {r['map50']:.3f} | "
            f"{r['map50_95']:.3f} | {r['image_f1']:.3f} | {r['support']} |"
            for name, r in metrics["per_class"].items()
        ),
        "", "## By source resolution", "",
        "| resolution | images | accuracy | mAP@0.5 |", "|---|---|---|---|",
        *(
            f"| {g['resolution']} | {g['n_images']} | {g['accuracy']:.3f} | {g['map50']:.3f} |"
            for g in metrics["per_group"]
        ),
        "", f"## Speed (ms per image) on {metrics['device']}", "",
        "| stage | ms |", "|---|---|",
        *(f"| {stage} | {ms:.1f} |" for stage, ms in metrics["speed_ms"].items()),
        "", "## Charts and galleries", "",
        "![confusion matrix](confusion_matrix.png)", "", "![PR curve](pr_curve.png)", "",
        "- gallery_correct.jpg: correct predictions",
        "- gallery_errors.jpg: worst errors",
        "- ground truth is green, predictions are red", "",
    ]
    return "\n".join(lines)
