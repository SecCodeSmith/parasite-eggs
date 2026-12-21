"""Class histogram and dataset statistics for a prepared YOLO dataset (spec: data-analysis)."""

import csv
import json
import logging
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from parasite_eggs.dataset import SPLITS, majority_class
from parasite_eggs.plotting import SPECIES_COLORS, SPLIT_COLORS, new_figure, save_figure

logger = logging.getLogger("parasite_eggs.analysis")

SMALL_OBJECT_PX = 16
CHART_FILES = ("class_histogram.png", "split_distribution.png", "box_sizes.png",
               "resolutions.png", "boxes_per_image.png")
LOG_SCALE_RATIO = 100
TITLE_SIZE = 14
LABEL_SIZE = 12
TICK_SIZE = 11
BOX_SIZE_BINS = 30


@dataclass(frozen=True)
class Box:
    class_id: int
    width_px: float
    height_px: float
    relative_long_side: float


@dataclass(frozen=True)
class Image:
    file_name: str
    split: str
    source_width: int
    source_height: int
    sha256: str
    boxes: tuple[Box, ...]

    @property
    def class_ids(self) -> list[int]:
        return [box.class_id for box in self.boxes]



# --------------------------------------------------------------------------- loading

def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run `python -m parasite_eggs prepare` first")
    return path


def _validated_base_name(file_name: str) -> str:
    if not file_name or any(token in file_name for token in ("/", "\\", "..")):
        raise ValueError(f"manifest file_name must be a plain file name, got {file_name!r}")
    return file_name


def _read_boxes(label_path: Path, source_width: int, source_height: int) -> tuple[Box, ...]:
    if not label_path.is_file():
        raise FileNotFoundError(f"{label_path} not found: run `python -m parasite_eggs prepare` again")
    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        class_id, _, _, w_norm, h_norm = line.split()
        width_px, height_px = float(w_norm) * source_width, float(h_norm) * source_height
        boxes.append(Box(int(class_id), width_px, height_px,
                         max(width_px, height_px) / max(source_width, source_height)))
    return tuple(boxes)


def _load_images(data_dir: Path, manifest_csv: Path) -> list[Image]:
    images = []
    with manifest_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            file_name = _validated_base_name(row["file_name"])
            width, height = int(row["source_width"]), int(row["source_height"])
            label_path = data_dir / "labels" / row["split"] / f"{Path(file_name).stem}.txt"
            images.append(Image(file_name, row["split"], width, height, row["sha256"],
                                _read_boxes(label_path, width, height)))
    return images


# --------------------------------------------------------------------------- statistics

def _per_class_counts(images: list[Image], class_names: list[str]) -> tuple[dict[str, int], dict[str, int]]:
    boxes = {name: 0 for name in class_names}
    present = {name: 0 for name in class_names}
    for image in images:
        for class_id in image.class_ids:
            boxes[class_names[class_id]] += 1
        for class_id in set(image.class_ids):
            present[class_names[class_id]] += 1
    return boxes, present


def _split_class_counts(images: list[Image], class_names: list[str]) -> dict[str, dict[str, int]]:
    counts = {split: {name: 0 for name in class_names} for split in SPLITS}
    for image in images:
        if image.boxes:
            counts[image.split][class_names[majority_class(image.class_ids)]] += 1
    return counts


def _min_median_max(values: list[float]) -> dict[str, float]:
    return {"min": float(np.min(values)), "median": float(np.median(values)), "max": float(np.max(values))}


def _relative_long_side_stats(values: list[float]) -> dict[str, float]:
    return {"min": float(np.min(values)), "p1": float(np.percentile(values, 1)),
            "p5": float(np.percentile(values, 5)), "median": float(np.median(values)),
            "max": float(np.max(values))}


def _duplicates(images: list[Image]) -> dict:
    groups: dict[str, list[Image]] = defaultdict(list)
    for image in images:
        groups[image.sha256].append(image)
    duplicated = {sha: members for sha, members in groups.items() if len(members) > 1}
    cross_split = [
        {"sha256": sha, "images": [{"file_name": m.file_name, "split": m.split} for m in members]}
        for sha, members in duplicated.items() if len({m.split for m in members}) > 1
    ]
    return {"n_groups": len(duplicated), "cross_split": cross_split}


def _summarize(images: list[Image], class_names: list[str], imgsz: int, small_px: int) -> dict:
    boxes = [box for image in images for box in image.boxes]
    widths = [box.width_px for box in boxes]
    heights = [box.height_px for box in boxes]
    relative = [box.relative_long_side for box in boxes]
    boxes_per_class, images_per_class = _per_class_counts(images, class_names)
    resolutions = Counter(f"{i.source_width}x{i.source_height}" for i in images)
    boxes_per_image = Counter(str(len(i.boxes)) for i in images)
    return {
        "n_images": len(images),
        "n_boxes": len(boxes),
        "class_names": class_names,
        "boxes_per_class": boxes_per_class,
        "images_per_class": images_per_class,
        "split_counts": {split: sum(1 for i in images if i.split == split) for split in SPLITS},
        "split_class_counts": _split_class_counts(images, class_names),
        "resolutions": dict(resolutions.most_common()),
        "boxes_per_image": dict(sorted(boxes_per_image.items(), key=lambda item: int(item[0]))),
        "box_size_px": {"width": _min_median_max(widths), "height": _min_median_max(heights)},
        "box_relative_long_side": _relative_long_side_stats(relative),
        "small_objects": {"imgsz": imgsz, "threshold_px": small_px,
                          "count": sum(1 for value in relative if value * imgsz < small_px)},
        "duplicates": _duplicates(images),
    }


# --------------------------------------------------------------------------- charts

def _style_axes(ax, title: str, xlabel: str, ylabel: str = "") -> None:
    ax.set_title(title, fontsize=TITLE_SIZE, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)
    ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)


def _horizontal_bar_chart(labels: list[str], values: list[int], colors: Sequence[str],
                          title: str, xlabel: str) -> Figure:
    fig, ax = new_figure(10, max(4.0, 0.5 * len(labels) + 1.5))
    bars = ax.barh(labels, values, color=list(colors))
    ax.invert_yaxis()
    ax.bar_label(bars, padding=3, fontsize=TICK_SIZE)
    ax.margins(x=0.12)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    _style_axes(ax, title, xlabel)
    return fig


def _class_histogram(summary: dict) -> Figure:
    names = summary["class_names"]
    return _horizontal_bar_chart(names, [summary["boxes_per_class"][n] for n in names], SPECIES_COLORS,
                                 "Boxes per species", "Number of annotated boxes")


def _split_distribution(summary: dict) -> Figure:
    names = summary["class_names"]
    fig, ax = new_figure(10, max(5.0, 0.7 * len(names) + 1.5))
    bar_height = 0.8 / len(SPLITS)
    positions = np.arange(len(names))
    for offset, split in enumerate(SPLITS):
        counts = [summary["split_class_counts"][split][name] for name in names]
        bars = ax.barh(positions + offset * bar_height, counts, bar_height,
                       color=SPLIT_COLORS[split], label=split)
        ax.bar_label(bars, labels=[str(c) if c else "" for c in counts], padding=2, fontsize=9)
    ax.set_yticks(positions + bar_height, names)
    ax.invert_yaxis()
    ax.margins(x=0.1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(title="Split", fontsize=TICK_SIZE, title_fontsize=TICK_SIZE, ncols=len(SPLITS),
              loc="upper center", bbox_to_anchor=(0.5, -0.08))  # below the axis: bars fill the plot area
    _style_axes(ax, "Images per species and split (majority class)", "Number of images")
    return fig


def _size_histogram(ax, values: list[float], threshold: float, threshold_label: str,
                    title: str, xlabel: str) -> None:
    ax.hist(values, bins=BOX_SIZE_BINS, color="#1f77b4", edgecolor="white")
    ax.axvline(threshold, color="#d62728", linestyle="--", linewidth=1.8, label=threshold_label)
    ax.grid(axis="both", alpha=0.25, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(fontsize=TICK_SIZE)
    _style_axes(ax, title, xlabel, "Number of boxes")


def _box_sizes(images: list[Image], imgsz: int, small_px: int) -> Figure:
    boxes = [box for image in images for box in image.boxes]
    fig, (ax_px, ax_rel) = plt.subplots(1, 2, figsize=(13, 5.5))
    _size_histogram(ax_px, [max(b.width_px, b.height_px) for b in boxes], small_px,
                    f"Small-object threshold ({small_px} px)",
                    "Box size in source pixels", "Long side of the box (source px)")
    _size_histogram(ax_rel, [b.relative_long_side for b in boxes], small_px / imgsz,
                    f"Small-object threshold ({small_px} px at imgsz {imgsz})",
                    "Box size relative to the image", "Long side of the box / long side of the image")
    return fig


def _resolutions(summary: dict) -> Figure:
    labels = list(summary["resolutions"])
    return _horizontal_bar_chart(labels, [summary["resolutions"][k] for k in labels],
                                 ["#1f77b4"] * len(labels), "Source image resolutions", "Number of images")


def _boxes_per_image(summary: dict) -> Figure:
    labels = list(summary["boxes_per_image"])
    counts = [summary["boxes_per_image"][k] for k in labels]
    fig, ax = new_figure(9, 5.5)
    bars = ax.bar(labels, counts, color="#1f77b4")
    ax.margins(y=0.1)
    ax.bar_label(bars, padding=3, fontsize=TICK_SIZE)
    if counts and max(counts) / min(counts) > LOG_SCALE_RATIO:
        ax.set_yscale("log")
    _style_axes(ax, "Boxes per image", "Number of boxes in the image", "Number of images")
    return fig


# --------------------------------------------------------------------------- outputs

def _write_charts(images: list[Image], summary: dict, out_dir: Path) -> None:
    small = summary["small_objects"]
    figures = (
        _class_histogram(summary), _split_distribution(summary),
        _box_sizes(images, small["imgsz"], small["threshold_px"]),
        _resolutions(summary), _boxes_per_image(summary),
    )
    for chart_file, figure in zip(CHART_FILES, figures, strict=True):
        save_figure(figure, out_dir / chart_file)


def _report(summary: dict) -> str:
    sizes = summary["box_size_px"]
    relative = summary["box_relative_long_side"]
    small = summary["small_objects"]
    duplicates = summary["duplicates"]
    split_counts = ", ".join(f"{split} {n}" for split, n in summary["split_counts"].items())
    return f"""# Dataset analysis

| Quantity | Value |
|---|---|
| Images | {summary["n_images"]} |
| Annotated boxes | {summary["n_boxes"]} |
| Species | {len(summary["class_names"])} |
| Images per split | {split_counts} |
| Median box (source px) | {sizes["width"]["median"]:.1f} x {sizes["height"]["median"]:.1f} |
| Median relative long side | {relative["median"]:.3f} |
| Smallest relative long side | {relative["min"]:.4f} |
| Boxes below {small["threshold_px"]} px at imgsz {small["imgsz"]} | {small["count"]} |
| Duplicate image groups | {duplicates["n_groups"]} |
| Duplicate groups spanning splits | {len(duplicates["cross_split"])} |

## Boxes per species

![Boxes per species]({CHART_FILES[0]})

## Split distribution

![Images per species and split]({CHART_FILES[1]})

## Box sizes

![Box size distributions]({CHART_FILES[2]})

## Source resolutions

![Source resolutions]({CHART_FILES[3]})

## Boxes per image

![Boxes per image]({CHART_FILES[4]})
"""


def analyze_dataset(data_dir: Path, out_dir: Path, *, imgsz: int = 640,
                    small_px: int = SMALL_OBJECT_PX) -> dict:
    manifest_csv = _require_file(data_dir / "manifest.csv")
    manifest_json = _require_file(data_dir / "manifest.json")
    class_names = json.loads(manifest_json.read_text(encoding="utf-8"))["class_names"]
    images = _load_images(data_dir, manifest_csv)
    summary = _summarize(images, class_names, imgsz, small_px)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_charts(images, summary, out_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(_report(summary), encoding="utf-8")
    logger.info("Analysed %d images, %d boxes -> %s", summary["n_images"], summary["n_boxes"], out_dir)
    return summary


def run_cli(args) -> int:
    analyze_dataset(args.data, args.out, imgsz=args.imgsz)
    return 0
