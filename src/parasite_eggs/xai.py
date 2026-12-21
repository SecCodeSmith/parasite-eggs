"""Explainability: occlusion sensitivity for the YOLO detector, Grad-CAM for the classifier baseline."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image, ImageDraw, ImageFont

from parasite_eggs.classifier import (
    CheckpointError,
    LoadedClassifier,
    ensure_device_available,
    letterbox_geometry,
    load_classifier,
    predict_probabilities,
    preprocess,
    read_rgb,
    require_rgb_uint8,
    resolve_device,
)
from parasite_eggs.dataset import majority_class
from parasite_eggs.detections import Detection, image_prediction
from parasite_eggs.evaluation import (
    ClassMismatchError,
    load_dataset,
    read_label_file,
    require_same_classes,
    split_images,
)
from parasite_eggs.galleries import (
    CAPTION_COLOR,
    CAPTION_FONT_PX,
    CAPTION_HEIGHT_PX,
    GALLERY_JPEG_QUALITY,
    GROUND_TRUTH_COLOR,
    PREDICTION_COLOR,
    LabelledBox,
    draw_boxes,
    labelled_boxes_of,
    save_gallery,
)
from parasite_eggs.gpu import GpuUnavailableError
from parasite_eggs.training import write_json
from parasite_eggs.yolo_adapter import YoloDetector

logger = logging.getLogger("parasite_eggs.xai")

OCCLUSION_CONF = 0.001
IOU_MATCH_THRESHOLD = 0.5
OCCLUSION_PATCH_DIVISOR = 10
DEFAULT_PER_CLASS = 2
DEFAULT_SEED = 42
MAX_ERROR_PANELS = 12
HEATMAP_ALPHA = 0.45
PANEL_TILE_PX = 256
XAI_FILES = ("xai_correct.jpg", "xai_errors.jpg", "xai_metrics.json", "report.md")
METHOD_YOLO = "yolo_occlusion"
METHOD_RESNET = "resnet_gradcam"
GROUP_CORRECT, GROUP_ERROR = "correct", "error"
HEATMAP_COLORMAP = "jet"
TILE_BACKGROUND = "#808080"
PANEL_BACKGROUND = "white"
NO_DETECTION_TEXT = "no detection"
EMPTY_CORRECT_TEXT = "no correct predictions"
OCCLUSION_BATCH = 16
MAX_PER_CLASS = 10  # keeps the JPEG sheet below its 65500 px side limit

Box = tuple[float, float, float, float]
ScoreFn = Callable[[list[np.ndarray]], list[list[Detection]]]


# --------------------------------------------------------------------------- occlusion geometry


def default_patch(height: int, width: int) -> int:
    return max(1, round(max(height, width) / OCCLUSION_PATCH_DIVISOR))


def default_stride(patch: int) -> int:
    return max(1, patch // 2)


def grid_starts(length: int, patch: int, stride: int) -> list[int]:
    starts = list(range(0, max(length - patch, 0) + 1, stride))
    last = length - patch
    if last > 0 and starts[-1] != last:
        starts.append(last)
    return starts


def _corners(box: Box | Detection) -> Box:
    if isinstance(box, Detection):
        return box.x1, box.y1, box.x2, box.y2
    return box


def box_iou(a: Box | Detection, b: Box | Detection) -> float:
    ax1, ay1, ax2, ay2 = _corners(a)
    bx1, by1, bx2, by2 = _corners(b)
    overlap = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - overlap
    return overlap / union if union > 0 else 0.0


def target_score(detections: Sequence[Detection], target: Detection) -> float:
    matches = [
        detection.confidence
        for detection in detections
        if detection.class_id == target.class_id and box_iou(detection, target) >= IOU_MATCH_THRESHOLD
    ]
    return max(matches, default=0.0)


def _occluded(image: np.ndarray, y: int, x: int, patch: int, fill: np.ndarray) -> np.ndarray:
    copy = image.copy()
    copy[y : y + patch, x : x + patch] = fill
    return copy


def occlusion_map(
    image: np.ndarray, target: Detection, score_fn: ScoreFn, patch: int | None = None,
    stride: int | None = None, batch: int = OCCLUSION_BATCH,
) -> np.ndarray:
    require_rgb_uint8(image)
    height, width = image.shape[:2]
    patch = default_patch(height, width) if patch is None else patch
    stride = default_stride(patch) if stride is None else stride
    if min(patch, stride, batch) < 1:
        raise ValueError(f"patch, stride and batch must be at least 1, got {patch}, {stride}, {batch}")
    base = target_score(score_fn([image])[0], target)
    fill = np.rint(image.mean(axis=(0, 1))).astype(np.uint8)
    rows, columns = grid_starts(height, patch, stride), grid_starts(width, patch, stride)
    positions = [(y, x) for y in rows for x in columns]
    scores: list[float] = []
    for start in range(0, len(positions), batch):
        occluded = [_occluded(image, y, x, patch, fill) for y, x in positions[start : start + batch]]
        scores.extend(target_score(found, target) for found in score_fn(occluded))
    drops = (base - np.asarray(scores, dtype=np.float32)).astype(np.float32)
    return drops.reshape(len(rows), len(columns))


def patch_grid_to_heatmap(grid: np.ndarray, size: tuple[int, int], patch: int, stride: int) -> np.ndarray:
    height, width = size
    total = np.zeros((height, width), dtype=np.float32)
    overlap = np.zeros((height, width), dtype=np.float32)
    for row, y in enumerate(grid_starts(height, patch, stride)):
        for column, x in enumerate(grid_starts(width, patch, stride)):
            total[y : y + patch, x : x + patch] += grid[row, column]
            overlap[y : y + patch, x : x + patch] += 1.0
    return np.divide(total, overlap, out=np.zeros_like(total), where=overlap > 0)


def upsample_to(map_: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    tensor = torch.from_numpy(np.ascontiguousarray(map_, dtype=np.float32))[None, None]
    resized = functional.interpolate(tensor, size=size, mode="bilinear", align_corners=False)
    return resized[0, 0].numpy()


def crop_letterbox(square_map: np.ndarray, original_hw: tuple[int, int], imgsz: int) -> np.ndarray:
    height, width = original_hw
    geometry = letterbox_geometry(height, width, imgsz)
    cropped = square_map[
        geometry.pad_y : geometry.pad_y + geometry.new_height,
        geometry.pad_x : geometry.pad_x + geometry.new_width,
    ]
    return upsample_to(cropped, (height, width))


def _box_bounds(shape: tuple[int, int], box: Box) -> tuple[int, int, int, int]:
    """Pixel rows and columns covered by the box, rounded outwards and clamped to the map."""
    x1, y1, x2, y2 = box
    height, width = shape
    return (
        min(max(math.floor(y1), 0), height), min(max(math.ceil(y2), 0), height),
        min(max(math.floor(x1), 0), width), min(max(math.ceil(x2), 0), width),
    )


def energy_in_box(heatmap: np.ndarray, box: Box) -> float:
    positive = np.maximum(heatmap, 0)
    total = float(positive.sum())
    if total <= 0:
        return 0.0
    top, bottom, left, right = _box_bounds(heatmap.shape, box)
    return float(positive[top:bottom, left:right].sum()) / total


def pointing_hit(heatmap: np.ndarray, box: Box) -> bool:
    if heatmap.max() <= 0:
        return False
    row, column = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    top, bottom, left, right = _box_bounds(heatmap.shape, box)
    return bool(top <= row < bottom and left <= column < right)


# --------------------------------------------------------------------------- Grad-CAM and overlay


def default_gradcam_layer(model: torch.nn.Module) -> torch.nn.Module:
    return model.layer4


def gradcam(
    model: torch.nn.Module, input_tensor: torch.Tensor, target_class: int, layer: torch.nn.Module
) -> np.ndarray:
    captured: dict[str, torch.Tensor] = {}
    handle = layer.register_forward_hook(lambda _module, _inputs, output: captured.update(activations=output))
    was_training = model.training
    model.eval()
    try:
        with torch.enable_grad():
            logits = model(input_tensor.detach().requires_grad_(True))
            activations = captured["activations"]
            (gradients,) = torch.autograd.grad(logits[0, target_class], activations)
    finally:
        handle.remove()
        model.train(was_training)
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations.detach()).sum(dim=1, keepdim=True))
    cam = functional.interpolate(cam, size=tuple(input_tensor.shape[2:]), mode="bilinear", align_corners=False)[0, 0]
    peak = cam.max()
    return (cam / peak if peak > 0 else torch.zeros_like(cam)).detach().cpu().numpy().astype(np.float32)


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = HEATMAP_ALPHA) -> np.ndarray:
    """Blend the jet colour map into the image, weighted by heat so cold pixels keep the photograph."""
    positive = np.maximum(heatmap, 0)
    peak = float(positive.max())
    if peak <= 0:
        return image.copy()
    normalised = positive / peak
    colours = matplotlib.colormaps[HEATMAP_COLORMAP](normalised)[..., :3] * 255
    weight = (alpha * normalised)[..., None]
    return np.rint(image * (1 - weight) + colours * weight).astype(np.uint8)


# --------------------------------------------------------------------------- image selection


@dataclass(frozen=True)
class ExplainSample:
    image: Path
    true_class: int
    ground_truth_box: Box
    detections: tuple[Detection, ...]
    predicted: int

    @property
    def top_confidence(self) -> float:
        return max((detection.confidence for detection in self.detections), default=0.0)

    @property
    def is_correct(self) -> bool:
        return self.predicted == self.true_class


def select_images(
    samples: Sequence[ExplainSample], per_class: int, seed: int = DEFAULT_SEED, max_errors: int = MAX_ERROR_PANELS
) -> tuple[list[ExplainSample], list[ExplainSample]]:
    rng = np.random.default_rng(seed)
    correct: list[ExplainSample] = []
    for class_id in sorted({sample.true_class for sample in samples}):
        candidates = sorted(
            (s for s in samples if s.is_correct and s.true_class == class_id), key=lambda s: s.image.name
        )
        if not candidates:
            continue
        picks = rng.choice(len(candidates), size=min(per_class, len(candidates)), replace=False)
        correct.extend(candidates[index] for index in sorted(picks))
    errors = sorted(
        (s for s in samples if not s.is_correct), key=lambda s: (-s.top_confidence, s.image.name)
    )
    return correct, errors[:max_errors]


# --------------------------------------------------------------------------- explain


def _ground_truth_box(rows: Sequence[tuple[int, float, float, float, float]], true_class: int,
                      width: int, height: int) -> Box:
    _, cx, cy, w, h = max((row for row in rows if row[0] == true_class), key=lambda row: row[3] * row[4])
    return (cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height


def _explain_samples(
    detector: Any, images: Sequence[Path], root: Path, split: str, conf: float, n_classes: int
) -> list[ExplainSample]:
    detections = detector.predict(images, conf)
    samples = []
    for image in images:
        rows = read_label_file(root / "labels" / split / f"{image.stem}.txt")
        if not rows:
            continue
        true_class = majority_class([row[0] for row in rows])
        if not 0 <= true_class < n_classes:
            raise ValueError(f"{image.name}: class id {true_class} is outside 0..{n_classes - 1}")
        with Image.open(image) as opened:
            width, height = opened.size
        found = detections[str(image)]
        samples.append(
            ExplainSample(
                image=image,
                true_class=true_class,
                ground_truth_box=_ground_truth_box(rows, true_class, width, height),
                detections=tuple(found),
                predicted=image_prediction(found, conf),
            )
        )
    if not samples:
        raise ValueError(f"No labelled images in split '{split}' to explain")
    return samples


@dataclass(frozen=True)
class _Explained:
    row: dict
    panel: Image.Image
    box_fraction: float


def _scores(heatmap: np.ndarray, box: Box) -> dict:
    return {"energy_in_box": energy_in_box(heatmap, box), "pointing_hit": pointing_hit(heatmap, box)}


def occlusion_heatmap(detector: Any, image: np.ndarray, target: Detection) -> np.ndarray:
    height, width = image.shape[:2]
    patch = default_patch(height, width)
    grid = occlusion_map(image, target, lambda images: detector.predict_arrays(images, OCCLUSION_CONF))
    return patch_grid_to_heatmap(grid, (height, width), patch, default_stride(patch))


def gradcam_heatmap(
    classifier: LoadedClassifier, image: np.ndarray, predicted: int, device: torch.device
) -> np.ndarray:
    tensor = preprocess(image, classifier.imgsz)[None].to(device)
    cam = gradcam(classifier.model, tensor, predicted, default_gradcam_layer(classifier.model))
    return crop_letterbox(cam, image.shape[:2], classifier.imgsz)


def _explain_image(
    sample: ExplainSample, group: str, detector: Any, classifier: LoadedClassifier, device: str,
    class_names: Sequence[str],
) -> _Explained:
    image = read_rgb(sample.image)
    height, width = image.shape[:2]
    top = max(sample.detections, key=lambda d: d.confidence, default=None)
    yolo_heat = None if top is None else occlusion_heatmap(detector, image, top)

    probabilities = predict_probabilities(classifier, [image], device)[0]
    guess = int(np.argmax(probabilities))
    resnet_heat = gradcam_heatmap(classifier, image, guess, resolve_device(device))

    box = sample.ground_truth_box
    row = {
        "image": sample.image.name,
        "true_species": class_names[sample.true_class],
        "yolo_species": None if top is None else top.species,
        "yolo_confidence": None if top is None else top.confidence,
        "resnet_species": class_names[guess],
        "resnet_confidence": float(probabilities[guess]),
        "group": group,
        METHOD_YOLO: None if yolo_heat is None else _scores(yolo_heat, box),
        METHOD_RESNET: _scores(resnet_heat, box),
    }
    panel = _render_panel(sample, row, image, top, yolo_heat, resnet_heat)
    area_fraction = (box[2] - box[0]) * (box[3] - box[1]) / (width * height)
    return _Explained(row, panel, area_fraction)


def _method_summary(entries: Sequence[dict | None]) -> dict:
    present = [entry for entry in entries if entry is not None]
    if not present:
        return {"mean_energy_in_box": None, "pointing_hit_rate": None, "n_images": 0}
    return {
        "mean_energy_in_box": float(np.mean([entry["energy_in_box"] for entry in present])),
        "pointing_hit_rate": float(np.mean([entry["pointing_hit"] for entry in present])),
        "n_images": len(present),
    }


def explain(
    detector: Any, classifier: LoadedClassifier, data_yaml: Path, out_dir: Path, *, split: str = "test",
    per_class: int = DEFAULT_PER_CLASS, conf: float = 0.25, device: str = "cpu", seed: int = DEFAULT_SEED,
    yolo_label: str = "", baseline_label: str = "",
) -> dict:
    if not 0 <= per_class <= MAX_PER_CLASS:
        raise ValueError(f"per_class must be between 0 and {MAX_PER_CLASS}, got {per_class}")
    root, class_names = load_dataset(Path(data_yaml))
    require_same_classes(detector.class_names(), class_names)
    require_same_classes(classifier.class_names, class_names)
    images = split_images(root, split)
    samples = _explain_samples(detector, images, root, split, conf, len(class_names))
    correct, errors = select_images(samples, per_class, seed)

    explained = {
        group: [_explain_image(s, group, detector, classifier, device, class_names) for s in chosen]
        for group, chosen in ((GROUP_CORRECT, correct), (GROUP_ERROR, errors))
    }
    everything = [*explained[GROUP_CORRECT], *explained[GROUP_ERROR]]
    rows = [item.row for item in everything]
    result = {
        "split": split,
        "seed": seed,
        "per_class": per_class,
        "conf_threshold": conf,
        "n_images": len(rows),
        "yolo_weights": yolo_label,
        "baseline_weights": baseline_label,
        "chance_energy": float(np.mean([item.box_fraction for item in everything])) if everything else 0.0,
        "methods": {method: _method_summary([row[method] for row in rows]) for method in (METHOD_YOLO, METHOD_RESNET)},
        "rows": rows,
    }
    _write_outputs(Path(out_dir), result, explained)
    return result


# --------------------------------------------------------------------------- rendering


def _fit(image: np.ndarray) -> tuple[Image.Image, float]:
    scale = PANEL_TILE_PX / max(image.shape[:2])
    size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
    return Image.fromarray(image).resize(size, Image.Resampling.BILINEAR), scale


def _centred_tile(content: Image.Image) -> Image.Image:
    tile = Image.new("RGB", (PANEL_TILE_PX, PANEL_TILE_PX), PANEL_BACKGROUND)
    tile.paste(content, ((PANEL_TILE_PX - content.width) // 2, (PANEL_TILE_PX - content.height) // 2))
    return tile


def _caption_font() -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=CAPTION_FONT_PX)


def _overlay_tile(small: Image.Image, heatmap: np.ndarray | None) -> Image.Image:
    if heatmap is None:
        tile = Image.new("RGB", (PANEL_TILE_PX, PANEL_TILE_PX), TILE_BACKGROUND)
        ImageDraw.Draw(tile).text(
            (8, PANEL_TILE_PX // 2), NO_DETECTION_TEXT, fill=PANEL_BACKGROUND, font=_caption_font()
        )
        return tile
    blended = overlay_heatmap(np.asarray(small), upsample_to(heatmap, (small.height, small.width)))
    return _centred_tile(Image.fromarray(blended))


def _caption(row: dict) -> str:
    yolo = (
        NO_DETECTION_TEXT if row["yolo_species"] is None else f"{row['yolo_species']} {row['yolo_confidence']:.2f}"
    )
    return (
        f"{row['image']}  true: {row['true_species']}\n"
        f"YOLO: {yolo}  ResNet: {row['resnet_species']} {row['resnet_confidence']:.2f}"
    )


def _render_panel(
    sample: ExplainSample, row: dict, image: np.ndarray, top: Detection | None,
    yolo_heat: np.ndarray | None, resnet_heat: np.ndarray,
) -> Image.Image:
    small, scale = _fit(image)
    original = small.copy()
    draw_boxes(original, [LabelledBox(*sample.ground_truth_box, "")], GROUND_TRUTH_COLOR, scale=scale)
    if top is not None:
        draw_boxes(original, labelled_boxes_of([top]), PREDICTION_COLOR, scale=scale)
    tiles = [_centred_tile(original), _overlay_tile(small, yolo_heat), _overlay_tile(small, resnet_heat)]
    panel = Image.new("RGB", (len(tiles) * PANEL_TILE_PX, PANEL_TILE_PX + CAPTION_HEIGHT_PX), PANEL_BACKGROUND)
    for position, tile in enumerate(tiles):
        panel.paste(tile, (position * PANEL_TILE_PX, 0))
    ImageDraw.Draw(panel).multiline_text(
        (4, PANEL_TILE_PX + 4), _caption(row), fill=CAPTION_COLOR, font=_caption_font()
    )
    return panel


def _stack(panels: Sequence[Image.Image]) -> Image.Image:
    sheet = Image.new("RGB", (panels[0].width, sum(panel.height for panel in panels)), PANEL_BACKGROUND)
    top = 0
    for panel in panels:
        sheet.paste(panel, (0, top))
        top += panel.height
    return sheet


def _save_panels(panels: Sequence[Image.Image], path: Path) -> None:
    _stack(panels).save(path, quality=GALLERY_JPEG_QUALITY)


def _save_empty_correct(path: Path) -> None:
    sheet = Image.new("RGB", (3 * PANEL_TILE_PX, CAPTION_HEIGHT_PX * 2), PANEL_BACKGROUND)
    ImageDraw.Draw(sheet).text(
        (8, CAPTION_HEIGHT_PX // 2), EMPTY_CORRECT_TEXT, fill=CAPTION_COLOR, font=_caption_font()
    )
    sheet.save(path, quality=GALLERY_JPEG_QUALITY)


def _write_outputs(out_dir: Path, result: dict, explained: dict[str, list[_Explained]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    correct_path, errors_path = out_dir / "xai_correct.jpg", out_dir / "xai_errors.jpg"
    if explained[GROUP_CORRECT]:
        _save_panels([item.panel for item in explained[GROUP_CORRECT]], correct_path)
    else:
        _save_empty_correct(correct_path)
    if explained[GROUP_ERROR]:
        _save_panels([item.panel for item in explained[GROUP_ERROR]], errors_path)
    else:
        save_gallery([], errors_path)
    write_json(out_dir / "xai_metrics.json", result)
    (out_dir / "report.md").write_text(_report_markdown(result), encoding="utf-8")


def _format_optional(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _report_markdown(result: dict) -> str:
    lines = [
        "# Explainability report", "",
        f"- split: {result['split']}",
        f"- seed: {result['seed']}",
        f"- YOLO weights: {result['yolo_weights']}",
        f"- baseline weights: {result['baseline_weights']}",
        f"- images explained: {result['n_images']} (per class: {result['per_class']}, plus the most confident errors)",
        "",
        "| method | mean energy in box | pointing-game hit rate | images |", "|---|---|---|---|",
        *(
            f"| {method} | {_format_optional(summary['mean_energy_in_box'])} | "
            f"{_format_optional(summary['pointing_hit_rate'])} | {summary['n_images']} |"
            for method, summary in result["methods"].items()
        ),
        "", f"chance energy: {result['chance_energy']:.4f} (the share of the image the ground-truth box covers)", "",
        "![correct](xai_correct.jpg)", "", "![errors](xai_errors.jpg)", "",
        "Each row of an image: original with ground truth (green) and YOLO prediction (red), YOLO occlusion map, "
        "ResNet Grad-CAM.", "",
        "## Limits", "",
        "- Occlusion measures the sensitivity of the detector's confidence to hiding a patch, not causality; "
        "the patch size and the fill colour change the map.",
        "- Grad-CAM is coarse: it comes from the last convolutional stage and is upsampled, so it cannot "
        "outline an egg precisely.",
        "- Energy in the box and the pointing game are compared against the chance energy; a method near it "
        "does not look at the egg.",
        "- The images are a small, seeded sample, not the whole split.", "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- command line


def run_cli(args) -> int:
    try:
        ensure_device_available(args.device)
        classifier = load_classifier(args.baseline, args.device)
        with YoloDetector(args.weights, args.device) as detector:
            result = explain(
                detector, classifier, args.data, args.out, split=args.split, per_class=args.per_class,
                conf=args.conf, device=args.device, yolo_label=str(args.weights),
                baseline_label=str(args.baseline),
            )
    except (FileNotFoundError, ClassMismatchError, CheckpointError, GpuUnavailableError) as error:
        logger.error("%s", error)
        return 1
    logger.info("Explained %d images. Report in %s", result["n_images"], args.out)
    return 0
