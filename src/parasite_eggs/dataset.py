"""Convert the Chula-ParasiteEgg-11 COCO archive into a YOLO train/val/test dataset.

The archive is only read. Everything is validated before anything is written, the
dataset is built in a temporary sibling folder and renamed into place at the end.
"""

import argparse
import csv
import hashlib
import io
import json
import logging
import math
import os
import random
import secrets
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

logger = logging.getLogger("parasite_eggs.dataset")

DEFAULT_MAX_SIDE = 1280
DEFAULT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)
DEFAULT_SEED = 42
SPLITS: tuple[str, ...] = ("train", "val", "test")

LABELS_FILE_NAME = "labels.json"
DATA_DIR_NAME = "data"
MAX_LABELS_BYTES = 256 * 1024 * 1024
JPEG_QUALITY = 95
MAX_WORKERS = 16
PROGRESS_INTERVAL = 500
POOL_CHUNK_SIZE = 4
NO_ANNOTATION_CLASS = -1
FORBIDDEN_NAME_CHARACTERS = ("/", "\\", ":", "\0")
RENAME_ATTEMPTS = 5
RENAME_RETRY_SECONDS = 0.2
RATIO_TOLERANCE = 1e-6
QUOTA_PRECISION = 9
MANIFEST_COLUMNS = ("file_name", "split", "source_width", "source_height", "width", "height",
                    "class_ids", "sha256")

Bbox = tuple[float, float, float, float]


class DatasetValidationError(ValueError):
    """The archive or its labels are unusable; the message names the offending entry."""


# --------------------------------------------------------------------------- boxes

@dataclass(frozen=True)
class YoloBox:
    class_id: int
    cx: float
    cy: float
    w: float
    h: float

    def to_line(self) -> str:
        return f"{self.class_id} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"


def clip_coco_box(bbox: Sequence[float], width: int, height: int) -> Bbox | None:
    """Clip a COCO [x, y, w, h] box to the image; None when under 1 px wide or high."""
    x, y, w, h = bbox
    left, top = max(x, 0.0), max(y, 0.0)
    right, bottom = min(x + w, float(width)), min(y + h, float(height))
    clipped_w, clipped_h = right - left, bottom - top
    if clipped_w < 1 or clipped_h < 1:
        return None
    return (left, top, clipped_w, clipped_h)


def _crosses_image_edge(bbox: Sequence[float], width: int, height: int) -> bool:
    # Compared on the raw coordinates: comparing against the clipped tuple misfires on float rounding.
    x, y, w, h = bbox
    return x < 0 or y < 0 or x + w > width or y + h > height


def coco_box_to_yolo(bbox: Sequence[float], width: int, height: int, class_id: int) -> YoloBox:
    x, y, w, h = bbox
    return YoloBox(class_id, (x + w / 2) / width, (y + h / 2) / height, w / width, h / height)


def scaled_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Keep the aspect ratio, cap the long side at max_side, never upscale."""
    long_side = max(width, height)
    if long_side <= max_side:
        return (width, height)
    return (max(1, round(width * max_side / long_side)), max(1, round(height * max_side / long_side)))


def majority_class(class_ids: Sequence[int]) -> int:
    if not class_ids:
        raise ValueError("majority_class needs at least one class id")
    counts = Counter(class_ids)
    top = max(counts.values())
    return min(class_id for class_id, count in counts.items() if count == top)


# --------------------------------------------------------------------------- split

def _validate_ratios(ratios: Sequence[float]) -> None:
    if len(ratios) != len(SPLITS) or any(ratio < 0 for ratio in ratios):
        raise ValueError(f"ratios must be {len(SPLITS)} non-negative numbers, got {tuple(ratios)}")
    if abs(sum(ratios) - 1.0) > RATIO_TOLERANCE:
        raise ValueError(f"ratios must sum to 1, got {tuple(ratios)}")


def _allocate(total: int, ratios: Sequence[float]) -> list[int]:
    """Largest-remainder allocation of `total` items over the splits (ties favour train)."""
    quotas = [round(total * ratio, QUOTA_PRECISION) for ratio in ratios]
    counts = [math.floor(quota) for quota in quotas]
    by_remainder = sorted(range(len(quotas)), key=lambda index: (-(quotas[index] - counts[index]), index))
    for index in by_remainder[: total - sum(counts)]:
        counts[index] += 1
    return counts


def stratified_split(image_names: Sequence[str], labels: Sequence[int],
                     ratios: tuple[float, float, float] = DEFAULT_RATIOS,
                     seed: int = DEFAULT_SEED) -> dict[str, str]:
    """Deterministic per-class split; works for classes with only a handful of images."""
    _validate_ratios(ratios)
    if len(image_names) != len(labels):
        raise ValueError("image_names and labels must have the same length")
    if len(set(image_names)) != len(image_names):
        raise ValueError("image_names must be unique")
    names_by_label: dict[int, list[str]] = defaultdict(list)
    for name, label in zip(image_names, labels):
        names_by_label[label].append(name)
    assignment: dict[str, str] = {}
    for label in sorted(names_by_label):
        members = sorted(names_by_label[label])
        random.Random(f"{seed}:{label}").shuffle(members)
        start = 0
        for split, count in zip(SPLITS, _allocate(len(members), ratios)):
            for name in members[start:start + count]:
                assignment[name] = split
            start += count
    return {name: assignment[name] for name in image_names}


# --------------------------------------------------------------------------- reading and validating the archive

@dataclass(frozen=True)
class _SourceImage:
    file_name: str
    width: int
    height: int
    boxes: tuple[tuple[Bbox, int], ...]  # (COCO bbox, class id)


@dataclass(frozen=True)
class _Coco:
    class_names: tuple[str, ...]
    images: tuple[_SourceImage, ...]
    data_prefix: str  # zip entry prefix of the image folder, ends with "/"


def _typed_field(entry: object, key: str, expected: type, what: str):
    if not isinstance(entry, dict) or key not in entry:
        raise DatasetValidationError(f"{what} has no '{key}': {entry!r}")
    value = entry[key]
    if not isinstance(value, expected) or isinstance(value, bool):
        raise DatasetValidationError(f"{what} has an invalid '{key}': {value!r}")
    return value


def _list_field(raw: object, key: str) -> list:
    if not isinstance(raw, dict) or not isinstance(raw.get(key), list):
        raise DatasetValidationError(f"{LABELS_FILE_NAME} has no '{key}' list")
    return raw[key]


def _find_labels_entry(archive: zipfile.ZipFile, archive_path: Path) -> zipfile.ZipInfo:
    matches = [info for info in archive.infolist()
               if not info.is_dir() and info.filename.rsplit("/", 1)[-1] == LABELS_FILE_NAME]
    if len(matches) != 1:
        raise DatasetValidationError(
            f"{archive_path} must contain exactly one {LABELS_FILE_NAME}, found {len(matches)}")
    if matches[0].file_size > MAX_LABELS_BYTES:
        raise DatasetValidationError(f"{matches[0].filename} is larger than {MAX_LABELS_BYTES} bytes")
    return matches[0]


def _parse_class_names(categories: list) -> tuple[str, ...]:
    names_by_id: dict[int, str] = {}
    for category in categories:
        category_id = _typed_field(category, "id", int, "category")
        names_by_id[category_id] = _typed_field(category, "name", str, f"category {category_id}")
    ids = sorted(names_by_id)
    if len(names_by_id) != len(categories) or ids != list(range(len(ids))):
        raise DatasetValidationError(
            f"category ids must be unique and contiguous from 0, got {sorted(c.get('id') for c in categories)}")
    return tuple(names_by_id[category_id] for category_id in ids)


def _validate_file_name(file_name: str) -> None:
    if not file_name or ".." in file_name or any(char in file_name for char in FORBIDDEN_NAME_CHARACTERS):
        raise DatasetValidationError(f"unsafe or empty image file name: {file_name!r}")


def _parse_bbox(annotation: object, annotation_id: int) -> Bbox:
    bbox = _typed_field(annotation, "bbox", list, f"annotation {annotation_id}")
    valid = len(bbox) == 4 and all(
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        for value in bbox)
    if not valid:
        raise DatasetValidationError(f"annotation {annotation_id} has an invalid bbox: {bbox!r}")
    return (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))


def _parse_images(raw_images: list) -> dict[int, tuple[str, int, int]]:
    images: dict[int, tuple[str, int, int]] = {}
    seen_names: set[str] = set()
    seen_stems: set[str] = set()
    for raw in raw_images:
        image_id = _typed_field(raw, "id", int, "image")
        file_name = _typed_field(raw, "file_name", str, f"image {image_id}")
        _validate_file_name(file_name)
        width = _typed_field(raw, "width", int, f"image {file_name}")
        height = _typed_field(raw, "height", int, f"image {file_name}")
        if width < 1 or height < 1:
            raise DatasetValidationError(f"image {file_name} has a non-positive size {width}x{height}")
        stem = Path(file_name).stem
        if image_id in images or file_name in seen_names or stem in seen_stems:
            raise DatasetValidationError(f"duplicate image id or file name: {image_id} / {file_name}")
        seen_names.add(file_name)
        seen_stems.add(stem)
        images[image_id] = (file_name, width, height)
    return images


def _parse_coco(raw: object, labels_entry: str) -> _Coco:
    class_names = _parse_class_names(_list_field(raw, "categories"))
    images = _parse_images(_list_field(raw, "images"))
    boxes_by_image: dict[int, list[tuple[Bbox, int]]] = defaultdict(list)
    for annotation in _list_field(raw, "annotations"):
        annotation_id = _typed_field(annotation, "id", int, "annotation")
        image_id = _typed_field(annotation, "image_id", int, f"annotation {annotation_id}")
        category_id = _typed_field(annotation, "category_id", int, f"annotation {annotation_id}")
        if image_id not in images:
            raise DatasetValidationError(f"annotation {annotation_id} references unknown image id {image_id}")
        if not 0 <= category_id < len(class_names):
            raise DatasetValidationError(
                f"annotation {annotation_id} references unknown category id {category_id}")
        boxes_by_image[image_id].append((_parse_bbox(annotation, annotation_id), category_id))
    source_images = tuple(
        _SourceImage(file_name, width, height, tuple(boxes_by_image[image_id]))
        for image_id, (file_name, width, height) in images.items())
    folder = labels_entry.rsplit("/", 1)[0] + "/" if "/" in labels_entry else ""
    return _Coco(class_names, source_images, f"{folder}{DATA_DIR_NAME}/")


def _check_images_present(archive: zipfile.ZipFile, coco: _Coco) -> None:
    present = set(archive.namelist())
    missing = [image.file_name for image in coco.images if coco.data_prefix + image.file_name not in present]
    if missing:
        raise DatasetValidationError(
            f"{len(missing)} image(s) listed in {LABELS_FILE_NAME} are missing from the archive, "
            f"first: {missing[0]}")


def _check_image_sizes(archive: zipfile.ZipFile, coco: _Coco) -> None:
    """Read only the image headers: the declared size must match, or the boxes would be wrong."""
    for image in coco.images:
        try:
            with archive.open(coco.data_prefix + image.file_name) as stream, Image.open(stream) as opened:
                actual = opened.size
        except (OSError, SyntaxError, UnidentifiedImageError) as error:
            raise DatasetValidationError(f"cannot read image {image.file_name}: {error}") from error
        if actual != (image.width, image.height):
            raise DatasetValidationError(
                f"image {image.file_name} is {actual[0]}x{actual[1]} but {LABELS_FILE_NAME} declares "
                f"{image.width}x{image.height}")


def _read_coco(archive_path: Path) -> _Coco:
    try:
        with zipfile.ZipFile(archive_path) as archive:
            labels = _find_labels_entry(archive, archive_path)
            try:
                raw = json.loads(archive.read(labels))
            except ValueError as error:
                raise DatasetValidationError(f"{labels.filename} is not valid JSON: {error}") from error
            coco = _parse_coco(raw, labels.filename)
            _check_images_present(archive, coco)
            _check_image_sizes(archive, coco)
            return coco
    except zipfile.BadZipFile as error:
        raise DatasetValidationError(f"{archive_path} is not a valid zip archive") from error


# --------------------------------------------------------------------------- planning

@dataclass(frozen=True)
class _ImagePlan:
    file_name: str
    entry: str
    split: str
    source_size: tuple[int, int]
    target_size: tuple[int, int]
    label_lines: tuple[str, ...]
    class_ids: tuple[int, ...]


@dataclass(frozen=True)
class _ConvertedBoxes:
    lines: tuple[str, ...]
    class_ids: tuple[int, ...]
    n_clipped: int
    n_dropped: int


def _convert_boxes(image: _SourceImage) -> _ConvertedBoxes:
    lines: list[str] = []
    class_ids: list[int] = []
    n_clipped = n_dropped = 0
    for bbox, class_id in image.boxes:
        clipped = clip_coco_box(bbox, image.width, image.height)
        if _crosses_image_edge(bbox, image.width, image.height):
            n_clipped += 1
        if clipped is None:
            n_dropped += 1
            continue
        lines.append(coco_box_to_yolo(clipped, image.width, image.height, class_id).to_line())
        class_ids.append(class_id)
    return _ConvertedBoxes(tuple(lines), tuple(class_ids), n_clipped, n_dropped)


def _split_label(image: _SourceImage) -> int:
    if not image.boxes:
        return NO_ANNOTATION_CLASS
    return majority_class([class_id for _, class_id in image.boxes])


@dataclass(frozen=True)
class _Plan:
    images: tuple[_ImagePlan, ...]
    n_clipped: int
    n_dropped: int


def _plan_conversion(coco: _Coco, max_side: int, ratios: tuple[float, float, float], seed: int) -> _Plan:
    assignment = stratified_split([image.file_name for image in coco.images],
                                  [_split_label(image) for image in coco.images], ratios, seed)
    plans: list[_ImagePlan] = []
    n_clipped = n_dropped = 0
    for image in coco.images:
        converted = _convert_boxes(image)
        n_clipped += converted.n_clipped
        n_dropped += converted.n_dropped
        plans.append(_ImagePlan(
            file_name=image.file_name, entry=coco.data_prefix + image.file_name,
            split=assignment[image.file_name], source_size=(image.width, image.height),
            target_size=scaled_size(image.width, image.height, max_side),
            label_lines=converted.lines, class_ids=converted.class_ids))
    return _Plan(tuple(plans), n_clipped, n_dropped)


# --------------------------------------------------------------------------- converting images

def _convert_image(archive: zipfile.ZipFile, build_dir: Path, plan: _ImagePlan) -> str:
    """Write one resized image and its label file; return the sha256 of the source bytes."""
    data = archive.read(plan.entry)
    try:
        with Image.open(io.BytesIO(data)) as opened:
            if opened.format == "JPEG" and plan.target_size != plan.source_size:
                opened.draft("RGB", plan.target_size)  # decode at 1/2, 1/4 or 1/8, never below the target
            rgb = opened.convert("RGB")
    except (OSError, SyntaxError) as error:
        raise DatasetValidationError(f"cannot decode image {plan.file_name}: {error}") from error
    if rgb.size != plan.target_size:
        rgb = rgb.resize(plan.target_size, Image.Resampling.LANCZOS)
    rgb.save(build_dir / "images" / plan.split / plan.file_name, format="JPEG", quality=JPEG_QUALITY)
    label_text = "".join(f"{line}\n" for line in plan.label_lines)
    label_path = build_dir / "labels" / plan.split / f"{Path(plan.file_name).stem}.txt"
    label_path.write_text(label_text, encoding="utf-8", newline="\n")
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class _WorkerContext:
    archive: zipfile.ZipFile
    build_dir: Path


_worker_context: _WorkerContext | None = None


def _init_worker(archive_path: str, build_dir: str) -> None:
    global _worker_context
    _worker_context = _WorkerContext(zipfile.ZipFile(archive_path), Path(build_dir))


def _convert_in_worker(plan: _ImagePlan) -> str:
    if _worker_context is None:
        raise RuntimeError("worker used before _init_worker")
    return _convert_image(_worker_context.archive, _worker_context.build_dir, plan)


def _collect_with_progress(digests: Iterable[str], total: int) -> list[str]:
    collected: list[str] = []
    started = time.monotonic()
    for digest in digests:
        collected.append(digest)
        if len(collected) % PROGRESS_INTERVAL == 0:
            elapsed = time.monotonic() - started
            logger.info("converted %d/%d images (%.1f images/s)", len(collected), total,
                        len(collected) / elapsed if elapsed else 0.0)
    return collected


def _convert_all(archive_path: Path, build_dir: Path, plans: Sequence[_ImagePlan], workers: int) -> list[str]:
    if workers == 1:
        with zipfile.ZipFile(archive_path) as archive:
            return _collect_with_progress(
                (_convert_image(archive, build_dir, plan) for plan in plans), len(plans))
    executor = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                   initargs=(str(archive_path), str(build_dir)))
    try:
        return _collect_with_progress(
            executor.map(_convert_in_worker, plans, chunksize=POOL_CHUNK_SIZE), len(plans))
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


# --------------------------------------------------------------------------- writing metadata

def _write_descriptor(build_dir: Path, out_dir: Path, class_names: Sequence[str]) -> None:
    # JSON scalars and lists are valid YAML, so the project needs no YAML writer.
    lines = [
        f"path: {json.dumps(out_dir.resolve().as_posix(), ensure_ascii=False)}",
        *(f"{split}: images/{split}" for split in SPLITS),
        f"nc: {len(class_names)}",
        f"names: {json.dumps(list(class_names), ensure_ascii=False)}",
    ]
    (build_dir / "dataset.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _write_manifest_csv(build_dir: Path, plans: Sequence[_ImagePlan], digests: Sequence[str]) -> None:
    with (build_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(MANIFEST_COLUMNS)
        for plan, digest in zip(plans, digests):
            writer.writerow([plan.file_name, plan.split, *plan.source_size, *plan.target_size,
                             " ".join(str(class_id) for class_id in plan.class_ids), digest])


# --------------------------------------------------------------------------- output folder handling

def _rename_with_retry(source: Path, target: Path) -> None:
    """Windows may briefly lock a fresh folder (antivirus, indexer); retry before giving up."""
    for attempt in range(1, RENAME_ATTEMPTS + 1):
        try:
            source.rename(target)
            return
        except PermissionError:
            if attempt == RENAME_ATTEMPTS:
                raise
            time.sleep(RENAME_RETRY_SECONDS * attempt)


def _discard(folder: Path) -> None:
    try:
        shutil.rmtree(folder)
    except FileNotFoundError:
        return
    except OSError as error:
        logger.warning("could not remove temporary folder %s: %s", folder, error)


def _refuse_existing_output(out_dir: Path, overwrite: bool) -> None:
    if not out_dir.exists() or overwrite:
        return
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} already exists and is not empty; use --overwrite to replace it")


def _install(build_dir: Path, out_dir: Path) -> None:
    """Move the finished build into place; the old folder is removed only afterwards."""
    backup: Path | None = None
    if out_dir.exists():
        backup = out_dir.with_name(f"{out_dir.name}.old-{secrets.token_hex(4)}")
        _rename_with_retry(out_dir, backup)
    try:
        _rename_with_retry(build_dir, out_dir)
    except BaseException:
        if backup is not None:
            _rename_with_retry(backup, out_dir)
        raise
    if backup is not None:
        _discard(backup)


def _make_build_dir(out_dir: Path) -> Path:
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    build_dir = out_dir.with_name(f"{out_dir.name}.tmp-{secrets.token_hex(4)}")
    for split in SPLITS:
        (build_dir / "images" / split).mkdir(parents=True)
        (build_dir / "labels" / split).mkdir(parents=True)
    return build_dir


# --------------------------------------------------------------------------- public entry points

@dataclass(frozen=True)
class PreparationSummary:
    out_dir: Path
    n_images: int
    n_boxes: int
    n_clipped: int
    n_dropped: int
    split_counts: dict[str, int]


def _resolve_workers(workers: int | None, n_images: int) -> int:
    if workers is None:
        workers = min(os.cpu_count() or 1, MAX_WORKERS)
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    return max(1, min(workers, n_images))


def _build(archive: Path, out_dir: Path, build_dir: Path, coco: _Coco, plan: _Plan, workers: int,
           max_side: int, ratios: tuple[float, float, float], seed: int) -> PreparationSummary:
    digests = _convert_all(archive, build_dir, plan.images, workers)
    split_counts = {split: sum(1 for image in plan.images if image.split == split) for split in SPLITS}
    n_boxes = sum(len(image.label_lines) for image in plan.images)
    summary = PreparationSummary(out_dir, len(plan.images), n_boxes, plan.n_clipped, plan.n_dropped,
                                 split_counts)
    _write_descriptor(build_dir, out_dir, coco.class_names)
    _write_manifest_csv(build_dir, plan.images, digests)
    manifest = {
        "n_images": summary.n_images, "n_boxes": n_boxes, "n_clipped": plan.n_clipped,
        "n_dropped": plan.n_dropped, "seed": seed, "max_side": max_side,
        "ratios": dict(zip(SPLITS, ratios)), "split_counts": split_counts,
        "class_names": list(coco.class_names), "source_archive": archive.name,
    }
    (build_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
                                             newline="\n")
    return summary


def prepare_dataset(archive: Path, out_dir: Path, *, max_side: int = DEFAULT_MAX_SIDE,
                    ratios: tuple[float, float, float] = DEFAULT_RATIOS, seed: int = DEFAULT_SEED,
                    workers: int | None = None, overwrite: bool = False) -> PreparationSummary:
    if not archive.is_file():
        raise FileNotFoundError(f"archive not found: {archive}")
    if max_side < 1:
        raise ValueError(f"max_side must be at least 1, got {max_side}")
    _validate_ratios(ratios)
    _refuse_existing_output(out_dir, overwrite)
    coco = _read_coco(archive)
    plan = _plan_conversion(coco, max_side, ratios, seed)
    worker_count = _resolve_workers(workers, len(plan.images))

    build_dir = _make_build_dir(out_dir)
    try:
        summary = _build(archive, out_dir, build_dir, coco, plan, worker_count, max_side, ratios, seed)
        _install(build_dir, out_dir)
    except BaseException:
        _discard(build_dir)
        raise
    return summary


def run_cli(args: argparse.Namespace) -> int:
    summary = prepare_dataset(args.archive, args.out, max_side=args.max_side, seed=args.seed,
                              workers=args.workers, overwrite=args.overwrite)
    logger.info("prepared %d images (%d boxes, %d clipped, %d dropped) in %s; splits %s",
                summary.n_images, summary.n_boxes, summary.n_clipped, summary.n_dropped,
                summary.out_dir, summary.split_counts)
    return 0
