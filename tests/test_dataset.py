"""Tests for parasite_eggs.dataset (spec: dataset-preparation, contract section 1).

Scenario tests carry the spec scenario name as the test name. Contract questions
resolved by the most literal reading:
* a validation error "naming the entry" is checked by the file name for image
  problems, by the category id or annotation id for unknown categories/images
  (``99`` / ``777`` in the fixture), and by the word "categor" for gaps in ids;
* a tiny archive holding one image per class must still be splittable.
"""

import csv
import hashlib
import json
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml
from PIL import Image

from parasite_eggs import dataset
from parasite_eggs.__main__ import main
from parasite_eggs.dataset import (
    DatasetValidationError,
    YoloBox,
    clip_coco_box,
    coco_box_to_yolo,
    majority_class,
    prepare_dataset,
    scaled_size,
    stratified_split,
)

CLASS_NAMES = [
    "Ascaris lumbricoides", "Capillaria philippinensis", "Enterobius vermicularis",
    "Fasciolopsis buski", "Hookworm egg", "Hymenolepis diminuta", "Hymenolepis nana",
    "Opisthorchis viverrine", "Paragonimus spp", "Taenia spp. egg", "Trichuris trichiura",
]
SPLITS = ("train", "val", "test")
MANIFEST_HEADER = ["file_name", "split", "source_width", "source_height", "width", "height",
                   "class_ids", "sha256"]
FIXTURE_IMAGE_COUNT = 220
FIXTURE_BOXES_WRITTEN = 222
FIXTURE_BOXES_CLIPPED = 2
FIXTURE_BOXES_DROPPED = 1
FIXTURE_SPLIT_COUNTS = {"train": 154, "val": 33, "test": 33}
ARCHIVE_DATA_PREFIX = "Chula-ParasiteEgg-11/Chula-ParasiteEgg-11/data/"


def read_manifest_rows(out_dir: Path) -> list[dict[str, str]]:
    with (out_dir / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_label_lines(out_dir: Path, split: str, file_name: str) -> list[str]:
    text = (out_dir / "labels" / split / f"{Path(file_name).stem}.txt").read_text(encoding="utf-8")
    return [line for line in text.splitlines() if line.strip()]


def split_of(out_dir: Path, file_name: str) -> str:
    return next(row["split"] for row in read_manifest_rows(out_dir) if row["file_name"] == file_name)


def snapshot_files(root: Path, skip: tuple[str, ...] = ()) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in sorted(root.rglob("*")) if path.is_file() and path.name not in skip}


def leftover_temp_folders(parent: Path) -> list[str]:
    return [path.name for path in parent.iterdir() if ".tmp-" in path.name]


@dataclass(frozen=True)
class PreparedRun:
    archive: Path
    out_dir: Path
    summary: dataset.PreparationSummary


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory, make_coco_zip: Callable[..., Path]) -> PreparedRun:
    root = tmp_path_factory.mktemp("prepared_once")
    archive = make_coco_zip(root / "archive", variant="ok")
    out_dir = root / "yolo"
    return PreparedRun(archive, out_dir, prepare_dataset(archive, out_dir, workers=1))


@pytest.fixture(scope="module")
def prepared_again(tmp_path_factory: pytest.TempPathFactory, prepared: PreparedRun) -> PreparedRun:
    out_dir = tmp_path_factory.mktemp("prepared_twice") / "yolo"
    return PreparedRun(prepared.archive, out_dir, prepare_dataset(prepared.archive, out_dir, workers=1))


@pytest.fixture(scope="module")
def prepared_parallel(tmp_path_factory: pytest.TempPathFactory, prepared: PreparedRun) -> PreparedRun:
    out_dir = tmp_path_factory.mktemp("prepared_parallel") / "yolo"
    return PreparedRun(prepared.archive, out_dir, prepare_dataset(prepared.archive, out_dir, workers=2))


# --------------------------------------------------------------------------- unit: boxes

@pytest.mark.parametrize(("bbox", "expected"), [
    pytest.param((10, 10, 20, 20), (10, 10, 20, 20), id="inside-unchanged"),
    pytest.param((80, 10, 40, 20), (80, 10, 20, 20), id="overhangs-right"),
    pytest.param((10, 70, 20, 20), (10, 70, 20, 10), id="overhangs-bottom"),
    pytest.param((-5, 10, 20, 20), (0, 10, 15, 20), id="overhangs-left"),
    pytest.param((10, -4, 20, 20), (10, 0, 20, 16), id="overhangs-top"),
    pytest.param((90, 70, 30, 30), (90, 70, 10, 10), id="overhangs-corner"),
    pytest.param((99, 10, 10, 10), (99, 10, 1, 10), id="exactly-one-pixel-is-kept"),
    pytest.param((99.5, 10, 10, 10), None, id="width-below-one-pixel-dropped"),
    pytest.param((10, 79.5, 10, 10), None, id="height-below-one-pixel-dropped"),
    pytest.param((150, 10, 10, 10), None, id="entirely-outside-dropped"),
    pytest.param((-30, 10, 20, 20), None, id="entirely-left-of-image-dropped"),
])
def test_clip_coco_box(bbox, expected):
    clipped = clip_coco_box(bbox, 100, 80)
    if expected is None:
        assert clipped is None
    else:
        assert clipped == pytest.approx(expected)


def test_coco_box_to_yolo_matches_the_spec_example():
    box = coco_box_to_yolo([555, 76, 177, 188], 1280, 672, 6)
    assert box.class_id == 6
    assert (box.cx, box.cy, box.w, box.h) == pytest.approx(
        ((555 + 88.5) / 1280, (76 + 94) / 672, 177 / 1280, 188 / 672))


@pytest.mark.parametrize(("bbox", "width", "height", "class_id"), [
    pytest.param([555, 76, 177, 188], 1280, 672, 6, id="spec-example"),
    pytest.param([0, 0, 100, 80], 100, 80, 0, id="whole-image"),
    pytest.param([3.5, 4.25, 10.5, 9.75], 640, 480, 10, id="fractional-box"),
    pytest.param([2900, 3800, 100, 200], 3024, 4032, 3, id="portrait-corner"),
])
def test_coco_box_to_yolo_round_trips_to_pixels_within_one_pixel(bbox, width, height, class_id):
    box = coco_box_to_yolo(bbox, width, height, class_id)
    restored = [(box.cx - box.w / 2) * width, (box.cy - box.h / 2) * height, box.w * width, box.h * height]
    assert restored == pytest.approx(bbox, abs=1.0)
    assert box.class_id == class_id
    assert all(0.0 <= value <= 1.0 for value in (box.cx, box.cy, box.w, box.h))


def test_coco_box_to_yolo_whole_image_box_is_centred_and_full_size():
    box = coco_box_to_yolo([0, 0, 100, 80], 100, 80, 0)
    assert (box.cx, box.cy, box.w, box.h) == pytest.approx((0.5, 0.5, 1.0, 1.0))


@pytest.mark.parametrize(("box", "line"), [
    pytest.param(YoloBox(6, 0.502344, 0.253472, 0.138281, 0.279762),
                 "6 0.502344 0.253472 0.138281 0.279762", id="contract-example"),
    pytest.param(YoloBox(0, 0.5, 0.5, 1.0, 1.0), "0 0.500000 0.500000 1.000000 1.000000", id="pads-to-six-decimals"),
    pytest.param(YoloBox(10, 1 / 3, 2 / 3, 0.0, 1.0), "10 0.333333 0.666667 0.000000 1.000000", id="rounds"),
])
def test_yolo_box_to_line(box, line):
    assert box.to_line() == line


def test_yolo_box_is_immutable():
    with pytest.raises(AttributeError):
        YoloBox(0, 0.5, 0.5, 0.1, 0.1).cx = 0.2  # type: ignore[misc]


@pytest.mark.parametrize(("width", "height", "max_side", "expected"), [
    pytest.param(3024, 4032, 1280, (960, 1280), id="portrait-smartphone"),
    pytest.param(4032, 3024, 1280, (1280, 960), id="landscape-smartphone"),
    pytest.param(896, 960, 1280, (896, 960), id="small-unchanged"),
    pytest.param(1280, 672, 1280, (1280, 672), id="exactly-at-cap"),
    pytest.param(2560, 1280, 1280, (1280, 640), id="wide-halved"),
    pytest.param(1281, 1000, 1280, (1280, 999), id="rounds-short-side"),
    pytest.param(100, 50, 1280, (100, 50), id="never-upscales"),
    pytest.param(3024, 4032, 640, (480, 640), id="custom-cap"),
    pytest.param(1000, 1000, 500, (500, 500), id="square"),
])
def test_scaled_size(width, height, max_side, expected):
    assert scaled_size(width, height, max_side) == expected


@pytest.mark.parametrize(("class_ids", "expected"), [
    pytest.param([1, 1, 2], 1, id="clear-majority"),
    pytest.param([2, 2, 1], 2, id="clear-majority-higher-id"),
    pytest.param([2, 2, 1, 1], 1, id="tie-goes-to-lowest-id"),
    pytest.param([5], 5, id="single"),
    pytest.param([3, 1, 3, 1, 2], 1, id="two-way-tie-with-third-class"),
    pytest.param([0, 10], 0, id="tie-of-extremes"),
])
def test_majority_class(class_ids, expected):
    assert majority_class(class_ids) == expected


def test_majority_class_of_nothing_is_an_error():
    with pytest.raises(ValueError):
        majority_class([])


# --------------------------------------------------------------------------- unit: split

def eleven_classes_of_twenty() -> tuple[list[str], list[int]]:
    names = [f"c{category:02d}_{index:02d}.jpg" for category in range(11) for index in range(20)]
    labels = [category for category in range(11) for _ in range(20)]
    return names, labels


def test_full_dataset_split():
    names, labels = eleven_classes_of_twenty()
    assignment = stratified_split(names, labels)
    assert set(assignment) == set(names)
    for category in range(11):
        counts = {split: sum(1 for name, label in zip(names, labels)
                             if label == category and assignment[name] == split) for split in SPLITS}
        assert counts == {"train": 14, "val": 3, "test": 3}, f"class {category}"
    totals = {split: sum(1 for value in assignment.values() if value == split) for split in SPLITS}
    assert totals == FIXTURE_SPLIT_COUNTS


def test_split_is_deterministic():
    names, labels = eleven_classes_of_twenty()
    assert stratified_split(names, labels, seed=42) == stratified_split(names, labels, seed=42)


def test_split_default_seed_is_42():
    names, labels = eleven_classes_of_twenty()
    assert stratified_split(names, labels) == stratified_split(names, labels, seed=42)


def test_split_changes_with_another_seed():
    names, labels = eleven_classes_of_twenty()
    assert stratified_split(names, labels, seed=1) != stratified_split(names, labels, seed=2)


def test_no_leakage_between_splits():
    names, labels = eleven_classes_of_twenty()
    assignment = stratified_split(names, labels)
    by_split = {split: {name for name, value in assignment.items() if value == split} for split in SPLITS}
    assert by_split["train"] & by_split["val"] == set()
    assert by_split["train"] & by_split["test"] == set()
    assert by_split["val"] & by_split["test"] == set()
    assert set(assignment.values()) <= set(SPLITS)


# --------------------------------------------------------------------------- prepare: scenarios

def test_single_box_image_is_converted(tmp_path, make_custom_coco_zip):
    archive = make_custom_coco_zip(tmp_path / "archive", [("egg.jpg", 1280, 672, [([555, 76, 177, 188], 6)])])
    out_dir = tmp_path / "yolo"
    prepare_dataset(archive, out_dir, workers=1)
    lines = read_label_lines(out_dir, split_of(out_dir, "egg.jpg"), "egg.jpg")
    assert len(lines) == 1
    class_id, cx, cy, w, h = lines[0].split()
    assert class_id == "6"
    cx, cy, w, h = (float(value) * size for value, size in zip((cx, cy, w, h), (1280, 672, 1280, 672)))
    assert [cx - w / 2, cy - h / 2, w, h] == pytest.approx([555, 76, 177, 188], abs=1.0)


def test_multi_box_image_keeps_every_box(prepared):
    split = split_of(prepared.out_dir, "c00_00.jpg")
    lines = read_label_lines(prepared.out_dir, split, "c00_00.jpg")
    assert [line.split()[0] for line in lines] == ["0", "0", "0"]


def test_box_overhanging_the_right_edge(prepared):
    split = split_of(prepared.out_dir, "c01_00.jpg")
    (line,) = read_label_lines(prepared.out_dir, split, "c01_00.jpg")
    _, cx, cy, w, h = (float(value) for value in line.split())
    assert (cx + w / 2) * 100 == pytest.approx(100.0, abs=1e-3)
    assert w * 100 == pytest.approx(20.0, abs=1e-3)
    assert all(0.0 <= value <= 1.0 for value in (cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2))
    manifest = json.loads((prepared.out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_clipped"] == FIXTURE_BOXES_CLIPPED


@pytest.mark.parametrize(("name", "width", "height", "max_side", "expected_size"), [
    pytest.param("phone.jpg", 3024, 4032, None, (960, 1280), id="large-smartphone-image-is-downscaled"),
    pytest.param("small.jpg", 896, 960, None, (896, 960), id="small-image-is-left-at-its-size"),
    pytest.param("wide.jpg", 1280, 672, None, (1280, 672), id="image-at-the-cap-is-left-alone"),
    pytest.param("custom.jpg", 300, 200, 150, (150, 100), id="custom-cap"),
])
def test_written_image_size_and_labels(tmp_path, make_custom_coco_zip, name, width, height, max_side,
                                       expected_size):
    bbox = [0.1 * width, 0.2 * height, 0.3 * width, 0.4 * height]
    archive = make_custom_coco_zip(tmp_path / "archive", [(name, width, height, [(bbox, 4)])])
    out_dir = tmp_path / "yolo"
    options = {} if max_side is None else {"max_side": max_side}
    prepare_dataset(archive, out_dir, workers=1, **options)

    split = split_of(out_dir, name)
    with Image.open(out_dir / "images" / split / name) as written:
        assert written.size == expected_size
        assert written.mode == "RGB"
    (line,) = read_label_lines(out_dir, split, name)
    class_id, *values = line.split()
    assert class_id == "4"
    assert [float(value) for value in values] == pytest.approx([0.25, 0.4, 0.3, 0.4], abs=1e-5)
    (row,) = read_manifest_rows(out_dir)
    assert (int(row["source_width"]), int(row["source_height"])) == (width, height)
    assert (int(row["width"]), int(row["height"])) == expected_size


def test_full_dataset_split_through_prepare(prepared):
    assert prepared.summary.split_counts == FIXTURE_SPLIT_COUNTS
    per_class: dict[tuple[str, str], int] = {}
    for row in read_manifest_rows(prepared.out_dir):
        key = (row["split"], row["file_name"][:3])
        per_class[key] = per_class.get(key, 0) + 1
    for category in range(11):
        assert [per_class[(split, f"c{category:02d}")] for split in SPLITS] == [14, 3, 3]


def test_split_is_deterministic_through_prepare(prepared, prepared_again):
    first = {row["file_name"]: row["split"] for row in read_manifest_rows(prepared.out_dir)}
    second = {row["file_name"]: row["split"] for row in read_manifest_rows(prepared_again.out_dir)}
    assert first == second
    assert len(first) == FIXTURE_IMAGE_COUNT


def test_no_leakage_between_splits_through_prepare(prepared):
    names = {split: {path.name for path in (prepared.out_dir / "images" / split).iterdir()} for split in SPLITS}
    assert names["train"] & names["val"] == set()
    assert names["train"] & names["test"] == set()
    assert names["val"] & names["test"] == set()
    assert sum(len(value) for value in names.values()) == FIXTURE_IMAGE_COUNT


def test_descriptor_is_usable_for_training(prepared):
    descriptor = yaml.safe_load((prepared.out_dir / "dataset.yaml").read_text(encoding="utf-8"))
    assert descriptor["nc"] == 11
    assert descriptor["names"] == CLASS_NAMES
    root = Path(descriptor["path"])
    assert root.is_absolute()
    assert root.resolve() == prepared.out_dir.resolve()
    assert (descriptor["train"], descriptor["val"], descriptor["test"]) == (
        "images/train", "images/val", "images/test")
    for split in SPLITS:
        assert (root / descriptor[split]).is_dir()


@pytest.mark.parametrize(("variant", "entry_pattern"), [
    pytest.param("traversal", r"\.\./evil\.jpg", id="path-traversal-in-a-file-name"),
    pytest.param("backslash_name", r"sub\\+evil\.jpg", id="backslash-in-a-file-name"),
    pytest.param("empty_name", r"empty image file name: ''", id="empty-file-name"),
    pytest.param("missing_image", r"c05_03\.jpg", id="missing-image"),
    pytest.param("unknown_category", "99", id="unknown-category"),
    pytest.param("unknown_image", "777", id="unknown-image-id"),
    pytest.param("gap_categories", "(?i)categor", id="non-contiguous-category-ids"),
    pytest.param("no_labels", "labels.json", id="no-labels-file"),
    pytest.param("two_labels", "labels.json", id="two-labels-files"),
])
def test_invalid_archive_is_rejected_before_anything_is_written(tmp_path, make_coco_zip, variant, entry_pattern):
    archive = make_coco_zip(tmp_path / "archive", variant=variant)
    out_dir = tmp_path / "out"
    with pytest.raises(DatasetValidationError, match=entry_pattern):
        prepare_dataset(archive, out_dir, workers=1)
    assert not out_dir.exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["archive"]
    assert not (tmp_path / "evil.jpg").exists()


def test_dataset_validation_error_is_a_value_error():
    assert issubclass(DatasetValidationError, ValueError)


def test_missing_archive_names_the_path(tmp_path):
    missing = tmp_path / "nope.zip"
    with pytest.raises(FileNotFoundError, match="nope.zip"):
        prepare_dataset(missing, tmp_path / "out", workers=1)
    assert not (tmp_path / "out").exists()


def test_archive_untouched_after_preparation(tmp_path, coco_zip):
    before = coco_zip.stat()
    content_before = coco_zip.read_bytes()
    prepare_dataset(coco_zip, tmp_path / "yolo", workers=1)
    after = coco_zip.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert coco_zip.read_bytes() == content_before


# --------------------------------------------------------------------------- prepare: output

def test_output_layout_has_an_image_and_a_label_per_manifest_row(prepared):
    rows = read_manifest_rows(prepared.out_dir)
    assert len(rows) == FIXTURE_IMAGE_COUNT
    for row in rows:
        assert row["split"] in SPLITS
        assert (prepared.out_dir / "images" / row["split"] / row["file_name"]).is_file()
        assert (prepared.out_dir / "labels" / row["split"] / f"{Path(row['file_name']).stem}.txt").is_file()
    for split in SPLITS:
        assert len(list((prepared.out_dir / "labels" / split).glob("*.txt"))) == FIXTURE_SPLIT_COUNTS[split]
    assert (prepared.out_dir / "dataset.yaml").is_file()
    assert (prepared.out_dir / "manifest.json").is_file()


@pytest.mark.parametrize(("file_name", "expected_lines"), [
    ("c00_00.jpg", 3),
    ("c01_00.jpg", 1),
    ("c02_00.jpg", 1),
    ("c04_07.jpg", 1),
])
def test_label_line_count_per_image(prepared, file_name, expected_lines):
    split = split_of(prepared.out_dir, file_name)
    assert len(read_label_lines(prepared.out_dir, split, file_name)) == expected_lines


def test_total_label_lines_equal_boxes_written(prepared):
    total = sum(len(read_label_lines(prepared.out_dir, row["split"], row["file_name"]))
                for row in read_manifest_rows(prepared.out_dir))
    assert total == FIXTURE_BOXES_WRITTEN == prepared.summary.n_boxes


def test_every_label_line_is_a_valid_normalised_box(prepared):
    for row in read_manifest_rows(prepared.out_dir):
        for line in read_label_lines(prepared.out_dir, row["split"], row["file_name"]):
            fields = line.split()
            assert len(fields) == 5, line
            assert 0 <= int(fields[0]) <= 10
            values = [float(value) for value in fields[1:]]
            assert all(0.0 <= value <= 1.0 for value in values), line
            cx, cy, w, h = values
            assert w > 0 and h > 0
            assert cx - w / 2 >= -1e-6 and cx + w / 2 <= 1 + 1e-6
            assert cy - h / 2 >= -1e-6 and cy + h / 2 <= 1 + 1e-6


def test_manifest_json_totals(prepared):
    manifest = json.loads((prepared.out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_images"] == FIXTURE_IMAGE_COUNT
    assert manifest["n_boxes"] == FIXTURE_BOXES_WRITTEN
    assert manifest["n_clipped"] == FIXTURE_BOXES_CLIPPED
    assert manifest["n_dropped"] == FIXTURE_BOXES_DROPPED
    assert manifest["seed"] == 42
    assert manifest["max_side"] == 1280
    assert manifest["ratios"] == {"train": 0.7, "val": 0.15, "test": 0.15}
    assert manifest["split_counts"] == FIXTURE_SPLIT_COUNTS
    assert manifest["class_names"] == CLASS_NAMES
    assert manifest["source_archive"] == prepared.archive.name


def test_returned_summary_matches_the_manifest(prepared):
    summary = prepared.summary
    assert summary.out_dir == prepared.out_dir
    assert summary.n_images == FIXTURE_IMAGE_COUNT
    assert summary.n_boxes == FIXTURE_BOXES_WRITTEN
    assert summary.n_clipped == FIXTURE_BOXES_CLIPPED
    assert summary.n_dropped == FIXTURE_BOXES_DROPPED
    assert summary.split_counts == FIXTURE_SPLIT_COUNTS


def test_manifest_csv_header_and_values(prepared):
    with (prepared.out_dir / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        assert next(csv.reader(handle)) == MANIFEST_HEADER
    rows = {row["file_name"]: row for row in read_manifest_rows(prepared.out_dir)}
    assert rows["c00_00.jpg"]["class_ids"] == "0 0 0"
    assert rows["c02_00.jpg"]["class_ids"] == "2"
    assert rows["c06_05.jpg"]["class_ids"] == "6"
    assert (rows["c01_00.jpg"]["source_width"], rows["c01_00.jpg"]["source_height"]) == ("100", "80")


def test_manifest_sha256_is_the_hash_of_the_source_bytes(prepared):
    with zipfile.ZipFile(prepared.archive) as archive:
        for row in read_manifest_rows(prepared.out_dir):
            source = archive.read(ARCHIVE_DATA_PREFIX + row["file_name"])
            assert row["sha256"] == hashlib.sha256(source).hexdigest(), row["file_name"]


def test_byte_identical_source_images_share_a_hash(prepared):
    rows = {row["file_name"]: row for row in read_manifest_rows(prepared.out_dir)}
    assert rows["c03_00.jpg"]["sha256"] == rows["c03_01.jpg"]["sha256"]
    assert len({row["sha256"] for row in rows.values()}) == FIXTURE_IMAGE_COUNT - 1


def test_small_images_are_not_upscaled(prepared):
    for row in read_manifest_rows(prepared.out_dir):
        source = (int(row["source_width"]), int(row["source_height"]))
        assert (int(row["width"]), int(row["height"])) == source
        with Image.open(prepared.out_dir / "images" / row["split"] / row["file_name"]) as written:
            assert written.size == source
            assert written.format == "JPEG"


def test_no_temporary_folder_is_left_behind(prepared):
    assert leftover_temp_folders(prepared.out_dir.parent) == []


def test_one_and_two_workers_give_identical_outputs(prepared, prepared_parallel):
    skip = ("dataset.yaml",)  # holds the absolute output path, which differs by design
    assert snapshot_files(prepared_parallel.out_dir, skip) == snapshot_files(prepared.out_dir, skip)
    assert prepared_parallel.summary.split_counts == prepared.summary.split_counts


def test_same_seed_gives_identical_outputs(prepared, prepared_again):
    skip = ("dataset.yaml",)
    assert snapshot_files(prepared_again.out_dir, skip) == snapshot_files(prepared.out_dir, skip)


def test_image_with_all_boxes_dropped_still_gets_an_empty_label_file(tmp_path, make_custom_coco_zip):
    archive = make_custom_coco_zip(tmp_path / "archive", [("tiny.jpg", 100, 80, [([99.5, 10, 10, 10], 2)])])
    out_dir = tmp_path / "yolo"
    summary = prepare_dataset(archive, out_dir, workers=1)
    split = split_of(out_dir, "tiny.jpg")
    assert read_label_lines(out_dir, split, "tiny.jpg") == []
    assert (out_dir / "labels" / split / "tiny.txt").is_file()
    assert (summary.n_boxes, summary.n_dropped, summary.n_clipped) == (0, 1, 1)


# --------------------------------------------------------------------------- prepare: output folder policy

def test_non_empty_output_folder_is_refused_and_left_alone(tmp_path, coco_zip):
    out_dir = tmp_path / "yolo"
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("precious")
    with pytest.raises(FileExistsError, match="yolo"):
        prepare_dataset(coco_zip, out_dir, workers=1)
    assert (out_dir / "keep.txt").read_text() == "precious"
    assert leftover_temp_folders(tmp_path) == []


def test_empty_existing_output_folder_is_accepted(tmp_path, coco_zip):
    out_dir = tmp_path / "yolo"
    out_dir.mkdir()
    prepare_dataset(coco_zip, out_dir, workers=1)
    assert (out_dir / "dataset.yaml").is_file()


def test_overwrite_replaces_an_existing_output_folder(tmp_path, coco_zip):
    out_dir = tmp_path / "yolo"
    out_dir.mkdir()
    (out_dir / "stale.txt").write_text("old")
    summary = prepare_dataset(coco_zip, out_dir, workers=1, overwrite=True)
    assert not (out_dir / "stale.txt").exists()
    assert (out_dir / "dataset.yaml").is_file()
    assert summary.n_images == FIXTURE_IMAGE_COUNT
    assert leftover_temp_folders(tmp_path) == []


def test_failed_overwrite_keeps_the_old_folder(tmp_path, make_coco_zip):
    out_dir = tmp_path / "yolo"
    out_dir.mkdir()
    (out_dir / "stale.txt").write_text("old")
    broken = make_coco_zip(tmp_path / "archive", variant="missing_image")
    with pytest.raises(DatasetValidationError):
        prepare_dataset(broken, out_dir, workers=1, overwrite=True)
    assert (out_dir / "stale.txt").read_text() == "old"


# --------------------------------------------------------------------------- CLI

def test_cli_prepare_returns_zero_and_writes_the_dataset(tmp_path, coco_zip):
    out_dir = tmp_path / "yolo"
    exit_code = main(["prepare", "--archive", str(coco_zip), "--out", str(out_dir), "--workers", "1"])
    assert exit_code == 0
    assert (out_dir / "dataset.yaml").is_file()
    assert len(read_manifest_rows(out_dir)) == FIXTURE_IMAGE_COUNT


def test_cli_prepare_propagates_validation_errors(tmp_path, make_coco_zip):
    archive = make_coco_zip(tmp_path / "archive", variant="traversal")
    with pytest.raises(DatasetValidationError):
        main(["prepare", "--archive", str(archive), "--out", str(tmp_path / "yolo"), "--workers", "1"])


def test_constants_match_the_contract():
    assert dataset.DEFAULT_MAX_SIDE == 1280
    assert dataset.DEFAULT_RATIOS == (0.70, 0.15, 0.15)
    assert dataset.DEFAULT_SEED == 42
    assert dataset.SPLITS == SPLITS


def test_box_fully_inside_image_with_fractional_coordinates_is_not_counted_as_clipped(
    tmp_path, make_custom_coco_zip
):
    # Regression: (x + w) - x != w in floating point made in-bounds boxes count as clipped
    # (the real archive reported 1,928 clipped boxes although only 101 overhang the edge).
    inside = [10.1, 20.2, 30.3, 40.4]
    overhanging = [80.5, 10.0, 30.0, 20.0]
    archive = make_custom_coco_zip(
        tmp_path / "archive",
        [("inside.jpg", 120, 100, [(inside, 0)]), ("edge.jpg", 100, 100, [(overhanging, 1)])],
    )

    summary = dataset.prepare_dataset(archive, tmp_path / "out", workers=1)

    assert summary.n_clipped == 1
    assert summary.n_dropped == 0
