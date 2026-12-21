"""Tests for parasite_eggs.analysis (spec: data-analysis, contract section 2).

The prepared dataset is written by the fixtures below straight from contract
section 1, so these tests do not depend on dataset.py.

Contract questions resolved by the most literal reading:
* ``split_class_counts`` is compared on its non-zero entries (the contract does
  not say whether zero entries are listed);
* ``boxes_per_class`` and ``images_per_class`` must list all 11 classes.
"""

import csv
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from parasite_eggs.__main__ import main
from parasite_eggs.analysis import CHART_FILES, SMALL_OBJECT_PX, analyze_dataset

CLASS_NAMES = [
    "Ascaris lumbricoides", "Capillaria philippinensis", "Enterobius vermicularis",
    "Fasciolopsis buski", "Hookworm egg", "Hymenolepis diminuta", "Hymenolepis nana",
    "Opisthorchis viverrine", "Paragonimus spp", "Taenia spp. egg", "Trichuris trichiura",
]
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SUMMARY_KEYS = {
    "n_images", "n_boxes", "class_names", "boxes_per_class", "images_per_class", "split_counts",
    "split_class_counts", "resolutions", "boxes_per_image", "box_size_px", "box_relative_long_side",
    "small_objects", "duplicates",
}

Yolo = tuple[int, float, float, float, float]  # class_id, cx, cy, w, h (normalised)
# file_name, split, source (W, H), written (W, H), sha key, boxes
ImageSpec = tuple[str, str, tuple[int, int], tuple[int, int], str, Sequence[Yolo]]

IMAGES: list[ImageSpec] = [
    ("t1.jpg", "train", (1000, 500), (1000, 500), "A", [(0, .5, .5, .2, .4)]),
    ("t2.jpg", "train", (1000, 500), (1000, 500), "B", [(0, .3, .3, .1, .2), (0, .7, .7, .1, .2)]),
    ("t3.jpg", "train", (3024, 4032), (960, 1280), "C", [(1, .5, .5, .01, .02)]),
    ("t4.jpg", "train", (3024, 4032), (960, 1280), "D", [(1, .5, .5, .05, .05)]),
    ("t5.jpg", "train", (640, 480), (640, 480), "Z", [(5, .5, .5, .1, .1)]),
    ("t6.jpg", "train", (640, 480), (640, 480), "Z", [(5, .5, .5, .1, .1)]),
    ("v1.jpg", "val", (1000, 500), (1000, 500), "E", [(2, .5, .5, .3, .6)]),
    ("v2.jpg", "val", (1280, 672), (1280, 672), "F", [(2, .5, .5, .25, .25), (3, .1, .1, .0125, .02)]),
    ("te1.jpg", "test", (1000, 500), (1000, 500), "G", [(4, .5, .5, .2, .4)]),
    ("te2.jpg", "test", (1280, 672), (1280, 672), "H", [(0, .5, .5, .5, .5)]),
    ("te3.jpg", "test", (1000, 500), (1000, 500), "A", [(0, .5, .5, .2, .4)]),
]
EXPECTED_BOXES_PER_CLASS = {name: 0 for name in CLASS_NAMES} | {
    CLASS_NAMES[0]: 5, CLASS_NAMES[1]: 2, CLASS_NAMES[2]: 2, CLASS_NAMES[3]: 1, CLASS_NAMES[4]: 1,
    CLASS_NAMES[5]: 2,
}
EXPECTED_IMAGES_PER_CLASS = {name: 0 for name in CLASS_NAMES} | {
    CLASS_NAMES[0]: 4, CLASS_NAMES[1]: 2, CLASS_NAMES[2]: 2, CLASS_NAMES[3]: 1, CLASS_NAMES[4]: 1,
    CLASS_NAMES[5]: 2,
}
# majority class per image; v2 holds one class-2 and one class-3 box, a tie that goes to the lowest id
EXPECTED_SPLIT_CLASS_COUNTS = {
    "train": {CLASS_NAMES[0]: 2, CLASS_NAMES[1]: 2, CLASS_NAMES[5]: 2},
    "val": {CLASS_NAMES[2]: 2},
    "test": {CLASS_NAMES[0]: 2, CLASS_NAMES[4]: 1},
}
EXPECTED_WIDTHS_PX = [200, 100, 100, 30.24, 151.2, 64, 64, 300, 320, 16, 200, 640, 200]
EXPECTED_HEIGHTS_PX = [200, 100, 100, 80.64, 201.6, 48, 48, 300, 168, 13.44, 200, 336, 200]
EXPECTED_RELATIVE_LONG_SIDES = [.2, .1, .1, .02, .05, .1, .1, .3, .25, .0125, .2, .5, .2]
DUPLICATE_SHA = hashlib.sha256(b"A").hexdigest()


def sha_for(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def write_prepared_dataset(data_dir: Path, images: Sequence[ImageSpec] = IMAGES,
                           *, distinct_hashes: bool = False) -> Path:
    for split in ("train", "val", "test"):
        (data_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (name, split, (src_w, src_h), (width, height), sha_key, boxes) in enumerate(images):
        lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in boxes]
        (data_dir / "labels" / split / f"{Path(name).stem}.txt").write_text("\n".join(lines) + "\n")
        rows.append({
            "file_name": name, "split": split, "source_width": src_w, "source_height": src_h,
            "width": width, "height": height, "class_ids": " ".join(str(box[0]) for box in boxes),
            "sha256": sha_for(f"unique-{index}" if distinct_hashes else sha_key),
        })
    with (data_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    split_counts = {s: sum(1 for image in images if image[1] == s) for s in ("train", "val", "test")}
    (data_dir / "manifest.json").write_text(json.dumps({
        "n_images": len(images), "n_boxes": sum(len(image[5]) for image in images), "n_clipped": 0,
        "n_dropped": 0, "seed": 42, "max_side": 1280,
        "ratios": {"train": 0.7, "val": 0.15, "test": 0.15}, "split_counts": split_counts,
        "class_names": CLASS_NAMES, "source_archive": "synthetic.zip",
    }))
    return data_dir


def boxes_counted_from_label_files(data_dir: Path) -> tuple[dict[str, int], dict[str, int]]:
    """(boxes per class name, boxes per image 'k' histogram) read back from the label files."""
    per_class = {name: 0 for name in CLASS_NAMES}
    per_image: dict[str, int] = {}
    for path in sorted((data_dir / "labels").glob("*/*.txt")):
        lines = [line for line in path.read_text().splitlines() if line.strip()]
        for line in lines:
            per_class[CLASS_NAMES[int(line.split()[0])]] += 1
        per_image[str(len(lines))] = per_image.get(str(len(lines)), 0) + 1
    return per_class, per_image


@pytest.fixture
def prepared_dataset(tmp_path: Path) -> Path:
    return write_prepared_dataset(tmp_path / "yolo")


@pytest.fixture(scope="module")
def analysis(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, Path, Path]:
    """One shared run at imgsz=640: (summary, analysis out_dir, prepared data_dir)."""
    root = tmp_path_factory.mktemp("analysis_once")
    data_dir = write_prepared_dataset(root / "yolo")
    out_dir = root / "reports" / "analysis"
    return analyze_dataset(data_dir, out_dir, imgsz=640), out_dir, data_dir


@pytest.fixture(scope="module")
def summary(analysis) -> dict:
    return analysis[0]


# --------------------------------------------------------------------------- constants

def test_contract_constants():
    assert SMALL_OBJECT_PX == 16
    assert CHART_FILES == ("class_histogram.png", "split_distribution.png", "box_sizes.png",
                           "resolutions.png", "boxes_per_image.png")


# --------------------------------------------------------------------------- Class histogram

def test_histogram_of_the_full_dataset(analysis):
    summary, out_dir, data_dir = analysis
    chart = out_dir / "class_histogram.png"
    assert chart.is_file() and chart.stat().st_size > 0
    assert chart.read_bytes().startswith(PNG_SIGNATURE)
    per_class, _ = boxes_counted_from_label_files(data_dir)
    assert list(summary["boxes_per_class"]) == CLASS_NAMES
    assert summary["boxes_per_class"] == per_class == EXPECTED_BOXES_PER_CLASS
    assert summary["images_per_class"] == EXPECTED_IMAGES_PER_CLASS


# --------------------------------------------------------------------------- Per-split distribution

def test_stratification_is_visible(analysis):
    summary, out_dir, _ = analysis
    assert (out_dir / "split_distribution.png").stat().st_size > 0
    assert summary["split_counts"] == {"train": 6, "val": 2, "test": 3}
    nonzero = {split: {name: count for name, count in classes.items() if count}
               for split, classes in summary["split_class_counts"].items()}
    assert nonzero == EXPECTED_SPLIT_CLASS_COUNTS
    for split, classes in summary["split_class_counts"].items():
        assert sum(classes.values()) == summary["split_counts"][split]


# --------------------------------------------------------------------------- Box and image statistics

def test_resolution_groups_are_listed(summary):
    assert summary["resolutions"] == {"1000x500": 5, "3024x4032": 2, "1280x672": 2, "640x480": 2}
    assert sum(summary["resolutions"].values()) == summary["n_images"] == 11


def test_boxes_per_image_distribution(analysis):
    summary, _, data_dir = analysis
    _, per_image = boxes_counted_from_label_files(data_dir)
    assert summary["boxes_per_image"] == per_image == {"1": 9, "2": 2}


def test_box_size_distribution_uses_source_pixels(summary):
    sizes = summary["box_size_px"]
    assert set(sizes) == {"width", "height"}
    for key, expected in (("width", EXPECTED_WIDTHS_PX), ("height", EXPECTED_HEIGHTS_PX)):
        assert set(sizes[key]) == {"min", "median", "max"}
        assert sizes[key]["min"] == pytest.approx(min(expected), rel=1e-3)
        assert sizes[key]["median"] == pytest.approx(float(np.median(expected)), rel=1e-3)
        assert sizes[key]["max"] == pytest.approx(max(expected), rel=1e-3)


def test_relative_long_side_distribution(summary):
    relative = summary["box_relative_long_side"]
    values = EXPECTED_RELATIVE_LONG_SIDES
    assert set(relative) == {"min", "p1", "p5", "median", "max"}
    assert relative["min"] == pytest.approx(min(values), rel=1e-3)
    assert relative["p1"] == pytest.approx(float(np.percentile(values, 1)), rel=1e-3)
    assert relative["p5"] == pytest.approx(float(np.percentile(values, 5)), rel=1e-3)
    assert relative["median"] == pytest.approx(float(np.median(values)), rel=1e-3)
    assert relative["max"] == pytest.approx(max(values), rel=1e-3)


def test_small_object_warning(summary):
    assert summary["small_objects"] == {"imgsz": 640, "threshold_px": 16, "count": 2}


@pytest.mark.parametrize(("imgsz", "small_px", "expected_count"), [
    pytest.param(640, 16, 2, id="default-threshold"),
    pytest.param(960, 16, 1, id="larger-training-size-leaves-one-small-box"),
    pytest.param(2000, 16, 0, id="very-large-training-size-has-none"),
    pytest.param(640, 10, 1, id="custom-threshold"),
])
def test_small_object_count_follows_training_size_and_threshold(prepared_dataset, tmp_path, imgsz, small_px,
                                                                expected_count):
    result = analyze_dataset(prepared_dataset, tmp_path / "out", imgsz=imgsz, small_px=small_px)
    assert result["small_objects"] == {"imgsz": imgsz, "threshold_px": small_px, "count": expected_count}


# --------------------------------------------------------------------------- Cross-split duplicates

def test_duplicate_across_splits_is_reported(summary):
    duplicates = summary["duplicates"]
    assert set(duplicates) == {"n_groups", "cross_split"}
    assert duplicates["n_groups"] == 2  # {t1, te3} across splits and {t5, t6} inside train
    (group,) = duplicates["cross_split"]
    assert group["sha256"] == DUPLICATE_SHA
    assert sorted((image["file_name"], image["split"]) for image in group["images"]) == [
        ("t1.jpg", "train"), ("te3.jpg", "test")]


def test_no_duplicates(tmp_path):
    data_dir = write_prepared_dataset(tmp_path / "yolo", distinct_hashes=True)
    result = analyze_dataset(data_dir, tmp_path / "out")
    assert result["duplicates"] == {"n_groups": 0, "cross_split": []}


# --------------------------------------------------------------------------- Summary and report

def test_summary_has_exactly_the_contract_keys(summary):
    assert set(summary) == SUMMARY_KEYS
    assert summary["n_images"] == 11
    assert summary["n_boxes"] == 13
    assert summary["class_names"] == CLASS_NAMES


def test_returned_summary_equals_summary_json(analysis):
    summary, out_dir, _ = analysis
    assert json.loads((out_dir / "summary.json").read_text(encoding="utf-8")) == json.loads(json.dumps(summary))


def test_summary_matches_the_charts(analysis):
    summary, out_dir, data_dir = analysis
    per_class, _ = boxes_counted_from_label_files(data_dir)
    written = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert written["boxes_per_class"] == per_class
    assert sum(written["boxes_per_class"].values()) == written["n_boxes"]
    report = (out_dir / "report.md").read_text(encoding="utf-8")
    assert all(chart in report for chart in CHART_FILES)


@pytest.mark.parametrize("chart", CHART_FILES)
def test_every_chart_is_a_non_empty_png(analysis, chart):
    path = analysis[1] / chart
    assert path.is_file(), chart
    assert path.stat().st_size > 0
    assert path.read_bytes().startswith(PNG_SIGNATURE)


@pytest.mark.parametrize("chart", CHART_FILES)
def test_report_references_every_chart(analysis, chart):
    assert chart in (analysis[1] / "report.md").read_text(encoding="utf-8")


def test_output_folder_is_created_when_missing(prepared_dataset, tmp_path):
    out_dir = tmp_path / "reports" / "nested" / "analysis"
    analyze_dataset(prepared_dataset, out_dir)
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "report.md").is_file()


def test_analysis_does_not_modify_the_prepared_dataset(prepared_dataset, tmp_path):
    def snapshot() -> dict[str, bytes]:
        return {p.relative_to(prepared_dataset).as_posix(): p.read_bytes()
                for p in prepared_dataset.rglob("*") if p.is_file()}

    before = snapshot()
    analyze_dataset(prepared_dataset, tmp_path / "out")
    assert snapshot() == before


# --------------------------------------------------------------------------- Missing data

@pytest.mark.parametrize("missing", ["manifest.csv", "manifest.json"])
def test_dataset_not_prepared_yet(prepared_dataset, tmp_path, missing):
    (prepared_dataset / missing).unlink()
    with pytest.raises(FileNotFoundError) as error:
        analyze_dataset(prepared_dataset, tmp_path / "out")
    assert str(prepared_dataset / missing) in str(error.value)
    assert "prepare" in str(error.value)


def test_empty_data_folder_names_a_missing_manifest_and_the_prepare_step(tmp_path):
    data_dir = tmp_path / "empty"
    data_dir.mkdir()
    with pytest.raises(FileNotFoundError) as error:
        analyze_dataset(data_dir, tmp_path / "out")
    assert str(data_dir) in str(error.value)
    assert "manifest" in str(error.value)
    assert "prepare" in str(error.value)
    assert not (tmp_path / "out" / "summary.json").exists()


def test_missing_data_folder_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare"):
        analyze_dataset(tmp_path / "does-not-exist", tmp_path / "out")


# --------------------------------------------------------------------------- CLI

def test_cli_analyze_returns_zero_and_writes_the_report(prepared_dataset, tmp_path):
    out_dir = tmp_path / "reports"
    exit_code = main(["analyze", "--data", str(prepared_dataset), "--out", str(out_dir), "--imgsz", "960"])
    assert exit_code == 0
    written = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert written["small_objects"]["imgsz"] == 960
    assert written["small_objects"]["count"] == 1
    assert (out_dir / "report.md").is_file()
    assert all((out_dir / chart).stat().st_size > 0 for chart in CHART_FILES)


def test_cli_analyze_on_unprepared_folder_raises_with_the_prepare_hint(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare"):
        main(["analyze", "--data", str(tmp_path / "nothing"), "--out", str(tmp_path / "out")])
