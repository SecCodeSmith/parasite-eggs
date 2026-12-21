"""Tests for parasite_eggs.evaluation (contract section 7, spec detection-evaluation).

Contract reading notes (questions raised with the team leader):
- ``metrics.json["weights"]`` is taken to be the ``weights_label`` passed to ``evaluate``.
- ``per_group[*]["resolution"]`` is the string ``"<W>x<H>"`` of the source size from manifest.csv.
- ``ClassMismatchError`` message is only required to contain both class lists; tests look for the
  distinctive class names of each list, not for a list repr.
- ``confusion_matrix.csv`` layout (header, label column) is not fixed, so the test keeps only the
  rows that hold n_classes + 1 integers.
"""

import csv
import json
import re
from pathlib import Path

import pytest
from PIL import Image

from parasite_eggs.__main__ import main
from parasite_eggs.detections import Detection
from parasite_eggs.evaluation import (
    METRICS_KEYS,
    REPORT_FILES,
    ClassMismatchError,
    default_eval_dir,
    evaluate,
)
from parasite_eggs.yolo_adapter import DetectionScores

CLASS_NAMES = [
    "Ascaris lumbricoides",
    "Capillaria philippinensis",
    "Enterobius vermicularis",
    "Fasciolopsis buski",
    "Hookworm egg",
    "Hymenolepis diminuta",
    "Hymenolepis nana",
    "Opisthorchis viverrine",
    "Paragonimus spp",
    "Taenia spp. egg",
    "Trichuris trichiura",
]
GPU_NAME = "NVIDIA GeForce RTX 4070 Laptop GPU"
IMAGE_SIZE_PX = 64

# name -> (true class id, source resolution)
SPLIT_IMAGES = {
    "a1.jpg": (0, "1600x1200"),
    "a2.jpg": (0, "1600x1200"),
    "a3.jpg": (1, "1600x1200"),
    "b1.jpg": (2, "1280x960"),
    "b2.jpg": (2, "1280x960"),
}
# name -> predicted class id, or None for an image the detector finds nothing in
SCRIPTED_PREDICTIONS = {"a1.jpg": 0, "a2.jpg": 3, "a3.jpg": 1, "b1.jpg": 2, "b2.jpg": None}
N_CORRECT = 3
GROUP_ACCURACY = {"1600x1200": 2 / 3, "1280x960": 1 / 2}
GROUP_SIZES = {"1600x1200": 3, "1280x960": 2}
OVERALL_MAP50 = 0.5


def write_png(path: Path) -> Path:
    Image.new("RGB", (32, 24), (200, 30, 30)).save(path)
    return path


class FakeDetector:
    """Scripted stand-in for yolo_adapter.YoloDetector (duck typed, contract section 6)."""

    def __init__(self, pr_curve_png: Path | None, names: list[str] | None = None) -> None:
        self._pr_curve_png = pr_curve_png
        self._names = list(CLASS_NAMES if names is None else names)
        self.score_calls: list[tuple[Path, str, list[Path] | None]] = []
        self.predict_calls: list[tuple[list[Path], float]] = []
        self.closed = False

    # Context-manager protocol mirrors YoloDetector (contract section 6, added after these tests were written).
    def __enter__(self):
        return self

    def __exit__(self, *_exc_info):
        self.close()

    def close(self) -> None:
        self.closed = True

    def class_names(self) -> list[str]:
        return list(self._names)

    def device_name(self) -> str:
        return GPU_NAME

    def predict(self, images, conf):
        images = list(images)
        self.predict_calls.append((images, conf))
        result: dict[str, list[Detection]] = {}
        for image in images:
            class_id = SCRIPTED_PREDICTIONS[Path(image).name]
            result[str(image)] = (
                []
                if class_id is None
                else [Detection(5.0, 5.0, 40.0, 40.0, class_id, CLASS_NAMES[class_id], 0.8)]
            )
        return result

    def score(self, data_yaml, split, image_list=None):
        recorded = None if image_list is None else [Path(image) for image in image_list]
        self.score_calls.append((Path(data_yaml), split, recorded))
        map50 = OVERALL_MAP50 if image_list is None else len(recorded) / 10
        return DetectionScores(
            map50=map50,
            map50_95=0.3,
            precision=0.7,
            recall=0.6,
            per_class={
                name: {"precision": 0.7, "recall": 0.6, "map50": 0.5, "map50_95": 0.3} for name in CLASS_NAMES
            },
            speed_ms={"preprocess": 0.4, "inference": 5.1, "postprocess": 1.2},
            pr_curve_png=self._pr_curve_png,
        )


def write_prepared_split(root: Path) -> Path:
    """Tiny dataset in the contract section 1 layout with only a test split; returns dataset.yaml."""
    images_dir = root / "images" / "test"
    labels_dir = root / "labels" / "test"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    manifest_rows = []
    for name, (class_id, resolution) in SPLIT_IMAGES.items():
        Image.new("RGB", (IMAGE_SIZE_PX, IMAGE_SIZE_PX), (20 * class_id + 40, 120, 80)).save(images_dir / name)
        (labels_dir / f"{Path(name).stem}.txt").write_text(f"{class_id} 0.5 0.5 0.4 0.4\n", encoding="utf-8")
        width, height = resolution.split("x")
        manifest_rows.append(
            [name, "test", width, height, IMAGE_SIZE_PX, IMAGE_SIZE_PX, str(class_id), "0" * 64]
        )
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file_name", "split", "source_width", "source_height", "width", "height", "class_ids", "sha256"])
        writer.writerows(manifest_rows)
    names_yaml = "\n".join(f"  - {name}" for name in CLASS_NAMES)
    data_yaml = root / "dataset.yaml"
    data_yaml.write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"nc: {len(CLASS_NAMES)}\nnames:\n{names_yaml}\n",
        encoding="utf-8",
    )
    return data_yaml


@pytest.fixture
def prepared_split(tmp_path) -> Path:
    return write_prepared_split(tmp_path / "data")


@pytest.fixture
def detector(tmp_path) -> FakeDetector:
    return FakeDetector(pr_curve_png=write_png(tmp_path / "scores_pr_curve.png"))


@pytest.fixture
def report(prepared_split, detector, tmp_path):
    out_dir = tmp_path / "eval"
    metrics = evaluate(detector, prepared_split, out_dir, weights_label="runs/detect/x/weights/best.pt")
    return metrics, out_dir


def read_confusion_matrix(path: Path) -> list[list[int]]:
    matrix = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            numbers = [int(cell) for cell in row if re.fullmatch(r"\d+", cell.strip())]
            if len(numbers) == len(CLASS_NAMES) + 1:
                matrix.append(numbers)
    return matrix


def path_in_message(path: Path, message: str) -> bool:
    return str(path) in message or path.as_posix() in message


class TestDefaultEvaluationTarget:
    def test_default_split_is_test_and_metrics_json_has_exactly_the_contract_keys(self, report, prepared_split):
        metrics, out_dir = report
        on_disk = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
        assert set(on_disk) == set(METRICS_KEYS)
        assert set(metrics) == set(METRICS_KEYS)
        assert on_disk["split"] == "test"
        assert on_disk["n_images"] == len(SPLIT_IMAGES)

    def test_full_split_is_scored_once_on_the_test_split(self, report, detector, prepared_split):
        full_split_calls = [call for call in detector.score_calls if call[2] is None]
        assert len(full_split_calls) == 1
        assert full_split_calls[0][0] == prepared_split
        assert full_split_calls[0][1] == "test"

    def test_report_names_split_image_count_weights_and_gpu(self, report):
        _, out_dir = report
        text = (out_dir / "report.md").read_text(encoding="utf-8")
        assert "split: test" in text
        assert re.search(rf"\b{len(SPLIT_IMAGES)}\b", text)
        assert "runs/detect/x/weights/best.pt" in text
        assert GPU_NAME in text


class TestPerClassTable:
    def test_every_report_file_exists(self, report):
        _, out_dir = report
        for name in REPORT_FILES:
            assert (out_dir / name).is_file(), name

    def test_per_class_csv_has_one_row_per_species_and_an_all_row(self, report):
        _, out_dir = report
        with (out_dir / "per_class.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert list(rows[0]) == [
            "class_id", "species", "precision", "recall", "map50", "map50_95",
            "image_precision", "image_recall", "image_f1", "support",
        ]
        assert [row["species"] for row in rows[:-1]] == CLASS_NAMES
        assert rows[-1]["species"] == "all"
        assert len(rows) == len(CLASS_NAMES) + 1

    def test_metrics_per_class_carries_detection_and_image_level_scores(self, report):
        metrics, _ = report
        assert set(metrics["per_class"]) == set(CLASS_NAMES)
        expected = {
            "precision", "recall", "map50", "map50_95", "image_precision", "image_recall", "image_f1", "support",
        }
        assert set(metrics["per_class"][CLASS_NAMES[0]]) == expected


class TestImageLevelMetrics:
    def test_accuracy_and_no_detection_rate_match_the_scripted_predictions(self, report):
        metrics, _ = report
        assert metrics["accuracy"] == pytest.approx(N_CORRECT / len(SPLIT_IMAGES))
        assert metrics["no_detection_rate"] == pytest.approx(1 / len(SPLIT_IMAGES))

    def test_detection_scores_are_taken_from_the_detector(self, report):
        metrics, _ = report
        assert metrics["map50"] == OVERALL_MAP50
        assert metrics["map50_95"] == 0.3
        assert metrics["precision"] == 0.7
        assert metrics["recall"] == 0.6
        assert metrics["speed_ms"] == {"preprocess": 0.4, "inference": 5.1, "postprocess": 1.2}
        assert metrics["device"] == GPU_NAME
        assert metrics["conf_threshold"] == 0.25

    def test_confusion_matrix_counts_the_misclassified_and_unpredicted_images(self, report):
        _, out_dir = report
        matrix = read_confusion_matrix(out_dir / "confusion_matrix.csv")
        assert len(matrix) == len(CLASS_NAMES)
        no_detection_column = len(CLASS_NAMES)
        assert matrix[0][0] == 1  # a1 correct
        assert matrix[0][3] == 1  # a2 true class 0 predicted as class 3
        assert matrix[1][1] == 1  # a3 correct
        assert matrix[2][2] == 1  # b1 correct
        assert matrix[2][no_detection_column] == 1  # b2 found nothing
        assert sum(map(sum, matrix)) == len(SPLIT_IMAGES)

    def test_image_without_detection_above_the_threshold_counts_as_wrong(self, report):
        metrics, _ = report
        assert metrics["accuracy"] < 1.0
        assert metrics["no_detection_rate"] > 0.0

    def test_confidence_threshold_is_forwarded_to_the_detector(self, prepared_split, detector, tmp_path):
        metrics = evaluate(detector, prepared_split, tmp_path / "eval", weights_label="w", conf=0.4)
        assert metrics["conf_threshold"] == 0.4
        assert all(conf == 0.4 for _, conf in detector.predict_calls)


class TestDeviceProxyBreakdown:
    def test_per_group_has_one_row_per_resolution_with_size_and_accuracy(self, report):
        metrics, _ = report
        groups = {row["resolution"]: row for row in metrics["per_group"]}
        assert set(groups) == set(GROUP_SIZES)
        for resolution, row in groups.items():
            assert row["n_images"] == GROUP_SIZES[resolution]
            assert row["accuracy"] == pytest.approx(GROUP_ACCURACY[resolution])

    def test_per_group_rows_are_sorted_by_resolution(self, report):
        metrics, _ = report
        resolutions = [row["resolution"] for row in metrics["per_group"]]
        assert resolutions == sorted(resolutions)

    def test_group_map50_comes_from_scoring_that_groups_images(self, report):
        metrics, _ = report
        groups = {row["resolution"]: row for row in metrics["per_group"]}
        for resolution, row in groups.items():
            assert row["map50"] == pytest.approx(GROUP_SIZES[resolution] / 10)

    def test_group_scoring_receives_exactly_the_group_images(self, prepared_split, detector, tmp_path):
        evaluate(detector, prepared_split, tmp_path / "eval", weights_label="w")
        group_calls = [call for call in detector.score_calls if call[2] is not None]
        assert len(group_calls) == len(GROUP_SIZES)
        scored_names = sorted(sorted(path.name for path in call[2]) for call in group_calls)
        assert scored_names == [["a1.jpg", "a2.jpg", "a3.jpg"], ["b1.jpg", "b2.jpg"]]
        assert all(call[1] == "test" for call in group_calls)

    def test_missing_manifest_puts_every_image_in_the_unknown_group(self, prepared_split, detector, tmp_path):
        (prepared_split.parent / "manifest.csv").unlink()
        metrics = evaluate(detector, prepared_split, tmp_path / "eval", weights_label="w")
        assert [row["resolution"] for row in metrics["per_group"]] == ["unknown"]
        assert metrics["per_group"][0]["n_images"] == len(SPLIT_IMAGES)


class TestSpeedReportedForTheGpu:
    def test_report_gives_milliseconds_per_stage_and_names_the_gpu(self, report):
        _, out_dir = report
        text = (out_dir / "report.md").read_text(encoding="utf-8")
        assert GPU_NAME in text
        for stage_ms in ("0.4", "5.1", "1.2"):
            assert stage_ms in text


class TestErrorGalleryExists:
    @pytest.mark.parametrize("name", ["gallery_correct.jpg", "gallery_errors.jpg"])
    def test_gallery_is_a_non_empty_image(self, report, name):
        _, out_dir = report
        with Image.open(out_dir / name) as gallery:
            assert gallery.width > 0 and gallery.height > 0

    def test_errors_gallery_is_written_when_there_are_misclassifications(self, report):
        _, out_dir = report
        assert (out_dir / "gallery_errors.jpg").stat().st_size > 0

    def test_errors_gallery_is_still_written_when_there_are_no_errors(self, prepared_split, tmp_path, monkeypatch):
        monkeypatch.setitem(SCRIPTED_PREDICTIONS, "a2.jpg", 0)
        monkeypatch.setitem(SCRIPTED_PREDICTIONS, "b2.jpg", 2)
        fake = FakeDetector(pr_curve_png=write_png(tmp_path / "pr.png"))
        evaluate(fake, prepared_split, tmp_path / "eval", weights_label="w")
        assert (tmp_path / "eval" / "gallery_errors.jpg").stat().st_size > 0


class TestStableReportLayout:
    def test_two_weights_labels_give_the_same_file_names_and_keys(self, prepared_split, detector, tmp_path):
        first = evaluate(detector, prepared_split, tmp_path / "eval_a", weights_label="runs/a/weights/best.pt")
        second = evaluate(detector, prepared_split, tmp_path / "eval_b", weights_label="runs/b/weights/best.pt")
        files_a = sorted(path.name for path in (tmp_path / "eval_a").iterdir())
        files_b = sorted(path.name for path in (tmp_path / "eval_b").iterdir())
        assert files_a == files_b
        assert set(first) == set(second) == set(METRICS_KEYS)
        assert first["weights"] != second["weights"]


class TestPrCurve:
    def test_pr_curve_is_copied_from_the_detector_scores(self, report):
        _, out_dir = report
        with Image.open(out_dir / "pr_curve.png") as curve:
            assert curve.size == (32, 24)

    def test_pr_curve_is_created_when_the_detector_provides_none(self, prepared_split, tmp_path):
        evaluate(FakeDetector(pr_curve_png=None), prepared_split, tmp_path / "eval", weights_label="w")
        assert (tmp_path / "eval" / "pr_curve.png").stat().st_size > 0


class TestClassMismatch:
    def test_class_mismatch_reports_both_class_lists(self, prepared_split, tmp_path):
        wrong_names = ["Alpha egg", *CLASS_NAMES[1:]]
        fake = FakeDetector(pr_curve_png=None, names=wrong_names)
        with pytest.raises(ClassMismatchError) as caught:
            evaluate(fake, prepared_split, tmp_path / "eval", weights_label="w")
        message = str(caught.value)
        assert "Alpha egg" in message
        assert "Ascaris lumbricoides" in message

    def test_class_mismatch_is_a_value_error(self):
        assert issubclass(ClassMismatchError, ValueError)

    def test_same_names_in_another_order_is_a_mismatch(self, prepared_split, tmp_path):
        fake = FakeDetector(pr_curve_png=None, names=list(reversed(CLASS_NAMES)))
        with pytest.raises(ClassMismatchError):
            evaluate(fake, prepared_split, tmp_path / "eval", weights_label="w")

    def test_no_metrics_are_written_on_mismatch(self, prepared_split, tmp_path):
        fake = FakeDetector(pr_curve_png=None, names=CLASS_NAMES[:-1])
        with pytest.raises(ClassMismatchError):
            evaluate(fake, prepared_split, tmp_path / "eval", weights_label="w")
        assert not (tmp_path / "eval" / "metrics.json").exists()


class TestFailPreciselyOnBadInputs:
    def test_missing_data_yaml_names_the_path(self, detector, tmp_path):
        missing = tmp_path / "nowhere" / "dataset.yaml"
        with pytest.raises(FileNotFoundError) as caught:
            evaluate(detector, missing, tmp_path / "eval", weights_label="w")
        assert path_in_message(missing, str(caught.value)) or "dataset.yaml" in str(caught.value)

    def test_missing_split_folder_names_the_path(self, prepared_split, detector, tmp_path):
        split_dir = prepared_split.parent / "images" / "test"
        for image in split_dir.iterdir():
            image.unlink()
        split_dir.rmdir()
        with pytest.raises(FileNotFoundError) as caught:
            evaluate(detector, prepared_split, tmp_path / "eval", weights_label="w")
        assert path_in_message(split_dir, str(caught.value))

    def test_empty_split_folder_names_the_path(self, prepared_split, detector, tmp_path):
        split_dir = prepared_split.parent / "images" / "test"
        for image in split_dir.iterdir():
            image.unlink()
        with pytest.raises(FileNotFoundError) as caught:
            evaluate(detector, prepared_split, tmp_path / "eval", weights_label="w")
        assert path_in_message(split_dir, str(caught.value))

    def test_split_other_than_the_prepared_one_is_missing(self, prepared_split, detector, tmp_path):
        with pytest.raises(FileNotFoundError) as caught:
            evaluate(detector, prepared_split, tmp_path / "eval", weights_label="w", split="val")
        assert path_in_message(prepared_split.parent / "images" / "val", str(caught.value))


class TestDefaultEvalDir:
    def test_folder_is_named_after_the_training_run(self):
        assert default_eval_dir(Path("runs/detect/x/weights/best.pt")) == Path("reports/eval/x")


class TestEvaluateCommand:
    def test_missing_weights_exit_with_code_1(self, prepared_split, tmp_path):
        exit_code = main(
            ["evaluate", "--weights", str(tmp_path / "missing.pt"), "--data", str(prepared_split),
             "--out", str(tmp_path / "eval")]
        )
        assert exit_code == 1

    def test_successful_run_writes_the_report_and_exits_0(self, prepared_split, tmp_path, monkeypatch):
        fake = FakeDetector(pr_curve_png=write_png(tmp_path / "pr.png"))
        monkeypatch.setattr("parasite_eggs.evaluation.YoloDetector", lambda weights, device="0": fake)
        weights = tmp_path / "runs" / "detect" / "x" / "weights" / "best.pt"
        out_dir = tmp_path / "eval"
        exit_code = main(
            ["evaluate", "--weights", str(weights), "--data", str(prepared_split), "--out", str(out_dir)]
        )
        assert exit_code == 0
        for name in REPORT_FILES:
            assert (out_dir / name).is_file(), name
        assert "best.pt" in (out_dir / "report.md").read_text(encoding="utf-8")

    def test_class_mismatch_exits_with_code_1(self, prepared_split, tmp_path, monkeypatch):
        fake = FakeDetector(pr_curve_png=None, names=CLASS_NAMES[:-1])
        monkeypatch.setattr("parasite_eggs.evaluation.YoloDetector", lambda weights, device="0": fake)
        exit_code = main(
            ["evaluate", "--weights", str(tmp_path / "best.pt"), "--data", str(prepared_split),
             "--out", str(tmp_path / "eval")]
        )
        assert exit_code == 1
