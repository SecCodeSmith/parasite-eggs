"""Tests for parasite_eggs.inference (contract section 8, spec egg-detection-inference).

Contract reading notes (questions raised with the team leader):
- ``summary.json["n_images"]`` counts the images sent to the detector (readable ones); skipped files are
  counted separately in ``n_skipped``.
- ``predictions.csv`` ``image`` column holds the file name (not the full path).
- ``summary.json["weights"]`` is only checked for presence (``run_inference`` receives no weights argument).
"""

import csv
import json
import logging
import random
from pathlib import Path

import pytest
from PIL import Image

from parasite_eggs.__main__ import main
from parasite_eggs.detections import Detection
from parasite_eggs.inference import (
    IMAGE_SUFFIXES,
    PREDICTION_COLUMNS,
    default_predict_dir,
    is_readable_image,
    list_images,
    run_inference,
)

CLASS_NAMES = ["Ascaris lumbricoides", "Hookworm egg", "Taenia spp. egg"]
IMAGE_WIDTH, IMAGE_HEIGHT = 100, 80
SUMMARY_KEYS = {
    "n_images", "n_detections", "n_images_without_detection", "n_skipped", "skipped", "conf_threshold", "weights",
}
LOGGER_NAME = "parasite_eggs.inference"


class FakeDetector:
    """Scripted detector: two detections per image, none for names containing 'empty'."""

    def __init__(self) -> None:
        self.seen: list[Path] = []
        self.closed = False

    # Context-manager protocol mirrors YoloDetector (contract section 6, added after these tests were written).
    def __enter__(self):
        return self

    def __exit__(self, *_exc_info):
        self.close()

    def close(self) -> None:
        self.closed = True

    def predict(self, images, conf):
        result: dict[str, list[Detection]] = {}
        for image in images:
            self.seen.append(Path(image))
            candidates = (
                []
                if "empty" in Path(image).name
                else [
                    Detection(10.0, 12.0, 50.0, 60.0, 1, CLASS_NAMES[1], 0.91234),
                    Detection(20.0, 20.0, 70.0, 70.0, 2, CLASS_NAMES[2], 0.4),
                ]
            )
            result[str(image)] = [d for d in candidates if d.confidence >= conf]
        return result


def write_image(path: Path, color: tuple[int, int, int] = (90, 140, 60)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (IMAGE_WIDTH, IMAGE_HEIGHT), color).save(path)
    return path


def write_corrupt_jpg(path: Path) -> Path:
    random.seed(7)
    path.write_bytes(bytes(random.randrange(256) for _ in range(300)))
    return path


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_summary(out_dir: Path) -> dict:
    return json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))


@pytest.fixture
def detector() -> FakeDetector:
    return FakeDetector()


@pytest.fixture
def mixed_folder(tmp_path) -> Path:
    folder = tmp_path / "challenge"
    write_image(folder / "a.jpg")
    write_image(folder / "B.JPG")
    write_image(folder / "c.png")
    write_image(folder / "d.jpeg")
    write_image(folder / "nested" / "inside.jpg")
    (folder / "notes.ini").write_text("[x]\n", encoding="utf-8")
    return folder


class TestSingleImagePrediction:
    def test_detections_are_listed_in_bounds_with_species_and_confidence(self, detector, tmp_path):
        source = write_image(tmp_path / "egg.jpg")
        run_inference(detector, source, tmp_path / "out")
        rows = read_rows(tmp_path / "out" / "predictions.csv")
        assert len(rows) >= 1
        for row in rows:
            assert row["image"] == "egg.jpg"
            x1, y1, x2, y2 = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))
            assert 0 <= x1 <= x2 <= IMAGE_WIDTH
            assert 0 <= y1 <= y2 <= IMAGE_HEIGHT
            assert row["species"] in CLASS_NAMES
            assert 0.0 <= float(row["confidence"]) <= 1.0

    def test_rows_are_in_confidence_order_with_fixed_decimals(self, detector, tmp_path):
        source = write_image(tmp_path / "egg.jpg")
        run_inference(detector, source, tmp_path / "out", conf=0.25)
        rows = read_rows(tmp_path / "out" / "predictions.csv")
        confidences = [float(row["confidence"]) for row in rows]
        assert confidences == sorted(confidences, reverse=True)
        assert rows[0]["confidence"] == "0.9123"
        assert (rows[0]["x1"], rows[0]["y1"], rows[0]["x2"], rows[0]["y2"]) == ("10.0", "12.0", "50.0", "60.0")
        assert rows[0]["class_id"] == "1"

    def test_csv_header_equals_the_contract_columns(self, detector, tmp_path):
        run_inference(detector, write_image(tmp_path / "egg.jpg"), tmp_path / "out")
        with (tmp_path / "out" / "predictions.csv").open(newline="", encoding="utf-8") as handle:
            assert tuple(next(csv.reader(handle))) == PREDICTION_COLUMNS

    def test_confidence_threshold_is_forwarded_to_the_detector(self, detector, tmp_path):
        run_inference(detector, write_image(tmp_path / "egg.jpg"), tmp_path / "out", conf=0.5)
        rows = read_rows(tmp_path / "out" / "predictions.csv")
        assert [row["species"] for row in rows] == [CLASS_NAMES[1]]
        assert read_summary(tmp_path / "out")["conf_threshold"] == 0.5


class TestImageWithoutEggsAboveTheThreshold:
    def test_row_has_only_the_image_filled_and_is_counted(self, detector, tmp_path):
        source = write_image(tmp_path / "empty_field.jpg")
        summary = run_inference(detector, source, tmp_path / "out")
        rows = read_rows(tmp_path / "out" / "predictions.csv")
        assert rows == [{column: ("empty_field.jpg" if column == "image" else "") for column in PREDICTION_COLUMNS}]
        assert summary["n_images_without_detection"] == 1
        assert summary["n_detections"] == 0

    def test_detections_below_the_threshold_count_as_no_detection(self, detector, tmp_path):
        source = write_image(tmp_path / "egg.jpg")
        summary = run_inference(detector, source, tmp_path / "out", conf=0.95)
        assert summary["n_images_without_detection"] == 1
        assert read_rows(tmp_path / "out" / "predictions.csv")[0]["species"] == ""


class TestUnlabelledChallengeFolder:
    def test_folder_is_read_non_recursively_and_filters_by_suffix(self, detector, mixed_folder, tmp_path):
        summary = run_inference(detector, mixed_folder, tmp_path / "out")
        images = {row["image"] for row in read_rows(tmp_path / "out" / "predictions.csv")}
        assert images == {"a.jpg", "B.JPG", "c.png", "d.jpeg"}
        assert summary["n_images"] == 4
        assert {path.name for path in detector.seen} == images

    def test_every_image_is_covered_even_without_detections(self, detector, tmp_path):
        folder = tmp_path / "set"
        write_image(folder / "one.jpg")
        write_image(folder / "empty_two.jpg")
        run_inference(detector, folder, tmp_path / "out")
        images = {row["image"] for row in read_rows(tmp_path / "out" / "predictions.csv")}
        assert images == {"one.jpg", "empty_two.jpg"}

    def test_summary_has_exactly_the_contract_keys(self, detector, mixed_folder, tmp_path):
        run_inference(detector, mixed_folder, tmp_path / "out")
        assert set(read_summary(tmp_path / "out")) == SUMMARY_KEYS

    def test_summary_counts_detections_and_images_without_detection(self, detector, tmp_path):
        folder = tmp_path / "set"
        write_image(folder / "one.jpg")
        write_image(folder / "empty_two.jpg")
        summary = run_inference(detector, folder, tmp_path / "out")
        assert summary["n_images"] == 2
        assert summary["n_detections"] == 2  # both scripted detections reach the default 0.25
        assert summary["n_images_without_detection"] == 1


class TestListImages:
    def test_folder_listing_is_sorted_non_recursive_and_case_insensitive(self, mixed_folder):
        names = [path.name for path in list_images(mixed_folder)]
        assert names == sorted(names)
        assert set(names) == {"a.jpg", "B.JPG", "c.png", "d.jpeg"}

    def test_single_file_is_returned_as_is(self, tmp_path):
        source = write_image(tmp_path / "one.png")
        assert list_images(source) == [source]

    def test_supported_suffixes(self):
        assert IMAGE_SUFFIXES == (".jpg", ".jpeg", ".png")

    def test_missing_source_names_the_path(self, tmp_path):
        missing = tmp_path / "no_such_folder"
        with pytest.raises(FileNotFoundError, match="no_such_folder"):
            list_images(missing)


class TestIsReadableImage:
    def test_valid_image_is_readable(self, tmp_path):
        assert is_readable_image(write_image(tmp_path / "ok.jpg"))

    @pytest.mark.parametrize("make_bad_file", [write_corrupt_jpg], ids=["random_bytes"])
    def test_corrupt_image_is_not_readable(self, tmp_path, make_bad_file):
        assert not is_readable_image(make_bad_file(tmp_path / "bad.jpg"))

    def test_empty_file_is_not_readable(self, tmp_path):
        empty = tmp_path / "empty.jpg"
        empty.write_bytes(b"")
        assert not is_readable_image(empty)


class TestCorruptImageInAFolder:
    @pytest.fixture
    def folder_with_corrupt_image(self, tmp_path) -> Path:
        folder = tmp_path / "set"
        write_image(folder / "good1.jpg")
        write_image(folder / "good2.jpg")
        write_corrupt_jpg(folder / "broken.jpg")
        return folder

    def test_valid_images_are_predicted_and_corrupt_one_is_named_in_a_warning(
        self, detector, folder_with_corrupt_image, tmp_path, caplog
    ):
        with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
            summary = run_inference(detector, folder_with_corrupt_image, tmp_path / "out")
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "broken.jpg" in r.getMessage()]
        assert warnings
        images = {row["image"] for row in read_rows(tmp_path / "out" / "predictions.csv")}
        assert images == {"good1.jpg", "good2.jpg"}
        assert summary["n_images"] == 2

    def test_summary_reports_one_skipped_file(self, detector, folder_with_corrupt_image, tmp_path):
        summary = run_inference(detector, folder_with_corrupt_image, tmp_path / "out")
        assert summary["n_skipped"] == 1
        assert summary["skipped"] == ["broken.jpg"]
        assert read_summary(tmp_path / "out")["n_skipped"] == 1

    def test_corrupt_file_is_never_passed_to_the_detector(self, detector, folder_with_corrupt_image, tmp_path):
        run_inference(detector, folder_with_corrupt_image, tmp_path / "out")
        assert "broken.jpg" not in {path.name for path in detector.seen}


class TestRejectInvalidInputs:
    def test_missing_source_names_the_path(self, detector, tmp_path):
        with pytest.raises(FileNotFoundError, match="absent_images"):
            run_inference(detector, tmp_path / "absent_images", tmp_path / "out")

    def test_non_image_files_are_not_sent_to_the_detector(self, detector, mixed_folder, tmp_path):
        run_inference(detector, mixed_folder, tmp_path / "out")
        assert all(path.suffix.lower() in IMAGE_SUFFIXES for path in detector.seen)


class TestAnnotatedOutputDoesNotTouchInputs:
    def test_annotated_copies_are_written_and_inputs_are_unchanged(self, detector, mixed_folder, tmp_path):
        before = {path.name: path.read_bytes() for path in mixed_folder.iterdir() if path.is_file()}
        out_dir = tmp_path / "out"
        run_inference(detector, mixed_folder, out_dir, save_annotated=True)
        for name in ("a.jpg", "B.JPG", "c.png", "d.jpeg"):
            assert (out_dir / "annotated" / name).is_file(), name
        after = {path.name: path.read_bytes() for path in mixed_folder.iterdir() if path.is_file()}
        assert after == before

    def test_annotated_copy_keeps_the_image_size(self, detector, tmp_path):
        source = write_image(tmp_path / "egg.jpg")
        run_inference(detector, source, tmp_path / "out", save_annotated=True)
        with Image.open(tmp_path / "out" / "annotated" / "egg.jpg") as annotated:
            assert annotated.size == (IMAGE_WIDTH, IMAGE_HEIGHT)

    def test_no_annotated_folder_by_default(self, detector, tmp_path):
        run_inference(detector, write_image(tmp_path / "egg.jpg"), tmp_path / "out")
        assert not (tmp_path / "out" / "annotated").exists()


class TestDefaultPredictDir:
    @pytest.mark.parametrize(
        "source,expected",
        [
            (Path("data/challenge"), Path("reports/predict/challenge")),
            (Path("images/sample.jpg"), Path("reports/predict/sample")),
        ],
        ids=["folder_name", "file_stem"],
    )
    def test_named_after_the_source(self, source, expected):
        assert default_predict_dir(source) == expected


class TestPredictCommand:
    def test_missing_weights_exit_with_code_1(self, tmp_path):
        folder = tmp_path / "set"
        write_image(folder / "one.jpg")
        exit_code = main(
            ["predict", "--weights", str(tmp_path / "missing.pt"), "--source", str(folder),
             "--out", str(tmp_path / "out")]
        )
        assert exit_code == 1

    def test_missing_source_exits_with_code_1(self, tmp_path, monkeypatch):
        monkeypatch.setattr("parasite_eggs.inference.YoloDetector", lambda weights, device="0": FakeDetector())
        exit_code = main(
            ["predict", "--weights", str(tmp_path / "best.pt"), "--source", str(tmp_path / "nothing"),
             "--out", str(tmp_path / "out")]
        )
        assert exit_code == 1

    def test_successful_run_writes_predictions_and_exits_0(self, mixed_folder, tmp_path, monkeypatch):
        monkeypatch.setattr("parasite_eggs.inference.YoloDetector", lambda weights, device="0": FakeDetector())
        out_dir = tmp_path / "out"
        exit_code = main(
            ["predict", "--weights", str(tmp_path / "best.pt"), "--source", str(mixed_folder),
             "--out", str(out_dir), "--conf", "0.5", "--save-annotated"]
        )
        assert exit_code == 0
        assert {row["image"] for row in read_rows(out_dir / "predictions.csv")} == {"a.jpg", "B.JPG", "c.png", "d.jpeg"}
        assert read_summary(out_dir)["conf_threshold"] == 0.5
        assert (out_dir / "annotated" / "a.jpg").is_file()
