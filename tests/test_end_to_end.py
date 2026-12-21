"""End-to-end test: prepare -> analyze -> train (smoke) -> evaluate -> predict.

Drives the public CLI on a tiny synthetic archive to prove the stages connect
across module boundaries on the real GPU. Skipped when CUDA is unavailable.
"""

import csv
import json
from pathlib import Path

import pytest
import torch

from parasite_eggs.__main__ import main
from parasite_eggs.evaluation import REPORT_FILES
from parasite_eggs.inference import PREDICTION_COLUMNS

EXPECTED_TEST_IMAGES = 33
TRAIN_IMAGE_SIZE = "64"
RUN_NAME = "e2e"


def skip_unless_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available on this machine")


def test_skip_helper_skips_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(pytest.skip.Exception):
        skip_unless_cuda()


def test_skip_helper_passes_with_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    skip_unless_cuda()


@pytest.mark.gpu
def test_pipeline_connects_from_archive_to_predictions(tmp_path, monkeypatch, make_coco_zip):
    skip_unless_cuda()
    archive = make_coco_zip(tmp_path / "archive")
    data = tmp_path / "data"
    analysis = tmp_path / "analysis"
    eval_dir = tmp_path / "eval"
    predictions = tmp_path / "pred"

    assert main(["prepare", "--archive", str(archive), "--out", str(data), "--workers", "1"]) == 0

    assert main(["analyze", "--data", str(data), "--out", str(analysis)]) == 0
    assert (analysis / "class_histogram.png").is_file()
    assert (analysis / "summary.json").is_file()

    monkeypatch.chdir(tmp_path)
    train_args = [
        "train", "--smoke", "--data", str(data / "dataset.yaml"), "--imgsz", TRAIN_IMAGE_SIZE,
        "--batch", "4", "--workers", "0", "--name", RUN_NAME, "--epochs", "1",
    ]
    assert main(train_args) == 0
    run_dirs = sorted((tmp_path / "runs" / "detect").glob(f"{RUN_NAME}*"))
    assert run_dirs, "training run folder not created under tmp_path"
    best = run_dirs[-1] / "weights" / "best.pt"
    assert best.is_file()
    run_config = json.loads((run_dirs[-1] / "run_config.json").read_text(encoding="utf-8"))
    assert run_config["pretrained"] is False

    evaluate_args = ["evaluate", "--weights", str(best), "--data", str(data / "dataset.yaml"), "--out", str(eval_dir)]
    assert main(evaluate_args) == 0
    for report_file in REPORT_FILES:
        assert (eval_dir / report_file).is_file(), report_file
    metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["split"] == "test"
    assert metrics["n_images"] == EXPECTED_TEST_IMAGES
    assert "RTX 4070" in metrics["device"]

    test_images = data / "images" / "test"
    predict_args = [
        "predict", "--weights", str(best), "--source", str(test_images),
        "--out", str(predictions), "--conf", "0.0",
    ]
    assert main(predict_args) == 0
    with (predictions / "predictions.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        covered = {Path(row[0]).name for row in reader}
    assert tuple(header) == PREDICTION_COLUMNS
    expected_names = {path.name for path in test_images.iterdir()}
    assert len(expected_names) == EXPECTED_TEST_IMAGES
    assert expected_names <= covered
