"""Tests for parasite_eggs.compare (spec: variant-comparison, contract section 2).

Fixtures write ``eval/<name>/metrics.json`` and ``runs/<name>/{run_config.json, results.csv}`` under tmp_path;
detector ``results.csv`` files use Ultralytics' padded header and value cells. Modules are imported inside the
tests so a missing module fails each test on its own. Tolerance edge: 0.935 vs 0.930 differ by
0.005000000000000004 in floating point and must still tie (TIE_EPSILON).
"""

import importlib
import json
import logging
from argparse import Namespace
from pathlib import Path

import pytest
from PIL import Image

from parasite_eggs.__main__ import main

SPLIT = "test"
N_IMAGES = 1650
CURVE_COLUMN = "metrics/mAP50-95(B)"
PADDED_COLUMNS = ("epoch", "time", "train/box_loss", "metrics/precision(B)", CURVE_COLUMN, "val/box_loss")
COMPARISON_FILES = ("comparison.json", "comparison.md", "comparison.png", "learning_curves.png")
TABLE_HEADER = (
    "| model | task | init | mAP@0.5 | mAP@0.5:0.95 | species accuracy | macro-F1 | no-detection rate "
    "| inference ms/image | epochs | training h |"
)
ROW_KEYS = {"name", "task", "init", "map50", "map50_95", "accuracy", "macro_f1", "no_detection_rate",
            "inference_ms", "epochs", "training_hours"}
JSON_KEYS = {"selection_rule", "tie_margin", "winner", "decided_by", "split", "n_images", "rows", "same_epoch"}


def compare_module():
    return importlib.import_module("parasite_eggs.compare")


# --- fixture writers ---------------------------------------------------------------------------


def metrics_payload(*, map50_95: float | None, accuracy: float = 0.95, macro_f1: float = 0.9,
                    inference_ms: float = 3.0, split: str = SPLIT, n_images: int = N_IMAGES,
                    detector: str = "yolo") -> dict:
    detection = map50_95 is not None
    return {
        "detector": detector, "weights": "x/best.pt", "split": split, "n_images": n_images,
        "conf_threshold": 0.25 if detection else None,
        "map50": 0.97 if detection else None, "map50_95": map50_95,
        "precision": 0.9 if detection else None, "recall": 0.9 if detection else None,
        "accuracy": accuracy, "macro_f1": macro_f1, "no_detection_rate": 0.01 if detection else 0.0,
        "speed_ms": {"inference": inference_ms}, "device": "cpu", "per_class": {}, "per_group": [],
    }


def write_evaluation(root: Path, name: str, **kwargs) -> Path:
    folder = root / "eval" / name
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(json.dumps(metrics_payload(**kwargs)), encoding="utf-8")
    return folder


def write_padded_results_csv(path: Path, values: dict[int, float]) -> None:
    def cell(text) -> str:
        return f"{text!s:>22}"

    lines = [",".join(cell(column) for column in PADDED_COLUMNS)]
    for epoch, value in values.items():
        lines.append(",".join(cell(item) for item in (epoch, epoch * 10.5, 1.25, 0.9, value, 0.8)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_classifier_results_csv(path: Path, epochs: int) -> None:
    lines = ["epoch,train_loss,val_loss,val_accuracy,val_macro_f1,seconds"]
    lines += [f"{epoch},1.0,0.9,0.8,0.7,12.5" for epoch in range(1, epochs + 1)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_run(root: Path, name: str, *, epochs: int, pretrained: bool, wall_clock_seconds: float | None = 3600.0,
              classifier: bool = False, curve: dict[int, float] | None = None) -> Path:
    folder = root / "runs" / name
    folder.mkdir(parents=True)
    config: dict = {"pretrained": pretrained}
    if wall_clock_seconds is not None:
        config["wall_clock_seconds"] = wall_clock_seconds
    (folder / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    if classifier:
        write_classifier_results_csv(folder / "results.csv", epochs)
    else:
        write_padded_results_csv(folder / "results.csv", curve or {e: e / 100 for e in range(1, epochs + 1)})
    return folder


@pytest.fixture
def three_models(tmp_path):
    """scratch (70 epochs, 2 h), pretrained (30 epochs), classifier; returns (eval_dirs, run_dirs)."""
    evals = [
        write_evaluation(tmp_path, "yolo_scratch", map50_95=0.900, accuracy=0.95, inference_ms=3.0),
        write_evaluation(tmp_path, "yolo_pretrained", map50_95=0.936, accuracy=0.97, inference_ms=3.2),
        write_evaluation(tmp_path, "resnet18", map50_95=None, accuracy=0.98, macro_f1=0.96, inference_ms=1.5,
                         detector="resnet18"),
    ]
    runs = [
        write_run(tmp_path, "yolo_scratch", epochs=70, pretrained=False, wall_clock_seconds=7200),
        write_run(tmp_path, "yolo_pretrained", epochs=30, pretrained=True, wall_clock_seconds=3000,
                  curve={e: e / 50 for e in range(1, 31)}),
        write_run(tmp_path, "resnet18", epochs=15, pretrained=True, wall_clock_seconds=900, classifier=True),
    ]
    return evals, runs


def detector_row(name: str, map50_95: float, accuracy: float = 0.95, inference_ms: float | None = 3.0) -> dict:
    return {"name": name, "task": "detector", "map50_95": map50_95, "accuracy": accuracy,
            "inference_ms": inference_ms}


def classifier_row(name: str, accuracy: float) -> dict:
    return {"name": name, "task": "classifier", "map50_95": None, "accuracy": accuracy, "inference_ms": 1.0}


# --- load_evaluation -----------------------------------------------------------------------------


def test_load_evaluation_returns_the_metrics_json(tmp_path):
    folder = write_evaluation(tmp_path, "m", map50_95=0.9)
    assert compare_module().load_evaluation(folder)["map50_95"] == 0.9


# Scenario: Missing or malformed metrics
def test_load_evaluation_without_metrics_json_names_the_path(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="metrics.json"):
        compare_module().load_evaluation(tmp_path / "empty")


@pytest.mark.parametrize("key", ["detector", "split", "n_images", "map50", "map50_95", "accuracy", "macro_f1",
                                 "no_detection_rate", "speed_ms"])
def test_load_evaluation_with_a_missing_required_key_names_file_and_key(tmp_path, key):
    folder = write_evaluation(tmp_path, "m", map50_95=0.9)
    payload = json.loads((folder / "metrics.json").read_text())
    del payload[key]
    (folder / "metrics.json").write_text(json.dumps(payload))
    with pytest.raises(compare_module().CompareError) as excinfo:
        compare_module().load_evaluation(folder)
    assert "metrics.json" in str(excinfo.value)
    assert key in str(excinfo.value)


# --- read_learning_curve ---------------------------------------------------------------------------


# Scenario: Header names with spaces
def test_read_learning_curve_strips_padded_headers_and_returns_every_row(tmp_path):
    path = tmp_path / "results.csv"
    write_padded_results_csv(path, {1: 0.1, 2: 0.25, 3: 0.4})
    curve = compare_module().read_learning_curve(path)
    assert curve == [(1, 0.1), (2, 0.25), (3, 0.4)]
    assert all(isinstance(epoch, int) and isinstance(value, float) for epoch, value in curve)


# Scenario: Missing curve column
@pytest.mark.parametrize("missing", [CURVE_COLUMN, "epoch"])
def test_read_learning_curve_with_a_missing_column_names_file_and_column(tmp_path, missing):
    path = tmp_path / "results.csv"
    columns = [c for c in ("epoch", CURVE_COLUMN) if c != missing] + ["other"]
    path.write_text(",".join(columns) + "\n" + ",".join("1" for _ in columns) + "\n")
    with pytest.raises(compare_module().CompareError) as excinfo:
        compare_module().read_learning_curve(path)
    assert "results.csv" in str(excinfo.value)
    assert missing in str(excinfo.value)


def test_read_learning_curve_of_a_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        compare_module().read_learning_curve(tmp_path / "nope.csv")


# --- initialisation_of / build_row / load_run ------------------------------------------------------


@pytest.mark.parametrize(
    ("task", "run_config", "expected"),
    [
        ("detector", None, "unknown"),
        ("classifier", None, "unknown"),
        ("detector", {"pretrained": True}, "COCO-pretrained"),
        ("classifier", {"pretrained": True}, "ImageNet-pretrained"),
        ("detector", {"pretrained": False}, "scratch"),
        ("classifier", {"pretrained": False}, "scratch"),
        ("detector", {}, "scratch"),
    ],
)
# Scenario: Field definitions (initialisation)
def test_initialisation_of_covers_every_task_and_flag(task, run_config, expected):
    assert compare_module().initialisation_of(task, run_config) == expected


def test_build_row_of_a_detector_has_exactly_the_documented_keys():
    module = compare_module()
    run = module.RunRecord(name="d", run_config={"pretrained": True}, epochs=30, training_hours=1.5, curve=[(1, 0.1)])
    row = module.build_row("d", metrics_payload(map50_95=0.9, inference_ms=2.5), run)
    assert set(row) == ROW_KEYS
    assert (row["name"], row["task"], row["init"]) == ("d", "detector", "COCO-pretrained")
    assert (row["map50"], row["map50_95"], row["inference_ms"]) == (0.97, 0.9, 2.5)
    assert (row["epochs"], row["training_hours"]) == (30, 1.5)


def test_build_row_of_a_classifier_has_task_classifier_and_null_map_values():
    module = compare_module()
    row = module.build_row("c", metrics_payload(map50_95=None, detector="resnet18"), None)
    assert (row["task"], row["map50"], row["map50_95"]) == ("classifier", None, None)


# Scenario: Evaluation without a run folder (row level)
def test_build_row_without_a_run_has_unknown_init_and_null_epochs_and_hours():
    row = compare_module().build_row("d", metrics_payload(map50_95=0.9), None)
    assert (row["init"], row["epochs"], row["training_hours"]) == ("unknown", None, None)


def test_build_row_inference_ms_is_null_when_the_speed_key_is_missing():
    metrics = metrics_payload(map50_95=0.9)
    metrics["speed_ms"] = {}
    assert compare_module().build_row("d", metrics, None)["inference_ms"] is None


# Scenario: Epochs and hours come from the run folder
def test_load_run_reads_epochs_and_hours(tmp_path):
    folder = write_run(tmp_path, "r", epochs=70, pretrained=False, wall_clock_seconds=7200)
    run = compare_module().load_run(folder, "detector")
    assert (run.name, run.epochs, run.training_hours) == ("r", 70, 2.0)
    assert run.run_config["pretrained"] is False
    assert run.curve is not None
    assert run.curve[-1][0] == 70


def test_load_run_rounds_hours_to_two_decimals(tmp_path):
    folder = write_run(tmp_path, "r", epochs=3, pretrained=True, wall_clock_seconds=7300)
    assert compare_module().load_run(folder, "detector").training_hours == 2.03


def test_load_run_hours_are_null_without_wall_clock_seconds(tmp_path):
    folder = write_run(tmp_path, "r", epochs=3, pretrained=True, wall_clock_seconds=None)
    assert compare_module().load_run(folder, "detector").training_hours is None


def test_load_run_of_a_classifier_has_epochs_and_no_curve(tmp_path):
    folder = write_run(tmp_path, "c", epochs=15, pretrained=True, classifier=True)
    run = compare_module().load_run(folder, "classifier")
    assert (run.epochs, run.curve) == (15, None)


@pytest.mark.parametrize("missing", ["run_config.json", "results.csv"])
def test_load_run_with_a_missing_file_raises_file_not_found(tmp_path, missing):
    folder = write_run(tmp_path, "r", epochs=3, pretrained=True)
    (folder / missing).unlink()
    with pytest.raises(FileNotFoundError):
        compare_module().load_run(folder, "detector")


# --- select_winner -----------------------------------------------------------------------------------


# Scenario: Clear winner on the primary metric
def test_select_winner_clear_winner_decided_by_map50_95():
    selection = compare_module().select_winner([detector_row("a", 0.900), detector_row("b", 0.936)])
    assert (selection.winner, selection.decided_by, selection.tied) == ("b", "map50_95", ["b"])


# Scenario: Tie broken by accuracy
def test_select_winner_tie_broken_by_accuracy_even_when_the_map_is_lower():
    selection = compare_module().select_winner(
        [detector_row("a", 0.930, accuracy=0.980), detector_row("b", 0.9265, accuracy=0.990)]
    )
    assert (selection.winner, selection.decided_by, selection.tied) == ("b", "accuracy", ["a", "b"])


# Scenario: Tie on accuracy broken by latency
def test_select_winner_tie_on_accuracy_broken_by_latency():
    selection = compare_module().select_winner(
        [detector_row("slow", 0.930, inference_ms=4.0), detector_row("fast", 0.928, inference_ms=2.0)]
    )
    assert (selection.winner, selection.decided_by) == ("fast", "latency")


def test_select_winner_unknown_latency_loses_to_a_measured_one():
    selection = compare_module().select_winner(
        [detector_row("unmeasured", 0.93, inference_ms=None), detector_row("measured", 0.93, inference_ms=9.0)]
    )
    assert (selection.winner, selection.decided_by) == ("measured", "latency")


def test_select_winner_full_tie_goes_to_the_lowest_name():
    selection = compare_module().select_winner([detector_row("beta", 0.93), detector_row("alpha", 0.93)])
    assert (selection.winner, selection.decided_by, selection.tied) == ("alpha", "name", ["beta", "alpha"])


# Scenario: Difference of exactly 0.005 is a tie
def test_select_winner_difference_of_exactly_the_margin_is_a_tie():
    selection = compare_module().select_winner(
        [detector_row("a", 0.935, accuracy=0.95), detector_row("b", 0.930, accuracy=0.99)]
    )
    assert selection.tied == ["a", "b"]
    assert selection.winner == "b"


def test_select_winner_difference_above_the_margin_is_not_a_tie():
    selection = compare_module().select_winner(
        [detector_row("a", 0.936, accuracy=0.90), detector_row("b", 0.930, accuracy=0.99)]
    )
    assert (selection.winner, selection.decided_by, selection.tied) == ("a", "map50_95", ["a"])


def test_select_winner_tied_names_exclude_detectors_outside_the_margin_and_keep_row_order():
    selection = compare_module().select_winner(
        [detector_row("c", 0.934), detector_row("far", 0.900), detector_row("a", 0.936)]
    )
    assert selection.tied == ["c", "a"]


# Scenario: The classifier never wins
def test_select_winner_ignores_a_classifier_with_the_best_numbers():
    selection = compare_module().select_winner(
        [classifier_row("resnet", accuracy=0.999), detector_row("yolo", 0.5, accuracy=0.5)]
    )
    assert selection.winner == "yolo"
    assert "resnet" not in selection.tied


# Scenario: No detector to select
@pytest.mark.parametrize("rows", [[classifier_row("resnet", 0.9)], []])
def test_select_winner_without_a_detector_raises_compare_error(rows):
    with pytest.raises(compare_module().CompareError):
        compare_module().select_winner(rows)


# --- same_epoch_table ---------------------------------------------------------------------------------


@pytest.mark.parametrize("curves", [{}, {"only": [(1, 0.1), (2, 0.2)]}])
# Scenario: Single detector run
def test_same_epoch_table_is_none_for_fewer_than_two_curves(curves):
    assert compare_module().same_epoch_table(curves) is None


# Scenario: Same-epoch table
def test_same_epoch_table_uses_the_smallest_final_epoch_in_mapping_order():
    long_run = [(epoch, epoch / 100) for epoch in range(1, 71)]
    short_run = [(epoch, epoch / 50) for epoch in range(1, 31)]
    table = compare_module().same_epoch_table({"long": long_run, "short": short_run})
    assert table["epoch"] == 30
    assert [(row["name"], row["val_map50_95"]) for row in table["rows"]] == [("long", 0.3), ("short", 0.6)]


def test_same_epoch_table_with_a_curve_lacking_that_epoch_raises_compare_error_naming_both():
    curves = {"gappy": [(1, 0.1), (2, 0.2), (4, 0.4)], "complete": [(1, 0.1), (2, 0.2), (3, 0.3)]}
    with pytest.raises(compare_module().CompareError) as excinfo:
        compare_module().same_epoch_table(curves)
    assert "gappy" in str(excinfo.value)
    assert "3" in str(excinfo.value)


# --- compare() -------------------------------------------------------------------------------------------


# Scenario: Three models, one table
def test_compare_three_models_gives_three_rows_with_tasks_and_initialisations(three_models, tmp_path):
    evals, runs = three_models
    result = compare_module().compare(evals, runs, tmp_path / "out")
    rows = result["rows"]
    assert [row["name"] for row in rows] == ["yolo_scratch", "yolo_pretrained", "resnet18"]
    assert [row["task"] for row in rows] == ["detector", "detector", "classifier"]
    assert [row["init"] for row in rows] == ["scratch", "COCO-pretrained", "ImageNet-pretrained"]
    assert (rows[2]["map50"], rows[2]["map50_95"]) == (None, None)


# Scenario: Epochs and hours come from the run folder
def test_compare_row_shows_epochs_and_training_hours_of_the_run(three_models, tmp_path):
    evals, runs = three_models
    scratch = compare_module().compare(evals, runs, tmp_path / "out")["rows"][0]
    assert (scratch["epochs"], scratch["training_hours"]) == (70, 2.0)


# Scenario: Evaluation without a run folder
def test_compare_evaluation_without_a_run_folder_has_unknown_init_and_completes(three_models, tmp_path):
    evals, runs = three_models
    result = compare_module().compare(evals, runs[1:], tmp_path / "out")
    scratch = result["rows"][0]
    assert (scratch["init"], scratch["epochs"], scratch["training_hours"]) == ("unknown", None, None)
    assert (tmp_path / "out" / "comparison.json").is_file()


# Scenario: Mismatched evaluation splits
def test_compare_with_different_splits_raises_naming_both_and_writes_nothing(tmp_path):
    evals = [write_evaluation(tmp_path, "a", map50_95=0.9, split="test"),
             write_evaluation(tmp_path, "b", map50_95=0.9, split="val")]
    out = tmp_path / "out"
    with pytest.raises(compare_module().CompareError) as excinfo:
        compare_module().compare(evals, [], out)
    assert "test" in str(excinfo.value)
    assert "val" in str(excinfo.value)
    assert not out.exists() or not any(out.iterdir())


def test_compare_with_different_image_counts_raises_compare_error(tmp_path):
    evals = [write_evaluation(tmp_path, "a", map50_95=0.9, n_images=100),
             write_evaluation(tmp_path, "b", map50_95=0.9, n_images=101)]
    with pytest.raises(compare_module().CompareError):
        compare_module().compare(evals, [], tmp_path / "out")


# Scenario: Run folder without an evaluation
def test_compare_with_a_run_folder_matching_no_evaluation_names_the_run_folder(three_models, tmp_path):
    evals, runs = three_models
    stray = write_run(tmp_path, "stray_run", epochs=3, pretrained=True)
    with pytest.raises(compare_module().CompareError, match="stray_run"):
        compare_module().compare(evals, [*runs, stray], tmp_path / "out")


def test_compare_with_two_evaluations_of_the_same_name_raises_compare_error(tmp_path):
    first = write_evaluation(tmp_path / "one", "same", map50_95=0.9)
    second = write_evaluation(tmp_path / "two", "same", map50_95=0.8)
    with pytest.raises(compare_module().CompareError, match="same"):
        compare_module().compare([first, second], [], tmp_path / "out")


# Scenario: Files and winner
def test_compare_writes_the_four_files_and_the_json_keys(three_models, tmp_path):
    evals, runs = three_models
    out = tmp_path / "out"
    result = compare_module().compare(evals, runs, out)
    assert all((out / name).is_file() for name in COMPARISON_FILES)
    written = json.loads((out / "comparison.json").read_text())
    assert JSON_KEYS <= set(written)
    assert written == json.loads(json.dumps(result))
    assert (written["winner"], written["decided_by"], written["split"], written["n_images"]) == (
        "yolo_pretrained", "map50_95", SPLIT, N_IMAGES)
    assert (written["primary_metric"], written["tie_margin"]) == ("map50_95", 0.005)
    assert [row["name"] for row in written["rows"]] == ["yolo_scratch", "yolo_pretrained", "resnet18"]


def test_compare_png_files_open_as_images(three_models, tmp_path):
    evals, runs = three_models
    out = tmp_path / "out"
    compare_module().compare(evals, runs, out)
    for name in ("comparison.png", "learning_curves.png"):
        with Image.open(out / name) as image:
            image.verify()


def test_compare_md_contains_rule_winner_and_sections_in_order(three_models, tmp_path):
    module = compare_module()
    evals, runs = three_models
    out = tmp_path / "out"
    module.compare(evals, runs, out)
    text = (out / "comparison.md").read_text(encoding="utf-8")
    headings = ["# Variant comparison", "## Selection rule", "## Winner", "## Results",
                "## Same-epoch comparison", "## Notes"]
    positions = [text.index(heading) for heading in headings]
    assert positions == sorted(positions)
    assert module.SELECTION_RULE in text
    winner_section = text[text.index("## Winner"):text.index("## Results")]
    assert "yolo_pretrained" in winner_section
    assert "map50_95" in winner_section
    assert TABLE_HEADER in text
    assert "![comparison](comparison.png)" in text
    assert "![learning curves](learning_curves.png)" in text


# Scenario: Report names the rule and the deciding step
def test_compare_md_winner_section_lists_the_tied_names_and_decided_by(tmp_path):
    evals = [write_evaluation(tmp_path, "alpha_net", map50_95=0.930, accuracy=0.98),
             write_evaluation(tmp_path, "beta_net", map50_95=0.9265, accuracy=0.99)]
    out = tmp_path / "out"
    compare_module().compare(evals, [], out)
    text = (out / "comparison.md").read_text(encoding="utf-8")
    winner_section = text[text.index("## Winner"):text.index("## Results")]
    assert "accuracy" in winner_section
    assert "alpha_net" in winner_section and "beta_net" in winner_section
    assert json.loads((out / "comparison.json").read_text())["decided_by"] == "accuracy"


def test_compare_md_shows_null_values_as_dash_and_floats_to_four_decimals(three_models, tmp_path):
    evals, runs = three_models
    out = tmp_path / "out"
    compare_module().compare(evals, runs, out)
    lines = (out / "comparison.md").read_text(encoding="utf-8").splitlines()
    classifier_line = next(line for line in lines if line.startswith("| resnet18 "))
    assert " - " in classifier_line
    detector_line = next(line for line in lines if line.startswith("| yolo_pretrained "))
    assert "0.9360" in detector_line


# Scenario: Notes warn about what the numbers do not show
def test_compare_md_notes_warn_about_latency_scope_and_schedules(three_models, tmp_path):
    evals, runs = three_models
    out = tmp_path / "out"
    compare_module().compare(evals, runs, out)
    notes = (out / "comparison.md").read_text(encoding="utf-8").split("## Notes", 1)[1]
    for phrase in ("pre- and post-processing", "forward pass", "learning-rate schedules"):
        assert phrase in notes


# Scenario: Same-epoch table (report)
def test_compare_same_epoch_is_the_smallest_final_detector_epoch(three_models, tmp_path):
    evals, runs = three_models
    same_epoch = compare_module().compare(evals, runs, tmp_path / "out")["same_epoch"]
    assert same_epoch["epoch"] == 30
    assert [row["name"] for row in same_epoch["rows"]] == ["yolo_scratch", "yolo_pretrained"]
    assert [row["val_map50_95"] for row in same_epoch["rows"]] == [0.3, 0.6]


# Scenario: Single detector run
def test_compare_with_one_detector_run_has_null_same_epoch_and_still_draws_the_curve(tmp_path):
    evals = [write_evaluation(tmp_path, "solo", map50_95=0.9)]
    runs = [write_run(tmp_path, "solo", epochs=5, pretrained=False)]
    out = tmp_path / "out"
    result = compare_module().compare(evals, runs, out)
    assert result["same_epoch"] is None
    assert "Not available: fewer than two detector runs." in (out / "comparison.md").read_text(encoding="utf-8")
    with Image.open(out / "learning_curves.png") as image:
        image.verify()


def test_compare_without_any_curve_still_writes_the_learning_curves_chart(tmp_path):
    evals = [write_evaluation(tmp_path, "solo", map50_95=0.9)]
    out = tmp_path / "out"
    compare_module().compare(evals, [], out)
    with Image.open(out / "learning_curves.png") as image:
        image.verify()


def test_compare_only_classifiers_raises_compare_error(tmp_path):
    evals = [write_evaluation(tmp_path, "c", map50_95=None, detector="resnet18")]
    with pytest.raises(compare_module().CompareError):
        compare_module().compare(evals, [], tmp_path / "out")


# --- CLI ----------------------------------------------------------------------------------------------------


def cli_args(evals, runs, out) -> Namespace:
    return Namespace(command="compare", eval=list(evals), runs=list(runs), out=out)


# Scenario: CLI end to end
def test_run_cli_on_prepared_folders_returns_zero_and_writes_the_files(three_models, tmp_path):
    evals, runs = three_models
    out = tmp_path / "out"
    assert compare_module().run_cli(cli_args(evals, runs, out)) == 0
    assert all((out / name).is_file() for name in COMPARISON_FILES)


def test_main_compare_end_to_end_returns_zero(three_models, tmp_path):
    evals, runs = three_models
    out = tmp_path / "out"
    argv = ["compare", "--eval", *map(str, evals), "--runs", *map(str, runs), "--out", str(out)]
    assert main(argv) == 0
    assert (out / "comparison.json").is_file()


# Scenario: Missing evaluation folder
def test_run_cli_with_a_missing_evaluation_folder_returns_one_and_logs_it(tmp_path, caplog):
    missing = tmp_path / "eval" / "ghost"
    with caplog.at_level(logging.ERROR, logger="parasite_eggs.compare"):
        code = compare_module().run_cli(cli_args([missing], [], tmp_path / "out"))
    assert code == 1
    assert "ghost" in caplog.text


def test_run_cli_with_inconsistent_inputs_returns_one(tmp_path, caplog):
    evals = [write_evaluation(tmp_path, "a", map50_95=0.9, split="test"),
             write_evaluation(tmp_path, "b", map50_95=0.9, split="val")]
    with caplog.at_level(logging.ERROR, logger="parasite_eggs.compare"):
        assert compare_module().run_cli(cli_args(evals, [], tmp_path / "out")) == 1
    assert caplog.records


# Scenario: Subcommand is registered (compare)
def test_help_lists_compare(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "compare" in capsys.readouterr().out
