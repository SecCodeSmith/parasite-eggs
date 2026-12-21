"""Compare evaluated variants side by side and apply the pre-registered selection rule."""

from __future__ import annotations

import csv
import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from parasite_eggs.plotting import new_figure, save_figure

logger = logging.getLogger("parasite_eggs.compare")

PRIMARY_METRIC = "map50_95"
TIE_MARGIN = 0.005
TIE_EPSILON = 1e-9
CURVE_COLUMN = "metrics/mAP50-95(B)"
EPOCH_COLUMN = "epoch"
SELECTION_RULE = (
    "Primary metric: test mAP@0.5:0.95 among detectors. Detectors within 0.005 of the best value are tied; "
    "ties are broken by higher image-level species accuracy, then by lower inference latency, then by name. "
    "The classifier baseline is compared on species accuracy and macro-F1 only and cannot win."
)
COMPARISON_FILES = ("comparison.json", "comparison.md", "comparison.png", "learning_curves.png")
TASK_DETECTOR, TASK_CLASSIFIER = "detector", "classifier"
INIT_SCRATCH, INIT_COCO, INIT_IMAGENET, INIT_UNKNOWN = "scratch", "COCO-pretrained", "ImageNet-pretrained", "unknown"
REQUIRED_METRICS_KEYS = (
    "detector", "split", "n_images", "map50", "map50_95", "accuracy", "macro_f1", "no_detection_rate", "speed_ms",
)
METRICS_FILE = "metrics.json"
NUMERIC_METRICS_KEYS = ("n_images", "map50", "map50_95", "accuracy", "macro_f1", "no_detection_rate")
RUN_CONFIG_FILE = "run_config.json"
RESULTS_FILE = "results.csv"
SECONDS_PER_HOUR = 3600
CHART_METRICS = (
    ("map50", "mAP@0.5"), ("map50_95", "mAP@0.5:0.95"), ("accuracy", "species accuracy"), ("macro_f1", "macro-F1"),
)
GROUP_WIDTH = 0.8
CHART_CEILING = 1.05
NO_VALUE = "-"
TABLE_HEADER = (
    "| model | task | init | mAP@0.5 | mAP@0.5:0.95 | species accuracy | macro-F1 | no-detection rate "
    "| inference ms/image | epochs | training h |"
)
NOTES = (
    "Inference ms/image is the model forward pass at batch size 1 (YOLO: the Ultralytics inference stage; "
    "classifier: a timed forward pass); pre- and post-processing are not included.",
    "The variants were trained with different epoch counts and learning-rate schedules; read the same-epoch "
    "table before attributing a difference to the architecture or the initialisation.",
    "The classifier answers a different task (one species per image) and is compared on species accuracy and "
    "macro-F1 only.",
)

Row = Mapping[str, Any]
Curve = Sequence[tuple[int, float]]


class CompareError(ValueError):
    """The inputs cannot be compared; the message names the file or folder and the problem."""


@dataclass(frozen=True)
class RunRecord:
    name: str
    run_config: dict
    epochs: int
    training_hours: float | None
    curve: list[tuple[int, float]] | None


@dataclass(frozen=True)
class Selection:
    winner: str
    decided_by: str
    tied: list[str]


# --------------------------------------------------------------------------- reading inputs


def load_evaluation(eval_dir: Path) -> dict:
    path = Path(eval_dir) / METRICS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation metrics not found: {path}")
    try:
        metrics = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise CompareError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(metrics, dict):
        raise CompareError(f"{path} must hold a JSON object")
    for key in REQUIRED_METRICS_KEYS:
        if key not in metrics:
            raise CompareError(f"{path} is missing the key '{key}'")
    _require_plain_numbers(path, metrics)
    return metrics


def _is_finite_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _require_plain_numbers(path: Path, metrics: Mapping) -> None:
    for key in NUMERIC_METRICS_KEYS:
        if metrics[key] is not None and not _is_finite_number(metrics[key]):
            raise CompareError(f"{path}: '{key}' must be a finite number or null, got {metrics[key]!r}")
    speed = metrics["speed_ms"]
    if not isinstance(speed, dict) or not all(_is_finite_number(value) for value in speed.values()):
        raise CompareError(f"{path}: 'speed_ms' must map stage names to finite numbers")


def _read_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Ultralytics pads header names and cells with spaces, so both are stripped."""
    try:
        with Path(path).open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = [name.strip() for name in next(reader, [])]
            rows = [dict(zip(header, (cell.strip() for cell in row), strict=False)) for row in reader if row]
    except (csv.Error, UnicodeDecodeError) as error:
        raise CompareError(f"{path} is not a readable CSV file: {error}") from error
    return header, rows


def _column(path: Path, header: Sequence[str], rows: Sequence[Mapping[str, str]], name: str, convert: Callable) -> list:
    if name not in header:
        raise CompareError(f"{path} has no column '{name}'")
    try:
        return [convert(row[name]) for row in rows]
    except (KeyError, ValueError) as error:
        raise CompareError(f"{path} has a missing or malformed value in column '{name}'") from error


def read_learning_curve(results_csv: Path) -> list[tuple[int, float]]:
    header, rows = _read_table(results_csv)
    epochs = _column(results_csv, header, rows, EPOCH_COLUMN, int)
    values = _column(results_csv, header, rows, CURVE_COLUMN, float)
    return list(zip(epochs, values, strict=True))


def _last_epoch(results_csv: Path) -> int:
    header, rows = _read_table(results_csv)
    epochs = _column(results_csv, header, rows, EPOCH_COLUMN, int)
    if not epochs:
        raise CompareError(f"{results_csv} has no epochs")
    return max(epochs)


def _read_run_config(path: Path) -> dict:
    try:
        run_config = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise CompareError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(run_config, dict):
        raise CompareError(f"{path} must hold a JSON object")
    return run_config


def load_run(run_dir: Path, task: str) -> RunRecord:
    run_dir = Path(run_dir)
    config_path = run_dir / RUN_CONFIG_FILE
    if not config_path.is_file():
        raise FileNotFoundError(f"Run configuration not found: {config_path}")
    run_config = _read_run_config(config_path)
    results = run_dir / RESULTS_FILE
    if not results.is_file():
        raise FileNotFoundError(f"Run results not found: {results}")
    seconds = run_config.get("wall_clock_seconds")
    if seconds is not None and not _is_finite_number(seconds):
        raise CompareError(f"{config_path}: 'wall_clock_seconds' must be a finite number")
    return RunRecord(
        name=run_dir.name,
        run_config=run_config,
        epochs=_last_epoch(results),
        training_hours=None if seconds is None else round(seconds / SECONDS_PER_HOUR, 2),
        curve=read_learning_curve(results) if task == TASK_DETECTOR else None,
    )


# --------------------------------------------------------------------------- rows and selection


def task_of(metrics: Mapping) -> str:
    return TASK_CLASSIFIER if metrics["map50_95"] is None else TASK_DETECTOR


def initialisation_of(task: str, run_config: Mapping[str, object] | None) -> str:
    if run_config is None:
        return INIT_UNKNOWN
    if not run_config.get("pretrained"):
        return INIT_SCRATCH
    return INIT_COCO if task == TASK_DETECTOR else INIT_IMAGENET


def build_row(name: str, metrics: Mapping, run: RunRecord | None) -> dict:
    task = task_of(metrics)
    return {
        "name": name,
        "task": task,
        "init": initialisation_of(task, None if run is None else run.run_config),
        "map50": metrics["map50"],
        "map50_95": metrics["map50_95"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "no_detection_rate": metrics["no_detection_rate"],
        "inference_ms": metrics["speed_ms"].get("inference"),
        "epochs": None if run is None else run.epochs,
        "training_hours": None if run is None else run.training_hours,
    }


def _latency(row: Row) -> float:
    return float("inf") if row["inference_ms"] is None else row["inference_ms"]


_TIE_BREAKS: tuple[tuple[str, Callable[[Row], Any]], ...] = (
    ("accuracy", lambda row: -row["accuracy"]),
    ("latency", _latency),
    ("name", lambda row: row["name"]),
)


def select_winner(rows: Sequence[Row]) -> Selection:
    detectors = [row for row in rows if row["task"] == TASK_DETECTOR]
    if not detectors:
        raise CompareError("No detector among the evaluations: a winner can only be chosen among detectors")
    best = max(row[PRIMARY_METRIC] for row in detectors)
    candidates = [row for row in detectors if row[PRIMARY_METRIC] >= best - TIE_MARGIN - TIE_EPSILON]
    tied = [row["name"] for row in candidates]
    decided_by = PRIMARY_METRIC
    for criterion, key in _TIE_BREAKS:
        if len(candidates) == 1:
            break
        lowest = min(key(row) for row in candidates)
        candidates = [row for row in candidates if key(row) == lowest]
        decided_by = criterion
    return Selection(winner=candidates[0]["name"], decided_by=decided_by, tied=tied)


def same_epoch_table(curves: Mapping[str, Curve]) -> dict | None:
    if len(curves) < 2:
        return None
    for name, curve in curves.items():
        if not curve:
            raise CompareError(f"The learning curve of {name} is empty")
    epoch = min(max(e for e, _ in curve) for curve in curves.values())
    rows = []
    for name, curve in curves.items():
        by_epoch = dict(curve)
        if epoch not in by_epoch:
            raise CompareError(f"The learning curve of {name} has no epoch {epoch}")
        rows.append({"name": name, "val_map50_95": by_epoch[epoch]})
    return {"epoch": epoch, "rows": rows}


# --------------------------------------------------------------------------- compare


def _load_evaluations(eval_dirs: Sequence[Path]) -> dict[str, dict]:
    evaluations: dict[str, dict] = {}
    for eval_dir in eval_dirs:
        name = Path(eval_dir).name
        if name in evaluations:
            raise CompareError(f"Two evaluation folders are named '{name}'; rename one so rows stay distinct")
        evaluations[name] = load_evaluation(eval_dir)
    return evaluations


def _common_scope(evaluations: Mapping[str, Mapping]) -> tuple[str, int]:
    (first_name, first), *others = evaluations.items()
    for name, metrics in others:
        if (metrics["split"], metrics["n_images"]) != (first["split"], first["n_images"]):
            raise CompareError(
                f"Evaluations cover different data: {first_name} is split '{first['split']}' with "
                f"{first['n_images']} images, {name} is split '{metrics['split']}' with {metrics['n_images']} images"
            )
    return first["split"], first["n_images"]


def _match_runs(run_dirs: Sequence[Path], evaluations: Mapping[str, Mapping]) -> dict[str, RunRecord]:
    runs: dict[str, RunRecord] = {}
    for run_dir in run_dirs:
        name = Path(run_dir).name
        if name not in evaluations:
            raise CompareError(f"Run folder {run_dir} matches no evaluation folder name ({', '.join(evaluations)})")
        if name in runs:
            raise CompareError(f"Two run folders are named '{name}'")
        runs[name] = load_run(run_dir, task_of(evaluations[name]))
    return runs


def compare(eval_dirs: Sequence[Path], run_dirs: Sequence[Path], out_dir: Path) -> dict:
    evaluations = _load_evaluations(eval_dirs)
    split, n_images = _common_scope(evaluations)
    runs = _match_runs(run_dirs, evaluations)
    rows = [build_row(name, metrics, runs.get(name)) for name, metrics in evaluations.items()]
    selection = select_winner(rows)
    curves = {
        row["name"]: runs[row["name"]].curve
        for row in rows
        if row["task"] == TASK_DETECTOR and row["name"] in runs and runs[row["name"]].curve
    }
    comparison = {
        "selection_rule": SELECTION_RULE,
        "primary_metric": PRIMARY_METRIC,
        "tie_margin": TIE_MARGIN,
        "split": split,
        "n_images": n_images,
        "winner": selection.winner,
        "decided_by": selection.decided_by,
        "tied": selection.tied,
        "rows": rows,
        "same_epoch": same_epoch_table(curves),
    }
    _write_outputs(Path(out_dir), comparison, curves)
    return comparison


# --------------------------------------------------------------------------- outputs


def _write_outputs(out_dir: Path, comparison: dict, curves: Mapping[str, Curve]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False), encoding="utf-8")
    (out_dir / "comparison.md").write_text(_markdown(comparison), encoding="utf-8")
    _write_comparison_chart(out_dir / "comparison.png", comparison["rows"])
    _write_learning_curves(out_dir / "learning_curves.png", curves)


def _cell(value: float | int | None, decimals: int = 4) -> str:
    if value is None:
        return NO_VALUE
    if isinstance(value, int):
        return str(value)
    return f"{value:.{decimals}f}"


def _result_line(row: Row) -> str:
    cells = [
        row["name"], row["task"], row["init"],
        _cell(row["map50"]), _cell(row["map50_95"]), _cell(row["accuracy"]), _cell(row["macro_f1"]),
        _cell(row["no_detection_rate"]), _cell(row["inference_ms"], 2), _cell(row["epochs"]),
        _cell(row["training_hours"], 2),
    ]
    return "| " + " | ".join(cells) + " |"


def _same_epoch_lines(same_epoch: Mapping | None) -> list[str]:
    if same_epoch is None:
        return ["Not available: fewer than two detector runs."]
    return [
        f"| model | val mAP@0.5:0.95 at epoch {same_epoch['epoch']} |",
        "|---|---|",
        *(f"| {row['name']} | {row['val_map50_95']:.4f} |" for row in same_epoch["rows"]),
    ]


def _markdown(comparison: Mapping) -> str:
    lines = [
        "# Variant comparison", "",
        "## Selection rule", "", SELECTION_RULE, "",
        "## Winner", "",
        f"**{comparison['winner']}**, decided by {comparison['decided_by']}.",
        f"Tied within {comparison['tie_margin']} of the best {comparison['primary_metric']}: "
        f"{', '.join(comparison['tied'])}.", "",
        "## Results", "",
        f"Split: {comparison['split']}, {comparison['n_images']} images.", "",
        TABLE_HEADER, "|" + "---|" * len(TABLE_HEADER.strip("|").split("|")),
        *(_result_line(row) for row in comparison["rows"]),
        "", "## Same-epoch comparison", "", *_same_epoch_lines(comparison["same_epoch"]),
        "", "## Notes", "", *(f"- {note}" for note in NOTES),
        "", "## Charts", "", "![comparison](comparison.png)", "", "![learning curves](learning_curves.png)", "",
    ]
    return "\n".join(lines)


def _write_comparison_chart(path: Path, rows: Sequence[Row]) -> None:
    fig, ax = new_figure(10.0, 5.5)
    bar_width = GROUP_WIDTH / len(CHART_METRICS)
    for index, (metric, label) in enumerate(CHART_METRICS):
        offset = (index - (len(CHART_METRICS) - 1) / 2) * bar_width
        present = [(position, row[metric]) for position, row in enumerate(rows) if row[metric] is not None]
        ax.bar([position + offset for position, _ in present], [value for _, value in present], bar_width, label=label)
    ax.set_xticks(range(len(rows)), [row["name"] for row in rows])
    ax.set_ylim(0, CHART_CEILING)
    ax.set_title("Variants on the same test split")
    ax.legend()
    save_figure(fig, path)


def _write_learning_curves(path: Path, curves: Mapping[str, Curve]) -> None:
    fig, ax = new_figure(9.0, 5.5)
    for name, curve in curves.items():
        ax.plot([epoch for epoch, _ in curve], [value for _, value in curve], label=name)
    if curves:
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation mAP@0.5:0.95")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "no learning curves", transform=ax.transAxes, ha="center", va="center")
    ax.set_title("Detector learning curves")
    save_figure(fig, path)


def run_cli(args) -> int:
    try:
        comparison = compare(args.eval, args.runs, args.out)
    except (CompareError, FileNotFoundError) as error:
        logger.error("%s", error)
        return 1
    logger.info(
        "Winner: %s (decided by %s). Report in %s", comparison["winner"], comparison["decided_by"], args.out
    )
    return 0
