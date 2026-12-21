"""Command-line entry point: ``python -m parasite_eggs <command>``.

Argument definitions live here; each command's behaviour lives in its module's
``run_cli(args) -> int``. Modules are imported lazily so ``--help`` and the
CPU-only commands do not pay for importing torch/ultralytics.
"""

import argparse
import importlib
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

DEFAULT_ARCHIVE = Path("Chula-ParasiteEgg-11.zip")
DEFAULT_DATA_DIR = Path("data/yolo")
DEFAULT_DATA_YAML = DEFAULT_DATA_DIR / "dataset.yaml"

COMMAND_MODULES: dict[str, str] = {
    "prepare": "parasite_eggs.dataset",
    "analyze": "parasite_eggs.analysis",
    "check-gpu": "parasite_eggs.gpu",
    "train": "parasite_eggs.training",
    "evaluate": "parasite_eggs.evaluation",
    "predict": "parasite_eggs.inference",
    "train-baseline": "parasite_eggs.classifier",
    "evaluate-baseline": "parasite_eggs.classifier",
    "compare": "parasite_eggs.compare",
    "explain": "parasite_eggs.xai",
    "serve": "parasite_eggs.webapp",
}


def _add_prepare(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("prepare", help="Convert the COCO archive into a YOLO train/val/test dataset.")
    p.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    p.add_argument("--out", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--max-side", type=int, default=1280, help="Cap for the written image's long side (px).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=None, help="Parallel image writers (default: CPU count, at most 16).")
    p.add_argument("--overwrite", action="store_true", help="Replace an existing output folder.")


def _add_analyze(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("analyze", help="Class histogram and dataset statistics.")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR, help="Prepared dataset folder.")
    p.add_argument("--out", type=Path, default=Path("reports/analysis"))
    p.add_argument("--imgsz", type=int, default=640, help="Training image size used for the small-object check.")


def _add_check_gpu(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("check-gpu", help="Report the CUDA GPU; fail if CUDA is unavailable.")
    p.add_argument("--device-index", type=int, default=0)


def _add_train(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("train", help="Train YOLO (from scratch by default) on the local GPU.")
    p.add_argument("--config", type=Path, default=None, help="Training config YAML (default: configs/yolo_scratch.yaml).")
    p.add_argument("--data", type=Path, default=None, help="Dataset YAML (overrides config).")
    p.add_argument("--model", default=None, help="Architecture YAML (scratch) or weights .pt with a pretrained config (overrides config).")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--batch", type=int, default=None, help="Batch size; -1 lets Ultralytics fit it to VRAM.")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--cache", default=None, help="ram | disk | false")
    p.add_argument("--device", default=None, help="CUDA index (default 0) or 'cpu' to opt in to CPU training.")
    p.add_argument("--name", default=None, help="Run name under runs/detect/.")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--smoke", action="store_true", help="1 epoch on 5%% of the data to check the setup.")
    p.add_argument("--resume", type=Path, default=None, metavar="RUN_DIR", help="Resume an interrupted run.")


def _add_evaluate(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("evaluate", help="Score trained weights on the held-out test split.")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    p.add_argument("--out", type=Path, default=None, help="Default: reports/eval/<run name>.")
    p.add_argument("--split", default="test", choices=("train", "val", "test"))
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for image-level species metrics.")
    p.add_argument("--device", default="0")


def _add_predict(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("predict", help="Detect eggs with species and confidence in new images.")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True, help="Image file or folder (non-recursive).")
    p.add_argument("--out", type=Path, default=None, help="Default: reports/predict/<source name>.")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--save-annotated", action="store_true")
    p.add_argument("--device", default="0")


def _add_train_baseline(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("train-baseline", help="Train the ResNet-18 species classifier baseline.")
    p.add_argument("--config", type=Path, default=None, help="Config YAML (default: configs/resnet18_baseline.yaml).")
    p.add_argument("--device", default=None, help="CUDA index (default 0) or 'cpu' to opt in to CPU training.")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--name", default=None, help="Run name under runs/classify/.")


def _add_evaluate_baseline(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("evaluate-baseline", help="Score the classifier baseline with the detector's report layout.")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    p.add_argument("--split", default="test", choices=("train", "val", "test"))
    p.add_argument("--out", type=Path, default=None, help="Default: reports/eval/<run name>.")
    p.add_argument("--device", default="0")


def _add_compare(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("compare", help="Compare evaluated variants and apply the pre-registered selection rule.")
    p.add_argument("--eval", type=Path, nargs="+", required=True, metavar="EVAL_DIR", help="Evaluation folders.")
    p.add_argument("--runs", type=Path, nargs="*", default=[], metavar="RUN_DIR", help="Run folders, matched to evaluations by folder name.")
    p.add_argument("--out", type=Path, default=Path("reports/compare"))


def _add_explain(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("explain", help="Occlusion maps for YOLO and Grad-CAM for the classifier baseline.")
    p.add_argument("--weights", type=Path, required=True, help="Detector weights.")
    p.add_argument("--baseline", type=Path, required=True, help="Classifier checkpoint.")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    p.add_argument("--split", default="test", choices=("train", "val", "test"))
    p.add_argument("--per-class", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path("reports/xai"))
    p.add_argument("--device", default="0")
    p.add_argument("--conf", type=float, default=0.25)


def _add_serve(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("serve", help="Local demo web page: detect, classify and explain one image at a time.")
    p.add_argument("--weights", type=Path, required=True, help="Detector weights.")
    p.add_argument("--baseline", type=Path, default=None, help="Optional classifier checkpoint (adds its opinion and Grad-CAM).")
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML, help="Dataset YAML for the test sample picker.")
    p.add_argument("--host", default="127.0.0.1", help="Bind address; keep the default, the app has no authentication.")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default="0")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m parasite_eggs", description=__doc__.splitlines()[0])
    parser.add_argument("-v", "--verbose", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for add in (
        _add_prepare, _add_analyze, _add_check_gpu, _add_train, _add_evaluate, _add_predict,
        _add_train_baseline, _add_evaluate_baseline, _add_compare, _add_explain, _add_serve,
    ):
        add(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    module = importlib.import_module(COMMAND_MODULES[args.command])
    return module.run_cli(args)


if __name__ == "__main__":
    sys.exit(main())
