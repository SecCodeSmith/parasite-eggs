"""YOLO training: from scratch (architecture YAML) or fine-tuned from a pretrained weights file."""

import hashlib
import json
import logging
import platform
import shutil
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

from parasite_eggs.gpu import GpuInfo, GpuUnavailableError, require_cuda

logger = logging.getLogger("parasite_eggs.training")

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "yolo_scratch.yaml"
CPU_DEVICE = "cpu"
SMOKE_EPOCHS = 1
SMOKE_FRACTION = 0.05
SMOKE_RUN_NAME = "smoke"
RUN_CONFIG_FILE = "run_config.json"
ENVIRONMENT_FILE = "environment.json"
RUN_DATASET_FILE = "dataset.yaml"
LAST_CHECKPOINT = Path("weights") / "last.pt"
ULTRALYTICS_ARGS_FILE = "args.yaml"
WEIGHTS_SUFFIX = ".pt"
CLI_OVERRIDE_FIELDS = ("model", "epochs", "patience", "imgsz", "batch", "workers", "cache", "device", "name", "seed")

YoloFactory = Callable[[str], Any]


@dataclass(frozen=True)
class TrainingConfig:
    model: str = "yolo26s.yaml"
    data: str = "data/yolo/dataset.yaml"
    epochs: int = 300
    patience: int = 50
    imgsz: int = 640
    batch: int = 16
    amp: bool = True
    cache: str | bool = "ram"
    workers: int = 8
    seed: int = 42
    deterministic: bool = True
    flipud: float = 0.5
    save_period: int = 10
    fraction: float = 1.0
    device: str = "0"
    project: str = "runs/detect"
    name: str = "yolo26s_scratch"
    pretrained: bool = False


def _reject_unknown_keys(keys: Mapping[str, object]) -> None:
    known = {field.name for field in fields(TrainingConfig)}
    unknown = sorted(set(keys) - known)
    if unknown:
        raise ValueError(f"Unknown training option(s): {', '.join(unknown)}. Known: {', '.join(sorted(known))}")


def _normalise_cache(value: object) -> object:
    if isinstance(value, str) and value.lower() == "false":
        return False
    return value


def _check_initialisation(model: str, pretrained: bool) -> None:
    loads_weights = model.endswith(WEIGHTS_SUFFIX)
    if pretrained and not loads_weights:
        raise ValueError(f"'pretrained: true' needs a weights file ({WEIGHTS_SUFFIX}) as model, got {model!r}.")
    if loads_weights and not pretrained:
        raise ValueError(
            f"Model {model!r} loads trained weights, so the run would not be from scratch: "
            "use an architecture YAML or set 'pretrained: true'."
        )


def load_config(path: Path = DEFAULT_CONFIG_PATH, overrides: Mapping[str, object] | None = None) -> TrainingConfig:
    values: dict[str, object] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    values.update({key: value for key, value in (overrides or {}).items() if value is not None})
    _reject_unknown_keys(values)
    _check_initialisation(str(values.get("model", TrainingConfig.model)), bool(values.get("pretrained", False)))
    if "cache" in values:
        values["cache"] = _normalise_cache(values["cache"])
    return TrainingConfig(**values)


def apply_smoke(config: TrainingConfig) -> TrainingConfig:
    return replace(config, epochs=SMOKE_EPOCHS, fraction=SMOKE_FRACTION, cache=False)


def ultralytics_train_kwargs(config: TrainingConfig) -> dict[str, Any]:
    kwargs = asdict(config)
    del kwargs["model"]
    kwargs["exist_ok"] = False
    return kwargs


def disable_ultralytics_sync() -> None:
    from ultralytics import settings

    settings.update({"sync": False})


def _default_yolo_factory(spec: str) -> Any:
    from ultralytics import YOLO

    return YOLO(spec)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pretrained_weights_sha256(config: TrainingConfig) -> str | None:
    weights = Path(config.model)
    if not config.pretrained or not weights.is_file():
        return None
    return sha256_of(weights)


def environment_report(gpu: GpuInfo | None) -> dict[str, Any]:
    import torch
    import ultralytics

    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "ultralytics": ultralytics.__version__,
        "gpu_name": gpu.name if gpu else None,
        "gpu_vram_gb": round(gpu.total_vram_gb, 2) if gpu else None,
    }


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _check_gpu(device: str) -> GpuInfo | None:
    if device == CPU_DEVICE:
        return None
    return require_cuda(int(device))


def _absolute_project(config: TrainingConfig) -> str:
    # Ultralytics nests a relative project under its own runs/<task> directory.
    return str(Path(config.project).resolve())


def train(config: TrainingConfig, *, yolo_factory: YoloFactory | None = None) -> Path:
    data_yaml = Path(config.data)
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}. Run `prepare` first.")
    gpu = _check_gpu(config.device)
    disable_ultralytics_sync()

    model = (yolo_factory or _default_yolo_factory)(config.model)
    started = time.perf_counter()
    model.train(**{**ultralytics_train_kwargs(config), "project": _absolute_project(config)})
    wall_clock_seconds = time.perf_counter() - started

    run_dir = Path(model.trainer.save_dir)
    write_json(
        run_dir / RUN_CONFIG_FILE,
        {
            **asdict(config),
            "pretrained_weights_sha256": _pretrained_weights_sha256(config),
            "dataset_yaml_sha256": sha256_of(data_yaml),
            "wall_clock_seconds": round(wall_clock_seconds, 1),
        },
    )
    write_json(run_dir / ENVIRONMENT_FILE, environment_report(gpu))
    shutil.copyfile(data_yaml, run_dir / RUN_DATASET_FILE)
    logger.info("Training finished: %s", run_dir)
    return run_dir


def _original_device(run_dir: Path) -> str | None:
    run_config = run_dir / RUN_CONFIG_FILE
    if not run_config.is_file():
        return None
    return json.loads(run_config.read_text(encoding="utf-8")).get("device")


def resume(run_dir: Path, *, yolo_factory: YoloFactory | None = None) -> Path:
    last = run_dir / LAST_CHECKPOINT
    if not last.is_file():
        raise FileNotFoundError(f"Cannot resume: checkpoint not found: {last}")
    # Read before training: a resumed Ultralytics trainer rewrites args.yaml with model=last.pt.
    original_settings = _original_training_settings(run_dir)
    device = _original_device(run_dir) or original_settings.get("device")
    gpu = _check_gpu(str(device)) if device is not None else None
    disable_ultralytics_sync()
    started = time.perf_counter()
    (yolo_factory or _default_yolo_factory)(str(last)).train(resume=True)
    _record_resumed_run(run_dir, original_settings, time.perf_counter() - started, gpu)
    return run_dir


def _original_training_settings(run_dir: Path) -> dict[str, Any]:
    args_file = run_dir / ULTRALYTICS_ARGS_FILE
    if not args_file.is_file():
        return {}
    args = yaml.safe_load(args_file.read_text(encoding="utf-8")) or {}
    known = {field.name for field in fields(TrainingConfig)}
    return {key: value for key, value in args.items() if key in known}


def _record_resumed_run(
    run_dir: Path, original_settings: Mapping[str, Any], seconds: float, gpu: GpuInfo | None
) -> None:
    run_config_file = run_dir / RUN_CONFIG_FILE
    if run_config_file.is_file():
        run_config = json.loads(run_config_file.read_text(encoding="utf-8"))
    else:
        run_config = {"pretrained": False, **original_settings}
    run_config["wall_clock_seconds"] = round(float(run_config.get("wall_clock_seconds", 0.0)) + seconds, 1)
    run_config["resumed"] = True
    write_json(run_config_file, run_config)
    write_json(run_dir / ENVIRONMENT_FILE, environment_report(gpu))
    data_yaml = Path(str(run_config.get("data", "")))
    if data_yaml.is_file():
        shutil.copyfile(data_yaml, run_dir / RUN_DATASET_FILE)


def _overrides_from_args(args) -> dict[str, object]:
    overrides = {field: getattr(args, field) for field in CLI_OVERRIDE_FIELDS}
    overrides["data"] = None if args.data is None else str(args.data)
    return overrides


def run_cli(args) -> int:
    try:
        if args.resume is not None:
            resume(args.resume)
            return 0
        config_path = args.config or DEFAULT_CONFIG_PATH
        config = load_config(config_path, _overrides_from_args(args))
        if args.smoke:
            config = apply_smoke(config)
            if args.name is None:
                config = replace(config, name=SMOKE_RUN_NAME)
        train(config)
    except GpuUnavailableError as error:
        logger.error("%s", error)
        return 1
    return 0
