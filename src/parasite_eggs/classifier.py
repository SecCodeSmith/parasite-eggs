"""ResNet-18 species classifier baseline: one species label per image, same report layout as the detectors."""

from __future__ import annotations

import csv
import logging
import random
import shutil
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision
import yaml
from PIL import Image

from parasite_eggs.dataset import majority_class
from parasite_eggs.detections import ImageLevelMetrics, image_level_metrics
from parasite_eggs.evaluation import (
    ClassMismatchError,
    default_eval_dir,
    load_dataset,
    read_label_file,
    require_same_classes,
    resolutions,
    split_images,
    write_confusion_csv,
    write_confusion_png,
    write_per_class_csv,
)
from parasite_eggs.gpu import GpuInfo, GpuUnavailableError, device_name, require_cuda
from parasite_eggs.training import (
    ENVIRONMENT_FILE,
    RUN_CONFIG_FILE,
    RUN_DATASET_FILE,
    environment_report,
    sha256_of,
    write_json,
)

logger = logging.getLogger("parasite_eggs.classifier")

ARCH_RESNET18 = "resnet18"
SUPPORTED_ARCHITECTURES: tuple[str, ...] = (ARCH_RESNET18,)
PAD_COLOR = 114
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
FLIP_PROBABILITY = 0.5
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "resnet18_baseline.yaml"
RESULTS_COLUMNS = ("epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1", "seconds")
CLASSIFIER_REPORT_FILES = ("metrics.json", "per_class.csv", "confusion_matrix.csv", "confusion_matrix.png", "report.md")
SPEED_IMAGES = 100
SPEED_WARMUP_PASSES = 5
CHECKPOINT_KEYS = ("state_dict", "class_names", "imgsz", "arch", "epoch")
MAX_CHECKPOINT_IMGSZ = 1280
CPU_DEVICE = "cpu"
RESULTS_FILE = "results.csv"
WEIGHTS_DIR = "weights"
BEST_CHECKPOINT = "best.pt"
LAST_CHECKPOINT = "last.pt"
MILLISECONDS_PER_SECOND = 1000.0
DEFAULT_EVAL_BATCH = 32
RGB_CHANNELS = 3
VALIDATION_MAX_WORKERS = 2
RESNET_FEATURES = 512


class EmptyLabelError(ValueError):
    """A label file is missing or holds no boxes, so the image has no species."""


class CheckpointError(ValueError):
    """A classifier checkpoint is unreadable, unsafe or does not describe a supported model."""


@dataclass(frozen=True)
class ClassifierConfig:
    arch: str = ARCH_RESNET18
    weights: str | None = "IMAGENET1K_V1"
    imgsz: int = 448
    epochs: int = 15
    batch: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    seed: int = 42
    workers: int = 6
    device: str = "0"
    amp: bool = True
    data: str = "data/yolo/dataset.yaml"
    project: str = "runs/classify"
    name: str = "resnet18_baseline"


ModelFactory = Callable[[ClassifierConfig, int], torch.nn.Module]
LoaderFactory = Callable[[ClassifierConfig, str], Iterable[tuple[torch.Tensor, torch.Tensor]]]


def _require_supported_architecture(arch: str) -> None:
    if arch not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"Unsupported architecture {arch!r}. Supported: {', '.join(SUPPORTED_ARCHITECTURES)}")


def load_config(path: Path = DEFAULT_CONFIG_PATH, overrides: Mapping[str, object] | None = None) -> ClassifierConfig:
    values: dict[str, object] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    values.update({key: value for key, value in (overrides or {}).items() if value is not None})
    known = {field.name for field in fields(ClassifierConfig)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"Unknown classifier option(s): {', '.join(unknown)}. Known: {', '.join(sorted(known))}")
    config = ClassifierConfig(**values)
    _require_supported_architecture(config.arch)
    _require_valid_ranges(config)
    return config


def _require_valid_ranges(config: ClassifierConfig) -> None:
    if not isinstance(config.device, str):
        raise ValueError(f"device must be a string such as '0' or 'cpu', got {config.device!r}")
    for name in ("epochs", "batch", "imgsz"):
        if type(getattr(config, name)) is not int or getattr(config, name) < 1:
            raise ValueError(f"{name} must be an integer of at least 1, got {getattr(config, name)!r}")
    if type(config.workers) is not int or config.workers < 0:
        raise ValueError(f"workers must be an integer of at least 0, got {config.workers!r}")


# --------------------------------------------------------------------------- samples and labels


@dataclass(frozen=True)
class ClassifierSample:
    image: Path
    label: int


@dataclass(frozen=True)
class SampleList:
    samples: list[ClassifierSample]
    skipped_unlabelled: int


def image_label(label_file: Path) -> int:
    rows = read_label_file(label_file)
    if not rows:
        raise EmptyLabelError(f"No labelled boxes in {label_file}")
    return majority_class([row[0] for row in rows])


def _label_file(root: Path, split: str, image: Path) -> Path:
    return root / "labels" / split / f"{image.stem}.txt"


def build_samples(data_yaml: Path, split: str) -> SampleList:
    root, _ = load_dataset(Path(data_yaml))
    samples: list[ClassifierSample] = []
    skipped = 0
    for image in split_images(root, split):
        try:
            samples.append(ClassifierSample(image, image_label(_label_file(root, split, image))))
        except EmptyLabelError:
            skipped += 1
    if skipped:
        logger.warning("Skipped %d image(s) without labelled boxes in split '%s'", skipped, split)
    return SampleList(samples, skipped)


# --------------------------------------------------------------------------- preprocessing


@dataclass(frozen=True)
class LetterboxGeometry:
    scale: float
    new_width: int
    new_height: int
    pad_x: int
    pad_y: int


def letterbox_geometry(height: int, width: int, size: int) -> LetterboxGeometry:
    scale = size / max(height, width)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    return LetterboxGeometry(scale, new_width, new_height, (size - new_width) // 2, (size - new_height) // 2)


def require_rgb_uint8(image: np.ndarray) -> None:
    if image.ndim != 3 or image.shape[2] != RGB_CHANNELS or image.dtype != np.uint8:
        raise ValueError(f"Expected an HxWx3 uint8 RGB image, got shape {image.shape} and dtype {image.dtype}")


def letterbox(image: np.ndarray, size: int) -> np.ndarray:
    require_rgb_uint8(image)
    geometry = letterbox_geometry(image.shape[0], image.shape[1], size)
    resized = Image.fromarray(image).resize((geometry.new_width, geometry.new_height), Image.Resampling.BILINEAR)
    canvas = np.full((size, size, RGB_CHANNELS), PAD_COLOR, dtype=np.uint8)
    canvas[
        geometry.pad_y : geometry.pad_y + geometry.new_height,
        geometry.pad_x : geometry.pad_x + geometry.new_width,
    ] = np.asarray(resized)
    return canvas


def to_tensor(square_rgb: np.ndarray) -> torch.Tensor:
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    normalised = (square_rgb.astype(np.float32) / 255.0 - mean) / std
    return torch.from_numpy(np.ascontiguousarray(normalised.transpose(2, 0, 1)))


def preprocess(image: np.ndarray, size: int) -> torch.Tensor:
    return to_tensor(letterbox(image, size))


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        return np.asarray(opened.convert("RGB"), dtype=np.uint8)


def augment_flips(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    flipped = image
    if rng.random() < FLIP_PROBABILITY:
        flipped = np.flip(flipped, axis=1)
    if rng.random() < FLIP_PROBABILITY:
        flipped = np.flip(flipped, axis=0)
    return flipped.copy()


class EggImageDataset(torch.utils.data.Dataset):
    """Streams images from disk; the epoch lives in shared memory so persistent workers see ``set_epoch``."""

    def __init__(
        self, samples: Sequence[ClassifierSample], imgsz: int, *, augment: bool, seed: int = 42,
        skipped_unlabelled: int = 0,
    ) -> None:
        self._samples = list(samples)
        self._imgsz = imgsz
        self._augment = augment
        self._seed = seed
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.skipped_unlabelled = skipped_unlabelled

    def set_epoch(self, epoch: int) -> None:
        self._epoch.fill_(epoch)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self._samples[index]
        pixels = read_rgb(sample.image)
        if self._augment:
            pixels = augment_flips(pixels, np.random.default_rng([self._seed, int(self._epoch), index]))
        return preprocess(pixels, self._imgsz), sample.label


# --------------------------------------------------------------------------- model, loaders, devices


def build_model(config: ClassifierConfig, n_classes: int) -> torch.nn.Module:
    _require_supported_architecture(config.arch)
    model = torchvision.models.resnet18(weights=_resnet_weights(config.weights))
    model.fc = torch.nn.Linear(RESNET_FEATURES, n_classes)
    return model.eval()  # callers choose the mode: the training loop calls train(), inference needs eval


def _resnet_weights(name: str | None) -> torchvision.models.ResNet18_Weights | None:
    if name is None:
        return None
    valid = list(torchvision.models.ResNet18_Weights.__members__)
    if name not in valid:
        raise ValueError(f"Unknown ResNet-18 weights {name!r}. Valid names: {', '.join(valid)}")
    return torchvision.models.ResNet18_Weights[name]


def resolve_device(device: str) -> torch.device:
    if device == CPU_DEVICE:
        return torch.device(CPU_DEVICE)
    if device.isascii() and device.isdecimal():
        return torch.device(f"cuda:{int(device)}")
    raise ValueError(f"Device must be 'cpu' or a CUDA index such as '0', got {device!r}")


def ensure_device_available(device: str) -> GpuInfo | None:
    """GPU facts for a CUDA device, None for the CPU; raises GpuUnavailableError when CUDA is missing."""
    target = resolve_device(device)
    if target.type == CPU_DEVICE:
        return None
    info = require_cuda(target.index)
    if target.index >= torch.cuda.device_count():
        raise GpuUnavailableError(f"CUDA device {target.index} does not exist ({torch.cuda.device_count()} found)")
    return info


def make_loader(config: ClassifierConfig, split: str) -> torch.utils.data.DataLoader:
    listing = build_samples(Path(config.data), split)
    is_train = split == "train"
    dataset = EggImageDataset(
        listing.samples, config.imgsz, augment=is_train, seed=config.seed,
        skipped_unlabelled=listing.skipped_unlabelled,
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=config.batch,
        shuffle=is_train,
        num_workers=config.workers if is_train else min(config.workers, VALIDATION_MAX_WORKERS),
        persistent_workers=is_train and config.workers > 0,
        pin_memory=resolve_device(config.device).type == "cuda",
    )


# --------------------------------------------------------------------------- checkpoints


@dataclass(frozen=True)
class Checkpoint:
    state_dict: dict[str, torch.Tensor]
    class_names: list[str]
    imgsz: int
    arch: str
    epoch: int


@dataclass(frozen=True)
class LoadedClassifier:
    model: torch.nn.Module
    class_names: list[str]
    imgsz: int
    arch: str
    epoch: int


def save_checkpoint(
    path: Path, model: torch.nn.Module, class_names: Sequence[str], imgsz: int, arch: str, epoch: int
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    partial = path.with_name(path.name + ".partial")
    torch.save(
        {"state_dict": state, "class_names": list(class_names), "imgsz": imgsz, "arch": arch, "epoch": epoch},
        partial,
    )
    partial.replace(path)


def load_checkpoint(path: Path) -> Checkpoint:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Classifier weights not found: {path}")
    content = _load_plain_content(path)
    _validate_checkpoint(path, content)
    plain = {key: content[key] for key in CHECKPOINT_KEYS}
    plain["state_dict"] = dict(plain["state_dict"])  # drops attributes (e.g. _metadata) a pickle can attach
    return Checkpoint(**plain)


def _load_plain_content(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:  # torch signals unsafe or corrupt files with many unrelated types
        logger.debug("torch.load refused %s: %s", path, error)
        raise CheckpointError(
            f"{path} is not a safe classifier checkpoint: it is corrupt or holds objects other than "
            "tensors and plain data"
        ) from error


def _validate_checkpoint(path: Path, content: Any) -> None:
    if not isinstance(content, dict):
        raise CheckpointError(f"{path} is not a classifier checkpoint: expected a dict, got {type(content).__name__}")
    missing = [key for key in CHECKPOINT_KEYS if key not in content]
    if missing:
        raise CheckpointError(f"{path} is missing checkpoint key(s): {', '.join(missing)}")
    if content["arch"] not in SUPPORTED_ARCHITECTURES:
        raise CheckpointError(
            f"{path} names architecture {content['arch']!r}; supported: {', '.join(SUPPORTED_ARCHITECTURES)}"
        )
    _validate_field_types(path, content)


def _validate_field_types(path: Path, content: dict) -> None:
    names, imgsz = content["class_names"], content["imgsz"]
    if not (isinstance(names, list) and names and all(isinstance(name, str) for name in names)):
        raise CheckpointError(f"{path}: class_names must be a non-empty list of strings")
    if not (type(imgsz) is int and 0 < imgsz <= MAX_CHECKPOINT_IMGSZ):
        raise CheckpointError(f"{path}: imgsz must be an integer in 1..{MAX_CHECKPOINT_IMGSZ}, got {imgsz!r}")
    if type(content["epoch"]) is not int:
        raise CheckpointError(f"{path}: epoch must be an integer")
    state = content["state_dict"]
    if not (
        isinstance(state, dict)
        and all(isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items())
    ):
        raise CheckpointError(f"{path}: state_dict must map string names to tensors")



def _require_head_matches_classes(path: Path, checkpoint: Checkpoint) -> None:
    """Checked before building the model so a forged class list cannot make us allocate a huge head."""
    head = checkpoint.state_dict.get("fc.weight")
    expected = (len(checkpoint.class_names), RESNET_FEATURES)
    if head is None or tuple(head.shape) != expected:
        raise CheckpointError(f"{path}: fc.weight must have shape {expected} to match class_names")


def load_classifier(path: Path, device: str = CPU_DEVICE) -> LoadedClassifier:
    checkpoint = load_checkpoint(path)
    _require_head_matches_classes(path, checkpoint)
    model = build_model(
        ClassifierConfig(weights=None, imgsz=checkpoint.imgsz, arch=checkpoint.arch), len(checkpoint.class_names)
    )
    try:
        model.load_state_dict(checkpoint.state_dict)
    except RuntimeError as error:
        raise CheckpointError(f"{path} does not fit the {checkpoint.arch} architecture: {error}") from error
    return LoadedClassifier(
        model=model.to(resolve_device(device)).eval(),
        class_names=checkpoint.class_names,
        imgsz=checkpoint.imgsz,
        arch=checkpoint.arch,
        epoch=checkpoint.epoch,
    )


# --------------------------------------------------------------------------- training


def next_run_dir(project: Path, name: str) -> Path:
    if name != Path(name).name or name in ("", ".", ".."):
        raise ValueError(f"Run name must be a plain folder name, got {name!r}")
    candidate = project / name
    suffix = 2
    while candidate.exists():
        candidate = project / f"{name}{suffix}"
        suffix += 1
    return candidate


@dataclass(frozen=True)
class _Validation:
    loss: float
    truth: list[int]
    predicted: list[int]


def _mean_loss(total: float, count: int, phase: str) -> float:
    if count == 0:
        raise ValueError(f"The {phase} loader produced no samples")
    return total / count


class _EpochRunner:
    def __init__(self, model: torch.nn.Module, device: torch.device, *, amp: bool) -> None:
        self._model = model
        self._device = device
        self._amp = amp
        self._loss_fn = torch.nn.CrossEntropyLoss()

    def _forward_loss(self, images: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        images = images.to(self._device, non_blocking=True)
        labels = labels.to(self._device, non_blocking=True)
        with torch.autocast(device_type=self._device.type, enabled=self._amp):
            logits = self._model(images)
            return logits, self._loss_fn(logits, labels)

    def train(
        self, loader: Iterable, optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler
    ) -> float:
        self._model.train()
        total, count = 0.0, 0
        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            _, loss = self._forward_loss(images, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()) * len(labels)
            count += len(labels)
        return _mean_loss(total, count, "train")

    def validate(self, loader: Iterable) -> _Validation:
        self._model.eval()
        total, truth, predicted = 0.0, [], []
        with torch.no_grad():
            for images, labels in loader:
                logits, loss = self._forward_loss(images, labels)
                total += float(loss) * len(labels)
                truth.extend(labels.tolist())
                predicted.extend(logits.argmax(dim=1).tolist())
        return _Validation(_mean_loss(total, len(truth), "validation"), truth, predicted)


class _BestTracker:
    """Higher validation accuracy wins; equal accuracy is decided by the lower validation loss."""

    def __init__(self) -> None:
        self._best: tuple[float, float] | None = None

    def improves(self, accuracy: float, loss: float) -> bool:
        candidate = (accuracy, -loss)
        if self._best is not None and candidate <= self._best:
            return False
        self._best = candidate
        return True


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _announce_epoch(loader: Any, epoch: int) -> None:
    dataset = getattr(loader, "dataset", None)
    if hasattr(dataset, "set_epoch"):
        dataset.set_epoch(epoch)


def _fit(
    config: ClassifierConfig, model: torch.nn.Module, loaders: tuple[Iterable, Iterable], run_dir: Path,
    class_names: Sequence[str], device: torch.device,
) -> None:
    train_loader, val_loader = loaders
    use_amp = device.type == "cuda" and config.amp
    runner = _EpochRunner(model, device, amp=use_amp)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best = _BestTracker()
    with (run_dir / RESULTS_FILE).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(RESULTS_COLUMNS)
        for epoch in range(1, config.epochs + 1):
            started = time.perf_counter()
            _announce_epoch(train_loader, epoch)
            train_loss = runner.train(train_loader, optimizer, scaler)
            validation = runner.validate(val_loader)
            scheduler.step()
            metrics = image_level_metrics(validation.truth, validation.predicted, class_names)
            seconds = time.perf_counter() - started
            writer.writerow([epoch, train_loss, validation.loss, metrics.accuracy, metrics.macro_f1, seconds])
            handle.flush()
            is_best = best.improves(metrics.accuracy, validation.loss)
            _save_epoch_checkpoints(run_dir, model, class_names, config, epoch, is_best)
            logger.info(
                "epoch %d/%d train_loss %.4f val_loss %.4f val_accuracy %.4f val_macro_f1 %.4f (%.0fs)",
                epoch, config.epochs, train_loss, validation.loss, metrics.accuracy, metrics.macro_f1, seconds,
            )


def _save_epoch_checkpoints(
    run_dir: Path, model: torch.nn.Module, class_names: Sequence[str], config: ClassifierConfig, epoch: int,
    is_best: bool,
) -> None:
    for name in (LAST_CHECKPOINT, *((BEST_CHECKPOINT,) if is_best else ())):
        save_checkpoint(run_dir / WEIGHTS_DIR / name, model, class_names, config.imgsz, config.arch, epoch)


def train_baseline(
    config: ClassifierConfig, *, model_factory: ModelFactory | None = None,
    loader_factory: LoaderFactory | None = None,
) -> Path:
    data_yaml = Path(config.data)
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}. Run `prepare` first.")
    _, class_names = load_dataset(data_yaml)
    gpu = ensure_device_available(config.device)
    device = resolve_device(config.device)
    _seed_everything(config.seed)

    run_dir = next_run_dir(Path(config.project).resolve(), config.name)
    (run_dir / WEIGHTS_DIR).mkdir(parents=True)
    model = (model_factory or build_model)(config, len(class_names)).to(device)
    make = loader_factory or make_loader
    train_loader = make(config, "train")
    started = time.perf_counter()
    _fit(config, model, (train_loader, make(config, "val")), run_dir, class_names, device)
    seconds = time.perf_counter() - started
    _write_run_records(config, run_dir, data_yaml, gpu, _skipped_unlabelled(train_loader), seconds)
    logger.info("Training finished: %s", run_dir)
    return run_dir


def _skipped_unlabelled(train_loader: Any) -> int:
    return getattr(getattr(train_loader, "dataset", None), "skipped_unlabelled", 0)


def _write_run_records(
    config: ClassifierConfig, run_dir: Path, data_yaml: Path, gpu: GpuInfo | None, skipped: int, seconds: float
) -> None:
    write_json(
        run_dir / RUN_CONFIG_FILE,
        {
            **asdict(config),
            "pretrained": config.weights is not None,
            "skipped_unlabelled_images": skipped,
            "dataset_yaml_sha256": sha256_of(data_yaml),
            "wall_clock_seconds": round(seconds, 1),
        },
    )
    write_json(run_dir / ENVIRONMENT_FILE, environment_report(gpu))
    shutil.copyfile(data_yaml, run_dir / RUN_DATASET_FILE)


# --------------------------------------------------------------------------- evaluation


def predict_probabilities(
    loaded: LoadedClassifier, images: Sequence[np.ndarray], device: str = CPU_DEVICE, batch: int = DEFAULT_EVAL_BATCH
) -> np.ndarray:
    target = resolve_device(device)
    model = loaded.model.to(target).eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(images), batch):
            tensors = [preprocess(image, loaded.imgsz) for image in images[start : start + batch]]
            logits = model(torch.stack(tensors).to(target))
            chunks.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    if not chunks:
        return np.zeros((0, len(loaded.class_names)), dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


def predict_paths(
    loaded: LoadedClassifier, paths: Sequence[Path], device: str = CPU_DEVICE, batch: int = DEFAULT_EVAL_BATCH
) -> np.ndarray:
    chunks = [
        predict_probabilities(loaded, [read_rgb(path) for path in paths[start : start + batch]], device, batch)
        for start in range(0, len(paths), batch)
    ]
    return np.concatenate(chunks) if chunks else np.zeros((0, len(loaded.class_names)), dtype=np.float32)


def _synchronise(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure_inference_ms(loaded: LoadedClassifier, paths: Sequence[Path], device: str = CPU_DEVICE) -> float:
    target = resolve_device(device)
    model = loaded.model.to(target).eval()
    timed = list(paths[:SPEED_IMAGES])

    def batch_of_one(path: Path) -> torch.Tensor:
        return preprocess(read_rgb(path), loaded.imgsz).unsqueeze(0).to(target)

    elapsed = 0.0
    with torch.no_grad():
        warm_up = batch_of_one(timed[0])
        for _ in range(SPEED_WARMUP_PASSES):
            model(warm_up)
        for path in timed:
            tensor = batch_of_one(path)
            _synchronise(target)
            started = time.perf_counter()
            model(tensor)
            _synchronise(target)
            elapsed += time.perf_counter() - started
    return elapsed / len(timed) * MILLISECONDS_PER_SECOND


def default_baseline_eval_dir(weights: Path) -> Path:
    return default_eval_dir(weights)


def _truth_of(label_file: Path) -> int | None:
    try:
        return image_label(label_file)
    except EmptyLabelError:
        return None


def evaluate_classifier(
    loaded: LoadedClassifier, data_yaml: Path, out_dir: Path, *, weights_label: str, split: str = "test",
    device: str = CPU_DEVICE, batch: int = DEFAULT_EVAL_BATCH,
) -> dict:
    root, class_names = load_dataset(Path(data_yaml))
    require_same_classes(loaded.class_names, class_names)
    images = split_images(root, split)
    truth = {image: _truth_of(_label_file(root, split, image)) for image in images}
    labelled = [image for image in images if truth[image] is not None]
    predicted = predict_paths(loaded, labelled, device, batch).argmax(axis=1).tolist()
    image_metrics = image_level_metrics([truth[image] for image in labelled], predicted, class_names)
    correct = {image: truth[image] == guess for image, guess in zip(labelled, predicted, strict=True)}
    metrics = {
        "detector": loaded.arch,
        "weights": weights_label,
        "split": split,
        "n_images": len(images),
        "conf_threshold": None,
        "map50": None,
        "map50_95": None,
        "precision": None,
        "recall": None,
        "accuracy": image_metrics.accuracy,
        "macro_f1": image_metrics.macro_f1,
        "no_detection_rate": 0.0,
        "speed_ms": {"inference": measure_inference_ms(loaded, images, device)},
        "device": device_name(device),
        "per_class": _per_class(class_names, image_metrics),
        "per_group": _per_group(images, resolutions(root, images), correct),
    }
    _write_report(Path(out_dir), metrics, image_metrics)
    return metrics


def _per_class(class_names: Sequence[str], image_metrics: ImageLevelMetrics) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "precision": None, "recall": None, "map50": None, "map50_95": None,
            "image_precision": image_metrics.per_class[name]["precision"],
            "image_recall": image_metrics.per_class[name]["recall"],
            "image_f1": image_metrics.per_class[name]["f1"],
            "support": image_metrics.per_class[name]["support"],
        }
        for name in class_names
    }


def _per_group(images: Sequence[Path], resolution_of: Mapping[str, str], correct: Mapping[Path, bool]) -> list[dict]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for image in images:
        groups[resolution_of[image.name]].append(image)
    return [
        {
            "resolution": resolution,
            "n_images": len(members),
            "accuracy": _share_correct([correct[image] for image in members if image in correct]),
            "map50": None,
        }
        for resolution, members in sorted(groups.items())
    ]


def _share_correct(outcomes: Sequence[bool]) -> float:
    return sum(outcomes) / len(outcomes) if outcomes else 0.0


def _write_report(out_dir: Path, metrics: dict, image_metrics: ImageLevelMetrics) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "metrics.json", metrics)
    write_per_class_csv(out_dir / "per_class.csv", metrics)
    write_confusion_csv(out_dir / "confusion_matrix.csv", image_metrics)
    write_confusion_png(out_dir / "confusion_matrix.png", image_metrics)
    (out_dir / "report.md").write_text(_report_markdown(metrics), encoding="utf-8")


def _report_markdown(metrics: dict) -> str:
    lines = [
        f"# Evaluation of {metrics['detector']}", "",
        f"- weights: {metrics['weights']}",
        f"- split: {metrics['split']}",
        f"- images: {metrics['n_images']}", "",
        "## Image-level scores", "",
        "| metric | value |", "|---|---|",
        *(f"| {key} | {metrics[key]:.4f} |" for key in ("accuracy", "macro_f1", "no_detection_rate")),
        "", "## Per class", "",
        "| species | image precision | image recall | image F1 | support |", "|---|---|---|---|---|",
        *(
            f"| {name} | {row['image_precision']:.3f} | {row['image_recall']:.3f} | "
            f"{row['image_f1']:.3f} | {row['support']} |"
            for name, row in metrics["per_class"].items()
        ),
        "", "## By source resolution", "",
        "| resolution | images | accuracy |", "|---|---|---|",
        *(f"| {g['resolution']} | {g['n_images']} | {g['accuracy']:.3f} |" for g in metrics["per_group"]),
        "", f"## Speed (ms per image) on {metrics['device']}", "",
        "| stage | ms |", "|---|---|",
        *(f"| {stage} | {ms:.2f} |" for stage, ms in metrics["speed_ms"].items()),
        "", "## Charts", "", "![confusion matrix](confusion_matrix.png)", "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- command line


def run_evaluate_cli(args) -> int:
    out_dir = args.out if args.out is not None else default_baseline_eval_dir(args.weights)
    try:
        ensure_device_available(args.device)
        loaded = load_classifier(args.weights, args.device)
        metrics = evaluate_classifier(
            loaded, args.data, out_dir, weights_label=str(args.weights), split=args.split, device=args.device
        )
    except (FileNotFoundError, ClassMismatchError, CheckpointError, GpuUnavailableError) as error:
        logger.error("%s", error)
        return 1
    logger.info(
        "Evaluated %d %s images: accuracy %.3f, macro-F1 %.3f. Report in %s",
        metrics["n_images"], args.split, metrics["accuracy"], metrics["macro_f1"], out_dir,
    )
    return 0


def run_train_cli(args) -> int:
    overrides = {"device": args.device, "epochs": args.epochs, "name": args.name}
    try:
        config = load_config(args.config or DEFAULT_CONFIG_PATH, overrides)
        train_baseline(config)
    except (FileNotFoundError, GpuUnavailableError) as error:
        logger.error("%s", error)
        return 1
    return 0


def run_cli(args) -> int:
    handlers = {"train-baseline": run_train_cli, "evaluate-baseline": run_evaluate_cli}
    return handlers[args.command](args)
