# Test contract: add-variants-baseline-xai

Binding interface between testers and implementers for this change. Specs (`specs/*/spec.md`) define behaviour; design.md gives the reasons; this file fixes names, signatures, file formats, CLI flags and test seams. It extends the contract of `add-parasite-egg-yolo-detection` (read that first; its sections 1-8 still hold unless this file says otherwise). Only the team leader changes this file.

Project root: `C:\Users\Kuba\Desktop\AI`. Package: `src/parasite_eggs/`. Interpreter: `.venv\Scripts\python.exe` (Python 3.13, torch 2.6.0+cu124, torchvision 0.21.0, ultralytics 8.4.216). Tests: `.venv/Scripts/python -m pytest`. Python 3.13, typed, **no new dependencies**. Tests never train for real, never download, never use the GPU (only the `gpu`-marked test may).

Leader-owned files (implementers and testers do not edit them): `pyproject.toml`, `src/parasite_eggs/__main__.py`, `src/parasite_eggs/plotting.py`. The leader adds the four CLI definitions of section 8 and the `COMMAND_MODULES` entries. Each `run_cli(args)` returns 0 on success, returns 1 with a logged message (logger `parasite_eggs.<module>`) for the exceptions its section lists, and lets every other exception propagate. Tests call `parasite_eggs.__main__.main([...])` or `run_cli` with an `argparse.Namespace`.

Logging: `logging.getLogger("parasite_eggs.<module>")`. No `print`.

---

## 0. Changes to existing modules (behaviour unchanged unless stated)

Pure renames (no test refers to the old names; the existing suites must stay green):
- `evaluation.py`: `_load_dataset` -> `load_dataset(data_yaml: Path) -> tuple[Path, list[str]]`; `_require_same_classes` -> `require_same_classes(detector_names, dataset_names) -> None` (raises `ClassMismatchError`); `_split_images` -> `split_images(root: Path, split: str) -> list[Path]`; `_resolutions` -> `resolutions(root: Path, images) -> dict[str, str]`; `_read_label_file` -> `read_label_file(path: Path) -> tuple[LabelRow, ...]`; `_write_per_class_csv` -> `write_per_class_csv(path: Path, metrics: dict) -> None`; `_write_confusion_csv` -> `write_confusion_csv(path: Path, image_metrics: ImageLevelMetrics) -> None`; `_write_confusion_png` -> `write_confusion_png(path: Path, image_metrics: ImageLevelMetrics) -> None`. `LabelRow` stays a public alias as is.
- `training.py`: `_environment` -> `environment_report(gpu: GpuInfo | None) -> dict[str, Any]`; `_sha256_of` -> `sha256_of(path: Path) -> str`; `_write_json` -> `write_json(path: Path, payload: Mapping[str, Any]) -> None`.

New / changed behaviour:
- `gpu.py`: `def device_name(device: str) -> str` returns `"cpu"` when `device == "cpu"` or CUDA is unavailable, else `torch.cuda.get_device_name(int(device))`. `YoloDetector.device_name()` returns `gpu.device_name(self._device)`.
- `yolo_adapter.py`: `YoloDetector.predict_arrays(self, images: Sequence[np.ndarray], conf: float) -> list[list[Detection]]` (section 6 below).
- `configs/resnet18_baseline.yaml`: exactly the `ClassifierConfig` defaults (section 1), YAML types as in the dataclass, `weights: IMAGENET1K_V1`, `device: "0"`.
- Already implemented by the leader (tests exist, do not rewrite): `training.load_config` pretrained rules, `ultralytics_train_kwargs` passes `pretrained`, `run_config.json` key `pretrained_weights_sha256`, `configs/yolo_pretrained.yaml`.

---

## 1. `classifier.py` (spec: baseline-classifier)

```python
ARCH_RESNET18 = "resnet18"
SUPPORTED_ARCHITECTURES: tuple[str, ...] = (ARCH_RESNET18,)
PAD_COLOR = 114
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
FLIP_PROBABILITY = 0.5
DEFAULT_CONFIG_PATH: Path   # <project root>/configs/resnet18_baseline.yaml via Path(__file__).resolve().parents[2]
RESULTS_COLUMNS = ("epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1", "seconds")
CLASSIFIER_REPORT_FILES = ("metrics.json", "per_class.csv", "confusion_matrix.csv", "confusion_matrix.png", "report.md")
SPEED_IMAGES = 100          # images timed by measure_inference_ms
SPEED_WARMUP_PASSES = 5
CHECKPOINT_KEYS = ("state_dict", "class_names", "imgsz", "arch", "epoch")

class EmptyLabelError(ValueError): ...    # message contains the label file path
class CheckpointError(ValueError): ...    # message names the file and the problem (missing key, arch, unsafe content)

@dataclass(frozen=True)
class ClassifierConfig:
    arch: str = "resnet18"
    weights: str | None = "IMAGENET1K_V1"     # None = random init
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

def load_config(path: Path = DEFAULT_CONFIG_PATH, overrides: Mapping[str, object] | None = None) -> ClassifierConfig
    # unknown keys (file or overrides) -> ValueError naming them (sorted, comma separated) and listing the known keys;
    # override values that are None are ignored (so `weights=None` cannot be set by override; use the file);
    # arch not in SUPPORTED_ARCHITECTURES -> ValueError naming it
```

**Samples and labels**
```python
@dataclass(frozen=True)
class ClassifierSample:
    image: Path
    label: int

@dataclass(frozen=True)
class SampleList:
    samples: list[ClassifierSample]       # sorted by image file name
    skipped_unlabelled: int

def image_label(label_file: Path) -> int
    # majority_class of the class ids of read_label_file(label_file); missing or empty file -> EmptyLabelError(path in message)
def build_samples(data_yaml: Path, split: str) -> SampleList
    # images from evaluation.split_images(root, split); label file = root/"labels"/split/f"{stem}.txt";
    # an EmptyLabelError for an image is caught: image skipped, counted, ONE logger.warning with the count after the loop
```

**Preprocessing**
```python
@dataclass(frozen=True)
class LetterboxGeometry:
    scale: float        # size / max(h, w)
    new_width: int      # max(1, round(w * scale))
    new_height: int     # max(1, round(h * scale))
    pad_x: int          # (size - new_width) // 2   (left padding)
    pad_y: int          # (size - new_height) // 2  (top padding)

def letterbox_geometry(height: int, width: int, size: int) -> LetterboxGeometry
def letterbox(image: np.ndarray, size: int) -> np.ndarray
    # HxWx3 uint8 RGB -> size x size x 3 uint8; Pillow BILINEAR resize to (new_width, new_height);
    # pasted at (pad_x, pad_y); rest = PAD_COLOR. Non-HxWx3-uint8 input -> ValueError.
    # (100 wide, 50 high, 64) -> geometry new 64x32, pad_y 16, pad_x 0
def to_tensor(square_rgb: np.ndarray) -> torch.Tensor
    # size x size x 3 uint8 -> float32 3 x size x size: /255, then (x - IMAGENET_MEAN) / IMAGENET_STD
def preprocess(image: np.ndarray, size: int) -> torch.Tensor      # to_tensor(letterbox(image, size))
def read_rgb(path: Path) -> np.ndarray                             # Pillow open, convert("RGB"), np.uint8 HxWx3
def augment_flips(image: np.ndarray, rng: np.random.Generator) -> np.ndarray
    # draws rng.random() < FLIP_PROBABILITY for horizontal FIRST, then for vertical; flips with np.flip; returns a copy

class EggImageDataset(torch.utils.data.Dataset):
    def __init__(self, samples: Sequence[ClassifierSample], imgsz: int, *, augment: bool, seed: int = 42) -> None
    def set_epoch(self, epoch: int) -> None            # stored; default 0
    def __len__(self) -> int
    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]
        # read_rgb -> (augment_flips with np.random.default_rng([seed, epoch, index]) if augment) -> preprocess -> (tensor, label)
```

**Model, factories, checkpoints**
```python
ModelFactory = Callable[[ClassifierConfig, int], torch.nn.Module]            # (config, n_classes)
LoaderFactory = Callable[[ClassifierConfig, str], Iterable[tuple[torch.Tensor, torch.Tensor]]]
    # (config, split) -> iterable of (images B x 3 x S x S float32, labels B int64). "train" shuffles/augments (and, for a real
    # DataLoader, supports set_epoch via the attribute `dataset`); other splits do not. Tests pass plain lists of batches.
def build_model(config: ClassifierConfig, n_classes: int) -> torch.nn.Module
    # default ModelFactory. torchvision resnet18(weights=ResNet18_Weights[config.weights] or None), fc replaced by Linear(512, n_classes).
    # unknown weights name -> ValueError listing the valid names; arch not supported -> ValueError.
def make_loader(config: ClassifierConfig, split: str) -> torch.utils.data.DataLoader
    # default LoaderFactory: build_samples + EggImageDataset(augment=(split == "train")), batch=config.batch,
    # shuffle=(split == "train"), num_workers=config.workers, persistent_workers=False, pin_memory only on CUDA.

@dataclass(frozen=True)
class Checkpoint:
    state_dict: dict[str, torch.Tensor]; class_names: list[str]; imgsz: int; arch: str; epoch: int
@dataclass(frozen=True)
class LoadedClassifier:
    model: torch.nn.Module          # eval mode, on the requested device
    class_names: list[str]; imgsz: int; arch: str; epoch: int

def save_checkpoint(path: Path, model: torch.nn.Module, class_names: Sequence[str], imgsz: int, arch: str, epoch: int) -> None
    # torch.save of a plain dict with exactly CHECKPOINT_KEYS; state_dict tensors moved to CPU; creates parent dirs
def load_checkpoint(path: Path) -> Checkpoint
    # missing file -> FileNotFoundError(path in message);
    # torch.load(path, map_location="cpu", weights_only=True) is the ONLY loader;
    # any exception from torch.load, a non-dict result, a missing key of CHECKPOINT_KEYS, or an arch not in SUPPORTED_ARCHITECTURES
    #   -> CheckpointError (message: path, and the key or arch). Embedded code NEVER runs.
def load_classifier(path: Path, device: str = "cpu") -> LoadedClassifier
    # load_checkpoint -> build model via build_model(ClassifierConfig(weights=None, imgsz=..., arch=...), len(class_names))
    # -> load_state_dict -> model.to(resolve_device(device)).eval(). A state_dict that does not fit -> CheckpointError.
def resolve_device(device: str) -> torch.device        # "cpu" -> cpu; digits -> torch.device(f"cuda:{n}"); anything else -> ValueError
```

**Training**
```python
def next_run_dir(project: Path, name: str) -> Path
    # project/name if it does not exist, else project/name2, name3, ... (first free); does not create it
def train_baseline(config: ClassifierConfig, *, model_factory: ModelFactory | None = None,
                   loader_factory: LoaderFactory | None = None) -> Path
```
Steps of `train_baseline`:
1. `Path(config.data)` missing -> `FileNotFoundError` naming it and the word `prepare`, before anything else. Class names from `evaluation.load_dataset(Path(config.data))`.
2. `config.device != "cpu"` -> `require_cuda(int(config.device))` (module-level name `require_cuda`, so tests can monkeypatch `parasite_eggs.classifier.require_cuda`); it raises `GpuUnavailableError` (from `gpu`) before any epoch. `gpu` info is passed to `environment_report`.
3. Seed `random`, `numpy`, `torch` with `config.seed`.
4. `model = (model_factory or build_model)(config, n_classes)`; loaders `(loader_factory or make_loader)(config, "train")` and `(config, "val")`. If the train loader has a `.dataset` with `set_epoch`, call it with the epoch number at each epoch start.
5. AdamW(lr, weight_decay), `CosineAnnealingLR(T_max=config.epochs)` stepped once per epoch, `CrossEntropyLoss`, `torch.amp.autocast("cuda")` + `GradScaler` only when device is CUDA and `config.amp`.
6. Per epoch (1-based): train; validate (`eval`, `no_grad`); `val_loss` = sample-weighted mean; `val_accuracy` and `val_macro_f1` from `image_level_metrics(truth, predicted, class_names)`; append one row to `results.csv` (header written once, flushed each epoch; floats not rounded to fewer than 6 decimals; `seconds` = epoch wall time); write `weights/last.pt` every epoch; write `weights/best.pt` when `val_accuracy` is higher than the best so far, or equal with a lower `val_loss`.
7. After the loop write `run_config.json` = `asdict(config)` + `"pretrained": config.weights is not None` + `"skipped_unlabelled_images": int` (from `build_samples` for the train split when the default loader is used, else 0) + `"dataset_yaml_sha256": sha256_of(data_yaml)` + `"wall_clock_seconds"` (rounded to 1 decimal); `environment.json` = `environment_report(gpu)`; copy of the dataset YAML to `dataset.yaml`. Use `write_json`.
8. Run dir = `next_run_dir(Path(config.project).resolve(), config.name)`, created (with `weights/`) before epoch 1. Returns it.

`skipped_unlabelled_images` with injected loaders: the test passes loaders, so the value is 0; the skip count is tested through `build_samples` (`SampleList.skipped_unlabelled`) and a `make_loader`-based run on the tiny dataset fixture of the tester.

**Evaluation**
```python
def predict_probabilities(loaded: LoadedClassifier, images: Sequence[np.ndarray], device: str = "cpu",
                          batch: int = 32) -> np.ndarray
    # float32 (n, n_classes), softmax rows; eval mode, torch.no_grad; each image through preprocess(image, loaded.imgsz); chunks of `batch`; empty -> shape (0, n_classes)
def predict_paths(loaded: LoadedClassifier, paths: Sequence[Path], device: str = "cpu", batch: int = 32) -> np.ndarray
    # read_rgb per chunk then predict_probabilities
def measure_inference_ms(loaded: LoadedClassifier, paths: Sequence[Path], device: str = "cpu") -> float
    # first min(SPEED_IMAGES, len) images preprocessed to tensors; SPEED_WARMUP_PASSES forward passes on the first one; then batch-1 forward
    # per image, torch.cuda.synchronize() before and after each when CUDA; mean milliseconds per image
def evaluate_classifier(loaded: LoadedClassifier, data_yaml: Path, out_dir: Path, *, weights_label: str,
                        split: str = "test", device: str = "cpu", batch: int = 32) -> dict
def default_baseline_eval_dir(weights: Path) -> Path        # evaluation.default_eval_dir(weights)
def run_evaluate_cli(args) -> int
def run_train_cli(args) -> int
def run_cli(args) -> int     # dispatches on args.command: "train-baseline" -> run_train_cli, "evaluate-baseline" -> run_evaluate_cli
```
`evaluate_classifier`: `load_dataset`; `require_same_classes(loaded.class_names, names)`; `split_images(root, split)` (missing/empty folder -> `FileNotFoundError` naming it); truth per image = `image_label(label file)` for images with a non-empty label file; images with an empty or missing label file are excluded from the metrics only; `n_images` is the number of images in the split folder, like the detector. Predictions = argmax of `predict_paths`. `metrics = image_level_metrics(truth, pred, names)` over the labelled images.
`metrics.json` has **exactly** `evaluation.METRICS_KEYS`:
```
"detector": loaded.arch ("resnet18"), "weights": weights_label, "split": split, "n_images": n (images in the split folder),
"conf_threshold": null, "map50": null, "map50_95": null, "precision": null, "recall": null,
"accuracy", "macro_f1": from image_level_metrics, "no_detection_rate": 0.0,
"speed_ms": {"inference": measure_inference_ms(...)}, "device": gpu.device_name(device),
"per_class": {name: {"precision": null, "recall": null, "map50": null, "map50_95": null,
                     "image_precision", "image_recall", "image_f1", "support"}},
"per_group": [{"resolution": "<W>x<H>" or "unknown", "n_images": int, "accuracy": float, "map50": null}]   # sorted by resolution
```
Files written (`CLASSIFIER_REPORT_FILES`): `metrics.json`; `per_class.csv` via `write_per_class_csv` (same columns as the detector; detection cells empty; `all` row); `confusion_matrix.csv` and `.png` via `write_confusion_csv`/`write_confusion_png` (same layout incl. the all-zero "no detection" column); `report.md` (own builder: title `# Evaluation of resnet18`, lines `- weights: <label>`, `- split: <split>`, `- images: <n>`, a table of accuracy/macro_f1/no_detection_rate, a per-class table, a by-resolution table, `## Speed (ms per image) on <device>` with the `inference` row, and the confusion matrix image link). Returns the metrics dict.
`run_evaluate_cli` args: `weights`, `data`, `out`, `split`, `device`. `out` None -> `default_baseline_eval_dir(args.weights)`. Returns 1 (logged) on `FileNotFoundError`, `ClassMismatchError`, `CheckpointError`, `GpuUnavailableError`. Uses `load_classifier(args.weights, args.device)`; the label is `str(args.weights)`.
`run_train_cli` args: `config` (Path or None -> `DEFAULT_CONFIG_PATH`), `device`, `epochs`, `name`; overrides = those three (None ignored); `train_baseline(load_config(...))`; returns 1 (logged) on `FileNotFoundError`, `GpuUnavailableError`; `ValueError` from the config propagates.

---

## 2. `compare.py` (spec: variant-comparison)

```python
PRIMARY_METRIC = "map50_95"
TIE_MARGIN = 0.005
TIE_EPSILON = 1e-9
CURVE_COLUMN = "metrics/mAP50-95(B)"
EPOCH_COLUMN = "epoch"
SELECTION_RULE = ("Primary metric: test mAP@0.5:0.95 among detectors. Detectors within 0.005 of the best value are tied; "
                  "ties are broken by higher image-level species accuracy, then by lower inference latency, then by name. "
                  "The classifier baseline is compared on species accuracy and macro-F1 only and cannot win.")
COMPARISON_FILES = ("comparison.json", "comparison.md", "comparison.png", "learning_curves.png")
TASK_DETECTOR, TASK_CLASSIFIER = "detector", "classifier"
INIT_SCRATCH, INIT_COCO, INIT_IMAGENET, INIT_UNKNOWN = "scratch", "COCO-pretrained", "ImageNet-pretrained", "unknown"
REQUIRED_METRICS_KEYS = ("detector", "split", "n_images", "map50", "map50_95", "accuracy", "macro_f1", "no_detection_rate", "speed_ms")

class CompareError(ValueError): ...      # message names the file/folder and the key or the conflict

def load_evaluation(eval_dir: Path) -> dict
    # reads eval_dir/metrics.json; missing -> FileNotFoundError(path); missing REQUIRED_METRICS_KEYS key -> CompareError(file and key)
def read_learning_curve(results_csv: Path) -> list[tuple[int, float]]
    # csv.DictReader; header names and values stripped of whitespace; returns [(epoch:int, value:float)] in file order;
    # missing file -> FileNotFoundError; missing CURVE_COLUMN or EPOCH_COLUMN -> CompareError(file and column)
def initialisation_of(task: str, run_config: Mapping[str, object] | None) -> str
    # run_config None -> INIT_UNKNOWN; pretrained true -> INIT_COCO (detector) / INIT_IMAGENET (classifier); else INIT_SCRATCH
def build_row(name: str, metrics: Mapping, run: "RunRecord | None") -> dict
@dataclass(frozen=True)
class RunRecord:
    name: str; run_config: dict; epochs: int; training_hours: float | None; curve: list[tuple[int, float]] | None
def load_run(run_dir: Path, task: str) -> RunRecord
    # reads run_config.json (missing -> FileNotFoundError) and results.csv (missing -> FileNotFoundError);
    # epochs = max value of the "epoch" column (header/values stripped); training_hours = round(wall_clock_seconds / 3600, 2) or None when the key is missing;
    # curve = read_learning_curve(results.csv) for task "detector", None for "classifier"
@dataclass(frozen=True)
class Selection:
    winner: str; decided_by: str       # "map50_95" | "accuracy" | "latency" | "name"
    tied: list[str]                    # names within TIE_MARGIN of the best (includes the winner), in row order
def select_winner(rows: Sequence[Mapping]) -> Selection
    # considers only rows with task "detector"; none -> CompareError; candidates = map50_95 >= best - TIE_MARGIN - TIE_EPSILON;
    # then max accuracy; then min inference_ms (None = infinity); then name ascending. decided_by = first criterion that left ONE candidate
    # (a single candidate after the margin step -> "map50_95"; equal accuracy narrowed by latency -> "latency"; full tie -> "name")
def same_epoch_table(curves: Mapping[str, Sequence[tuple[int, float]]]) -> dict | None
    # < 2 curves -> None; N = min over curves of the last epoch; {"epoch": N, "rows": [{"name": str, "val_map50_95": float}]} in mapping order;
    # a curve without epoch N -> CompareError(name and epoch)
def compare(eval_dirs: Sequence[Path], run_dirs: Sequence[Path], out_dir: Path) -> dict
def run_cli(args) -> int     # args: eval (list[Path]), runs (list[Path]), out
```
`compare` steps: load every evaluation (name = folder name); split/n_images differ between any two -> `CompareError` naming both splits (nothing written); task = classifier when `map50_95 is None` else detector; each run dir is matched to the evaluation with the same folder name (no match -> `CompareError` naming the run dir; a duplicate evaluation name -> `CompareError`); rows via `build_row`; `select_winner`; `same_epoch_table` over the detector rows that have a curve; write `out_dir` (created) files `COMPARISON_FILES`; return the comparison dict.

`build_row` returns exactly these keys (values null when not applicable): `name`, `task`, `init`, `map50`, `map50_95`, `accuracy`, `macro_f1`, `no_detection_rate`, `inference_ms` (= `speed_ms["inference"]` or null), `epochs`, `training_hours`.

`comparison.json`:
```
{"selection_rule": SELECTION_RULE, "primary_metric": "map50_95", "tie_margin": 0.005,
 "split": "test", "n_images": 1650,
 "winner": "<name>", "decided_by": "<criterion>", "tied": [names],
 "rows": [build_row dicts, in --eval order],
 "same_epoch": null | {"epoch": N, "rows": [{"name", "val_map50_95"}]}}
```
`comparison.md` sections in this order: `# Variant comparison`; `## Selection rule` (contains `SELECTION_RULE`); `## Winner` (contains the winner name, `decided_by` and the names that were tied); `## Results` (a Markdown table whose header is `| model | task | init | mAP@0.5 | mAP@0.5:0.95 | species accuracy | macro-F1 | no-detection rate | inference ms/image | epochs | training h |`, one row per model, null shown as `-`, floats to 4 decimals except ms/hours to 2); `## Same-epoch comparison` (table, or the sentence `Not available: fewer than two detector runs.`); `## Notes` (three bullets containing the words `pre- and post-processing`, `forward pass`, `learning-rate schedules`); the two images by file name (`![comparison](comparison.png)`, `![learning curves](learning_curves.png)`).
`comparison.png`: grouped bars (one group per model, bars for `map50`, `map50_95`, `accuracy`, `macro_f1`, null skipped). `learning_curves.png`: one line per detector run with a curve (x epoch, y val mAP@0.5:0.95); with no curve at all the chart is still written with an annotation `no learning curves`. Both via `plotting.new_figure`/`save_figure`.
`run_cli`: `CompareError` and `FileNotFoundError` -> logged, return 1.

---

## 3. `yolo_adapter.py` addition (spec: explainability)

```python
def predict_arrays(self, images: Sequence[np.ndarray], conf: float) -> list[list[Detection]]
```
`images` are RGB `HxWx3 uint8`. Each is passed to `self._model.predict` as `image[..., ::-1]` (BGR; Ultralytics' NumPy convention), `conf=conf`, `device=self._device`, `verbose=False`, in chunks of `PREDICT_BATCH_SIZE`; results converted with the existing `_detections_of(result, names)`; the returned list has one entry per input in input order; empty input -> `[]` without calling the model. Test seam: monkeypatch `ultralytics.YOLO` with a fake class (constructor takes the weights string; `.names` dict; `.predict(list_of_arrays, conf, device, verbose)` records its input and returns result objects with `.orig_shape` and `.boxes.xyxy/.cls/.conf` having `.tolist()`), and create a dummy weights file in `tmp_path`.

---

## 4. `xai.py` (spec: explainability)

```python
OCCLUSION_CONF = 0.001
IOU_MATCH_THRESHOLD = 0.5
OCCLUSION_PATCH_DIVISOR = 10
DEFAULT_PER_CLASS = 2
DEFAULT_SEED = 42
MAX_ERROR_PANELS = 12
HEATMAP_ALPHA = 0.45
PANEL_TILE_PX = 256
XAI_FILES = ("xai_correct.jpg", "xai_errors.jpg", "xai_metrics.json", "report.md")
METHOD_YOLO = "yolo_occlusion"; METHOD_RESNET = "resnet_gradcam"
GROUP_CORRECT, GROUP_ERROR = "correct", "error"

Box = tuple[float, float, float, float]                  # x1, y1, x2, y2 in pixels
ScoreFn = Callable[[list[np.ndarray]], list[list[Detection]]]

def default_patch(height: int, width: int) -> int        # max(1, round(max(height, width) / 10))
def default_stride(patch: int) -> int                    # max(1, patch // 2)
def grid_starts(length: int, patch: int, stride: int) -> list[int]
    # list(range(0, max(length - patch, 0) + 1, stride)), plus length - patch appended when it is > 0 and not already last
    # (105, 20, 10) -> [0, 10, ..., 80, 85]; (20, 20, 10) -> [0]; (10, 20, 10) -> [0]
def box_iou(a: Box | Detection, b: Box | Detection) -> float
def target_score(detections: Sequence[Detection], target: Detection) -> float
    # max confidence among detections with class_id == target.class_id and IoU(box, target) >= IOU_MATCH_THRESHOLD; else 0.0
def occlusion_map(image: np.ndarray, target: Detection, score_fn: ScoreFn, patch: int | None = None,
                  stride: int | None = None, batch: int = 16) -> np.ndarray
    # float32 (len(grid_starts(H, patch, stride)), len(grid_starts(W, patch, stride))); cell (i, j) = base - occluded score of the patch whose
    # top-left is (xs[j], ys[i]); patch/stride None -> defaults; ValueError if image not HxWx3 uint8 or patch/stride/batch < 1.
    # Fill colour = np.rint(image.mean(axis=(0, 1))).astype(uint8). base = target_score(score_fn([image])[0], target) (one extra call, first).
    # score_fn is called with lists of at most `batch` uint8 images of the original shape; order of cells is row-major.
def patch_grid_to_heatmap(grid: np.ndarray, size: tuple[int, int], patch: int, stride: int) -> np.ndarray
    # size = (H, W); float32 (H, W); paints each cell value over its patch (clipped to the image) and divides by the overlap count;
    # pixels covered by no patch stay 0. Uses the same grid_starts as occlusion_map.
def upsample_to(map_: np.ndarray, size: tuple[int, int]) -> np.ndarray
    # bilinear resize of a 2-D float map to (H, W), signed values preserved (torch.nn.functional.interpolate, align_corners=False)
def crop_letterbox(square_map: np.ndarray, original_hw: tuple[int, int], imgsz: int) -> np.ndarray
    # uses classifier.letterbox_geometry(h, w, imgsz): crop [pad_y:pad_y+new_height, pad_x:pad_x+new_width] of the (imgsz, imgsz) map, resize to (h, w)
def energy_in_box(heatmap: np.ndarray, box: Box) -> float
    # sum(positive part inside box) / sum(positive part); 0.0 when the total is 0. Inside = rows [floor(y1), ceil(y2)), cols [floor(x1), ceil(x2)), clamped.
def pointing_hit(heatmap: np.ndarray, box: Box) -> bool
    # False when heatmap.max() <= 0; else the first row-major argmax pixel (np.argmax) lies inside the box (same inside rule)
def default_gradcam_layer(model: torch.nn.Module) -> torch.nn.Module     # model.layer4
def gradcam(model: torch.nn.Module, input_tensor: torch.Tensor, target_class: int, layer: torch.nn.Module) -> np.ndarray
    # input_tensor 1 x 3 x H x W; returns float32 (H, W) in [0, 1]; forward hook on `layer` stores activations (hook removed in finally);
    # grads = torch.autograd.grad(logits[0, target_class], activations); weights = grads.mean over spatial dims;
    # cam = relu((weights * activations).sum over channels); resized bilinear to (H, W); divided by its max when > 0, else zeros.
    # Runs inside torch.enable_grad(); restores model.training; leaves param.grad as it was (None stays None).
def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = HEATMAP_ALPHA) -> np.ndarray
    # RGB uint8 image blended with the jet colour map of max(heatmap, 0) / max (all zeros -> no overlay); same shape as image
```

**Explain**
```python
@dataclass(frozen=True)
class ExplainSample:          # one candidate test image
    image: Path; true_class: int; ground_truth_box: Box     # box in pixels of the largest box of the majority class
    detections: tuple[Detection, ...]; predicted: int       # predicted = image_prediction(detections, conf)

def select_images(samples: Sequence[ExplainSample], per_class: int, seed: int = DEFAULT_SEED,
                  max_errors: int = MAX_ERROR_PANELS) -> tuple[list[ExplainSample], list[ExplainSample]]
    # returns (correct, errors). correct: for each class id in ascending order, among samples with predicted == true_class (sorted by image name),
    #   rng.choice(n, size=min(per_class, n), replace=False) with ONE np.random.default_rng(seed) shared across classes in that order, then sorted by name.
    # errors: samples with predicted != true_class (includes NO_DETECTION), sorted by top confidence descending (0.0 when no detections) then name, first max_errors.
def explain(detector, classifier: LoadedClassifier, data_yaml: Path, out_dir: Path, *, split: str = "test",
            per_class: int = DEFAULT_PER_CLASS, conf: float = 0.25, device: str = "cpu", seed: int = DEFAULT_SEED,
            yolo_label: str = "", baseline_label: str = "") -> dict
def run_cli(args) -> int     # args: weights, baseline, data, split, per_class, out, device, conf
```
`detector` is duck-typed: `class_names()`, `predict(paths, conf) -> dict[str, list[Detection]]`, `predict_arrays(images, conf) -> list[list[Detection]]` (the `YoloDetector` API). `explain` steps: `load_dataset`; `require_same_classes(detector.class_names(), names)` and `require_same_classes(classifier.class_names, names)` (`ClassMismatchError`) before any image work; `split_images`; labels via `read_label_file` (images with no label rows are skipped); `detector.predict(images, conf)` for the whole split; `select_images`; for each selected image: RGB via `classifier.read_rgb`; YOLO part only when the image has a detection at `conf` (target = the top detection): `grid = occlusion_map(image, target, lambda imgs: detector.predict_arrays(imgs, OCCLUSION_CONF))`, `heat = patch_grid_to_heatmap(grid, (H, W), patch, stride)` with the default patch/stride; classifier part: `probs = predict_probabilities`, predicted class = argmax, `cam = gradcam(model, preprocess(image, imgsz)[None], predicted, default_gradcam_layer(model))` -> `crop_letterbox(cam, (H, W), imgsz)`; `energy_in_box`/`pointing_hit` of both maps against the ground-truth box; render panels (three tiles per row: original with ground truth green (`galleries.GROUND_TRUTH_COLOR`) and the YOLO prediction red (`PREDICTION_COLOR`) via `galleries.draw_boxes`, YOLO overlay, ResNet overlay; tile side `PANEL_TILE_PX`, caption with truth and both predictions; a missing YOLO overlay is a grey tile with the text `no detection`); the correct panels go to `xai_correct.jpg`, the error panels to `xai_errors.jpg` (no errors -> `galleries.save_gallery([], path)`); write `xai_metrics.json` and `report.md`; return the `xai_metrics.json` dict.

`xai_metrics.json`:
```
{"split": str, "seed": 42, "per_class": int, "conf_threshold": float, "n_images": int,
 "yolo_weights": str, "baseline_weights": str, "chance_energy": float,   # mean of (gt box area / image area) over the explained images
 "methods": {"yolo_occlusion": {"mean_energy_in_box": float|null, "pointing_hit_rate": float|null, "n_images": int},
             "resnet_gradcam": {"mean_energy_in_box": float|null, "pointing_hit_rate": float|null, "n_images": int}},
 "rows": [{"image": str, "true_species": str, "yolo_species": str|null, "yolo_confidence": float|null,
           "resnet_species": str, "resnet_confidence": float, "group": "correct"|"error",
           "yolo_occlusion": {"energy_in_box": float, "pointing_hit": bool} | null,
           "resnet_gradcam": {"energy_in_box": float, "pointing_hit": bool}}]}
```
Means ignore null rows; `n_images` of a method counts rows with a value; a method with no values has null means. `report.md`: `# Explainability report`, split/seed/weights lines, a table of the two methods (energy, hit rate, n, and a `chance energy` line), `![correct](xai_correct.jpg)`, `![errors](xai_errors.jpg)`, and a `## Limits` section containing the words `sensitivity`, `causality` and `coarse`.
`run_cli`: `FileNotFoundError`, `ClassMismatchError`, `CheckpointError`, `GpuUnavailableError` -> logged, return 1. Builds `YoloDetector(args.weights, args.device)` as a context manager and `load_classifier(args.baseline, args.device)`; `--device` also runs the explanations on that device.

---

## 5. Fixtures and test seams

- **Tiny classification dataset** (tester-owned, in `tests/conftest.py` or a new `tests/classifier_fixtures.py`): `make_tiny_dataset(tmp_path, *, n_classes=4, per_split=(4, 2, 2), size=(48, 64)) -> Path` returns a `dataset.yaml` path in YOLO layout (`images/{train,val,test}`, `labels/...`, `names`, a `manifest.csv` with header `file_name,split,source_width,source_height,width,height,class_ids,sha256`, two distinct resolutions across the images) with one centred box per image coloured by class; a flag-free variant `add_empty_label(dataset_yaml, split)` blanks one label file.
- **Tiny network**: `TinyNet(n_classes)` with a `layer4` attribute (a `Conv2d` + `ReLU`) followed by global average pooling and a `Linear`, so `default_gradcam_layer` and `gradcam` work; injected through `model_factory` (signature `(config, n_classes)`).
- **Loader fakes**: `loader_factory(config, split)` returns a list of 2-3 `(tensor, labels)` batches built from the tiny dataset; for the train split the list objects have no `.dataset`, which `train_baseline` must tolerate.
- **Fake detector for evaluation/XAI**: object with `class_names()`, `predict(paths, conf)`, `predict_arrays(images, conf)` returning `Detection`s derived from the pixels (for example a detection around the bright square) so occlusion produces real maps.
- Torch checkpoint with embedded code: a class whose `__reduce__` returns `(os.getcwd, ())` or appends to a module-level list; assert the marker is untouched and `CheckpointError` is raised.
- `compare` fixtures: a helper that writes `eval/<name>/metrics.json` (all `REQUIRED_METRICS_KEYS` plus extras) and `runs/<name>/{run_config.json, results.csv}` with Ultralytics-style padded headers (`epoch,time,..., metrics/mAP50-95(B),...` with spaces around names).
- GPU test (optional, `@pytest.mark.gpu`): `train-baseline` with an overridden config of 1 epoch at imgsz 64 on the e2e fixture with `weights: null` (config via a temp YAML), `evaluate-baseline`, `compare`, `explain`; skip when CUDA is unavailable.

## 6. Test file map

| File | Covers |
|---|---|
| `tests/test_classifier.py` | spec baseline-classifier (labels, samples, letterbox, flips, config, training, checkpoints, evaluation, CLI) |
| `tests/test_compare.py` | spec variant-comparison |
| `tests/test_xai.py` | spec explainability except `predict_arrays` |
| `tests/test_yolo_adapter.py` | `predict_arrays`, `device_name` delegation |
| `tests/test_gpu.py` | `gpu.device_name` |
| `tests/test_evaluation.py`, `tests/test_training.py` | stay green after the renames (no new tests) |
| `tests/test_cli.py` | the four new subcommands are registered and `--help` lists them |
| `tests/test_end_to_end.py` | optional gpu test above |

## 7. Security tests (negative cases required)

- Checkpoint with an embedded `__reduce__` payload -> `CheckpointError`, payload not executed (`load_checkpoint`, `load_classifier`, `evaluate-baseline` exit code 1, `explain` exit code 1).
- Checkpoint with `arch` other than `resnet18`, missing `class_names`, a `state_dict` of the wrong shape, a non-dict file, a truncated file -> `CheckpointError`.
- `split` containing a path separator (`../x`) -> `ValueError` (inherited from `evaluation.split_images`; assert it through `evaluate_classifier` and `explain`).
- Config with an unknown key -> `ValueError`; `weights` naming an unknown torchvision enum -> `ValueError` listing valid names (no network access in the test: the check happens before any download).

## 8. CLI definitions (the leader adds them to `__main__.py`)

```
train-baseline     --config PATH (default None)  --device STR (None)  --epochs INT (None)  --name STR (None)       -> parasite_eggs.classifier
evaluate-baseline  --weights PATH (required)  --data PATH (default data/yolo/dataset.yaml)  --split {train,val,test} (default test)
                   --out PATH (None)  --device STR (default "0")                                                   -> parasite_eggs.classifier
compare            --eval PATH [PATH ...] (required, nargs="+")  --runs PATH [PATH ...] (nargs="*", default [])
                   --out PATH (default reports/compare)                                                            -> parasite_eggs.compare
explain            --weights PATH (required)  --baseline PATH (required)  --data PATH (default data/yolo/dataset.yaml)
                   --split {train,val,test} (default test)  --per-class INT (default 2)  --out PATH (default reports/xai)
                   --device STR (default "0")  --conf FLOAT (default 0.25)                                         -> parasite_eggs.xai
```
`args.command` is set by argparse (`dest="command"`); `classifier.run_cli` dispatches on it. `COMMAND_MODULES` additions: `"train-baseline": "parasite_eggs.classifier"`, `"evaluate-baseline": "parasite_eggs.classifier"`, `"compare": "parasite_eggs.compare"`, `"explain": "parasite_eggs.xai"`.
