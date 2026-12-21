# Test contract: add-parasite-egg-yolo-detection

Binding interface between testers and implementers. Specs (`specs/*/spec.md`) define behaviour; design.md gives the reasons; this file fixes names, signatures, file formats and test seams. Only the team leader changes this file.

Project root: `C:\Users\Kuba\Desktop\AI`. Package: `src/parasite_eggs/`. Interpreter: `.venv\Scripts\python.exe` (Python 3.13, torch 2.6.0+cu124, ultralytics 8.4.216). Run tests with `.venv/Scripts/python -m pytest`. Code must be Python 3.13, typed, with no new dependencies.

Existing files owned by the leader (do not edit): `pyproject.toml`, `src/parasite_eggs/__init__.py`, `src/parasite_eggs/__main__.py` (all argparse definitions; `main(argv) -> int` dispatches to `<module>.run_cli(args) -> int`), `src/parasite_eggs/plotting.py` (`SPECIES_COLORS`, `SPLIT_COLORS`, `new_figure()`, `save_figure(fig, path)`; matplotlib Agg).

CLI arguments are defined in `__main__.py`. Each module's `run_cli(args)` reads the attributes listed under its section, returns 0 on success, and **lets typed exceptions propagate** except for the ones the section says to turn into exit code 1 with a logged message. Tests call `parasite_eggs.__main__.main([...])`.

Logging: `logging.getLogger("parasite_eggs.<module>")`. No `print` except `check-gpu`'s report.

---

## 1. `dataset.py` (spec: dataset-preparation)

```python
DEFAULT_MAX_SIDE = 1280
DEFAULT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)
DEFAULT_SEED = 42
SPLITS: tuple[str, ...] = ("train", "val", "test")

class DatasetValidationError(ValueError): ...   # message names the offending entry

@dataclass(frozen=True)
class YoloBox:
    class_id: int
    cx: float; cy: float; w: float; h: float      # normalised to [0, 1]
    def to_line(self) -> str                      # "6 0.502344 0.253472 0.138281 0.279762" (6 decimals)

def clip_coco_box(bbox: Sequence[float], width: int, height: int) -> tuple[float, float, float, float] | None
    # COCO [x, y, w, h] clipped to the image; None when clipped w or h < 1 px.
def coco_box_to_yolo(bbox: Sequence[float], width: int, height: int, class_id: int) -> YoloBox
    # bbox already inside the image; normalises against width/height.
def scaled_size(width: int, height: int, max_side: int) -> tuple[int, int]
    # aspect kept, long side <= max_side, never upscales, round(). (3024, 4032, 1280) -> (960, 1280)
def majority_class(class_ids: Sequence[int]) -> int        # ties -> lowest id; empty -> ValueError
def stratified_split(image_names: Sequence[str], labels: Sequence[int],
                     ratios: tuple[float, float, float] = DEFAULT_RATIOS,
                     seed: int = DEFAULT_SEED) -> dict[str, str]   # name -> "train" | "val" | "test"

@dataclass(frozen=True)
class PreparationSummary:
    out_dir: Path
    n_images: int
    n_boxes: int          # boxes written
    n_clipped: int        # boxes changed by clipping (kept or dropped)
    n_dropped: int        # boxes dropped (< 1 px after clipping)
    split_counts: dict[str, int]

def prepare_dataset(archive: Path, out_dir: Path, *, max_side: int = DEFAULT_MAX_SIDE,
                    ratios: tuple[float, float, float] = DEFAULT_RATIOS, seed: int = DEFAULT_SEED,
                    workers: int | None = None, overwrite: bool = False) -> PreparationSummary
def run_cli(args) -> int   # args: archive, out, max_side, seed, workers, overwrite
```

**Archive layout** (real archive and test fixture): exactly one entry whose base name is `labels.json`, anywhere in the zip. Images live at `<dir of labels.json>/data/<file_name>`. labels.json is COCO: `images[{id, file_name, width, height}]`, `annotations[{id, image_id, category_id, bbox:[x,y,w,h], area}]`, `categories[{id, name}]`. Category ids must be exactly `0..n-1`; class names come from the categories in id order.

**Validation (all before any write, each raises `DatasetValidationError` naming the entry):** archive missing → `FileNotFoundError` (naming the path) instead; zero or several `labels.json`; a `file_name` containing `/`, `\` or `..`, or that is empty; an image missing from the zip; an annotation with an unknown `image_id` or `category_id`; non-contiguous category ids. `out_dir` exists and is not empty and `overwrite=False` → `FileExistsError` naming it.

**Writing:** decode with Pillow, convert to RGB, resize to `scaled_size(...)` with LANCZOS (skip the resize when the size is unchanged), save JPEG quality 95 under the same `file_name`. Build into a temporary sibling folder `<out_dir.name>.tmp-<hex>` and rename it to `out_dir` only after everything succeeded (on `overwrite`, the old folder is removed after the new one is complete). `workers=1` → in-process; otherwise `ProcessPoolExecutor(workers)` with a top-level worker function that opens its own `ZipFile`. Images that keep zero boxes after dropping are still written with an empty label file.

**Output layout:**
```
out_dir/
  images/{train,val,test}/<file_name>
  labels/{train,val,test}/<stem>.txt      # YoloBox.to_line() per box
  dataset.yaml   # path: <absolute out_dir, posix>, train: images/train, val: images/val, test: images/test, nc: 11, names: [<name0>, ..., <name10>]
  manifest.csv   # header: file_name,split,source_width,source_height,width,height,class_ids,sha256
                 #   class_ids = space-separated ids of the written boxes ("6" or "0 0 3"); sha256 of the source bytes
  manifest.json  # {"n_images", "n_boxes", "n_clipped", "n_dropped", "seed", "max_side",
                 #  "ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
                 #  "split_counts": {"train": n, "val": n, "test": n},
                 #  "class_names": [...], "source_archive": "<archive base name only>"}
```
Split label of an image = `majority_class` of its original annotations. `run_cli` logs the summary and returns 0.

## 2. `analysis.py` (spec: data-analysis)

```python
SMALL_OBJECT_PX = 16
CHART_FILES = ("class_histogram.png", "split_distribution.png", "box_sizes.png",
               "resolutions.png", "boxes_per_image.png")
def analyze_dataset(data_dir: Path, out_dir: Path, *, imgsz: int = 640,
                    small_px: int = SMALL_OBJECT_PX) -> dict   # returns the summary.json content
def run_cli(args) -> int   # args: data, out, imgsz
```
Inputs: `data_dir/manifest.csv`, `data_dir/manifest.json`, `data_dir/labels/<split>/<stem>.txt` (format from section 1). Missing manifest → `FileNotFoundError` whose message contains the missing path and the word `prepare`. CPU only.

Box geometry: source px width = `w_norm * source_width` (same for height); relative long side = `max(w_px, h_px) / max(source_width, source_height)`; size at training = `relative * imgsz`; small object when `< small_px`.

Writes to `out_dir`: every file in `CHART_FILES`, `summary.json`, `report.md` (references every chart file by name). `summary.json` keys (exact):
```
n_images, n_boxes, class_names,
boxes_per_class        {name: int}            # every class present, 0 allowed
images_per_class       {name: int}            # images with >= 1 box of the class
split_counts           {split: int}
split_class_counts     {split: {name: int}}   # images per split by majority class
resolutions            {"<W>x<H>": int}       # source size; sums to n_images
boxes_per_image        {"<k>": int}
box_size_px            {"width": {"min","median","max"}, "height": {"min","median","max"}}
box_relative_long_side {"min","p1","p5","median","max"}
small_objects          {"imgsz": int, "threshold_px": int, "count": int}
duplicates             {"n_groups": int, "cross_split": [{"sha256": str, "images": [{"file_name": str, "split": str}]}]}
```
A duplicate group is ≥2 manifest rows with the same sha256; `cross_split` lists the groups whose rows span more than one split. Class histogram: horizontal bars, species names on the axis, count label on each bar.

## 3. `gpu.py` (spec: detector-training, GPU requirement)

```python
class GpuUnavailableError(RuntimeError): ...
    # message mentions "CUDA-enabled torch build", "GPU driver" and "--device cpu"
@dataclass(frozen=True)
class GpuInfo:
    device_index: int; name: str; total_vram_gb: float; torch_version: str; cuda_version: str | None
def require_cuda(device_index: int = 0) -> GpuInfo     # uses torch.cuda.is_available / get_device_properties
def describe(info: GpuInfo) -> str                     # multi-line: name, VRAM "8.0 GB", torch, CUDA
def run_cli(args) -> int   # args: device_index; prints describe(); GpuUnavailableError -> log error, return 1
```
Seam: tests monkeypatch `torch.cuda.is_available` / `torch.cuda.get_device_properties` (or `parasite_eggs.gpu.torch`).

## 4. `training.py` + `configs/yolo_scratch.yaml` (spec: detector-training)

```python
DEFAULT_CONFIG_PATH: Path   # <project root>/configs/yolo_scratch.yaml, via Path(__file__).resolve().parents[2]
@dataclass(frozen=True)
class TrainingConfig:
    model: str = "yolo26s.yaml"; data: str = "data/yolo/dataset.yaml"
    epochs: int = 300; patience: int = 50; imgsz: int = 640; batch: int = 16
    amp: bool = True; cache: str | bool = "ram"; workers: int = 8; seed: int = 42
    deterministic: bool = True; flipud: float = 0.5; save_period: int = 10
    fraction: float = 1.0; device: str = "0"; project: str = "runs/detect"
    name: str = "yolo26s_scratch"; pretrained: bool = False
def load_config(path: Path = DEFAULT_CONFIG_PATH, overrides: Mapping[str, object] | None = None) -> TrainingConfig
    # unknown keys (file or overrides) -> ValueError naming them; overrides with value None are ignored;
    # pretrained True -> ValueError ("from scratch"); cache "false"/"False" string -> False
def apply_smoke(config: TrainingConfig) -> TrainingConfig          # epochs=1, fraction=0.05, cache=False
def ultralytics_train_kwargs(config: TrainingConfig) -> dict
    # every field except `model`, plus exist_ok=False; pretrained=False always present
def disable_ultralytics_sync() -> None    # ultralytics.settings.update({"sync": False})
def train(config: TrainingConfig, *, yolo_factory: Callable[[str], Any] | None = None) -> Path
def resume(run_dir: Path, *, yolo_factory: Callable[[str], Any] | None = None) -> Path
def run_cli(args) -> int
    # args: config, data, model, epochs, patience, imgsz, batch, workers, cache, device, name, seed, smoke, resume
    # GpuUnavailableError -> log error, return 1
```
`train` passes `project` to Ultralytics as an absolute path (`Path(config.project).resolve()`), because Ultralytics nests a relative project under its own runs dir. `run_config.json` keeps the configured value.
`train`: (1) `require_cuda(int(config.device))` unless `config.device == "cpu"` (module-level name `require_cuda` so tests can monkeypatch `parasite_eggs.training.require_cuda`); (2) `disable_ultralytics_sync()`; (3) `model = yolo_factory(config.model)` (default factory `ultralytics.YOLO`); (4) `model.train(**ultralytics_train_kwargs(config))`; (5) `run_dir = Path(model.trainer.save_dir)`; (6) write to `run_dir`:
- `run_config.json`: `asdict(config)` + `"pretrained": false` + `"dataset_yaml_sha256"` + `"wall_clock_seconds"`;
- `environment.json`: `python`, `platform`, `torch`, `cuda`, `ultralytics`, `gpu_name`, `gpu_vram_gb` (GPU fields null on CPU);
- `dataset.yaml`: a copy of `config.data`.

Missing `config.data` file → `FileNotFoundError` naming it, before any training. Returns `run_dir`.
`resume`: `run_dir/weights/last.pt` missing → `FileNotFoundError` naming it; else `yolo_factory(str(last)).train(resume=True)`, returns `run_dir`. Afterwards it writes `environment.json` and creates `run_config.json` from the run's original `args.yaml` (TrainingConfig fields only, `pretrained: false`) or updates the existing one, setting `resumed: true` and adding the session's time to `wall_clock_seconds`; it copies the dataset YAML when present.
`configs/yolo_scratch.yaml` holds exactly the `TrainingConfig` defaults above.
Windows: the Ultralytics call is reached only through `run_cli` from `__main__` (already guarded).

## 5. `detections.py` (spec: detection-evaluation, image-level metrics)

```python
NO_DETECTION: int = -1
NO_DETECTION_LABEL = "no detection"
@dataclass(frozen=True)
class Detection:
    x1: float; y1: float; x2: float; y2: float; class_id: int; species: str; confidence: float
    # __post_init__: ValueError if confidence not in [0, 1], x2 < x1 or y2 < y1
def sort_by_confidence(detections: Iterable[Detection]) -> list[Detection]      # highest first
def image_prediction(detections: Iterable[Detection], conf_threshold: float = 0.25) -> int
    # class_id of the top detection with confidence >= threshold, else NO_DETECTION
@dataclass(frozen=True)
class ImageLevelMetrics:
    accuracy: float; macro_f1: float; no_detection_rate: float
    per_class: dict[str, dict[str, float]]   # name -> {"precision", "recall", "f1", "support"}
    confusion: list[list[int]]               # n_classes rows x (n_classes + 1) cols; last col = no detection
    labels: list[str]                        # class names + [NO_DETECTION_LABEL]
def image_level_metrics(y_true: Sequence[int], y_pred: Sequence[int],
                        class_names: Sequence[str]) -> ImageLevelMetrics
    # macro_f1 over the n real classes, zero_division=0; NO_DETECTION counts as wrong; empty input -> ValueError
```

## 6. `yolo_adapter.py` (the only module importing ultralytics outside training)

```python
@dataclass(frozen=True)
class DetectionScores:
    map50: float; map50_95: float; precision: float; recall: float
    per_class: dict[str, dict[str, float]]   # name -> {"precision", "recall", "map50", "map50_95"}
    speed_ms: dict[str, float]               # {"preprocess", "inference", "postprocess"}
    pr_curve_png: Path | None
class YoloDetector:
    def __init__(self, weights: Path, device: str = "0")   # missing weights -> FileNotFoundError naming it
    def class_names(self) -> list[str]                      # model.names in id order
    def device_name(self) -> str                            # GPU name or "cpu"
    def predict(self, images: Sequence[Path], conf: float) -> dict[str, list[Detection]]
        # key = str(path) for every input, in input order; boxes in original pixels, clamped to the image, sorted by confidence
    def score(self, data_yaml: Path, split: str, image_list: Sequence[Path] | None = None) -> DetectionScores
        # Ultralytics val(conf=0.001, plots=True); with image_list, scores only those images (temp .txt list + temp yaml)
        # pr_curve_png lives in the detector's work dir: copy it before close()
    def close(self) -> None                                 # removes the work dir; also via `with YoloDetector(...) as d:`
```
Callers that build a `YoloDetector` (the `run_cli` functions) use it as a context manager. Fakes in tests do not need `close`.
evaluation.py and inference.py depend only on these method names (duck typing), so tests use fakes.

## 7. `evaluation.py` (spec: detection-evaluation)

```python
class ClassMismatchError(ValueError): ...       # message contains both class lists
METRICS_KEYS: tuple[str, ...] = ("detector", "weights", "split", "n_images", "conf_threshold",
    "map50", "map50_95", "precision", "recall", "accuracy", "macro_f1", "no_detection_rate",
    "speed_ms", "device", "per_class", "per_group")
REPORT_FILES: tuple[str, ...] = ("metrics.json", "per_class.csv", "confusion_matrix.csv",
    "confusion_matrix.png", "pr_curve.png", "gallery_correct.jpg", "gallery_errors.jpg", "report.md")
def default_eval_dir(weights: Path) -> Path      # reports/eval/<weights.parent.parent.name>
def evaluate(detector, data_yaml: Path, out_dir: Path, *, weights_label: str,
             split: str = "test", conf: float = 0.25, detector_name: str = "yolo") -> dict
def run_cli(args) -> int   # args: weights, data, out, split, conf, device; builds YoloDetector(args.weights, args.device)
```
`evaluate` steps: data_yaml missing → `FileNotFoundError`; `detector.class_names() != yaml names` → `ClassMismatchError`; split image folder `<yaml path>/images/<split>` missing or empty → `FileNotFoundError` naming it; ground-truth class per image = `majority_class` of its label file's class ids (images whose label file is empty are excluded from image-level metrics); source resolution from `manifest.csv` next to data_yaml (missing manifest → every image in the group `"unknown"`).
- `scores = detector.score(data_yaml, split)`; per resolution group `detector.score(data_yaml, split, image_list=group_images).map50`;
- `preds = detector.predict(images, conf)` → `image_prediction(...)` → `image_level_metrics(...)`.
- Writes every file in `REPORT_FILES` to `out_dir` (`pr_curve.png` = copy of `scores.pr_curve_png`, or, if None, a per-class precision/recall chart). `metrics.json` holds exactly `METRICS_KEYS`; `speed_ms` = scores.speed_ms; `device` = detector.device_name(); `per_class` = name → {precision, recall, map50, map50_95, image_precision, image_recall, image_f1, support}; `per_group` = list of {"resolution", "n_images", "accuracy", "map50"} sorted by resolution. `per_class.csv` columns: `class_id,species,precision,recall,map50,map50_95,image_precision,image_recall,image_f1,support` plus an `all` row. `report.md` states `split: <split>`, the image count, `weights_label`, and the device in the speed section.
- Galleries: grids (at most 16 tiles) of images with ground-truth boxes (green) and predictions (red, "species 0.87"); errors = misclassified or no-detection images, lowest-confidence-correct first then highest-confidence-wrong; if none, a tile saying "no errors". Built with Pillow.
- Returns the metrics dict. `run_cli`: missing weights → `FileNotFoundError` propagates (CLI prints traceback-free message: catch `FileNotFoundError`/`ClassMismatchError`, log, return 1).

## 8. `inference.py` (spec: egg-detection-inference)

```python
IMAGE_SUFFIXES: tuple[str, ...] = (".jpg", ".jpeg", ".png")       # case-insensitive
PREDICTION_COLUMNS: tuple[str, ...] = ("image", "x1", "y1", "x2", "y2", "class_id", "species", "confidence")
def list_images(source: Path) -> list[Path]      # file -> [file]; folder -> sorted, non-recursive, suffix filter; missing -> FileNotFoundError naming it
def is_readable_image(path: Path) -> bool        # Pillow open + verify; False on any decode error
def default_predict_dir(source: Path) -> Path    # reports/predict/<source stem or folder name>
def run_inference(detector, source: Path, out_dir: Path, *, conf: float = 0.25,
                  save_annotated: bool = False) -> dict      # returns the summary.json content
def run_cli(args) -> int   # args: weights, source, out, conf, save_annotated, device
```
Unreadable files: warning naming the file, listed in the summary, not sent to the detector. `predictions.csv`: header `PREDICTION_COLUMNS`, one row per detection in confidence order (boxes 1 decimal, confidence 4 decimals), and one row with only `image` filled for an image with no detection. `summary.json`: `{"n_images", "n_detections", "n_images_without_detection", "n_skipped", "skipped": [names], "conf_threshold", "weights"}` (`weights` = str or null). Annotated copies go to `out_dir/annotated/<name>`; inputs are never written. `run_cli`: `FileNotFoundError` → log, return 1.

---

## Test fixtures (tests/conftest.py, owned by tester-data)

`make_coco_zip(tmp_path, *, variant="ok") -> Path` builds a zip that mimics the real layout `Chula-ParasiteEgg-11/Chula-ParasiteEgg-11/{labels.json,data/*.jpg}` with the 11 real class names (id order: Ascaris lumbricoides, Capillaria philippinensis, Enterobius vermicularis, Fasciolopsis buski, Hookworm egg, Hymenolepis diminuta, Hymenolepis nana, Opisthorchis viverrine, Paragonimus spp, Taenia spp. egg, Trichuris trichiura). "ok" has 20 images per class (so 70/15/15 gives 14/3/3), small random-colour JPEGs (60–200 px), one image with 3 boxes, one box overhanging the right edge, one box that becomes < 1 px after clipping, and one byte-identical duplicate pair. Variants: `"traversal"` (a file_name `../evil.jpg`), `"missing_image"`, `"unknown_category"`. Large-image cases (3024×4032) are tested through `scaled_size` and one dedicated small test zip, not the shared fixture, to keep the suite fast. Exposed as pytest fixtures `coco_zip` and `make_coco_zip`.
