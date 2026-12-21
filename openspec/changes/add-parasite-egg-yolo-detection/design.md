# Design

## Context

See proposal.md (Why) for the motivation and the facts observed in the data. Constraints that shape the approach:

- **Data**: `Chula-ParasiteEgg-11.zip` (9.1 GB, 11,000 JPEGs + COCO `labels.json`, category ids 0–10). The files sit at `Chula-ParasiteEgg-11/Chula-ParasiteEgg-11/data/<file_name>`. File names are plain base names such as `Hymenolepis nana_0001.jpg`, and none of the 11,000 contain a separator or `..`. A sample of 80 images showed no EXIF rotation, and every image's pixel size matched the JSON. 101 boxes overhang the image edge. The long side of the smallest egg is 2.5% of the image's long side, so about 16 px at 640 px. `Chula-ParasiteEgg-11_test.zip` holds 2,200 unlabelled JPEGs under `test/data/` plus a stray `irfanview/i_view32.ini`.
- **Machine**: Windows 11, i9-13980HX (32 threads), 31.6 GB RAM, RTX 4070 Laptop GPU 8 GB, driver 596.36. Python 3.13.12 has `torch 2.6.0+cu124` (CUDA available), `torchvision 0.21.0+cu124`, numpy 2.4.4, matplotlib 3.10.9, pandas 3.0.2, scikit-learn 1.8.0, Pillow 12.1.1 and pytest 8.4.2 with pytest-cov 7.1.0. Ultralytics is not installed. About 724 GB of disk is free.
- **Project**: greenfield. No code, no git repository and no existing specs.
- **Owner decisions**: full 11k labelled set, YOLO **from scratch**, scope limited to data analysis + YOLO, English output.

## Goals / Non-Goals

**Goals:**
- One command per stage (`prepare`, `analyze`, `check-gpu`, `train`, `evaluate`, `predict`). The stages chain through files on disk, so each can be re-run on its own.
- Reproducibility: fixed seed, recorded configuration and environment, a deterministic split, and a split manifest that later Faster R-CNN and ResNet changes will reuse unchanged.
- An evaluation output layout (`metrics.json` keys and file names) that is independent of the detector, so the later comparison is like for like.
- Everything except training and evaluation is testable on CPU with tiny synthetic fixtures. One end-to-end GPU smoke test covers training, evaluation and prediction.

**Non-Goals:**
- Faster R-CNN, the ResNet baseline, pretrained/fine-tuned YOLO and hyperparameter search.
- Exporting the model (ONNX/TensorRT), a GUI or web service, or clinical validation.
- A formal `Detector` interface hierarchy. Only one detector exists now, so that waits for the second real use (Faster R-CNN). Only the evaluation *output schema*, the `Detection` value object and a thin `YoloDetector` adapter are kept. The adapter is the single place where evaluation and inference touch Ultralytics, and it is the seam for test fakes (see contract.md).

## Decisions

### D1. Project layout and entry point
`src/parasite_eggs/` package with modules `dataset.py` (prepare), `analysis.py`, `gpu.py`, `training.py`, `evaluation.py`, `inference.py`, `detections.py` (`Detection` value object + image-level metrics) and `reporting.py` (charts, Markdown, JSON). `__main__.py` exposes argparse subcommands: `python -m parasite_eggs prepare|analyze|check-gpu|train|evaluate|predict`. Training defaults live in `configs/yolo_scratch.yaml`, and CLI flags override them. Default paths are `data/yolo/`, `runs/detect/<name>/`, `reports/analysis/` and `reports/eval/<run-name>/`, all git-ignored.
*Alternatives:* notebooks (hard to test and reproduce; may be added later for the report), or the Ultralytics CLI alone (gives no dataset conversion, image-level metrics or stable report).

### D2. Environment: venv on top of the existing CUDA torch
Create `.venv` with `python -m venv --system-site-packages .venv` so the already working `torch 2.6.0+cu124` is reused and the ~2.5 GB CUDA wheel is not downloaded again. Pin only the added packages in `requirements.txt` (`ultralytics==8.4.216` plus whatever pip resolves, frozen to a `requirements.lock.txt` after install). `check-gpu` asserts `torch.cuda.is_available()` and prints the device name, VRAM, torch and CUDA versions.
*Alternative:* a fully isolated venv with torch from the cu124 index (cleaner, but a large download and duplicates a working install). Documented in the README as the fallback.

### D3. Convert straight from the zip, downscale to long side ≤ 1280
`prepare` validates everything first: the labels parse, categories 0–10 exist, every `file_name` is a plain base name and present in the zip, and every annotation references a known image and category. Only then does it write. Images are decoded from the zip with Pillow (no 9 GB extraction), downscaled with LANCZOS so the long side is at most 1280 px (never upscaled), and saved as JPEG at quality 95. Boxes are clipped to the image and converted to normalised YOLO `cx cy w h`. Normalised values do not depend on scale, so the downscale needs no label maths. Work runs in a `ProcessPoolExecutor`, and each worker opens its own `ZipFile`. Output goes to a temporary sibling folder that is renamed to `data/yolo/` only on success, so a failed run never leaves half a dataset behind.
*Why 1280:* at train imgsz 640 the smallest egg is still about 16 px, and 1280 leaves headroom to try imgsz 960/1024 later without re-preparing. It cuts the data from 9.1 GB to about 1–2 GB and removes the JPEG-decode bottleneck of 12 MP files during training. *Alternative:* keep originals (data loading slows sharply and the disk cache gets very large), or downscale to 640 (rules out higher-resolution experiments).

### D4. Split: stratified 70/15/15, seed 42, majority-class label
Use two `sklearn.model_selection.train_test_split` calls with `stratify` on each image's majority class (ties go to the lowest class id; only 29 images have more than one box). This gives exactly 700/150/150 per class. The split is written to `manifest.csv` (image, split, source w×h, written w×h, class ids, sha256) and `manifest.json` (totals, seed, ratios, clipped/dropped box counts). `dataset.yaml` uses absolute paths and `names` in id order.
*Alternative:* split by filename index (not robust) or k-fold (too costly for hours-long from-scratch training).

### D5. Model: Ultralytics 8.4.216, `yolo26s.yaml`, random init
`YOLO("yolo26s.yaml").train(pretrained=False, ...)` builds the network from its architecture definition with random weights. YOLO26 is the current Ultralytics family (NMS-free head). The `s` size balances capacity against the 7.7k training images and 8 GB of VRAM. The model is a config value, so `yolo11s.yaml` or `yolo26n/m.yaml` can be swapped in.
Defaults in `configs/yolo_scratch.yaml`: `epochs: 300`, `patience: 50` (a from-scratch model needs far more epochs than fine-tuning), `imgsz: 640`, `batch: 16` (with `-1` = auto-fit as the documented OOM fallback), `amp: true`, `cache: ram` (about 7 GB of 31.6 GB; `disk` as the fallback), `workers: 8`, `seed: 42`, `deterministic: true`, `flipud: 0.5` (microscope views have no "up"; Ultralytics already defaults `fliplr: 0.5`), default HSV/mosaic augmentation (it helps with the lighting and device variation), `save_period: 10`.
*Alternatives:* a hand-written YOLO (owner chose Ultralytics), or a pretrained fine-tune (owner chose from scratch; noted as the most valuable follow-up comparison).

### D6. Training wrapper responsibilities
`training.py`:
1. runs the GPU check (D2) unless `--device cpu` is given explicitly;
2. sets Ultralytics `settings.update({"sync": False})` so no analytics leave the machine;
3. calls `train` inside `if __name__ == "__main__"` (Windows spawn start method), with `exist_ok=False` so a new run never overwrites an old one (Ultralytics auto-increments the name);
4. writes `run_config.json` (the resolved config, `pretrained: false`, dataset.yaml hash) and `environment.json` (Python, torch, CUDA, ultralytics versions, GPU name, VRAM) plus the wall-clock time into the run folder.

`--smoke` sets `epochs=1, fraction=0.05, cache=false`. `--resume <run>` calls `YOLO(<run>/weights/last.pt).train(resume=True)`.

### D7. Evaluation: Ultralytics metrics + our own image-level metrics, one schema
- **Detection metrics**: `model.val(data=dataset.yaml, split="test", conf=0.001, plots=True)` gives overall and per-class P, R, mAP50 and mAP50-95, PR curves and `speed` (preprocess/inference/postprocess ms).
- **Image-level species metrics**: `model.predict` on the test images at `conf=0.25`. Each image's top-confidence `Detection` becomes its species, or `NO_DETECTION`. Accuracy, macro-F1, the per-class report and a confusion matrix of 11 classes plus a "no detection" column are computed in `detections.py` with scikit-learn. This is pure functions over value objects, unit-tested on hand-made cases, and will be reused unchanged for Faster R-CNN and ResNet.
- **Device-proxy breakdown**: group the test images by source resolution from the manifest, write a per-group image-list `.txt` plus a temporary dataset yaml, and run `val` per group for mAP@0.5. Accuracy per group comes from the image-level predictions.
- **Galleries**: grids of correct predictions and the worst errors, drawn with Pillow (ground truth green, prediction red, label `species conf`).
- **Output** in `reports/eval/<run-name>/`: `metrics.json` (fixed keys: `detector`, `weights`, `split`, `n_images`, `map50`, `map50_95`, `precision`, `recall`, `accuracy`, `macro_f1`, `no_detection_rate`, `speed_ms`, `device`, `per_class`, `per_group`), `per_class.csv`, `confusion_matrix.csv/.png`, `pr_curve.png`, `gallery_correct.jpg`, `gallery_errors.jpg` and `report.md`.
- **Guard**: compare `model.names` with the dataset names in id order before scoring, and fail with both lists printed if they differ.

### D8. Inference
`predict --weights <pt> --source <file|folder> [--conf 0.25] [--save-annotated]`. Lists `.jpg/.jpeg/.png` files directly in the folder (non-recursive, so the stray `irfanview/` folder is ignored). Each image is predicted one at a time and opened with a try/except that logs and counts unreadable files. Results are written to `predictions.csv` (`image,x1,y1,x2,y2,class_id,species,confidence`, boxes in original pixels, one row per detection, a row with empty fields for images with no detection) and `summary.json`. Annotated copies go only to the output folder.

### D9. Charts and analysis
matplotlib with the Agg backend and one consistent categorical palette for the 11 species. The class histogram uses horizontal bars because the species names are long, with count labels. Also: a grouped per-split chart, box-size histograms (px and relative to the long side, with the 16 px-at-imgsz line), resolution counts and boxes per image. `summary.json` holds every plotted number, and `report.md` embeds the PNGs. Duplicate detection uses the sha256 values already computed in the manifest.

### D10. Testing strategy
- A `tests/conftest.py` fixture builds a synthetic COCO zip in `tmp_path`: 11 classes × 6 small JPEGs of random sizes, one multi-box image, one overhanging box and one duplicate pair. Negative fixtures cover a traversal name, a missing image and an unknown category.
- CPU unit tests cover conversion maths (round-trip within 1 px), clipping, resize and no-upscale, split counts, determinism and no leakage, validation errors, analysis counts and the summary/chart agreement, image-level metrics and the confusion matrix, the CSV writer, and GPU-check failure with mocked `torch.cuda.is_available`.
- `@pytest.mark.gpu` end-to-end test: prepare the fixture, train 1 epoch at imgsz 64, evaluate, predict, and check the report layout and CSV columns. It runs on this laptop and is skipped automatically without CUDA.
- Gate: `pytest --cov=parasite_eggs --cov-fail-under=85`.

## Risks / Trade-offs

- [From-scratch YOLO on 7.7k images converges slowly and may reach a clearly lower mAP than a pretrained model] → 300 epochs with patience 50, strong default augmentation, and the honest numbers in the report. A pretrained comparison is recommended as a follow-up change.
- [8 GB VRAM: OOM at batch 16] → documented fallback `--batch -1` (auto) or `--batch 8`; AMP on.
- [Multi-hour run on a laptop: thermal throttling, sleep, power loss] → `save_period: 10`, `--resume`, and a README note to run on AC power with sleep disabled.
- [Windows dataloader multiprocessing issues] → `__main__` guard, configurable `--workers`, `workers: 0` documented as the fallback.
- [Ultralytics network access: the AMP check downloads `yolo26n.pt` only to test AMP, fonts download for plots, and analytics sync is on] → sync is disabled in code. The AMP-check model is never used as weights (`pretrained=False`, recorded in `run_config.json`). If offline, Ultralytics turns AMP off with a warning, which is logged.
- [Near-duplicate (not byte-identical) images across splits inflate test scores] → the exact-duplicate check is reported. Perceptual near-duplicates are not detected, and the report states this as a limitation.
- [Resolution group is only a proxy for the device; degraded images (blur, noise, lighting) are not labelled] → reported as a proxy. No per-degradation metric is claimed.
- [AGPL-3.0 licence of Ultralytics] → fine for academic, non-distributed use; noted in the README.
- [`--system-site-packages` lets global packages leak into the venv] → `requirements.lock.txt` plus `environment.json` per run record the exact versions used.

## Migration Plan

Greenfield, nothing to migrate. Rollback means deleting `data/yolo/`, `runs/`, `reports/` and `.venv/`. The raw zips are never modified.
