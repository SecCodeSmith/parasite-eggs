# Intestinal parasite egg detection and species classification (YOLO, scratch and pretrained variants)

For a microscope image, the system finds each intestinal parasite egg, draws a bounding box around it, names the likely species and gives a confidence score for that species. The detector is an Ultralytics YOLO26s model. Two variants were trained on the Chula-ParasiteEgg-11 dataset (ICIP 2022): `yolo26s_scratch`, trained from random weights, and `yolo26s_pretrained`, fine-tuned from the COCO-pretrained weights. A ResNet-18 classifier (ImageNet weights, whole image) is the baseline. Occlusion and Grad-CAM maps show where the models look. The variants are compared on the held-out test split with a selection rule that was written before the results were seen. Training and evaluation run on a laptop with an NVIDIA GeForce RTX 4070 Laptop GPU (8 GB VRAM).

Every command below is a PowerShell command run from the project root.

## Contents

0. [End-to-end workflow](#end-to-end-workflow)
1. [Dataset](#dataset)
2. [Setup](#setup)
3. [Experiment design](#experiment-design)
4. [Commands](#commands)
   - [prepare](#prepare)
   - [analyze](#analyze)
   - [check-gpu](#check-gpu)
   - [train](#train)
   - [evaluate](#evaluate)
   - [predict](#predict)
   - [train-baseline](#train-baseline)
   - [evaluate-baseline](#evaluate-baseline)
   - [compare](#compare)
   - [explain](#explain)
   - [serve (demo web app)](#serve-demo-web-app)
5. [Tests](#tests)
6. [Project layout](#project-layout)
7. [Results](#results)
8. [Limitations](#limitations)
9. [Licence](#licence)

## End-to-end workflow

Every step below was run in this project, in this order (times measured on the RTX 4070 Laptop GPU):

```powershell
python -m venv --system-site-packages .venv                     # setup (once)
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e . --no-deps
.venv\Scripts\python -m parasite_eggs check-gpu                 # GPU report
.venv\Scripts\python -m parasite_eggs prepare                   # ~1 min: zip -> data/yolo
.venv\Scripts\python -m parasite_eggs analyze                   # seconds: reports/analysis
.venv\Scripts\python -m parasite_eggs train --smoke             # ~2 min: setup check
.venv\Scripts\python -m parasite_eggs train                     # hours: runs/detect/yolo26s_scratch
.venv\Scripts\python -m parasite_eggs evaluate --weights runs\detect\yolo26s_scratch\weights\best.pt   # ~4 min
.venv\Scripts\python -m parasite_eggs predict --weights runs\detect\yolo26s_scratch\weights\best.pt --source data\challenge_test\test\data --out reports\predict\challenge_test   # ~3 min
.venv\Scripts\python -m parasite_eggs train --config configs\yolo_pretrained.yaml --cache false --workers 6   # 0.94 h measured: runs\detect\yolo26s_pretrained
.venv\Scripts\python -m parasite_eggs evaluate --weights runs\detect\yolo26s_pretrained\weights\best.pt
.venv\Scripts\python -m parasite_eggs train-baseline --config configs\resnet18_baseline.yaml   # 0.54 h measured: runs\classify\resnet18_baseline
.venv\Scripts\python -m parasite_eggs evaluate-baseline --weights runs\classify\resnet18_baseline\weights\best.pt
.venv\Scripts\python -m parasite_eggs compare --eval reports\eval\yolo26s_scratch reports\eval\yolo26s_pretrained reports\eval\resnet18_baseline --runs runs\detect\yolo26s_scratch runs\detect\yolo26s_pretrained runs\classify\resnet18_baseline --out reports\compare
.venv\Scripts\python -m parasite_eggs explain --weights runs\detect\yolo26s_pretrained\weights\best.pt --baseline runs\classify\resnet18_baseline\weights\best.pt   # outputs in reports\xai
.venv\Scripts\python -m parasite_eggs predict --weights runs\detect\yolo26s_pretrained\weights\best.pt --source data\challenge_test\test\data --out reports\predict\challenge_test_pretrained
```

The ResNet-18 run was measured with a copy of `configs\resnet18_baseline.yaml` that sets `workers: 3`, because only about 4 GB of RAM was free. The `train-baseline` command has no `--workers` option, so the copy was the way to change it. The shipped config has `workers: 6`.

The challenge images were extracted from `Chula-ParasiteEgg-11_test.zip` into `data\challenge_test\` after every zip entry was checked for path traversal.

## Dataset

| Item | Value |
|---|---|
| Labelled archive | `Chula-ParasiteEgg-11.zip`: 11,000 images, 1,000 per species, 11,031 boxes |
| Box count per image | 10,971 images with 1 box, 27 with 2, 2 with 3 |
| Label format in the archive | COCO JSON (`labels.json`), converted by `prepare` |
| Challenge test archive | `Chula-ParasiteEgg-11_test.zip`: 2,200 images with no labels |
| Image sources | Many devices, 13 source resolutions (from 896 x 960 to 3024 x 4032) |

The challenge test images have no labels. They are used only for prediction (`predict`), never for metrics.

Both zip files stay in the project root and are never modified. `prepare` reads the images straight from the labelled zip and does not extract it.

Species (category id, name as written in `labels.json`):

| Id | Species |
|---|---|
| 0 | Ascaris lumbricoides |
| 1 | Capillaria philippinensis |
| 2 | Enterobius vermicularis |
| 3 | Fasciolopsis buski |
| 4 | Hookworm egg |
| 5 | Hymenolepis diminuta |
| 6 | Hymenolepis nana |
| 7 | Opisthorchis viverrine |
| 8 | Paragonimus spp |
| 9 | Taenia spp. egg |
| 10 | Trichuris trichiura |

## Setup

Requirements: Windows 11, an NVIDIA GPU with a current driver, and Python 3.13 (`requires-python >=3.13` in `pyproject.toml`). The default setup reuses an existing CUDA build of torch 2.6.0 (CUDA 12.4) in the system Python.

```powershell
python -m venv --system-site-packages .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e . --no-deps
.venv\Scripts\python -m parasite_eggs check-gpu
```

- `--system-site-packages` lets the venv reuse the system torch 2.6.0+cu124, so the CUDA wheel is not downloaded again.
- The venv also picks up packages from the user site-packages. Do not run it with `python -I`, because that flag hides them.
- `check-gpu` prints the GPU name, the total VRAM and the torch and CUDA versions. It exits with an error when CUDA is not available.

Without a system CUDA torch, install `torch==2.6.0` and `torchvision==0.21.0` from the PyTorch CUDA 12.4 wheel index into the venv first (see pytorch.org), then run the commands above. This variant was not run in this project.

`requirements.lock.txt` records the exact package versions after installation. `requirements.txt` pins `pillow==13.0.0` because older Pillow versions have JPEG decoder vulnerabilities (GHSA-8g5g-8vmr-9782), and every image goes through Pillow.

## Experiment design

The design was written before the variants were compared. The hypotheses, the metrics and the selection rule below are the ones used for the results in [Results](#results).

Hypotheses:

- **H1:** pretrained fine-tuning (YOLO26s from COCO weights, 30 epochs) matches or beats from-scratch training (70 epochs of a 300-epoch schedule) on test mAP@0.5:0.95 at a fraction of the training time.
- **H2:** a detector's image-level species accuracy is at least that of a whole-image ResNet-18 baseline, because boxes focus the decision on the egg. The baseline's accuracy is expected to be high (the dataset has about one egg per image), so H2 may fail; reporting that is the point of having a baseline.
- **H3:** both methods' heat concentrates on the egg: the mean energy in the ground-truth box is clearly above the box's area fraction (the value a uniform map would score).

Metrics:

- Detectors: test mAP@0.5, mAP@0.5:0.95 (primary), precision and recall.
- All models: image-level species accuracy, macro-F1, no-detection rate and inference ms per image.
- Cost: epochs and training hours.
- XAI: energy in the ground-truth box and pointing-game hit rate.

Baseline: ResNet-18. Variants: YOLO26s from scratch, YOLO26s pretrained.

Selection rule (the text is printed in `reports/compare/comparison.md`):

> The primary metric is test mAP@0.5:0.95 among detectors. Detectors within 0.005 of the best are tied. Ties are broken by higher image-level species accuracy, then by lower inference latency, then by name. The classifier is compared on species accuracy and macro-F1 only and cannot win.

Accuracy was not chosen as the primary metric. At about 99 % it cannot separate the detectors, and mAP@0.5:0.95 also rewards the box fit. Validation data are used for epoch selection inside each run only. Every number in the comparison is on the test split.

## Commands

| Command | Purpose | Main input | Main output |
|---|---|---|---|
| `prepare` | Convert the COCO archive into a YOLO dataset with a fixed split | `Chula-ParasiteEgg-11.zip` | `data/yolo/` |
| `analyze` | Charts and statistics of the prepared dataset | `data/yolo/` | `reports/analysis/` |
| `check-gpu` | Check that CUDA and the GPU are usable | none | console report |
| `train` | Train YOLO on the GPU, from scratch or fine-tuned from COCO weights | `data/yolo/dataset.yaml`, `configs/yolo_scratch.yaml` or `configs/yolo_pretrained.yaml` | `runs/detect/<name>/` |
| `evaluate` | Score trained weights on the held-out test split | weights, `data/yolo/` | `reports/eval/<run name>/` |
| `predict` | Detect eggs in new images | weights, an image or folder | `reports/predict/<name>/` |
| `train-baseline` | Train the ResNet-18 species classifier (ImageNet weights) | `data/yolo/dataset.yaml`, `configs/resnet18_baseline.yaml` | `runs/classify/<name>/` |
| `evaluate-baseline` | Score the classifier on the held-out test split | classifier checkpoint, `data/yolo/` | `reports/eval/<run name>/` |
| `compare` | Compare evaluated variants and apply the selection rule | `reports/eval/<name>/` and run folders | `reports/compare/` |
| `explain` | Occlusion maps (YOLO) and Grad-CAM (ResNet) on test images | detector and classifier weights, `data/yolo/` | `reports/xai/` |
| `serve` | Local demo web page: detect, classify and explain one image | detector weights, optional classifier checkpoint | http://127.0.0.1:8000/ |

Run `.venv\Scripts\python -m parasite_eggs <command> --help` to print the options of a command.

### prepare

Converts the labelled archive into a YOLO dataset.

```powershell
.venv\Scripts\python -m parasite_eggs prepare
```

| Option | Default | Meaning |
|---|---|---|
| `--archive` | `Chula-ParasiteEgg-11.zip` | Labelled archive |
| `--out` | `data/yolo` | Output folder |
| `--max-side` | `1280` | Largest allowed side of a written image (px). Images are never enlarged |
| `--seed` | `42` | Seed of the stratified split |
| `--workers` | CPU count, at most 16 | Parallel image writers |
| `--overwrite` | off | Replace an existing, non-empty output folder. Without it, an existing folder is an error |

What it does:

- Checks the archive before writing anything: category ids 0 to 10, plain file names, every labelled image present in the zip, and no unknown image or category ids.
- Downscales each image so that its long side is at most `--max-side`. The aspect ratio is kept and the image is saved as JPEG (quality 95).
- Converts each box to YOLO format (`class cx cy w h`, normalised to the written image).
- Clips boxes to the image edge. A box that is smaller than 1 px after clipping is dropped. The clipped and dropped counts are written to `manifest.json`.
- Splits the images 70/15/15 (train, val, test), stratified by species. A multi-box image is assigned by its most frequent species. The split is deterministic for a given seed.
- Writes into a temporary folder and renames it to `--out` only when everything succeeded. A failed run leaves no partial dataset.

Measured on the full archive (64 s with 16 workers, 4.0 GB written): 11,000 images, 7,700 train / 1,650 val / 1,650 test, 700 / 150 / 150 images per species. 11,028 of the 11,031 boxes were written: 101 boxes overhang the image edge and were clipped, and 3 lie entirely outside their image and were dropped (`Opisthorchis viverrine_0012.jpg`, `Opisthorchis viverrine_0143.jpg`, `Hookworm egg_0339.jpg`; these 3 images keep an empty label file).

Output layout:

```
data/yolo/
  images/train/  images/val/  images/test/        written JPEG images, original file names
  labels/train/  labels/val/  labels/test/        one .txt per image, one line per box
  dataset.yaml                                    paths, nc: 11, species names in id order
  manifest.csv                                    one row per image (see below)
  manifest.json                                   totals, clipped and dropped boxes, seed, ratios, split counts
```

`manifest.csv` columns: `file_name, split, source_width, source_height, width, height, class_ids, sha256`. `sha256` is the hash of the source file bytes and is used by `analyze` for the duplicate check.

### analyze

Describes the prepared dataset with charts and statistics. It runs on the CPU only.

```powershell
.venv\Scripts\python -m parasite_eggs analyze
```

| Option | Default | Meaning |
|---|---|---|
| `--data` | `data/yolo` | Prepared dataset folder |
| `--out` | `reports/analysis` | Output folder |
| `--imgsz` | `640` | Training image size, used for the small-object check |

If `manifest.csv` or `manifest.json` is missing, the command stops and names the missing path. Run `prepare` first.

Charts (PNG):

| File | What it shows |
|---|---|
| `class_histogram.png` | Annotated boxes per species, one horizontal bar per species, count on each bar |
| `split_distribution.png` | Images per species in train, val and test (by most frequent species), side by side. Shows that the split is stratified |
| `box_sizes.png` | Histograms of the box long side. Left: in source pixels, with a dashed line at 16 px. Right: relative to the image long side, with a dashed line at 16 px at the training size (`16 / imgsz`) |
| `resolutions.png` | Images per source resolution. This is a proxy for the capture device |
| `boxes_per_image.png` | Number of images for each box count (log scale when the counts differ by more than 100 times) |

Other outputs:

- `summary.json`: every number shown in the charts, plus the small-object count (boxes below 16 px at the training size) and the duplicate check.
- `report.md`: a short Markdown report that embeds the five charts.

Duplicate check: images with identical bytes (same sha256) are grouped. The summary lists the number of duplicate groups and every group whose copies are in different splits. Such copies would inflate test scores. Only byte-identical copies are detected.

Measured on the full dataset: the classes are balanced (998 to 1,011 boxes per species), 13 source resolutions (largest group 3024 x 4032 with 1,685 images), 0 duplicate groups, and 0 boxes below 16 px at imgsz 640 (the smallest egg is 2.5 % of the image long side, about 16.3 px at 640).

### check-gpu

```powershell
.venv\Scripts\python -m parasite_eggs check-gpu
```

Prints `GPU 0: <name>`, the VRAM in GB, the torch version and the CUDA version. It exits with status 1 and an error message when CUDA is not available. Training and evaluation use the same check and never fall back to the CPU silently.

### train

Trains the YOLO model on the GPU. With the default config the model is built from its architecture file (`yolo26s.yaml`) with random weights (the scratch variant). Pretrained weights are loaded only when the config sets `pretrained: true` (see the pretrained variant below).

Smoke run (1 epoch on 5 % of the training data, cache off). Use this first to check the GPU, the data paths and the output writing. Without `--name` it writes to `runs/detect/smoke`, so it never takes the full run's name. On this laptop it takes about 2 minutes:

```powershell
.venv\Scripts\python -m parasite_eggs train --smoke
```

Full run, with the defaults from `configs/yolo_scratch.yaml`:

```powershell
.venv\Scripts\python -m parasite_eggs train
```

Pretrained variant, fine-tuned from the official COCO weights (`yolo26s.pt`) for 30 epochs. `configs/yolo_pretrained.yaml` differs from the scratch config in `model`, `pretrained`, `name` and `epochs`. The training code rejects `pretrained: true` with a model that is not a `.pt` file, and a `.pt` model without `pretrained: true`, so a run cannot be labelled wrongly. `run_config.json` records the SHA-256 of the weights file (`pretrained_weights_sha256`). The measured run used these options:

```powershell
.venv\Scripts\python -m parasite_eggs train --config configs\yolo_pretrained.yaml --cache false --workers 6
```

Measured pretrained run (`runs/detect/yolo26s_pretrained`): 30 epochs, training time 0.94 h. Its test results are in [Results](#results).

Resume an interrupted run from its `weights\last.pt`. The other options are ignored when resuming. A resumed run writes `environment.json` and creates or updates `run_config.json` (`resumed: true`, training time added):

```powershell
.venv\Scripts\python -m parasite_eggs train --resume runs\detect\yolo26s_scratch
```

Command options (each overrides the value in the config file):

| Option | Meaning |
|---|---|
| `--config` | Training config YAML (default `configs/yolo_scratch.yaml`) |
| `--data` | Dataset YAML (default from the config: `data/yolo/dataset.yaml`) |
| `--model` | Architecture YAML, for example `yolo26s.yaml` |
| `--epochs`, `--patience`, `--imgsz`, `--batch`, `--workers`, `--seed` | Same meaning as in the config table |
| `--cache` | `ram`, `disk` or `false` |
| `--device` | CUDA index (default `0`), or `cpu` to opt in to CPU training |
| `--name` | Run name under `runs/detect/` |
| `--smoke` | Smoke mode, see above |
| `--resume RUN_DIR` | Resume the run in `RUN_DIR` |

Configuration (`configs/yolo_scratch.yaml`):

| Key | Value | Meaning |
|---|---|---|
| `model` | `yolo26s.yaml` | Architecture file: the YOLO26 family at size `s` |
| `data` | `data/yolo/dataset.yaml` | Dataset descriptor written by `prepare` |
| `epochs` | `300` | Maximum number of epochs |
| `patience` | `50` | Stop when validation does not improve for 50 epochs |
| `imgsz` | `640` | Training image size (px) |
| `batch` | `16` | Images per batch. `-1` lets Ultralytics fit the batch to the VRAM |
| `amp` | `true` | Mixed precision (FP16), less VRAM and faster |
| `cache` | `ram` | Keep the resized images in RAM. `disk` or `false` are the alternatives |
| `workers` | `8` | Data loader worker processes |
| `seed` | `42` | Random seed |
| `deterministic` | `true` | Deterministic CUDA operations. Reproducible, can be slower |
| `flipud` | `0.5` | Probability of a vertical flip. Ultralytics default is 0.0. Microscope images have no "up" |
| `save_period` | `10` | Save `weights/epochN.pt` every 10 epochs |
| `fraction` | `1.0` | Share of the training images used (1.0 = all) |
| `device` | `"0"` | CUDA device index |
| `project` | `runs/detect` | Folder for the runs |
| `name` | `yolo26s_scratch` | Run folder name |
| `pretrained` | `false` | No pretrained weights. `true` is rejected with an architecture YAML as `model`; it needs a `.pt` weights file (see the pretrained variant) |

The other augmentations (mosaic, HSV colour changes, scale, translation and horizontal flip) use the Ultralytics defaults.

Fallbacks for the 8 GB GPU and for Windows:

| Problem | Fallback |
|---|---|
| CUDA out of memory | `--batch -1` (auto-fit), or `--batch 8` |
| Slow data loading or too much RAM used | `--cache disk` |
| Windows data loader errors | `--workers 0` |

Duration and power: one epoch takes about 1.75 to 2.5 minutes on the RTX 4070 Laptop GPU (482 batches of 16 images), so 300 epochs would take 9 to 12 hours. The measured time is in `run_config.json` (`wall_clock_seconds`). Run it on AC power with sleep disabled, and use `--resume` if the run stops. With `cache: ram` the run holds about 7 GB of images in memory; on a laptop with other programs open, `--cache disk` is safer. Note that `--resume` currently restarts with the original settings: other flags such as `--cache` are ignored when resuming.

Outputs in `runs/detect/<name>/`:

```
weights/best.pt       best weights on the validation split (used for evaluation)
weights/last.pt       last epoch (used by --resume)
weights/epochN.pt     checkpoint every save_period epochs
results.csv           per-epoch losses, precision, recall and mAP on the validation split
results.png           training curves (Ultralytics plot)
args.yaml             arguments passed to Ultralytics
run_config.json       resolved config, pretrained: false, dataset_yaml_sha256, wall_clock_seconds
environment.json      Python, platform, torch, CUDA, Ultralytics, GPU name and VRAM
dataset.yaml          copy of the dataset descriptor used for the run
```

A run never overwrites an existing folder. If the name is taken, Ultralytics adds a number (for example `yolo26s_scratch-2`).

Ultralytics analytics sync is turned off when a run starts or resumes. Before training, Ultralytics may download a small model to test that mixed precision works. That file is not used as the weights.

Measured full run (`runs/detect/yolo26s_scratch`): interrupted after epoch 24 and resumed, then stopped by the owner after epoch 70 of 300 while validation mAP@0.5:0.95 was still rising slowly (about +0.007 per 10 epochs). Training time 2.16 h on the NVIDIA GeForce RTX 4070 Laptop GPU, peak about 4.7 GB VRAM. `best.pt` is epoch 68 (validation mAP@0.5 0.993, mAP@0.5:0.95 0.934). The stop is recorded in `run_config.json` (`stopped_by_user_at_epoch: 70`).

### evaluate

Scores trained weights on the held-out test split. The test split is never used for training or for choosing the model.

```powershell
.venv\Scripts\python -m parasite_eggs evaluate --weights runs\detect\yolo26s_scratch\weights\best.pt
```

| Option | Default | Meaning |
|---|---|---|
| `--weights` | required | Weights file, for example `weights\best.pt` |
| `--data` | `data/yolo/dataset.yaml` | Dataset descriptor |
| `--out` | `reports/eval/<run name>` | Output folder. The run name is the run folder of the weights |
| `--split` | `test` | `train`, `val` or `test`. Report numbers use `test` only |
| `--conf` | `0.25` | Confidence threshold for the image-level species metrics |
| `--device` | `0` | CUDA device index |

The report states the split, the number of images, the weights file and the device.

Detection metrics (Ultralytics, box level, all 11 species):

| Metric | Meaning |
|---|---|
| mAP@0.5 | Mean average precision when a predicted box counts as correct at IoU 0.5 |
| mAP@0.5:0.95 | Mean average precision over IoU thresholds 0.50 to 0.95, a stricter test of the box fit |
| Precision | Share of predicted boxes that are correct, averaged over the species |
| Recall | Share of annotated eggs that are found, averaged over the species |

Image-level species metrics (one species per image):

- Each image gets the species of its highest-confidence box, if that confidence is at least `--conf` (0.25 by default). Otherwise the image is "no detection".
- A "no detection" image counts as wrong.
- Accuracy: share of test images with the right species.
- Macro-F1: mean F1 over the 11 species, so each species counts equally.
- Per-species precision, recall and F1 (image level), and the support (number of images).
- Confusion matrix with one row per true species and one column per predicted species, plus a "no detection" column.
- No-detection rate: share of images with no box at `--conf`.

Breakdown by source resolution: for each source resolution in the test split, the number of images, the image-level accuracy and the mAP@0.5. The resolution is a proxy for the capture device, not a device record.

Speed: milliseconds per image for preprocessing, inference and postprocessing, on the named device.

Output files in the evaluation folder (the same names for any detector):

| File | Content |
|---|---|
| `metrics.json` | All scalar metrics, per-species values, per-resolution values and speed |
| `per_class.csv` | One row per species and an `all` row, with detection and image-level metrics |
| `confusion_matrix.csv` | Confusion matrix, including the "no detection" column |
| `confusion_matrix.png` | Confusion matrix as a chart |
| `pr_curve.png` | Precision-recall curves |
| `gallery_correct.jpg` | Grid of correct predictions (at most 16 tiles) |
| `gallery_errors.jpg` | Grid of the worst errors: misclassifications and missed eggs (at most 16 tiles) |
| `report.md` | Markdown report that embeds the charts |

In the galleries, the ground truth is drawn in green and the prediction in red, with the species and confidence.

If the weights file is missing, or the class names in the weights differ from the dataset names, the command stops with an error and exits with status 1. A class mismatch error lists both name lists.

Measured results are in [Results](#results); the full report is `reports/eval/yolo26s_scratch/report.md`. The pretrained variant is evaluated the same way and its report is in `reports/eval/yolo26s_pretrained/`. Pass only detector weights that `train` produced (see [Limitations](#limitations)).

### predict

Detects eggs in new images, for example the unlabelled challenge images.

```powershell
.venv\Scripts\python -m parasite_eggs predict --weights runs\detect\yolo26s_scratch\weights\best.pt --source data\challenge_test\test\data --out reports\predict\challenge_test
```

| Option | Default | Meaning |
|---|---|---|
| `--weights` | required | Weights file |
| `--source` | required | An image file, or a folder. A folder is not searched recursively |
| `--out` | `reports/predict/<source name>` | Output folder. For a folder, the name is the folder name, so give `--out` when the folder is called `data` |
| `--conf` | `0.25` | Confidence threshold. Only detections at or above it are written |
| `--save-annotated` | off | Also write copies with the boxes drawn, in `annotated/` |
| `--device` | `0` | CUDA device index |

Accepted image files: `.jpg`, `.jpeg` and `.png`, in any letter case.

Output files:

- `predictions.csv` with the columns `image, x1, y1, x2, y2, class_id, species, confidence`. There is one row per detection, highest confidence first within an image. Boxes are in original image pixels (one decimal). Confidence has four decimals. An image without a detection has one row with only the `image` column filled, so every input image appears in the file.
- `summary.json` with `n_images`, `n_detections`, `n_images_without_detection`, `n_skipped`, `skipped` (file names), `conf_threshold` and `weights`.
- `annotated/<file name>` (only with `--save-annotated`): a copy of each image with the boxes, species and confidence drawn in.

An unreadable or non-image file is skipped with a warning that names the file. The skipped files are counted in `summary.json`. Input files are never changed. A missing weights file or source path stops the command with an error and exit status 1.

Measured challenge run with the scratch model (`reports/predict/challenge_test`): 2,200 images, 2,278 detections, 87 images (4.0 %) without a detection at confidence 0.25, 0 skipped, median top confidence 0.90. The pretrained model leaves 45 images (2.0 %) without a detection on the same images (`reports/predict/challenge_test_pretrained`). These images cannot be scored here (no labels); see [Limitations](#limitations).

### train-baseline

Trains the ResNet-18 species classifier baseline. It sees the whole image, resized to 448 px, and predicts one species for it. The label is the majority species of the image's label rows. The model starts from the torchvision ImageNet weights (`IMAGENET1K_V1`). torchvision downloads them once over HTTPS, unless they are already cached.

```powershell
.venv\Scripts\python -m parasite_eggs train-baseline --config configs\resnet18_baseline.yaml
```

| Option | Default | Meaning |
|---|---|---|
| `--config` | `configs/resnet18_baseline.yaml` | Config YAML |
| `--device` | `0` (from the config) | CUDA index, or `cpu` to opt in to CPU training |
| `--epochs` | `15` (from the config) | Number of epochs |
| `--name` | `resnet18_baseline` (from the config) | Run name under `runs/classify/` |

Configuration (`configs/resnet18_baseline.yaml`): `arch: resnet18`, `weights: IMAGENET1K_V1`, `imgsz: 448`, `epochs: 15`, `batch: 32`, `lr: 0.0003`, `weight_decay: 0.0001`, `seed: 42`, `workers: 6`, `amp: true`, `project: runs/classify`, `name: resnet18_baseline`. The only augmentation is a horizontal and a vertical flip, each with probability 0.5.

Outputs in `runs/classify/<name>/`: `weights/best.pt` (best epoch by validation accuracy), `weights/last.pt`, `results.csv` and `run_config.json`. A run never overwrites an existing folder. Resuming a classifier run is not implemented.

### evaluate-baseline

Scores the classifier on the held-out test split and writes the same kind of report as the detectors.

```powershell
.venv\Scripts\python -m parasite_eggs evaluate-baseline --weights runs\classify\resnet18_baseline\weights\best.pt
```

| Option | Default | Meaning |
|---|---|---|
| `--weights` | required | Classifier checkpoint (`.pt`) |
| `--data` | `data/yolo/dataset.yaml` | Dataset descriptor |
| `--split` | `test` | `train`, `val` or `test` |
| `--out` | `reports/eval/<run name>` | Output folder |
| `--device` | `0` | CUDA device index |

The checkpoint is loaded with `torch.load(weights_only=True)`. Box metrics (mAP, precision, recall) are empty, because the classifier has no boxes. Image-level accuracy, macro-F1, per-species scores, the no-detection rate and the timing are filled in. The output folder holds `metrics.json`, `per_class.csv`, `confusion_matrix.csv`, `confusion_matrix.png` and `report.md`.

### compare

Compares the evaluated variants in one report and applies the selection rule from [Experiment design](#experiment-design).

```powershell
.venv\Scripts\python -m parasite_eggs compare --eval reports\eval\yolo26s_scratch reports\eval\yolo26s_pretrained reports\eval\resnet18_baseline --runs runs\detect\yolo26s_scratch runs\detect\yolo26s_pretrained runs\classify\resnet18_baseline --out reports\compare
```

| Option | Default | Meaning |
|---|---|---|
| `--eval` | required | Evaluation folders |
| `--runs` | none | Run folders, matched to the evaluation folders by folder name |
| `--out` | `reports/compare` | Output folder |

Each run's initialisation (scratch, COCO-pretrained, ImageNet-pretrained) comes from `run_config.json`. The epochs are the largest `epoch` value in `results.csv`. The output folder holds `comparison.json`, `comparison.md`, `comparison.png` (grouped bars) and `learning_curves.png`. `comparison.md` also has a same-epoch table: the validation mAP@0.5:0.95 of each detector at epoch 30, the smallest final epoch among the detectors.

### explain

Explains the predictions of the detector (occlusion sensitivity) and of the classifier (Grad-CAM) on test images. For each method it shows where the heat falls relative to the egg.

```powershell
.venv\Scripts\python -m parasite_eggs explain --weights runs\detect\yolo26s_pretrained\weights\best.pt --baseline runs\classify\resnet18_baseline\weights\best.pt
```

| Option | Default | Meaning |
|---|---|---|
| `--weights` | required | Detector weights |
| `--baseline` | required | Classifier checkpoint |
| `--data` | `data/yolo/dataset.yaml` | Dataset descriptor |
| `--split` | `test` | `train`, `val` or `test` |
| `--per-class` | `2` | Correct images per species |
| `--out` | `reports/xai` | Output folder |
| `--device` | `0` | CUDA device index |
| `--conf` | `0.25` | Detection confidence threshold |

The selected images are the correct images (`--per-class` per species) and the detector's errors. The measured run used 27 test images. The output folder holds `report.md`, `xai_correct.jpg`, `xai_errors.jpg` and `xai_metrics.json`. The panels show the original image with the boxes, the detector overlay and the classifier overlay. The metrics are the mean energy in the ground-truth box and the pointing-game hit rate, next to the chance energy (the mean box area fraction). Results are in [Results](#results).

### serve (demo web app)

A local page that shows the model at work on one image at a time. Pick one of the 22 test samples (2 per species) or upload your own JPEG or PNG, up to 20 MB and 40 megapixels. The page shows:
- the image with the detected boxes, plus a confidence slider that hides weak boxes;
- the detector's species and confidence, checked against the true species for a sample;
- the baseline classifier's top 3 species;
- the inference time.

```powershell
.venv\Scripts\python -m parasite_eggs serve --weights runs\detect\yolo26s_pretrained\weights\best.pt --baseline runs\classify\resnet18_baseline\weights\best.pt
```

The page shows YOLO and the ResNet baseline side by side, with a line saying whether they agree. Both explanations (YOLO occlusion, ResNet Grad-CAM) load automatically a few seconds after each prediction. Without `--baseline` the page shows YOLO alone.

Then open http://127.0.0.1:8000/ and stop the server with Ctrl+C.

| Option | Default | Meaning |
|---|---|---|
| `--weights` | required | Detector weights |
| `--baseline` | none | Classifier checkpoint; adds its opinion and Grad-CAM |
| `--data` | `data/yolo/dataset.yaml` | Dataset descriptor for the sample picker; without it only uploads work |
| `--host` | `127.0.0.1` | Bind address |
| `--port` | `8000` | Port |
| `--conf` | `0.25` | Confidence threshold for the image-level species and the slider's start value |
| `--device` | `0` | CUDA device index, or `cpu` |

The app is meant for one person on one machine and has no login. It uses only the Python standard library (`http.server`), so it adds no dependency. It answers only requests addressed to `127.0.0.1` or `localhost`, and only JPEG or PNG uploads. It sends strict security headers and never saves an upload. No red-team review was run because the app is not published. Run one before binding it to any address other than `127.0.0.1`.

## Tests

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python -m pytest -m "not gpu"
.venv\Scripts\python -m pytest --cov=parasite_eggs --cov-fail-under=85
```

- Most tests use small synthetic data and run on the CPU.
- Tests marked `gpu` need a CUDA GPU. They are skipped automatically when CUDA is not available. The end-to-end test runs `prepare`, `analyze`, a smoke `train` (one epoch at image size 64), `evaluate` and `predict` on a small synthetic archive.
- The classifier, comparison, explanation and YOLO adapter tests use small synthetic data and fake models, so they run without the GPU.
- Last full run (2026-11-22): 606 passed, 2 GPU tests deselected, total coverage 93.43 % (gate: 85 %).
- The coverage gate is 85 % with branch coverage.

## Project layout

```
AI/
  README.md                       this file
  pyproject.toml                  package metadata, pytest and coverage settings
  requirements.txt                ultralytics==8.4.216, pillow==13.0.0
  requirements.lock.txt           exact versions after installation
  configs/yolo_scratch.yaml       training defaults (scratch variant)
  configs/yolo_pretrained.yaml    pretrained variant (fine-tunes yolo26s.pt, 30 epochs)
  configs/resnet18_baseline.yaml  ResNet-18 baseline classifier
  src/parasite_eggs/
    __main__.py                   command-line entry point
    dataset.py                    prepare
    analysis.py                   analyze
    gpu.py                        check-gpu
    training.py                   train and resume
    evaluation.py                 evaluate
    inference.py                  predict
    classifier.py                 train-baseline and evaluate-baseline
    compare.py                    compare
    xai.py                        explain (occlusion and Grad-CAM)
    detections.py                 detection value object and image-level metrics
    yolo_adapter.py               the Ultralytics detector used by evaluate and predict
    galleries.py, plotting.py     image grids and chart style
  tests/                          pytest suite
  openspec/changes/add-parasite-egg-yolo-detection/   proposal, design, contract, specs
  openspec/changes/add-variants-baseline-xai/         proposal, design, contract, specs, tasks for the variants, baseline and XAI
  Chula-ParasiteEgg-11.zip        labelled archive (read only)
  Chula-ParasiteEgg-11_test.zip   challenge test archive (read only)
  data/                           generated: data/yolo (prepare), challenge images
  runs/detect/                    training runs (generated)
  reports/                        analysis, evaluation and prediction reports (generated)
```

`.gitignore` excludes the zip files, `data/`, `runs/`, `reports/`, `build/` and model weights (`*.pt`, `*.onnx`).

## Results

### Variant comparison

Test split, 1,650 images (150 per species). From `reports/compare/comparison.md`:

| model | init | mAP@0.5 | mAP@0.5:0.95 | species accuracy | macro-F1 | no-detection | inference ms | epochs | training h |
|---|---|---|---|---|---|---|---|---|---|
| yolo26s_scratch | scratch | 0.9932 | 0.9355 | 0.9915 | 0.9927 | 0.0024 | 3.81 | 70 | 2.16 |
| yolo26s_pretrained | COCO | 0.9943 | 0.9408 | 0.9970 | 0.9976 | 0.0012 | 3.84 | 30 | 0.94 |
| resnet18_baseline | ImageNet | – | – | 0.9994 | 0.9994 | – | 6.61 | 15 | 0.54 |

- Same-epoch check: validation mAP@0.5:0.95 at epoch 30 is 0.9084 for scratch and 0.9421 for pretrained. The scratch run's best validation mAP@0.5:0.95 is 0.9336, at epoch 68.
- Winner by the selection rule: **yolo26s_pretrained**. Its test mAP@0.5:0.95 is 0.0053 above the scratch variant, which is more than the 0.005 tie margin.
- H1 is supported. H2 is rejected: the classifier makes 1 error and the pretrained detector makes 5. H3 is supported for the detector (heat in the egg box 17× the chance level) and only weakly for the classifier (2.8×); see the XAI numbers below.
- Errors of the winner: 3 wrong species (Paragonimus spp predicted as Ascaris lumbricoides, Hymenolepis nana predicted as Taenia spp. egg, Hymenolepis nana predicted as Capillaria philippinensis) and 2 images with no detection (Capillaria philippinensis, Enterobius vermicularis).

Each variant was trained once with seed 42. The epoch budgets and schedules differ, so the same-epoch check is a fairness check, not a replacement for the test comparison. See [Limitations](#limitations).

### Explainability (XAI)

Measured on 27 test images: 2 per species plus all of the detector's errors. From `reports/xai/xai_metrics.json`.

| Method | Energy in the ground-truth box | Pointing-game hit rate | Images |
|---|---|---|---|
| Chance (mean box area fraction) | 0.020 | – | – |
| YOLO occlusion (pretrained) | 0.347 | 0.48 | 25 |
| ResNet-18 Grad-CAM | 0.056 | 0.22 | 27 |

- YOLO occlusion scores 25 images. The other 2 had no detection, so there was no box to explain.
- Hypothesis, not a finding: the classifier's evidence lies mostly outside the egg, so its accuracy may partly rest on whole-slide context (a possible shortcut). The detector's evidence concentrates on the egg.
- Caveats: the sample is small, and Grad-CAM is 14 × 14 at the 448 px input.

### Challenge set

On the 2,200 unlabelled challenge images no metric can be computed. The pretrained model leaves 45 images (2.0 %) without a detection, against 87 (4.0 %) for the scratch model. Its predicted images per species range from 121 to 308.

### YOLO26s from scratch

YOLO26s trained from scratch for 70 epochs, `best.pt` (epoch 68), evaluated on the 1,650 held-out test images (150 per species), from `reports/eval/yolo26s_scratch/metrics.json`:

| Metric | Value |
|---|---|
| mAP@0.5 | 0.993 |
| mAP@0.5:0.95 | 0.936 |
| Precision | 0.993 |
| Recall | 0.989 |
| Image-level accuracy (conf 0.25) | 0.992 (1,636 of 1,650) |
| Image-level macro-F1 | 0.993 |
| No-detection rate | 0.0024 (4 images) |
| Inference time per image (ms, preprocess / inference / postprocess) | 0.7 / 3.8 / 0.9 on the RTX 4070 Laptop GPU |

Per species (test split):

| Species | mAP@0.5 | mAP@0.5:0.95 | Image-level F1 |
|---|---|---|---|
| Ascaris lumbricoides | 0.993 | 0.959 | 0.976 |
| Capillaria philippinensis | 0.983 | 0.895 | 0.997 |
| Enterobius vermicularis | 0.995 | 0.907 | 0.997 |
| Fasciolopsis buski | 0.995 | 0.951 | 0.993 |
| Hookworm egg | 0.995 | 0.915 | 1.000 |
| Hymenolepis diminuta | 0.995 | 0.988 | 0.997 |
| Hymenolepis nana | 0.995 | 0.917 | 0.987 |
| Opisthorchis viverrine | 0.995 | 0.890 | 0.993 |
| Paragonimus spp | 0.995 | 0.979 | 0.983 |
| Taenia spp. egg | 0.995 | 0.951 | 0.997 |
| Trichuris trichiura | 0.990 | 0.938 | 1.000 |

- The 14 image-level errors are 10 wrong species and 4 missed eggs (`reports/eval/yolo26s_scratch/gallery_errors.jpg`). Most are blurred or faint images. The most frequent confusion is Ascaris lumbricoides predicted as Paragonimus spp (3 images).
- By source resolution (device proxy), image-level accuracy is 0.99 to 1.00 in every group except 896 x 960 (0.955 on 88 images).
- Box fit (mAP@0.5:0.95) is lowest for Opisthorchis viverrine (0.890), the smallest egg relative to the image (median long side 4.1 % of the image), and Capillaria philippinensis (0.895, 6.2 %).

## Limitations

- **Scratch and pretrained variants.** The scratch variant starts from random weights, as the project requires. Its test mAP@0.5:0.95 is 0.0053 below the pretrained variant (see [Results](#results)). The two runs had different epoch budgets (70 and 30), so the final-test comparison is not fully like for like.
- **One seed per variant.** Each variant was trained once with seed 42, and the epoch budgets and schedules differ (70 epochs, 30 epochs, and 15 for the classifier). No variance is estimated, so small differences may not hold across seeds.
- **XAI sample size.** The explanations use 27 test images, 2 per species plus the detector's errors. Grad-CAM is 14 × 14 at the 448 px input, so its energy and pointing-game numbers are coarse. Both methods show sensitivity, not causality.
- **Resolution is only a proxy for the device.** Two devices can share a resolution, and one device can produce several. The per-resolution breakdown is not a per-device result.
- **Only byte-identical duplicates are checked.** Near-duplicate images across splits are not detected, and they could inflate test scores.
- **Degraded images are not labelled.** Blur, noise and uneven lighting are not annotated, so no metric is given for them.
- **Only load detector weights you trained.** Ultralytics loads `.pt` detector files with full pickle deserialisation (`weights_only=False`), so a `.pt` file from an untrusted source can run code. `evaluate`, `predict` and `explain` are meant for detector weights produced by `train`. Classifier checkpoints are loaded with `weights_only=True`, which restricts loading to tensors and plain containers.
- **Challenge images have no labels, and they look harder.** Predictions on them cannot be scored here. On them, the scratch model gives no detection for 4.0 % of images (0.24 % on the test split), and its predicted species are unbalanced (127 to 295 images per species, although the challenge set is described as 200 per species). The pretrained model gives no detection for 2.0 % and predicts 121 to 308 images per species. The test-split scores above come from the same archive as the training data and should not be read as the challenge score.
- **The scratch run was stopped at epoch 70 of 300.** Validation mAP@0.5:0.95 was still rising slowly, so a longer run would probably fit boxes slightly better; mAP@0.5 had levelled off at about 0.993.
- **One species per image.** The image-level species is the species of the most confident box. Images with several species are scored by that single choice.

## Licence

The code in this repository is released under the [MIT licence](LICENSE).

It depends on Ultralytics, which is not included here and is licensed under AGPL-3.0. Distributing this project together with Ultralytics, or offering it as a network service, must also meet the AGPL-3.0 terms. The Chula-ParasiteEgg-11 dataset is not included and has its own terms.
