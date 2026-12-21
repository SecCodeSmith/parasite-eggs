# Proposal

## Why

The goal is to find an intestinal parasite egg in a microscope image (bounding box) and name its likely species with a confidence score. The project has only the raw Chula-ParasiteEgg-11 archives so far: no code, no YOLO-format data, no data analysis and no trained model. This change adds the first working pipeline: analyse the data, train our own YOLO detector on the laptop's RTX 4070, and measure how well it works.

Observed facts about the data, which differ from the original brief:
- `Chula-ParasiteEgg-11.zip` holds **11,000 labelled images** (1,000 per class, 11,031 boxes, 27 images with 2 boxes and 2 with 3). The labels are in **COCO JSON** (`labels.json`), **not YOLO format**. 101 boxes extend slightly past the image edge.
- `Chula-ParasiteEgg-11_test.zip` holds **2,200 images without labels** (the hidden ICIP 2022 challenge test set). It cannot be used to compute metrics.
- Images come from many devices: 13 resolutions, from 896×960 to 3024×4032.

Decisions made with the owner: use the **full 11k labelled set** (not a 2,200-image subset), train **Ultralytics YOLO from scratch** (random init, no pretrained weights), limit this change to **data analysis + YOLO**, and write everything in **English**.

## What Changes

- Convert the COCO-labelled archive into a YOLO-format dataset: read images straight from the zip, downscale them to a capped long side, clip out-of-bounds boxes, and split them stratified per class into train/val/test (70/15/15) with a fixed seed. The output includes a dataset YAML and a split manifest.
- Data analysis report: **class histogram** (boxes and images per class, overall and per split), box size distribution, image resolution (a proxy for the capture device), and boxes per image. It is saved as PNG charts plus a machine-readable summary.
- YOLO training from scratch on the local GPU (RTX 4070 Laptop, 8 GB), started with one command: a GPU check that fails loudly if CUDA is unavailable, a smoke-run mode, a reproducible configuration, and recorded run artefacts (weights, curves, the config used).
- Evaluation of the trained YOLO on the held-out test split: detection metrics (mAP@0.5, mAP@0.5:0.95, precision, recall, per class), image-level species classification metrics (accuracy, macro-F1, confusion matrix) from the top-confidence detection, a breakdown by resolution group, inference speed, and annotated sample predictions. Saved as a report.
- Inference command: given an image or a folder (e.g. the unlabelled 2,200 challenge images), return the box, species and confidence for each detected egg.
- Project scaffolding: Python package, pinned dependencies, pytest suite with small synthetic fixtures, and a README with the run commands.

Out of scope for this change: the Faster R-CNN comparison and the ResNet classifier baseline. They will be later changes that reuse the same split, analysis and evaluation outputs. Pretrained or fine-tuned YOLO variants and the 200-per-class subset are also out of scope.

## Capabilities

### New Capabilities
- `dataset-preparation`: Turn the raw COCO-labelled archive into a validated, reproducible YOLO-format train/val/test dataset with a manifest.
- `data-analysis`: Describe the prepared dataset with a class histogram and box, resolution and per-split statistics, as charts and a summary.
- `detector-training`: Train an object detector from scratch on the local GPU with a reproducible, recorded configuration (YOLO now, other detectors later).
- `detection-evaluation`: Score a trained detector on the held-out test split with detection metrics and image-level species metrics, and write a comparable report.
- `egg-detection-inference`: Run a trained detector on new images and report each egg's box, species and confidence.

### Modified Capabilities
<!-- None: openspec/specs/ is empty; this is the first change. -->

## Impact

- **New code**: a Python package (`src/parasite_eggs/`), tests (`tests/`), `pyproject.toml`/`requirements.txt`, `README.md`, `.gitignore`.
- **New data and outputs on disk** (git-ignored, regenerable): `data/yolo/` (about 1–2 GB of downscaled images and labels), `runs/` (training runs), `reports/` (analysis and evaluation). The raw zips stay read-only and are never modified.
- **Dependencies**: adds `ultralytics==8.4.216` (AGPL-3.0, acceptable for academic use) and its runtime requirements (`opencv-python`, `polars`, etc.). It reuses the existing CUDA build `torch==2.6.0+cu124` / `torchvision==0.21.0+cu124` on Python 3.13.
- **Hardware**: a full from-scratch run keeps the RTX 4070 Laptop GPU busy for several hours, roughly 4–8 h for 300 epochs at 640 px, depending on early stopping.
