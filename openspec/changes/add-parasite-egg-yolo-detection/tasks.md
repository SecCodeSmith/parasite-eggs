# Tasks

## 1. Project setup and GPU check

- [x] 1.1 Create `.venv` with `python -m venv --system-site-packages .venv`, install `ultralytics==8.4.216` from `requirements.txt`, and freeze `requirements.lock.txt`. Verify that `.venv\Scripts\python -c "import ultralytics, torch; print(ultralytics.__version__, torch.__version__, torch.cuda.is_available())"` prints `8.4.216 2.6.0+cu124 True`.
- [x] 1.2 Scaffold `pyproject.toml` (package `parasite_eggs` under `src/`, pytest config with `gpu` marker, coverage settings), `src/parasite_eggs/__init__.py`, `__main__.py` (argparse subcommands `prepare|analyze|check-gpu|train|evaluate|predict`), `configs/`, `tests/`, and a `.gitignore` covering `data/`, `runs/`, `reports/`, `.venv/`, `*.pt`, `*.zip`. Verify that `python -m parasite_eggs --help` lists all six subcommands.
- [x] 1.3 Write failing tests for the GPU check: CUDA missing without a CPU opt-in raises an actionable error, and the report contains device name, VRAM and torch/CUDA versions (mock `torch.cuda`). Then implement `gpu.py` and `check-gpu`. Verify with `pytest tests/test_gpu.py` green and `python -m parasite_eggs check-gpu` naming "NVIDIA GeForce RTX 4070 Laptop GPU".

## 2. Dataset preparation (spec: dataset-preparation)

- [x] 2.1 Add the `tests/conftest.py` synthetic COCO-zip fixture builder (11 classes × 6 images, a multi-box image, an overhanging box, a duplicate pair) and negative variants (traversal name `../evil.jpg`, missing image, unknown category). Verify the fixture zip opens and the negative variants differ only in the intended defect.
- [x] 2.2 Write failing tests for every dataset-preparation scenario: box conversion round-trip within 1 px, multi-box lines, clipping and its counter, downscale 3024×4032 → 960×1280, no upscale, 70/15/15 stratified counts, determinism with the same seed, empty split intersections, `dataset.yaml` with `nc: 11` and ordered names, manifest fields, validation errors before any write, archive untouched. Verify `pytest tests/test_dataset.py` fails for missing implementation, not for test errors.
- [x] 2.3 Implement `dataset.py`: validate first, decode from zip, LANCZOS downscale to long side ≤ 1280, clip and normalise boxes, majority-class stratified split with seed 42, parallel writing, write to a temp folder then rename atomically, `dataset.yaml`, `manifest.csv` (with sha256), `manifest.json`. Verify `pytest tests/test_dataset.py` is green.
- [x] 2.4 Run `python -m parasite_eggs prepare --archive Chula-ParasiteEgg-11.zip --out data/yolo` on the real archive. Verify that `manifest.json` reports 11,000 images (7,700/1,650/1,650), 11,031 boxes minus dropped, and a clipped count of about 101, and that the zip's size and mtime are unchanged.
- [x] 2.5 Document the `prepare` command, its options and its output layout in `README.md`, and verify the documented command runs as written.

## 3. Data analysis and class histogram (spec: data-analysis)

- [x] 3.1 Write failing tests on the fixture dataset: class histogram PNG exists with box counts equal to the labels, per-split table counts, resolution counts summing to the image total, small-object count at a given imgsz, cross-split duplicate pair reported, zero duplicates when distinct, `summary.json` numbers equal the chart data, `report.md` references every PNG, and a missing manifest gives an error naming the path. Verify they fail for missing implementation.
- [x] 3.2 Implement `analysis.py` and the chart helpers in `reporting.py` (matplotlib Agg; horizontal class histogram with count labels; grouped per-split chart; box-size histograms in px and relative with the 16 px line; resolution counts; boxes per image) and the `analyze` command. Verify `pytest tests/test_analysis.py` is green.
- [x] 3.3 Run `python -m parasite_eggs analyze --data data/yolo --out reports/analysis` on the real dataset. Verify the class histogram shows 11 bars (e.g. Ascaris lumbricoides 1,009 boxes), the per-split table shows about 700/150/150 per species, and the duplicate section is filled in. Open the PNGs and check that labels are readable.
- [x] 3.4 Document `analyze` and the meaning of each chart in `README.md`, and verify the documented command runs as written.

## 4. YOLO from-scratch training on the RTX 4070 (spec: detector-training)

- [x] 4.1 Write `configs/yolo_scratch.yaml` (model `yolo26s.yaml`, `pretrained: false`, epochs 300, patience 50, imgsz 640, batch 16, amp, cache ram, workers 8, seed 42, deterministic, flipud 0.5, save_period 10). Write failing tests for config loading and CLI overrides (`--epochs 50 --imgsz 640` recorded), smoke-mode settings (`epochs=1, fraction=0.05`), `run_config.json` containing `pretrained: false`, `environment.json` fields, no overwrite of an existing run folder, and the resume path selecting `weights/last.pt`. Mock the Ultralytics trainer. Verify they fail for missing implementation.
- [x] 4.2 Implement `training.py`: GPU check unless `--device cpu`, `settings.update({"sync": False})`, `__main__` guard, `exist_ok=False`, write `run_config.json`/`environment.json`/wall-clock time, `--smoke`, `--resume`. Verify `pytest tests/test_training.py` is green.
- [x] 4.3 Run `python -m parasite_eggs train --smoke --name smoke` on the real dataset. Verify it exits 0, logs the RTX 4070, and writes `runs/detect/smoke*/weights/best.pt`, `results.csv`, `run_config.json` (`pretrained: false`) and `environment.json`. If it runs out of memory, re-run with `--batch -1` and record the working batch size in the config.
- [x] 4.4 Document `train` (full run, smoke, resume, OOM and Windows-worker fallbacks, expected duration, running on AC power with sleep disabled) in `README.md`, and verify the smoke command runs as documented.

## 5. Evaluation on the held-out test split (spec: detection-evaluation)

- [x] 5.1 Write failing tests for `detections.py`: the `Detection` value object, top-confidence selection at the threshold, `NO_DETECTION` handling, accuracy 0.75 on the 4-pair case, macro-F1 and the confusion matrix with a "no detection" column on hand-made cases. Verify they fail for missing implementation.
- [x] 5.2 Implement `detections.py`. Verify `pytest tests/test_detections.py` is green.
- [x] 5.3 Write failing tests for `evaluation.py` with a mocked detector: default split is `test`, `metrics.json` keys match the fixed schema, the same file layout for two different weights, per-group table built from the manifest, galleries written, and precise errors for missing weights, missing split and class-name mismatch (both lists shown). Verify they fail for missing implementation.
- [x] 5.4 Implement `evaluation.py` and the `evaluate` command: Ultralytics `val(split="test", conf=0.001)` for detection metrics and speed, `predict(conf=0.25)` for image-level metrics, per-resolution-group `val` through temporary image lists, galleries, `metrics.json`, `per_class.csv`, `confusion_matrix.csv/.png`, `pr_curve.png`, `report.md`. Verify `pytest tests/test_evaluation.py` is green.
- [x] 5.5 Run `python -m parasite_eggs evaluate --weights runs/detect/smoke/weights/best.pt` (the folder name may be auto-incremented). Verify that `reports/eval/smoke/` contains every file in the schema and that `report.md` states `split: test` with 1,650 images and names the GPU in the speed section. A smoke model will score low; this checks the pipeline, not accuracy.
- [x] 5.6 Document `evaluate`, every metric and the report layout in `README.md`, and verify the documented command runs as written.

## 6. Inference with species and confidence (spec: egg-detection-inference)

- [x] 6.1 Write failing tests for `inference.py` with a mocked detector: single image gives sorted detections with in-bounds boxes and confidence in [0, 1], empty list below the threshold, folder mode is non-recursive with `.jpg/.jpeg/.png` only, CSV columns and empty-field rows, a corrupt image is skipped with a warning and counted, missing weights or source gives an error naming the path, annotated copies leave inputs unchanged. Verify they fail for missing implementation.
- [x] 6.2 Implement `inference.py` and the `predict` command (`predictions.csv`, `summary.json`, optional `--save-annotated`). Verify `pytest tests/test_inference.py` is green.
- [x] 6.3 Extract `Chula-ParasiteEgg-11_test.zip` to `data/challenge_test/` (zip entries checked for traversal before extraction) and run `predict` with the smoke weights. Verify the CSV covers all 2,200 image names and `irfanview/i_view32.ini` is ignored.
- [x] 6.4 Document `predict` in `README.md`, and verify the documented command runs as written.

## 7. Integration, full training run and final verification

- [x] 7.1 Add the `@pytest.mark.gpu` end-to-end test: prepare the fixture, train 1 epoch at imgsz 64, evaluate, predict, and check the report files and CSV columns. Verify it passes on this laptop and is skipped when CUDA is mocked away.
- [x] 7.2 Run the full suite `pytest --cov=parasite_eggs --cov-fail-under=85`. Verify all tests (including `gpu`) are green and coverage is at least 85%, with the raw summary lines recorded.
- [x] 7.3 Dependency and path-safety check: run a vulnerability check on `requirements.lock.txt` (PyPI advisory lookup for `ultralytics` and its resolved dependencies) and review that every file path built from archive or label content is validated as a plain base name. Verify no high or critical findings remain open, and fix any with their own test.
- [x] 7.4 Start the full from-scratch training `python -m parasite_eggs train --name yolo26s_scratch` on the RTX 4070 (several hours; resume with `--resume` if interrupted). Verify `results.csv` shows val mAP@0.5 rising over epochs and the run ends by early stopping or after 300 epochs with `best.pt` saved. (Owner decision 2026-11-22: stopped after epoch 70 of 300 while val mAP@0.5:0.95 was still rising slowly; recorded in run_config.json.)
- [x] 7.5 Evaluate the full run with `python -m parasite_eggs evaluate --weights runs/detect/yolo26s_scratch/weights/best.pt`. Verify `reports/eval/yolo26s_scratch/report.md` holds the per-class table, image-level accuracy and macro-F1, the confusion matrix, the per-resolution breakdown, speed and both galleries, and that the numbers in `report.md` match `metrics.json`.
- [x] 7.6 Finish `README.md` with the end-to-end workflow (setup → prepare → analyze → train → evaluate → predict), the headline results from 7.5, the limitations (from-scratch training, resolution as a device proxy, only exact duplicates checked) and the AGPL note. Verify every README command was run in this change.

## Workflow follow-up

- Follow-up changes (not tracked here): Faster R-CNN comparison detector and ResNet classification baseline, reusing `data/yolo/manifest.csv` and the `metrics.json` schema. Optionally a pretrained YOLO26s comparison.
- Archive this change after review once all tasks are green.
