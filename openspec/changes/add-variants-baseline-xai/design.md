# Design

## Context

See proposal.md for the motivation. The course asks for (1) a design of experiment, (2) a justified best variant and (3) an XAI layer on unseen data. This change supplies the baseline, the second variant, the comparison and the explanations on top of the existing pipeline.

Observed facts (code read on 2026-11-22):
- `training.py` already carries the pretrained variant: `TrainingConfig.pretrained` (training.py:56), `_check_initialisation` rejecting `pretrained: true` without a `.pt` model ("weights file") and a `.pt` model without `pretrained` ("scratch") (training.py:72-80), `ultralytics_train_kwargs` passing `pretrained` through via `asdict` (training.py:97-101), and `_pretrained_weights_sha256` writing `pretrained_weights_sha256` into `run_config.json` (training.py:120-125, `train`). Tests: `tests/test_training.py:203-254`. `configs/yolo_pretrained.yaml` exists (30 epochs, name `yolo26s_pretrained`).
- `evaluation.py` holds the report helpers the classifier needs, all private: `_load_dataset` (:152), `_require_same_classes` (:165), `_split_images` (:173), `_resolutions` (:188), `_read_label_file` (:221), `_write_per_class_csv` (:287), `_write_confusion_csv` (:311), `_write_confusion_png` (:319). `ClassMismatchError`, `METRICS_KEYS` and `default_eval_dir` are already public. `_report_markdown` (:394) formats every metric with `:.4f` and would crash on null values.
- `detections.image_level_metrics` (detections.py:60-90) takes `y_true`, `y_pred` (with `NO_DETECTION` = -1) and class names and returns accuracy, macro-F1, per-class scores and a confusion matrix with a "no detection" column. It is detector-agnostic.
- `YoloDetector` (yolo_adapter.py:37-110) is the only place that calls Ultralytics at inference; `_detections_of` (:115-135) turns a result into sorted, clamped `Detection`s. `predict` takes paths only. `PREDICT_BATCH_SIZE` is 16, `SCORING_CONFIDENCE` 0.001.
- `training.py` private helpers `_sha256_of` (:116), `_environment` (:127) and `_write_json` (:142) are what a classifier run folder also needs. No test refers to them by name (grep of `tests/`).
- `galleries.py` offers `draw_boxes`, `GROUND_TRUTH_COLOR` (green), `PREDICTION_COLOR` (red), `TILE_SIZE_PX` and `save_gallery([])`, which writes a "no errors" tile (galleries.py:80-86). `plotting.new_figure` and `save_figure` give the shared chart look.
- `pyproject.toml` pins `torch==2.6.0` and `torchvision==0.21.0`, so no dependency change is needed.
- Real data: 7,700 / 1,650 / 1,650 images; 3 empty label files (2 train, 1 val, 0 test). The scratch YOLO reaches test mAP@0.5:0.95 0.9355, accuracy 0.9915; Ultralytics `inference` speed 3.8 ms per image; its `results.csv` has the column `metrics/mAP50-95(B)` and 70 rows.

Assumptions (not verified): the torchvision ResNet-18 forward pass at 448 px is of the order of a few milliseconds on the RTX 4070; the ImageNet weights download works on the owner's network or is already cached.

## Goals / Non-Goals

**Goals:**
- A baseline that is cheap, honest and evaluated like the detectors, so the comparison is like for like on species accuracy and macro-F1.
- A comparison whose winner follows a rule written before the numbers are seen.
- XAI that is quantified (two numbers per method), not only pretty pictures.
- Every new function testable on CPU with tiny synthetic data and fakes; nothing downloads or touches the GPU in unit tests.

**Non-Goals:**
- A `Detector` base class (still one real detector plus a classifier with a different interface; wait for a third real use).
- Resume for the classifier, hyperparameter search, other CAM methods, model export.

## Decisions

### D1. Experiment design (stage 1 of the course)
**Hypotheses**, stated before the comparison is run:
- H1: pretrained fine-tuning (YOLO26s from COCO weights, 30 epochs) matches or beats from-scratch training (70 epochs of a 300-epoch schedule) on test mAP@0.5:0.95 at a fraction of the training time.
- H2: a detector's image-level species accuracy is at least that of a whole-image ResNet-18 baseline, because boxes focus the decision on the egg. The baseline's accuracy is expected to be high (the dataset has about one egg per image), so H2 may fail; reporting that is the point of having a baseline.
- H3: both methods' heat concentrates on the egg: the mean energy in the ground-truth box is clearly above the box's area fraction (the value a uniform map would score).

**Metrics:** detectors: test mAP@0.5, mAP@0.5:0.95 (primary), precision, recall. All models: image-level species accuracy, macro-F1, no-detection rate, inference ms per image. Cost: epochs and training hours. XAI: energy in box and pointing-game hit rate.

**Baseline:** ResNet-18 (D4). **Variants:** YOLO26s scratch, YOLO26s pretrained.

**Pre-registered selection rule** (the exact text is `compare.SELECTION_RULE`): the primary metric is test mAP@0.5:0.95 among detectors; detectors within 0.005 of the best are tied; ties are broken by higher species accuracy, then lower inference latency, then name. The classifier is compared on species accuracy and macro-F1 only and cannot win. The tolerance 0.005 is about the size of a one-image shift in accuracy at 1,650 images and is therefore smaller than anything worth acting on. Validation data are used for epoch selection inside each run only; every number in the comparison is on the test split.
*Alternative rejected:* choosing the winner by accuracy: with accuracy near 99 % it cannot separate detectors, and mAP@0.5:0.95 also rewards box quality.

### D2. Pretrained YOLO variant (already implemented)
Recorded in the `detector-training` delta. `pretrained: true` is valid only with a `.pt` model and a `.pt` model only with `pretrained: true`, so a run can never be mislabelled; the weights SHA-256 pins which COCO weights were used. The shipped config differs from the scratch one in exactly `model`, `pretrained`, `name`, `epochs` (tested). 30 epochs, not 70, because fine-tuning converges quickly; the comparison therefore adds the same-epoch table (D7).
*Note for the leader:* the delta is MODIFIED against requirements that live in the not-yet-archived change `add-parasite-egg-yolo-detection`. `openspec archive` of this change fails on a missing base requirement unless that change is archived first (or the base specs are synced).

### D3. Shared helpers become public instead of being copied
- `evaluation.py`: drop the underscore of `load_dataset`, `require_same_classes`, `split_images`, `resolutions`, `read_label_file`, `write_per_class_csv`, `write_confusion_csv`, `write_confusion_png`. Behaviour is unchanged; callers inside the module are renamed. The classifier imports them. `write_per_class_csv` already writes empty cells for `None` values (csv writer), so the classifier passes `None` for the detection columns.
- `training.py`: `_environment` becomes `environment_report`, `_sha256_of` becomes `sha256_of`, `_write_json` becomes `write_json`. The classifier imports them.
- `gpu.py` gains `device_name(device: str) -> str` (GPU name or `"cpu"`); `YoloDetector.device_name` delegates to it so the classifier does not copy that logic.
- `dataset.majority_class`, `detections.image_level_metrics`/`NO_DETECTION`/`Detection`/`image_prediction`, `plotting.new_figure`/`save_figure` and `galleries.draw_boxes`/colours/`save_gallery([])` are used as they are.
- The detector `report.md` builder stays in `evaluation.py` (it formats mAP values); the classifier writes a shorter `report.md` of its own. *Alternative rejected:* teaching `_report_markdown` about nulls: it would make the detector report code branch on the detector kind.
*Alternative rejected for all of the above:* a new `report_common.py` module. It moves code with no behaviour gain and churns the tests that import `evaluation`.

### D4. ResNet-18 baseline (`classifier.py`)
- **Why ResNet-18 at 448 px, one label per image:** the cheapest standard CNN; ImageNet weights make 15 epochs enough; 448 px keeps more egg detail than 224 within 8 GB. The label is the majority class of the label rows (`dataset.majority_class`), the same rule the split used. The classifier has no localisation, which is the point of the baseline.
- **Empty labels:** `image_label` raises `EmptyLabelError`; `build_samples` catches it per image, logs one warning with the count and records `skipped_unlabelled_images` in `run_config.json`. Reason: the real train and val splits contain 3 empty label files, so failing the whole run would make the baseline unrunnable. This is the one place that softens the "typed error" decision; the error itself is still raised and tested. The test split has none, so evaluation numbers cover all 1,650 images.
- **Preprocessing:** `letterbox_geometry` computes scale and padding once and is used by `letterbox` (forward) and by `xai.crop_letterbox` (back), so the two cannot drift apart. Pad value 114 matches Ultralytics' letterbox. Interpolation: Pillow bilinear (`Image.Resampling.BILINEAR`) on a copy; the resize target is `round(side * scale)` with the padding split as `floor(pad / 2)` on the first side.
- **Augmentation:** only flips, each p = 0.5. Reason: microscope views have no "up" (same reasoning as `flipud: 0.5` in the YOLO config) and colour/scale augmentation would add confounders to the baseline. The flips come from `np.random.default_rng([seed, epoch, index])`, so they are reproducible and independent of worker count; the dataset exposes `set_epoch`, and the loader must not use persistent workers.
- **Training:** AdamW (lr 3e-4, weight decay 1e-4), `CosineAnnealingLR` over the epochs stepped once per epoch, cross-entropy, `torch.amp.autocast("cuda")` and `GradScaler` only when the device is CUDA and `amp` is true. Best epoch by validation accuracy, ties by lower validation loss. `results.csv` is appended and flushed every epoch and `last.pt` is rewritten every epoch, so an interrupted run keeps its partial record.
- **Seams:** `ModelFactory = Callable[[ClassifierConfig, int], nn.Module]` (config, number of classes) and `LoaderFactory = Callable[[ClassifierConfig, str], DataLoader]` (config, split; the loader for `"train"` shuffles and augments, others do not). Defaults: `build_model` (torchvision ResNet-18, `fc` replaced) and `make_loader`. Tests inject a tiny CNN and in-memory loaders and use `weights: null` and `device: cpu`, so nothing downloads. Train still reads class names from the dataset YAML, so a tiny YAML is part of the test fixture.
- **Run folder:** `<project>/<name>`, or the next free `name2`, `name3`, ... (mirrors Ultralytics, tested like the YOLO "two runs same name" scenario).
- **Checkpoint safety (security):** `torch.load(path, map_location="cpu", weights_only=True)` is the only loader. `weights_only=True` restricts unpickling to tensors, containers and primitives, so a `.pt` with a malicious `__reduce__` fails to load. Any `pickle.UnpicklingError`, `RuntimeError` or `ValueError` from the loader and any missing field become `CheckpointError`. The `arch` field is checked against a whitelist (`resnet18`) before a model is built, so no field of the file ever selects code. The checkpoint stores `class_names` so evaluation and XAI can refuse a dataset with different classes.
- **Evaluation:** `evaluate_classifier` reads each image with Pillow (RGB), runs `predict_probabilities` in chunks of `batch`, takes the argmax as the species and calls `image_level_metrics(truth, predicted, class_names)`. `speed_ms` is `{"inference": <ms per image>}` from `measure_inference_ms`: batch size 1, 5 warm-up passes, mean over the first 100 images of the split, `torch.cuda.synchronize()` around the timing on CUDA, pre-processed tensors (so I/O and resize are excluded, like Ultralytics' separate preprocess time). Per-resolution `per_group` uses `resolutions` from the manifest; `map50` is null there.
- **Device:** `resolve_device("0")` is `cuda:0` (after `gpu.require_cuda`), `"cpu"` is the CPU.

### D5. Comparison (`compare.py`)
- Linking evaluation and run folders by folder name: `default_eval_dir` already names the evaluation folder after the run folder (`weights.parent.parent.name`), and both YOLO and the classifier follow it. *Alternative rejected:* matching on the `weights` path stored in `metrics.json` (relative or absolute, Windows backslashes, moved folders).
- Task is derived from the data (`map50_95` null means classifier), not from a name list, so a new classifier needs no change here.
- Initialisation comes from `run_config.json["pretrained"]` (both trainers write it): detector true = `COCO-pretrained`, classifier true = `ImageNet-pretrained`, false = `scratch`, no run folder = `unknown`.
- Epochs are the largest `epoch` value in `results.csv`, not the configured 300: the scratch run stopped at 70 by owner decision and the table must say what was trained.
- Tie rule: candidates are detectors whose `map50_95 >= best - 0.005 - 1e-9` (the epsilon makes "exactly 0.005" a tie despite floating point). Then max accuracy, then min latency, then name. `decided_by` is the first criterion that left a single candidate (`map50_95`, `accuracy`, `latency`, `name`). A missing latency counts as infinity.
- Same-epoch table: N is the smallest final epoch among detector runs that have a curve; a run that lacks epoch N raises `CompareError`. The report notes that the schedules differ (the scratch run's learning-rate decay assumed 300 epochs, the pretrained 30), so the same-epoch values are a fairness check and not a replacement for the final-test comparison.
- Latency caveat for the notes: YOLO's `inference` excludes pre/post-processing (and NMS-free post), the classifier's is a forward pass at batch 1; both are model-only milliseconds per image.
- Charts use `plotting`. Grouped bars skip null values. CSV header names are stripped of whitespace before lookup.

### D6. Occlusion and Grad-CAM (`xai.py`)
- **Occlusion** (black-box, works for the NMS-free YOLO head without gradients): grid positions from `grid_starts(length, patch, stride)`; each occluded copy fills the patch with the image's mean colour (rounded per channel, uint8); the scores come from an injected `score_fn(list[ndarray]) -> list[list[Detection]]`, batched. The explain command passes `lambda images: detector.predict_arrays(images, OCCLUSION_CONF)` with `OCCLUSION_CONF = 0.001`. Reason: at the 0.25 reporting threshold a score would jump from 0.9 to 0 and the map would be binary; a low confidence floor keeps the drop graded. Importance = base score minus occluded score, signed (a negative value means the patch was hiding evidence or distracting).
- **Cost:** for a 1280 by 960 image the default patch 128 and stride 64 give 19 by 14 = 266 occluded copies. At roughly 10 ms per copy that is about 3 s per image, so about 25-35 images take 1-2 minutes. (Estimate, not measured.)
- **Patch grid to heat map:** `occlusion_map` returns the grid (rows by columns). `patch_grid_to_heatmap` paints each cell's value onto a full-size canvas over its patch and divides by the overlap count, which places the evidence at the right pixels. *Alternative rejected:* bilinear `upsample_to` on the grid: it stretches cell centres to span the image and shifts the evidence by up to half a patch at the borders, which is up to 5 % of the long side and would bias the pointing game. `upsample_to` is kept for generic bilinear resizing of a map (used for Grad-CAM, and by tests).
- **Grad-CAM:** a forward hook stores the layer activations; `torch.autograd.grad(logit, activations)` gives the gradients, so no backward hook is needed and no parameter `.grad` is touched. The cam is `relu(sum_k mean(grad_k) * act_k)`, upsampled bilinearly to the input size and min-max normalised to [0, 1] (zeros when the maximum is 0). Hooks are removed in a `finally`. The layer for ResNet-18 is `model.layer4`, via `default_gradcam_layer`. At imgsz 448 its map is 14 by 14, which is why the report calls Grad-CAM coarse.
- **Letterbox back-projection:** the Grad-CAM map is defined on the letterboxed square, so `crop_letterbox(square_map, (H, W), imgsz)` removes the padding using `classifier.letterbox_geometry` and resizes to the original `(H, W)`.
- **Box helpers:** `energy_in_box` = sum of positive heat inside the box over the sum of all positive heat (0 if none). `pointing_hit`: argmax inside the box and the maximum is positive. A pixel is inside when its row index is in `[floor(y1), ceil(y2))` and its column in `[floor(x1), ceil(x2))`, clamped to the map. IoU for the target score is a private `box_iou` in `xai.py` (its only user; move it to `detections.py` on a second use).
- **What is explained:** the model's own prediction (YOLO: its top detection at `conf`; ResNet: its argmax class), not the ground truth, so errors show why the model went wrong. Agreement is measured against the ground-truth box (largest box of the majority class) for both methods, so the two numbers are comparable. The report adds `chance_energy` = mean box area fraction, because a uniform heat map would score that energy; without it "0.6 inside the box" cannot be read.
- **Selection:** `per_class` correct images per species chosen with `np.random.default_rng(42)` over the file-name-sorted candidates (`rng.choice(..., replace=False)`, then sorted back to file-name order) from images YOLO got right; all errors (wrong species or no detection) up to `MAX_ERROR_PANELS = 12`, most confident first. The cap is my addition: with the 99.2 % detector there are about 14 errors out of 1,650, and a weaker model must not trigger hundreds of 3-second explanations.
- **Panels:** three tiles per row (original with boxes, YOLO overlay, ResNet overlay), tile size `PANEL_TILE_PX`, jet colour map over the positive part of the map scaled to its maximum, alpha 0.45. Boxes drawn with `galleries.draw_boxes` and its colours.
- **`predict_arrays`:** arrays are **RGB**, the project convention (Pillow everywhere). Ultralytics treats NumPy input as BGR (OpenCV convention), so the adapter passes `image[..., ::-1]`. Output uses the existing `_detections_of`. Chunked by `PREDICT_BATCH_SIZE`. Tested with a fake `ultralytics.YOLO`.

### D7. CLI
`__main__.py` (leader-owned) gets `train-baseline`, `evaluate-baseline`, `compare`, `explain` and entries in `COMMAND_MODULES`: `classifier`, `classifier`, `compare`, `xai`. The `run_cli` functions turn the expected errors into exit code 1 (the exact exception lists are in contract.md).

### D8. Testing strategy
- Classifier: a tiny synthetic dataset fixture (5-6 classes, 4 images per class per split, 40-80 px, plus one empty label file and a manifest) and a tiny CNN. All training tests use `weights: null`, `device: cpu`, 1-2 epochs.
- Compare: hand-written `metrics.json`, `results.csv` (with padded Ultralytics headers) and `run_config.json` fixtures; no models.
- XAI: pure-function tests on small arrays; Grad-CAM on a hand-built network; `explain` with fake detector and classifier objects.
- Adapter: monkeypatched `ultralytics.YOLO`.
- One `gpu`-marked end-to-end test (train-baseline at 64 px, evaluate-baseline, compare, explain on the existing e2e fixture) may be added by the tester; it is skipped without CUDA.
- Gate: `pytest --cov=parasite_eggs --cov-fail-under=85`.

## Risks / Trade-offs

- [Baseline accuracy may be as high as YOLO's, since one egg per image] -> reported as is; H2 may be rejected, and the comparison states that the classifier cannot win by rule.
- [Unequal schedules (70 vs 30 epochs) make the final-test comparison not fully like for like] -> same-epoch table and an explicit note; no claim beyond the rule.
- [ImageNet weights download in `train-baseline`] -> one HTTPS download by torchvision (hash-checked), documented in the README; the owner can pre-cache it; tests use `weights: null`.
- [Occlusion is slow and approximate] -> grid of about 266 copies per image, at most about 35 images; Grad-CAM is coarse (14 by 14); both are labelled as sensitivity, not causality.
- [Heat maps explain the model's evidence, which need not match a pathologist's reading] -> `chance_energy` and the pointing game give a quantitative anchor; no clinical claim.
- [Checkpoint deserialisation] -> `weights_only=True`, whitelisted `arch`, typed `CheckpointError`, a negative test with a `__reduce__` payload, and a red-team pass.
- [Renaming private helpers] -> pure renames, covered by the existing evaluation and training tests, which must stay green.

## Migration Plan

No data migration. Rollback: delete the new modules, configs and four CLI entries, and revert the renames. Existing runs and reports are untouched.
