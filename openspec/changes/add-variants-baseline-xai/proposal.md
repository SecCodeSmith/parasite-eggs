# Proposal

## Why

The project must meet three course stages: (1) a design of experiment with hypotheses, metrics, a baseline and variants; (2) a comparison of the variants with the best one justified by the metrics; (3) a final evaluation on unseen data plus an explainability (XAI) layer.

Observed facts (read from the repository on 2026-11-22):
- One detector exists: YOLO26s trained from scratch for 70 of 300 planned epochs (`runs/detect/yolo26s_scratch`). On the 1,650 test images it reaches mAP@0.5 0.993, mAP@0.5:0.95 0.936 and image-level species accuracy 99.2 % (`reports/eval/yolo26s_scratch/metrics.json`). There is no baseline to put it against, no second variant and no comparison report.
- The detector never explains itself: there is no view of which pixels drive a species decision.
- The earlier change `add-parasite-egg-yolo-detection` listed "pretrained YOLO variant" and "ResNet classifier baseline" as follow-ups and promised that they reuse `data/yolo/manifest.csv` and the `metrics.json` schema.
- Of the 11,000 label files, 3 are empty (2 train, 1 val, 0 test; the 3 boxes dropped during preparation), so a classifier cannot assume every image has a label.

## What Changes

- **Pretrained YOLO variant** (already implemented test-first by the team leader): `training.load_config` accepts `pretrained: true` with a `.pt` weights model, `run_config.json` records the weights hash, and `configs/yolo_pretrained.yaml` fine-tunes `yolo26s.pt` for 30 epochs. Recorded as a MODIFIED requirement of `detector-training`.
- **ResNet-18 baseline classifier** (`parasite_eggs/classifier.py`, `configs/resnet18_baseline.yaml`): one species per image from the full image, ImageNet-pretrained ResNet-18, trained on the same split, evaluated into the same `metrics.json` layout as the detectors. Commands `train-baseline` and `evaluate-baseline`.
- **Variant comparison** (`parasite_eggs/compare.py`): a table, grouped-bar chart, validation learning curves and a same-epoch table across all evaluated models, with a pre-registered selection rule that names the winner. Command `compare`.
- **Explainability** (`parasite_eggs/xai.py`, `YoloDetector.predict_arrays`): occlusion sensitivity maps for YOLO and Grad-CAM for the ResNet, panels for correct and wrongly classified test images, and two numbers per method (energy in the ground-truth box, pointing-game hit rate). Command `explain`.
- Small refactors so the new modules reuse existing helpers instead of copying them: the private report helpers of `evaluation.py` and the private run-record helpers of `training.py` become public.

Out of scope: Faster R-CNN, hyperparameter search, a second classifier architecture, resuming a classifier run, class-activation methods other than Grad-CAM and occlusion, model export.

## Capabilities

### New Capabilities
- `baseline-classifier`: Train and evaluate a ResNet-18 whole-image species classifier on the prepared split, with safe checkpoints and a detector-compatible evaluation report.
- `variant-comparison`: Compare evaluated detector and classifier runs in one report under a pre-registered selection rule.
- `explainability`: Explain YOLO (occlusion) and ResNet (Grad-CAM) predictions on test images and quantify how well the heat falls on the egg.

### Modified Capabilities
- `detector-training`: allows a pretrained (fine-tuned) variant next to the from-scratch run and records its weights hash.

## Impact

- **New code**: `src/parasite_eggs/classifier.py`, `compare.py`, `xai.py`; `configs/resnet18_baseline.yaml`; four new CLI subcommands in `__main__.py` (leader-owned file); new tests (`tests/test_classifier.py`, `test_compare.py`, `test_xai.py`, `test_yolo_adapter.py`).
- **Changed code**: `yolo_adapter.py` (`predict_arrays`), `evaluation.py` and `training.py` (helpers renamed public, behaviour unchanged), `gpu.py` (`device_name`).
- **Dependencies**: none. `torch==2.6.0` and `torchvision==0.21.0` are already pinned in `pyproject.toml`.
- **Compute and network**: ResNet-18 fine-tuning is small (about 15 epochs at 448 px). `train-baseline` downloads the torchvision ImageNet weights once (about 45 MB, HTTPS, hash-checked by torchvision) unless they are cached. Tests never download or use the GPU, except one `gpu`-marked end-to-end test.
- **Security**: classifier checkpoints are loaded with `torch.load(weights_only=True)` so a tampered `.pt` file cannot execute code. This is security-sensitive and gets a red-team pass (see tasks.md).
