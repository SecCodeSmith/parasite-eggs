# Tasks

Owners: `tester` writes failing tests from contract.md (committed separately, red), `implementer` makes them green without changing a test, the leader owns `__main__.py`, `pyproject.toml`, `plotting.py` and all real runs. Every task ends with a verify line.

## 1. Pretrained YOLO variant (spec: detector-training, MODIFIED) - done by the leader

- [x] 1.1 Tests first in `tests/test_training.py` (pretrained with `.yaml` rejected, `.pt` without the flag rejected, kwargs pass `pretrained`, `pretrained_weights_sha256` recorded, shipped config differs only in `model`, `pretrained`, `name`, `epochs`), then `training.py` and `configs/yolo_pretrained.yaml`. Verify `pytest tests/test_training.py` is green.
- [ ] 1.2 Leader decision recorded: archive `add-parasite-egg-yolo-detection` before archiving this change, otherwise the MODIFIED requirements have no base (design D2). Verify `openspec validate add-variants-baseline-xai --strict` is valid.

## 2. Shared helpers made public (design D3)

- [x] 2.1 Tests first (tester): `tests/test_gpu.py` gets `device_name` cases (cpu, CUDA unavailable, CUDA name via mocked `torch.cuda.get_device_name`), `tests/test_yolo_adapter.py` gets the `device_name` delegation case. Verify they fail because `gpu.device_name` is missing. (done: the device_name cases live in tests/test_yolo_adapter.py)
- [x] 2.2 Implement (implementer): the renames of contract section 0 in `evaluation.py` and `training.py`, `gpu.device_name`, `YoloDetector.device_name` delegating to it. Verify `pytest tests/test_evaluation.py tests/test_training.py tests/test_gpu.py` is green and `grep -rn "_load_dataset\|_sha256_of\|_write_json\|_environment" src` finds no remaining old names.

## 3. Baseline classifier (spec: baseline-classifier)

- [x] 3.1 Tests first (tester): `tests/test_classifier.py` and the tiny-dataset, `TinyNet` and loader fixtures of contract section 5, for every scenario of the spec: `image_label` (majority, tie, empty), `build_samples` skip count, `letterbox` geometry and padding, flips reproducible and off without augmentation, config defaults/unknown key/override, `train_baseline` artefacts on CPU with `weights: null` and injected factories, best epoch from `results.csv`, `name2` suffix, CUDA missing, missing dataset, checkpoint round trip and every `CheckpointError` case (including the `__reduce__` payload that must not run), `evaluate_classifier` schema (`keys == METRICS_KEYS`, nulls, `no_detection_rate == 0.0`, metrics equal `image_level_metrics`), report files, class mismatch, missing split, and the two CLI commands incl. exit code 1 on missing weights. No test downloads weights or uses CUDA. Verify `pytest tests/test_classifier.py` fails because `parasite_eggs.classifier` does not exist, not because of test errors.
- [x] 3.2 Implement (implementer): `src/parasite_eggs/classifier.py` and `configs/resnet18_baseline.yaml` against contract section 1, reusing `evaluation` helpers, `dataset.majority_class`, `image_level_metrics`, `training.environment_report/sha256_of/write_json`, `gpu.require_cuda/device_name`. Verify `pytest tests/test_classifier.py` is green.
- [x] 3.3 Leader: add `train-baseline` and `evaluate-baseline` to `__main__.py` (contract section 8). Verify `python -m parasite_eggs --help` lists both and `pytest tests/test_cli.py` is green.

## 4. Variant comparison (spec: variant-comparison)

- [x] 4.1 Tests first (tester): `tests/test_compare.py` with hand-written evaluation and run folders (padded Ultralytics headers): rows and initialisations, epochs and hours, split mismatch, run without evaluation, malformed metrics, `select_winner` for every scenario (clear, tie by accuracy, tie by latency, exact 0.005 tie, classifier never wins, no detector), `read_learning_curve` with padded headers and a missing column, `same_epoch_table` (epoch 30 of 70 and 30, fewer than two curves), the four files, `comparison.json` keys, `comparison.md` sections and notes, CLI exit codes. Verify it fails because `parasite_eggs.compare` does not exist.
- [x] 4.2 Implement (implementer): `src/parasite_eggs/compare.py` against contract section 2, charts through `plotting`. Verify `pytest tests/test_compare.py` is green.
- [x] 4.3 Leader: add `compare` to `__main__.py`. Verify `python -m parasite_eggs compare --help` shows `--eval`, `--runs`, `--out`.

## 5. Explainability (spec: explainability)

- [x] 5.1 Tests first (tester): `tests/test_yolo_adapter.py` (`predict_arrays` BGR conversion, order, empty input, chunking, with a fake `ultralytics.YOLO`) and `tests/test_xai.py`: `grid_starts`, `default_patch/stride`, `target_score`, `occlusion_map` (square at a known place, signed value, batch sizes, invalid input), `patch_grid_to_heatmap`, `upsample_to`, `crop_letterbox`, `energy_in_box`, `pointing_hit`, `gradcam` on a hand-built network (follows the evidence, no hooks or `.grad` left, mode restored, all-zero case), `overlay_heatmap`, `select_images` (seeded, balanced, errors always in, cap of 12), `explain` with fake detector and classifier (four files, JPEGs open, `xai_metrics.json` structure, null YOLO row, class mismatch before work, report limits), CLI exit codes. Verify they fail because `xai` and `predict_arrays` do not exist.
- [x] 5.2 Implement (implementer): `YoloDetector.predict_arrays` and `src/parasite_eggs/xai.py` against contract sections 3 and 4, reusing `classifier.letterbox_geometry/preprocess/read_rgb/predict_probabilities`, `galleries.draw_boxes` and its colours, `evaluation.load_dataset/split_images/read_label_file`. Verify `pytest tests/test_xai.py tests/test_yolo_adapter.py` is green.
- [x] 5.3 Leader: add `explain` to `__main__.py`. Verify `python -m parasite_eggs explain --help` shows the flags of contract section 8.

## 6. Integration and gates

- [ ] 6.1 Tests first (tester, optional): the `gpu`-marked end-to-end test of contract section 5 (`train-baseline` at 64 px, `evaluate-baseline`, `compare`, `explain`). Verify it is skipped when CUDA is mocked away.
- [x] 6.2 Run the full suite `.venv/Scripts/python -m pytest --cov=parasite_eggs --cov-fail-under=85`. Verify every test is green and coverage is at least 85 %, with the raw summary lines recorded. (done 2026-11-22: 606 passed, 2 deselected; total coverage 93.43 %)
- [ ] 6.3 Red team (leader spawns, security-sensitive: checkpoint deserialisation, new CLI, file paths from the dataset YAML): `red-team-injection` (paths, `torch.load`, YAML), `red-team-secrets`, `security-researcher-deps` for torch 2.6.0 / torchvision 0.21.0 deserialisation advisories. Verify no high or critical finding stays open; each accepted finding is fixed in its own `fix-vuln:` commit with a regression test.

## 7. Real runs and write-up (leader)

- [x] 7.1 Train the pretrained YOLO: `python -m parasite_eggs train --config configs/yolo_pretrained.yaml`. Verify `runs/detect/yolo26s_pretrained/run_config.json` has `pretrained: true` and a non-null `pretrained_weights_sha256`, and `results.csv` has 30 rows. (done: 30 epochs, 0.94 h, run without RAM cache: `--cache false`)
- [x] 7.2 Evaluate it: `python -m parasite_eggs evaluate --weights runs/detect/yolo26s_pretrained/weights/best.pt`. Verify `reports/eval/yolo26s_pretrained/metrics.json` says `split: test`, `n_images: 1650`.
- [x] 7.3 Train the baseline: `python -m parasite_eggs train-baseline`. Verify `runs/classify/resnet18_baseline/` holds `weights/best.pt`, `results.csv` with 15 rows, `run_config.json` (`pretrained: true`, `skipped_unlabelled_images: 2`) and `environment.json`, and val accuracy rose over the epochs. (done with a copy of the config at `workers: 3`, because only ~4 GB RAM was free)
- [x] 7.4 Evaluate the baseline: `python -m parasite_eggs evaluate-baseline --weights runs/classify/resnet18_baseline/weights/best.pt`. Verify `reports/eval/resnet18_baseline/` has the five files and `metrics.json` has `detector: resnet18`, `split: test`, `n_images: 1650`.
- [x] 7.5 Compare: `python -m parasite_eggs compare --eval reports/eval/yolo26s_scratch reports/eval/yolo26s_pretrained reports/eval/resnet18_baseline --runs runs/detect/yolo26s_scratch runs/detect/yolo26s_pretrained runs/classify/resnet18_baseline --out reports/compare`. Verify the four files exist, the winner and `decided_by` follow the rule in design D1, and the same-epoch table is at epoch 30. (done: winner yolo26s_pretrained, decided by map50_95)
- [x] 7.6 Explain: `python -m parasite_eggs explain --weights <winning detector best.pt> --baseline runs/classify/resnet18_baseline/weights/best.pt`. Verify `reports/xai/` has the four files, open both JPEGs and check the overlays sit on the eggs, and that `xai_metrics.json` lists mean energy and hit rate for both methods against `chance_energy`. (done: 27 images; overlays checked visually)
- [x] 7.7 Update `README.md`: the three course stages mapped to the commands, the hypotheses and the pre-registered rule (design D1), the new commands and outputs, the real headline numbers from 7.2-7.6, the limitations (schedules differ, latency definitions, heat maps are sensitivity not causality, Grad-CAM is coarse) and the one-time ImageNet weights download. Verify every README command was run in this change. (done: README updated, H3 verdict and test count added by the leader)
- [ ] 7.8 Run `graphify update .` and `openspec validate add-variants-baseline-xai --strict`. Verify both succeed. Archive `add-parasite-egg-yolo-detection` and then this change after review.
