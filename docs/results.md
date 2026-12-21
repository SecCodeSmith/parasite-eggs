# Experiment design and results

The `reports/` and `runs/` paths below are generated locally and are not in the repository.

- [Experiment design](#experiment-design)
- [Results](#results)
- [Limitations](#limitations)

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

![Validation mAP@0.5:0.95 per epoch for both detectors](images/learning_curves.png)

![Confusion matrix of the pretrained detector on the test split](images/confusion_matrix.png)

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
