# Spec Delta

## Purpose

Scores a trained parasite-egg detector on the held-out test split with standard detection metrics and image-level species classification metrics. The result is a report whose format stays fixed so later models (Faster R-CNN, a ResNet baseline) can be compared like for like.

## ADDED Requirements

### Requirement: Evaluate only on the held-out test split
The system SHALL evaluate a given trained weights file on the test split from dataset preparation by default. That split SHALL never be used for training or model selection. The report SHALL name the split, its image count and the weights file evaluated.

#### Scenario: Default evaluation target
- **WHEN** evaluation runs on the best weights of a training run without a split option
- **THEN** it scores the 1,650 test-split images and the report states `split: test` and the weights path

### Requirement: Detection metrics
The system SHALL report mAP@0.5, mAP@0.5:0.95, precision and recall over all classes and for each of the 11 species, plus precision-recall curves.

#### Scenario: Per-class table
- **WHEN** evaluation finishes
- **THEN** the report has a table with one row per species and one overall row, each with precision, recall, mAP@0.5 and mAP@0.5:0.95

### Requirement: Image-level species classification metrics
The system SHALL turn detections into one species prediction per image: the class of the highest-confidence detection at or above a configurable confidence threshold (default 0.25), or "no detection". From these it SHALL report accuracy, macro-F1, per-class precision/recall/F1 and an 11-class confusion matrix plus a "no detection" column.

#### Scenario: Image with no detection above the threshold
- **WHEN** no detection in a test image reaches the confidence threshold
- **THEN** that image counts as "no detection", counts as wrong in accuracy, and appears in the confusion matrix's "no detection" column

#### Scenario: Metric computation is correct
- **WHEN** the image-level metrics run on a known set of 4 ground-truth/prediction pairs with 3 correct
- **THEN** the reported accuracy is 0.75

### Requirement: Breakdown by image source group
The system SHALL report image-level accuracy and mAP@0.5 per source-resolution group (a proxy for the capture device) and list the group sizes.

#### Scenario: Device proxy breakdown
- **WHEN** evaluation finishes
- **THEN** the report has a table with one row per source resolution present in the test split, its image count, accuracy and mAP@0.5

### Requirement: Inference speed
The system SHALL report the mean inference time per image on the evaluation device, split into preprocess, inference and postprocess, and name the device.

#### Scenario: Speed reported for the GPU
- **WHEN** evaluation runs on the RTX 4070 Laptop GPU
- **THEN** the report gives milliseconds per image for each stage and names the GPU

### Requirement: Qualitative sample predictions
The system SHALL save annotated images showing ground-truth boxes and predicted boxes with species and confidence. It SHALL include correct predictions and the worst errors (misclassifications and misses), with at least one image per species where available.

#### Scenario: Error gallery exists
- **WHEN** evaluation finishes and the model makes misclassifications
- **THEN** the output folder has a grid image of misclassified examples, each labelled with true species, predicted species and confidence

### Requirement: Comparable, machine-readable report
The system SHALL write `metrics.json` with all scalar metrics, a per-class CSV, the confusion matrix as CSV and PNG, and a Markdown report, all in an evaluation folder named after the evaluated run. The metric names and file layout SHALL be the same for any detector so results can be compared later.

#### Scenario: Stable report layout
- **WHEN** two different weights files are evaluated
- **THEN** both evaluation folders have the same file names and the same keys in `metrics.json`

### Requirement: Fail precisely on bad inputs
The system SHALL stop with an error naming the problem when the weights file is missing or unreadable, the dataset descriptor or test split is missing, or the model's class names do not match the dataset's 11 species in id order.

#### Scenario: Class mismatch
- **WHEN** the weights were trained on different class names than the dataset descriptor
- **THEN** evaluation stops and reports both class lists instead of producing misleading metrics
