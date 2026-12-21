# Spec Delta

## Purpose

Turns the raw Chula-ParasiteEgg-11 archive (COCO JSON labels) into a validated, reproducible YOLO-format dataset split into train, validation and test sets, so every model is trained and scored on the same data.

## ADDED Requirements

### Requirement: Convert COCO annotations to YOLO format
The system SHALL read the labelled archive and write one YOLO label file per image. Each line holds `class_id x_center y_center width height`, normalised to [0, 1] against the written image. Class ids SHALL keep the source category ids 0–10 and their species names.

#### Scenario: Single-box image is converted
- **WHEN** an image of 1280×672 has one COCO box `[555, 76, 177, 188]` with category 6
- **THEN** its label file contains exactly one line with class `6` and normalised centre and size that map back to the original box within 1 pixel

#### Scenario: Multi-box image keeps every box
- **WHEN** an image has three annotations
- **THEN** its label file contains three lines, one per annotation

### Requirement: Clip boxes that extend past the image
The system SHALL clip every box to the image bounds before normalising. It SHALL drop a box whose clipped width or height is below 1 pixel, and it SHALL count clipped and dropped boxes in the manifest.

#### Scenario: Box overhanging the right edge
- **WHEN** a box's `x + width` exceeds the image width
- **THEN** the written box ends at the image edge, all normalised values are within [0, 1], and the manifest's clipped-box count includes it

### Requirement: Downscale images to a capped long side
The system SHALL write each image with its long side capped at a configurable maximum (default 1280 px), keep the aspect ratio, and never upscale. Normalised labels SHALL stay valid for the written image.

#### Scenario: Large smartphone image is downscaled
- **WHEN** a 3024×4032 image is prepared with the default cap
- **THEN** the written image is 960×1280 and its labels still outline the egg

#### Scenario: Small image is left at its size
- **WHEN** an 896×960 image is prepared with the default cap
- **THEN** the written image keeps its 896×960 size

### Requirement: Stratified, reproducible train/val/test split
The system SHALL split the labelled images into train/val/test with default ratios 70/15/15, stratified by species. A multi-box image SHALL be assigned by its most frequent class. The same seed and inputs SHALL always give the same split, and no image SHALL appear in two splits.

#### Scenario: Full dataset split
- **WHEN** the 11,000 labelled images are split with the default ratios and seed
- **THEN** train, val and test hold 7,700, 1,650 and 1,650 images, and each species has 700, 150 and 150 images respectively (±1 for multi-box images)

#### Scenario: Split is deterministic
- **WHEN** preparation runs twice with the same seed
- **THEN** both runs assign every image to the same split

#### Scenario: No leakage between splits
- **WHEN** the split is complete
- **THEN** the intersection of image names across any two splits is empty

### Requirement: Dataset descriptor and manifest
The system SHALL write a YOLO dataset descriptor naming the train/val/test image folders and the 11 class names in id order. It SHALL also write a manifest listing every image with its split, source size, written size and class ids, plus totals and the seed used.

#### Scenario: Descriptor is usable for training
- **WHEN** preparation finishes
- **THEN** the descriptor lists `nc: 11`, the 11 species names in id order and existing paths for train, val and test

### Requirement: Validate inputs and refuse unsafe or inconsistent data
The system SHALL fail with a precise error, before writing any output, when the archive or labels file is missing, an image named in the labels is absent from the archive, an image file name is not a plain base name (contains a path separator or `..`), or an annotation refers to an unknown category or image.

#### Scenario: Path traversal in a file name
- **WHEN** the labels list an image named `../evil.jpg`
- **THEN** preparation stops with an error naming that entry and writes nothing outside the output folder

#### Scenario: Missing image
- **WHEN** the labels reference an image that the archive does not contain
- **THEN** preparation stops with an error naming the missing file

### Requirement: Raw archives are never modified
The system SHALL treat both source archives as read-only inputs and write only inside the configured output folder.

#### Scenario: Archive untouched after preparation
- **WHEN** preparation completes
- **THEN** the size and modification time of both zip files are unchanged
