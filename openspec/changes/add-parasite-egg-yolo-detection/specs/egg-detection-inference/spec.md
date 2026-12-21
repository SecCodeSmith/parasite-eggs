# Spec Delta

## Purpose

Runs a trained parasite-egg detector on new microscope images, for example the unlabelled 2,200 challenge images, and reports where each egg is, its likely species and the confidence of that prediction.

## ADDED Requirements

### Requirement: Predict box, species and confidence
For each input image, the system SHALL return every detection at or above a configurable confidence threshold (default 0.25). Each detection has a bounding box in the original image's pixel coordinates, the species name, its class id and a confidence in [0, 1], sorted by confidence (highest first).

#### Scenario: Single image prediction
- **WHEN** inference runs on one microscope image that contains an egg
- **THEN** the output lists at least one detection with `x1, y1, x2, y2` inside the image bounds, a species name from the 11 classes and a confidence between 0 and 1

#### Scenario: Image without eggs above the threshold
- **WHEN** no detection reaches the confidence threshold
- **THEN** the output for that image is an empty detection list, not an error

### Requirement: Batch prediction over a folder
The system SHALL accept an image file or a folder (non-recursive, `.jpg`/`.jpeg`/`.png`). It SHALL write one CSV row per detection (image name, box, class id, species, confidence) and SHALL list images with no detection with empty detection fields.

#### Scenario: Unlabelled challenge folder
- **WHEN** inference runs on the extracted 2,200-image challenge test folder
- **THEN** the CSV covers all 2,200 image names, and every detected egg has a species and a confidence

### Requirement: Optional annotated images
The system SHALL optionally save a copy of each input image with predicted boxes drawn and labelled with species and confidence, without changing the input files.

#### Scenario: Annotated output does not touch inputs
- **WHEN** inference runs with annotated output enabled
- **THEN** annotated copies are written to the output folder and the input images are unchanged

### Requirement: Reject invalid inputs precisely
The system SHALL stop with an error naming the path when the weights file or the input path does not exist. It SHALL skip unreadable or non-image files with a warning naming each one and count them in the run summary.

#### Scenario: Corrupt image in a folder
- **WHEN** a folder contains one corrupt JPEG among valid images
- **THEN** the valid images are predicted, the corrupt file is named in a warning, and the summary reports 1 skipped file
