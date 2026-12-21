# Spec Delta

## Purpose

Describes the prepared parasite-egg dataset (class balance, box sizes, image resolutions and split composition) with charts and a machine-readable summary, so data problems show up before training and the numbers can go straight into a report.

## ADDED Requirements

### Requirement: Class histogram
The system SHALL produce a class histogram chart with one bar per species (11 bars, labelled with species names) showing the number of annotated boxes. It SHALL also give the number of images per species, with exact counts on or next to each bar.

#### Scenario: Histogram of the full dataset
- **WHEN** analysis runs on the prepared full dataset
- **THEN** a PNG chart shows 11 labelled bars whose box counts match the labels (for example, 1,009 for Ascaris lumbricoides and 1,000 for Capillaria philippinensis)

### Requirement: Per-split class distribution
The system SHALL produce a chart and a table of class counts per split (train, val, test), so the stratification can be checked visually and numerically.

#### Scenario: Stratification is visible
- **WHEN** analysis runs after a default split
- **THEN** the per-split table shows each species with about 700/150/150 images and the chart shows the three splits side by side for every species

### Requirement: Box and image statistics
The system SHALL report the distribution of box width and height in pixels and as a fraction of the image long side, the count of images per source resolution (a proxy for the capture device), and the distribution of boxes per image. Each is given as a chart and in the summary.

#### Scenario: Resolution groups are listed
- **WHEN** analysis runs on the full dataset
- **THEN** the summary lists every source resolution with its image count (for example, 3024×4032: 1,685 images), and the counts sum to 11,000

#### Scenario: Small-object warning
- **WHEN** any box would be smaller than 16 px on its long side at the configured training image size
- **THEN** the summary reports how many boxes fall below that threshold

### Requirement: Cross-split duplicate check
The system SHALL detect byte-identical source images (by content hash). It SHALL report the number of duplicate groups and every group whose copies fall in different splits, because such leakage would inflate test scores.

#### Scenario: Duplicate across splits is reported
- **WHEN** two identical images are assigned to train and test
- **THEN** the summary lists that pair under cross-split duplicates with both file names and splits

#### Scenario: No duplicates
- **WHEN** all source images are distinct
- **THEN** the summary reports zero duplicate groups

### Requirement: Machine-readable summary and readable report
The system SHALL write a JSON summary with every number shown in the charts and a short Markdown report that embeds the charts. Both SHALL go in a dated or named analysis output folder. All text SHALL be in English.

#### Scenario: Summary matches the charts
- **WHEN** analysis finishes
- **THEN** the JSON summary's per-class box counts equal the bar heights in the class histogram, and the Markdown report references every generated chart

### Requirement: Analysis works without a GPU and fails on missing data
The system SHALL run the analysis on CPU only. It SHALL stop with a precise error naming the expected path when the prepared dataset or its manifest is missing.

#### Scenario: Dataset not prepared yet
- **WHEN** analysis is started before dataset preparation
- **THEN** it stops with an error that names the missing manifest path and tells the user to run dataset preparation first
