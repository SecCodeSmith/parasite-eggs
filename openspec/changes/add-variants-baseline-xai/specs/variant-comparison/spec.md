# Spec Delta

## Purpose

Puts every evaluated model (YOLO from scratch, YOLO pretrained, the ResNet baseline) side by side under one pre-registered selection rule, so the best variant is justified by metrics and not chosen after the fact.

## ADDED Requirements

### Requirement: One row per model from evaluation and run folders
The system SHALL read the `metrics.json` of each given evaluation folder and, for the run folder of the same name, `results.csv` and `run_config.json`, and give each model one row (name, task, initialisation, mAP@0.5, mAP@0.5:0.95, species accuracy, macro-F1, no-detection rate, inference ms, epochs, training hours). All evaluations SHALL share the same split and image count, otherwise the system SHALL stop.

#### Scenario: Three models, one table
- **GIVEN** evaluation folders for a scratch detector, a pretrained detector and a classifier, with their run folders
- **WHEN** the comparison runs
- **THEN** `comparison.json` has three rows with the tasks `detector`, `detector`, `classifier`, the initialisations `scratch`, `COCO-pretrained`, `ImageNet-pretrained`, and the classifier row has null mAP values

#### Scenario: Epochs and hours come from the run folder
- **GIVEN** a run whose `results.csv` ends at epoch 70 and whose `wall_clock_seconds` is 7200
- **WHEN** the comparison runs
- **THEN** its row shows epochs 70 and training hours 2.0

#### Scenario: Evaluation without a run folder
- **WHEN** an evaluation folder has no run folder of the same name
- **THEN** its row has initialisation `unknown` and null epochs and hours, and the comparison still completes

#### Scenario: Mismatched evaluation splits
- **GIVEN** one evaluation on `test` and another on `val`
- **WHEN** the comparison runs
- **THEN** `CompareError` is raised naming both splits and nothing is written

#### Scenario: Run folder without an evaluation
- **WHEN** a run folder name matches none of the evaluation folders
- **THEN** `CompareError` is raised naming the run folder

#### Scenario: Missing or malformed metrics
- **WHEN** an evaluation folder has no `metrics.json`, or the file lacks a required key
- **THEN** `FileNotFoundError` naming the path, or `CompareError` naming the file and the key, is raised

#### Scenario: Field definitions
- **WHEN** rows are built
- **THEN** task is `detector` when `map50_95` is not null and `classifier` otherwise, initialisation is `scratch`, `COCO-pretrained`, `ImageNet-pretrained` or `unknown` (no run folder), epochs are the largest `epoch` of `results.csv`, hours are `wall_clock_seconds` divided by 3600, and values that do not apply are null

### Requirement: Pre-registered selection rule
The system SHALL pick the best model with a rule fixed before the comparison: the primary metric is test mAP@0.5:0.95 among detectors; detectors within 0.005 of the best are tied and ties go to higher species accuracy, then lower inference latency, then name. The classifier baseline SHALL be compared on accuracy and macro-F1 only and SHALL NOT take part in the selection.

#### Scenario: Clear winner on the primary metric
- **GIVEN** detectors with mAP@0.5:0.95 of 0.936 and 0.900
- **WHEN** the winner is selected
- **THEN** the 0.936 detector wins and `decided_by` is `map50_95`

#### Scenario: Tie broken by accuracy
- **GIVEN** detectors with mAP@0.5:0.95 of 0.930 and 0.9265 and accuracies of 0.980 and 0.990
- **WHEN** the winner is selected
- **THEN** the second detector wins and `decided_by` is `accuracy`

#### Scenario: Tie on accuracy broken by latency
- **GIVEN** two detectors within 0.005 and with equal accuracy, with latencies 4.0 ms and 2.0 ms
- **WHEN** the winner is selected
- **THEN** the 2.0 ms detector wins and `decided_by` is `latency`

#### Scenario: Difference of exactly 0.005 is a tie
- **GIVEN** detectors with mAP@0.5:0.95 of 0.935 and 0.930
- **WHEN** the winner is selected
- **THEN** both are treated as tied

#### Scenario: The classifier never wins
- **GIVEN** a classifier with the highest accuracy of all rows
- **WHEN** the winner is selected
- **THEN** the winner is a detector

#### Scenario: No detector to select
- **WHEN** only classifier evaluations are given
- **THEN** `CompareError` is raised

#### Scenario: Report names the rule and the deciding step
- **WHEN** the winner is selected
- **THEN** the report states the rule, names the winner and gives `decided_by` as one of `map50_95`, `accuracy`, `latency` or `name`

### Requirement: Comparison report
The system SHALL write to the output folder (default `reports/compare`): `comparison.json` (rule, tolerance, winner, `decided_by`, rows, same-epoch table), `comparison.md` (rule, winner, the results table, the same-epoch table, notes and the charts), `comparison.png` (grouped bars of mAP@0.5, mAP@0.5:0.95, accuracy and macro-F1 per model, with bars omitted where a value is null) and `learning_curves.png` (validation mAP@0.5:0.95 against epoch for each detector run that was given).

#### Scenario: Files and winner
- **WHEN** the comparison runs on three models
- **THEN** the four files exist, `comparison.json` has the keys `selection_rule`, `tie_margin`, `winner`, `decided_by`, `split`, `n_images`, `rows` and `same_epoch`, and `comparison.md` contains the rule text and the winner's name

#### Scenario: Notes warn about what the numbers do not show
- **WHEN** `comparison.md` is read
- **THEN** its notes say that the inference time of detectors excludes pre- and post-processing, that the classifier time is the forward pass only, and that the runs have different learning-rate schedules and epoch budgets

### Requirement: Learning curves and same-epoch comparison
The system SHALL read the validation curve of each detector run from the Ultralytics column `metrics/mAP50-95(B)` of `results.csv`, stripping whitespace around header names because Ultralytics pads them. It SHALL also compare all detector runs at one epoch N, the smallest final epoch among the detector runs, reporting each run's validation mAP@0.5:0.95 at epoch N. With fewer than two detector runs the same-epoch table is null.

#### Scenario: Header names with spaces
- **GIVEN** a `results.csv` whose header is `epoch, metrics/mAP50-95(B)` with padded names
- **WHEN** the curve is read
- **THEN** it returns the (epoch, value) pairs for every row

#### Scenario: Missing curve column
- **WHEN** `results.csv` has no `metrics/mAP50-95(B)` column
- **THEN** `CompareError` is raised naming the file and the column

#### Scenario: Same-epoch table
- **GIVEN** detector runs ending at epoch 70 and epoch 30
- **WHEN** the comparison runs
- **THEN** `same_epoch.epoch` is 30 and each run's value is its validation mAP@0.5:0.95 at epoch 30

#### Scenario: Single detector run
- **WHEN** only one detector run folder is given
- **THEN** `same_epoch` is null and the learning-curve chart still shows that run

### Requirement: Command-line entry point
The system SHALL provide `compare --eval DIR [DIR ...] [--runs DIR ...] --out reports/compare`. Missing folders, files or inconsistent inputs SHALL end with exit code 1 and a logged message.

#### Scenario: CLI end to end
- **WHEN** `compare` runs on prepared evaluation and run folders
- **THEN** the exit code is 0 and the report files exist in `--out`

#### Scenario: Missing evaluation folder
- **WHEN** an `--eval` folder does not exist
- **THEN** the exit code is 1 and the log names the folder
