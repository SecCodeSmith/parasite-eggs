# Spec Delta

## Purpose

Provides the baseline of the experiment: a ResNet-18 that names one species per whole image, with no localisation. It is trained on the same split as the detectors and evaluated into the same report layout, so the detectors can be compared against it on species accuracy and macro-F1.

## ADDED Requirements

### Requirement: One species label per image from the label file
The system SHALL derive the label of an image as the majority class of the rows of its YOLO label file (ties go to the lowest class id, as in dataset preparation). An empty or missing label file SHALL raise `EmptyLabelError` naming the file. When building the sample list of a split, images whose label file is empty SHALL be skipped with a logged warning that gives their count, and the count SHALL be recorded in `run_config.json`.

#### Scenario: Majority label of a multi-box image
- **GIVEN** a label file with rows of classes 3, 3 and 7
- **WHEN** the image label is read
- **THEN** the label is 3

#### Scenario: Tie goes to the lowest class id
- **GIVEN** a label file with one row of class 5 and one of class 2
- **WHEN** the image label is read
- **THEN** the label is 2

#### Scenario: Empty label file is a typed error
- **GIVEN** an empty label file `x.txt`
- **WHEN** the image label is read
- **THEN** `EmptyLabelError` is raised and its message contains `x.txt`

#### Scenario: Unlabelled images are skipped and counted when training
- **GIVEN** a split with 5 images, one of them with an empty label file
- **WHEN** the sample list is built
- **THEN** it holds 4 samples, a warning gives the skipped count 1, and `run_config.json` of a training run on it has `skipped_unlabelled_images` equal to 1

### Requirement: Fixed preprocessing and minimal augmentation
The system SHALL letterbox every image to a square of `imgsz` pixels (aspect ratio kept, padding grey 114) and normalise it with the ImageNet mean and standard deviation. Training augmentation SHALL be horizontal and vertical flips only, each applied with probability 0.5 and reproducible from the seed and epoch. Validation and test images SHALL never be augmented.

#### Scenario: Letterbox keeps the aspect ratio and pads grey
- **GIVEN** a 100 by 50 pixel image and `imgsz` 64
- **WHEN** it is letterboxed
- **THEN** the result is 64 by 64 by 3, the image occupies 64 by 32 pixels centred vertically, and the padded rows are 114

#### Scenario: Flips are reproducible and absent without augmentation
- **GIVEN** a dataset built with augmentation and seed 42, set to epoch 3
- **WHEN** the same index is read twice
- **THEN** the two tensors are identical, and with augmentation off an index always returns the unflipped letterboxed image

### Requirement: Validated classifier configuration
The system SHALL read the classifier settings from `configs/resnet18_baseline.yaml` into a frozen `ClassifierConfig` with command-line overrides, and SHALL reject unknown keys with an error naming them. A `weights` value of null SHALL mean random initialisation.

#### Scenario: Shipped defaults
- **WHEN** `configs/resnet18_baseline.yaml` is loaded
- **THEN** every field equals the default listed above

#### Scenario: Unknown key
- **GIVEN** a config file containing `lr0: 0.01`
- **WHEN** it is loaded
- **THEN** `ValueError` is raised naming `lr0`

#### Scenario: Override from the command line
- **WHEN** the config is loaded with overrides `epochs=3` and `name=None`
- **THEN** epochs is 3 and the name keeps the file value

### Requirement: Train the baseline with recorded artefacts
The system SHALL fine-tune the classifier (AdamW, cosine learning rate, cross-entropy, mixed precision on CUDA) on the train split, select the best epoch on the val split by accuracy (ties to the lower loss), and write each run to its own folder `<project>/<name>` (a taken name gets `name2`, `name3`, ...). It SHALL use the GPU by default and train on CPU only for `device: cpu`.

#### Scenario: A tiny CPU run writes every artefact
- **GIVEN** a synthetic dataset, `weights: null`, `device: cpu`, 2 epochs, and injected tiny model and data-loader factories
- **WHEN** training runs
- **THEN** the run folder has `weights/best.pt`, `weights/last.pt`, `results.csv` with a header and 2 rows, `run_config.json`, `environment.json` and `dataset.yaml`

#### Scenario: Best checkpoint follows validation accuracy
- **WHEN** a finished run's `results.csv` and `weights/best.pt` are read
- **THEN** the `epoch` stored in `best.pt` is the epoch with the highest `val_accuracy` (lowest `val_loss` among ties)

#### Scenario: Run folder is never overwritten
- **GIVEN** `<project>/<name>` already exists
- **WHEN** another run with the same name starts
- **THEN** it writes to `<name>2` and the first folder is unchanged

#### Scenario: CUDA missing
- **WHEN** training starts with device `0` and CUDA is unavailable
- **THEN** `GpuUnavailableError` is raised before any epoch runs

#### Scenario: Missing dataset
- **WHEN** training starts and the dataset YAML does not exist
- **THEN** `FileNotFoundError` is raised naming the path and the `prepare` command

#### Scenario: Run folder contents
- **WHEN** a run finishes
- **THEN** its folder holds `weights/best.pt`, `weights/last.pt`, `results.csv` with the columns `epoch,train_loss,val_loss,val_accuracy,val_macro_f1,seconds`, `run_config.json` (the configuration plus `pretrained`, `skipped_unlabelled_images`, `dataset_yaml_sha256`, `wall_clock_seconds`), `environment.json` and `dataset.yaml`

### Requirement: Checkpoints cannot execute code
Checkpoints SHALL be plain dictionaries with `state_dict`, `class_names`, `imgsz`, `arch` and `epoch`, written with `torch.save` and read only with `torch.load(weights_only=True)`. Loading a file that is not such a checkpoint SHALL raise `CheckpointError` and SHALL NOT run any code embedded in the file.

#### Scenario: Round trip
- **WHEN** a checkpoint is saved and loaded
- **THEN** the loaded model gives the same output as the saved one for the same input, and the dictionary fields match

#### Scenario: A checkpoint with an arbitrary object is refused
- **GIVEN** a `.pt` file containing an object whose unpickling would run code (a class with `__reduce__`)
- **WHEN** it is loaded
- **THEN** `CheckpointError` is raised and the embedded code did not run

#### Scenario: Missing field or unknown architecture
- **GIVEN** a checkpoint without `class_names`, or one whose `arch` is not `resnet18`
- **WHEN** it is loaded
- **THEN** `CheckpointError` is raised naming the missing field or the architecture

#### Scenario: Missing weights file
- **WHEN** a checkpoint path does not exist
- **THEN** `FileNotFoundError` is raised naming the path

### Requirement: Evaluate the baseline into the detector report layout
The system SHALL evaluate a classifier checkpoint on a split (default `test`) and write `metrics.json`, `per_class.csv`, `confusion_matrix.csv`, `confusion_matrix.png` and `report.md` with the same `metrics.json` keys as a detector, scored by the shared `image_level_metrics`. Detector-only values are null and `no_detection_rate` is 0.0.

#### Scenario: Same schema as the detector
- **WHEN** a classifier is evaluated on the test split of a synthetic dataset
- **THEN** the keys of `metrics.json` equal `evaluation.METRICS_KEYS`, `detector` is `resnet18`, `split` is `test`, `n_images` is the split size, the four detection metrics are null and `no_detection_rate` is 0.0

#### Scenario: Metrics match the shared implementation
- **GIVEN** a classifier whose predictions are known
- **WHEN** it is evaluated
- **THEN** `accuracy`, `macro_f1` and the per-class scores equal `image_level_metrics` applied to the same truth and predictions

#### Scenario: Report files
- **WHEN** evaluation finishes
- **THEN** the output folder contains the five files listed, `per_class.csv` has the columns of the detector report with empty detection cells, and `report.md` states the split, the image count, the weights path and the device

#### Scenario: Class mismatch
- **GIVEN** a checkpoint whose `class_names` differ from the dataset's
- **WHEN** it is evaluated
- **THEN** `ClassMismatchError` is raised and both class lists appear in the message

#### Scenario: Missing split folder
- **WHEN** the requested split folder does not exist
- **THEN** `FileNotFoundError` is raised naming it

#### Scenario: Detector-only values are null
- **WHEN** a classifier evaluation finishes
- **THEN** `map50`, `map50_95`, `precision`, `recall` and `conf_threshold` are null, `detector` is the architecture name, `speed_ms` has an `inference` key in milliseconds per image and `per_group` lists accuracy per source resolution with a null `map50`

### Requirement: Command-line entry points
The system SHALL provide `train-baseline [--config] [--device] [--epochs] [--name]` and `evaluate-baseline --weights [--data] [--split test] [--out] [--device]`. A missing weights file, a missing dataset, a rejected checkpoint, a class mismatch or missing CUDA SHALL end with exit code 1 and a logged message, not a traceback.

#### Scenario: Missing weights
- **WHEN** `evaluate-baseline --weights nope.pt` runs
- **THEN** the exit code is 1 and the log names `nope.pt`

#### Scenario: Subcommands are registered
- **WHEN** `python -m parasite_eggs --help` runs
- **THEN** it lists `train-baseline` and `evaluate-baseline`
