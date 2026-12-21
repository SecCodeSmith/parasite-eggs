# Spec Delta

## Purpose

Trains a parasite-egg object detector from scratch on the local NVIDIA GPU with a reproducible, recorded configuration. YOLO comes first; other detectors such as Faster R-CNN can be added later under the same contract.

## ADDED Requirements

### Requirement: Train YOLO from random initialisation
The system SHALL train the YOLO detector from randomly initialised weights on the prepared train split, using the val split for model selection. It SHALL NOT load pretrained detection or backbone weights, and the recorded run configuration SHALL state that no pretrained weights were used.

#### Scenario: From-scratch run is recorded as such
- **WHEN** a training run starts with the default configuration
- **THEN** the saved run configuration shows the model built from an architecture definition with pretrained weights disabled

### Requirement: Use the local CUDA GPU and fail loudly without it
The system SHALL train on the CUDA GPU by default (the RTX 4070 Laptop GPU on this machine). Before training it SHALL report the device name, total VRAM and the torch/CUDA versions. If CUDA is unavailable it SHALL stop with an actionable error and not fall back to CPU silently. CPU training SHALL need an explicit opt-in.

#### Scenario: GPU present
- **WHEN** training starts on this laptop
- **THEN** the log names "NVIDIA GeForce RTX 4070 Laptop GPU" with about 8 GB of VRAM, and training runs on that device

#### Scenario: CUDA missing
- **WHEN** training starts and CUDA is not available, with no CPU opt-in
- **THEN** it stops before training with an error explaining that a CUDA-enabled torch build or a GPU driver is required

### Requirement: Configurable, reproducible training settings
The system SHALL take training settings from a versioned configuration with command-line overrides: model architecture, epochs, early-stopping patience, image size, batch size, seed, worker count, data caching and mixed precision. The defaults SHALL fit within 8 GB of VRAM. The same seed SHALL be passed to every random source the trainer controls.

#### Scenario: Override from the command line
- **WHEN** training is started with `--epochs 50 --imgsz 640`
- **THEN** the run trains for at most 50 epochs at 640 px and the saved configuration records those values

### Requirement: Smoke-run mode
The system SHALL offer a smoke mode that trains for 1 epoch on a small fraction of the data and finishes in minutes. This checks the GPU, data paths and output writing before a long run.

#### Scenario: Smoke run completes
- **WHEN** training runs in smoke mode on the prepared dataset
- **THEN** it finishes 1 epoch, writes a weights file and a results file, and exits with status 0

### Requirement: Recorded run artefacts
Each training run SHALL write to its own named run folder: the best and last weights, per-epoch metrics (losses, precision, recall, mAP on val), training curves, the exact configuration, the dataset descriptor used, the environment (Python, torch, CUDA, detector library versions, GPU name) and wall-clock training time. A new run SHALL never overwrite an existing run folder.

#### Scenario: Two runs with the same name
- **WHEN** a second run is started with a run name that already exists
- **THEN** the second run writes to a new, distinct folder and the first run's files are unchanged

### Requirement: Resume an interrupted run
The system SHALL let the user resume an interrupted training run from its last checkpoint, continuing the epoch count and keeping the original configuration.

#### Scenario: Resume after interruption
- **WHEN** a run stopped at epoch 40 of 300 is resumed
- **THEN** training continues from epoch 41 in the same run folder
