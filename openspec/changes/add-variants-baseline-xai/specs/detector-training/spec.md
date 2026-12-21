# Spec Delta

## Purpose

Trains a parasite-egg object detector on the local NVIDIA GPU with a reproducible, recorded configuration, either from random initialisation or fine-tuned from a pretrained weights file. YOLO comes first; other detectors can be added later under the same contract.

## MODIFIED Requirements

### Requirement: Train YOLO from random initialisation
The system SHALL train the YOLO detector on the prepared train split, using the val split for model selection, in exactly one of two explicit modes. In the from-scratch mode (`pretrained: false`, the default) the model is built from an architecture definition (`.yaml`) with randomly initialised weights and no pretrained detection or backbone weights are loaded. In the pretrained mode (`pretrained: true`) the model is loaded from a weights file (`.pt`) and fine-tuned. The configuration SHALL reject any combination that would blur the two modes, and the recorded run configuration SHALL state which mode ran. A pretrained run SHALL also record the SHA-256 of the weights file it started from.

#### Scenario: From-scratch run is recorded as such
- **GIVEN** the default configuration with model `yolo26s.yaml`
- **WHEN** a training run starts
- **THEN** the saved run configuration shows `pretrained: false` and `pretrained_weights_sha256: null`, and the Ultralytics call receives `pretrained=False`

#### Scenario: Pretrained run records its starting weights
- **GIVEN** the configuration `configs/yolo_pretrained.yaml` (model `yolo26s.pt`, `pretrained: true`, name `yolo26s_pretrained`, 30 epochs) and an existing weights file
- **WHEN** a training run starts
- **THEN** the Ultralytics call receives `pretrained=True` and `run_config.json` holds `pretrained: true` and `pretrained_weights_sha256` equal to the SHA-256 of the weights file

#### Scenario: Pretrained flag with an architecture file is rejected
- **GIVEN** a configuration with `pretrained: true` and model `yolo26s.yaml`
- **WHEN** the configuration is loaded
- **THEN** loading raises `ValueError` whose message contains "weights file" and training never starts

#### Scenario: Weights file without the pretrained flag is rejected
- **GIVEN** a configuration with model `yolo26s.pt` and `pretrained: false`
- **WHEN** the configuration is loaded
- **THEN** loading raises `ValueError` whose message contains "scratch", so a run that loads trained weights cannot be mislabelled as from scratch

#### Scenario: The shipped pretrained configuration differs from the scratch one only where intended
- **WHEN** `configs/yolo_pretrained.yaml` and `configs/yolo_scratch.yaml` are loaded
- **THEN** the only differing fields are `model`, `pretrained`, `name` and `epochs`

### Requirement: Recorded run artefacts
Each training run SHALL write to its own named run folder: the best and last weights, per-epoch metrics (losses, precision, recall, mAP on val), training curves, the exact configuration, the dataset descriptor used, the environment (Python, torch, CUDA, detector library versions, GPU name) and wall-clock training time. The run configuration SHALL include `pretrained` and `pretrained_weights_sha256` so a later comparison can tell the initialisation of each run. A new run SHALL never overwrite an existing run folder.

#### Scenario: Two runs with the same name
- **WHEN** a second run is started with a run name that already exists
- **THEN** the second run writes to a new, distinct folder and the first run's files are unchanged

#### Scenario: Initialisation is readable from the run folder
- **WHEN** a finished run's `run_config.json` is read
- **THEN** it contains the keys `pretrained` (boolean) and `pretrained_weights_sha256` (hex string or null)
