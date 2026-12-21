# Spec Delta

## Purpose

Shows which parts of a microscope image drive the species prediction of the YOLO detector (occlusion sensitivity) and of the ResNet baseline (Grad-CAM), and measures how much of that evidence lies on the egg.

## ADDED Requirements

### Requirement: Occlusion sensitivity map for a detection
The system SHALL compute, for an RGB image and a target detection, a grid map of how much the model's score for that detection drops when a square patch is replaced by the image's mean colour. Importance is the base score minus the occluded score and keeps its sign. Occluded copies are scored in batches through an injected scoring function.

#### Scenario: Importance is high where the egg is
- **GIVEN** a scoring function that returns the target detection unless the occluder covers a known 20 by 20 square, and returns nothing otherwise
- **WHEN** the occlusion map is computed
- **THEN** the cells whose patch covers that square are positive and the cells whose patch does not touch it are 0

#### Scenario: Target score rules
- **GIVEN** detections of the target class with IoU 0.6 and confidence 0.8, of the target class with IoU 0.3 and confidence 0.9, and of another class with IoU 0.9 and confidence 0.95
- **WHEN** the target score is computed
- **THEN** it is 0.8

#### Scenario: Signed importance
- **GIVEN** a scoring function whose confidence rises when one corner is occluded
- **WHEN** the occlusion map is computed
- **THEN** that cell is negative

#### Scenario: Patch positions reach the edge
- **WHEN** positions are listed for length 105, patch 20 and stride 10
- **THEN** they are 0, 10, ..., 80, 85, and for a length not larger than the patch they are just 0

#### Scenario: Defaults
- **WHEN** the default patch is computed for a 1280 by 960 image
- **THEN** the patch is 128 and the stride is 64

#### Scenario: Batching
- **WHEN** the map has 30 cells and the batch size is 8
- **THEN** the scoring function is called with batches of at most 8 images, one extra call scores the unoccluded image, and every call receives uint8 images of the original shape

#### Scenario: Invalid input
- **WHEN** the image is not H by W by 3 uint8, or patch, stride or batch is below 1
- **THEN** `ValueError` is raised

#### Scenario: Defaults and edge coverage
- **WHEN** the default patch is computed for a 1280 by 960 image
- **THEN** the patch is 128 (long side divided by 10, rounded) and the stride 64 (half the patch), and the last patch position of every axis reaches the image edge

### Requirement: Grad-CAM for the classifier
The system SHALL compute a Grad-CAM map for a classifier, input tensor, target class and layer, using a forward hook and `torch.autograd.grad`, with no new dependency. The map is normalised to [0, 1] at the input size, hooks are removed afterwards, no parameter gradient is left and the model's train or eval mode is kept.

The map is the ReLU of the activations weighted by the spatially averaged gradients, resized to the input; it is all zeros when there is no positive evidence.

#### Scenario: Map follows the evidence
- **GIVEN** a tiny network whose class logit is the average of one convolutional channel that is active only in the top-left quadrant
- **WHEN** Grad-CAM is computed for that class
- **THEN** the output has the input's height and width, values in [0, 1], and its maximum lies in the top-left quadrant

#### Scenario: No side effects
- **WHEN** Grad-CAM has run
- **THEN** the layer has no forward hooks left, no parameter has a gradient, and `model.training` is unchanged

#### Scenario: Constant zero evidence
- **GIVEN** a layer whose activations are all negative after weighting
- **WHEN** Grad-CAM is computed
- **THEN** the output is all zeros and contains no NaN

### Requirement: Heat-map geometry and agreement with the ground truth
The system SHALL map each method's heat back onto the original image (patch grids are painted onto the full-size canvas and averaged where patches overlap; classifier maps have the letterbox padding cropped off before resizing). It SHALL offer `energy_in_box` (the share of the positive heat that lies inside a box, 0 when there is no positive heat) and `pointing_hit` (true when the maximum of the heat lies inside the box and the heat has positive evidence).

#### Scenario: Energy in box
- **GIVEN** a 10 by 10 heat map with value 1 in a 2 by 2 block inside the box, 1 in another 2 by 2 block outside, and negative values elsewhere
- **WHEN** the energy in the box is computed
- **THEN** it is 0.5

#### Scenario: Pointing game
- **GIVEN** a heat map whose maximum is inside the box, and another whose maximum is outside
- **WHEN** the pointing game is evaluated
- **THEN** the first returns true and the second false, and a map without positive values returns false

#### Scenario: Letterbox crop
- **GIVEN** a 100 by 50 image letterboxed to 64 by 64 and a heat map hot only on the image rows
- **WHEN** it is mapped back to the original image
- **THEN** the result is 50 by 100 and contains no heat from the padding

#### Scenario: Patch grid painting
- **GIVEN** a 2 by 2 patch grid on a 20 by 20 image with patch 10 and stride 10 and distinct cell values
- **WHEN** it is painted
- **THEN** each quadrant carries its cell value

### Requirement: Predict on image arrays
The system SHALL let `YoloDetector` predict on in-memory images through `predict_arrays(images, conf)`. The arrays are RGB (the convention of Pillow and of this project); the adapter converts them to the BGR order that Ultralytics expects for NumPy input, returns one detection list per image in input order with boxes in the array's pixel coordinates, and processes the input in chunks.

#### Scenario: Channel order
- **GIVEN** an RGB array and a fake Ultralytics model that records its input
- **WHEN** `predict_arrays` runs
- **THEN** the model received the array with its channels reversed (BGR)

#### Scenario: Order and empty input
- **WHEN** `predict_arrays` runs on 40 images, and on an empty list
- **THEN** it returns 40 detection lists in input order, and an empty list for the empty input

### Requirement: Explain test images with both methods
The system SHALL pick `per_class` images per species (default 2, seed 42) among those the detector got right, plus every error (wrong species or no detection, at most 12), render for each a panel with the original (ground truth green, prediction red), the YOLO occlusion overlay and the ResNet Grad-CAM overlay, and write `xai_correct.jpg`, `xai_errors.jpg`, `xai_metrics.json` and `report.md`.

#### Scenario: Selection is seeded and class-balanced
- **GIVEN** a dataset with 3 classes of 5 images each, all classified correctly, and `per_class` 2
- **WHEN** the images are selected twice with seed 42
- **THEN** both runs pick the same 6 images, 2 per class, and fewer than `per_class` available images are all taken

#### Scenario: Errors are always included
- **GIVEN** one image whose detector prediction is the wrong species and one with no detection
- **WHEN** the images are selected
- **THEN** both appear in the error group regardless of the seed

#### Scenario: Output files
- **WHEN** `explain` runs on a synthetic dataset with fake detector and classifier
- **THEN** `xai_correct.jpg`, `xai_errors.jpg`, `xai_metrics.json` and `report.md` exist in the output folder and the JPEG files open as images

#### Scenario: Class mismatch
- **GIVEN** a classifier checkpoint or detector whose class names differ from the dataset's
- **WHEN** `explain` runs
- **THEN** `ClassMismatchError` is raised before any image is processed

### Requirement: Quantified explanation metrics
The system SHALL write `xai_metrics.json` with, per method (`yolo_occlusion`, `resnet_gradcam`), the mean energy in the ground-truth box, the pointing-game hit rate and the number of images scored, the energy a uniform map would score (`chance_energy`), and one row per explained image.

#### Scenario: Metrics file structure
- **WHEN** `explain` finishes
- **THEN** `xai_metrics.json` holds `methods.yolo_occlusion` and `methods.resnet_gradcam` with `mean_energy_in_box`, `pointing_hit_rate` and `n_images`, a `chance_energy` value, and `rows` with one entry per explained image

#### Scenario: Image without a detection
- **GIVEN** an image where the detector finds nothing
- **WHEN** it is explained
- **THEN** its row has null YOLO values and the YOLO mean ignores it

#### Scenario: Report states the limits
- **WHEN** `report.md` is read
- **THEN** it embeds both JPEG files, shows the metrics table and warns that heat maps show model sensitivity, not proof of causality, and that Grad-CAM is coarse

#### Scenario: Ground-truth box and row fields
- **GIVEN** an image with two boxes of its majority class
- **WHEN** it is explained
- **THEN** the energy and pointing game use the larger box, and its row holds the image name, truth, both predictions, the group `correct` or `error` and each method's energy and hit (null when unavailable)

### Requirement: Command-line entry point
The system SHALL provide `explain --weights YOLO.pt --baseline RESNET.pt [--data] [--split test] [--per-class 2] [--out reports/xai] [--device 0] [--conf 0.25]`. A missing file, rejected checkpoint or class mismatch SHALL end with exit code 1 and a logged message.

#### Scenario: Missing baseline weights
- **WHEN** `explain` runs with a `--baseline` file that does not exist
- **THEN** the exit code is 1 and the log names the file

#### Scenario: Subcommand is registered
- **WHEN** `python -m parasite_eggs --help` runs
- **THEN** it lists `explain`, `compare`, `train-baseline` and `evaluate-baseline`
