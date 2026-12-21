# Spec Delta

## Purpose

A local web page that shows the trained detector at work on one image: boxes, species and confidence, the baseline classifier's opinion, and occlusion and Grad-CAM explanations.

## ADDED Requirements

### Requirement: Safe upload decoding
The system SHALL accept an uploaded image only when its content type is `image/jpeg` or `image/png`, its body is non-empty and at most 20 MB, its decoded format is JPEG or PNG, and it has at most 40 megapixels; it SHALL return the image as H by W by 3 uint8 RGB and reject everything else with a generic message.

#### Scenario: Valid JPEG and PNG
- **WHEN** a JPEG or a PNG (also RGBA or greyscale) is decoded with a matching content type, including a `; charset` parameter or upper-case letters
- **THEN** an RGB uint8 array of the image's height and width is returned

#### Scenario: Rejected uploads
- **WHEN** the content type is missing or `text/plain`, or the body is a GIF sent as `image/png`
- **THEN** an `UploadError` with status 415 is raised
- **WHEN** the body is empty or is random bytes sent as `image/jpeg`
- **THEN** an `UploadError` with status 400 is raised
- **WHEN** the body is larger than 20 MB, or the header declares more than 40 megapixels
- **THEN** an `UploadError` with status 413 is raised, before the pixels are decoded

### Requirement: Model service
The system SHALL run detection, the optional baseline classifier and the explanations through one service that serialises model calls.

#### Scenario: Prediction
- **GIVEN** a detector returning boxes with confidences 0.9, 0.3 and 0.02
- **WHEN** an image is predicted
- **THEN** the response lists the 0.9 and 0.3 boxes (sorted by confidence, in source pixels), the species of the 0.9 box, the image size and a latency in milliseconds
- **AND** the baseline part holds the classifier's species, its probability and the top 3 species, or is null without a classifier

#### Scenario: No detection
- **WHEN** the detector finds nothing at or above 0.25
- **THEN** the image-level species is null

#### Scenario: Explanation
- **WHEN** an image is explained
- **THEN** the response holds the target detection, a PNG data URL of the occlusion overlay, and a PNG data URL of the Grad-CAM overlay when a classifier is loaded
- **AND** without any detection the occlusion overlay and the target are null
- **AND** the overlays are at most 1024 px on the long side

### Requirement: Fixed sample list
The system SHALL offer test images chosen at start-up, up to 2 per species with a fixed seed, addressed only by integer id.

#### Scenario: Samples
- **WHEN** the sample list is built from a prepared dataset
- **THEN** every species with labelled test images has up to 2 samples, each with its true species, ids run from 0, and the list is the same on every start
- **WHEN** the dataset YAML does not exist
- **THEN** the list is empty and the app still serves uploads

### Requirement: HTTP API
The system SHALL serve the page and a JSON API with security headers on every response, and SHALL reject requests that do not come from a local host name.

#### Scenario: Page and info
- **WHEN** `/`, `/app.js` or `/app.css` is requested
- **THEN** the fixed file is returned with its content type and the security headers
- **WHEN** `/api/info` is requested
- **THEN** the class names, device, threshold, whether a baseline is loaded, and the samples (id and true species) are returned

#### Scenario: Sample image
- **WHEN** `/api/samples/<id>/image` is requested for a listed id
- **THEN** the image bytes are returned as `image/jpeg`
- **WHEN** the id is not listed, not a number, negative, or contains path characters
- **THEN** 404 is returned

#### Scenario: Predict and explain endpoints
- **WHEN** an image is POSTed to `/api/predict` or `/api/explain`
- **THEN** the service result is returned as JSON
- **WHEN** `Content-Length` is missing
- **THEN** 411 is returned; larger than 20 MB gives 413 without reading the body; a decoding error gives its status with a JSON `error`

#### Scenario: Errors
- **WHEN** an unknown path is requested
- **THEN** 404 is returned; a wrong method on a known path gives 405
- **WHEN** the service raises an unexpected error
- **THEN** 500 with the generic message `internal error` is returned and no exception text reaches the client

#### Scenario: Host check
- **WHEN** the `Host` header names another host (for example `evil.example:8000`) or is missing
- **THEN** 403 is returned and no model work runs

### Requirement: Serve command
The system SHALL start the app with `python -m parasite_eggs serve --weights <best.pt> [--baseline <ckpt>]`.

#### Scenario: Missing weights
- **WHEN** the detector weights or the given baseline checkpoint do not exist
- **THEN** the command logs the error and exits with 1 without starting a server

#### Scenario: Non-local bind
- **WHEN** `--host` is not a loopback address
- **THEN** a warning that the app has no authentication is logged
