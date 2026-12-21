# Proposal

## Why

The owner asked on 2026-12-19 for "a simple web app to show the work of the model". The project only has command-line tools and static reports, which are awkward to demonstrate live in the course presentation. A local page where one picks a test image or uploads one and sees the detector's boxes, the species, the confidence, the ResNet baseline's opinion and the XAI heat maps shows the whole system in one place.

Observed facts (2026-12-19):
- The winning detector is `runs/detect/yolo26s_pretrained/weights/best.pt`; the baseline is `runs/classify/resnet18_baseline/weights/best.pt`.
- `YoloDetector.predict_arrays`, `classifier.load_classifier` / `predict_probabilities`, and the occlusion and Grad-CAM code in `xai.py` already do all the model work; the web app only has to call them.
- The Python environment has no web framework, and the owner's rules say "nothing runtime that a few lines of code can do", so the server uses the standard library (`http.server`).

## What Changes

- New module `parasite_eggs/webapp.py`: upload decoding with size, format and pixel limits; a `ModelService` that runs detection, the baseline classifier and the explanations; a small JSON API on `http.server.ThreadingHTTPServer`; a fixed list of test sample images.
- New static page `parasite_eggs/web/` (`index.html`, `app.js`, `app.css`), no external scripts, fonts or CDNs.
- New CLI command `serve`.
- `xai.py`: the private `_occlusion_heatmap` and `_gradcam_heatmap` become public (`occlusion_heatmap`, `gradcam_heatmap`) so the web app reuses them.
- `pyproject.toml`: ships `web/*` as package data.

Out of scope: authentication, multi-user hosting, HTTPS, batch upload, saving uploads, model training from the page.

## Capabilities

### New Capabilities
- `demo-web-app`: A local web page that runs the trained detector, the baseline classifier and the explanations on one image at a time.

## Impact

- New code only, plus two renames in `xai.py`. No new dependency.
- A new network listener: bound to 127.0.0.1 by default, so this change gets a red-team round (injection, authorisation, abuse).
