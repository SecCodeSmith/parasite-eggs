# Test contract

Everything a test may import or rely on. Names are final; the implementer may add private helpers only.

## 0. Renames in `parasite_eggs/xai.py`

- `_occlusion_heatmap(detector, image, target)` becomes `occlusion_heatmap(detector, image: np.ndarray, target: Detection) -> np.ndarray` (same body; the private name is removed and every caller updated).
- `_gradcam_heatmap(classifier, image, predicted, device)` becomes `gradcam_heatmap(classifier: LoadedClassifier, image: np.ndarray, predicted: int, device: torch.device) -> np.ndarray`.

## 1. Module `parasite_eggs/webapp.py`

Constants:

```python
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
ACCEPTED_CONTENT_TYPES = frozenset({"image/jpeg", "image/png"})
ACCEPTED_FORMATS = frozenset({"JPEG", "PNG"})
LIST_CONF_FLOOR = 0.05
TOP_K_BASELINE = 3
MAX_OVERLAY_SIDE = 1024
SAMPLES_PER_CLASS = 2
SAMPLE_SEED = 42
LOCAL_HOST_NAMES = frozenset({"127.0.0.1", "localhost"})
GENERIC_DECODE_ERROR = "not a readable JPEG or PNG image"
INTERNAL_ERROR = "internal error"
WEB_DIR = Path(__file__).with_name("web")
STATIC_FILES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
}
SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; script-src 'self'; "
                               "style-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; "
                               "frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
```

### 1.1 Uploads

```python
class UploadError(ValueError):
    def __init__(self, status: int, message: str) -> None  # .status: int, str(error) == message

def decode_upload(body: bytes, content_type: str | None) -> np.ndarray
```
Order of checks: content type (media type before `;`, stripped, lower-cased) not in `ACCEPTED_CONTENT_TYPES` → 415 `"unsupported content type"`; empty body → 400 `"empty upload"`; `len(body) > MAX_UPLOAD_BYTES` → 413 `"upload too large"`; Pillow cannot identify the bytes → 400 `GENERIC_DECODE_ERROR`; format not in `ACCEPTED_FORMATS` → 415 `"unsupported content type"`; `width * height > MAX_IMAGE_PIXELS` (read from the header, before decoding pixels) → 413 `"image too large"`; any error while decoding pixels (`OSError`, `ValueError`, `Image.DecompressionBombError`, `SyntaxError`) → 400 `GENERIC_DECODE_ERROR`. Returns `np.ndarray` H×W×3 `uint8` RGB (RGBA, L, P converted).

### 1.2 Samples

```python
@dataclass(frozen=True)
class Sample:
    id: int
    image: Path
    true_species: str

def list_samples(data_yaml: Path, split: str = "test", per_class: int = SAMPLES_PER_CLASS,
                 seed: int = SAMPLE_SEED) -> list[Sample]
```
Uses `evaluation.load_dataset`, `evaluation.split_images`, `evaluation.read_label_file` and `dataset.majority_class`. An image's species is the majority class of its label rows; images without label rows are skipped. Per class (ascending class id), candidates sorted by file name, `np.random.default_rng(seed).choice(len, size=min(per_class, len), replace=False)`, picks kept in sorted index order; one rng shared across classes in class order. Ids are 0..n-1 in that order. A missing `data_yaml` → `[]` and a warning log (no exception). Other errors propagate.

### 1.3 Model service

```python
class ModelService:
    def __init__(self, detector: Any, classifier: LoadedClassifier | None = None,
                 device: str = "0", conf: float = DEFAULT_CONF_THRESHOLD) -> None
    def info(self) -> dict
    def predict(self, image: np.ndarray) -> dict
    def explain(self, image: np.ndarray) -> dict
```
`detector` is duck-typed: `class_names() -> list[str]`, `device_name() -> str`, `predict_arrays(images, conf) -> list[list[Detection]]`. Every call to the detector or classifier happens while holding one `threading.Lock` (attribute `self._lock`).

`info()` → `{"classes": list[str], "device": str, "conf": float, "has_baseline": bool}`.

`predict(image)` → 
```python
{
  "width": int, "height": int,
  "detections": [{"x1","y1","x2","y2": float, "class_id": int, "species": str, "confidence": float}, ...],  # conf >= LIST_CONF_FLOOR, sorted desc
  "species": str | None,          # detections.image_prediction(..., self.conf); None for NO_DETECTION
  "confidence": float | None,     # of the box that gave "species"
  "latency_ms": float,            # detector call only, >= 0
  "baseline": None | {"species": str, "confidence": float,
                      "top": [{"species": str, "probability": float}, ...]},  # TOP_K_BASELINE, desc
}
```
The detector is called once with `conf=LIST_CONF_FLOOR`; the classifier through `classifier.predict_probabilities(loaded, [image], device)`.

`explain(image)` →
```python
{
  "target": None | <detection dict as above>,   # most confident detection >= self.conf
  "occlusion_png": None | "data:image/png;base64,...",   # xai.overlay_heatmap(image, xai.occlusion_heatmap(...))
  "gradcam_png": None | "data:image/png;base64,...",     # classifier's argmax class, xai.gradcam_heatmap
  "seconds": float,
}
```
Overlays are downscaled (aspect kept, `Image.Resampling.LANCZOS`) so the long side is at most `MAX_OVERLAY_SIDE`; smaller images keep their size.

### 1.4 HTTP

```python
def make_handler(service: ModelService, samples: Sequence[Sample],
                 allowed_hosts: frozenset[str] = LOCAL_HOST_NAMES) -> type[http.server.BaseHTTPRequestHandler]
def make_server(service: ModelService, samples: Sequence[Sample], host: str = DEFAULT_HOST,
                port: int = DEFAULT_PORT) -> http.server.ThreadingHTTPServer
```
`make_server` builds the handler with `allowed_hosts = LOCAL_HOST_NAMES | {host}`; `port=0` picks a free port (tests use it and read `server.server_address`). The caller runs `serve_forever()` / `shutdown()` / `server_close()`.

Routes (exact paths; a query string is ignored):

| Method | Path | Response |
|---|---|---|
| GET | `/`, `/app.js`, `/app.css` | file from `WEB_DIR` with the `STATIC_FILES` type |
| GET | `/api/info` | `service.info()` plus `"samples": [{"id": int, "true_species": str}]` |
| GET | `/api/samples/<id>/image` | sample bytes, `image/jpeg`; `<id>` must match `^[0-9]{1,6}$` and be listed, else 404 |
| POST | `/api/predict` | `service.predict(decode_upload(body, Content-Type))` |
| POST | `/api/explain` | `service.explain(decode_upload(body, Content-Type))` |

Rules:
- Host check first: the `Host` header's name (port removed; `[::1]`-style brackets allowed) must be in `allowed_hosts`, else 403 `{"error": "forbidden host"}`. Missing `Host` → 403.
- POST: no `Content-Length` → 411 `{"error": "length required"}`; not a non-negative integer → 400; above `MAX_UPLOAD_BYTES` → 413 `{"error": "upload too large"}` without reading the body.
- `UploadError` → its status, `{"error": str(error)}`.
- Known path with another method → 405 with an `Allow` header. Unknown path → 404 `{"error": "not found"}`.
- Any other exception → 500 `{"error": INTERNAL_ERROR}`; logged with `logger.exception`, never sent.
- Every response (including errors and static files) carries all `SECURITY_HEADERS` and a correct `Content-Length`. JSON responses are `application/json; charset=utf-8`.
- `log_message` goes to the `parasite_eggs.webapp` logger at INFO.

### 1.5 CLI

```python
def run_cli(args) -> int
```
Args: `weights: Path`, `baseline: Path | None`, `data: Path`, `host: str`, `port: int`, `conf: float`, `device: str`. Missing `weights` or a given but missing `baseline` → error log, return 1, nothing loaded. `GpuUnavailableError` → error log, return 1. A non-loopback `host` (per `ipaddress.ip_address(...).is_loopback`, with `localhost` counted as loopback) → warning containing `"no authentication"`. Loads `YoloDetector(weights, device)` and `classifier.load_classifier(baseline, device)`, builds samples from `data`, logs `http://<host>:<port>/`, serves until `KeyboardInterrupt`, closes the detector, returns 0. Tests patch `webapp.YoloDetector`, `webapp.load_classifier` and `webapp.make_server`.

## 2. Static page `parasite_eggs/web/`

- `index.html`: loads only `app.css` and `app.js` (relative, same origin); no inline `<script>` body, no `style=` attributes, no `on*=` attributes, no external URL (`http:`/`https:`/`//`).
- `app.js`: uses `fetch` against the routes above; sets text only through `textContent`; never uses `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write` or `eval`.
- UI (revised 2026-12-19 at the owner's request): sample picker (grouped by true species) and file upload (button and drag-and-drop); the image with YOLO boxes on a canvas and a confidence slider filtering boxes client-side; then a side-by-side comparison of two columns, **YOLO** (species, confidence, detection list, latency, occlusion overlay) and **ResNet baseline** (species, probability, top 3 bars, Grad-CAM overlay), with a one-line agreement verdict (both agree / they disagree, and correct/wrong against the true species for a sample). The explanation is requested automatically right after every prediction (no button); while it runs each overlay slot shows a working state. Without a loaded baseline the ResNet column is hidden and YOLO takes the full width. A visible error line for failed requests.

## 3. `__main__.py`

`serve` subcommand: `--weights` (Path, required), `--baseline` (Path, default None), `--data` (default `DEFAULT_DATA_YAML`), `--host` (default `127.0.0.1`), `--port` (int, 8000), `--conf` (float, 0.25), `--device` (default `"0"`). `COMMAND_MODULES["serve"] = "parasite_eggs.webapp"`.

## 4. `pyproject.toml`

`[tool.setuptools.package-data] parasite_eggs = ["web/*"]`.

## 5. Test fixtures

- A fake detector class with `class_names`, `device_name`, `predict_arrays` returning preset detections and recording `conf` and call count.
- `TinyNet` classifier from the existing `tiny_net_factory` fixture wrapped in `LoadedClassifier` (see `tests/test_xai.py` for how it is built).
- HTTP tests start `make_server(..., port=0)` with `serve_forever` in a daemon thread and use `http.client.HTTPConnection` (so the `Host` header can be set); the server is shut down in fixture teardown.
- No test uses CUDA, real weights or the network beyond 127.0.0.1.
