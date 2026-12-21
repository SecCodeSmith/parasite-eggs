"""Local demo web app: upload or pick an egg image, see the detector's boxes, the ResNet baseline and the explanations.

The server uses only the standard library, binds to the loopback interface by default and has no authentication.
"""

from __future__ import annotations

import base64
import http.server
import io
import ipaddress
import json
import logging
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from parasite_eggs import xai
from parasite_eggs.classifier import LoadedClassifier, load_classifier, predict_probabilities, resolve_device
from parasite_eggs.dataset import majority_class
from parasite_eggs.detections import DEFAULT_CONF_THRESHOLD, Detection
from parasite_eggs.evaluation import load_dataset, read_label_file, split_images
from parasite_eggs.gpu import GpuUnavailableError
from parasite_eggs.yolo_adapter import YoloDetector

logger = logging.getLogger("parasite_eggs.webapp")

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
UNSUPPORTED_TYPE_ERROR = "unsupported content type"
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

JSON_CONTENT_TYPE = "application/json; charset=utf-8"
SAMPLE_IMAGE_CONTENT_TYPE = "image/jpeg"
SAMPLE_IMAGE_PATH = re.compile(r"/api/samples/([0-9]{1,6})/image")
REQUEST_TIMEOUT_SECONDS = 30
DRAIN_LIMIT_BYTES = 1024 * 1024
PNG_DATA_URL_PREFIX = "data:image/png;base64,"
BROWSER_LOG_FORMAT = "%s - %s"


# --------------------------------------------------------------------------- uploads


class UploadError(ValueError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _media_type(content_type: str | None) -> str:
    return (content_type or "").split(";")[0].strip().lower()


def _open_image(body: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(body))
    except Image.DecompressionBombError as error:
        raise UploadError(413, "image too large") from error
    except (OSError, ValueError, SyntaxError) as error:
        raise UploadError(400, GENERIC_DECODE_ERROR) from error


def _decoded_rgb(image: Image.Image) -> np.ndarray:
    try:
        return np.array(image.convert("RGB"), dtype=np.uint8)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise UploadError(400, GENERIC_DECODE_ERROR) from error


def decode_upload(body: bytes, content_type: str | None) -> np.ndarray:
    if _media_type(content_type) not in ACCEPTED_CONTENT_TYPES:
        raise UploadError(415, UNSUPPORTED_TYPE_ERROR)
    if not body:
        raise UploadError(400, "empty upload")
    if len(body) > MAX_UPLOAD_BYTES:
        raise UploadError(413, "upload too large")
    with _open_image(body) as image:
        if image.format not in ACCEPTED_FORMATS:
            raise UploadError(415, UNSUPPORTED_TYPE_ERROR)
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise UploadError(413, "image too large")
        return _decoded_rgb(image)


# --------------------------------------------------------------------------- samples


@dataclass(frozen=True)
class Sample:
    id: int
    image: Path
    true_species: str


def _images_by_class(root: Path, split: str) -> dict[int, list[Path]]:
    by_class: dict[int, list[Path]] = {}
    for image in split_images(root, split):
        rows = read_label_file(root / "labels" / split / f"{image.stem}.txt")
        if rows:
            by_class.setdefault(majority_class([row[0] for row in rows]), []).append(image)
    return by_class


def list_samples(
    data_yaml: Path, split: str = "test", per_class: int = SAMPLES_PER_CLASS, seed: int = SAMPLE_SEED
) -> list[Sample]:
    if not data_yaml.is_file():
        logger.warning("Dataset descriptor %s not found; the sample picker will be empty", data_yaml)
        return []
    root, class_names = load_dataset(data_yaml)
    by_class = _images_by_class(root, split)
    rng = np.random.default_rng(seed)
    samples: list[Sample] = []
    for class_id in sorted(by_class):
        candidates = sorted(by_class[class_id], key=lambda path: path.name)
        picks = sorted(int(i) for i in rng.choice(len(candidates), size=min(per_class, len(candidates)), replace=False))
        first_id = len(samples)
        samples.extend(Sample(first_id + n, candidates[i], class_names[class_id]) for n, i in enumerate(picks))
    return samples


# --------------------------------------------------------------------------- model service


def _detection_json(detection: Detection) -> dict:
    return {
        "x1": float(detection.x1), "y1": float(detection.y1), "x2": float(detection.x2), "y2": float(detection.y2),
        "class_id": int(detection.class_id), "species": detection.species, "confidence": float(detection.confidence),
    }


def _downscaled(image: np.ndarray) -> np.ndarray:
    picture = Image.fromarray(image)
    longest = max(picture.size)
    if longest <= MAX_OVERLAY_SIDE:
        return image
    scale = MAX_OVERLAY_SIDE / longest
    size = (max(1, round(picture.width * scale)), max(1, round(picture.height * scale)))
    return np.asarray(picture.resize(size, Image.Resampling.LANCZOS))


def _overlay_png_data_url(image: np.ndarray, heatmap: np.ndarray) -> str:
    """Shrink before blending: the overlay needs several float64 copies of the image."""
    small = _downscaled(image)
    if small.shape[:2] != heatmap.shape[:2]:
        heatmap = xai.upsample_to(heatmap, small.shape[:2])
    buffer = io.BytesIO()
    Image.fromarray(xai.overlay_heatmap(small, heatmap)).save(buffer, format="PNG")
    return PNG_DATA_URL_PREFIX + base64.b64encode(buffer.getvalue()).decode("ascii")


class ModelService:
    """Serialises every model call: neither the detector nor the torch classifier is safe for concurrent use."""

    def __init__(
        self, detector: Any, classifier: LoadedClassifier | None = None, device: str = "0",
        conf: float = DEFAULT_CONF_THRESHOLD,
    ) -> None:
        self.detector = detector
        self.classifier = classifier
        self.device = device
        self.conf = conf
        self._lock = threading.Lock()
        self._classes = list(detector.class_names())
        self._device_name = detector.device_name()

    def info(self) -> dict:
        return {
            "classes": list(self._classes), "device": self._device_name, "conf": self.conf,
            "has_baseline": self.classifier is not None,
        }

    def predict(self, image: np.ndarray) -> dict:
        with self._lock:
            started = time.perf_counter()
            found = self.detector.predict_arrays([image], LIST_CONF_FLOOR)[0]
            latency_ms = (time.perf_counter() - started) * 1000
            baseline = self._baseline(image)
        listed = sorted((d for d in found if d.confidence >= LIST_CONF_FLOOR), key=lambda d: -d.confidence)
        top = self._top_at_threshold(listed)
        return {
            "width": int(image.shape[1]), "height": int(image.shape[0]),
            "detections": [_detection_json(d) for d in listed],
            "species": None if top is None else top.species,
            "confidence": None if top is None else float(top.confidence),
            "latency_ms": float(latency_ms),
            "baseline": baseline,
        }

    def explain(self, image: np.ndarray) -> dict:
        with self._lock:
            started = time.perf_counter()
            target = self._top_at_threshold(self.detector.predict_arrays([image], self.conf)[0])
            occlusion = None if target is None else xai.occlusion_heatmap(self.detector, image, target)
            gradcam = None if self.classifier is None else self._gradcam(image)
            seconds = time.perf_counter() - started
        return {
            "target": None if target is None else _detection_json(target),
            "occlusion_png": None if occlusion is None else _overlay_png_data_url(image, occlusion),
            "gradcam_png": None if gradcam is None else _overlay_png_data_url(image, gradcam),
            "seconds": float(seconds),
        }

    def _top_at_threshold(self, detections: Sequence[Detection]) -> Detection | None:
        reaching = [d for d in detections if d.confidence >= self.conf]
        return max(reaching, key=lambda d: d.confidence, default=None)

    def _baseline(self, image: np.ndarray) -> dict | None:
        if self.classifier is None:
            return None
        probabilities = predict_probabilities(self.classifier, [image], self.device)[0]
        order = np.argsort(-probabilities)[:TOP_K_BASELINE]
        top = [
            {"species": self.classifier.class_names[i], "probability": float(probabilities[i])} for i in order
        ]
        return {"species": top[0]["species"], "confidence": top[0]["probability"], "top": top}

    def _gradcam(self, image: np.ndarray) -> np.ndarray:
        probabilities = predict_probabilities(self.classifier, [image], self.device)[0]
        return xai.gradcam_heatmap(self.classifier, image, int(np.argmax(probabilities)), resolve_device(self.device))


# --------------------------------------------------------------------------- HTTP


def _host_name(host_header: str | None) -> str:
    host = (host_header or "").strip().lower()
    if host.startswith("["):
        return host[1:].partition("]")[0]
    if host.count(":") == 1:
        return host.partition(":")[0]
    return host


def _declared_length(header: str | None) -> int:
    if header is None:
        raise UploadError(411, "length required")
    if not (header.isascii() and header.isdecimal()):
        raise UploadError(400, "invalid content length")
    if len(header) > len(str(MAX_UPLOAD_BYTES)):
        raise UploadError(413, "upload too large")
    length = int(header)
    if length > MAX_UPLOAD_BYTES:
        raise UploadError(413, "upload too large")
    return length


class _DemoHandler(http.server.BaseHTTPRequestHandler):
    service: Any
    samples: dict[int, Sample]
    allowed_hosts: frozenset[str]
    timeout = REQUEST_TIMEOUT_SECONDS

    def do_GET(self) -> None:
        self._dispatch()

    do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = do_GET

    def log_message(self, format: str, *args: Any) -> None:
        logger.info(BROWSER_LOG_FORMAT, self.address_string(), format % args)

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        self.close_connection = True
        self._send_json(code, {"error": http.HTTPStatus(code).phrase.lower()})

    def _dispatch(self) -> None:
        try:
            if _host_name(self.headers.get("Host")) not in self.allowed_hosts:
                self._reject(403, "forbidden host")
                return
            self._route(self._request_path())
        except UploadError as error:
            self._send_json(error.status, {"error": str(error)})
        except Exception:
            logger.exception("Unhandled error while serving %s %s", self.command, self.path)
            self._send_json(500, {"error": INTERNAL_ERROR})

    def _request_path(self) -> str:
        # http.server rewrites a leading "//" in self.path; routes are matched on the target as the client sent it.
        target = self.requestline.split()[1]
        return target.partition("?")[0]

    def _route(self, path: str) -> None:
        methods = self._methods_for(path)
        if methods is None:
            self._reject(404, "not found")
        elif self.command not in methods:
            self._reject(405, "method not allowed", {"Allow": ", ".join(methods)})
        else:
            methods[self.command]()

    def _methods_for(self, path: str) -> dict[str, Callable[[], None]] | None:
        if path in STATIC_FILES:
            return {"GET": partial(self._send_static, path)}
        if path == "/api/info":
            return {"GET": self._send_info}
        if path == "/api/predict":
            return {"POST": partial(self._send_analysis, self.service.predict)}
        if path == "/api/explain":
            return {"POST": partial(self._send_analysis, self.service.explain)}
        sample_path = SAMPLE_IMAGE_PATH.fullmatch(path)
        if sample_path is not None:
            return {"GET": partial(self._send_sample_image, int(sample_path.group(1)))}
        return None

    def _reject(self, status: int, message: str, extra_headers: dict[str, str] | None = None) -> None:
        self._drain_small_body()
        self._send_json(status, {"error": message}, extra_headers)

    def _drain_small_body(self) -> None:
        # Closing a socket with unread request data resets the connection and can destroy the response in flight.
        declared = self.headers.get("Content-Length", "")
        if declared.isascii() and declared.isdecimal() and 0 < int(declared) <= DRAIN_LIMIT_BYTES:
            self.rfile.read(int(declared))

    def _send_static(self, path: str) -> None:
        file_name, content_type = STATIC_FILES[path]
        self._send(200, (WEB_DIR / file_name).read_bytes(), content_type)

    def _send_info(self) -> None:
        samples = [{"id": s.id, "true_species": s.true_species} for s in self.samples.values()]
        self._send_json(200, {**self.service.info(), "samples": samples})

    def _send_sample_image(self, sample_id: int) -> None:
        sample = self.samples.get(sample_id)
        if sample is None:
            self._send_json(404, {"error": "not found"})
            return
        self._send(200, sample.image.read_bytes(), SAMPLE_IMAGE_CONTENT_TYPE)

    def _send_analysis(self, analyse: Callable[[np.ndarray], dict]) -> None:
        content_type = self.headers.get("Content-Type")
        if _media_type(content_type) not in ACCEPTED_CONTENT_TYPES:
            self._drain_small_body()
            raise UploadError(415, UNSUPPORTED_TYPE_ERROR)
        body = self.rfile.read(_declared_length(self.headers.get("Content-Length")))
        self._send_json(200, analyse(decode_upload(body, content_type)))

    def _send_json(self, status: int, payload: dict, extra_headers: dict[str, str] | None = None) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), JSON_CONTENT_TYPE, extra_headers)

    def _send(self, status: int, body: bytes, content_type: str, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in {**SECURITY_HEADERS, **(extra_headers or {})}.items():
            self.send_header(name, value)
        self.end_headers()
        if getattr(self, "command", None) != "HEAD":
            self.wfile.write(body)


def make_handler(
    service: ModelService, samples: Sequence[Sample], allowed_hosts: frozenset[str] = LOCAL_HOST_NAMES
) -> type[http.server.BaseHTTPRequestHandler]:
    return type(
        "DemoHandler", (_DemoHandler,),
        {
            "service": service,
            "samples": {sample.id: sample for sample in samples},
            "allowed_hosts": frozenset(host.lower() for host in allowed_hosts),
        },
    )


def make_server(
    service: ModelService, samples: Sequence[Sample], host: str = DEFAULT_HOST, port: int = DEFAULT_PORT
) -> http.server.ThreadingHTTPServer:
    handler = make_handler(service, samples, LOCAL_HOST_NAMES | {host})
    return http.server.ThreadingHTTPServer((host, port), handler)


# --------------------------------------------------------------------------- command line


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _missing_file(args) -> Path | None:
    for path in (args.weights, args.baseline):
        if path is not None and not Path(path).is_file():
            return Path(path)
    return None


def _serve(args, detector: Any) -> None:
    classifier = None if args.baseline is None else load_classifier(args.baseline, args.device)
    service = ModelService(detector, classifier, args.device, args.conf)
    server = make_server(service, list_samples(args.data), args.host, args.port)
    try:
        logger.info("Serving on http://%s:%d/ (Ctrl+C to stop)", args.host, args.port)
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Stopping")
    finally:
        server.server_close()


def run_cli(args) -> int:
    missing = _missing_file(args)
    if missing is not None:
        logger.error("File not found: %s", missing)
        return 1
    if not _is_loopback(args.host):
        logger.warning("Listening on %s: the demo has no authentication, anyone who can reach it can use it", args.host)
    try:
        with YoloDetector(args.weights, args.device) as detector:
            _serve(args, detector)
    except GpuUnavailableError as error:
        logger.error("%s", error)
        return 1
    return 0
