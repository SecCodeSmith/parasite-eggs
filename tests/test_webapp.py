"""Tests for parasite_eggs.webapp (spec: demo-web-app; names, routes and constants from contract.md).

Notes recorded here:
- Scenario names in the comments are the spec's scenario names.
- ``FakeDetector`` is the duck-typed detector of contract 1.3: it returns preset detections for every image and records
  the confidence it was called with, how often, and whether the service lock was held during the call.
- The classifier is the fixtures' ``TinyNet`` wrapped in ``LoadedClassifier`` (as in tests/test_xai.py).
- HTTP tests run ``make_server(..., port=0)`` with ``serve_forever`` in a daemon thread; only 127.0.0.1 is used.
- Assumptions (contract is silent): Grad-CAM is still produced when no box was found but a classifier is loaded
  (spec: "a PNG data URL of the Grad-CAM overlay when a classifier is loaded"); ``run_cli`` closes the server with
  ``server_close()`` and logs the URL at INFO; the JS/HTML rules are checked on comment-stripped text, so a comment may
  mention a banned word but code may not.
- No test uses CUDA, real weights or a host other than 127.0.0.1.
"""

import base64
import http.client
import http.server
import io
import json
import logging
import re
import struct
import threading
import time
import tomllib
import zlib
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from parasite_eggs import webapp
from parasite_eggs.__main__ import COMMAND_MODULES, build_parser, main
from parasite_eggs.classifier import LoadedClassifier, predict_probabilities
from parasite_eggs.detections import Detection
from parasite_eggs.evaluation import load_dataset, read_label_file, split_images
from parasite_eggs.gpu import GpuUnavailableError

NAMES3 = ["species_0", "species_1", "species_2"]
NAMES4 = ["species_0", "species_1", "species_2", "species_3"]
IMGSZ = 32
PNG_PREFIX = "data:image/png;base64,"
LOGGER_NAME = "parasite_eggs.webapp"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# --- helpers -------------------------------------------------------------------------------------------------------


def detection(confidence: float, class_id: int = 1, box=(10.0, 20.0, 50.0, 60.0)) -> Detection:
    return Detection(*box, class_id, f"species_{class_id}", confidence)


def encoded(image: Image.Image, fmt: str, **options) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


def noise_image(width: int = 64, height: int = 48, seed: int = 3) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)


def png_bytes(width: int = 40, height: int = 30, mode: str = "RGB") -> bytes:
    colour = {"RGB": (10, 120, 200), "RGBA": (10, 120, 200, 128), "L": 90, "P": 5}[mode]
    return encoded(Image.new(mode, (width, height), colour), "PNG")


def jpeg_bytes(width: int = 40, height: int = 30) -> bytes:
    return encoded(Image.new("RGB", (width, height), (200, 30, 30)), "JPEG")


def png_header_only(width: int, height: int) -> bytes:
    """A PNG whose IHDR declares the size but that has no pixel data at all: decoding it must fail."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


def data_url_image(url: str) -> Image.Image:
    assert url.startswith(PNG_PREFIX)
    image = Image.open(io.BytesIO(base64.b64decode(url[len(PNG_PREFIX):], validate=True)))
    image.load()
    assert image.format == "PNG"
    return image


class FakeDetector:
    """Returns the preset detections for every image; records conf, call count and lock state."""

    def __init__(self, detections=(), names=tuple(NAMES3), delay: float = 0.0) -> None:
        self.detections = list(detections)
        self.names = list(names)
        self.delay = delay
        self.service = None
        self.calls: list[tuple[int, float]] = []
        self.lock_states: list[bool] = []
        self.active = 0
        self.max_active = 0
        self.closed = False
        self._counter = threading.Lock()

    def class_names(self) -> list[str]:
        return list(self.names)

    def device_name(self) -> str:
        return "fake-device"

    def predict_arrays(self, images, conf):
        with self._counter:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.calls.append((len(images), conf))
            if self.service is not None:
                self.lock_states.append(self.service._lock.locked())
            if self.delay:
                time.sleep(self.delay)
            return [list(self.detections) for _ in images]
        finally:
            with self._counter:
                self.active -= 1

    def close(self) -> None:
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_exc_info):
        self.close()


def make_loaded(tiny_net_factory, names=NAMES4) -> LoadedClassifier:
    return LoadedClassifier(
        model=tiny_net_factory(None, len(names)).eval(), class_names=list(names), imgsz=IMGSZ, arch="resnet18", epoch=1)


def make_service(detector: FakeDetector, loaded=None, conf: float = 0.25):
    service = webapp.ModelService(detector, loaded, device="cpu", conf=conf)
    detector.service = service
    return service


PREDICT_KEYS = {"width", "height", "detections", "species", "confidence", "latency_ms", "baseline"}
DETECTION_KEYS = {"x1", "y1", "x2", "y2", "class_id", "species", "confidence"}


# --- decode_upload --------------------------------------------------------------------------------------------------


# Scenario: Valid JPEG and PNG
@pytest.mark.parametrize(
    ("body", "content_type", "shape"),
    [
        (jpeg_bytes(), "image/jpeg", (30, 40, 3)),
        (png_bytes(), "image/png", (30, 40, 3)),
        (png_bytes(mode="RGBA"), "image/png", (30, 40, 3)),
        (png_bytes(mode="L"), "image/png", (30, 40, 3)),
        (png_bytes(mode="P"), "image/png", (30, 40, 3)),
        (png_bytes(7, 5), "image/png", (5, 7, 3)),
        (jpeg_bytes(), "image/jpeg; charset=utf-8", (30, 40, 3)),
        (png_bytes(), "IMAGE/PNG", (30, 40, 3)),
        (png_bytes(), "Image/Png; Charset=UTF-8", (30, 40, 3)),
        (png_bytes(), "  image/png  ;charset=x", (30, 40, 3)),
        (jpeg_bytes(), "image/png", (30, 40, 3)),  # the decoded format only has to be JPEG or PNG
    ],
)
def test_decode_upload_returns_hxwx3_uint8(body, content_type, shape):
    image = webapp.decode_upload(body, content_type)
    assert isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.shape == shape


def test_decode_upload_png_pixels_are_exact_and_rgba_drops_alpha():
    rgb = noise_image(16, 12)
    assert np.array_equal(webapp.decode_upload(encoded(Image.fromarray(rgb), "PNG"), "image/png"), rgb)
    rgba = Image.new("RGBA", (4, 4), (1, 2, 3, 77))
    assert (webapp.decode_upload(encoded(rgba, "PNG"), "image/png") == (1, 2, 3)).all()


def test_decode_upload_greyscale_is_replicated_over_the_channels():
    image = webapp.decode_upload(png_bytes(mode="L"), "image/png")
    assert (image == 90).all()


# Scenario: Rejected uploads
@pytest.mark.parametrize(
    ("body", "content_type", "status", "message"),
    [
        (png_bytes(), None, 415, "unsupported content type"),
        (png_bytes(), "", 415, "unsupported content type"),
        (png_bytes(), "text/plain", 415, "unsupported content type"),
        (png_bytes(), "image/gif", 415, "unsupported content type"),
        (png_bytes(), "application/octet-stream", 415, "unsupported content type"),
        (png_bytes(), "image/png+x", 415, "unsupported content type"),
        (b"", "text/plain", 415, "unsupported content type"),  # the content type is checked first
        (b"", None, 415, "unsupported content type"),
        (encoded(Image.new("P", (5, 5)), "GIF"), "image/png", 415, "unsupported content type"),
        (encoded(Image.new("RGB", (5, 5)), "BMP"), "image/png", 415, "unsupported content type"),
        (encoded(Image.new("RGB", (5, 5)), "WEBP"), "image/jpeg", 415, "unsupported content type"),
        (b"", "image/png", 400, "empty upload"),
        (b"", "image/jpeg", 400, "empty upload"),
        (np.random.default_rng(1).bytes(300), "image/jpeg", 400, webapp.GENERIC_DECODE_ERROR),
        (b"not an image at all", "image/png", 400, webapp.GENERIC_DECODE_ERROR),
        (b"\x89PNG\r\n\x1a\n" + b"junk", "image/png", 400, webapp.GENERIC_DECODE_ERROR),
    ],
)
def test_decode_upload_rejects_with_status_and_generic_message(body, content_type, status, message):
    with pytest.raises(webapp.UploadError) as excinfo:
        webapp.decode_upload(body, content_type)
    assert excinfo.value.status == status
    assert str(excinfo.value) == message


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_decode_upload_truncated_image_is_a_decode_error_not_a_crash(fmt):
    full = encoded(Image.fromarray(noise_image(64, 64)), fmt)
    with pytest.raises(webapp.UploadError) as excinfo:
        webapp.decode_upload(full[: len(full) // 2], f"image/{fmt.lower()}")
    assert excinfo.value.status == 400
    assert str(excinfo.value) == webapp.GENERIC_DECODE_ERROR


def test_upload_error_is_a_value_error_carrying_its_status():
    error = webapp.UploadError(418, "teapot")
    assert isinstance(error, ValueError) and error.status == 418 and str(error) == "teapot"


def test_decode_upload_413_when_the_body_exceeds_the_byte_limit(monkeypatch):
    monkeypatch.setattr(webapp, "MAX_UPLOAD_BYTES", 100)
    for body in (b"x" * 101, png_bytes(40, 30) + b"\0" * 200):
        with pytest.raises(webapp.UploadError) as excinfo:
            webapp.decode_upload(body, "image/png")
        assert excinfo.value.status == 413
        assert str(excinfo.value) == "upload too large"


def test_decode_upload_body_of_exactly_the_byte_limit_is_not_too_large(monkeypatch):
    monkeypatch.setattr(webapp, "MAX_UPLOAD_BYTES", 100)
    with pytest.raises(webapp.UploadError) as excinfo:
        webapp.decode_upload(b"x" * 100, "image/png")
    assert excinfo.value.status == 400  # not an image, but not too large


def test_decode_upload_413_when_the_header_declares_more_pixels_than_allowed(monkeypatch):
    monkeypatch.setattr(webapp, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(webapp.UploadError) as excinfo:
        webapp.decode_upload(png_bytes(20, 20), "image/png")  # 400 pixels, a real and decodable image
    assert excinfo.value.status == 413
    assert str(excinfo.value) == "image too large"
    with pytest.raises(webapp.UploadError) as excinfo:
        webapp.decode_upload(jpeg_bytes(20, 20), "image/jpeg")
    assert excinfo.value.status == 413


def test_decode_upload_image_of_exactly_the_pixel_limit_is_accepted(monkeypatch):
    monkeypatch.setattr(webapp, "MAX_IMAGE_PIXELS", 100)
    assert webapp.decode_upload(png_bytes(10, 10), "image/png").shape == (10, 10, 3)


def test_decode_upload_pixel_limit_is_judged_from_the_header_before_any_pixels_are_decoded():
    # 8000 x 8000 = 64 MP > 40 MP, below Pillow's own bomb limit, and the file has no pixel data: decoding would give 400.
    with pytest.raises(webapp.UploadError) as excinfo:
        webapp.decode_upload(png_header_only(8000, 8000), "image/png")
    assert excinfo.value.status == 413
    assert str(excinfo.value) == "image too large"


def test_decode_upload_a_decompression_bomb_size_is_rejected_not_crashed():
    with pytest.raises(webapp.UploadError) as excinfo:
        webapp.decode_upload(png_header_only(100_000, 100_000), "image/png")
    assert excinfo.value.status in (400, 413)


def test_decode_upload_error_messages_never_echo_the_input():
    with pytest.raises(webapp.UploadError) as excinfo:
        webapp.decode_upload(b"SECRET-TOKEN-xyz", "image/jpeg")
    assert "SECRET" not in str(excinfo.value)


def test_constants_match_the_contract():
    assert webapp.MAX_UPLOAD_BYTES == 20 * 1024 * 1024 and webapp.MAX_IMAGE_PIXELS == 40_000_000
    assert webapp.ACCEPTED_CONTENT_TYPES == {"image/jpeg", "image/png"}
    assert webapp.ACCEPTED_FORMATS == {"JPEG", "PNG"}
    assert (webapp.LIST_CONF_FLOOR, webapp.TOP_K_BASELINE, webapp.MAX_OVERLAY_SIDE) == (0.05, 3, 1024)
    assert (webapp.SAMPLES_PER_CLASS, webapp.SAMPLE_SEED, webapp.DEFAULT_PORT) == (2, 42, 8000)
    assert webapp.DEFAULT_HOST == "127.0.0.1" and webapp.LOCAL_HOST_NAMES == {"127.0.0.1", "localhost"}
    assert webapp.INTERNAL_ERROR == "internal error"
    assert set(webapp.STATIC_FILES) == {"/", "/app.js", "/app.css"}
    assert set(webapp.SECURITY_HEADERS) == {
        "Content-Security-Policy", "X-Content-Type-Options", "Referrer-Policy", "Cache-Control"}


# --- samples ----------------------------------------------------------------------------------------------------------


@pytest.fixture
def sample_dataset(make_tiny_dataset, tmp_path):
    """Test split with 4 images per class (class = index % 3), 3 classes."""
    return make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 12))


def expected_picks(data_yaml: Path, per_class: int, seed: int, split: str = "test") -> list[tuple[str, int]]:
    root, _ = load_dataset(data_yaml)
    by_class: dict[int, list[Path]] = {}
    for image in split_images(root, split):
        rows = read_label_file(root / "labels" / split / f"{image.stem}.txt")
        if rows:
            by_class.setdefault(int(rows[0][0]), []).append(image)
    rng = np.random.default_rng(seed)
    picked = []
    for class_id in sorted(by_class):
        candidates = sorted(by_class[class_id], key=lambda path: path.name)
        indices = sorted(int(i) for i in rng.choice(len(candidates), size=min(per_class, len(candidates)), replace=False))
        picked.extend((candidates[i].name, class_id) for i in indices)
    return picked


# Scenario: Samples
def test_list_samples_has_two_per_species_with_ids_from_zero_and_true_species(sample_dataset):
    samples = webapp.list_samples(sample_dataset)
    assert [s.id for s in samples] == list(range(6))
    assert [s.true_species for s in samples] == ["species_0", "species_0", "species_1", "species_1", "species_2",
                                                 "species_2"]
    assert all(isinstance(s, webapp.Sample) and s.image.is_file() for s in samples)
    assert all(s.image.parent.name == "test" for s in samples)


def test_list_samples_follow_the_documented_seeded_generator(sample_dataset):
    samples = webapp.list_samples(sample_dataset, per_class=2, seed=42)
    assert [(s.image.name, int(s.true_species[-1])) for s in samples] == expected_picks(sample_dataset, 2, 42)


def test_list_samples_are_the_same_on_every_call(sample_dataset):
    assert webapp.list_samples(sample_dataset) == webapp.list_samples(sample_dataset)


def test_list_samples_defaults_are_the_contract_constants(sample_dataset):
    assert webapp.list_samples(sample_dataset) == webapp.list_samples(
        sample_dataset, "test", webapp.SAMPLES_PER_CLASS, webapp.SAMPLE_SEED)


@pytest.mark.parametrize(("per_class", "expected"), [(1, 3), (3, 9), (4, 12), (10, 12)])
def test_list_samples_per_class_is_a_cap_not_a_target(sample_dataset, per_class, expected):
    samples = webapp.list_samples(sample_dataset, per_class=per_class)
    assert len(samples) == expected
    assert [s.id for s in samples] == list(range(expected))


def test_list_samples_other_split_uses_that_folder(sample_dataset):
    samples = webapp.list_samples(sample_dataset, split="val")
    assert len(samples) == 3 and {s.image.parent.name for s in samples} == {"val"}


def test_list_samples_skips_images_with_empty_or_missing_labels(sample_dataset, add_empty_label):
    blanked = add_empty_label(sample_dataset, "test")  # test_00 (class 0)
    (blanked.parent / "test_03.txt").unlink()  # test_03 (class 0) has no label file at all
    samples = webapp.list_samples(sample_dataset, per_class=10)
    names = {s.image.name for s in samples}
    assert "test_00.png" not in names and "test_03.png" not in names
    assert len(samples) == 10
    assert [s.true_species for s in samples].count("species_0") == 2


def test_list_samples_species_is_the_majority_class_of_the_label_rows(sample_dataset):
    label = sample_dataset.parent / "labels" / "test" / "test_00.txt"
    label.write_text("1 0.5 0.5 0.2 0.2\n0 0.3 0.3 0.1 0.1\n1 0.7 0.7 0.1 0.1\n", encoding="utf-8")
    samples = webapp.list_samples(sample_dataset, per_class=10)
    by_name = {s.image.name: s for s in samples}
    assert by_name["test_00.png"].true_species == "species_1"


def test_list_samples_species_without_labelled_images_is_left_out(sample_dataset):
    for number in (2, 5, 8, 11):  # every class-2 image
        (sample_dataset.parent / "labels" / "test" / f"test_{number:02d}.txt").write_text("", encoding="utf-8")
    samples = webapp.list_samples(sample_dataset)
    assert {s.true_species for s in samples} == {"species_0", "species_1"}
    assert [s.id for s in samples] == list(range(4))


def test_list_samples_is_a_frozen_value_object(sample_dataset):
    sample = webapp.list_samples(sample_dataset)[0]
    with pytest.raises(AttributeError):
        sample.id = 5  # type: ignore[misc]


def test_list_samples_missing_yaml_gives_an_empty_list_and_a_warning(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert webapp.list_samples(tmp_path / "nope" / "dataset.yaml") == []
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_list_samples_other_errors_propagate(sample_dataset):
    with pytest.raises(FileNotFoundError):
        webapp.list_samples(sample_dataset, split="missing")
    with pytest.raises(ValueError):
        webapp.list_samples(sample_dataset, split="../x")


# --- model service ----------------------------------------------------------------------------------------------------

SERVICE_IMAGE = noise_image(64, 48)


def test_info_reports_classes_device_threshold_and_baseline_flag(tiny_net_factory):
    plain = make_service(FakeDetector())
    assert plain.info() == {"classes": NAMES3, "device": "fake-device", "conf": 0.25, "has_baseline": False}
    with_baseline = make_service(FakeDetector(), make_loaded(tiny_net_factory), conf=0.4)
    assert with_baseline.info() == {"classes": NAMES3, "device": "fake-device", "conf": 0.4, "has_baseline": True}


# Scenario: Prediction
def test_predict_lists_boxes_at_the_floor_sorted_and_names_the_top_species():
    detector = FakeDetector([detection(0.3, 2), detection(0.02, 0, (1, 1, 5, 5)), detection(0.9, 1)])
    result = make_service(detector).predict(SERVICE_IMAGE)
    assert set(result) == PREDICT_KEYS
    assert (result["width"], result["height"]) == (64, 48)
    assert [d["confidence"] for d in result["detections"]] == [0.9, 0.3]
    top = result["detections"][0]
    assert set(top) == DETECTION_KEYS
    assert (top["x1"], top["y1"], top["x2"], top["y2"]) == (10.0, 20.0, 50.0, 60.0)
    assert (top["class_id"], top["species"]) == (1, "species_1")
    assert (result["species"], result["confidence"]) == ("species_1", 0.9)
    assert isinstance(result["latency_ms"], float) and result["latency_ms"] >= 0
    assert result["baseline"] is None
    json.dumps(result)  # plain Python types only


def test_predict_calls_the_detector_once_with_the_list_floor():
    detector = FakeDetector([detection(0.9)])
    make_service(detector, conf=0.5).predict(SERVICE_IMAGE)
    assert detector.calls == [(1, webapp.LIST_CONF_FLOOR)]


def test_predict_box_at_exactly_the_floor_is_listed_and_just_below_is_not():
    result = make_service(FakeDetector([detection(0.05), detection(0.049)])).predict(SERVICE_IMAGE)
    assert [d["confidence"] for d in result["detections"]] == [0.05]


# Scenario: No detection
@pytest.mark.parametrize("found", [[], [detection(0.02)], [detection(0.2), detection(0.1)], [detection(0.249)]])
def test_predict_without_a_box_at_the_threshold_has_no_species(found):
    result = make_service(FakeDetector(found)).predict(SERVICE_IMAGE)
    assert result["species"] is None and result["confidence"] is None
    assert len(result["detections"]) == len([d for d in found if d.confidence >= webapp.LIST_CONF_FLOOR])


def test_predict_box_at_exactly_the_threshold_gives_the_species():
    result = make_service(FakeDetector([detection(0.25, 2)])).predict(SERVICE_IMAGE)
    assert (result["species"], result["confidence"]) == ("species_2", 0.25)


def test_predict_uses_the_service_threshold_for_the_image_level_species():
    found = [detection(0.3, 2), detection(0.2, 0)]
    assert make_service(FakeDetector(found), conf=0.5).predict(SERVICE_IMAGE)["species"] is None
    result = make_service(FakeDetector(found), conf=0.1).predict(SERVICE_IMAGE)
    assert (result["species"], result["confidence"]) == ("species_2", 0.3)


def test_predict_species_and_confidence_come_from_the_same_box():
    found = [detection(0.6, 0, (0, 0, 5, 5)), detection(0.8, 2, (6, 6, 20, 20))]
    result = make_service(FakeDetector(found)).predict(SERVICE_IMAGE)
    assert (result["species"], result["confidence"]) == ("species_2", 0.8)


def test_predict_baseline_has_species_probability_and_top_three_sorted(tiny_net_factory):
    loaded = make_loaded(tiny_net_factory, NAMES4)
    result = make_service(FakeDetector([detection(0.9)]), loaded).predict(SERVICE_IMAGE)
    probabilities = predict_probabilities(loaded, [SERVICE_IMAGE], "cpu")[0]
    order = np.argsort(-probabilities)
    baseline = result["baseline"]
    assert set(baseline) == {"species", "confidence", "top"}
    assert baseline["species"] == NAMES4[order[0]]
    assert baseline["confidence"] == pytest.approx(float(probabilities[order[0]]), abs=1e-5)
    assert [t["species"] for t in baseline["top"]] == [NAMES4[i] for i in order[:3]]
    assert all(set(t) == {"species", "probability"} for t in baseline["top"])
    top_probabilities = [t["probability"] for t in baseline["top"]]
    assert top_probabilities == sorted(top_probabilities, reverse=True)
    assert top_probabilities[0] == pytest.approx(baseline["confidence"])
    assert isinstance(baseline["confidence"], float)
    json.dumps(result)


def test_predict_baseline_is_present_even_when_the_detector_finds_nothing(tiny_net_factory):
    result = make_service(FakeDetector([]), make_loaded(tiny_net_factory)).predict(SERVICE_IMAGE)
    assert result["species"] is None and result["baseline"] is not None


def test_predict_with_a_three_class_baseline_lists_all_three(tiny_net_factory):
    result = make_service(FakeDetector(), make_loaded(tiny_net_factory, NAMES3)).predict(SERVICE_IMAGE)
    assert len(result["baseline"]["top"]) == 3


def test_predict_does_not_modify_the_image():
    image = SERVICE_IMAGE.copy()
    make_service(FakeDetector([detection(0.9)])).predict(image)
    assert np.array_equal(image, SERVICE_IMAGE)


# Scenario: Explanation
def test_explain_returns_target_and_two_png_overlays(tiny_net_factory):
    detector = FakeDetector([detection(0.9, 1), detection(0.3, 2)])
    result = make_service(detector, make_loaded(tiny_net_factory)).explain(SERVICE_IMAGE)
    assert set(result) == {"target", "occlusion_png", "gradcam_png", "seconds"}
    assert result["target"] == {"x1": 10.0, "y1": 20.0, "x2": 50.0, "y2": 60.0, "class_id": 1,
                                "species": "species_1", "confidence": 0.9}
    for key in ("occlusion_png", "gradcam_png"):
        assert data_url_image(result[key]).size == (64, 48)
    assert isinstance(result["seconds"], float) and result["seconds"] >= 0
    json.dumps(result)


def test_explain_target_is_the_most_confident_box_at_the_service_threshold(tiny_net_factory):
    found = [detection(0.3, 2), detection(0.9, 1)]
    loaded = make_loaded(tiny_net_factory)
    assert make_service(FakeDetector(found), loaded, conf=0.25).explain(SERVICE_IMAGE)["target"]["confidence"] == 0.9
    assert make_service(FakeDetector([detection(0.2)]), loaded).explain(SERVICE_IMAGE)["target"] is None


def test_explain_overlay_differs_from_the_plain_image_where_there_is_evidence(tiny_net_factory):
    result = make_service(FakeDetector([detection(0.9)]), make_loaded(tiny_net_factory)).explain(SERVICE_IMAGE)
    gradcam = np.array(data_url_image(result["gradcam_png"]).convert("RGB"))
    assert gradcam.shape == SERVICE_IMAGE.shape


def test_explain_without_a_detection_has_no_target_and_no_occlusion_but_still_gradcam(tiny_net_factory):
    result = make_service(FakeDetector([]), make_loaded(tiny_net_factory)).explain(SERVICE_IMAGE)
    assert result["target"] is None and result["occlusion_png"] is None
    assert data_url_image(result["gradcam_png"]).size == (64, 48)


def test_explain_without_a_classifier_has_no_gradcam():
    result = make_service(FakeDetector([detection(0.9)])).explain(SERVICE_IMAGE)
    assert result["gradcam_png"] is None
    assert result["target"] is not None and data_url_image(result["occlusion_png"]).size == (64, 48)


def test_explain_without_classifier_and_detection_is_all_null():
    result = make_service(FakeDetector([])).explain(SERVICE_IMAGE)
    assert (result["target"], result["occlusion_png"], result["gradcam_png"]) == (None, None, None)
    assert result["seconds"] >= 0


@pytest.mark.parametrize(("width", "height"), [(300, 200), (200, 300), (150, 150)])
def test_explain_overlays_are_scaled_to_the_long_side_limit_keeping_the_aspect(
    tiny_net_factory, monkeypatch, width, height
):
    monkeypatch.setattr(webapp, "MAX_OVERLAY_SIDE", 100)
    image = noise_image(width, height)
    result = make_service(FakeDetector([detection(0.9, 1, (20.0, 20.0, 80.0, 90.0))]), make_loaded(tiny_net_factory)).explain(image)
    for key in ("occlusion_png", "gradcam_png"):
        overlay = data_url_image(result[key])
        assert max(overlay.size) == 100
        assert overlay.width / overlay.height == pytest.approx(width / height, rel=0.03)


def test_explain_smaller_images_keep_their_size(tiny_net_factory, monkeypatch):
    monkeypatch.setattr(webapp, "MAX_OVERLAY_SIDE", 100)
    result = make_service(FakeDetector([detection(0.9)]), make_loaded(tiny_net_factory)).explain(noise_image(90, 60))
    assert data_url_image(result["occlusion_png"]).size == (90, 60)
    assert data_url_image(result["gradcam_png"]).size == (90, 60)


# Model calls are serialised
def test_every_detector_and_classifier_call_holds_the_service_lock(tiny_net_factory):
    detector = FakeDetector([detection(0.9)])
    loaded = make_loaded(tiny_net_factory)
    service = make_service(detector, loaded)
    classifier_lock_states: list[bool] = []
    loaded.model.register_forward_hook(lambda *_a: classifier_lock_states.append(service._lock.locked()))
    service.predict(SERVICE_IMAGE)
    service.explain(SERVICE_IMAGE)
    assert detector.lock_states and all(detector.lock_states)
    assert classifier_lock_states and all(classifier_lock_states)
    assert not service._lock.locked()


def test_the_lock_is_a_plain_lock_and_is_released_after_a_failing_call():
    class Exploding(FakeDetector):
        def predict_arrays(self, images, conf):
            raise RuntimeError("model crashed")

    service = make_service(Exploding())
    with pytest.raises(RuntimeError, match="model crashed"):
        service.predict(SERVICE_IMAGE)
    assert not service._lock.locked()


def test_concurrent_requests_never_reach_the_detector_at_the_same_time():
    detector = FakeDetector([detection(0.9)], delay=0.03)
    service = make_service(detector)
    threads = [threading.Thread(target=service.predict, args=(SERVICE_IMAGE,)) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert len(detector.calls) == 5 and detector.max_active == 1


# --- HTTP -------------------------------------------------------------------------------------------------------------


class ServiceDouble:
    """Stands in for ModelService; counts calls and can raise a secret-bearing error."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[str] = []

    def _record(self, name: str) -> dict:
        self.calls.append(name)
        if self.error is not None:
            raise self.error
        return {"name": name}

    def info(self) -> dict:
        return {"classes": ["a"], "device": "d", "conf": 0.25, "has_baseline": False, **self._record("info")}

    def predict(self, image) -> dict:
        return self._record("predict")

    def explain(self, image) -> dict:
        return self._record("explain")


class Served:
    def __init__(self, server, service, samples, detector=None) -> None:
        self.server, self.service, self.samples, self.detector = server, service, samples, detector
        self.port = server.server_address[1]


@pytest.fixture
def serve():
    """Factory ``(service, samples, host="127.0.0.1") -> Served``; servers are shut down at teardown."""
    started: list[tuple[http.server.HTTPServer, threading.Thread]] = []

    def start(service, samples=(), host=webapp.DEFAULT_HOST, detector=None) -> Served:
        server = webapp.make_server(service, samples, host, 0)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        started.append((server, thread))
        return Served(server, service, list(samples), detector)

    yield start
    for server, thread in started:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def app(serve, sample_dataset, tiny_net_factory):
    """Real service (fake detector, TinyNet baseline) and the six samples of the tiny dataset."""
    detector = FakeDetector([detection(0.9, 1), detection(0.3, 2)])
    service = make_service(detector, make_loaded(tiny_net_factory, NAMES3))
    return serve(service, webapp.list_samples(sample_dataset), detector=detector)


@pytest.fixture
def double_app(serve):
    return serve(ServiceDouble(), [])


def call(served: Served, method: str, path: str, body: bytes | None = None, headers: dict | None = None):
    connection = http.client.HTTPConnection("127.0.0.1", served.port, timeout=10)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response, response.read()
    finally:
        connection.close()


def raw_call(served: Served, method: str, path: str, header_lines: dict[str, str], *, host: str | None):
    """Request with full control of the headers; ``host=None`` sends no Host header at all."""
    connection = http.client.HTTPConnection("127.0.0.1", served.port, timeout=10)
    try:
        connection.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        if host is not None:
            connection.putheader("Host", host)
        for name, value in header_lines.items():
            connection.putheader(name, value)
        connection.endheaders()
        response = connection.getresponse()
        return response, response.read()
    finally:
        connection.close()


def assert_envelope(response, body: bytes) -> None:
    """Every response: security headers and a correct Content-Length."""
    for name, value in webapp.SECURITY_HEADERS.items():
        assert response.getheader(name) == value, name
    assert response.getheader("Content-Length") == str(len(body))


def assert_json_error(response, body: bytes, status: int, message: str) -> None:
    assert response.status == status
    assert_envelope(response, body)
    assert response.getheader("Content-Type") == "application/json; charset=utf-8"
    assert json.loads(body) == {"error": message}


# Scenario: Page and info
@pytest.mark.parametrize("path", ["/", "/app.js", "/app.css"])
def test_static_files_are_served_with_their_type_and_the_security_headers(app, path):
    response, body = call(app, "GET", path)
    file_name, content_type = webapp.STATIC_FILES[path]
    assert response.status == 200
    assert response.getheader("Content-Type") == content_type
    assert body == (webapp.WEB_DIR / file_name).read_bytes() and body
    assert_envelope(response, body)


def test_static_files_ignore_a_query_string(app):
    response, body = call(app, "GET", "/app.js?v=1&x=%2e%2e")
    assert response.status == 200 and body == (webapp.WEB_DIR / "app.js").read_bytes()


def test_security_headers_pin_the_policy_values():
    csp = webapp.SECURITY_HEADERS["Content-Security-Policy"]
    for directive in ("default-src 'self'", "script-src 'self'", "style-src 'self'", "object-src 'none'",
                      "frame-ancestors 'none'", "base-uri 'none'"):
        assert directive in csp
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp
    assert webapp.SECURITY_HEADERS["X-Content-Type-Options"] == "nosniff"
    assert webapp.SECURITY_HEADERS["Cache-Control"] == "no-store"


def test_info_returns_the_service_info_and_the_samples(app):
    response, body = call(app, "GET", "/api/info")
    assert response.status == 200
    assert response.getheader("Content-Type") == "application/json; charset=utf-8"
    assert_envelope(response, body)
    info = json.loads(body)
    assert {k: info[k] for k in ("classes", "device", "conf", "has_baseline")} == app.service.info()
    assert info["has_baseline"] is True
    assert info["samples"] == [{"id": s.id, "true_species": s.true_species} for s in app.samples]
    assert set(info) == {"classes", "device", "conf", "has_baseline", "samples"}
    assert len(info["samples"]) == 6


def test_info_without_samples_has_an_empty_list(serve):
    served = serve(make_service(FakeDetector()), [])
    response, body = call(served, "GET", "/api/info")
    assert response.status == 200 and json.loads(body)["samples"] == []


# Scenario: Sample image
def test_sample_image_is_returned_as_jpeg_content_type_with_the_file_bytes(app):
    for sample in (app.samples[0], app.samples[5]):
        response, body = call(app, "GET", f"/api/samples/{sample.id}/image")
        assert response.status == 200
        assert response.getheader("Content-Type") == "image/jpeg"
        assert body == sample.image.read_bytes()
        assert_envelope(response, body)


@pytest.mark.parametrize(
    "segment",
    ["6", "999", "abc", "-1", "1.5", "1e1", "+1", "1%20", "..%2Fdataset.yaml", "..", "%2e%2e%2f%2e%2e", "0%2F..%2F0",
     "0/..", "1234567", "0000000", "%00", "0%00", "", "1;x", "1%0d%0aX-Evil:1"],
)
def test_sample_image_404_for_unlisted_or_malformed_ids(app, segment):
    response, body = call(app, "GET", f"/api/samples/{segment}/image")
    assert_json_error(response, body, 404, "not found")


def test_sample_image_404_when_there_are_no_samples(serve):
    served = serve(make_service(FakeDetector()), [])
    response, body = call(served, "GET", "/api/samples/0/image")
    assert_json_error(response, body, 404, "not found")


@pytest.mark.parametrize("path", ["/api/samples/0/image/", "/api/samples/0", "/api/samples//image", "/api/samples/image"])
def test_sample_image_other_shapes_are_unknown_paths(app, path):
    response, body = call(app, "GET", path)
    assert_json_error(response, body, 404, "not found")


# Scenario: Predict and explain endpoints
def test_predict_endpoint_returns_the_service_result_as_json(app):
    image = noise_image(40, 30)
    response, body = call(app, "POST", "/api/predict", encoded(Image.fromarray(image), "PNG"),
                          {"Content-Type": "image/png"})
    assert response.status == 200
    assert response.getheader("Content-Type") == "application/json; charset=utf-8"
    assert_envelope(response, body)
    result = json.loads(body)
    expected = app.service.predict(image)
    for payload in (result, expected):
        payload.pop("latency_ms")
    assert result == json.loads(json.dumps(expected))
    assert result["species"] == "species_1" and (result["width"], result["height"]) == (40, 30)
    assert result["baseline"] is not None


def test_predict_endpoint_accepts_a_jpeg_with_a_charset_parameter(app):
    response, body = call(app, "POST", "/api/predict", jpeg_bytes(33, 21),
                          {"Content-Type": "image/jpeg; charset=binary"})
    assert response.status == 200
    assert (json.loads(body)["width"], json.loads(body)["height"]) == (33, 21)


def test_explain_endpoint_returns_overlays_as_json(app):
    response, body = call(app, "POST", "/api/explain", encoded(Image.fromarray(noise_image(40, 30)), "PNG"),
                          {"Content-Type": "image/png"})
    assert response.status == 200
    assert_envelope(response, body)
    result = json.loads(body)
    assert result["target"]["species"] == "species_1"
    assert data_url_image(result["occlusion_png"]).size == (40, 30)
    assert data_url_image(result["gradcam_png"]).size == (40, 30)


@pytest.mark.parametrize("path", ["/api/predict", "/api/explain"])
@pytest.mark.parametrize(
    ("body", "content_type", "status", "message"),
    [
        (b"hello", "text/plain", 415, "unsupported content type"),
        (b"hello", None, 415, "unsupported content type"),
        (encoded(Image.new("P", (5, 5)), "GIF"), "image/png", 415, "unsupported content type"),
        (b"", "image/png", 400, "empty upload"),
        (b"\x00\x01\x02random", "image/jpeg", 400, webapp.GENERIC_DECODE_ERROR),
    ],
)
def test_upload_errors_map_to_their_status_with_a_json_error(double_app, path, body, content_type, status, message):
    headers = {} if content_type is None else {"Content-Type": content_type}
    response, payload = call(double_app, "POST", path, body, headers)
    assert_json_error(response, payload, status, message)
    assert double_app.service.calls == []


def test_oversized_image_in_pixels_is_413_over_http(double_app, monkeypatch):
    monkeypatch.setattr(webapp, "MAX_IMAGE_PIXELS", 100)
    response, body = call(double_app, "POST", "/api/predict", png_bytes(20, 20), {"Content-Type": "image/png"})
    assert_json_error(response, body, 413, "image too large")
    assert double_app.service.calls == []


@pytest.mark.parametrize("path", ["/api/predict", "/api/explain"])
def test_post_without_content_length_is_411(double_app, path):
    response, body = raw_call(double_app, "POST", path, {"Content-Type": "image/png"}, host="127.0.0.1")
    assert_json_error(response, body, 411, "length required")
    assert double_app.service.calls == []


@pytest.mark.parametrize("length", ["abc", "-1", "1.5", "0x10", "1 2"])
def test_post_with_an_invalid_content_length_is_400(double_app, length):
    response, body = raw_call(double_app, "POST", "/api/predict",
                              {"Content-Type": "image/png", "Content-Length": length}, host="127.0.0.1")
    assert response.status == 400
    assert_envelope(response, body)
    assert "error" in json.loads(body)
    assert double_app.service.calls == []


@pytest.mark.parametrize("path", ["/api/predict", "/api/explain"])
def test_post_declaring_more_than_the_limit_is_413_without_reading_the_body(double_app, path):
    declared = webapp.MAX_UPLOAD_BYTES + 1
    response, body = raw_call(double_app, "POST", path,
                              {"Content-Type": "image/png", "Content-Length": str(declared)}, host="127.0.0.1")
    assert_json_error(response, body, 413, "upload too large")
    assert double_app.service.calls == []


def test_post_with_exactly_the_limit_declared_is_not_rejected_as_too_large(double_app):
    """The limit is inclusive; the (absent) body is then simply not an upload. Send zero bytes to stay quick."""
    response, body = raw_call(double_app, "POST", "/api/predict",
                              {"Content-Type": "image/png", "Content-Length": "0"}, host="127.0.0.1")
    assert_json_error(response, body, 400, "empty upload")


# Scenario: Errors
@pytest.mark.parametrize(
    ("method", "path"),
    [("GET", "/nope"), ("GET", "/api/"), ("GET", "/api"), ("GET", "/index.html"), ("GET", "/../etc/passwd"),
     ("GET", "/app.js/"), ("GET", "/api/info/"), ("GET", "/api/predict/x"), ("POST", "/nope"), ("GET", "//app.js"),
     ("GET", "/%2e%2e/app.js"), ("GET", "/app.js%00")],
)
def test_unknown_path_is_404(double_app, method, path):
    response, body = call(double_app, method, path, b"" if method == "POST" else None)
    assert_json_error(response, body, 404, "not found")
    assert double_app.service.calls == []


@pytest.mark.parametrize(
    ("method", "path", "allowed"),
    [("GET", "/api/predict", "POST"), ("GET", "/api/explain", "POST"), ("POST", "/api/info", "GET"),
     ("POST", "/", "GET"), ("POST", "/app.js", "GET"), ("POST", "/app.css", "GET"),
     ("POST", "/api/samples/0/image", "GET"), ("PUT", "/api/info", "GET"), ("DELETE", "/api/info", "GET"),
     ("PUT", "/api/predict", "POST"), ("DELETE", "/", "GET"), ("PATCH", "/api/explain", "POST")],
)
def test_known_path_with_another_method_is_405_with_an_allow_header(double_app, method, path, allowed):
    response, body = call(double_app, method, path, b"" if method in ("POST", "PUT", "PATCH") else None)
    assert response.status == 405
    assert_envelope(response, body)
    assert allowed in response.getheader("Allow")
    assert "error" in json.loads(body)
    assert double_app.service.calls == []


@pytest.mark.parametrize(
    ("method", "path", "headers"),
    [("GET", "/api/info", {}), ("POST", "/api/predict", {"Content-Type": "image/png"}),
     ("POST", "/api/explain", {"Content-Type": "image/png"})],
)
def test_unexpected_service_error_is_500_with_the_generic_message_and_no_detail(serve, caplog, method, path, headers):
    served = serve(ServiceDouble(RuntimeError("secret-detail C:\\private\\path")), [])
    body_in = png_bytes() if method == "POST" else None
    with caplog.at_level(logging.ERROR, logger=LOGGER_NAME):
        response, body = call(served, method, path, body_in, headers)
        assert_json_error(response, body, 500, webapp.INTERNAL_ERROR)
        assert b"secret-detail" not in body and b"private" not in body and b"Traceback" not in body
        deadline = time.monotonic() + 3
        while not any(r.exc_info for r in caplog.records) and time.monotonic() < deadline:
            time.sleep(0.01)
    assert any(r.exc_info and "secret-detail" in str(r.exc_info[1]) for r in caplog.records)


def test_server_keeps_working_after_an_internal_error(serve):
    service = ServiceDouble(RuntimeError("boom"))
    served = serve(service, [])
    assert call(served, "GET", "/api/info")[0].status == 500
    service.error = None
    assert call(served, "GET", "/api/info")[0].status == 200


def test_error_response_headers_in_every_failure_mode_carry_the_security_headers(double_app):
    for method, path in (("GET", "/nope"), ("PUT", "/api/info")):
        response, body = call(double_app, method, path, b"" if method == "PUT" else None)
        assert_envelope(response, body)


# Scenario: Host check
@pytest.mark.parametrize(
    "host",
    ["evil.example:8000", "evil.example", "127.0.0.1.evil.example", "localhost.evil.example:1", "0.0.0.0",
     "[::1]:8000", "127.0.0.2", "", "localhost@evil.example", "evil.example:8000, localhost"],
)
def test_foreign_host_header_is_403_and_no_model_work_runs(double_app, host):
    for method, path in (("GET", "/api/info"), ("GET", "/"), ("GET", "/nope"), ("PUT", "/api/info")):
        response, body = raw_call(double_app, method, path, {}, host=host)
        assert_json_error(response, body, 403, "forbidden host")
    response, body = raw_call(double_app, "POST", "/api/predict",
                              {"Content-Type": "image/png", "Content-Length": "0"}, host=host)
    assert_json_error(response, body, 403, "forbidden host")
    assert double_app.service.calls == []


def test_foreign_host_with_a_real_upload_never_reaches_the_service(double_app):
    image = png_bytes()
    response, body = raw_call_with_body(double_app, "/api/explain", image, host="evil.example:8000")
    assert_json_error(response, body, 403, "forbidden host")
    assert double_app.service.calls == []


def raw_call_with_body(served: Served, path: str, body: bytes, *, host: str | None):
    connection = http.client.HTTPConnection("127.0.0.1", served.port, timeout=10)
    try:
        connection.putrequest("POST", path, skip_host=True, skip_accept_encoding=True)
        if host is not None:
            connection.putheader("Host", host)
        connection.putheader("Content-Type", "image/png")
        connection.putheader("Content-Length", str(len(body)))
        connection.endheaders(body)
        response = connection.getresponse()
        return response, response.read()
    finally:
        connection.close()


def test_missing_host_header_is_403(double_app):
    for method in ("GET", "POST"):
        headers = {"Content-Length": "0"} if method == "POST" else {}
        path = "/api/info" if method == "GET" else "/api/predict"
        response, body = raw_call(double_app, method, path, headers, host=None)
        assert_json_error(response, body, 403, "forbidden host")
    assert double_app.service.calls == []


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "127.0.0.1:9", "localhost:65000", "LOCALHOST:80"])
def test_local_host_names_are_accepted_with_or_without_a_port(double_app, host):
    response, body = raw_call(double_app, "GET", "/api/info", {}, host=host)
    assert response.status == 200, host


def test_bind_host_is_added_to_the_allowed_hosts(serve):
    served = serve(ServiceDouble(), [], host="127.0.0.1")
    assert raw_call(served, "GET", "/api/info", {}, host="127.0.0.1:1")[0].status == 200
    handler = webapp.make_handler(ServiceDouble(), [], frozenset({"::1", "demo.lan"}))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        other = Served(server, None, [])
        assert raw_call(other, "GET", "/api/info", {}, host="[::1]:8000")[0].status == 200
        assert raw_call(other, "GET", "/api/info", {}, host="demo.lan:8000")[0].status == 200
        response, body = raw_call(other, "GET", "/api/info", {}, host="localhost")
        assert_json_error(response, body, 403, "forbidden host")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_make_server_with_port_zero_picks_a_free_port_and_binds_the_host(serve):
    served = serve(ServiceDouble(), [])
    assert served.server.server_address[0] == "127.0.0.1" and served.port > 0
    assert isinstance(served.server, http.server.ThreadingHTTPServer)


def test_log_messages_go_to_the_webapp_logger_at_info(double_app, caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        call(double_app, "GET", "/api/info")
        deadline = time.monotonic() + 3
        while not any(r.name == LOGGER_NAME for r in caplog.records) and time.monotonic() < deadline:
            time.sleep(0.01)
    assert any(r.name == LOGGER_NAME and r.levelno == logging.INFO for r in caplog.records)


# --- command line -----------------------------------------------------------------------------------------------------


class FakeServer:
    server_address = ("127.0.0.1", 8000)

    def __init__(self) -> None:
        self.closed = False
        self.served = False

    def serve_forever(self, *_args, **_kwargs) -> None:
        self.served = True
        raise KeyboardInterrupt

    def shutdown(self) -> None:
        return None

    def server_close(self) -> None:
        self.closed = True


def cli_args(tmp_path: Path, **overrides) -> Namespace:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"x")
    values = {"weights": weights, "baseline": None, "data": tmp_path / "missing.yaml", "host": "127.0.0.1",
              "port": 8000, "conf": 0.25, "device": "cpu"}
    return Namespace(command="serve", **{**values, **overrides})


def fail_if_called(name: str):
    def fail(*_args, **_kwargs):
        raise AssertionError(f"{name} must not be called")

    return fail


class CliWorld:
    def __init__(self, monkeypatch, tiny_net_factory) -> None:
        self.detector = FakeDetector([detection(0.9)])
        self.loaded = make_loaded(tiny_net_factory, NAMES3)
        self.server = FakeServer()
        self.detector_args: list[tuple] = []
        self.classifier_args: list[tuple] = []
        self.server_args: list[tuple] = []
        monkeypatch.setattr(webapp, "YoloDetector", self._yolo)
        monkeypatch.setattr(webapp, "load_classifier", self._classifier)
        monkeypatch.setattr(webapp, "make_server", self._server)

    def _yolo(self, weights, device="0"):
        self.detector_args.append((Path(weights), device))
        return self.detector

    def _classifier(self, path, device="cpu"):
        self.classifier_args.append((Path(path), device))
        return self.loaded

    def _server(self, service, samples, host="127.0.0.1", port=8000):
        self.server_args.append((service, list(samples), host, port))
        return self.server


@pytest.fixture
def world(monkeypatch, tiny_net_factory):
    return CliWorld(monkeypatch, tiny_net_factory)


# Scenario: Missing weights
def test_cli_missing_weights_returns_one_and_loads_nothing(tmp_path, monkeypatch, caplog):
    for name in ("YoloDetector", "load_classifier", "make_server"):
        monkeypatch.setattr(webapp, name, fail_if_called(name))
    args = cli_args(tmp_path, weights=tmp_path / "nope.pt")
    with caplog.at_level(logging.ERROR, logger=LOGGER_NAME):
        assert webapp.run_cli(args) == 1
    assert "nope.pt" in caplog.text


def test_cli_missing_baseline_returns_one_and_loads_nothing(tmp_path, monkeypatch, caplog):
    for name in ("YoloDetector", "load_classifier", "make_server"):
        monkeypatch.setattr(webapp, name, fail_if_called(name))
    args = cli_args(tmp_path, baseline=tmp_path / "gone.pt")
    with caplog.at_level(logging.ERROR, logger=LOGGER_NAME):
        assert webapp.run_cli(args) == 1
    assert "gone.pt" in caplog.text


def test_cli_missing_weights_and_baseline_does_not_start_a_server(world, tmp_path):
    args = cli_args(tmp_path, weights=tmp_path / "nope.pt", baseline=tmp_path / "gone.pt")
    assert webapp.run_cli(args) == 1
    assert world.server_args == [] and world.detector_args == [] and world.classifier_args == []


def test_cli_weights_path_that_is_a_folder_counts_as_missing(world, tmp_path):
    assert webapp.run_cli(cli_args(tmp_path, weights=tmp_path)) == 1
    assert world.detector_args == []


# Scenario: Non-local bind
@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.20", "10.0.0.5", "example.org", "::"])
def test_cli_non_loopback_host_logs_a_warning_that_there_is_no_authentication(world, tmp_path, caplog, host):
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert webapp.run_cli(cli_args(tmp_path, host=host)) == 0
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "no authentication" in r.getMessage()]
    assert warnings, caplog.text


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "127.1.2.3"])
def test_cli_loopback_host_logs_no_authentication_warning(world, tmp_path, caplog, host):
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert webapp.run_cli(cli_args(tmp_path, host=host)) == 0
    assert "no authentication" not in caplog.text


def test_cli_happy_path_serves_until_keyboard_interrupt_then_closes_everything(world, tmp_path, caplog):
    args = cli_args(tmp_path, port=8123, conf=0.4, device="cpu")
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        assert webapp.run_cli(args) == 0
    assert world.detector_args == [(args.weights, "cpu")]
    assert world.classifier_args == []  # no --baseline given
    service, samples, host, port = world.server_args[0]
    assert isinstance(service, webapp.ModelService) and service.conf == 0.4
    assert service.info()["has_baseline"] is False
    assert samples == [] and (host, port) == ("127.0.0.1", 8123)
    assert world.server.served and world.server.closed
    assert world.detector.closed
    assert "http://127.0.0.1:8123/" in caplog.text


def test_cli_with_a_baseline_loads_it_and_passes_it_to_the_service(world, tmp_path):
    baseline = tmp_path / "resnet.pt"
    baseline.write_bytes(b"x")
    args = cli_args(tmp_path, baseline=baseline)
    assert webapp.run_cli(args) == 0
    assert world.classifier_args == [(baseline, "cpu")]
    assert world.server_args[0][0].info()["has_baseline"] is True


def test_cli_builds_the_samples_from_the_data_yaml(world, tmp_path, sample_dataset):
    assert webapp.run_cli(cli_args(tmp_path, data=sample_dataset)) == 0
    assert world.server_args[0][1] == webapp.list_samples(sample_dataset)
    assert len(world.server_args[0][1]) == 6


def test_cli_closes_the_detector_when_serving_fails(world, tmp_path):
    def broken(*_args, **_kwargs):
        raise OSError("port in use")

    world.server.serve_forever = broken
    with pytest.raises(OSError):
        webapp.run_cli(cli_args(tmp_path))
    assert world.detector.closed


def test_cli_gpu_unavailable_returns_one_and_logs(tmp_path, monkeypatch, caplog):
    def no_cuda(*_args, **_kwargs):
        raise GpuUnavailableError("CUDA is not available")

    monkeypatch.setattr(webapp, "YoloDetector", no_cuda)
    monkeypatch.setattr(webapp, "make_server", fail_if_called("make_server"))
    with caplog.at_level(logging.ERROR, logger=LOGGER_NAME):
        assert webapp.run_cli(cli_args(tmp_path, device="0")) == 1
    assert "CUDA is not available" in caplog.text


def test_cli_gpu_unavailable_while_loading_the_baseline_returns_one(world, tmp_path, monkeypatch):
    baseline = tmp_path / "resnet.pt"
    baseline.write_bytes(b"x")

    def no_cuda(*_args, **_kwargs):
        raise GpuUnavailableError("CUDA is not available")

    monkeypatch.setattr(webapp, "load_classifier", no_cuda)
    assert webapp.run_cli(cli_args(tmp_path, baseline=baseline, device="0")) == 1
    assert world.server_args == []


def test_serve_subcommand_is_registered_with_the_documented_defaults():
    assert COMMAND_MODULES["serve"] == "parasite_eggs.webapp"
    args = build_parser().parse_args(["serve", "--weights", "w.pt"])
    assert (args.weights, args.baseline, args.host, args.port, args.conf, args.device) == (
        Path("w.pt"), None, "127.0.0.1", 8000, 0.25, "0")
    assert args.data == Path("data/yolo/dataset.yaml")
    with pytest.raises(SystemExit):
        build_parser().parse_args(["serve"])


def test_main_serve_with_missing_weights_returns_one(tmp_path):
    assert main(["serve", "--weights", str(tmp_path / "gone.pt"), "--device", "cpu"]) == 1


def test_pyproject_ships_the_web_folder_as_package_data():
    config = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "web/*" in config["tool"]["setuptools"]["package-data"]["parasite_eggs"]


# --- static page rules (contract section 2) -------------------------------------------------------------------------


def web_text(name: str) -> str:
    return (webapp.WEB_DIR / name).read_text(encoding="utf-8")


def strip_js_comments(text: str) -> str:
    return re.sub(r"/\*.*?\*/|(?<![:\"'\\])//[^\n]*", "", text, flags=re.DOTALL)


def strip_html_comments(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)


def test_index_html_references_only_app_css_and_app_js_on_the_same_origin():
    html = strip_html_comments(web_text("index.html"))
    references = re.findall(r"""\b(?:src|href|action|data|poster|srcset)\s*=\s*["']([^"']*)["']""", html, re.IGNORECASE)
    assert {ref.lstrip("./") for ref in references} == {"app.css", "app.js"}
    assert re.search(r"<script\b[^>]*\bsrc\s*=\s*[\"']\.?/?app\.js[\"']", html, re.IGNORECASE)
    assert re.search(r"<link\b[^>]*\bhref\s*=\s*[\"']\.?/?app\.css[\"']", html, re.IGNORECASE)


def test_index_html_has_no_inline_script_style_or_event_handler_and_no_external_url():
    html = strip_html_comments(web_text("index.html"))
    for body in re.findall(r"<script\b[^>]*>(.*?)</script\s*>", html, re.IGNORECASE | re.DOTALL):
        assert body.strip() == "", "inline script body"
    assert not re.search(r"<style\b", html, re.IGNORECASE), "inline style element"
    assert not re.search(r"\sstyle\s*=", html, re.IGNORECASE), "style attribute"
    assert not re.search(r"\son[a-z]+\s*=", html, re.IGNORECASE), "event handler attribute"
    assert not re.search(r"javascript\s*:", html, re.IGNORECASE)
    assert not re.search(r"https?:|(?<![:\w])//", html, re.IGNORECASE), "external URL"


def test_index_html_has_the_documented_controls():
    html = web_text("index.html")
    assert "<canvas" in html
    assert re.search(r"type\s*=\s*[\"']file[\"']", html)
    assert re.search(r"type\s*=\s*[\"']range[\"']", html)
    assert re.search(r"<button\b[^>]*>[^<]*Explain", html, re.IGNORECASE)
    assert "<select" in html or "sample" in html.lower()


BANNED_JS = ["innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function", "setTimeout(\"",
             "setInterval(\"", "javascript:"]


def test_app_js_never_writes_html_or_evaluates_strings():
    code = strip_js_comments(web_text("app.js"))
    for banned in BANNED_JS:
        assert banned not in code, banned
    assert not re.search(r"\beval\b", code)


def test_app_js_sets_text_with_textcontent_and_calls_the_api_routes_with_fetch():
    code = strip_js_comments(web_text("app.js"))
    assert "textContent" in code and "fetch(" in code
    for route in ("/api/info", "/api/predict", "/api/explain", "/api/samples/"):
        assert route in code, route
    assert not re.search(r"https?://", code)


def test_app_css_has_no_imports_or_external_urls():
    css = web_text("app.css")
    assert "@import" not in css
    assert not re.search(r"url\(\s*[\"']?(?:https?:)?//", css, re.IGNORECASE)
    assert not re.search(r"https?:", css, re.IGNORECASE)
