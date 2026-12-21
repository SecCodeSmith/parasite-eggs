"""Tests for ``YoloDetector.predict_arrays`` and ``gpu.device_name`` (spec: explainability, contract 0 and 3).

Ultralytics is replaced by a fake ``YOLO`` class; no weights are loaded. A missing method or function fails
each test on its own. ``gpu.device_name`` tests live here because ``tests/test_gpu.py`` is not ours to edit.
"""

import importlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

NAMES = {0: "alpha", 1: "beta", 2: "gamma"}
PREDICT_BATCH_SIZE = 16
LAPTOP_GPU_NAME = "NVIDIA GeForce RTX 4070 Laptop GPU"


def adapter_module():
    return importlib.import_module("parasite_eggs.yolo_adapter")


def gpu_module():
    return importlib.import_module("parasite_eggs.gpu")


class _Values:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return list(self._values)


class FakeYolo:
    """Records every ``predict`` call; answers with one box per image whose class is the image's first pixel."""

    instances: list["FakeYolo"] = []

    def __init__(self, weights: str) -> None:
        self.weights = weights
        self.names = dict(NAMES)
        self.calls: list[dict] = []
        FakeYolo.instances.append(self)

    def predict(self, images, conf, device, verbose):
        self.calls.append({"images": [np.array(image) for image in images], "conf": conf,
                           "device": device, "verbose": verbose})
        results = []
        for image in images:
            class_id = int(image[0, 0, 2]) % len(NAMES)  # BGR input: channel 2 is the RGB red channel
            height, width = image.shape[:2]
            results.append(SimpleNamespace(
                orig_shape=(height, width),
                boxes=SimpleNamespace(
                    xyxy=_Values([[1.0, 2.0, width + 50.0, height - 1.0]]),
                    cls=_Values([float(class_id)]),
                    conf=_Values([0.9]),
                ),
            ))
        return results


@pytest.fixture
def detector(monkeypatch, tmp_path):
    import ultralytics

    FakeYolo.instances = []
    monkeypatch.setattr(ultralytics, "YOLO", FakeYolo)
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"not real weights")
    with adapter_module().YoloDetector(weights, "cpu") as instance:
        yield instance


def rgb_image(red: int, height: int = 20, width: int = 30) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[..., 0], image[..., 1], image[..., 2] = red, 60, 120
    return image


# Scenario: Channel order
def test_predict_arrays_passes_bgr_to_the_model(detector):
    image = rgb_image(red=1)
    detector.predict_arrays([image], 0.3)
    received = FakeYolo.instances[0].calls[0]["images"][0]
    assert np.array_equal(received, image[..., ::-1])
    assert received[0, 0].tolist() == [120, 60, 1]


def test_predict_arrays_does_not_modify_the_input_images(detector):
    image = rgb_image(red=2)
    before = image.copy()
    detector.predict_arrays([image], 0.3)
    assert np.array_equal(image, before)


def test_predict_arrays_forwards_conf_device_and_silence(detector):
    detector.predict_arrays([rgb_image(0)], 0.123)
    call = FakeYolo.instances[0].calls[0]
    assert (call["conf"], call["device"], call["verbose"]) == (0.123, "cpu", False)


# Scenario: Order and empty input
def test_predict_arrays_returns_one_list_per_image_in_input_order(detector):
    images = [rgb_image(red=index % 3) for index in range(40)]
    result = detector.predict_arrays(images, 0.25)
    assert len(result) == 40
    assert [found[0].class_id for found in result] == [index % 3 for index in range(40)]


def test_predict_arrays_processes_the_input_in_chunks(detector):
    detector.predict_arrays([rgb_image(0) for _ in range(40)], 0.25)
    sizes = [len(call["images"]) for call in FakeYolo.instances[0].calls]
    assert sizes == [PREDICT_BATCH_SIZE, PREDICT_BATCH_SIZE, 40 - 2 * PREDICT_BATCH_SIZE]


def test_predict_arrays_on_an_empty_list_returns_empty_without_calling_the_model(detector):
    assert detector.predict_arrays([], 0.25) == []
    assert FakeYolo.instances[0].calls == []


def test_predict_arrays_returns_detections_in_the_arrays_pixel_coordinates_clamped(detector):
    module = adapter_module()
    (found,) = detector.predict_arrays([rgb_image(red=1, height=20, width=30)], 0.25)
    (detection,) = found
    assert detection == module.Detection(
        x1=1.0, y1=2.0, x2=30.0, y2=19.0, class_id=1, species="beta", confidence=0.9
    )


# --- device_name delegation ----------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu"])
def test_gpu_device_name_is_cpu_for_the_cpu_device(device):
    assert gpu_module().device_name(device) == "cpu"


def test_gpu_device_name_is_cpu_when_cuda_is_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert gpu_module().device_name("0") == "cpu"


def test_gpu_device_name_returns_the_cuda_device_name(monkeypatch):
    requested = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: requested.append(index) or LAPTOP_GPU_NAME)
    assert gpu_module().device_name("1") == LAPTOP_GPU_NAME
    assert requested == [1]


def test_detector_device_name_delegates_to_gpu_device_name(detector, monkeypatch):
    monkeypatch.setattr(gpu_module(), "device_name", lambda device: f"delegated:{device}")
    assert detector.device_name() == "delegated:cpu"
