"""Tests for parasite_eggs.classifier and the shared helpers it needs (spec: baseline-classifier, contract 0 and 1).

Notes recorded here:
- Modules are imported inside tests so a missing module fails each test on its own.
- Nothing trains for real except the CLI end-to-end test, which fine-tunes a ``weights=None`` resnet18 for one
  epoch on 32 px synthetic images on the CPU. All other training tests inject ``TinyNet`` and list loaders.
- Assumption (contract step 4 says "the epoch number" and step 6 "1-based"): ``set_epoch`` is called once per epoch
  with consecutive integers; the tests do not fix whether the first value is 0 or 1.
- Security: embedded code is an ``os.mkdir`` of a marker directory in ``__reduce__``; a control test proves the
  payload really runs under plain ``pickle`` so "marker absent" is meaningful.
- No existing test refers to the old private helper names, so the renames break none of them.
"""

import csv
import hashlib
import importlib
import io
import json
import logging
import os
import pickle
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from parasite_eggs.__main__ import main

IMGSZ = 32
CHECKPOINT_KEYS = ("state_dict", "class_names", "imgsz", "arch", "epoch")
CLASSIFIER_REPORT_FILES = ("metrics.json", "per_class.csv", "confusion_matrix.csv", "confusion_matrix.png", "report.md")
RESULTS_COLUMNS = ["epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1", "seconds"]
RUN_CONFIG_EXTRA_KEYS = {"pretrained", "skipped_unlabelled_images", "dataset_yaml_sha256", "wall_clock_seconds"}
ENVIRONMENT_KEYS = {"python", "platform", "torch", "cuda", "ultralytics", "gpu_name", "gpu_vram_gb"}
DEFAULTS = {
    "arch": "resnet18", "weights": "IMAGENET1K_V1", "imgsz": 448, "epochs": 15, "batch": 32, "lr": 3e-4,
    "weight_decay": 1e-4, "seed": 42, "workers": 6, "device": "0", "amp": True,
    "data": "data/yolo/dataset.yaml", "project": "runs/classify", "name": "resnet18_baseline",
}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def classifier_module():
    return importlib.import_module("parasite_eggs.classifier")


def evaluation_module():
    return importlib.import_module("parasite_eggs.evaluation")


def training_module():
    return importlib.import_module("parasite_eggs.training")


def gpu_module():
    return importlib.import_module("parasite_eggs.gpu")


class CodeOnUnpickle:
    """Unpickling this object creates ``marker``; ``torch.load(weights_only=True)`` must refuse it first."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return (os.mkdir, (str(self.marker),))


class ConstantNet(torch.nn.Module):
    """Predicts the same logits for every image and records how it is called."""

    def __init__(self, logits: list[float]) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(logits, dtype=torch.float32))
        self.calls: list[dict] = []

    def forward(self, x):
        self.calls.append({"batch": x.shape[0], "training": self.training, "grad": torch.is_grad_enabled(),
                           "input": x.detach().clone()})
        return self.bias.unsqueeze(0).expand(x.shape[0], -1)


def loaded_constant(classifier, logits, class_names, imgsz=IMGSZ):
    return classifier.LoadedClassifier(
        model=ConstantNet(logits).eval(), class_names=list(class_names), imgsz=imgsz, arch="resnet18", epoch=1
    )


def make_config(data_yaml: Path, tmp_path: Path, **overrides):
    fields = {"weights": None, "imgsz": IMGSZ, "epochs": 2, "batch": 2, "workers": 0, "device": "cpu",
              "amp": False, "data": str(data_yaml), "project": str(tmp_path / "runs"), "name": "unit"}
    fields.update(overrides)
    return classifier_module().ClassifierConfig(**fields)


def write_label(path: Path, class_ids) -> Path:
    path.write_text("".join(f"{class_id} 0.5 0.5 0.2 0.2\n" for class_id in class_ids), encoding="utf-8")
    return path


def write_asymmetric_image(path: Path, height: int = 20, width: int = 30) -> Path:
    rng = np.random.default_rng(5)
    Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8)).save(path)
    return path


def real_resnet_checkpoint(classifier, path: Path, class_names, imgsz: int = IMGSZ, epoch: int = 4):
    torch.manual_seed(3)
    model = classifier.build_model(classifier.ClassifierConfig(weights=None, imgsz=imgsz), len(class_names))
    classifier.save_checkpoint(path, model, class_names, imgsz, "resnet18", epoch)
    return model


def valid_checkpoint_dict() -> dict:
    return {"state_dict": {"w": torch.zeros(1)}, "class_names": ["a", "b"], "imgsz": IMGSZ, "arch": "resnet18",
            "epoch": 1}


# --- renamed shared helpers ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("module", "name"),
    [("evaluation", name) for name in (
        "load_dataset", "require_same_classes", "split_images", "resolutions", "read_label_file",
        "write_per_class_csv", "write_confusion_csv", "write_confusion_png")]
    + [("training", name) for name in ("environment_report", "sha256_of", "write_json")]
    + [("gpu", "device_name")],
)
# Scenario: shared helpers are public (contract section 0)
def test_shared_helper_is_public(module, name):
    assert callable(getattr(importlib.import_module(f"parasite_eggs.{module}"), name))


def test_load_dataset_returns_root_and_class_names(make_tiny_dataset, tmp_path):
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3)
    root, names = evaluation_module().load_dataset(data_yaml)
    assert root == data_yaml.parent
    assert names == ["species_0", "species_1", "species_2"]


def test_require_same_classes_raises_class_mismatch_with_both_lists():
    with pytest.raises(evaluation_module().ClassMismatchError) as excinfo:
        evaluation_module().require_same_classes(["x_only"], ["y_only"])
    assert "x_only" in str(excinfo.value) and "y_only" in str(excinfo.value)


def test_split_images_resolutions_and_read_label_file(make_tiny_dataset, tmp_path):
    evaluation = evaluation_module()
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(2, 2, 3))
    root, _ = evaluation.load_dataset(data_yaml)
    images = evaluation.split_images(root, "test")
    assert [image.name for image in images] == ["test_00.png", "test_01.png", "test_02.png"]
    assert evaluation.resolutions(root, images) == {
        "test_00.png": "1280x960", "test_01.png": "1600x1200", "test_02.png": "1280x960"}
    assert evaluation.read_label_file(root / "labels" / "test" / "test_01.txt") == ((1, 0.5, 0.5, 0.5, 0.5),)
    assert evaluation.read_label_file(root / "labels" / "test" / "missing.txt") == ()


def test_split_images_rejects_a_path_separator_in_the_split(make_tiny_dataset, tmp_path):
    root = make_tiny_dataset(tmp_path).parent
    with pytest.raises(ValueError):
        evaluation_module().split_images(root, "../x")


def test_training_helpers_sha256_of_write_json_and_environment_report(tmp_path):
    training = training_module()
    sample = tmp_path / "f.bin"
    sample.write_bytes(b"abc")
    assert training.sha256_of(sample) == hashlib.sha256(b"abc").hexdigest()
    training.write_json(tmp_path / "x.json", {"k": 1})
    assert json.loads((tmp_path / "x.json").read_text()) == {"k": 1}
    report = training.environment_report(None)
    assert ENVIRONMENT_KEYS <= set(report)
    assert report["gpu_name"] is None


# --- configuration -------------------------------------------------------------------------------------------


def test_classifier_config_defaults_are_the_documented_ones():
    config = classifier_module().ClassifierConfig()
    assert asdict(config) == DEFAULTS


def test_classifier_config_is_frozen():
    config = classifier_module().ClassifierConfig()
    with pytest.raises(AttributeError):
        config.epochs = 3  # type: ignore[misc]


# Scenario: Shipped defaults
def test_shipped_config_file_equals_the_defaults_with_yaml_types():
    classifier = classifier_module()
    assert classifier.DEFAULT_CONFIG_PATH == PROJECT_ROOT / "configs" / "resnet18_baseline.yaml"
    config = classifier.load_config()
    assert config == classifier.ClassifierConfig()
    raw = yaml.safe_load(classifier.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    assert set(raw) == set(DEFAULTS)
    assert raw["device"] == "0"
    assert raw["weights"] == "IMAGENET1K_V1"
    assert type(raw["lr"]) is float and type(raw["epochs"]) is int and raw["amp"] is True


# Scenario: Unknown key
def test_load_config_with_an_unknown_key_names_it_and_lists_the_known_keys(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("lr0: 0.01\n", encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        classifier_module().load_config(path)
    assert "lr0" in str(excinfo.value)
    assert "weight_decay" in str(excinfo.value)


def test_load_config_unknown_override_keys_are_sorted_and_comma_separated():
    with pytest.raises(ValueError, match="aaa, zzz"):
        classifier_module().load_config(overrides={"zzz": 1, "aaa": 2})


# Scenario: Override from the command line
def test_load_config_overrides_replace_values_and_none_is_ignored():
    config = classifier_module().load_config(overrides={"epochs": 3, "name": None})
    assert config.epochs == 3
    assert config.name == "resnet18_baseline"


def test_load_config_null_weights_in_the_file_mean_random_init(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("weights: null\n", encoding="utf-8")
    assert classifier_module().load_config(path).weights is None


def test_load_config_with_an_unsupported_architecture_names_it(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("arch: vgg16\n", encoding="utf-8")
    with pytest.raises(ValueError, match="vgg16"):
        classifier_module().load_config(path)


def test_build_model_has_a_linear_head_for_the_classes():
    classifier = classifier_module()
    model = classifier.build_model(classifier.ClassifierConfig(weights=None), 5)
    assert isinstance(model.fc, torch.nn.Linear)
    assert (model.fc.in_features, model.fc.out_features) == (512, 5)
    assert model(torch.zeros(1, 3, IMGSZ, IMGSZ)).shape == (1, 5)


def test_build_model_with_an_unknown_weights_name_lists_the_valid_names_without_downloading():
    classifier = classifier_module()
    with pytest.raises(ValueError, match="IMAGENET1K_V1"):
        classifier.build_model(classifier.ClassifierConfig(weights="NOT_A_WEIGHT"), 3)


def test_build_model_with_an_unsupported_architecture_raises_value_error():
    classifier = classifier_module()
    with pytest.raises(ValueError, match="vgg16"):
        classifier.build_model(classifier.ClassifierConfig(arch="vgg16", weights=None), 3)


# --- labels and samples --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("class_ids", "expected"), [([3, 3, 7], 3), ([5, 2], 2), ([4], 4), ([1, 2, 2, 1, 9], 1)])
# Scenarios: Majority label of a multi-box image / Tie goes to the lowest class id
def test_image_label_is_the_majority_class_with_ties_to_the_lowest_id(tmp_path, class_ids, expected):
    assert classifier_module().image_label(write_label(tmp_path / "x.txt", class_ids)) == expected


# Scenario: Empty label file is a typed error
@pytest.mark.parametrize("content", [None, "", "\n\n"])
def test_image_label_of_an_empty_or_missing_file_raises_empty_label_error_naming_it(tmp_path, content):
    path = tmp_path / "x.txt"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(classifier_module().EmptyLabelError) as excinfo:
        classifier_module().image_label(path)
    assert "x.txt" in str(excinfo.value)


def test_empty_label_error_is_a_value_error():
    assert issubclass(classifier_module().EmptyLabelError, ValueError)


# Scenario: Unlabelled images are skipped and counted when training (sample list)
def test_build_samples_skips_unlabelled_images_with_one_warning_giving_the_count(
    make_tiny_dataset, add_empty_label, tmp_path, caplog
):
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(5, 2, 2))
    add_empty_label(data_yaml, "train")
    with caplog.at_level(logging.WARNING, logger="parasite_eggs.classifier"):
        result = classifier_module().build_samples(data_yaml, "train")
    assert len(result.samples) == 4
    assert result.skipped_unlabelled == 1
    assert [sample.image.name for sample in result.samples] == sorted(sample.image.name for sample in result.samples)
    assert "train_00.png" not in {sample.image.name for sample in result.samples}
    assert {sample.image.name: sample.label for sample in result.samples}["train_04.png"] == 1
    warnings = [r for r in caplog.records if r.name == "parasite_eggs.classifier" and r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "1" in warnings[0].getMessage()


def test_build_samples_without_unlabelled_images_counts_zero_and_logs_no_warning(make_tiny_dataset, tmp_path, caplog):
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(4, 2, 2))
    with caplog.at_level(logging.WARNING, logger="parasite_eggs.classifier"):
        result = classifier_module().build_samples(data_yaml, "val")
    assert (len(result.samples), result.skipped_unlabelled) == (2, 0)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


# --- preprocessing -------------------------------------------------------------------------------------------


# Scenario: Letterbox keeps the aspect ratio and pads grey (geometry)
@pytest.mark.parametrize(
    ("height", "width", "size", "expected"),
    [
        (50, 100, 64, (0.64, 64, 32, 0, 16)),
        (100, 50, 64, (0.64, 32, 64, 16, 0)),
        (64, 64, 64, (1.0, 64, 64, 0, 0)),
        (1, 1000, 64, (0.064, 64, 1, 0, 31)),
        (31, 31, 64, (64 / 31, 64, 64, 0, 0)),
    ],
)
def test_letterbox_geometry_table(height, width, size, expected):
    geometry = classifier_module().letterbox_geometry(height, width, size)
    scale, new_width, new_height, pad_x, pad_y = expected
    assert geometry.scale == pytest.approx(scale)
    assert (geometry.new_width, geometry.new_height, geometry.pad_x, geometry.pad_y) == (
        new_width, new_height, pad_x, pad_y)


# Scenario: Letterbox keeps the aspect ratio and pads grey
def test_letterbox_100x50_to_64_is_square_centred_vertically_with_grey_padding():
    classifier = classifier_module()
    image = np.full((50, 100, 3), 200, dtype=np.uint8)
    result = classifier.letterbox(image, 64)
    assert result.shape == (64, 64, 3) and result.dtype == np.uint8
    assert (result[:16] == classifier.PAD_COLOR).all()
    assert (result[48:] == classifier.PAD_COLOR).all()
    assert (result[16:48] == 200).all()


@pytest.mark.parametrize(
    "bad",
    [np.zeros((10, 10, 3), dtype=np.float32), np.zeros((10, 10), dtype=np.uint8),
     np.zeros((10, 10, 4), dtype=np.uint8), np.zeros((2, 10, 10, 3), dtype=np.uint8)],
)
def test_letterbox_rejects_anything_but_hxwx3_uint8(bad):
    with pytest.raises(ValueError):
        classifier_module().letterbox(bad, 64)


def test_to_tensor_scales_and_normalises_with_the_imagenet_statistics():
    classifier = classifier_module()
    pixels = np.random.default_rng(1).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    tensor = classifier.to_tensor(pixels)
    mean, std = np.array(classifier.IMAGENET_MEAN), np.array(classifier.IMAGENET_STD)
    expected = ((pixels / 255.0 - mean) / std).transpose(2, 0, 1)
    assert tensor.dtype == torch.float32 and tuple(tensor.shape) == (3, 8, 8)
    assert np.allclose(tensor.numpy(), expected, atol=1e-5)


def test_preprocess_is_letterbox_then_to_tensor():
    classifier = classifier_module()
    image = np.random.default_rng(2).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    assert torch.equal(classifier.preprocess(image, 16), classifier.to_tensor(classifier.letterbox(image, 16)))


@pytest.mark.parametrize("mode", ["L", "RGBA", "P", "RGB"])
def test_read_rgb_returns_hxwx3_uint8_for_any_pillow_mode(tmp_path, mode):
    path = tmp_path / "x.png"
    Image.new(mode, (7, 5)).save(path)
    pixels = classifier_module().read_rgb(path)
    assert pixels.shape == (5, 7, 3) and pixels.dtype == np.uint8


def draws_of(seed: int) -> tuple[bool, bool]:
    rng = np.random.default_rng(seed)
    return bool(rng.random() < 0.5), bool(rng.random() < 0.5)


def test_augment_flips_draws_horizontal_first_then_vertical_and_returns_a_copy():
    classifier = classifier_module()
    image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    seen = set()
    for seed in range(16):
        horizontal, vertical = draws_of(seed)
        seen.add((horizontal, vertical))
        expected = image
        if horizontal:
            expected = np.flip(expected, axis=1)
        if vertical:
            expected = np.flip(expected, axis=0)
        result = classifier.augment_flips(image, np.random.default_rng(seed))
        assert np.array_equal(result, expected), seed
        assert not np.shares_memory(result, image)
    assert len(seen) == 4


# Scenario: Flips are reproducible and absent without augmentation
def test_dataset_with_augmentation_reads_the_same_index_identically_and_follows_the_seeded_flips(tmp_path):
    classifier = classifier_module()
    path = write_asymmetric_image(tmp_path / "a.png")
    dataset = classifier.EggImageDataset([classifier.ClassifierSample(path, 2)], 16, augment=True, seed=42)
    dataset.set_epoch(3)
    (first, label), (second, _) = dataset[0], dataset[0]
    assert label == 2 and torch.equal(first, second)
    horizontal, vertical = (bool(v < 0.5) for v in np.random.default_rng([42, 3, 0]).random(2))
    pixels = classifier.read_rgb(path)
    expected = np.flip(pixels, axis=1) if horizontal else pixels
    expected = np.flip(expected, axis=0) if vertical else expected
    assert torch.equal(first, classifier.preprocess(np.ascontiguousarray(expected), 16))


def test_dataset_flips_depend_on_the_epoch(tmp_path):
    classifier = classifier_module()
    path = write_asymmetric_image(tmp_path / "a.png")
    dataset = classifier.EggImageDataset([classifier.ClassifierSample(path, 0)], 16, augment=True, seed=42)
    tensors = []
    for epoch in range(8):
        dataset.set_epoch(epoch)
        tensors.append(dataset[0][0])
    assert any(not torch.equal(tensors[0], other) for other in tensors[1:])


def test_dataset_without_augmentation_always_returns_the_unflipped_letterboxed_image(tmp_path):
    classifier = classifier_module()
    path = write_asymmetric_image(tmp_path / "a.png")
    dataset = classifier.EggImageDataset([classifier.ClassifierSample(path, 1)], 16, augment=False, seed=42)
    expected = classifier.preprocess(classifier.read_rgb(path), 16)
    for epoch in range(6):
        dataset.set_epoch(epoch)
        tensor, label = dataset[0]
        assert torch.equal(tensor, expected) and label == 1
    assert len(dataset) == 1


# --- checkpoints ---------------------------------------------------------------------------------------------


# Scenario: Round trip
def test_checkpoint_round_trip_keeps_fields_and_gives_the_same_output(tmp_path):
    classifier = classifier_module()
    names = ["species_0", "species_1", "species_2"]
    path = tmp_path / "deep" / "dir" / "best.pt"
    model = real_resnet_checkpoint(classifier, path, names)
    loaded = classifier.load_classifier(path, "cpu")
    x = torch.randn(2, 3, IMGSZ, IMGSZ)
    with torch.no_grad():
        assert torch.allclose(model.eval()(x), loaded.model(x), atol=1e-6)
    assert (loaded.class_names, loaded.imgsz, loaded.arch, loaded.epoch) == (names, IMGSZ, "resnet18", 4)
    assert loaded.model.training is False
    checkpoint = classifier.load_checkpoint(path)
    assert (checkpoint.class_names, checkpoint.imgsz, checkpoint.arch, checkpoint.epoch) == (names, IMGSZ, "resnet18", 4)


def test_saved_checkpoint_is_a_plain_dict_with_exactly_the_documented_keys_on_the_cpu(tmp_path):
    classifier = classifier_module()
    path = tmp_path / "best.pt"
    real_resnet_checkpoint(classifier, path, ["a", "b"])
    raw = torch.load(path, map_location="cpu", weights_only=True)
    assert type(raw) is dict and set(raw) == set(CHECKPOINT_KEYS)
    assert all(tensor.device.type == "cpu" for tensor in raw["state_dict"].values())


# Scenario: A checkpoint with an arbitrary object is refused
def test_control_the_payload_really_runs_under_plain_pickle(tmp_path):
    marker = tmp_path / "ran"
    pickle.loads(pickle.dumps(CodeOnUnpickle(marker)))
    assert marker.is_dir()


@pytest.mark.parametrize("placement", ["whole_file", "inside_valid_dict"])
@pytest.mark.parametrize("entry", ["load_checkpoint", "load_classifier"])
def test_checkpoint_with_embedded_code_is_refused_and_the_code_does_not_run(tmp_path, placement, entry):
    marker = tmp_path / "ran"
    payload = CodeOnUnpickle(marker)
    content = payload if placement == "whole_file" else {**valid_checkpoint_dict(), "extra": payload}
    path = tmp_path / "evil.pt"
    torch.save(content, path)
    with pytest.raises(classifier_module().CheckpointError) as excinfo:
        getattr(classifier_module(), entry)(path)
    assert "evil.pt" in str(excinfo.value)
    assert not marker.exists()


# Scenario: Missing field or unknown architecture
@pytest.mark.parametrize("missing", CHECKPOINT_KEYS)
def test_checkpoint_with_a_missing_field_names_the_field(tmp_path, missing):
    content = valid_checkpoint_dict()
    del content[missing]
    path = tmp_path / "c.pt"
    torch.save(content, path)
    with pytest.raises(classifier_module().CheckpointError) as excinfo:
        classifier_module().load_checkpoint(path)
    assert missing in str(excinfo.value)


def test_checkpoint_with_an_unknown_architecture_names_it(tmp_path):
    path = tmp_path / "c.pt"
    torch.save({**valid_checkpoint_dict(), "arch": "vgg16"}, path)
    with pytest.raises(classifier_module().CheckpointError, match="vgg16"):
        classifier_module().load_checkpoint(path)


@pytest.mark.parametrize("content", [[1, 2, 3], torch.zeros(3), "text", 7])
def test_checkpoint_that_is_not_a_dict_is_rejected(tmp_path, content):
    path = tmp_path / "c.pt"
    torch.save(content, path)
    with pytest.raises(classifier_module().CheckpointError):
        classifier_module().load_checkpoint(path)


def test_truncated_checkpoint_is_rejected(tmp_path):
    buffer = io.BytesIO()
    torch.save(valid_checkpoint_dict(), buffer)
    path = tmp_path / "cut.pt"
    path.write_bytes(buffer.getvalue()[: len(buffer.getvalue()) // 2])
    with pytest.raises(classifier_module().CheckpointError):
        classifier_module().load_checkpoint(path)


def test_garbage_bytes_are_rejected(tmp_path):
    path = tmp_path / "junk.pt"
    path.write_bytes(b"\x00not a checkpoint\xff" * 10)
    with pytest.raises(classifier_module().CheckpointError):
        classifier_module().load_checkpoint(path)


def test_a_state_dict_that_does_not_fit_the_architecture_is_a_checkpoint_error(tmp_path):
    path = tmp_path / "wrong_shape.pt"
    torch.save(valid_checkpoint_dict(), path)
    with pytest.raises(classifier_module().CheckpointError):
        classifier_module().load_classifier(path)


# Scenario: Missing weights file
def test_missing_checkpoint_file_raises_file_not_found_naming_the_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.pt"):
        classifier_module().load_checkpoint(tmp_path / "nope.pt")


@pytest.mark.parametrize(("text", "expected"), [("cpu", "cpu"), ("0", "cuda:0"), ("1", "cuda:1")])
def test_resolve_device_accepts_cpu_and_cuda_indices(text, expected):
    assert classifier_module().resolve_device(text) == torch.device(expected)


@pytest.mark.parametrize("text", ["gpu", "cuda", "-1", "", "0; rm", "cpu "])
def test_resolve_device_rejects_anything_else(text):
    with pytest.raises(ValueError):
        classifier_module().resolve_device(text)


# --- run folders and training --------------------------------------------------------------------------------


def test_next_run_dir_uses_the_name_then_the_first_free_suffix_without_creating_it(tmp_path):
    classifier = classifier_module()
    assert classifier.next_run_dir(tmp_path, "run") == tmp_path / "run"
    assert not (tmp_path / "run").exists()
    (tmp_path / "run").mkdir()
    assert classifier.next_run_dir(tmp_path, "run") == tmp_path / "run2"
    (tmp_path / "run2").mkdir()
    assert classifier.next_run_dir(tmp_path, "run") == tmp_path / "run3"


@pytest.fixture
def no_cuda_check(monkeypatch):
    """CPU runs must never ask for CUDA."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("require_cuda must not be called for device cpu")

    monkeypatch.setattr(classifier_module(), "require_cuda", refuse)


@pytest.fixture
def tiny_run(make_tiny_dataset, tiny_net_factory, tiny_loader_factory, tmp_path, no_cuda_check):
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    config = make_config(data_yaml, tmp_path)
    run_dir = classifier_module().train_baseline(
        config, model_factory=tiny_net_factory, loader_factory=tiny_loader_factory)
    return run_dir, config, data_yaml


def read_results(run_dir: Path) -> list[dict[str, str]]:
    with (run_dir / "results.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# Scenario: A tiny CPU run writes every artefact
def test_tiny_cpu_run_writes_every_artefact(tiny_run, tmp_path):
    run_dir, config, data_yaml = tiny_run
    assert run_dir == (tmp_path / "runs" / "unit").resolve()
    for relative in ("weights/best.pt", "weights/last.pt", "results.csv", "run_config.json", "environment.json",
                     "dataset.yaml"):
        assert (run_dir / relative).is_file(), relative
    assert (run_dir / "dataset.yaml").read_bytes() == data_yaml.read_bytes()
    assert ENVIRONMENT_KEYS <= set(json.loads((run_dir / "environment.json").read_text()))


# Scenario: Run folder contents
def test_results_csv_has_the_documented_columns_one_row_per_epoch_and_unrounded_floats(tiny_run):
    run_dir, _, _ = tiny_run
    header = (run_dir / "results.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == RESULTS_COLUMNS
    rows = read_results(run_dir)
    assert [row["epoch"] for row in rows] == ["1", "2"]
    for row in rows:
        assert all(float(row[column]) >= 0 for column in RESULTS_COLUMNS[1:])
        assert float(row["val_accuracy"]) <= 1.0


def test_run_config_records_the_configuration_and_the_extra_fields(tiny_run):
    run_dir, config, data_yaml = tiny_run
    recorded = json.loads((run_dir / "run_config.json").read_text())
    assert {**asdict(config)}.items() <= recorded.items()
    assert RUN_CONFIG_EXTRA_KEYS <= set(recorded)
    assert recorded["pretrained"] is False
    assert recorded["skipped_unlabelled_images"] == 0
    assert recorded["dataset_yaml_sha256"] == hashlib.sha256(data_yaml.read_bytes()).hexdigest()
    assert isinstance(recorded["wall_clock_seconds"], int | float)
    assert recorded["wall_clock_seconds"] == round(recorded["wall_clock_seconds"], 1)


def test_pretrained_is_recorded_true_when_weights_are_named(make_tiny_dataset, tiny_net_factory, tiny_loader_factory,
                                                            tmp_path, no_cuda_check):
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    config = make_config(data_yaml, tmp_path, weights="IMAGENET1K_V1", epochs=1)
    run_dir = classifier_module().train_baseline(
        config, model_factory=tiny_net_factory, loader_factory=tiny_loader_factory)
    assert json.loads((run_dir / "run_config.json").read_text())["pretrained"] is True


def test_last_checkpoint_is_the_final_epoch_and_loads_with_the_dataset_class_names(tiny_run):
    run_dir, config, _ = tiny_run
    last = classifier_module().load_checkpoint(run_dir / "weights" / "last.pt")
    assert last.epoch == 2
    assert last.class_names == ["species_0", "species_1", "species_2"]
    assert (last.imgsz, last.arch) == (config.imgsz, "resnet18")


# Scenario: Best checkpoint follows validation accuracy
def test_best_checkpoint_epoch_is_the_highest_accuracy_with_the_lowest_loss_among_ties(
    make_tiny_dataset, tiny_net_factory, tiny_loader_factory, tmp_path, no_cuda_check
):
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    config = make_config(data_yaml, tmp_path, epochs=5, lr=0.05)
    run_dir = classifier_module().train_baseline(
        config, model_factory=tiny_net_factory, loader_factory=tiny_loader_factory)
    best_epoch, best_key = None, None
    for row in read_results(run_dir):
        key = (float(row["val_accuracy"]), -float(row["val_loss"]))
        if best_key is None or key > best_key:
            best_epoch, best_key = int(row["epoch"]), key
    assert classifier_module().load_checkpoint(run_dir / "weights" / "best.pt").epoch == best_epoch


def test_validation_loss_is_the_sample_weighted_mean_and_metrics_use_the_shared_implementation(
    make_tiny_dataset, tmp_path, no_cuda_check
):
    classifier = classifier_module()
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    logits = torch.tensor([2.0, 0.0, 0.0])
    labels_per_batch = [[0], [1, 1, 1]]
    val_batches = [(torch.zeros(len(batch), 3, IMGSZ, IMGSZ), torch.tensor(batch)) for batch in labels_per_batch]

    def model_factory(_config, _n_classes):
        return ConstantNet(logits.tolist())

    def loader_factory(_config, split):
        return val_batches if split == "val" else [(torch.zeros(2, 3, IMGSZ, IMGSZ), torch.tensor([0, 1]))]

    config = make_config(data_yaml, tmp_path, epochs=1, lr=0.0, weight_decay=0.0)
    run_dir = classifier.train_baseline(config, model_factory=model_factory, loader_factory=loader_factory)
    (row,) = read_results(run_dir)
    per_label = torch.nn.functional.cross_entropy(logits.expand(2, -1), torch.tensor([0, 1]), reduction="none")
    expected_loss = float((per_label[0] * 1 + per_label[1] * 3) / 4)
    assert float(row["val_loss"]) == pytest.approx(expected_loss, abs=1e-6)
    metrics = importlib.import_module("parasite_eggs.detections").image_level_metrics(
        [0, 1, 1, 1], [0, 0, 0, 0], ["species_0", "species_1", "species_2"])
    assert float(row["val_accuracy"]) == pytest.approx(metrics.accuracy, abs=1e-6)
    assert float(row["val_macro_f1"]) == pytest.approx(metrics.macro_f1, abs=1e-6)


def test_training_seeds_python_numpy_and_torch_before_building_the_model(
    make_tiny_dataset, tiny_net_factory, tiny_loader_factory, tmp_path, no_cuda_check
):
    import random

    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    drawn = {}

    def model_factory(config, n_classes):
        drawn["values"] = (random.random(), float(np.random.random()), float(torch.rand(1)))
        return tiny_net_factory(config, n_classes)

    classifier_module().train_baseline(
        make_config(data_yaml, tmp_path, epochs=1, seed=123), model_factory=model_factory,
        loader_factory=tiny_loader_factory)
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    assert drawn["values"] == (random.random(), float(np.random.random()), float(torch.rand(1)))


def test_train_loader_dataset_set_epoch_is_called_once_per_epoch_with_consecutive_numbers(
    make_tiny_dataset, tiny_net_factory, tiny_loader_factory, tmp_path, no_cuda_check
):
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    epochs_seen: list[int] = []

    class Recorder:
        def set_epoch(self, epoch: int) -> None:
            epochs_seen.append(epoch)

    class BatchList(list):
        dataset = Recorder()

    def loader_factory(config, split):
        batches = tiny_loader_factory(config, split)
        return BatchList(batches) if split == "train" else batches

    classifier_module().train_baseline(
        make_config(data_yaml, tmp_path, epochs=3), model_factory=tiny_net_factory, loader_factory=loader_factory)
    assert len(epochs_seen) == 3
    assert epochs_seen == list(range(epochs_seen[0], epochs_seen[0] + 3))


# Scenario: Run folder is never overwritten
def test_second_run_with_the_same_name_writes_to_name2_and_leaves_the_first_unchanged(
    make_tiny_dataset, tiny_net_factory, tiny_loader_factory, tmp_path, no_cuda_check
):
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    config = make_config(data_yaml, tmp_path, epochs=1)
    classifier = classifier_module()
    first = classifier.train_baseline(config, model_factory=tiny_net_factory, loader_factory=tiny_loader_factory)
    snapshot = {p.relative_to(first): p.read_bytes() for p in first.rglob("*") if p.is_file()}
    second = classifier.train_baseline(config, model_factory=tiny_net_factory, loader_factory=tiny_loader_factory)
    assert first.name == "unit" and second.name == "unit2" and second.parent == first.parent
    assert {p.relative_to(first): p.read_bytes() for p in first.rglob("*") if p.is_file()} == snapshot


# Scenario: CUDA missing
def test_training_on_a_cuda_device_without_cuda_raises_before_any_epoch(
    make_tiny_dataset, tiny_net_factory, tmp_path, monkeypatch
):
    requested: list[int] = []
    loader_calls: list[str] = []

    def no_cuda(index=0):
        requested.append(index)
        raise gpu_module().GpuUnavailableError("CUDA is not available")

    def loader_factory(config, split):
        loader_calls.append(split)
        return []

    monkeypatch.setattr(classifier_module(), "require_cuda", no_cuda)
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    with pytest.raises(gpu_module().GpuUnavailableError):
        classifier_module().train_baseline(
            make_config(data_yaml, tmp_path, device="0"), model_factory=tiny_net_factory,
            loader_factory=loader_factory)
    assert requested == [0]
    assert loader_calls == []
    assert not (tmp_path / "runs" / "unit" / "results.csv").exists()


# Scenario: Missing dataset
def test_training_with_a_missing_dataset_names_the_path_and_prepare_before_anything_else(tmp_path, no_cuda_check):
    calls: list[str] = []

    def model_factory(config, n_classes):
        calls.append("model")
        raise AssertionError("must not be reached")

    missing = tmp_path / "nowhere" / "dataset.yaml"
    with pytest.raises(FileNotFoundError) as excinfo:
        classifier_module().train_baseline(make_config(missing, tmp_path), model_factory=model_factory)
    assert "dataset.yaml" in str(excinfo.value)
    assert "prepare" in str(excinfo.value)
    assert calls == []


# Scenario: Unlabelled images are skipped and counted when training (run_config)
def test_default_loader_run_records_the_skipped_unlabelled_images(
    make_tiny_dataset, add_empty_label, tiny_net_factory, tmp_path, no_cuda_check
):
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(5, 2, 2))
    add_empty_label(data_yaml, "train")
    config = make_config(data_yaml, tmp_path, epochs=1)
    run_dir = classifier_module().train_baseline(config, model_factory=tiny_net_factory)
    assert json.loads((run_dir / "run_config.json").read_text())["skipped_unlabelled_images"] == 1
    assert (run_dir / "weights" / "best.pt").is_file()


def test_make_loader_yields_normalised_float_batches_and_int64_labels(make_tiny_dataset, tmp_path):
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(5, 2, 2))
    config = make_config(data_yaml, tmp_path, batch=2)
    images, labels = next(iter(classifier_module().make_loader(config, "val")))
    assert tuple(images.shape) == (2, 3, IMGSZ, IMGSZ) and images.dtype == torch.float32
    assert labels.dtype == torch.int64


# --- evaluation ----------------------------------------------------------------------------------------------


NAMES3 = ["species_0", "species_1", "species_2"]


@pytest.fixture
def eval_setup(make_tiny_dataset, tmp_path):
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 7))
    classifier = classifier_module()
    return classifier, data_yaml, loaded_constant(classifier, [0.0, 5.0, 0.0], NAMES3)


def test_predict_probabilities_returns_softmax_rows_in_batches_in_eval_mode_without_grad():
    classifier = classifier_module()
    loaded = loaded_constant(classifier, [0.0, 5.0, 0.0], NAMES3)
    images = [np.full((20, 30, 3), value, dtype=np.uint8) for value in (10, 80, 160, 220, 250)]
    loaded.model.train()
    probabilities = classifier.predict_probabilities(loaded, images, "cpu", batch=2)
    expected = torch.softmax(torch.tensor([0.0, 5.0, 0.0]), dim=0).numpy()
    assert probabilities.dtype == np.float32 and probabilities.shape == (5, 3)
    assert np.allclose(probabilities, expected, atol=1e-6)
    calls = loaded.model.calls
    assert [call["batch"] for call in calls] == [2, 2, 1]
    assert all(call["training"] is False and call["grad"] is False for call in calls)
    assert torch.equal(calls[0]["input"][1], classifier.preprocess(images[1], IMGSZ))


def test_predict_probabilities_of_no_images_has_shape_zero_by_classes():
    classifier = classifier_module()
    result = classifier.predict_probabilities(loaded_constant(classifier, [0.0, 1.0, 2.0], NAMES3), [])
    assert result.shape == (0, 3)


def test_predict_paths_reads_the_files_and_matches_predict_probabilities(make_tiny_dataset, tmp_path):
    classifier = classifier_module()
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    paths = sorted((data_yaml.parent / "images" / "test").glob("*.png"))
    loaded = loaded_constant(classifier, [1.0, 2.0, 3.0], NAMES3)
    from_paths = classifier.predict_paths(loaded, paths, "cpu", batch=2)
    from_arrays = classifier.predict_probabilities(loaded, [classifier.read_rgb(p) for p in paths], "cpu", batch=2)
    assert np.array_equal(from_paths, from_arrays)


def test_measure_inference_ms_times_warmup_plus_batch_one_passes(make_tiny_dataset, tmp_path):
    classifier = classifier_module()
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    paths = sorted((data_yaml.parent / "images" / "test").glob("*.png"))
    loaded = loaded_constant(classifier, [1.0, 2.0, 3.0], NAMES3)
    milliseconds = classifier.measure_inference_ms(loaded, paths, "cpu")
    assert isinstance(milliseconds, float) and milliseconds > 0
    batches = [call["batch"] for call in loaded.model.calls]
    assert batches == [1] * (classifier.SPEED_WARMUP_PASSES + 3)


def test_measure_inference_ms_times_at_most_the_speed_image_count(tmp_path):
    classifier = classifier_module()
    paths = [write_asymmetric_image(tmp_path / f"i{n:03d}.png", 8, 8) for n in range(classifier.SPEED_IMAGES + 5)]
    loaded = loaded_constant(classifier, [1.0, 2.0, 3.0], NAMES3)
    classifier.measure_inference_ms(loaded, paths, "cpu")
    assert len(loaded.model.calls) == classifier.SPEED_WARMUP_PASSES + classifier.SPEED_IMAGES


# Scenario: Same schema as the detector / Detector-only values are null
def test_evaluate_classifier_metrics_have_the_detector_schema_with_null_detection_values(eval_setup, tmp_path):
    classifier, data_yaml, loaded = eval_setup
    metrics = classifier.evaluate_classifier(loaded, data_yaml, tmp_path / "out", weights_label="runs/x/best.pt")
    assert set(metrics) == set(evaluation_module().METRICS_KEYS)
    assert (metrics["detector"], metrics["weights"], metrics["split"], metrics["n_images"]) == (
        "resnet18", "runs/x/best.pt", "test", 7)
    for key in ("conf_threshold", "map50", "map50_95", "precision", "recall"):
        assert metrics[key] is None, key
    assert metrics["no_detection_rate"] == 0.0
    assert metrics["device"] == "cpu"
    assert set(metrics["speed_ms"]) == {"inference"} and metrics["speed_ms"]["inference"] > 0
    assert json.loads((tmp_path / "out" / "metrics.json").read_text()) == json.loads(json.dumps(metrics))


# Scenario: Metrics match the shared implementation
def test_evaluate_classifier_scores_equal_image_level_metrics_on_the_same_truth_and_predictions(eval_setup, tmp_path):
    classifier, data_yaml, loaded = eval_setup
    metrics = classifier.evaluate_classifier(loaded, data_yaml, tmp_path / "out", weights_label="w")
    truth = [index % 3 for index in range(7)]
    expected = importlib.import_module("parasite_eggs.detections").image_level_metrics(truth, [1] * 7, NAMES3)
    assert metrics["accuracy"] == pytest.approx(expected.accuracy)
    assert metrics["macro_f1"] == pytest.approx(expected.macro_f1)
    for name in NAMES3:
        row = metrics["per_class"][name]
        assert row["image_precision"] == pytest.approx(expected.per_class[name]["precision"])
        assert row["image_recall"] == pytest.approx(expected.per_class[name]["recall"])
        assert row["image_f1"] == pytest.approx(expected.per_class[name]["f1"])
        assert row["support"] == expected.per_class[name]["support"]
        for key in ("precision", "recall", "map50", "map50_95"):
            assert row[key] is None


def test_evaluate_classifier_per_group_lists_accuracy_per_source_resolution_sorted(eval_setup, tmp_path):
    classifier, data_yaml, loaded = eval_setup
    metrics = classifier.evaluate_classifier(loaded, data_yaml, tmp_path / "out", weights_label="w")
    assert metrics["per_group"] == [
        {"resolution": "1280x960", "n_images": 4, "accuracy": pytest.approx(1 / 4), "map50": None},
        {"resolution": "1600x1200", "n_images": 3, "accuracy": pytest.approx(1 / 3), "map50": None},
    ]


def test_evaluate_classifier_excludes_unlabelled_images_from_metrics_but_not_from_n_images(
    make_tiny_dataset, add_empty_label, tmp_path
):
    classifier = classifier_module()
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 7))
    add_empty_label(data_yaml, "test")
    loaded = loaded_constant(classifier, [0.0, 5.0, 0.0], NAMES3)
    metrics = classifier.evaluate_classifier(loaded, data_yaml, tmp_path / "out", weights_label="w")
    assert metrics["n_images"] == 7
    assert sum(row["support"] for row in metrics["per_class"].values()) == 6


# Scenario: Report files
def test_evaluate_classifier_writes_the_five_files_with_detector_layout(eval_setup, tmp_path):
    classifier, data_yaml, loaded = eval_setup
    out = tmp_path / "out"
    classifier.evaluate_classifier(loaded, data_yaml, out, weights_label="runs/x/best.pt")
    assert all((out / name).is_file() for name in CLASSIFIER_REPORT_FILES)
    with Image.open(out / "confusion_matrix.png") as image:
        image.verify()
    with (out / "per_class.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == list(evaluation_module().PER_CLASS_COLUMNS)
    assert [row["species"] for row in rows] == [*NAMES3, "all"]
    assert all(rows[0][column] == "" for column in ("precision", "recall", "map50", "map50_95"))
    with (out / "confusion_matrix.csv").open(newline="", encoding="utf-8") as handle:
        matrix = list(csv.reader(handle))
    assert matrix[0][-1] == "no detection" and len(matrix) == 1 + 3


def test_evaluate_classifier_report_md_states_split_images_weights_and_device(eval_setup, tmp_path):
    classifier, data_yaml, loaded = eval_setup
    out = tmp_path / "out"
    classifier.evaluate_classifier(loaded, data_yaml, out, weights_label="runs/x/best.pt")
    text = (out / "report.md").read_text(encoding="utf-8")
    for expected in ("# Evaluation of resnet18", "- weights: runs/x/best.pt", "- split: test", "- images: 7",
                     "## Speed (ms per image) on cpu", "inference", "confusion_matrix.png"):
        assert expected in text, expected


# Scenario: Class mismatch
def test_evaluate_classifier_with_other_class_names_raises_class_mismatch_with_both_lists(eval_setup, tmp_path):
    classifier, data_yaml, _ = eval_setup
    loaded = loaded_constant(classifier, [0.0, 1.0, 2.0], ["other_x", "other_y", "other_z"])
    with pytest.raises(evaluation_module().ClassMismatchError) as excinfo:
        classifier.evaluate_classifier(loaded, data_yaml, tmp_path / "out", weights_label="w")
    assert "other_x" in str(excinfo.value) and "species_0" in str(excinfo.value)
    assert not (tmp_path / "out").exists()


# Scenario: Missing split folder
def test_evaluate_classifier_with_a_missing_split_folder_names_it(eval_setup, tmp_path):
    import shutil

    classifier, data_yaml, loaded = eval_setup
    shutil.rmtree(data_yaml.parent / "images" / "val")
    with pytest.raises(FileNotFoundError, match="val"):
        classifier.evaluate_classifier(loaded, data_yaml, tmp_path / "out", weights_label="w", split="val")


@pytest.mark.parametrize("split", ["../x", "a/b", "..\\x"])
def test_evaluate_classifier_rejects_a_split_with_a_path_separator(eval_setup, tmp_path, split):
    classifier, data_yaml, loaded = eval_setup
    with pytest.raises(ValueError):
        classifier.evaluate_classifier(loaded, data_yaml, tmp_path / "out", weights_label="w", split=split)


def test_default_baseline_eval_dir_is_the_detector_default():
    weights = Path("runs/classify/resnet18_baseline/weights/best.pt")
    assert classifier_module().default_baseline_eval_dir(weights) == evaluation_module().default_eval_dir(weights)


# --- command line ----------------------------------------------------------------------------------------------


def evaluate_args(weights: Path, data: Path, out: Path | None, split: str = "test", device: str = "cpu"):
    return Namespace(command="evaluate-baseline", weights=weights, data=data, out=out, split=split, device=device)


def test_evaluate_cli_success_writes_the_report_and_returns_zero(make_tiny_dataset, tmp_path):
    classifier = classifier_module()
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    weights = tmp_path / "w" / "best.pt"
    real_resnet_checkpoint(classifier, weights, NAMES3)
    out = tmp_path / "out"
    assert classifier.run_cli(evaluate_args(weights, data_yaml, out)) == 0
    assert all((out / name).is_file() for name in CLASSIFIER_REPORT_FILES)
    assert json.loads((out / "metrics.json").read_text())["weights"] == str(weights)


def test_evaluate_cli_without_out_uses_the_default_report_folder(make_tiny_dataset, tmp_path, monkeypatch):
    classifier = classifier_module()
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    weights = tmp_path / "runs" / "my_run" / "weights" / "best.pt"
    real_resnet_checkpoint(classifier, weights, NAMES3)
    monkeypatch.chdir(tmp_path)
    assert classifier.run_cli(evaluate_args(weights, data_yaml, None)) == 0
    assert (tmp_path / "reports" / "eval" / "my_run" / "metrics.json").is_file()


# Scenario: Missing weights
def test_evaluate_cli_with_missing_weights_returns_one_and_logs_the_file(make_tiny_dataset, tmp_path, caplog):
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    with caplog.at_level(logging.ERROR, logger="parasite_eggs.classifier"):
        code = classifier_module().run_cli(evaluate_args(Path("nope.pt"), data_yaml, tmp_path / "out"))
    assert code == 1
    assert "nope.pt" in caplog.text


def test_main_evaluate_baseline_with_missing_weights_returns_one_and_logs_the_file(
    make_tiny_dataset, tmp_path, caplog
):
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    with caplog.at_level(logging.ERROR, logger="parasite_eggs.classifier"):
        code = main(["evaluate-baseline", "--weights", "nope.pt", "--data", str(data_yaml), "--device", "cpu"])
    assert code == 1
    assert "nope.pt" in caplog.text


def test_evaluate_cli_with_a_malicious_checkpoint_returns_one_and_runs_no_code(make_tiny_dataset, tmp_path, caplog):
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    marker = tmp_path / "ran"
    weights = tmp_path / "evil.pt"
    torch.save(CodeOnUnpickle(marker), weights)
    with caplog.at_level(logging.ERROR, logger="parasite_eggs.classifier"):
        code = classifier_module().run_cli(evaluate_args(weights, data_yaml, tmp_path / "out"))
    assert code == 1
    assert "evil.pt" in caplog.text
    assert not marker.exists()


def test_evaluate_cli_with_a_class_mismatch_returns_one(make_tiny_dataset, tmp_path, caplog):
    classifier = classifier_module()
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    weights = tmp_path / "w.pt"
    real_resnet_checkpoint(classifier, weights, ["p", "q", "r"])
    with caplog.at_level(logging.ERROR, logger="parasite_eggs.classifier"):
        assert classifier.run_cli(evaluate_args(weights, data_yaml, tmp_path / "out")) == 1
    assert caplog.records


def test_evaluate_cli_without_cuda_returns_one(make_tiny_dataset, tmp_path, monkeypatch, caplog):
    def no_cuda(*_args, **_kwargs):
        raise gpu_module().GpuUnavailableError("CUDA is not available")

    # Patch both entry points so the outcome does not depend on whether this machine has CUDA.
    monkeypatch.setattr(classifier_module(), "require_cuda", no_cuda)
    monkeypatch.setattr(classifier_module(), "load_classifier", no_cuda)
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    with caplog.at_level(logging.ERROR, logger="parasite_eggs.classifier"):
        assert classifier_module().run_cli(evaluate_args(tmp_path / "w.pt", data_yaml, tmp_path / "out", device="0")) == 1
    assert "CUDA" in caplog.text


def write_config_file(path: Path, data_yaml: Path, tmp_path: Path) -> Path:
    path.write_text(
        yaml.safe_dump({"weights": None, "imgsz": IMGSZ, "epochs": 2, "batch": 2, "workers": 0, "device": "cpu",
                        "amp": False, "data": str(data_yaml), "project": str(tmp_path / "runs"), "name": "cfg"}),
        encoding="utf-8",
    )
    return path


def test_train_cli_with_a_missing_dataset_returns_one_naming_the_dataset(tmp_path, caplog):
    config = write_config_file(tmp_path / "c.yaml", tmp_path / "gone" / "dataset.yaml", tmp_path)
    args = Namespace(command="train-baseline", config=config, device="cpu", epochs=None, name=None)
    with caplog.at_level(logging.ERROR, logger="parasite_eggs.classifier"):
        assert classifier_module().run_cli(args) == 1
    assert "dataset.yaml" in caplog.text


def test_train_cli_without_cuda_returns_one(make_tiny_dataset, tmp_path, monkeypatch, caplog):
    def no_cuda(_index=0):
        raise gpu_module().GpuUnavailableError("CUDA is not available")

    monkeypatch.setattr(classifier_module(), "require_cuda", no_cuda)
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    config = write_config_file(tmp_path / "c.yaml", data_yaml, tmp_path)
    args = Namespace(command="train-baseline", config=config, device="0", epochs=None, name=None)
    with caplog.at_level(logging.ERROR, logger="parasite_eggs.classifier"):
        assert classifier_module().run_cli(args) == 1
    assert "CUDA" in caplog.text


def test_train_cli_lets_a_config_value_error_propagate(tmp_path):
    config = tmp_path / "c.yaml"
    config.write_text("lr0: 0.01\n", encoding="utf-8")
    args = Namespace(command="train-baseline", config=config, device=None, epochs=None, name=None)
    with pytest.raises(ValueError, match="lr0"):
        classifier_module().run_cli(args)


def test_main_train_baseline_end_to_end_on_the_cpu_applies_overrides_and_writes_the_run(
    make_tiny_dataset, tmp_path, no_cuda_check
):
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(4, 2, 2))
    config = write_config_file(tmp_path / "c.yaml", data_yaml, tmp_path)
    code = main(["train-baseline", "--config", str(config), "--device", "cpu", "--epochs", "1", "--name", "cli_run"])
    assert code == 0
    run_dir = tmp_path / "runs" / "cli_run"
    assert (run_dir / "weights" / "best.pt").is_file()
    recorded = json.loads((run_dir / "run_config.json").read_text())
    assert (recorded["epochs"], recorded["name"]) == (1, "cli_run")
    assert len(read_results(run_dir)) == 1


# Scenario: Subcommands are registered
@pytest.mark.parametrize("subcommand", ["train-baseline", "evaluate-baseline"])
def test_help_lists_the_baseline_subcommands(capsys, subcommand):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert subcommand in capsys.readouterr().out
