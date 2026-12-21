"""Tests for parasite_eggs.xai (spec: explainability except predict_arrays, contract section 4).

Notes recorded here:
- Modules are imported inside tests so a missing module fails each test on its own.
- The detector is ``PixelDetector``: it "sees" the bright class-coloured square of the tiny dataset (pixels whose
  largest channel exceeds 100) and scores it by the share of that square still visible, so occlusion gives real
  maps. The class comes from the square's red channel; a test makes a "wrong species" image by repainting a
  square in another class colour, and a "no detection" image by painting background only.
- The classifier is the fixtures' ``TinyNet`` (``layer4`` + pooling + linear) wrapped in ``LoadedClassifier``.
- ``xai.run_cli`` is expected to build the detector through the module-level name ``YoloDetector`` (as
  ``evaluation.run_cli`` does); tests monkeypatch that name, so no Ultralytics weights are needed.
- Occlusion scenarios use tiny hand-written score functions with exactly known behaviour.
"""

import importlib
import json
import logging
import os
import shutil
from argparse import Namespace
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from parasite_eggs.__main__ import main
from parasite_eggs.detections import NO_DETECTION, Detection

NAMES3 = ["species_0", "species_1", "species_2"]
IMGSZ = 32
DETECTION_THRESHOLD = 100
XAI_FILES = ("xai_correct.jpg", "xai_errors.jpg", "xai_metrics.json", "report.md")


def xai_module():
    return importlib.import_module("parasite_eggs.xai")


def classifier_module():
    return importlib.import_module("parasite_eggs.classifier")


def evaluation_module():
    return importlib.import_module("parasite_eggs.evaluation")


def detection_of(box, class_id=0, confidence=0.9) -> Detection:
    x1, y1, x2, y2 = box
    return Detection(x1, y1, x2, y2, class_id, f"c{class_id}", confidence)


# --- pure geometry -----------------------------------------------------------------------------------------------


# Scenario: Defaults
@pytest.mark.parametrize(
    ("height", "width", "patch", "stride"),
    [(960, 1280, 128, 64), (1280, 960, 128, 64), (40, 60, 6, 3), (5, 5, 1, 1), (1, 1, 1, 1)],
)
def test_default_patch_is_a_tenth_of_the_long_side_and_stride_half_the_patch(height, width, patch, stride):
    xai = xai_module()
    assert xai.default_patch(height, width) == patch
    assert xai.default_stride(patch) == stride


@pytest.mark.parametrize(("patch", "stride"), [(1, 1), (2, 1), (7, 3), (128, 64)])
def test_default_stride_is_at_least_one_and_half_the_patch_rounded_down(patch, stride):
    assert xai_module().default_stride(patch) == stride


# Scenario: Patch positions reach the edge
@pytest.mark.parametrize(
    ("length", "patch", "stride", "expected"),
    [
        (105, 20, 10, [*range(0, 81, 10), 85]),
        (20, 20, 10, [0]),
        (10, 20, 10, [0]),
        (100, 20, 10, list(range(0, 81, 10))),
        (50, 20, 7, [0, 7, 14, 21, 28, 30]),
        (6, 1, 1, [0, 1, 2, 3, 4, 5]),
    ],
)
def test_grid_starts_table(length, patch, stride, expected):
    assert xai_module().grid_starts(length, patch, stride) == expected


@pytest.mark.parametrize(("length", "patch", "stride"), [(97, 13, 6), (1280, 128, 64), (33, 32, 31), (64, 8, 8)])
def test_grid_starts_always_reach_the_edge_and_never_leave_the_image(length, patch, stride):
    starts = xai_module().grid_starts(length, patch, stride)
    assert starts[0] == 0 and starts[-1] + patch == length
    assert starts == sorted(set(starts))


def test_box_iou_known_values():
    xai = xai_module()
    assert xai.box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert xai.box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert xai.box_iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0
    assert xai.box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_box_iou_accepts_detections():
    xai = xai_module()
    assert xai.box_iou(detection_of((0, 0, 10, 10)), detection_of((5, 0, 15, 10))) == pytest.approx(1 / 3)
    assert xai.box_iou(detection_of((0, 0, 10, 10)), (5, 0, 15, 10)) == pytest.approx(1 / 3)


# Scenario: Target score rules
def test_target_score_uses_only_same_class_detections_with_enough_overlap():
    xai = xai_module()
    target = detection_of((0, 0, 100, 100), class_id=1)
    found = [
        detection_of((0, 0, 60, 100), class_id=1, confidence=0.8),  # IoU 0.6
        detection_of((0, 0, 30, 100), class_id=1, confidence=0.9),  # IoU 0.3
        detection_of((0, 0, 90, 100), class_id=2, confidence=0.95),  # other class, IoU 0.9
    ]
    assert xai.target_score(found, target) == pytest.approx(0.8)


@pytest.mark.parametrize(
    ("found", "expected"),
    [
        ([], 0.0),
        ([detection_of((0, 0, 50, 100), 1, 0.7)], 0.7),  # IoU exactly 0.5 counts
        ([detection_of((0, 0, 49, 100), 1, 0.7)], 0.0),  # just below
        ([detection_of((0, 0, 100, 100), 1, 0.4), detection_of((0, 0, 90, 100), 1, 0.6)], 0.6),
    ],
)
def test_target_score_edge_cases(found, expected):
    assert xai_module().target_score(found, detection_of((0, 0, 100, 100), class_id=1)) == pytest.approx(expected)


# --- occlusion map --------------------------------------------------------------------------------------------------

SQUARE = (20, 40)  # rows and columns [20, 40) hold the "egg" in the occlusion scenarios


def egg_image(height=60, width=60) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[SQUARE[0]:SQUARE[1], SQUARE[0]:SQUARE[1]] = 255
    return image


EGG_TARGET = detection_of((20, 20, 40, 40), class_id=0, confidence=0.9)


def egg_score_fn(images: list[np.ndarray]) -> list[list[Detection]]:
    visible = [bool((image[SQUARE[0]:SQUARE[1], SQUARE[0]:SQUARE[1]] == 255).all()) for image in images]
    return [[EGG_TARGET] if ok else [] for ok in visible]


# Scenario: Importance is high where the egg is
def test_occlusion_map_is_positive_exactly_where_the_patch_covers_the_egg_and_zero_elsewhere():
    xai = xai_module()
    grid = xai.occlusion_map(egg_image(), EGG_TARGET, egg_score_fn, patch=10, stride=10)
    assert grid.dtype == np.float32 and grid.shape == (6, 6)
    starts = xai.grid_starts(60, 10, 10)
    for row, y in enumerate(starts):
        for column, x in enumerate(starts):
            touches = y + 10 > SQUARE[0] and y < SQUARE[1] and x + 10 > SQUARE[0] and x < SQUARE[1]
            assert grid[row, column] == pytest.approx(0.9 if touches else 0.0), (row, column)


def test_occlusion_map_with_default_patch_and_stride_has_the_default_grid_shape():
    xai = xai_module()
    image = egg_image(40, 60)
    patch = xai.default_patch(40, 60)
    stride = xai.default_stride(patch)
    grid = xai.occlusion_map(image, EGG_TARGET, lambda images: [[] for _ in images])
    assert grid.shape == (len(xai.grid_starts(40, patch, stride)), len(xai.grid_starts(60, patch, stride)))
    assert not grid.any()


# Scenario: Signed importance
def test_occlusion_map_keeps_the_sign_when_occluding_a_corner_raises_the_confidence():
    xai = xai_module()
    image = egg_image()

    def score_fn(images):
        return [[detection_of((20, 20, 40, 40), 0, 0.9 if im[0, 0, 0] != 0 else 0.5)] for im in images]

    grid = xai.occlusion_map(image, detection_of((20, 20, 40, 40), 0, 0.5), score_fn, patch=10, stride=10)
    assert grid[0, 0] == pytest.approx(-0.4)
    assert np.count_nonzero(grid) == 1
    assert grid.min() < 0


# Scenario: Batching
def test_occlusion_map_scores_in_batches_with_one_extra_call_for_the_unoccluded_image():
    xai = xai_module()
    image = egg_image(50, 60)
    calls: list[list[np.ndarray]] = []

    def score_fn(images):
        calls.append([np.array(im) for im in images])
        return [[] for _ in images]

    grid = xai.occlusion_map(image, EGG_TARGET, score_fn, patch=10, stride=10, batch=8)
    assert grid.shape == (5, 6)
    assert [len(call) for call in calls] == [1, 8, 8, 8, 6]
    assert np.array_equal(calls[0][0], image)
    assert all(im.dtype == np.uint8 and im.shape == image.shape for call in calls for im in call)


def test_occlusion_map_cells_are_row_major_with_the_last_patch_reaching_the_edge():
    xai = xai_module()
    height, width, patch, stride = 50, 60, 10, 15
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = (3 * np.arange(width, dtype=np.uint8))[None, :, None]  # no pixel equals the mean fill (88)
    target = detection_of((0, 0, width, height), 0, 0.9)

    def score_fn(images):
        found = []
        for occluded in images:
            changed = np.argwhere((occluded != image).any(axis=2))
            if len(changed) == 0:
                found.append([target])
                continue
            y, x = changed.min(axis=0)
            found.append([detection_of((0, 0, width, height), 0, (y * 100 + x + 1) / 10000)])
        return found

    grid = xai.occlusion_map(image, target, score_fn, patch=patch, stride=stride, batch=4)
    ys, xs = xai.grid_starts(height, patch, stride), xai.grid_starts(width, patch, stride)
    assert grid.shape == (len(ys), len(xs))
    expected = np.array([[0.9 - (y * 100 + x + 1) / 10000 for x in xs] for y in ys], dtype=np.float32)
    assert np.allclose(grid, expected, atol=1e-6)
    assert ys[-1] == height - patch and xs[-1] == width - patch


def test_occlusion_map_fills_with_the_rounded_mean_colour_and_leaves_the_input_untouched():
    xai = xai_module()
    image = np.random.default_rng(9).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    original = image.copy()
    seen: list[np.ndarray] = []

    def score_fn(images):
        seen.extend(np.array(im) for im in images)
        return [[] for _ in images]

    xai.occlusion_map(image, EGG_TARGET, score_fn, patch=4, stride=4)
    fill = np.rint(original.mean(axis=(0, 1))).astype(np.uint8)
    expected_first = original.copy()
    expected_first[0:4, 0:4] = fill
    assert np.array_equal(seen[0], original)
    assert np.array_equal(seen[1], expected_first)
    assert np.array_equal(image, original)


def test_occlusion_map_with_a_patch_larger_than_the_image_has_one_cell():
    grid = xai_module().occlusion_map(egg_image(20, 20), EGG_TARGET, egg_score_fn, patch=100, stride=50)
    assert grid.shape == (1, 1)


# Scenario: Invalid input
@pytest.mark.parametrize(
    "image",
    [np.zeros((20, 20, 3), dtype=np.float32), np.zeros((20, 20), dtype=np.uint8), np.zeros((20, 20, 4), dtype=np.uint8)],
)
def test_occlusion_map_rejects_images_that_are_not_hxwx3_uint8(image):
    with pytest.raises(ValueError):
        xai_module().occlusion_map(image, EGG_TARGET, egg_score_fn)


@pytest.mark.parametrize("bad", [{"patch": 0}, {"stride": 0}, {"batch": 0}, {"patch": -3}])
def test_occlusion_map_rejects_patch_stride_or_batch_below_one(bad):
    with pytest.raises(ValueError):
        xai_module().occlusion_map(egg_image(), EGG_TARGET, egg_score_fn, **bad)


# --- heat-map geometry ------------------------------------------------------------------------------------------------


# Scenario: Patch grid painting
def test_patch_grid_to_heatmap_paints_each_quadrant_with_its_cell():
    heat = xai_module().patch_grid_to_heatmap(np.array([[1.0, 2.0], [3.0, 4.0]]), (20, 20), 10, 10)
    assert heat.dtype == np.float32 and heat.shape == (20, 20)
    assert (heat[:10, :10] == 1).all() and (heat[:10, 10:] == 2).all()
    assert (heat[10:, :10] == 3).all() and (heat[10:, 10:] == 4).all()


def test_patch_grid_to_heatmap_averages_where_patches_overlap():
    heat = xai_module().patch_grid_to_heatmap(np.array([[2.0, 4.0]]), (4, 6), 4, 2)
    assert np.allclose(heat, np.tile([2, 2, 3, 3, 4, 4], (4, 1)))


def test_patch_grid_to_heatmap_clips_patches_to_the_image():
    heat = xai_module().patch_grid_to_heatmap(np.array([[7.0]]), (5, 5), 10, 5)
    assert heat.shape == (5, 5) and (heat == 7).all()


def test_upsample_to_resizes_bilinearly_and_keeps_negative_values():
    xai = xai_module()
    mapped = xai.upsample_to(np.array([[-1.0, 1.0], [-1.0, 1.0]], dtype=np.float32), (4, 6))
    assert mapped.shape == (4, 6) and mapped.dtype == np.float32
    assert mapped.min() < 0 < mapped.max()
    assert mapped.min() >= -1.0 and mapped.max() <= 1.0
    assert np.allclose(xai.upsample_to(np.full((3, 3), 2.5, dtype=np.float32), (7, 5)), 2.5)


# Scenario: Letterbox crop
def test_crop_letterbox_returns_the_original_size_without_the_padding_heat():
    square = np.full((64, 64), 5.0, dtype=np.float32)  # padding rows are hot
    square[16:48, :] = 1.0  # a 100 wide, 50 high image occupies rows 16..47
    result = xai_module().crop_letterbox(square, (50, 100), 64)
    assert result.shape == (50, 100)
    assert np.allclose(result, 1.0)


def test_crop_letterbox_of_a_tall_image_drops_the_side_padding():
    square = np.tile(np.arange(64, dtype=np.float32), (64, 1))  # value = column
    result = xai_module().crop_letterbox(square, (100, 50), 64)  # new width 32, pad_x 16
    assert result.shape == (100, 50)
    assert result.min() >= 15.5 and result.max() <= 47.5


# Scenario: Energy in box
def test_energy_in_box_counts_only_positive_heat_inside_the_box():
    heat = np.full((10, 10), -1.0, dtype=np.float32)
    heat[2:4, 2:4] = 1.0
    heat[7:9, 7:9] = 1.0
    assert xai_module().energy_in_box(heat, (1, 1, 5, 5)) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        ((3.2, 3.2, 3.4, 3.4), 1.0),  # fractional corners round outwards to pixel 3
        ((-5, -5, 100, 100), 1.0),  # clamped to the image
        ((6, 6, 9, 9), 0.0),
        ((3, 3, 3, 3), 0.0),
    ],
)
def test_energy_in_box_edge_cases(box, expected):
    heat = np.zeros((10, 10), dtype=np.float32)
    heat[3, 3] = 2.0
    assert xai_module().energy_in_box(heat, box) == pytest.approx(expected)


def test_energy_in_box_without_positive_heat_is_zero():
    xai = xai_module()
    assert xai.energy_in_box(np.zeros((5, 5), dtype=np.float32), (0, 0, 5, 5)) == 0.0
    assert xai.energy_in_box(np.full((5, 5), -1.0, dtype=np.float32), (0, 0, 5, 5)) == 0.0


def test_energy_in_box_uses_x_for_columns_and_y_for_rows():
    heat = np.zeros((10, 10), dtype=np.float32)
    heat[1, 8] = 1.0  # row 1, column 8
    xai = xai_module()
    assert xai.energy_in_box(heat, (7, 0, 9, 2)) == pytest.approx(1.0)
    assert xai.energy_in_box(heat, (0, 7, 2, 9)) == 0.0


# Scenario: Pointing game
def test_pointing_hit_follows_the_maximum():
    xai = xai_module()
    inside = np.zeros((10, 10), dtype=np.float32)
    inside[3, 3], inside[8, 8] = 1.0, 0.5
    outside = np.zeros((10, 10), dtype=np.float32)
    outside[3, 3], outside[8, 8] = 0.5, 1.0
    assert xai.pointing_hit(inside, (2, 2, 5, 5)) is True
    assert xai.pointing_hit(outside, (2, 2, 5, 5)) is False


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_pointing_hit_is_false_without_positive_values(value):
    assert xai_module().pointing_hit(np.full((6, 6), value, dtype=np.float32), (0, 0, 6, 6)) is False


def test_pointing_hit_takes_the_first_row_major_maximum():
    heat = np.zeros((10, 10), dtype=np.float32)
    heat[1, 1] = heat[8, 8] = 1.0
    xai = xai_module()
    assert xai.pointing_hit(heat, (0, 0, 3, 3)) is True
    assert xai.pointing_hit(heat, (7, 7, 10, 10)) is False


# --- Grad-CAM -----------------------------------------------------------------------------------------------------------


class QuadrantNet(torch.nn.Module):
    """Logit 0 is the mean of a channel that is active only where the input is lit; logit 1 gets a negative weight."""

    def __init__(self) -> None:
        super().__init__()
        self.layer4 = torch.nn.Sequential(torch.nn.Conv2d(3, 1, 1, bias=False), torch.nn.AvgPool2d(4), torch.nn.ReLU())
        torch.nn.init.ones_(self.layer4[0].weight)
        self.fc = torch.nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            self.fc.weight.copy_(torch.tensor([[1.0], [-1.0]]))

    def forward(self, x):
        return self.fc(self.layer4(x).mean(dim=(2, 3)))


def top_left_input() -> torch.Tensor:
    x = torch.zeros(1, 3, 16, 16)
    x[:, :, :8, :8] = 1.0
    return x


# Scenario: Map follows the evidence
def test_gradcam_peaks_in_the_active_quadrant_with_the_input_size_and_range():
    xai = xai_module()
    model = QuadrantNet().eval()
    cam = xai.gradcam(model, top_left_input(), 0, xai.default_gradcam_layer(model))
    assert cam.shape == (16, 16) and cam.dtype == np.float32
    assert cam.min() >= 0.0 and cam.max() == pytest.approx(1.0)
    row, column = np.unravel_index(np.argmax(cam), cam.shape)
    assert row < 8 and column < 8


def test_default_gradcam_layer_is_layer4():
    model = QuadrantNet()
    assert xai_module().default_gradcam_layer(model) is model.layer4


# Scenario: No side effects
@pytest.mark.parametrize("training", [True, False])
def test_gradcam_removes_its_hook_leaves_no_gradients_and_keeps_the_mode(training):
    xai = xai_module()
    model = QuadrantNet().train(training)
    xai.gradcam(model, top_left_input(), 0, model.layer4)
    assert len(model.layer4._forward_hooks) == 0
    assert all(parameter.grad is None for parameter in model.parameters())
    assert model.training is training


def test_gradcam_restores_pre_existing_gradients():
    xai = xai_module()
    model = QuadrantNet()
    model.fc.weight.grad = torch.full_like(model.fc.weight, 3.0)
    xai.gradcam(model, top_left_input(), 0, model.layer4)
    assert torch.equal(model.fc.weight.grad, torch.full_like(model.fc.weight, 3.0))
    assert model.layer4[0].weight.grad is None


def test_gradcam_works_inside_no_grad():
    xai = xai_module()
    model = QuadrantNet().eval()
    with torch.no_grad():
        cam = xai.gradcam(model, top_left_input(), 0, model.layer4)
    assert cam.max() == pytest.approx(1.0)


def test_gradcam_removes_the_hook_even_when_the_forward_pass_fails():
    xai = xai_module()
    model = QuadrantNet()
    with pytest.raises(Exception):  # noqa: B017 - the type is torch's choice, the clean-up is what matters
        xai.gradcam(model, torch.zeros(1, 1, 16, 16), 0, model.layer4)
    assert len(model.layer4._forward_hooks) == 0


# Scenario: Constant zero evidence
def test_gradcam_is_all_zero_without_positive_evidence_and_has_no_nan():
    xai = xai_module()
    model = QuadrantNet().eval()
    cam = xai.gradcam(model, top_left_input(), 1, model.layer4)  # negative weight on the active channel
    assert cam.shape == (16, 16)
    assert not np.isnan(cam).any() and not cam.any()


def test_gradcam_runs_on_a_real_resnet18_without_weights():
    import torchvision

    xai = xai_module()
    torch.manual_seed(0)
    model = torchvision.models.resnet18(weights=None, num_classes=3).eval()
    cam = xai.gradcam(model, torch.randn(1, 3, 64, 64), 2, xai.default_gradcam_layer(model))
    assert cam.shape == (64, 64) and 0.0 <= cam.min() and cam.max() <= 1.0
    assert not np.isnan(cam).any()
    assert all(parameter.grad is None for parameter in model.parameters())


def test_overlay_heatmap_blends_only_positive_heat_and_keeps_shape_and_input():
    xai = xai_module()
    image = np.full((12, 16, 3), 100, dtype=np.uint8)
    before = image.copy()
    heat = np.zeros((12, 16), dtype=np.float32)
    heat[6, 8] = 1.0
    blended = xai.overlay_heatmap(image, heat)
    assert blended.shape == image.shape and blended.dtype == np.uint8
    assert not np.array_equal(blended[6, 8], image[6, 8])
    assert np.array_equal(image, before)
    assert np.array_equal(xai.overlay_heatmap(image, np.zeros((12, 16), dtype=np.float32)), image)
    assert np.array_equal(xai.overlay_heatmap(image, np.full((12, 16), -3.0, dtype=np.float32)), image)
    assert np.array_equal(xai.overlay_heatmap(image, heat, alpha=0.0), image)


# --- image selection ---------------------------------------------------------------------------------------------------


def sample(name: str, true_class: int, predicted: int, confidence: float | None = 0.9):
    detections = () if confidence is None else (detection_of((0, 0, 10, 10), max(predicted, 0), confidence),)
    return xai_module().ExplainSample(
        image=Path(name), true_class=true_class, ground_truth_box=(0.0, 0.0, 10.0, 10.0),
        detections=detections, predicted=predicted,
    )


def balanced_samples() -> list:
    return [sample(f"c{k}_{n}.png", k, k) for k in range(3) for n in range(5)]


# Scenario: Selection is seeded and class-balanced
def test_select_images_is_seeded_balanced_and_reproducible():
    xai = xai_module()
    first, errors = xai.select_images(balanced_samples(), per_class=2, seed=42)
    second, _ = xai.select_images(balanced_samples(), per_class=2, seed=42)
    assert errors == []
    assert [s.image for s in first] == [s.image for s in second]
    assert len(first) == 6
    for class_id in range(3):
        picked = [s for s in first if s.true_class == class_id]
        assert len(picked) == 2
        assert [s.image.name for s in picked] == sorted(s.image.name for s in picked)


def test_select_images_follows_the_documented_shared_generator():
    xai = xai_module()
    samples = balanced_samples()
    correct, _ = xai.select_images(samples, per_class=2, seed=7)
    rng = np.random.default_rng(7)
    expected = set()
    for class_id in range(3):
        candidates = sorted((s for s in samples if s.predicted == class_id == s.true_class), key=lambda s: s.image.name)
        picks = rng.choice(len(candidates), size=2, replace=False)
        expected |= {candidates[i].image for i in picks}
    assert {s.image for s in correct} == expected


def test_select_images_takes_all_when_fewer_than_per_class_are_available_and_skips_empty_classes():
    xai = xai_module()
    samples = [sample("a.png", 0, 0), sample("b.png", 2, 2), sample("c.png", 2, 2), sample("d.png", 2, 2),
               sample("e.png", 1, 0)]  # class 1 has no correct image
    correct, errors = xai.select_images(samples, per_class=2, seed=42)
    assert {s.image.name for s in correct if s.true_class == 0} == {"a.png"}
    assert len([s for s in correct if s.true_class == 2]) == 2
    assert [s.image.name for s in errors] == ["e.png"]


# Scenario: Errors are always included
@pytest.mark.parametrize("seed", [0, 1, 42, 12345])
def test_select_images_always_puts_wrong_species_and_no_detection_in_the_error_group(seed):
    xai = xai_module()
    samples = [*balanced_samples(), sample("wrong.png", 0, 1, confidence=0.8),
               sample("nothing.png", 1, NO_DETECTION, confidence=None)]
    correct, errors = xai.select_images(samples, per_class=2, seed=seed)
    assert {s.image.name for s in errors} == {"wrong.png", "nothing.png"}
    assert not {"wrong.png", "nothing.png"} & {s.image.name for s in correct}


def test_select_images_orders_errors_by_confidence_then_name():
    xai = xai_module()
    samples = [sample("b.png", 0, 1, 0.9), sample("a_none.png", 0, NO_DETECTION, None), sample("a.png", 0, 2, 0.9),
               sample("top.png", 0, 1, 0.95)]
    _, errors = xai.select_images(samples, per_class=2)
    assert [s.image.name for s in errors] == ["top.png", "a.png", "b.png", "a_none.png"]


def test_select_images_caps_the_errors_at_the_most_confident_ones():
    xai = xai_module()
    samples = [sample(f"e{n:02d}.png", 0, 1, 0.5 + n / 100) for n in range(15)]
    _, errors = xai.select_images(samples, per_class=2)
    assert len(errors) == xai.MAX_ERROR_PANELS == 12
    assert [s.image.name for s in errors] == [f"e{n:02d}.png" for n in range(14, 2, -1)]
    _, fewer = xai.select_images(samples, per_class=2, max_errors=3)
    assert len(fewer) == 3


# --- explain ----------------------------------------------------------------------------------------------------------------


class PixelDetector:
    """Duck-typed detector that reads the bright square from the pixels (see the module docstring)."""

    def __init__(self, palette, names: Sequence[str] = tuple(NAMES3)) -> None:
        self.palette = palette
        self.names = list(names)
        self.predict_calls: list[tuple[list[str], float]] = []
        self.array_calls: list[tuple[int, float]] = []

    def __enter__(self):
        return self

    def __exit__(self, *_exc_info):
        return None

    def class_names(self) -> list[str]:
        return list(self.names)

    def _detect(self, image: np.ndarray, conf: float) -> list[Detection]:
        mask = image.max(axis=2) > DETECTION_THRESHOLD
        if not mask.any():
            return []
        height, width = image.shape[:2]
        full_area = (width - 2 * (width // 4)) * (height - 2 * (height // 4))
        confidence = min(1.0, float(mask.sum()) / full_area) * 0.95
        if confidence < conf:
            return []
        ys, xs = np.nonzero(mask)
        class_id = min(max(self.palette.class_of_red(float(np.median(image[..., 0][mask]))), 0), len(self.names) - 1)
        return [Detection(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1),
                          class_id, self.names[class_id], confidence)]

    def predict(self, images, conf):
        paths = [str(image) for image in images]
        self.predict_calls.append((paths, conf))
        return {path: self._detect(np.array(Image.open(path).convert("RGB")), conf) for path in paths}

    def predict_arrays(self, images, conf):
        self.array_calls.append((len(images), conf))
        return [self._detect(np.asarray(image), conf) for image in images]


def paint_square(path: Path, class_id: int | None, palette) -> None:
    with Image.open(path) as opened:
        width, height = opened.size
    image = Image.new("RGB", (width, height), palette.background)
    if class_id is not None:
        ImageDraw.Draw(image).rectangle(
            [width // 4, height // 4, width - width // 4 - 1, height - height // 4 - 1],
            fill=palette.colour_of(class_id))
    image.save(path)


@pytest.fixture
def explain_setup(make_tiny_dataset, tiny_net_factory, tiny_palette, tmp_path):
    """Test split of 6 images (class = index % 3): test_01 is painted as class 2, test_04 has no square."""
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 6))
    images = data_yaml.parent / "images" / "test"
    paint_square(images / "test_01.png", 2, tiny_palette)
    paint_square(images / "test_04.png", None, tiny_palette)
    classifier = classifier_module()
    loaded = classifier.LoadedClassifier(
        model=tiny_net_factory(None, 3).eval(), class_names=list(NAMES3), imgsz=IMGSZ, arch="resnet18", epoch=1)
    return data_yaml, PixelDetector(tiny_palette), loaded


def run_explain(setup, tmp_path, **kwargs):
    data_yaml, detector, loaded = setup
    out = tmp_path / "xai"
    defaults = {"per_class": 1, "device": "cpu", "yolo_label": "yolo.pt", "baseline_label": "resnet.pt"}
    result = xai_module().explain(detector, loaded, data_yaml, out, **{**defaults, **kwargs})
    return result, out


# Scenario: Output files
def test_explain_writes_the_four_files_and_the_jpegs_open(explain_setup, tmp_path):
    _, out = run_explain(explain_setup, tmp_path)
    assert all((out / name).is_file() for name in XAI_FILES)
    for name in ("xai_correct.jpg", "xai_errors.jpg"):
        with Image.open(out / name) as image:
            image.load()
            assert image.format == "JPEG"
            assert image.width >= 3 * xai_module().PANEL_TILE_PX


def test_explain_runs_the_detector_once_on_the_whole_split_and_occlusion_at_the_low_threshold(explain_setup, tmp_path):
    _, detector, _ = explain_setup
    run_explain(explain_setup, tmp_path)
    assert len(detector.predict_calls) == 1
    paths, conf = detector.predict_calls[0]
    assert sorted(Path(p).name for p in paths) == [f"test_{n:02d}.png" for n in range(6)]
    assert conf == 0.25
    assert detector.array_calls
    assert {conf for _, conf in detector.array_calls} == {xai_module().OCCLUSION_CONF}
    assert max(size for size, _ in detector.array_calls) <= 16


# Scenario: Metrics file structure
def test_explain_metrics_file_has_the_documented_structure(explain_setup, tmp_path):
    result, out = run_explain(explain_setup, tmp_path)
    written = json.loads((out / "xai_metrics.json").read_text(encoding="utf-8"))
    assert written == json.loads(json.dumps(result))
    assert (written["split"], written["seed"], written["per_class"], written["conf_threshold"],
            written["n_images"]) == ("test", 42, 1, 0.25, 4)
    assert (written["yolo_weights"], written["baseline_weights"]) == ("yolo.pt", "resnet.pt")
    assert written["chance_energy"] == pytest.approx(0.25)
    assert set(written["methods"]) == {"yolo_occlusion", "resnet_gradcam"}
    for method in written["methods"].values():
        assert set(method) == {"mean_energy_in_box", "pointing_hit_rate", "n_images"}
    assert len(written["rows"]) == 4
    for row in written["rows"]:
        assert {"image", "true_species", "yolo_species", "yolo_confidence", "resnet_species", "resnet_confidence",
                "group", "yolo_occlusion", "resnet_gradcam"} <= set(row)
        assert row["group"] in ("correct", "error")
        assert row["resnet_species"] in NAMES3 and 0.0 < row["resnet_confidence"] <= 1.0
        assert 0.0 <= row["resnet_gradcam"]["energy_in_box"] <= 1.0
        assert isinstance(row["resnet_gradcam"]["pointing_hit"], bool)


def test_explain_rows_cover_two_correct_images_and_both_errors(explain_setup, tmp_path):
    result, _ = run_explain(explain_setup, tmp_path)
    by_image = {Path(row["image"]).name: row for row in result["rows"]}
    assert len(by_image) == 4 and {"test_01.png", "test_04.png"} <= set(by_image)
    assert by_image["test_01.png"]["group"] == by_image["test_04.png"]["group"] == "error"
    assert sorted(row["true_species"] for row in by_image.values() if row["group"] == "correct") == [
        "species_0", "species_2"]
    wrong = by_image["test_01.png"]
    assert (wrong["true_species"], wrong["yolo_species"]) == ("species_1", "species_2")


# Scenario: Image without a detection
def test_explain_image_without_a_detection_has_null_yolo_values_and_is_ignored_by_the_mean(explain_setup, tmp_path):
    result, _ = run_explain(explain_setup, tmp_path)
    rows = {Path(row["image"]).name: row for row in result["rows"]}
    silent = rows["test_04.png"]
    assert silent["yolo_species"] is None and silent["yolo_confidence"] is None and silent["yolo_occlusion"] is None
    assert silent["resnet_gradcam"] is not None
    yolo = result["methods"]["yolo_occlusion"]
    energies = [row["yolo_occlusion"]["energy_in_box"] for row in result["rows"] if row["yolo_occlusion"]]
    assert yolo["n_images"] == len(energies) == 3
    assert yolo["mean_energy_in_box"] == pytest.approx(float(np.mean(energies)))
    assert result["methods"]["resnet_gradcam"]["n_images"] == 4


def test_explain_yolo_occlusion_concentrates_on_the_egg_of_correct_images(explain_setup, tmp_path):
    result, _ = run_explain(explain_setup, tmp_path)
    correct = [row for row in result["rows"] if row["group"] == "correct"]
    assert correct
    for row in correct:
        assert row["yolo_occlusion"]["energy_in_box"] > result["chance_energy"]
        assert row["yolo_occlusion"]["pointing_hit"] is True


def test_explain_with_no_detection_at_all_has_null_yolo_means(explain_setup, tmp_path):
    data_yaml, detector, loaded = explain_setup
    for path in (data_yaml.parent / "images" / "test").glob("*.png"):
        paint_square(path, None, detector.palette)
    result, _ = run_explain(explain_setup, tmp_path)
    assert result["methods"]["yolo_occlusion"] == {"mean_energy_in_box": None, "pointing_hit_rate": None,
                                                   "n_images": 0}
    assert all(row["group"] == "error" for row in result["rows"])


def test_explain_without_errors_still_writes_an_error_image(explain_setup, tmp_path, tiny_palette):
    data_yaml, detector, loaded = explain_setup
    images = data_yaml.parent / "images" / "test"
    paint_square(images / "test_01.png", 1, tiny_palette)
    paint_square(images / "test_04.png", 1, tiny_palette)
    result, out = run_explain(explain_setup, tmp_path)
    assert {row["group"] for row in result["rows"]} == {"correct"}
    with Image.open(out / "xai_errors.jpg") as image:
        image.load()


# Scenario: Ground-truth box and row fields
def test_explain_scores_against_the_larger_box_of_the_majority_class(
    explain_setup, tmp_path, monkeypatch
):
    data_yaml, _, _ = explain_setup
    (data_yaml.parent / "labels" / "test" / "test_00.txt").write_text(
        "0 0.3 0.3 0.4 0.4\n0 0.2 0.2 0.1 0.1\n1 0.9 0.9 0.2 0.2\n", encoding="utf-8")
    xai = xai_module()
    boxes: list[tuple] = []
    real_energy = xai.energy_in_box

    def recording_energy(heatmap, box):
        boxes.append(tuple(round(float(v), 1) for v in box))
        return real_energy(heatmap, box)

    monkeypatch.setattr(xai, "energy_in_box", recording_energy)
    result, _ = run_explain(explain_setup, tmp_path, per_class=5)
    assert any(row["image"].endswith("test_00.png") for row in result["rows"])
    assert (6.4, 4.8, 32.0, 24.0) in boxes  # larger box of class 0, in pixels of the 64 x 48 image
    assert (9.6, 7.2, 16.0, 12.0) not in boxes  # the smaller box of the same class
    assert not any(box[0] > 40 for box in boxes)  # the class-1 box is never used for this image


def test_explain_skips_images_without_label_rows(explain_setup, add_empty_label, tmp_path):
    data_yaml, _, _ = explain_setup
    add_empty_label(data_yaml, "test")  # blanks test_00
    result, _ = run_explain(explain_setup, tmp_path, per_class=5)
    assert all(not row["image"].endswith("test_00.png") for row in result["rows"])


def test_explain_is_deterministic_for_the_same_seed(explain_setup, tmp_path):
    first, _ = run_explain(explain_setup, tmp_path / "a", per_class=1, seed=42)
    second, _ = run_explain(explain_setup, tmp_path / "b", per_class=1, seed=42)
    assert [row["image"] for row in first["rows"]] == [row["image"] for row in second["rows"]]


# Scenario: Report states the limits
def test_report_md_embeds_both_images_the_metrics_table_and_the_limits(explain_setup, tmp_path):
    _, out = run_explain(explain_setup, tmp_path)
    text = (out / "report.md").read_text(encoding="utf-8")
    for expected in ("# Explainability report", "![correct](xai_correct.jpg)", "![errors](xai_errors.jpg)",
                     "chance energy", "## Limits", "yolo_occlusion", "resnet_gradcam"):
        assert expected in text, expected
    limits = text.split("## Limits", 1)[1]
    for word in ("sensitivity", "causality", "coarse"):
        assert word in limits, word
    assert "test" in text and "42" in text


# Scenario: Class mismatch
def test_explain_with_a_detector_of_other_classes_raises_before_any_image_work(explain_setup, tmp_path, tiny_palette):
    data_yaml, _, loaded = explain_setup
    detector = PixelDetector(tiny_palette, names=["x", "y", "z"])
    with pytest.raises(evaluation_module().ClassMismatchError):
        xai_module().explain(detector, loaded, data_yaml, tmp_path / "xai", per_class=1, device="cpu")
    assert detector.predict_calls == [] and detector.array_calls == []
    assert not (tmp_path / "xai").exists()


def test_explain_with_a_classifier_of_other_classes_raises_before_any_image_work(explain_setup, tmp_path):
    data_yaml, detector, loaded = explain_setup
    other = classifier_module().LoadedClassifier(
        model=loaded.model, class_names=["x", "y", "z"], imgsz=IMGSZ, arch="resnet18", epoch=1)
    with pytest.raises(evaluation_module().ClassMismatchError):
        xai_module().explain(detector, other, data_yaml, tmp_path / "xai", per_class=1, device="cpu")
    assert detector.predict_calls == [] and detector.array_calls == []


@pytest.mark.parametrize("split", ["../x", "a/b"])
def test_explain_rejects_a_split_with_a_path_separator(explain_setup, tmp_path, split):
    data_yaml, detector, loaded = explain_setup
    with pytest.raises(ValueError):
        xai_module().explain(detector, loaded, data_yaml, tmp_path / "xai", split=split, per_class=1, device="cpu")
    assert detector.predict_calls == []


def test_explain_with_a_missing_split_folder_raises_file_not_found(explain_setup, tmp_path):
    data_yaml, detector, loaded = explain_setup
    shutil.rmtree(data_yaml.parent / "images" / "val")
    with pytest.raises(FileNotFoundError, match="val"):
        xai_module().explain(detector, loaded, data_yaml, tmp_path / "xai", split="val", per_class=1, device="cpu")


# --- command line ---------------------------------------------------------------------------------------------------------


def explain_args(weights: Path, baseline: Path, data: Path, out: Path, device: str = "cpu") -> Namespace:
    return Namespace(command="explain", weights=weights, baseline=baseline, data=data, split="test", per_class=1,
                     out=out, device=device, conf=0.25)


@pytest.fixture
def cli_setup(explain_setup, tmp_path, monkeypatch):
    data_yaml, detector, _ = explain_setup
    monkeypatch.setattr(xai_module(), "YoloDetector", lambda weights, device="0": detector)
    yolo_weights = tmp_path / "yolo.pt"
    yolo_weights.write_bytes(b"x")
    return data_yaml, detector, yolo_weights


def real_checkpoint(path: Path, names) -> None:
    classifier = classifier_module()
    torch.manual_seed(1)
    model = classifier.build_model(classifier.ClassifierConfig(weights=None, imgsz=IMGSZ), len(names))
    classifier.save_checkpoint(path, model, names, IMGSZ, "resnet18", 2)


def test_explain_cli_success_returns_zero_and_writes_the_files(cli_setup, tmp_path):
    data_yaml, _, yolo_weights = cli_setup
    baseline = tmp_path / "resnet.pt"
    real_checkpoint(baseline, NAMES3)
    out = tmp_path / "out"
    assert xai_module().run_cli(explain_args(yolo_weights, baseline, data_yaml, out)) == 0
    assert all((out / name).is_file() for name in XAI_FILES)


# Scenario: Missing baseline weights
def test_explain_cli_with_missing_baseline_returns_one_and_logs_the_file(cli_setup, tmp_path, caplog):
    data_yaml, _, yolo_weights = cli_setup
    with caplog.at_level(logging.ERROR, logger="parasite_eggs.xai"):
        code = xai_module().run_cli(explain_args(yolo_weights, tmp_path / "gone.pt", data_yaml, tmp_path / "out"))
    assert code == 1
    assert "gone.pt" in caplog.text


def test_explain_cli_with_missing_yolo_weights_returns_one_and_logs_the_file(make_tiny_dataset, tmp_path, caplog):
    data_yaml = make_tiny_dataset(tmp_path, n_classes=3, per_split=(3, 3, 3))
    baseline = tmp_path / "resnet.pt"
    real_checkpoint(baseline, NAMES3)
    with caplog.at_level(logging.ERROR, logger="parasite_eggs.xai"):
        code = xai_module().run_cli(explain_args(tmp_path / "no_yolo.pt", baseline, data_yaml, tmp_path / "out"))
    assert code == 1
    assert "no_yolo.pt" in caplog.text


def test_explain_cli_with_a_malicious_baseline_returns_one_and_runs_no_code(cli_setup, tmp_path, caplog):
    data_yaml, _, yolo_weights = cli_setup
    marker = tmp_path / "ran"

    class Payload:
        def __reduce__(self):
            return (os.mkdir, (str(marker),))

    baseline = tmp_path / "evil.pt"
    torch.save(Payload(), baseline)
    with caplog.at_level(logging.ERROR, logger="parasite_eggs.xai"):
        code = xai_module().run_cli(explain_args(yolo_weights, baseline, data_yaml, tmp_path / "out"))
    assert code == 1
    assert "evil.pt" in caplog.text
    assert not marker.exists()


def test_explain_cli_with_a_class_mismatch_returns_one(cli_setup, tmp_path, caplog):
    data_yaml, _, yolo_weights = cli_setup
    baseline = tmp_path / "resnet.pt"
    real_checkpoint(baseline, ["p", "q", "r"])
    with caplog.at_level(logging.ERROR, logger="parasite_eggs.xai"):
        assert xai_module().run_cli(explain_args(yolo_weights, baseline, data_yaml, tmp_path / "out")) == 1
    assert caplog.records


def test_main_explain_with_a_missing_baseline_returns_one(cli_setup, tmp_path):
    data_yaml, _, yolo_weights = cli_setup
    argv = ["explain", "--weights", str(yolo_weights), "--baseline", str(tmp_path / "gone.pt"), "--data",
            str(data_yaml), "--device", "cpu", "--out", str(tmp_path / "out")]
    assert main(argv) == 1


# Scenario: Subcommand is registered
@pytest.mark.parametrize("subcommand", ["explain", "compare", "train-baseline", "evaluate-baseline"])
def test_help_lists_every_new_subcommand(capsys, subcommand):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert subcommand in capsys.readouterr().out
