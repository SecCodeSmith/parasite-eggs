"""Tests for parasite_eggs.detections (contract section 5): Detection, image-level prediction and metrics."""

import dataclasses

import pytest

from parasite_eggs.detections import (
    NO_DETECTION,
    NO_DETECTION_LABEL,
    Detection,
    ImageLevelMetrics,
    image_level_metrics,
    image_prediction,
    sort_by_confidence,
)

CLASS_NAMES = ["a", "b", "c"]


def make_detection(class_id: int = 0, confidence: float = 0.9) -> Detection:
    return Detection(
        x1=1.0, y1=2.0, x2=30.0, y2=40.0, class_id=class_id, species=CLASS_NAMES[class_id], confidence=confidence
    )


class TestDetectionValidation:
    @pytest.mark.parametrize("confidence", [-0.01, 1.01, 5.0, -1.0])
    def test_confidence_outside_unit_interval_is_rejected(self, confidence):
        with pytest.raises(ValueError):
            make_detection(confidence=confidence)

    @pytest.mark.parametrize("confidence", [0.0, 0.5, 1.0])
    def test_confidence_on_the_interval_edges_is_accepted(self, confidence):
        assert make_detection(confidence=confidence).confidence == confidence

    @pytest.mark.parametrize(
        "box",
        [(10.0, 0.0, 5.0, 10.0), (0.0, 10.0, 10.0, 5.0)],
        ids=["x2_before_x1", "y2_before_y1"],
    )
    def test_inverted_box_is_rejected(self, box):
        x1, y1, x2, y2 = box
        with pytest.raises(ValueError):
            Detection(x1=x1, y1=y1, x2=x2, y2=y2, class_id=0, species="a", confidence=0.5)

    def test_detection_is_frozen(self):
        detection = make_detection()
        with pytest.raises(dataclasses.FrozenInstanceError):
            detection.confidence = 0.1  # type: ignore[misc]


class TestSortByConfidence:
    def test_highest_confidence_first(self):
        low, mid, high = make_detection(0, 0.2), make_detection(1, 0.5), make_detection(2, 0.9)
        assert sort_by_confidence([mid, low, high]) == [high, mid, low]

    def test_empty_input_gives_empty_list(self):
        assert sort_by_confidence([]) == []

    def test_accepts_any_iterable(self):
        low, high = make_detection(0, 0.2), make_detection(1, 0.9)
        assert sort_by_confidence(iter([low, high])) == [high, low]


class TestImagePrediction:
    def test_top_detection_above_threshold_wins(self):
        detections = [make_detection(0, 0.4), make_detection(2, 0.8), make_detection(1, 0.6)]
        assert image_prediction(detections, conf_threshold=0.25) == 2

    def test_all_detections_below_threshold_give_no_detection(self):
        detections = [make_detection(0, 0.1), make_detection(1, 0.2)]
        assert image_prediction(detections, conf_threshold=0.25) == NO_DETECTION

    def test_empty_detection_list_gives_no_detection(self):
        assert image_prediction([]) == NO_DETECTION

    def test_threshold_boundary_is_inclusive(self):
        assert image_prediction([make_detection(1, 0.25)], conf_threshold=0.25) == 1

    def test_default_threshold_is_025(self):
        assert image_prediction([make_detection(1, 0.24)]) == NO_DETECTION
        assert image_prediction([make_detection(1, 0.26)]) == 1

    def test_no_detection_constant_is_minus_one(self):
        assert NO_DETECTION == -1
        assert NO_DETECTION_LABEL == "no detection"


class TestImageLevelMetrics:
    def test_metric_computation_is_correct(self):
        metrics = image_level_metrics([0, 1, 2, 0], [0, 1, 2, 1], CLASS_NAMES)
        assert metrics.accuracy == pytest.approx(0.75)

    def test_macro_f1_matches_hand_computed_value(self):
        # class a: P=1 R=1/2 F1=2/3; class b: P=2/3 R=1 F1=4/5; class c: P=1 R=1/2 F1=2/3
        y_true = [0, 0, 1, 1, 2, 2]
        y_pred = [0, 1, 1, 1, 2, NO_DETECTION]
        metrics = image_level_metrics(y_true, y_pred, CLASS_NAMES)
        assert metrics.macro_f1 == pytest.approx((2 / 3 + 4 / 5 + 2 / 3) / 3)
        assert metrics.accuracy == pytest.approx(4 / 6)

    def test_per_class_precision_recall_f1_support(self):
        y_true = [0, 0, 1, 1, 2, 2]
        y_pred = [0, 1, 1, 1, 2, NO_DETECTION]
        per_class = image_level_metrics(y_true, y_pred, CLASS_NAMES).per_class
        assert set(per_class) == set(CLASS_NAMES)
        for scores in per_class.values():
            assert set(scores) == {"precision", "recall", "f1", "support"}
        assert per_class["b"]["precision"] == pytest.approx(2 / 3)
        assert per_class["b"]["recall"] == pytest.approx(1.0)
        assert per_class["b"]["f1"] == pytest.approx(4 / 5)
        assert per_class["a"]["recall"] == pytest.approx(0.5)
        assert [per_class[name]["support"] for name in CLASS_NAMES] == [2, 2, 2]

    def test_no_detection_rate_is_share_of_unpredicted_images(self):
        metrics = image_level_metrics([0, 1, 2, 0], [0, NO_DETECTION, NO_DETECTION, 0], CLASS_NAMES)
        assert metrics.no_detection_rate == pytest.approx(0.5)
        assert metrics.accuracy == pytest.approx(0.5)

    def test_confusion_has_no_detection_column_last(self):
        y_true = [0, 0, 1, 1, 2, 2]
        y_pred = [0, 1, 1, 1, 2, NO_DETECTION]
        metrics = image_level_metrics(y_true, y_pred, CLASS_NAMES)
        assert metrics.confusion == [[1, 1, 0, 0], [0, 2, 0, 0], [0, 0, 1, 1]]

    def test_confusion_shape_is_classes_by_classes_plus_one(self):
        metrics = image_level_metrics([0], [NO_DETECTION], CLASS_NAMES)
        assert len(metrics.confusion) == len(CLASS_NAMES)
        assert all(len(row) == len(CLASS_NAMES) + 1 for row in metrics.confusion)

    def test_labels_end_with_no_detection(self):
        metrics = image_level_metrics([0], [0], CLASS_NAMES)
        assert metrics.labels == [*CLASS_NAMES, NO_DETECTION_LABEL]

    def test_class_without_samples_scores_zero_instead_of_failing(self):
        metrics = image_level_metrics([0, 0], [0, 0], CLASS_NAMES)
        assert metrics.per_class["c"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
        assert metrics.macro_f1 == pytest.approx(1 / 3)

    def test_all_wrong_gives_zero_accuracy(self):
        metrics = image_level_metrics([0, 1], [1, NO_DETECTION], CLASS_NAMES)
        assert metrics.accuracy == 0.0
        assert metrics.macro_f1 == 0.0

    @pytest.mark.parametrize("y_true,y_pred", [([], [])])
    def test_empty_input_is_rejected(self, y_true, y_pred):
        with pytest.raises(ValueError):
            image_level_metrics(y_true, y_pred, CLASS_NAMES)

    def test_result_is_an_image_level_metrics_value(self):
        assert isinstance(image_level_metrics([0], [0], CLASS_NAMES), ImageLevelMetrics)
