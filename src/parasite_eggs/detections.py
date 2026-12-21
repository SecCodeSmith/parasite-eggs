"""Detection value object and image-level (one species per image) metrics, shared by every detector."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

NO_DETECTION: int = -1
NO_DETECTION_LABEL = "no detection"
DEFAULT_CONF_THRESHOLD = 0.25


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    species: str
    confidence: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(
                f"box corners are inverted: ({self.x1}, {self.y1}) to ({self.x2}, {self.y2})"
            )


def sort_by_confidence(detections: Iterable[Detection]) -> list[Detection]:
    """Return the detections ordered from the most to the least confident."""
    return sorted(detections, key=lambda detection: detection.confidence, reverse=True)


def image_prediction(
    detections: Iterable[Detection], conf_threshold: float = DEFAULT_CONF_THRESHOLD
) -> int:
    """Species of the most confident detection reaching the threshold, else NO_DETECTION."""
    confident = [d for d in detections if d.confidence >= conf_threshold]
    if not confident:
        return NO_DETECTION
    return max(confident, key=lambda detection: detection.confidence).class_id


@dataclass(frozen=True)
class ImageLevelMetrics:
    accuracy: float
    macro_f1: float
    no_detection_rate: float
    per_class: dict[str, dict[str, float]]
    confusion: list[list[int]]
    labels: list[str]


def image_level_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], class_names: Sequence[str]
) -> ImageLevelMetrics:
    """Score one predicted species per image; NO_DETECTION counts as a wrong prediction."""
    truth, predicted = _validated_arrays(y_true, y_pred, len(class_names))
    class_ids = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=class_ids, zero_division=0
    )
    full_confusion = confusion_matrix(truth, predicted, labels=[*class_ids, NO_DETECTION])
    return ImageLevelMetrics(
        accuracy=float(np.mean(truth == predicted)),
        macro_f1=float(np.mean(f1)),
        no_detection_rate=float(np.mean(predicted == NO_DETECTION)),
        per_class={
            name: {
                "precision": float(precision[class_id]),
                "recall": float(recall[class_id]),
                "f1": float(f1[class_id]),
                "support": int(support[class_id]),
            }
            for class_id, name in enumerate(class_names)
        },
        confusion=full_confusion[: len(class_names)].tolist(),
        labels=[*class_names, NO_DETECTION_LABEL],
    )


def _validated_arrays(
    y_true: Sequence[int], y_pred: Sequence[int], n_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    if len(y_true) == 0:
        raise ValueError("image-level metrics need at least one image")
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true has {len(y_true)} items but y_pred has {len(y_pred)}")
    truth, predicted = np.asarray(y_true), np.asarray(y_pred)
    if ((truth < 0) | (truth >= n_classes)).any():
        raise ValueError(f"ground-truth class ids must be in 0..{n_classes - 1}")
    if ((predicted < NO_DETECTION) | (predicted >= n_classes)).any():
        raise ValueError(f"predicted class ids must be {NO_DETECTION} or in 0..{n_classes - 1}")
    return truth, predicted
