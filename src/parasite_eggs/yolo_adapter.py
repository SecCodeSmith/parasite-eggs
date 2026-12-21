"""The only module (besides training) that talks to Ultralytics."""

from __future__ import annotations

import logging
import shutil
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from parasite_eggs import gpu
from parasite_eggs.detections import Detection, sort_by_confidence

logger = logging.getLogger("parasite_eggs.yolo_adapter")

SCORING_CONFIDENCE = 0.001
PREDICT_BATCH_SIZE = 16
PR_CURVE_PATTERN = "*PR_curve.png"  # Ultralytics 8.4.216 writes BoxPR_curve.png
SPEED_KEYS = ("preprocess", "inference", "postprocess")


@dataclass(frozen=True)
class DetectionScores:
    map50: float
    map50_95: float
    precision: float
    recall: float
    per_class: dict[str, dict[str, float]]
    speed_ms: dict[str, float]
    pr_curve_png: Path | None


class YoloDetector:
    def __init__(self, weights: Path, device: str = "0") -> None:
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {weights}")
        import ultralytics
        from ultralytics import YOLO

        ultralytics.settings.update({"sync": False})
        self._model = YOLO(str(weights))
        self._device = device
        # Val outputs (incl. the PR curve PNG that callers copy) live here until close().
        self._work_dir = Path(tempfile.mkdtemp(prefix="parasite_eggs_val_"))
        self._val_runs = 0

    def __enter__(self) -> YoloDetector:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        try:
            shutil.rmtree(self._work_dir)
        except FileNotFoundError:
            return
        except OSError as error:  # e.g. a Windows file lock; leftovers are harmless temp files
            logger.warning("Could not remove YOLO val work dir %s: %s", self._work_dir, error)

    def class_names(self) -> list[str]:
        names = self._model.names
        return [names[class_id] for class_id in sorted(names)]

    def device_name(self) -> str:
        return gpu.device_name(self._device)

    def predict(self, images: Sequence[Path], conf: float) -> dict[str, list[Detection]]:
        names = self.class_names()
        detections: dict[str, list[Detection]] = {}
        for batch in _batches([str(image) for image in images], PREDICT_BATCH_SIZE):
            results = self._model.predict(
                batch, conf=conf, device=self._device, verbose=False
            )
            for path, result in zip(batch, results, strict=True):
                detections[path] = _detections_of(result, names)
        return detections

    def predict_arrays(self, images: Sequence[np.ndarray], conf: float) -> list[list[Detection]]:
        names = self.class_names()
        detections: list[list[Detection]] = []
        for start in range(0, len(images), PREDICT_BATCH_SIZE):
            batch = [image[..., ::-1] for image in images[start : start + PREDICT_BATCH_SIZE]]
            results = self._model.predict(batch, conf=conf, device=self._device, verbose=False)
            detections.extend(_detections_of(result, names) for result in results)
        return detections

    def score(
        self, data_yaml: Path, split: str, image_list: Sequence[Path] | None = None
    ) -> DetectionScores:
        self._val_runs += 1
        with tempfile.TemporaryDirectory(prefix="parasite_eggs_list_") as scratch:
            data = Path(data_yaml)
            if image_list is not None:
                data = _restrict_to_images(data, split, image_list, Path(scratch))
            metrics = self._model.val(
                data=str(data),
                split=split,
                conf=SCORING_CONFIDENCE,
                plots=True,
                device=self._device,
                verbose=False,
                project=str(self._work_dir),
                name=f"val{self._val_runs}",
                exist_ok=True,
            )
        return _scores_from(metrics, self.class_names())


def _batches(items: list[str], size: int) -> Iterator[list[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _detections_of(result: Any, names: list[str]) -> list[Detection]:
    height, width = result.orig_shape
    boxes = result.boxes
    found = []
    for (x1, y1, x2, y2), class_id, confidence in zip(
        boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist(), strict=True
    ):
        class_id = int(class_id)
        found.append(
            Detection(
                x1=_clamp(x1, width),
                y1=_clamp(y1, height),
                x2=_clamp(x2, width),
                y2=_clamp(y2, height),
                class_id=class_id,
                species=names[class_id],
                confidence=min(max(float(confidence), 0.0), 1.0),
            )
        )
    return sort_by_confidence(found)


def _clamp(value: float, upper: float) -> float:
    return min(max(float(value), 0.0), float(upper))


def _restrict_to_images(
    data_yaml: Path, split: str, image_list: Sequence[Path], scratch: Path
) -> Path:
    list_file = scratch / "images.txt"
    list_file.write_text(
        "\n".join(str(Path(image).resolve()) for image in image_list) + "\n",
        encoding="utf-8",
    )
    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    config["path"] = str((data_yaml.parent / config.get("path", ".")).resolve())
    config[split] = str(list_file)
    restricted = scratch / "data.yaml"
    restricted.write_text(yaml.safe_dump(config), encoding="utf-8")
    return restricted


def _scores_from(metrics: Any, names: list[str]) -> DetectionScores:
    box = metrics.box
    per_class = {name: dict.fromkeys(("precision", "recall", "map50", "map50_95"), 0.0) for name in names}
    for position, class_id in enumerate(box.ap_class_index):
        precision, recall, map50, map50_95 = box.class_result(position)
        per_class[names[int(class_id)]] = {
            "precision": float(precision),
            "recall": float(recall),
            "map50": float(map50),
            "map50_95": float(map50_95),
        }
    curves = sorted(Path(metrics.save_dir).glob(PR_CURVE_PATTERN))
    return DetectionScores(
        map50=float(box.map50),
        map50_95=float(box.map),
        precision=float(box.mp),
        recall=float(box.mr),
        per_class=per_class,
        speed_ms={key: float(metrics.speed[key]) for key in SPEED_KEYS},
        pr_curve_png=curves[0] if curves else None,
    )
