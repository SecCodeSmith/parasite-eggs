"""Shared fixtures: synthetic Chula-ParasiteEgg-11 style COCO archives.

Only the fixtures ``make_coco_zip``, ``coco_zip`` and ``make_custom_coco_zip``
are meant to be used from other test modules; everything else here is private.

The archives mimic the real layout
``Chula-ParasiteEgg-11/Chula-ParasiteEgg-11/{labels.json,data/*.jpg}``.

Variant "ok" (named images, ``c<class>_<index>.jpg``):
* 20 images per class, 220 images, one regular box each, sizes 60-200 px;
* ``c00_00.jpg``  three boxes of class 0 (120x100);
* ``c01_00.jpg``  one box overhanging the right edge (100x80, [80,10,40,20]);
* ``c02_00.jpg``  a regular box plus [99.5,10,10,10] that is < 1 px after clipping (100x80);
* ``c03_00.jpg`` and ``c03_01.jpg``  byte-identical pair (64x64).
Expected totals: 223 annotations, 222 boxes written, 2 clipped, 1 dropped.
"""

import io
import json
import random
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

CLASS_NAMES: tuple[str, ...] = (
    "Ascaris lumbricoides",
    "Capillaria philippinensis",
    "Enterobius vermicularis",
    "Fasciolopsis buski",
    "Hookworm egg",
    "Hymenolepis diminuta",
    "Hymenolepis nana",
    "Opisthorchis viverrine",
    "Paragonimus spp",
    "Taenia spp. egg",
    "Trichuris trichiura",
)
IMAGES_PER_CLASS = 20
ARCHIVE_ROOT = "Chula-ParasiteEgg-11/Chula-ParasiteEgg-11"
LABELS_ENTRY = f"{ARCHIVE_ROOT}/labels.json"
DATA_DIR = f"{ARCHIVE_ROOT}/data"
UNKNOWN_CATEGORY_ID = 99
UNKNOWN_IMAGE_ID = 777

Box = tuple[Sequence[float], int]  # (COCO bbox [x, y, w, h], category id)
CustomImage = tuple[str, int, int, Sequence[Box]]  # (file_name, width, height, boxes)


def _jpeg_bytes(width: int, height: int, seed: int) -> bytes:
    rng = random.Random(seed)
    colour = tuple(rng.randrange(256) for _ in range(3))
    image = Image.new("RGB", (width, height), colour)
    draw = ImageDraw.Draw(image)
    for _ in range(3):
        x0, y0 = rng.randrange(width), rng.randrange(height)
        draw.rectangle([x0, y0, x0 + rng.randrange(1, 20), y0 + rng.randrange(1, 20)],
                       fill=tuple(rng.randrange(256) for _ in range(3)))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


class _Archive:
    """In-memory COCO content that variants can mutate before it is zipped."""

    def __init__(self) -> None:
        self.images: list[dict] = []
        self.annotations: list[dict] = []
        self.categories = [{"id": i, "name": name} for i, name in enumerate(CLASS_NAMES)]
        self.files: dict[str, bytes] = {}

    def add_image(self, file_name: str, width: int, height: int, boxes: Sequence[Box],
                  *, jpeg: bytes | None = None) -> None:
        image_id = len(self.images) + 1
        self.images.append({"id": image_id, "file_name": file_name, "width": width, "height": height})
        for bbox, category_id in boxes:
            self.annotations.append({
                "id": len(self.annotations) + 1, "image_id": image_id, "category_id": category_id,
                "bbox": list(bbox), "area": bbox[2] * bbox[3],
            })
        self.files[f"{DATA_DIR}/{file_name}"] = jpeg if jpeg is not None else _jpeg_bytes(width, height, image_id)

    def coco_json(self) -> bytes:
        return json.dumps({"images": self.images, "annotations": self.annotations,
                           "categories": self.categories}).encode()

    def write(self, path: Path, *, labels_entries: Sequence[str] = (LABELS_ENTRY,)) -> Path:
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
            for entry in labels_entries:
                archive.writestr(entry, self.coco_json())
            for entry, data in self.files.items():
                archive.writestr(entry, data)
        return path


def _regular_box(width: int, height: int, rng: random.Random) -> list[float]:
    box_w, box_h = rng.randrange(10, 31), rng.randrange(10, 31)
    return [float(rng.randrange(0, width - box_w)), float(rng.randrange(0, height - box_h)),
            float(box_w), float(box_h)]


def _ok_archive() -> _Archive:
    rng = random.Random(7)
    archive = _Archive()
    special = {
        "c00_00.jpg": (120, 100, [([10, 10, 20, 20], 0), ([50, 30, 25, 25], 0), ([80, 60, 15, 30], 0)]),
        "c01_00.jpg": (100, 80, [([80, 10, 40, 20], 1)]),
        "c02_00.jpg": (100, 80, [([10, 10, 20, 20], 2), ([99.5, 10, 10, 10], 2)]),
    }
    duplicate_jpeg = _jpeg_bytes(64, 64, seed=10_000)
    for category_id in range(len(CLASS_NAMES)):
        for index in range(IMAGES_PER_CLASS):
            name = f"c{category_id:02d}_{index:02d}.jpg"
            if name in special:
                width, height, boxes = special[name]
                archive.add_image(name, width, height, boxes)
            elif name in ("c03_00.jpg", "c03_01.jpg"):
                archive.add_image(name, 64, 64, [([10, 10, 20, 20], 3)], jpeg=duplicate_jpeg)
            else:
                width, height = rng.randrange(60, 201), rng.randrange(60, 201)
                archive.add_image(name, width, height, [(_regular_box(width, height, rng), category_id)])
    return archive


def _traversal(archive: _Archive) -> None:
    archive.images[0]["file_name"] = "../evil.jpg"


def _missing_image(archive: _Archive) -> None:
    del archive.files[f"{DATA_DIR}/c05_03.jpg"]


def _unknown_category(archive: _Archive) -> None:
    archive.annotations.append({"id": 9001, "image_id": 1, "category_id": UNKNOWN_CATEGORY_ID,
                                "bbox": [1, 1, 5, 5], "area": 25})


def _unknown_image(archive: _Archive) -> None:
    archive.annotations.append({"id": 9002, "image_id": UNKNOWN_IMAGE_ID, "category_id": 0,
                                "bbox": [1, 1, 5, 5], "area": 25})


def _gap_categories(archive: _Archive) -> None:
    archive.categories[-1]["id"] = len(CLASS_NAMES)  # ids 0..9 and 11


def _backslash_name(archive: _Archive) -> None:
    archive.images[0]["file_name"] = "sub\\evil.jpg"


def _empty_name(archive: _Archive) -> None:
    archive.images[0]["file_name"] = ""


_MUTATIONS: dict[str, Callable[[_Archive], object]] = {
    "ok": lambda archive: None,
    "traversal": _traversal,
    "missing_image": _missing_image,
    "unknown_category": _unknown_category,
    "unknown_image": _unknown_image,
    "gap_categories": _gap_categories,
    "backslash_name": _backslash_name,
    "empty_name": _empty_name,
    "no_labels": lambda archive: None,
    "two_labels": lambda archive: None,
}


def build_coco_zip(tmp_path: Path, variant: str = "ok") -> Path:
    if variant not in _MUTATIONS:
        raise ValueError(f"unknown fixture variant {variant!r}")
    archive = _ok_archive()
    _MUTATIONS[variant](archive)
    labels_entries: Sequence[str] = (LABELS_ENTRY,)
    if variant == "no_labels":
        labels_entries = (f"{ARCHIVE_ROOT}/annotations.json",)
    elif variant == "two_labels":
        labels_entries = (LABELS_ENTRY, "Other/labels.json")
    tmp_path.mkdir(parents=True, exist_ok=True)
    return archive.write(tmp_path / f"coco_{variant}.zip", labels_entries=labels_entries)


@pytest.fixture(scope="session")
def make_coco_zip() -> Callable[..., Path]:
    """Factory ``make_coco_zip(tmp_path, *, variant="ok") -> Path``."""

    def factory(tmp_path: Path, *, variant: str = "ok") -> Path:
        return build_coco_zip(tmp_path, variant)

    return factory


@pytest.fixture
def coco_zip(tmp_path: Path, make_coco_zip: Callable[..., Path]) -> Path:
    return make_coco_zip(tmp_path / "archive", variant="ok")


@pytest.fixture(scope="session")
def make_custom_coco_zip() -> Callable[..., Path]:
    """Factory for tiny archives: ``(tmp_path, images, name="custom.zip") -> Path``."""

    def factory(tmp_path: Path, images: Sequence[CustomImage], name: str = "custom.zip") -> Path:
        archive = _Archive()
        for file_name, width, height, boxes in images:
            archive.add_image(file_name, width, height, boxes)
        tmp_path.mkdir(parents=True, exist_ok=True)
        return archive.write(tmp_path / name)

    return factory


# --- tiny classification dataset, tiny network, loader fakes (add-variants-baseline-xai) ---------

TINY_BACKGROUND = (30, 30, 30)
TINY_BOX = (0.5, 0.5, 0.5, 0.5)  # centred YOLO box (cx, cy, w, h) of every tiny image
TINY_SOURCE_RESOLUTIONS = ("1280x960", "1600x1200")  # manifest resolution of even / odd image indices


class TinyPalette:
    """Colours of the tiny dataset: a square of ``colour_of(class_id)`` on ``TINY_BACKGROUND``."""

    background = TINY_BACKGROUND
    box = TINY_BOX
    red_base = 160
    red_step = 30

    @classmethod
    def colour_of(cls, class_id: int) -> tuple[int, int, int]:
        return (cls.red_base + cls.red_step * class_id, 100, 100)

    @classmethod
    def class_of_red(cls, red: float) -> int:
        return round((red - cls.red_base) / cls.red_step)


@pytest.fixture(scope="session")
def tiny_palette() -> type[TinyPalette]:
    return TinyPalette


def _write_tiny_dataset(root: Path, n_classes: int, per_split: Sequence[int], size: tuple[int, int]) -> Path:
    width, height = size
    manifest_rows = []
    for split, count in zip(("train", "val", "test"), per_split, strict=True):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for index in range(count):
            class_id = index % n_classes
            name = f"{split}_{index:02d}.png"
            image = Image.new("RGB", (width, height), TINY_BACKGROUND)
            ImageDraw.Draw(image).rectangle(
                [width // 4, height // 4, width - width // 4 - 1, height - height // 4 - 1],
                fill=TinyPalette.colour_of(class_id),
            )
            image.save(root / "images" / split / name)
            cx, cy, w, h = TINY_BOX
            (root / "labels" / split / f"{Path(name).stem}.txt").write_text(
                f"{class_id} {cx} {cy} {w} {h}\n", encoding="utf-8"
            )
            source_width, source_height = TINY_SOURCE_RESOLUTIONS[index % 2].split("x")
            manifest_rows.append(
                f"{name},{split},{source_width},{source_height},{width},{height},{class_id},{'0' * 64}"
            )
    (root / "manifest.csv").write_text(
        "file_name,split,source_width,source_height,width,height,class_ids,sha256\n"
        + "\n".join(manifest_rows) + "\n",
        encoding="utf-8",
    )
    names = "\n".join(f"  - species_{class_id}" for class_id in range(n_classes))
    data_yaml = root / "dataset.yaml"
    data_yaml.write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"nc: {n_classes}\nnames:\n{names}\n",
        encoding="utf-8",
    )
    return data_yaml


@pytest.fixture(scope="session")
def make_tiny_dataset() -> Callable[..., Path]:
    """Factory ``(tmp_path, *, n_classes=4, per_split=(4, 2, 2), size=(64, 48)) -> dataset.yaml``.

    Image ``<split>_<index:02d>.png`` (size = width, height) has class ``index % n_classes`` and one centred
    box; names are ``species_<k>``; even indices claim source resolution 1280x960, odd ones 1600x1200.
    """

    def factory(tmp_path: Path, *, n_classes: int = 4, per_split: Sequence[int] = (4, 2, 2),
                size: tuple[int, int] = (64, 48)) -> Path:
        return _write_tiny_dataset(tmp_path / "tiny", n_classes, per_split, size)

    return factory


@pytest.fixture(scope="session")
def add_empty_label() -> Callable[[Path, str], Path]:
    """Factory ``(dataset_yaml, split) -> blanked label file`` (the first label file by name)."""

    def factory(dataset_yaml: Path, split: str) -> Path:
        label = sorted((dataset_yaml.parent / "labels" / split).glob("*.txt"))[0]
        label.write_text("", encoding="utf-8")
        return label

    return factory


@pytest.fixture(scope="session")
def tiny_net_factory():
    """A ``ModelFactory`` ``(config, n_classes) -> TinyNet``; TinyNet has ``layer4`` (Conv2d + ReLU), GAP, Linear."""
    import torch

    class TinyNet(torch.nn.Module):
        def __init__(self, n_classes: int) -> None:
            super().__init__()
            self.layer4 = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.ReLU())
            self.pool = torch.nn.AdaptiveAvgPool2d(1)
            self.fc = torch.nn.Linear(4, n_classes)

        def forward(self, x):
            return self.fc(self.pool(self.layer4(x)).flatten(1))

    def factory(_config, n_classes: int) -> torch.nn.Module:
        torch.manual_seed(0)
        return TinyNet(n_classes)

    return factory


@pytest.fixture(scope="session")
def tiny_loader_factory():
    """A ``LoaderFactory`` ``(config, split) -> list of (images, labels)`` batches; plain lists, no ``.dataset``."""
    import torch

    batches_per_split = {"train": 3, "val": 2}

    def factory(config, split: str):
        generator = torch.Generator().manual_seed(7)
        batches = []
        for _ in range(batches_per_split.get(split, 2)):
            images = torch.randn(4, 3, config.imgsz, config.imgsz, generator=generator)
            labels = torch.randint(0, 3, (4,), generator=generator)
            batches.append((images, labels))
        return batches

    return factory
