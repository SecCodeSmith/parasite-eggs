"""Regression guards for dependency security fixes."""

from importlib.metadata import version

from packaging.version import Version

# GHSA-8g5g-8vmr-9782 (heap overflow in ImagingJpegDecode) and related decoder advisories are fixed
# in Pillow 13.0.0; every dataset, evaluation and challenge image is decoded through Pillow.
MIN_SAFE_PILLOW = Version("13.0.0")


def test_pillow_is_patched_against_jpeg_decoder_heap_overflow():
    assert Version(version("pillow")) >= MIN_SAFE_PILLOW
