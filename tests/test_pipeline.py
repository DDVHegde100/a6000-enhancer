"""Smoke tests for the processing pipeline."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

from a6000_enhancer.pipeline import DevelopOptions, preview_pair, process_image
from a6000_enhancer.presets import list_presets


def _make_test_jpeg(path: Path, size: int = 256) -> None:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    r = x / size
    g = y / size
    b = 1.0 - (x + y) / (2 * size)
    rgb = np.stack([r, g, b], axis=-1)
    rgb8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def test_all_presets() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        input_jpg = tmp_path / "test_photo.jpg"
        output_dir = tmp_path / "output"
        _make_test_jpeg(input_jpg)

        for preset in list_presets():
            result = process_image(
                input_jpg,
                output_dir,
                preset_name=preset,
                options=DevelopOptions(write_xmp=True),
            )
            assert result.tiff_path.exists(), f"Missing TIFF for preset {preset}"
            assert result.preview_path and result.preview_path.exists()
            assert result.xmp_path and result.xmp_path.exists()


def test_preview_pair() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        input_jpg = tmp_path / "test_photo.jpg"
        _make_test_jpeg(input_jpg)
        before, after = preview_pair(input_jpg, preset_name="ethereal_glow", max_size=128)
        assert before.shape == after.shape
        assert before.shape[0] <= 128 or before.shape[1] <= 128


def test_strength_scaling() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        input_jpg = tmp_path / "test_photo.jpg"
        _make_test_jpeg(input_jpg, size=64)
        full_before, full_after = preview_pair(
            input_jpg, preset_name="ethereal_glow", options=DevelopOptions(strength=1.0), max_size=64
        )
        low_before, low_after = preview_pair(
            input_jpg, preset_name="ethereal_glow", options=DevelopOptions(strength=0.2), max_size=64
        )
        diff_full = np.mean(np.abs(full_after - full_before))
        diff_low = np.mean(np.abs(low_after - low_before))
        assert diff_low < diff_full


if __name__ == "__main__":
    test_all_presets()
    test_preview_pair()
    test_strength_scaling()
    print("All tests passed.")
