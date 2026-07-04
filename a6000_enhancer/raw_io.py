"""Load and save image files (RAW, JPEG, TIFF)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import rawpy
import tifffile

RAW_EXTENSIONS = {".arw", ".ARW", ".dng", ".DNG", ".nef", ".NEF", ".cr2", ".CR2"}
JPEG_EXTENSIONS = {".jpg", ".jpeg", ".JPG", ".JPEG"}
TIFF_EXTENSIONS = {".tif", ".tiff", ".TIF", ".TIFF"}
SUPPORTED_EXTENSIONS = RAW_EXTENSIONS | JPEG_EXTENSIONS | TIFF_EXTENSIONS


def is_raw(path: Path) -> bool:
    return path.suffix in RAW_EXTENSIONS


def discover_images(path: Path) -> list[Path]:
    if path.is_file():
        if path.suffix in SUPPORTED_EXTENSIONS:
            return [path]
        raise ValueError(f"Unsupported file type: {path.suffix}")

    files = [
        p
        for p in sorted(path.iterdir())
        if p.is_file() and p.suffix in SUPPORTED_EXTENSIONS
    ]
    if not files:
        raise ValueError(f"No supported images found in {path}")
    return files


def load_raw_linear(path: Path) -> np.ndarray:
    """Decode RAW to linear float32 RGB in [0, ~1+]."""
    with rawpy.imread(str(path)) as raw:
        rgb16 = raw.postprocess(
            use_camera_wb=True,
            use_auto_wb=False,
            no_auto_bright=True,
            output_bps=16,
            gamma=(1, 1),
            user_flip=0,
            bright=1.0,
            highlight_mode=rawpy.HighlightMode.Blend,
            output_color=rawpy.ColorSpace.sRGB,
        )
    return rgb16.astype(np.float32) / 65535.0


def load_rgb(path: Path) -> np.ndarray:
    """Load any supported image as float32 RGB in [0, 1]."""
    if is_raw(path):
        return load_raw_linear(path)

    if path.suffix in TIFF_EXTENSIONS:
        arr = tifffile.imread(str(path))
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype == np.uint16:
            return arr.astype(np.float32) / 65535.0
        if arr.dtype == np.uint8:
            return arr.astype(np.float32) / 255.0
        return np.clip(arr.astype(np.float32), 0.0, 1.0)

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def export_tiff16(rgb: np.ndarray, path: Path) -> None:
    """Export float RGB [0,1] as 16-bit TIFF for Lightroom."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(rgb, 0.0, 1.0)
    rgb16 = (clipped * 65535.0 + 0.5).astype(np.uint16)
    tifffile.imwrite(
        str(path),
        rgb16,
        photometric="rgb",
        compression="zlib",
    )


def export_jpeg_preview(rgb: np.ndarray, path: Path, quality: int = 92) -> None:
    """Optional quick preview alongside TIFF export."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(rgb, 0.0, 1.0)
    rgb8 = (clipped * 255.0 + 0.5).astype(np.uint8)
    bgr = cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
