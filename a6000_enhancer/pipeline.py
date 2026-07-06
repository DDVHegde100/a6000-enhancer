"""End-to-end processing pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from a6000_enhancer.denoise import apply_iso_denoise
from a6000_enhancer.effects import apply_effects, linear_to_srgb
from a6000_enhancer.metadata import ImageMetadata, read_metadata
from a6000_enhancer.presets import get_preset, load_preset_file, scale_preset
from a6000_enhancer.profiles.a6000_kit import apply_a6000_base
from a6000_enhancer.raw_io import export_jpeg_preview, export_tiff16, load_rgb
from a6000_enhancer.xmp import write_lightroom_sidecar


@dataclass
class DevelopOptions:
    strength: float = 1.0
    denoise: bool = True
    denoise_strength: float | None = None
    write_preview: bool = True
    write_xmp: bool = False


@dataclass
class ProcessResult:
    input_path: Path
    tiff_path: Path
    preview_path: Path | None
    xmp_path: Path | None
    metadata: ImageMetadata


def _resolve_preset(preset_name: str | None, preset_file: Path | None) -> tuple[dict, str]:
    if preset_file is not None:
        preset = load_preset_file(preset_file)
        label = preset.get("name", preset_file.stem)
        return preset, str(label)
    assert preset_name is not None
    return get_preset(preset_name), preset_name


def develop_rgb(
    rgb: np.ndarray,
    preset: dict,
    metadata: ImageMetadata,
    options: DevelopOptions,
) -> np.ndarray:
    scaled = scale_preset(preset, options.strength)
    out = apply_a6000_base(rgb, **scaled["base"])

    denoise_cfg = scaled.get("denoise", {})
    if options.denoise and denoise_cfg.get("enabled", True):
        strength_arg: float | None = options.denoise_strength
        if strength_arg is None:
            strength_arg = denoise_cfg.get("strength_override")
            if strength_arg is not None:
                strength_arg = float(strength_arg)
            elif denoise_cfg.get("auto", True):
                strength_arg = None
            else:
                strength_arg = 0.4
        out = apply_iso_denoise(out, metadata.iso, strength=strength_arg)

    out = apply_effects(out, scaled.get("effects", {}))
    return linear_to_srgb(np.clip(out, 0.0, None))


def preview_pair(
    input_path: Path,
    preset_name: str | None = "ethereal_glow",
    preset_file: Path | None = None,
    *,
    max_size: int = 900,
    options: DevelopOptions | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return downscaled before/after RGB float32 [0,1] for GUI preview."""
    opts = options or DevelopOptions()
    preset, _ = _resolve_preset(preset_name, preset_file)
    rgb = load_rgb(input_path)
    meta = read_metadata(input_path)

    before = linear_to_srgb(np.clip(rgb, 0.0, None))
    after = develop_rgb(rgb, preset, meta, opts)

    return _downscale(before, max_size), _downscale(after, max_size)


def process_image(
    input_path: Path,
    output_dir: Path,
    preset_name: str | None = "ethereal_glow",
    preset_file: Path | None = None,
    options: DevelopOptions | None = None,
) -> ProcessResult:
    opts = options or DevelopOptions()
    preset, label = _resolve_preset(preset_name, preset_file)
    safe_label = label.lower().replace(" ", "_").replace("-", "_")

    rgb = load_rgb(input_path)
    meta = read_metadata(input_path)
    output = develop_rgb(rgb, preset, meta, opts)

    stem = input_path.stem
    tiff_path = output_dir / f"{stem}_{safe_label}.tif"
    export_tiff16(output, tiff_path)

    preview_path = None
    if opts.write_preview:
        preview_path = output_dir / f"{stem}_{safe_label}_preview.jpg"
        export_jpeg_preview(output, preview_path)

    xmp_path = None
    if opts.write_xmp:
        xmp_path = output_dir / f"{stem}_{safe_label}.xmp"
        write_lightroom_sidecar(xmp_path, preset_name=label, metadata=meta)

    return ProcessResult(
        input_path=input_path,
        tiff_path=tiff_path,
        preview_path=preview_path,
        xmp_path=xmp_path,
        metadata=meta,
    )


def process_batch(
    input_paths: list[Path],
    output_dir: Path,
    preset_name: str | None = "ethereal_glow",
    preset_file: Path | None = None,
    options: DevelopOptions | None = None,
) -> list[ProcessResult]:
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        process_image(path, output_dir, preset_name, preset_file, options)
        for path in input_paths
    ]


def _downscale(rgb: np.ndarray, max_size: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = min(1.0, max_size / max(h, w))
    if scale >= 1.0:
        return rgb
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
