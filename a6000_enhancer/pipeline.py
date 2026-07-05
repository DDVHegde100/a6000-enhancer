"""End-to-end processing pipeline."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from a6000_enhancer.effects import apply_effects, linear_to_srgb
from a6000_enhancer.presets import get_preset
from a6000_enhancer.profiles.a6000_kit import apply_a6000_base
from a6000_enhancer.raw_io import export_jpeg_preview, export_tiff16, load_rgb

@dataclass
class ProcessResult:
    input_path: Path
    tiff_path: Path
    preview_path: Path | None

def process_image(input_path, output_dir, preset_name="ethereal_glow", *, write_preview=True):
    preset = get_preset(preset_name)
    rgb = load_rgb(input_path)
    developed = apply_a6000_base(rgb, **preset["base"])
    styled = apply_effects(developed, preset.get("effects", {}))
    output = linear_to_srgb(np.clip(styled, 0.0, None))
    stem = input_path.stem
    tiff_path = output_dir / f"{stem}_{preset_name}.tif"
    export_tiff16(output, tiff_path)
    preview_path = None
    if write_preview:
        preview_path = output_dir / f"{stem}_{preset_name}_preview.jpg"
        export_jpeg_preview(output, preview_path)
    return ProcessResult(input_path=input_path, tiff_path=tiff_path, preview_path=preview_path)

def process_batch(input_paths, output_dir, preset_name="ethereal_glow", *, write_preview=True):
    output_dir.mkdir(parents=True, exist_ok=True)
    return [process_image(p, output_dir, preset_name, write_preview=write_preview) for p in input_paths]
