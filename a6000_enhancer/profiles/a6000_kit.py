"""Sony a6000 + 16-50mm kit lens tuning."""

from __future__ import annotations

import cv2
import numpy as np

KIT_LENS_VIGNETTE_STRENGTH = 0.18


def apply_exposure(rgb: np.ndarray, stops: float) -> np.ndarray:
    if stops == 0.0:
        return rgb
    return rgb * (2.0**stops)


def apply_shadow_lift(rgb: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0.0:
        return rgb
    lum = _luminance(rgb)
    shadow_mask = np.clip(1.0 - lum * 2.5, 0.0, 1.0) ** 1.5
    lift = amount * shadow_mask[..., None]
    return rgb + lift * (1.0 - rgb)


def apply_highlight_recovery(rgb: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0.0:
        return rgb
    lum = _luminance(rgb)
    hi_mask = np.clip((lum - 0.75) / 0.25, 0.0, 1.0) ** 2.0
    compressed = 0.75 + (np.clip(lum, 0.0, 1.0) - 0.75) * (1.0 - amount * 0.65)
    scale = np.divide(
        compressed,
        np.maximum(lum, 1e-6),
        out=np.ones_like(lum),
        where=lum > 1e-6,
    )
    result = rgb * (1.0 - hi_mask[..., None] + hi_mask[..., None] * scale[..., None])
    return np.clip(result, 0.0, None)


def apply_contrast(rgb: np.ndarray, amount: float) -> np.ndarray:
    if amount == 0.0:
        return rgb
    pivot = 0.18
    factor = 1.0 + amount
    return np.clip((rgb - pivot) * factor + pivot, 0.0, None)


def apply_saturation(rgb: np.ndarray, amount: float) -> np.ndarray:
    if amount == 0.0:
        return rgb
    lum = _luminance(rgb)[..., None]
    return np.clip(lum + (rgb - lum) * (1.0 + amount), 0.0, None)


def apply_clarity(rgb: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0.0:
        return rgb
    blur = cv2.GaussianBlur(rgb, (0, 0), sigmaX=2.5)
    detail = rgb - blur
    return np.clip(rgb + detail * amount, 0.0, None)


def apply_kit_lens_vignette_correction(rgb: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0.0:
        return rgb
    h, w = rgb.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    radius = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    max_r = np.sqrt(cx**2 + cy**2)
    falloff = (radius / max_r) ** 2
    gain = 1.0 + strength * falloff
    return np.clip(rgb * gain[..., None], 0.0, None)


def apply_a6000_base(
    rgb: np.ndarray,
    *,
    exposure_stops: float = 0.0,
    shadow_lift: float = 0.0,
    highlight_recovery: float = 0.0,
    contrast: float = 0.0,
    saturation: float = 0.0,
    clarity: float = 0.0,
    lens_vignette_correction: float = KIT_LENS_VIGNETTE_STRENGTH,
) -> np.ndarray:
    out = rgb.copy()
    out = apply_exposure(out, exposure_stops)
    out = apply_shadow_lift(out, shadow_lift)
    out = apply_highlight_recovery(out, highlight_recovery)
    out = apply_kit_lens_vignette_correction(out, lens_vignette_correction)
    out = apply_contrast(out, contrast)
    out = apply_saturation(out, saturation)
    out = apply_clarity(out, clarity)
    return out


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
