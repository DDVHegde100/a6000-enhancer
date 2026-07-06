"""ISO-aware noise reduction tuned for Sony a6000 APS-C sensor."""

from __future__ import annotations

import cv2
import numpy as np

from a6000_enhancer.effects import linear_to_srgb, srgb_to_linear


# a6000 usable ISO range; noise ramps noticeably above 3200.
A6000_ISO_STOPS = {
    100: 0.0,
    200: 0.0,
    400: 0.05,
    800: 0.12,
    1600: 0.22,
    3200: 0.38,
    6400: 0.55,
    12800: 0.72,
    25600: 0.85,
}


def iso_to_strength(iso: int | None, manual_strength: float | None = None) -> float:
    if manual_strength is not None:
        return float(np.clip(manual_strength, 0.0, 1.0))
    if iso is None or iso <= 400:
        return 0.0
    keys = sorted(A6000_ISO_STOPS.keys())
    if iso <= keys[0]:
        return A6000_ISO_STOPS[keys[0]]
    if iso >= keys[-1]:
        return A6000_ISO_STOPS[keys[-1]]
    for lo, hi in zip(keys, keys[1:]):
        if lo <= iso <= hi:
            t = (iso - lo) / (hi - lo)
            return A6000_ISO_STOPS[lo] + t * (A6000_ISO_STOPS[hi] - A6000_ISO_STOPS[lo])
    return 0.0


def apply_iso_denoise(
    rgb_linear: np.ndarray,
    iso: int | None,
    *,
    strength: float | None = None,
    preserve_detail: float = 0.65,
) -> np.ndarray:
    """Denoise in display space; strength scales with ISO on a6000."""
    amount = iso_to_strength(iso, strength)
    if amount <= 0.01:
        return rgb_linear

    display = linear_to_srgb(np.clip(rgb_linear, 0.0, None))
    rgb8 = (np.clip(display, 0.0, 1.0) * 255.0).astype(np.uint8)

    if amount < 0.35:
        # Light bilateral — fast, good for ISO 800–1600
        d = int(5 + amount * 12)
        sigma_color = 20 + amount * 60
        sigma_space = 4 + amount * 8
        denoised = cv2.bilateralFilter(rgb8, d=d | 1, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    else:
        # Stronger nl-means for high ISO
        h = 4 + amount * 14
        h_color = h * 0.85
        denoised = cv2.fastNlMeansDenoisingColored(rgb8, None, h, h_color, 7, 21)

    blend = amount * preserve_detail + (1.0 - preserve_detail) * amount
    blend = np.clip(blend, 0.0, 1.0)
    out8 = cv2.addWeighted(rgb8, 1.0 - blend, denoised, blend, 0)
    out_display = out8.astype(np.float32) / 255.0
    return srgb_to_linear(np.clip(out_display, 0.0, 1.0))
