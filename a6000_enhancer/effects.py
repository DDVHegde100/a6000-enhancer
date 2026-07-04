"""Creative effects: Orton glow, bloom, split toning, soft haze."""

from __future__ import annotations

import cv2
import numpy as np


def blend_screen(base: np.ndarray, layer: np.ndarray, opacity: float) -> np.ndarray:
    out = 1.0 - (1.0 - base) * (1.0 - layer)
    return base * (1.0 - opacity) + out * opacity


def blend_soft_light(base: np.ndarray, layer: np.ndarray, opacity: float) -> np.ndarray:
    d = np.where(
        layer <= 0.5,
        2.0 * base * layer + base**2 * (1.0 - 2.0 * layer),
        2.0 * base * (1.0 - layer) + np.sqrt(np.clip(base, 0.0, 1.0)) * (2.0 * layer - 1.0),
    )
    return base * (1.0 - opacity) + d * opacity


def orton_glow(
    rgb: np.ndarray,
    *,
    blur_sigma: float = 28.0,
    opacity: float = 0.45,
    blend_mode: str = "screen",
) -> np.ndarray:
    if opacity <= 0.0:
        return rgb
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=blur_sigma)
    if blend_mode == "soft_light":
        return blend_soft_light(rgb, blurred, opacity)
    return blend_screen(rgb, blurred, opacity)


def highlight_bloom(
    rgb: np.ndarray,
    *,
    threshold: float = 0.72,
    blur_sigma: float = 18.0,
    intensity: float = 0.35,
) -> np.ndarray:
    if intensity <= 0.0:
        return rgb
    lum = _luminance(rgb)
    mask = np.clip((lum - threshold) / max(1.0 - threshold, 1e-6), 0.0, 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=blur_sigma * 0.5)
    bloom_layer = cv2.GaussianBlur(rgb * mask[..., None], (0, 0), sigmaX=blur_sigma)
    return np.clip(rgb + bloom_layer * intensity, 0.0, None)


def split_tone(
    rgb: np.ndarray,
    *,
    shadow_rgb: tuple[float, float, float] = (0.02, 0.04, 0.10),
    highlight_rgb: tuple[float, float, float] = (1.0, 0.92, 0.78),
    balance: float = 0.0,
    strength: float = 0.25,
) -> np.ndarray:
    if strength <= 0.0:
        return rgb
    lum = _luminance(rgb)
    split = 0.5 + balance * 0.25
    shadow_w = np.clip(1.0 - lum / split, 0.0, 1.0)
    hi_w = np.clip((lum - split) / max(1.0 - split, 1e-6), 0.0, 1.0)
    shadow_tint = np.array(shadow_rgb, dtype=np.float32)
    hi_tint = np.array(highlight_rgb, dtype=np.float32)
    tinted = rgb.copy()
    tinted = tinted * (1.0 - shadow_w[..., None] * strength) + shadow_tint * shadow_w[..., None] * strength
    tinted = tinted * (1.0 - hi_w[..., None] * strength) + hi_tint * hi_w[..., None] * strength
    return tinted


def soft_haze(
    rgb: np.ndarray,
    *,
    lift: float = 0.04,
    desaturate: float = 0.12,
    warmth: float = 0.06,
) -> np.ndarray:
    out = rgb + lift
    lum = _luminance(out)[..., None]
    out = lum + (out - lum) * (1.0 - desaturate)
    out[..., 0] += warmth * 0.5
    out[..., 2] -= warmth * 0.3
    return np.clip(out, 0.0, None)


def apply_vignette(
    rgb: np.ndarray,
    *,
    strength: float = 0.0,
    feather: float = 0.75,
) -> np.ndarray:
    if strength <= 0.0:
        return rgb
    h, w = rgb.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    radius = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    max_r = np.sqrt(cx**2 + cy**2)
    mask = np.clip(radius / (max_r * feather), 0.0, 1.0) ** 1.8
    factor = 1.0 - strength * mask
    return np.clip(rgb * factor[..., None], 0.0, None)


def apply_dehaze(rgb: np.ndarray, strength: float = 0.15) -> np.ndarray:
    if strength <= 0.0:
        return rgb
    dark = np.min(rgb, axis=-1)
    blur = cv2.GaussianBlur(dark, (0, 0), sigmaX=15.0)
    transmission = 1.0 - strength * (blur / (np.max(blur) + 1e-6))
    transmission = np.clip(transmission, 0.55, 1.0)
    return np.clip(rgb / transmission[..., None], 0.0, None)


def apply_local_contrast(rgb: np.ndarray, strength: float = 0.15) -> np.ndarray:
    if strength <= 0.0:
        return rgb
    blur = cv2.GaussianBlur(rgb, (0, 0), sigmaX=12.0)
    detail = rgb - blur
    return np.clip(rgb + detail * strength * 2.5, 0.0, None)


def apply_teal_orange(rgb: np.ndarray, strength: float = 0.2) -> np.ndarray:
    if strength <= 0.0:
        return rgb
    lum = _luminance(rgb)
    shadow_w = np.clip(1.0 - lum / 0.45, 0.0, 1.0)
    hi_w = np.clip((lum - 0.55) / 0.45, 0.0, 1.0)
    out = rgb.copy()
    out[..., 1] -= shadow_w * strength * 0.06
    out[..., 2] += shadow_w * strength * 0.08
    out[..., 0] += hi_w * strength * 0.10
    out[..., 1] += hi_w * strength * 0.04
    out[..., 2] -= hi_w * strength * 0.06
    return np.clip(out, 0.0, None)


def apply_film_grain(rgb: np.ndarray, amount: float = 0.08, size: float = 1.0) -> np.ndarray:
    if amount <= 0.0:
        return rgb
    h, w = rgb.shape[:2]
    noise = np.random.default_rng(42).normal(0.0, amount, (h, w)).astype(np.float32)
    if size > 1.0:
        k = int(size * 2) | 1
        noise = cv2.GaussianBlur(noise, (k, k), sigmaX=size)
    return np.clip(rgb + noise[..., None], 0.0, None)


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.power(np.clip(rgb, 0.0, None), 1.0 / 2.4) - 0.055)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))


def apply_effects(rgb_linear: np.ndarray, effects: dict) -> np.ndarray:
    out = rgb_linear.copy()

    if effects.get("soft_haze", {}).get("enabled", False):
        cfg = effects["soft_haze"]
        out = soft_haze(out, lift=cfg.get("lift", 0.04), desaturate=cfg.get("desaturate", 0.12), warmth=cfg.get("warmth", 0.06))

    if effects.get("orton", {}).get("enabled", False):
        cfg = effects["orton"]
        display = linear_to_srgb(np.clip(out, 0.0, None))
        display = orton_glow(display, blur_sigma=cfg.get("blur_sigma", 28.0), opacity=cfg.get("opacity", 0.45), blend_mode=cfg.get("blend_mode", "screen"))
        out = srgb_to_linear(np.clip(display, 0.0, 1.0))

    if effects.get("bloom", {}).get("enabled", False):
        cfg = effects["bloom"]
        display = linear_to_srgb(np.clip(out, 0.0, None))
        display = highlight_bloom(display, threshold=cfg.get("threshold", 0.72), blur_sigma=cfg.get("blur_sigma", 18.0), intensity=cfg.get("intensity", 0.35))
        out = srgb_to_linear(np.clip(display, 0.0, 1.0))

    if effects.get("split_tone", {}).get("enabled", False):
        cfg = effects["split_tone"]
        display = linear_to_srgb(np.clip(out, 0.0, None))
        display = split_tone(display, shadow_rgb=tuple(cfg.get("shadow_rgb", [0.02, 0.04, 0.10])), highlight_rgb=tuple(cfg.get("highlight_rgb", [1.0, 0.92, 0.78])), balance=cfg.get("balance", 0.0), strength=cfg.get("strength", 0.25))
        out = srgb_to_linear(np.clip(display, 0.0, 1.0))

    if effects.get("vignette", {}).get("enabled", False):
        cfg = effects["vignette"]
        display = linear_to_srgb(np.clip(out, 0.0, None))
        display = apply_vignette(display, strength=cfg.get("strength", 0.18), feather=cfg.get("feather", 0.75))
        out = srgb_to_linear(np.clip(display, 0.0, 1.0))

    if effects.get("dehaze", {}).get("enabled", False):
        cfg = effects["dehaze"]
        out = apply_dehaze(out, strength=cfg.get("strength", 0.15))

    if effects.get("local_contrast", {}).get("enabled", False):
        cfg = effects["local_contrast"]
        display = linear_to_srgb(np.clip(out, 0.0, None))
        display = apply_local_contrast(display, strength=cfg.get("strength", 0.15))
        out = srgb_to_linear(np.clip(display, 0.0, 1.0))

    if effects.get("teal_orange", {}).get("enabled", False):
        cfg = effects["teal_orange"]
        display = linear_to_srgb(np.clip(out, 0.0, None))
        display = apply_teal_orange(display, strength=cfg.get("strength", 0.2))
        out = srgb_to_linear(np.clip(display, 0.0, 1.0))

    if effects.get("film_grain", {}).get("enabled", False):
        cfg = effects["film_grain"]
        display = linear_to_srgb(np.clip(out, 0.0, None))
        display = apply_film_grain(display, amount=cfg.get("amount", 0.08), size=cfg.get("size", 1.0))
        out = srgb_to_linear(np.clip(display, 0.0, 1.0))

    return np.clip(out, 0.0, None)


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
