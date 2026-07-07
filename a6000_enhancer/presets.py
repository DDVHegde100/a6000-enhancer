"""Load, save, and scale develop presets."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parent
USER_PRESETS_DIR = PACKAGE_DIR.parent / "presets"


def _normalize_name(name: str) -> str:
    return name.lower().replace("-", "_").replace(" ", "_")


BUILTIN_PRESETS: dict[str, dict] = {
    "natural": {
        "description": "Clean base develop with lens correction. Minimal stylization.",
        "base": {
            "exposure_stops": 0.15,
            "shadow_lift": 0.06,
            "highlight_recovery": 0.20,
            "contrast": 0.08,
            "saturation": 0.05,
            "clarity": 0.10,
            "lens_vignette_correction": 0.18,
        },
        "effects": {},
        "denoise": {"enabled": True, "auto": True},
    },
    "ethereal_glow": {
        "description": "Soft Orton glow, warm highlights, gentle bloom. Dreamy light.",
        "base": {
            "exposure_stops": 0.25,
            "shadow_lift": 0.10,
            "highlight_recovery": 0.25,
            "contrast": 0.04,
            "saturation": 0.08,
            "clarity": 0.05,
            "lens_vignette_correction": 0.20,
        },
        "effects": {
            "soft_haze": {"enabled": True, "lift": 0.035, "desaturate": 0.08, "warmth": 0.08},
            "orton": {"enabled": True, "blur_sigma": 32.0, "opacity": 0.42, "blend_mode": "screen"},
            "bloom": {"enabled": True, "threshold": 0.68, "blur_sigma": 22.0, "intensity": 0.30},
            "split_tone": {
                "enabled": True,
                "shadow_rgb": [0.02, 0.05, 0.12],
                "highlight_rgb": [1.0, 0.90, 0.72],
                "balance": 0.05,
                "strength": 0.28,
            },
            "vignette": {"enabled": True, "strength": 0.14, "feather": 0.80},
        },
        "denoise": {"enabled": True, "auto": True},
    },
    "golden_hour": {
        "description": "Warm, glowing highlights with stronger bloom for sunset work.",
        "base": {
            "exposure_stops": 0.20,
            "shadow_lift": 0.08,
            "highlight_recovery": 0.30,
            "contrast": 0.06,
            "saturation": 0.12,
            "clarity": 0.06,
            "lens_vignette_correction": 0.18,
        },
        "effects": {
            "soft_haze": {"enabled": True, "lift": 0.03, "desaturate": 0.05, "warmth": 0.14},
            "orton": {"enabled": True, "blur_sigma": 26.0, "opacity": 0.38, "blend_mode": "soft_light"},
            "bloom": {"enabled": True, "threshold": 0.62, "blur_sigma": 26.0, "intensity": 0.42},
            "split_tone": {
                "enabled": True,
                "shadow_rgb": [0.04, 0.03, 0.08],
                "highlight_rgb": [1.0, 0.82, 0.55],
                "balance": 0.10,
                "strength": 0.35,
            },
            "vignette": {"enabled": True, "strength": 0.20, "feather": 0.78},
        },
        "denoise": {"enabled": True, "auto": True},
    },
    "crisp_detail": {
        "description": "Maximum clarity and contrast before Lightroom. No glow.",
        "base": {
            "exposure_stops": 0.10,
            "shadow_lift": 0.04,
            "highlight_recovery": 0.18,
            "contrast": 0.14,
            "saturation": 0.06,
            "clarity": 0.22,
            "lens_vignette_correction": 0.22,
        },
        "effects": {},
        "denoise": {"enabled": True, "auto": True},
    },
    "moody_portrait": {
        "description": "Muted tones, soft glow, lifted shadows. Editorial portrait feel.",
        "base": {
            "exposure_stops": 0.12,
            "shadow_lift": 0.14,
            "highlight_recovery": 0.22,
            "contrast": 0.02,
            "saturation": -0.06,
            "clarity": 0.04,
            "lens_vignette_correction": 0.16,
        },
        "effects": {
            "soft_haze": {"enabled": True, "lift": 0.05, "desaturate": 0.18, "warmth": 0.04},
            "orton": {"enabled": True, "blur_sigma": 24.0, "opacity": 0.32, "blend_mode": "soft_light"},
            "split_tone": {
                "enabled": True,
                "shadow_rgb": [0.06, 0.05, 0.10],
                "highlight_rgb": [0.95, 0.88, 0.82],
                "balance": -0.08,
                "strength": 0.22,
            },
            "vignette": {"enabled": True, "strength": 0.22, "feather": 0.70},
            "film_grain": {"enabled": True, "amount": 0.06, "size": 1.2},
        },
        "denoise": {"enabled": True, "auto": True},
    },
    "pastel_dream": {
        "description": "Airy pastels, heavy bloom, low contrast. Soft fantasy look.",
        "base": {
            "exposure_stops": 0.30,
            "shadow_lift": 0.12,
            "highlight_recovery": 0.35,
            "contrast": -0.04,
            "saturation": 0.04,
            "clarity": 0.0,
            "lens_vignette_correction": 0.15,
        },
        "effects": {
            "soft_haze": {"enabled": True, "lift": 0.06, "desaturate": 0.15, "warmth": 0.10},
            "orton": {"enabled": True, "blur_sigma": 38.0, "opacity": 0.50, "blend_mode": "screen"},
            "bloom": {"enabled": True, "threshold": 0.58, "blur_sigma": 28.0, "intensity": 0.48},
            "split_tone": {
                "enabled": True,
                "shadow_rgb": [0.08, 0.10, 0.16],
                "highlight_rgb": [1.0, 0.94, 0.88],
                "balance": 0.0,
                "strength": 0.20,
            },
            "teal_orange": {"enabled": True, "strength": 0.18},
            "vignette": {"enabled": True, "strength": 0.10, "feather": 0.85},
        },
        "denoise": {"enabled": True, "auto": True},
    },
    "night_clean": {
        "description": "Low-light develop with strong denoise and clarity recovery.",
        "base": {
            "exposure_stops": 0.18,
            "shadow_lift": 0.08,
            "highlight_recovery": 0.15,
            "contrast": 0.10,
            "saturation": 0.04,
            "clarity": 0.16,
            "lens_vignette_correction": 0.20,
        },
        "effects": {
            "dehaze": {"enabled": True, "strength": 0.12},
            "local_contrast": {"enabled": True, "strength": 0.14},
        },
        "denoise": {"enabled": True, "auto": True, "strength_override": 0.55},
    },
    "film_warm": {
        "description": "Warm analog film tones with subtle grain and halation.",
        "base": {
            "exposure_stops": 0.14,
            "shadow_lift": 0.07,
            "highlight_recovery": 0.24,
            "contrast": 0.06,
            "saturation": 0.10,
            "clarity": 0.08,
            "lens_vignette_correction": 0.18,
        },
        "effects": {
            "soft_haze": {"enabled": True, "lift": 0.02, "desaturate": 0.06, "warmth": 0.12},
            "bloom": {"enabled": True, "threshold": 0.70, "blur_sigma": 16.0, "intensity": 0.22},
            "split_tone": {
                "enabled": True,
                "shadow_rgb": [0.03, 0.02, 0.06],
                "highlight_rgb": [1.0, 0.86, 0.62],
                "balance": 0.06,
                "strength": 0.30,
            },
            "film_grain": {"enabled": True, "amount": 0.10, "size": 1.4},
            "vignette": {"enabled": True, "strength": 0.16, "feather": 0.76},
        },
        "denoise": {"enabled": True, "auto": True},
    },
}


def _load_json_presets(directory: Path) -> dict[str, dict]:
    loaded: dict[str, dict] = {}
    if not directory.is_dir():
        return loaded
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            name = _normalize_name(data.get("name", path.stem))
            loaded[name] = data
        except (json.JSONDecodeError, OSError):
            continue
    return loaded


def all_presets() -> dict[str, dict]:
    merged = deepcopy(BUILTIN_PRESETS)
    merged.update(_load_json_presets(USER_PRESETS_DIR))
    return merged


def list_presets() -> list[str]:
    return list(all_presets().keys())


def get_preset(name: str) -> dict:
    key = _normalize_name(name)
    presets = all_presets()
    if key not in presets:
        available = ", ".join(list_presets())
        raise KeyError(f"Unknown preset '{name}'. Available: {available}")
    return deepcopy(presets[key])


def load_preset_file(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "base" not in data:
        raise ValueError(f"Invalid preset file (missing 'base'): {path}")
    return data


def save_preset_file(preset: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(preset, indent=2) + "\n", encoding="utf-8")


def scale_preset(preset: dict, strength: float) -> dict:
    """Scale effect intensities by strength (0–1). Base develop scaled gently."""
    if strength >= 0.999:
        return deepcopy(preset)
    s = float(np.clip(strength, 0.0, 1.0))
    out = deepcopy(preset)
    base_scale = 0.35 + 0.65 * s  # keep some base develop even at low strength

    for key, val in out.get("base", {}).items():
        if isinstance(val, (int, float)):
            out["base"][key] = val * base_scale

    effect_keys = ("opacity", "intensity", "strength", "lift", "warmth", "amount", "desaturate")
    for _name, cfg in out.get("effects", {}).items():
        if not isinstance(cfg, dict):
            continue
        for k in effect_keys:
            if k in cfg and isinstance(cfg[k], (int, float)):
                cfg[k] = cfg[k] * s

    return out
