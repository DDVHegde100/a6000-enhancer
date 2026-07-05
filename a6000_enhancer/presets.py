"""Built-in develop presets."""
from __future__ import annotations
from copy import deepcopy

PRESETS = {
    "natural": {
        "description": "clean develop",
        "base": {"exposure_stops": 0.15, "shadow_lift": 0.06, "highlight_recovery": 0.20, "contrast": 0.08, "saturation": 0.05, "clarity": 0.10, "lens_vignette_correction": 0.18},
        "effects": {},
    },
    "ethereal_glow": {
        "description": "soft glow look",
        "base": {"exposure_stops": 0.25, "shadow_lift": 0.10, "highlight_recovery": 0.25, "contrast": 0.04, "saturation": 0.08, "clarity": 0.05, "lens_vignette_correction": 0.20},
        "effects": {
            "soft_haze": {"enabled": True, "lift": 0.035, "desaturate": 0.08, "warmth": 0.08},
            "orton": {"enabled": True, "blur_sigma": 32.0, "opacity": 0.42, "blend_mode": "screen"},
            "bloom": {"enabled": True, "threshold": 0.68, "blur_sigma": 22.0, "intensity": 0.30},
            "split_tone": {"enabled": True, "shadow_rgb": [0.02, 0.05, 0.12], "highlight_rgb": [1.0, 0.90, 0.72], "balance": 0.05, "strength": 0.28},
            "vignette": {"enabled": True, "strength": 0.14, "feather": 0.80},
        },
    },
}

def list_presets():
    return list(PRESETS.keys())

def get_preset(name):
    key = name.lower().replace("-", "_")
    if key not in PRESETS:
        raise KeyError(name)
    return deepcopy(PRESETS[key])
