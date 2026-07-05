"""Read camera metadata (ISO, model, focal length) from images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import rawpy
from PIL import Image
from PIL.ExifTags import TAGS

from a6000_enhancer.raw_io import is_raw


@dataclass
class ImageMetadata:
    iso: int | None = None
    camera_model: str | None = None
    focal_length_mm: float | None = None
    aperture: float | None = None
    shutter_speed: str | None = None

    @property
    def is_a6000(self) -> bool:
        if not self.camera_model:
            return True  # assume a6000 when unknown
        model = self.camera_model.upper()
        return "A6000" in model or "ILCE-6000" in model


def read_metadata(path: Path) -> ImageMetadata:
    if is_raw(path):
        return _read_raw_metadata(path)
    return _read_exif_metadata(path)


def _read_raw_metadata(path: Path) -> ImageMetadata:
    with rawpy.imread(str(path)) as raw:
        iso = getattr(raw, "camera_iso", None) or None
        focal = None
        if hasattr(raw, "focal_length") and raw.focal_length:
            focal = float(raw.focal_length)
        return ImageMetadata(
            iso=int(iso) if iso else None,
            camera_model="ILCE-6000",
            focal_length_mm=focal,
        )


def _read_exif_metadata(path: Path) -> ImageMetadata:
    meta = ImageMetadata()
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return meta
            parsed = {TAGS.get(k, k): v for k, v in exif.items()}
            if "Model" in parsed:
                meta.camera_model = str(parsed["Model"])
            if "ISOSpeedRatings" in parsed:
                meta.iso = int(parsed["ISOSpeedRatings"])
            elif "PhotographicSensitivity" in parsed:
                meta.iso = int(parsed["PhotographicSensitivity"])
            if "FocalLength" in parsed:
                fl = parsed["FocalLength"]
                meta.focal_length_mm = float(fl[0] / fl[1]) if hasattr(fl, "__len__") else float(fl)
            if "FNumber" in parsed:
                fn = parsed["FNumber"]
                meta.aperture = float(fn[0] / fn[1]) if hasattr(fn, "__len__") else float(fn)
            if "ExposureTime" in parsed:
                et = parsed["ExposureTime"]
                if hasattr(et, "__len__"):
                    meta.shutter_speed = f"1/{int(round(et[1] / et[0]))}"
                else:
                    meta.shutter_speed = str(et)
    except Exception:
        pass
    return meta
