from __future__ import annotations

import hashlib

import numpy as np

try:
    import pydicom  # type: ignore
except Exception:  # pragma: no cover
    pydicom = None


WINDOW_PRESETS = {
    "lung": (1500, -600),  # (width, level)
    "mediastinum": (350, 40),
}


def sha256_bytes(x: bytes) -> str:
    return hashlib.sha256(x).hexdigest()


def to_uint8(img: np.ndarray) -> np.ndarray:
    arr = img.astype(np.float32)
    mn, mx = float(arr.min()), float(arr.max())
    if mx == mn:
        return np.zeros_like(arr, dtype=np.uint8)
    arr = (arr - mn) / (mx - mn)
    return (arr * 255.0 + 0.5).astype(np.uint8)


def apply_windowing(img: np.ndarray, preset: str = "lung") -> np.ndarray:
    """Apply window width/level (medical)."""
    width, level = WINDOW_PRESETS.get(preset, WINDOW_PRESETS["lung"])
    lo, hi = level - width / 2.0, level + width / 2.0
    arr = np.clip(img, lo, hi)
    return to_uint8(arr)


def anonymize_dicom(ds) -> None:
    """Basic PHI scrub hook (caller must save the dataset)."""
    sensitive = [
        "PatientName",
        "PatientID",
        "PatientBirthDate",
        "PatientSex",
        "InstitutionName",
        "ReferringPhysicianName",
    ]
    for tag in sensitive:
        if tag in ds:
            ds.data_element(tag).value = "REDACTED"


def tile_image(img: np.ndarray, tile: int = 512, overlap: int = 64) -> tuple[np.ndarray, list]:
    """Return tiles [N, tile, tile, C] (or [N, tile, tile]) and list of (y, x)."""
    if img.ndim == 2:
        h, w = img.shape
        c = None
    else:
        h, w, c = img.shape
    stride = tile - overlap
    ys = list(range(0, max(h - tile, 0) + 1, stride))
    xs = list(range(0, max(w - tile, 0) + 1, stride))
    tiles, coords = [], []
    for y in ys:
        for x in xs:
            patch = (
                img[y : y + tile, x : x + tile] if c is None else img[y : y + tile, x : x + tile, :]
            )
            ph, pw = patch.shape[:2]
            if ph < tile or pw < tile:  # pad edge tiles
                pad_h, pad_w = tile - ph, tile - pw
                if c is None:
                    patch = np.pad(patch, ((0, pad_h), (0, pad_w)), mode="edge")
                else:
                    patch = np.pad(patch, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            tiles.append(patch)
            coords.append((y, x))
    return np.stack(tiles, axis=0), coords
