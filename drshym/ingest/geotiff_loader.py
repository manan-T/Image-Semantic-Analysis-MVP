from __future__ import annotations

import numpy as np

from .schema import DrShymRecord
from .utils import sha256_bytes, to_uint8

try:
    import rasterio  # type: ignore
except Exception:  # pragma: no cover
    rasterio = None


LOADER_VERSION = "0.1.0"


def load_geotiff(path: str) -> tuple[np.ndarray, DrShymRecord]:
    """Load GeoTIFF (RGB or multi-band). Preserve CRS; return uint8 HxWxC."""
    assert rasterio is not None, "rasterio not installed"
    with rasterio.open(path) as src:
        arr = src.read()  # [C, H, W]
        crs = src.crs.to_string() if src.crs else None
        transform = src.transform

    # Move to HxWxC and normalize to uint8
    arr = np.transpose(arr, (1, 2, 0))
    img = to_uint8(arr)

    prov: dict[str, str] = {
        "path": path,
        "loader": f"geotiff_loader@{LOADER_VERSION}",
        "transform": str(transform),
    }
    with open(path, "rb") as f:
        prov["sha256"] = sha256_bytes(f.read())

    record = DrShymRecord(
        image_id=path,
        domain="satellite",
        modality="rgb",
        crs=crs,
        pixel_spacing=None,
        channel_schema="RGB" if img.shape[-1] >= 3 else f"C{img.shape[-1]}",
        shape=list(img.shape),
        dtype=str(img.dtype),
        provenance=prov,
        label_set=[],
    )
    return img, record
