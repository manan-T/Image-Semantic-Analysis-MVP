from __future__ import annotations
from typing import Tuple, Dict
import numpy as np
from PIL import Image
from .schema import DrShymRecord
from .utils import to_uint8, sha256_bytes


LOADER_VERSION = "0.1.0"


def load_industrial(path: str, remove_bg: bool = False) -> Tuple[np.ndarray, DrShymRecord]:

    """Load high-res TIFF/PNG/RAW; optional simple background removal."""
    img = Image.open(path).convert("RGB")
    arr = np.array(img)


    if remove_bg:
        # Very naive: make the most common color the background and lighten it.
        flat = arr.reshape(-1, 3)
    # mode color
        counts = {}
        for r, g, b in flat:
            key = (int(r), int(g), int(b))
            counts[key] = counts.get(key, 0) + 1
        bg = max(counts, key=counts.get)
        mask = (arr == bg).all(axis=-1)
        arr[mask] = np.minimum(arr[mask] + 30, 255)


    img8 = to_uint8(arr)


    prov: Dict[str, str] = {
        "path": path,
        "loader": f"industrial_loader@{LOADER_VERSION}",
    }
    with open(path, "rb") as f:
        prov["sha256"] = sha256_bytes(f.read())


    record = DrShymRecord(
        image_id=path,
        domain="industrial",
        modality="rgb",
        crs=None,
        pixel_spacing=None,
        channel_schema="RGB",
        shape=list(img8.shape),
        dtype=str(img8.dtype),
        provenance=prov,
        label_set=[],
    )
    return img8, record
