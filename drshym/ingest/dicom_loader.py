from __future__ import annotations

import numpy as np

from .schema import DrShymRecord
from .utils import anonymize_dicom, apply_windowing, sha256_bytes, to_uint8

try:
    import pydicom  # type: ignore
except Exception:
    pydicom = None


LOADER_VERSION = "0.1.0"


def load_dicom(
    path: str,
    window: str = "lung",
    anonymize: bool = True,
) -> tuple[np.ndarray, DrShymRecord]:
    """Load a DICOM X-ray, apply windowing → uint8 image, return array + record."""
    assert pydicom is not None, "pydicom not installed"
    ds = pydicom.dcmread(path)

    if anonymize:
        anonymize_dicom(ds)
        ds.is_little_endian = True
        ds.is_implicit_VR = False
        ds.save_as(path, enforce_file_format=True)

    arr = ds.pixel_array.astype(np.float32)
    if hasattr(ds, "RescaleSlope") and hasattr(ds, "RescaleIntercept"):
        arr = arr * float(ds.RescaleSlope) + float(ds.RescaleIntercept)

    img = apply_windowing(arr, preset=window)
    img = to_uint8(img)

    px_spacing = None
    if hasattr(ds, "PixelSpacing"):
        try:
            px_spacing = [float(x) for x in ds.PixelSpacing]
        except Exception:
            px_spacing = None

    prov: dict[str, str] = {
        "path": path,
        "loader": f"dicom_loader@{LOADER_VERSION}",
    }
    with open(path, "rb") as f:
        prov["sha256"] = sha256_bytes(f.read())

    record = DrShymRecord(
        image_id=getattr(ds, "SOPInstanceUID", path),
        domain="medical",
        modality="xray",
        crs=None,
        pixel_spacing=px_spacing,
        channel_schema="L",
        shape=list(img.shape),
        dtype=str(img.dtype),
        provenance=prov,
        label_set=[],
    )
    return img, record
