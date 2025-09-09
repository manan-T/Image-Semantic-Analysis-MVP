import os
import tempfile
import numpy as np
from PIL import Image
import pytest

from drshym.ingest import (
    load_dicom,
    load_geotiff,
    load_industrial,
)

pydicom = pytest.importorskip("pydicom")
rasterio = pytest.importorskip("rasterio")

def _make_fake_dicom(path: str, h: int = 64, w: int = 64):
    from pydicom.dataset import Dataset, FileDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    import datetime
    import numpy as np

    # --- File Meta (required) ---
    file_meta = Dataset()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.MediaStorageSOPClassUID = generate_uid()
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.ImplementationClassUID = generate_uid()

    # --- Create a proper Part-10 file dataset w/ 128B preamble ---
    ds = FileDataset(
        path,
        {},
        file_meta=file_meta,
        preamble=b"\x00" * 128,   # EXACTLY 128 zero bytes
    )

    # SOP / modality
    ds.SOPInstanceUID = generate_uid()
    ds.Modality = "CR"

    # Timestamps (DICOM-friendly)
    now = datetime.datetime.now()
    ds.ContentDate = now.strftime("%Y%m%d")   # YYYYMMDD
    ds.ContentTime = now.strftime("%H%M%S")   # HHMMSS

    # Image geometry + pixel module
    ds.Rows = h
    ds.Columns = w
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1  # signed

    # Endianness/VR MUST match TransferSyntaxUID
    ds.is_little_endian = True
    ds.is_implicit_VR = False  # Explicit VR

    # HU-like pixel data
    arr = (np.random.rand(h, w) * 2000 - 1000).astype(np.int16)
    ds.PixelData = arr.tobytes()

    # Save as proper DICOM File Format (avoids deprecated write_like_original)
    ds.save_as(path, enforce_file_format=True)


def _make_fake_geotiff(path: str, h: int = 64, w: int = 64, c: int = 3):
    import rasterio
    from rasterio.transform import from_origin
    data = (np.random.rand(c, h, w) * 1000).astype(np.float32)
    transform = from_origin(0, 0, 1, 1) # 1m per pixel dummy
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=c,
        dtype=data.dtype,
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(data)
        
def test_dicom_loader_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "a.dcm")
        _make_fake_dicom(f)
        img, rec = load_dicom(f)
        assert img.ndim == 2 and img.dtype == np.uint8
        assert rec.domain == "medical" and rec.channel_schema == "L"
        
def test_geotiff_loader_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "a.tif")
        _make_fake_geotiff(f)
        img, rec = load_geotiff(f)
        assert img.ndim == 3 and img.shape[2] >= 1
        assert rec.domain == "satellite" and rec.crs is not None




def test_industrial_loader_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "a.png")
        Image.fromarray((np.random.rand(64, 64, 3) * 255).astype(np.uint8)).save(f)
        img, rec = load_industrial(f, remove_bg=True)
        assert img.ndim == 3 and img.dtype == np.uint8
        assert rec.domain == "industrial" and rec.channel_schema == "RGB"