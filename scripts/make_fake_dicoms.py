import datetime as dt
from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid


def make_fake_dicom(path: Path, h: int = 1024, w: int = 1024):
    # File Meta
    file_meta = Dataset()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.MediaStorageSOPClassUID = generate_uid()
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.SOPInstanceUID = generate_uid()
    ds.Modality = "CR"

    # Required date/time
    ds.ContentDate = dt.date.today().strftime("%Y%m%d")
    ds.ContentTime = dt.datetime.now().strftime("%H%M%S")

    # Image geometry and pixel module
    ds.Rows = h
    ds.Columns = w
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1  # signed

    # Fake HU-like pixel data (-1000..1000)
    arr = (np.random.rand(h, w) * 2000 - 1000).astype(np.int16)
    ds.PixelData = arr.tobytes()

    # Encoding: Explicit VR Little Endian
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.save_as(str(path), enforce_file_format=True)


if __name__ == "__main__":
    out = Path("data/raw/medical")
    out.mkdir(parents=True, exist_ok=True)
    for i in range(20):
        make_fake_dicom(out / f"{i:02d}.dcm")
    print("Wrote 20 fake DICOMs to data/raw/medical")
