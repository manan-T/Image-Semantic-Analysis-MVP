import json
import pathlib

import cv2
import numpy as np
import pytest

from drshym.data import JsonlSegDataset, make_seg_transform


def _write_png(p: pathlib.Path, arr: np.ndarray):
    cv2.imwrite(str(p), arr)


def test_dataset_binarizes_mask_and_resizes(tmp_path: pathlib.Path):
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    img[2:8, 2:8] = 200
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[3:7, 3:7] = 2  # non-binary -> should binarize
    ip = tmp_path / "i.png"
    mp = tmp_path / "m.png"
    _write_png(ip, img)
    _write_png(mp, mask)
    js = tmp_path / "records.jsonl"
    js.write_text(json.dumps({"provenance": {"path": str(ip)}, "mask_path": str(mp)}) + "\n")

    ds = JsonlSegDataset(str(js), transform=make_seg_transform(image_size=16))
    x, y = ds[0]
    assert x.shape == (3, 16, 16)
    assert y.shape == (16, 16)
    assert set(np.unique(y)).issubset({0, 1})


def test_dataset_missing_file_raises(tmp_path: pathlib.Path):
    js = tmp_path / "records.jsonl"
    js.write_text(
        json.dumps(
            {
                "provenance": {"path": str(tmp_path / "missing.png")},
                "mask_path": str(tmp_path / "missing_mask.png"),
            }
        )
        + "\n"
    )

    ds = JsonlSegDataset(str(js), transform=make_seg_transform(image_size=8))
    # I/O happens on __getitem__, so raise should occur here (not at __init__).
    with pytest.raises(FileNotFoundError):
        _ = ds[0]
