import json
import pathlib

import cv2
import numpy as np

from drshym.data import JsonlSegDataset, make_seg_transform


def _write_png(p: pathlib.Path, arr: np.ndarray):
    cv2.imwrite(str(p), arr)


def test_jsonl_seg_dataset_roundtrip(tmp_path: pathlib.Path):
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    img[4:12, 4:12] = 255
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[6:10, 6:10] = 1

    img_p = tmp_path / "img.png"
    mask_p = tmp_path / "mask.png"
    _write_png(img_p, img)
    _write_png(mask_p, mask)

    rec = {"provenance": {"path": str(img_p)}, "mask_path": str(mask_p)}
    js = tmp_path / "records.jsonl"
    with open(js, "w") as f:
        f.write(json.dumps(rec) + "\n")

    ds = JsonlSegDataset(str(js), transform=make_seg_transform(image_size=16))
    x, y = ds[0]
    assert x.shape == (3, 16, 16)
    assert y.shape == (16, 16)
    assert set(np.unique(y)).issubset({0, 1})
