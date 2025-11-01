from __future__ import annotations

import argparse
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from drshym.ckpt import load_segmenter_from_ckpt


class ImgDS(Dataset):
    def __init__(self, root: str, size: int):
        self.ps = [
            p
            for p in Path(root).rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".dcm"}
        ]
        self.t = A.Compose(
            [A.LongestMaxSize(max_size=size), A.PadIfNeeded(min_height=size, min_width=size)]
        )
        self.size = size

    def __len__(self):
        return len(self.ps)

    def __getitem__(self, i):
        p = str(self.ps[i])
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        out = self.t(image=img)["image"].astype(np.float32) / 255.0
        return torch.from_numpy(np.transpose(out, (2, 0, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model, _ = load_segmenter_from_ckpt(args.ckpt, device=args.device)
    ds = ImgDS(args.images_dir, args.image_size)
    dl = DataLoader(
        ds, batch_size=args.batch_size, num_workers=2, pin_memory=(args.device != "cpu")
    )

    # warmup
    it = iter(dl)
    for _ in range(2):
        try:
            x = next(it).to(args.device, non_blocking=True)
            with torch.no_grad():
                _ = model(x)
        except StopIteration:
            break

    # timed
    t0 = time.time()
    n = 0
    with torch.no_grad():
        for x in dl:
            x = x.to(args.device, non_blocking=True)
            _ = model(x)
            n += x.size(0)
    dt = time.time() - t0
    print(f"[bench] {n} images | bs={args.batch_size} | {dt:.3f}s total | {1000*dt/n:.2f} ms/img")


if __name__ == "__main__":
    main()
