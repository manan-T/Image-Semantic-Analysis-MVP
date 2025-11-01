import argparse
import glob
import os

import cv2
import numpy as np


def fake_sam_mask(img_path):
    img = cv2.imread(img_path)
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    h, w = mask.shape
    cv2.rectangle(mask, (w // 4, h // 4), (3 * w // 4, 3 * h // 4), 255, -1)
    return mask


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", type=str, required=True, help="Domain name")
    parser.add_argument("--images", type=str, required=True, help="Glob pattern for input images")
    args = parser.parse_args()

    os.makedirs("outputs/sam_masks", exist_ok=True)
    for f in glob.glob(args.images):
        mask = fake_sam_mask(f)
        out = os.path.join("outputs/sam_masks", os.path.basename(f).replace(".png", "_mask.png"))
        cv2.imwrite(out, mask)
        print(f"[{args.domain}] Generated mask for {f} -> {out}")
