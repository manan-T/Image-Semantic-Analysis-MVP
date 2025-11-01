import json
import sys

import cv2
import numpy as np

p = sys.argv[1]
ratios = []
with open(p) as f:
    for i, l in enumerate(f, 1):
        if not l.strip():
            continue
        r = json.loads(l)
        mp = r.get("mask_path")
        if not mp:
            continue
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        ratios.append((m > 0).mean())
        if i <= 3:
            print(
                f"[{i}] {r.get('provenance',{}).get('path') or r.get('image_path')} fg_ratio={ratios[-1]:.3f}"
            )
if ratios:
    arr = np.array(ratios)
    print(
        f"count={len(arr)}  min={arr.min():.3f}  median={np.median(arr):.3f}  max={arr.max():.3f}"
    )
else:
    print("No masks read")
