import argparse
from pathlib import Path

import cv2
import numpy as np


def panel(img, overlay_a, overlay_b, label_a="no_post", label_b="lcc_erode"):
    def put(lbl, im):
        im = im.copy()
        cv2.rectangle(im, (0, 0), (len(lbl) * 9 + 8, 22), (0, 0, 0), -1)
        cv2.putText(
            im, lbl, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
        )
        return im

    pa = put(label_a, overlay_a)
    pb = put(label_b, overlay_b)
    pi = put("original", img)
    h = max(pi.shape[0], pa.shape[0], pb.shape[0])

    def pad_to(h, im):
        if im.shape[0] == h:
            return im
        pad = np.zeros((h - im.shape[0], im.shape[1], 3), dtype=im.dtype)
        return np.vstack([im, pad])

    return np.hstack([pad_to(h, pi), pad_to(h, pa), pad_to(h, pb)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", default="sample_images")
    ap.add_argument("--no_post_dir", default="pred_no_post")
    ap.add_argument("--lcc_dir", default="pred_lcc_erode")
    ap.add_argument("--out_dir", default="pred_compare")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img_dir = Path(args.images_dir)

    # match by stem
    for img_path in sorted(img_dir.glob("*")):
        if img_path.suffix.lower() not in [".png", ".jpg", ".jpeg", ".bmp"]:
            continue
        stem = img_path.stem
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        a_overlay = Path(args.no_post_dir) / f"{stem}_overlay.png"
        b_overlay = Path(args.lcc_dir) / f"{stem}_overlay.png"
        a_mask = Path(args.no_post_dir) / f"{stem}_mask.png"
        b_mask = Path(args.lcc_dir) / f"{stem}_mask.png"
        if not (a_overlay.exists() and b_overlay.exists()):
            print(f"skip {stem}: missing overlays")
            continue

        A = cv2.imread(str(a_overlay), cv2.IMREAD_COLOR)
        B = cv2.imread(str(b_overlay), cv2.IMREAD_COLOR)
        panel_img = panel(img, A, B)
        cv2.imwrite(str(out / f"{stem}_panel.png"), panel_img)

        # quick stats
        fa = (cv2.imread(str(a_mask), cv2.IMREAD_GRAYSCALE) >= 128).sum()
        fb = (cv2.imread(str(b_mask), cv2.IMREAD_GRAYSCALE) >= 128).sum()
        total = img.shape[0] * img.shape[1]
        print(f"{stem}: fg_px no_post={fa} ({fa/total:.3%}), lcc_erode={fb} ({fb/total:.3%})")

    print(f"Panels written to: {out}")


if __name__ == "__main__":
    main()
