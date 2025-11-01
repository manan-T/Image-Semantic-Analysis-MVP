import argparse
import json
import sys
from pathlib import Path


def find_pairs(img_dir: Path, mask_dir: Path, exts=(".png", ".jpg", ".jpeg")):
    img_paths = []
    for ext in exts:
        img_paths += list(img_dir.rglob(f"*{ext}"))
    pairs = []
    for ip in img_paths:
        rel = ip.relative_to(img_dir)
        mp = (mask_dir / rel).with_suffix(".png")  # masks as .png (binary/label)
        if mp.exists():
            pairs.append((str(ip), str(mp)))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True, help="Root of images")
    ap.add_argument("--masks", type=Path, required=True, help="Root of masks")
    ap.add_argument("--out_jsonl", type=Path, required=True, help="records.jsonl path")
    ap.add_argument("--split", nargs=3, type=float, default=[0.8, 0.1, 0.1], help="train/val/test")
    args = ap.parse_args()

    pairs = find_pairs(args.images, args.masks)
    if not pairs:
        print("No (image, mask) pairs found. Check paths.", file=sys.stderr)
        sys.exit(2)

    n = len(pairs)
    t1 = int(n * args.split[0])
    t2 = int(n * (args.split[0] + args.split[1]))
    splits = ["train"] * t1 + ["val"] * (t2 - t1) + ["test"] * (n - t2)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w") as f:
        for (img, msk), sp in zip(pairs, splits, strict=False):
            rec = {"image_path": img, "mask_path": msk, "split": sp}
            f.write(json.dumps(rec) + "\n")

    print(f"Wrote {n} records to {args.out_jsonl}")


if __name__ == "__main__":
    main()
