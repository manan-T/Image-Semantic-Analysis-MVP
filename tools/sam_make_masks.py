import argparse
import json
from pathlib import Path

import cv2

try:
    from tqdm import tqdm
except Exception:

    def tqdm(x, **k):
        return x


from drshym.sam.auto_masks import _load_sam, _read_image_any, sam_mask_for_image


def _resolve_path_maybe_relative(path_str: str, anchor: Path) -> str:
    p = Path(path_str)
    if p.is_absolute():
        return str(p)
    bases = [anchor]
    if len(anchor.parents) >= 1:
        bases.append(anchor.parent)
    if len(anchor.parents) >= 2:
        bases.append(anchor.parents[1])
    if len(anchor.parents) >= 3:
        bases.append(anchor.parents[2])
    for base in bases:
        cand = (base / p).resolve()
        if cand.exists():
            return str(cand)
    root = anchor.parents[2] if len(anchor.parents) >= 3 else anchor
    return str((root / p).resolve())


def _preset(name: str):
    name = (name or "balanced").lower()
    if name == "fast":
        return dict(
            points_per_side=8,
            pred_iou_thresh=0.90,
            stability_score_thresh=0.95,
            crop_n_layers=0,
            crop_n_points_downscale_factor=2,
            min_mask_region_area=256,
        )
    if name == "quality":
        return dict(
            points_per_side=24,
            pred_iou_thresh=0.88,
            stability_score_thresh=0.92,
            crop_n_layers=1,
            crop_n_points_downscale_factor=2,
            min_mask_region_area=64,
        )
    return dict(
        points_per_side=12,
        pred_iou_thresh=0.89,
        stability_score_thresh=0.93,
        crop_n_layers=1,
        crop_n_points_downscale_factor=2,
        min_mask_region_area=128,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records_jsonl", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--sam_ckpt", required=True)
    ap.add_argument("--sam_model", default="vit_h", choices=["vit_h", "vit_l", "vit_b"])
    ap.add_argument(
        "--combine", default="union_topk", choices=["union_topk", "largest", "best_filtered"]
    )
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--window", default="lung", help="DICOM window preset (lung/bone/soft/None)")
    ap.add_argument("--area_min", type=float, default=0.005)
    ap.add_argument("--area_max", type=float, default=0.6)
    ap.add_argument("--refine", default="morph", choices=["morph", "crf"])
    ap.add_argument("--img_key", default="provenance.path")
    ap.add_argument("--preset", default="balanced", choices=["fast", "balanced", "quality"])
    ap.add_argument("--resize_long", type=int, default=1024)
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = Path(args.records_jsonl)
    base = path.parent
    rows = [json.loads(l) for l in path.open("r") if l.strip()]
    if args.limit:
        rows = rows[: args.limit]

    amg_cfg = _preset(args.preset)
    amg = _load_sam(args.sam_model, args.sam_ckpt, device=args.device, **amg_cfg)

    out_jsonl = path.with_name(path.stem + "_with_masks.jsonl")
    wrote = 0

    with out_jsonl.open("w") as fout:
        for rec in tqdm(rows, desc="SAM masks"):
            # dotted-key aware lookup
            imgp = rec.get(args.img_key)
            if imgp is None and "." in args.img_key:
                cur = rec
                for k in args.img_key.split("."):
                    if not isinstance(cur, dict) or k not in cur:
                        cur = None
                        break
                    cur = cur[k]
                imgp = cur
            if not imgp:
                fout.write(json.dumps(rec) + "\n")
                continue

            imgp_abs = _resolve_path_maybe_relative(imgp, base)
            mask_path = out_dir / (Path(imgp_abs).stem + "_sam.png")
            if args.skip_existing and mask_path.exists():
                rec["mask_path"] = str(mask_path.resolve())
                fout.write(json.dumps(rec) + "\n")
                wrote += 1
                continue

            try:
                # original size for saving
                orig = _read_image_any(
                    imgp_abs, window=(None if str(args.window).lower() == "none" else args.window)
                )
                H, W = orig.shape[:2]

                m = sam_mask_for_image(
                    imgp_abs,
                    amg,
                    combine=args.combine,
                    topk=args.topk,
                    refine=args.refine,
                    resize_long=(None if args.resize_long in (None, 0) else int(args.resize_long)),
                    read_window=(None if str(args.window).lower() == "none" else args.window),
                    area_min=float(args.area_min),
                    area_max=float(args.area_max),
                )

                if m.shape[:2] != (H, W):
                    m = cv2.resize(m.astype("uint8"), (W, H), interpolation=cv2.INTER_NEAREST)

            except Exception as e:
                rec["_sam_error"] = f"{type(e).__name__}: {e}"
                fout.write(json.dumps(rec) + "\n")
                continue

            cv2.imwrite(str(mask_path), (m * 255).astype("uint8"))
            rec["mask_path"] = str(mask_path.resolve())
            fout.write(json.dumps(rec) + "\n")
            wrote += 1

    print(f"Saved/attached mask_path for {wrote} items → {out_jsonl}")


if __name__ == "__main__":
    main()
