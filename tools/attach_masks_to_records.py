import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records_jsonl", required=True)
    ap.add_argument("--masks_dir", required=True)
    ap.add_argument("--out_jsonl", required=True)
    args = ap.parse_args()

    masks_dir = Path(args.masks_dir)
    wrote = 0
    with open(args.records_jsonl) as fin, open(args.out_jsonl, "w") as fout:
        for line in fin:
            rec = json.loads(line)
            # try basename matching
            img = rec.get("provenance", {}).get("path") or rec.get("image_path")
            if not img:
                fout.write(line)
                continue
            mask = masks_dir / (Path(img).stem + "_sam.png")
            if mask.exists():
                rec["mask_path"] = str(mask.resolve())
                wrote += 1
            fout.write(json.dumps(rec) + "\n")
    print(f"Attached mask_path for {wrote} items → {args.out_jsonl}")


if __name__ == "__main__":
    main()
