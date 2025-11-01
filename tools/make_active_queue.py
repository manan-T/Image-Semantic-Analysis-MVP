import argparse
import json

import torch

from drshym.active.uncertainty import queue_from_model
from drshym.models.unet import UNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records_jsonl", required=True)
    ap.add_argument("--checkpoint", required=True, help="best.pt from your run")
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--k_frac", type=float, default=0.05)
    ap.add_argument("--img_key", default="provenance.path")
    ap.add_argument("--num_classes", type=int, default=2)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = UNet(in_ch=3, num_classes=args.num_classes)
    model.load_state_dict(ckpt["model_state"], strict=False)

    items = queue_from_model(model, args.records_jsonl, img_key=args.img_key, k_frac=args.k_frac)
    with open(args.out_jsonl, "w") as f:
        for rec in items:
            f.write(json.dumps(rec) + "\n")
    print(f"Wrote queue of {len(items)} to {args.out_jsonl}")


if __name__ == "__main__":
    main()
