from __future__ import annotations

import argparse
from collections import Counter

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument(
        "--levels", type=int, default=2, help="group by this many name parts (e.g., 2 → 'd1.block')"
    )
    ap.add_argument("--top", type=int, default=30, help="show top-N groups")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    sd = ckpt.get("model_state") or ckpt.get("model_state_dict") or ckpt.get("state_dict") or {}
    groups = Counter(".".join(k.split(".")[: args.levels]) for k in sd.keys())
    print(f"[prefix hist] levels={args.levels} | unique groups={len(groups)}")
    for p, n in groups.most_common(args.top):
        print(f"{p:30s} {n}")


if __name__ == "__main__":
    main()
