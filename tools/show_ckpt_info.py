from __future__ import annotations

import argparse
import pprint

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--max_keys", type=int, default=30, help="how many param names to print")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    print("Top-level keys:", list(ckpt.keys()))

    # Show config-ish block if present
    cfg = ckpt.get("cfg") or ckpt.get("config") or ckpt.get("hparams")
    if cfg:
        print("\n[cfg] (subset):")
        subset = {
            k: cfg.get(k)
            for k in [
                "arch",
                "model",
                "encoder",
                "backbone",
                "num_classes",
                "in_channels",
                "seg_channels",
                "det",
            ]
            if k in cfg
        }
        pprint.pprint(subset, indent=2)

    # Pick a likely state_dict
    for k in ["model_state", "model_state_dict", "state_dict", "weights", "params", "state"]:
        if k in ckpt and isinstance(ckpt[k], dict):
            sd = ckpt[k]
            break
    else:
        sd = {}

    print(f"\n[state_dict] {len(sd)} tensors; first {args.max_keys} keys:")
    for i, (k, v) in enumerate(sd.items()):
        if i >= args.max_keys:
            break
        try:
            shp = tuple(v.shape)  # works for tensors/arrays
        except Exception:
            shp = "n/a"
        print(f"  {k:50s} {shp}")


if __name__ == "__main__":
    main()
