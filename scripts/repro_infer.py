from __future__ import annotations

import argparse
import json
import pathlib
import time

from drshym.utils.seed import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=False, help="Path to .pth (optional in MOCK mode)")
    ap.add_argument("--glob", required=True, help='e.g. "data/test/*.png"')
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--thr", type=float, default=0.45)
    ap.add_argument("--temp", type=float, default=4.8)
    ap.add_argument("--out_dir", default="outputs/repro_infer")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    set_seed(args.seed)
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "infer_meta.json").write_text(
        json.dumps({"time": time.asctime(), "args": vars(args)}, indent=2)
    )

    # Minimal placeholder: write a manifest of files to process; your existing batch tools can consume it.
    files = [str(p) for p in pathlib.Path().glob(args.glob)]
    (out / "files.json").write_text(json.dumps({"files": files}, indent=2))


if __name__ == "__main__":
    main()
