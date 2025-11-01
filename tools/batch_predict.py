import argparse
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

import requests
from PIL import Image


def b64_of(p: Path) -> str:
    img = Image.open(p).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True, help='Glob of input images (e.g. "samples/*.png")')
    ap.add_argument(
        "--domain",
        default="medical",
        choices=["medical", "satellite", "industrial"],
        help="DrShym domain",
    )
    ap.add_argument(
        "--gateway", default=os.getenv("GATEWAY_URL", "http://localhost:9000"), help="API base URL"
    )
    ap.add_argument("--out_jsonl", default="batch_out.jsonl", help="Output JSONL path")
    ap.add_argument("--explain", action="store_true", help="Request XAI overlays/attributions")
    ap.add_argument("--thr", type=float, default=None, help="Optional score threshold override")
    args = ap.parse_args()

    files = sorted(Path().glob(args.glob))
    if not files:
        print(f"[Batch] no files matched: {args.glob}", file=sys.stderr)
        sys.exit(1)

    url = f"{args.gateway.rstrip('/')}/v1/segment"  # <-- correct route
    t0 = time.time()
    ok, err = 0, 0

    with open(args.out_jsonl, "w") as w:
        for p in files:
            payload = {
                "domain": args.domain,
                "image_b64": b64_of(p),
                "options": {"explain": args.explain},
            }
            if args.thr is not None:
                payload["options"]["thresholds"] = {"default": args.thr}

            try:
                r = requests.post(url, json=payload, timeout=120)
                r.raise_for_status()
                js = r.json()
                out = {"path": str(p), "domain": args.domain, "resp": js}
                w.write(json.dumps(out) + "\n")
                ok += 1
            except requests.HTTPError as e:
                err_rec = {
                    "path": str(p),
                    "domain": args.domain,
                    "error": f"HTTP {e.response.status_code}",
                    "text": e.response.text,
                }
                w.write(json.dumps(err_rec) + "\n")
                err += 1
            except Exception as e:
                err_rec = {"path": str(p), "domain": args.domain, "error": repr(e)}
                w.write(json.dumps(err_rec) + "\n")
                err += 1

    dt = time.time() - t0
    print(
        f"[Batch] processed={len(files)} ok={ok} err={err} elapsed_sec={dt:.2f} rps={len(files)/max(dt,1e-6):.2f}"
    )


if __name__ == "__main__":
    main()
