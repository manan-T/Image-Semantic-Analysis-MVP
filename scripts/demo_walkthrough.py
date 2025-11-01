from __future__ import annotations

import argparse
import base64
import json
import pathlib

import httpx


def b64_of(path: str) -> str:
    return base64.b64encode(pathlib.Path(path).read_bytes()).decode("utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--medical_img", required=True)
    ap.add_argument("--satellite_img", required=True)
    ap.add_argument("--industrial_img", required=True)
    ap.add_argument("--api", default="http://127.0.0.1:9000")
    ap.add_argument("--out_dir", default="outputs/demo")
    args = ap.parse_args()

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cases = [
        ("medical", args.medical_img),
        ("satellite", args.satellite_img),
        ("industrial", args.industrial_img),
    ]

    with httpx.Client(base_url=args.api, timeout=10.0) as s:
        health = s.get("/health").json()
        (out / "health.json").write_text(json.dumps(health, indent=2))

        for domain, img in cases:
            payload = {"image_b64": b64_of(img), "domain": domain}
            r = s.post("/v1/segment", json=payload)
            r.raise_for_status()
            (out / f"{domain}.json").write_text(json.dumps(r.json(), indent=2))

    print(f"[demo] wrote artifacts to {out.resolve()}")


if __name__ == "__main__":
    main()
