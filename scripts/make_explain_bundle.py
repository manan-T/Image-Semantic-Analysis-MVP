import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import requests
from PIL import Image


def _load_image_3x512x512(path: str | None) -> np.ndarray:
    if path is None:
        arr = np.ones((512, 512), dtype=np.float32) * 0.55
    else:
        img = Image.open(path).convert("L").resize((512, 512))
        arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.stack([arr, arr, arr], axis=0)


def _overlay_heat_png(base_gray: np.ndarray, heat: np.ndarray, out_png: str):
    """
    base_gray: (512,512) 0..1
    heat:      (512,512) 0..1  (from /explain)
    Composites a simple red->yellow heat overlay with alpha proportional to heat.
    """
    base = (np.clip(base_gray, 0, 1) * 255).astype(np.uint8)
    rgb = np.stack([base, base, base], axis=-1)
    base_rgba = Image.fromarray(rgb, mode="RGB").convert("RGBA")

    # Build colored overlay: R=255*heat, G=180*heat, B=0; alpha=160*heat
    r = (heat * 255).clip(0, 255).astype(np.uint8)
    g = (heat * 180).clip(0, 255).astype(np.uint8)
    b = np.zeros_like(r, dtype=np.uint8)
    a = (heat * 160).clip(0, 160).astype(np.uint8)
    overlay = Image.merge(
        "RGBA", (Image.fromarray(r), Image.fromarray(g), Image.fromarray(b), Image.fromarray(a))
    )
    out = Image.alpha_composite(base_rgba, overlay)
    out.save(out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:9000")
    ap.add_argument("--domain", default="medical", choices=["medical", "satellite", "industrial"])
    ap.add_argument("--thr", type=float, default=0.55)
    ap.add_argument("--image", help="optional input image (png/jpg). Resized to 512x512.")
    ap.add_argument("--annot", default="ann_42")
    ap.add_argument("--geo", default="US")
    ap.add_argument("--phi", default="true")
    ap.add_argument("--reviewer", default="true")
    args = ap.parse_args()

    chw = _load_image_3x512x512(args.image)
    payload = {"image": chw.tolist(), "thr": float(args.thr)}
    headers = {
        "x-phi-scrubbed": args.phi,
        "x-geo-country": args.geo,
        "x-reviewer-approved": args.reviewer,
        "x-annotator-id": args.annot,
    }

    # 1) predict to get audit + mask (kept in bundle)
    r = requests.post(f"{args.host}/{args.domain}/predict", json=payload, headers=headers)
    if r.status_code != 200:
        print("predict failed:", r.status_code, r.text)
        return 2
    j_pred = r.json()
    req_id = j_pred["request_id"]
    prov_path = Path(j_pred["provenance_path"])

    # 2) explain to get continuous heat
    r2 = requests.post(f"{args.host}/{args.domain}/explain", json=payload, headers=headers)
    if r2.status_code != 200:
        print("explain failed:", r2.status_code, r2.text)
        return 3
    heat = np.asarray(r2.json()["heatmap"], dtype=np.float32)  # 0..1

    # Make heat overlay PNG
    out_dir = Path("runs/overlays")
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_png = out_dir / f"{req_id}_heat_overlay.png"
    _overlay_heat_png(chw[0], heat, str(overlay_png))

    # Bundle
    out_zip_dir = Path("runs/bundles")
    out_zip_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_zip_dir / f"{req_id}_explain.zip"
    meta = {
        "request_id": req_id,
        "domain": args.domain,
        "thr": args.thr,
        "annotator_id": args.annot,
        "gateway_host": args.host,
        "provenance_json": str(prov_path),
        "heat_overlay_png": str(overlay_png),
        "explain_stats": {
            "min": float(heat.min()),
            "max": float(heat.max()),
            "mean": float(heat.mean()),
        },
    }
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(prov_path, arcname=f"{req_id}/audit.json")
        z.write(overlay_png, arcname=f"{req_id}/heat_overlay.png")
        z.writestr(f"{req_id}/meta.json", json.dumps(meta, indent=2))
        z.writestr(
            f"{req_id}/README.txt",
            "DrShym Day-6 explain bundle\n\n"
            "- audit.json: provenance\n"
            "- heat_overlay.png: continuous attribution overlay\n"
            "- meta.json: quick stats\n",
        )
    print("OK")
    print(" audit:", prov_path)
    print(" heat_overlay:", overlay_png)
    print(" bundle:", zip_path)


if __name__ == "__main__":
    raise SystemExit(main())
