import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import requests
from PIL import Image


def _load_image_3x512x512(path: str | None) -> np.ndarray:
    if path is None:
        # constant gray image for demo
        arr = np.ones((512, 512), dtype=np.float32) * 0.55
    else:
        img = Image.open(path).convert("L").resize((512, 512))
        arr = np.asarray(img, dtype=np.float32) / 255.0
    chw = np.stack([arr, arr, arr], axis=0)  # 3x512x512
    return chw


def _overlay_mask_png(base_gray: np.ndarray, mask: np.ndarray, out_png: str):
    """base_gray: (512,512) float 0..1, mask: (512,512) {0,1}"""
    base = (np.clip(base_gray, 0, 1) * 255).astype(np.uint8)
    rgb = np.stack([base, base, base], axis=-1)
    img = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    # red overlay where mask==1
    overlay = Image.new("RGBA", img.size, (255, 0, 0, 0))
    alpha = mask.astype(np.uint8) * 140  # semi-transparent
    red = Image.new("L", img.size, 255)
    ov = Image.merge(
        "RGBA",
        (red, Image.new("L", img.size, 0), Image.new("L", img.size, 0), Image.fromarray(alpha)),
    )
    out = Image.alpha_composite(img, ov)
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

    # call predict
    url = f"{args.host}/{args.domain}/predict"
    r = requests.post(url, json=payload, headers=headers)
    if r.status_code != 200:
        print("Predict failed:", r.status_code, r.text)
        return 2
    j = r.json()
    req_id = j["request_id"]
    mask = np.asarray(j["mask"], dtype=np.uint8)
    prov_path = Path(j["provenance_path"])

    # make overlay
    out_dir_over = Path("runs/overlays")
    out_dir_over.mkdir(parents=True, exist_ok=True)
    overlay_png = out_dir_over / f"{req_id}_overlay.png"
    _overlay_mask_png(chw[0], mask, str(overlay_png))

    # make bundle zip
    out_dir_zip = Path("runs/bundles")
    out_dir_zip.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir_zip / f"{req_id}.zip"
    meta = {
        "request_id": req_id,
        "domain": args.domain,
        "thr": args.thr,
        "annotator_id": args.annot,
        "gateway_host": args.host,
        "provenance_json": str(prov_path),
        "overlay_png": str(overlay_png),
    }
    tmp_payload = out_dir_zip / f"{req_id}_payload.json"
    tmp_payload.write_text(json.dumps(payload)[:2000])  # trim if huge

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(prov_path, arcname=f"{req_id}/audit.json")
        z.write(overlay_png, arcname=f"{req_id}/overlay.png")
        z.write(tmp_payload, arcname=f"{req_id}/payload.json")
        z.writestr(
            f"{req_id}/README.txt",
            "DrShym Day-6 demo bundle\n\n"
            "- audit.json: provenance & thresholds\n"
            "- overlay.png: mask overlay for easy XAI visualization\n"
            "- payload.json: request payload (cropped)\n",
        )

    print("OK")
    print(" audit:", prov_path)
    print(" overlay:", overlay_png)
    print(" bundle:", zip_path)


if __name__ == "__main__":
    raise SystemExit(main())
