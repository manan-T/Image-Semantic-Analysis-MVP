# scripts/make_industrial_boxes.py
import json
from pathlib import Path

import cv2

INP = Path("data/processed/industrial/records.jsonl")
OUT = Path("data/processed/industrial/records_det.jsonl")
OUT.parent.mkdir(parents=True, exist_ok=True)


def get_by_path(d, dotted):
    cur = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def rect_to_yolo(cx, cy, w, h, W, H):
    return [cx / W, cy / H, w / W, h / H]


n_in, n_out = 0, 0
with INP.open("r") as fin, OUT.open("w") as fout:
    for line in fin:
        n_in += 1
        rec = json.loads(line)
        img_path = get_by_path(rec, "provenance.path") or rec.get("image_path")
        if not img_path:
            continue
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        # Otsu threshold—treat brighter blobs as potential defects (toy)
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Largest few blobs → pseudo defects
        conts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        conts = sorted(conts, key=cv2.contourArea, reverse=True)

        boxes, labels = [], []
        for c in conts[:3]:
            x, y, w, h = cv2.boundingRect(c)
            area = (w * h) / (W * H)
            if area < 0.002:  # skip tiny noise
                continue
            cx, cy = x + w / 2, y + h / 2
            boxes.append(rect_to_yolo(cx, cy, w, h, W, H))
            labels.append(1)  # 1 = defect (binary)

        new_rec = dict(rec)
        new_rec["image_path"] = img_path  # convenient flat key
        new_rec["boxes"] = boxes  # can be [] for negatives
        new_rec["labels"] = labels
        fout.write(json.dumps(new_rec) + "\n")
        n_out += 1

print(f"Read {n_in} lines -> Wrote {n_out} lines to {OUT}")
