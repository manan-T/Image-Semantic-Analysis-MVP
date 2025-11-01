import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

st.set_page_config(page_title="DrShym Reviewer", layout="wide")

queue_path = st.sidebar.text_input("Queue JSONL", "data/processed/medical/queue_round1.jsonl")
labels_dir = Path(st.sidebar.text_input("Labels out dir", "data/processed/medical/labels"))
labels_dir.mkdir(parents=True, exist_ok=True)


def load_queue(p):
    rows = []
    pp = Path(p)
    if not pp.exists():
        return rows
    with pp.open("r") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


rows = load_queue(queue_path)
st.sidebar.write(f"{len(rows)} items")

if len(rows) == 0:
    st.info("Queue empty.")
    st.stop()

idx = st.sidebar.number_input("Index", 0, len(rows) - 1, 0)
rec = rows[idx]
imgp = rec.get("provenance", {}).get("path") or rec.get("image_path")
if not imgp or not Path(imgp).exists():
    st.error("Image path missing/not found")
    st.stop()

img_bgr = cv2.imread(imgp, cv2.IMREAD_COLOR)
img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

st.image(img, caption=Path(imgp).name, use_column_width=True)

# Basic adjusters
col1, col2, col3 = st.columns(3)
with col1:
    do_erode = st.button("Erode")
with col2:
    do_dilate = st.button("Dilate")
with col3:
    do_accept = st.button("Accept & Save")

# Start from any existing mask_path, else empty
mask = np.zeros(img.shape[:2], dtype=np.uint8)
mp = rec.get("mask_path")
if mp and Path(mp).exists():
    m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
    if m is not None:
        mask = (m > 0).astype(np.uint8)

k = np.ones((3, 3), np.uint8)
if do_erode:
    mask = cv2.erode(mask, k, iterations=1)
if do_dilate:
    mask = cv2.dilate(mask, k, iterations=1)

overlay = img.copy()
overlay[mask > 0] = (overlay[mask > 0] * 0.4 + np.array([255, 0, 0]) * 0.6).astype(np.uint8)
st.image(overlay, caption="Overlay", use_column_width=True)

if do_accept:
    outp = labels_dir / (Path(imgp).stem + "_review.png")
    cv2.imwrite(str(outp), (mask * 255).astype("uint8"))
    st.success(f"Saved {outp}")
