import os, numpy as np
from pathlib import Path
from PIL import Image

# --- medical (fake PNGs standing in; real runs will be DICOM) ---
for i in range(20):
    arr = (np.random.rand(1024,1024)*255).astype("uint8")
    Image.fromarray(arr).save(f"data/raw/medical/{i:02d}.png")

# --- satellite ---
for i in range(20):
    arr = (np.random.rand(512,512,3)*255).astype("uint8")
    Image.fromarray(arr).save(f"data/raw/satellite/{i:02d}.tif")

# --- industrial ---
for i in range(20):
    arr = (np.random.rand(1024,1024,3)*255).astype("uint8")
    Image.fromarray(arr).save(f"data/raw/industrial/{i:02d}.png")