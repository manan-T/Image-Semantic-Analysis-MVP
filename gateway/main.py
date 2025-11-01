from __future__ import annotations

import io
import os

import httpx
import numpy as np
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from drshym.gateway.canary import choose_model
from drshym.gateway.instrumentation import access_log_middleware, configure_logging
from drshym.monitoring.drift import DriftMonitor

TRITON_URL = os.getenv("TRITON_URL", "http://localhost:8000")
DOMAIN = os.getenv("DOMAIN", "medical")

# ---- Logging + middleware
configure_logging()
app = FastAPI(title="DrShym Gateway", version=os.getenv("GIT_SHA", "local"))
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.middleware("http")(access_log_middleware)

# ---- Drift setup (example feature: mean intensity)
FEATURE_BINS = {"mean_intensity": np.linspace(0.0, 1.0, 21)}
DRIFT = DriftMonitor(domain=DOMAIN, feature_bins=FEATURE_BINS)


class PredictRequest(BaseModel):
    image_b64: str = Field(..., description="PNG/JPEG base64")
    # (you already have schema + rate limit; keeping request small here)


class PredictResponse(BaseModel):
    model: str
    reason: str
    logits: dict[str, float] | None = None
    mask_b64: str | None = None
    drift: dict[str, float]  # {"psi": x, "kl": y}


async def _infer_via_triton(model_name: str, payload: bytes) -> dict:
    # Minimal placeholder: adapt to your current Triton inference call
    async with httpx.AsyncClient(timeout=30.0) as client:
        r = await client.post(f"{TRITON_URL}/v2/models/{model_name}/infer", content=payload)
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"triton error: {r.text}")
        return r.json()


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest, x_force_model: str | None = Header(default=None)):
    # 1) Decode image -> compute feature(s)
    import base64

    import PIL.Image as Image

    img = Image.open(io.BytesIO(base64.b64decode(req.image_b64))).convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    mean_intensity = float(arr.mean())

    # 2) Canary selection
    if x_force_model in ("v1", "v2"):
        os.environ["FORCE_MODEL"] = x_force_model
    model, reason = choose_model(
        default_model=os.getenv("MODEL_V1", "seg_unet_v1"),
        canary_model=os.getenv("MODEL_V2", None),
    )

    # 3) Call Triton
    # NOTE: convert payload to your model’s expected input (e.g., CHW float32 bytes)
    payload = arr.tobytes()  # replace with your real packer
    out = await _infer_via_triton(model, payload)

    # 4) Drift observation
    drift_stats = DRIFT.observe({"mean_intensity": np.array([mean_intensity])})
    psi, kl = drift_stats["mean_intensity"]

    return PredictResponse(
        model=model,
        reason=reason,
        logits=out.get("logits"),
        mask_b64=out.get("mask_b64"),
        drift={"psi": psi, "kl": kl},
    )
