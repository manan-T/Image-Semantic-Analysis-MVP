# app.py
import time

import httpx
import numpy as np
from fastapi import Body, FastAPI, HTTPException, Path, Request
from fastapi.responses import JSONResponse
from prometheus_client import Gauge
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

TRITON_HTTP = "http://triton:8000"  # docker-compose service name

app = FastAPI(title="DrShym Gateway")

# Metrics
Instrumentator().instrument(app).expose(app)  # /metrics
gpu_util = Gauge("gpu_utilization", "Mock GPU util (placeholder)")
input_mean = Gauge("input_mean_intensity", "Mean input pixel value (0-1)")

# Rate limiting
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)
app.add_exception_handler(
    RateLimitExceeded, lambda r, e: JSONResponse({"detail": "rate limit"}, status_code=429)
)

DOMAINS = {"medical": "medical", "satellite": "satellite", "industrial": "industrial"}


class PredictRequest(BaseModel):
    # Expect a CHW = (3, 512, 512) nested list of floats in [0,1]
    image: list[list[list[float]]]
    thr: float = 0.5


def _triton_infer_url(model):
    return f"{TRITON_HTTP}/v2/models/{model}/infer"


def _triton_ready():
    return f"{TRITON_HTTP}/v2/health/ready"


@app.get("/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=1.0) as s:
            r = await s.get(f"{TRITON_HTTP}/v2/health/ready")
        return {"triton_ready": r.status_code == 200}
    except Exception as e:
        return {"triton_ready": False, "error": str(e)}


@app.post("/{domain}/predict")
@limiter.limit("20/minute")
async def predict(
    request: Request,  # <-- REQUIRED for slowapi to read client info
    domain: str = Path(..., pattern="|".join(DOMAINS.keys())),
    req: PredictRequest = Body(...),
):
    model = DOMAINS[domain]
    x = np.asarray(req.image, dtype=np.float32)[None, ...]  # (1,3,512,512)

    # shape check (keep this from earlier fix)
    if x.ndim != 4 or x.shape[1:] != (3, 512, 512):
        raise HTTPException(422, f"image must be shape (3,512,512); got {list(x.shape[1:])}")

    mean_intensity = float(np.mean(x))
    payload = {
        "inputs": [
            {
                "name": "images",
                "shape": list(x.shape),
                "datatype": "FP32",
                "data": x.flatten().tolist(),
            }
        ],
        "outputs": [{"name": "logits"}],
    }

    start = time.perf_counter()
    async with httpx.AsyncClient(timeout=10.0) as s:
        r = await s.post(_triton_infer_url(model), json=payload)
    if r.status_code != 200:
        raise HTTPException(502, f"Triton error: {r.text}")

    logits = np.asarray(r.json()["outputs"][0]["data"], dtype=np.float32).reshape(1, 2, 512, 512)
    prob = logits[0, 1]
    mask = (prob >= req.thr).astype(np.uint8)

    gpu_util.set(0.0)
    input_mean.set(mean_intensity)
    dur = (time.perf_counter() - start) * 1000.0

    return {
        "ms": dur,
        "thr": req.thr,
        "prob_shape": [512, 512],
        "mean_intensity": mean_intensity,
        "mask": mask.tolist(),
    }


@app.post("/{domain}/explain")
async def explain(domain: str, req: PredictRequest):
    # call our own predict to reuse logic
    async with httpx.AsyncClient(timeout=15.0) as s:
        r = await s.post(f"http://localhost:8001/{domain}/predict", json=req.model_dump())
    r.raise_for_status()
    j = r.json()
    return {"mean_prob": float(np.mean(j["mask"])), "latency_ms": j["ms"]}
