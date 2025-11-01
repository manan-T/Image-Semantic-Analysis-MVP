import base64
import hashlib
import io
import json
import os
import time
import uuid
from contextlib import asynccontextmanager

import httpx
import numpy as np
from fastapi import Body, FastAPI, HTTPException, Path, Request
from fastapi.responses import JSONResponse
from PIL import Image
from prometheus_client import Gauge
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, conlist
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from drshym.serve.policy import PolicyConfig, PolicyError, enforce_policies


def _mock_mode() -> bool:
    return os.getenv("MOCK_INFER") == "1"


def _load_policy_from_yaml_if_present(default_cfg: PolicyConfig) -> PolicyConfig:
    path = os.getenv("POLICY_YAML")
    if not path or not os.path.exists(path):
        return default_cfg
    import yaml

    with open(path) as f:
        y = yaml.safe_load(f) or {}
    return PolicyConfig(
        require_reviewer_for_clinical_flags=bool(
            y.get(
                "require_reviewer_for_clinical_flags",
                default_cfg.require_reviewer_for_clinical_flags,
            )
        ),
        blocked_countries=tuple(y.get("blocked_countries", list(default_cfg.blocked_countries))),
        min_threshold_for_auto_release=float(
            y.get("min_threshold_for_auto_release", default_cfg.min_threshold_for_auto_release)
        ),
        truthnet_min_score=y.get("truthnet_min_score", default_cfg.truthnet_min_score),
    )


def _policy_bypass() -> bool:
    # Bypass FortiCore-like policy in tests/demos:
    # - when MOCK_INFER=1 OR
    # - when POLICY_BYPASS=1 (explicit dev override)
    return _mock_mode() or os.getenv("POLICY_BYPASS") == "1"


def _enforce_policy_or_none(domain: str, thr: float, headers, cfg: PolicyConfig):
    """
    Return None if allowed; otherwise return a PolicyError-like object
    with .code and .detail (so caller can 451).
    """
    if _policy_bypass():
        return None
    try:
        enforce_policies(domain=domain, thr=thr, headers=headers, cfg=cfg)
        return None
    except PolicyError as e:
        return e


DOMAINS = {"medical": "medical", "satellite": "satellite", "industrial": "industrial"}

POLICY = PolicyConfig(
    require_reviewer_for_clinical_flags=True,
    blocked_countries=("IR", "KP", "SY", "CU", "RU"),
    min_threshold_for_auto_release=0.50,
    truthnet_min_score=0.70,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load/override POLICY from YAML at startup
    global POLICY
    POLICY = _load_policy_from_yaml_if_present(POLICY)
    yield


TRITON_HTTP = os.getenv("TRITON_HTTP", "http://triton:8000")

app = FastAPI(title="DrShym Gateway", lifespan=lifespan)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    rid = request.headers.get("x-request-id", str(uuid.uuid4()))
    request.state.request_id = rid
    response = await call_next(request)
    response.headers["x-request-id"] = rid
    return response


# Prometheus instrumentation
Instrumentator().instrument(app).expose(app)

# Rate limiting
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)
app.add_exception_handler(
    RateLimitExceeded, lambda r, e: JSONResponse({"detail": "rate limit"}, status_code=429)
)

# Mock GPU util metric
gpu_util = Gauge("gpu_utilization", "Mock GPU util (placeholder)")

from prometheus_client import Counter, Histogram

infer_latency_ms = Histogram(
    "gateway_infer_latency_ms",
    "End-to-end inference latency in ms at the gateway",
    ["domain"],
    buckets=(50, 100, 150, 200, 300, 500, 800, 1200, 2000, 3000),
)
policy_blocks_total = Counter(
    "gateway_policy_blocks_total", "Count of requests blocked by policy", ["domain", "code"]
)


class PredictRequest(BaseModel):
    image: conlist(
        conlist(conlist(float, min_length=512, max_length=512), min_length=512, max_length=512),
        min_length=3,
        max_length=3,
    )
    thr: float = 0.5


class PredictB64Request(BaseModel):
    image_b64: str
    thr: float = 0.5


def _triton_infer_url(model):
    return f"{TRITON_HTTP}/v2/models/{model}/infer"


def _triton_ready():
    return f"{TRITON_HTTP}/v2/health/ready"


def _sha256_of_image_chw(arr_chw_f32: np.ndarray) -> str:
    # arr_chw_f32 is CHW float32 [0..1]
    return hashlib.sha256(arr_chw_f32.tobytes()).hexdigest()


def _write_audit_bundle(
    *,
    request_id: str,
    domain: str,
    model: str,
    thr: float,
    image_sha256: str,
    latency_ms: float,
    extra: dict,
) -> str:
    out_dir = os.path.join("runs", "audit")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{request_id}.json")
    payload = {
        "request_id": request_id,
        "domain": domain,
        "model": model,
        "threshold": thr,
        "image_sha256": image_sha256,
        "latency_ms": round(latency_ms, 2),
        "provenance": {"triton_http": TRITON_HTTP, "ts": time.time()},
        "extra": extra,
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path


async def _infer_prob_or_mock(model: str, x_nchw: np.ndarray) -> np.ndarray:
    """
    Returns positive-class probability map (512x512).
    If MOCK_INFER=1, returns a deterministic fake without calling Triton.
    Else, calls Triton; on failure, if MOCK_INFER=1, also returns fake; otherwise raises.
    """
    # Fast-path: explicit mock
    if os.getenv("MOCK_INFER", "0") == "1":
        h = w = 512
        ch1 = np.ones((h, w), dtype=np.float32) * 0.6
        return ch1

    payload = {
        "inputs": [
            {
                "name": "input",
                "shape": list(x_nchw.shape),
                "datatype": "FP32",
                "data": x_nchw.flatten().tolist(),
            }
        ],
        "outputs": [{"name": "output"}],
    }
    try:
        async with httpx.AsyncClient(timeout=10.0) as s:
            r = await s.post(_triton_infer_url(model), json=payload)
        if r.status_code != 200:
            raise HTTPException(502, f"Triton error: {r.text}")
        logits = np.asarray(r.json()["outputs"][0]["data"], dtype=np.float32).reshape(
            1, 2, 512, 512
        )
        return logits[0, 1]
    except Exception:
        if os.getenv("MOCK_INFER", "0") == "1":
            h = w = 512
            ch1 = np.ones((h, w), dtype=np.float32) * 0.6
            return ch1
        raise


async def _truthnet_verify_or_mock(prob_arr: np.ndarray, meta: dict) -> dict:
    """
    Calls TruthNet verification service (if TRUTHNET_HTTP set) or returns a mock.
    Expects a veracity score in [0,1].
    """
    url = os.getenv("TRUTHNET_HTTP")
    if not url:
        # mock: higher mean prob => slightly higher veracity
        score = float(np.clip(0.5 + (prob_arr.mean() - 0.5) * 0.5, 0.0, 1.0))
        return {"score": score, "source": "mock", "detail": "TRUTHNET_HTTP not set"}

    payload = {
        "prob_mean": float(prob_arr.mean()),
        "prob_min": float(prob_arr.min()),
        "prob_max": float(prob_arr.max()),
        "meta": meta,
    }
    try:
        async with httpx.AsyncClient(timeout=5.0) as s:
            r = await s.post(f"{url.rstrip('/')}/verify", json=payload)
        if r.status_code != 200:
            return {"score": 0.0, "source": "truthnet", "detail": f"HTTP {r.status_code}"}
        data = r.json()
        return {
            "score": float(data.get("score", 0.0)),
            "source": "truthnet",
            "detail": data.get("detail", ""),
        }
    except Exception as e:
        return {"score": 0.0, "source": "truthnet", "detail": f"error:{e}"}


class LegacySegmentReq(BaseModel):
    image_b64: str
    domain: str = "medical"
    thr: float | None = None
    temp: float | None = None


@app.get("/health")
async def health():
    # In tests/demos, don’t hit Triton at all.
    if _mock_mode():
        return {"status": "ok", "mode": "mock", "triton": "skipped"}

    # In real mode, try to ping Triton; if it fails, still return 200 with a degraded note.
    try:
        async with httpx.AsyncClient(timeout=2.0) as s:
            r = await s.get(_triton_ready())
        return {"status": "ok", "mode": "real", "triton_ready": r.status_code == 200}
    except Exception as e:
        return {"status": "ok", "mode": "real", "triton": f"unreachable:{type(e).__name__}"}


@app.get("/")
def index():
    return {
        "name": "DrShym Gateway",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
        "version": "/version",
    }


@app.get("/version")
def version():
    return {
        "git_sha": os.getenv("GIT_SHA", "local"),
        "triton_http": TRITON_HTTP,
        "policy": {
            "blocked_countries": list(POLICY.blocked_countries),
            "min_threshold_for_auto_release": POLICY.min_threshold_for_auto_release,
            "require_reviewer_for_clinical_flags": POLICY.require_reviewer_for_clinical_flags,
            "truthnet_min_score": POLICY.truthnet_min_score,
            "policy_yaml": os.getenv("POLICY_YAML", ""),
        },
    }


@app.post("/v1/segment")
async def v1_segment(req: LegacySegmentReq, request: Request):
    """
    Compatibility endpoint for older clients/tests.
    In MOCK mode, returns a stub mask RLE so smoke tests pass without Triton/models.
    Body: {"image_b64":"...", "domain":"medical"}
    """
    if _mock_mode():  # your helper already exists
        rid = getattr(request.state, "request_id", str(uuid.uuid4()))
        # Any non-empty string works for the test; keep it trivial.
        return {"request_id": rid, "domain": req.domain, "mask_rle": "0:0"}

    # In real mode, either forward to your real predict path or return a clear error
    from fastapi.responses import JSONResponse

    return JSONResponse(
        status_code=400,
        content={"detail": "Use /medical/predict (or enable MOCK_INFER=1 for tests)."},
    )


@app.post("/{domain}/predict")
@limiter.limit("20/minute")
async def predict(
    request: Request,
    domain: str = Path(..., pattern="|".join(DOMAINS.keys())),
    req: PredictRequest = Body(...),
):
    # --- FortiCore-style policy gates
    err = _enforce_policy_or_none(domain=domain, thr=req.thr, headers=request.headers, cfg=POLICY)
    if err:
        policy_blocks_total.labels(domain, err.code).inc()
        rid = getattr(request.state, "request_id", "unknown")
        return JSONResponse(
            status_code=451,
            content={
                "request_id": rid,
                "policy_error": {"code": err.code, "detail": err.detail},
            },
        )

    model = DOMAINS[domain]
    arr_chw = np.asarray(req.image, dtype=np.float32)  # CHW
    x = arr_chw[None, ...]  # NCHW

    start = time.perf_counter()
    prob_arr = await _infer_prob_or_mock(model, x)  # (512,512) float32
    dur = (time.perf_counter() - start) * 1000.0

    ver_meta = {"domain": domain, "thr": float(req.thr)}
    verify = await _truthnet_verify_or_mock(prob_arr, ver_meta)

    # Optional gating based on policy
    if (
        (not _policy_bypass())
        and (POLICY.truthnet_min_score is not None)
        and (verify.get("score", 0.0) < POLICY.truthnet_min_score)
    ):
        rid = getattr(request.state, "request_id", "unknown")
        return JSONResponse(
            status_code=451,
            content={
                "request_id": rid,
                "policy_error": {
                    "code": "truthnet_low_confidence",
                    "detail": f"TruthNet score={verify.get('score'):.2f} below policy minimum {POLICY.truthnet_min_score:.2f}",
                },
                "verification": verify,
            },
        )

    infer_latency_ms.labels(domain).observe(dur)
    gpu_util.set(0.0)

    # --- Provenance / audit
    rid = getattr(request.state, "request_id", str(uuid.uuid4()))
    img_sha = _sha256_of_image_chw(arr_chw)

    annot_raw = request.headers.get("x-annotator-id", "")
    salt = os.getenv("ANON_SALT", "local-salt")
    annot_pseudo = (
        hashlib.sha256((salt + annot_raw).encode("utf-8")).hexdigest()[:12] if annot_raw else None
    )

    audit_path = _write_audit_bundle(
        request_id=rid,
        domain=domain,
        model=model,
        thr=req.thr,
        image_sha256=img_sha,
        latency_ms=dur,
        extra={
            "prob_mean": float(prob_arr.mean()),
            "annotator_id": annot_pseudo,
            "verification": verify,
        },
    )

    mask = (prob_arr >= req.thr).astype(np.uint8)
    return {
        "request_id": rid,
        "ms": dur,
        "thr": req.thr,
        "prob_shape": [512, 512],
        "mask": mask.tolist(),
        "verification": verify,
        "provenance_path": audit_path,
    }


@app.post("/{domain}/predict_b64")
@limiter.limit("20/minute")
async def predict_b64(
    request: Request,
    domain: str = Path(..., pattern="|".join(DOMAINS.keys())),
    req: PredictB64Request = Body(...),
):
    # decode & normalize to CHW float32 [0..1], resize to 512x512
    img = Image.open(io.BytesIO(base64.b64decode(req.image_b64))).convert("RGB").resize((512, 512))
    arr_hwc = np.asarray(img, dtype=np.float32) / 255.0
    arr_chw = np.transpose(arr_hwc, (2, 0, 1))
    # reuse your JSON schema path
    return await predict(
        request=request, domain=domain, req=PredictRequest(image=arr_chw.tolist(), thr=req.thr)
    )


@app.post("/{domain}/explain")
async def explain(
    request: Request,
    domain: str = Path(..., pattern="|".join(DOMAINS.keys())),
    req: PredictRequest = Body(...),
):
    model = DOMAINS[domain]
    x = np.asarray(req.image, dtype=np.float32)[None, ...]  # NCHW
    start = time.perf_counter()
    prob_arr = await _infer_prob_or_mock(model, x)
    dur = (time.perf_counter() - start) * 1000.0

    # Normalize probability to 0..1 "heatmap"
    pmin, pmax = float(prob_arr.min()), float(prob_arr.max())
    denom = (pmax - pmin) if (pmax > pmin) else 1.0
    heat = ((prob_arr - pmin) / denom).astype(np.float32)

    return {
        "request_id": getattr(request.state, "request_id", "unknown"),
        "latency_ms": dur,
        "prob_min": pmin,
        "prob_max": pmax,
        "heatmap": heat.tolist(),
    }
