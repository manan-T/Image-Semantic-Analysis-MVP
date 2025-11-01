import numpy as np
from fastapi.testclient import TestClient

import drshym.serve.api as api


# ---- Fake httpx async client that returns a Triton-like reply (1x2x512x512 logits)
class _FakeResp:
    def __init__(self, status_code=200, json_data=None, text="ok"):
        self.status_code = status_code
        self._json = json_data
        self.text = text

    def json(self):
        return self._json


class _FakeAsyncClient:
    def __init__(self, *a, **kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        pass

    async def post(self, url, json=None, content=None, **kw):
        # Produce deterministic logits: channel-1 slightly higher than channel-0
        # Triton reply shape is flattened 1*2*512*512
        h = w = 512
        ch0 = np.zeros((h, w), dtype=np.float32)
        ch1 = np.ones((h, w), dtype=np.float32) * 0.6
        flat = np.stack([ch0, ch1], axis=0).reshape(-1).astype(float).tolist()
        return _FakeResp(200, {"outputs": [{"name": "output", "data": flat}]}, "ok")


def test_predict_medical_schema(monkeypatch):
    # Patch httpx.AsyncClient used by the API so no real network happens
    import httpx

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient, raising=True)

    client = TestClient(api.app)

    # Build a valid 3x512x512 image tensor as nested lists of floats
    img = np.ones((3, 512, 512), dtype=np.float32) * 0.5
    payload = {"image": img.tolist(), "thr": 0.5}

    r = client.post("/medical/predict", json=payload)
    assert r.status_code == 200, r.text
    js = r.json()

    # Basic shape/fields checks
    assert "ms" in js and "thr" in js and "prob_shape" in js and "mask" in js
    assert js["prob_shape"] == [512, 512]
    # mask should be 512x512 of 0/1 ints
    assert isinstance(js["mask"], list) and len(js["mask"]) == 512 and len(js["mask"][0]) == 512
    # threshold echoed
    assert abs(js["thr"] - 0.5) < 1e-6
