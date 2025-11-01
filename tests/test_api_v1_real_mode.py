from fastapi.testclient import TestClient

from drshym.serve.api import app


def test_v1_segment_real_mode_returns_400(monkeypatch):
    # ensure MOCK is off and no policy bypass
    monkeypatch.delenv("MOCK_INFER", raising=False)
    monkeypatch.delenv("POLICY_BYPASS", raising=False)

    client = TestClient(app)
    r = client.post("/v1/segment", json={"image_b64": "ZmFrZQ==", "domain": "medical"})
    assert r.status_code == 400
    assert "Use /medical/predict" in r.text
