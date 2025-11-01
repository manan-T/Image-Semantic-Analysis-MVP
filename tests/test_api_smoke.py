import os

os.environ["MOCK_INFER"] = "1"

from fastapi.testclient import TestClient

from drshym.serve.api import app


def test_health_and_segment_mock():
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200
    # minimal payload
    r = client.post("/v1/segment", json={"image_b64": "ZmFrZQ==", "domain": "medical"})
    assert r.status_code == 200
    js = r.json()
    assert isinstance(js, dict)
