import base64
import io

from locust import HttpUser, between, task
from PIL import Image


def _img_b64():
    img = Image.new("L", (64, 64), color=180).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


IMG = _img_b64()


class GatewayUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task
    def predict(self):
        self.client.post("/predict", json={"image_b64": IMG})
