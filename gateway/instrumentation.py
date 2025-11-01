import logging
import os
import time
import uuid
from collections.abc import Callable

from fastapi import Request, Response
from pythonjsonlogger import jsonlogger


def configure_logging():
    handler = logging.StreamHandler()
    fmt = jsonlogger.JsonFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    handler.setFormatter(fmt)
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(os.getenv("LOG_LEVEL", "INFO"))


async def access_log_middleware(request: Request, call_next: Callable):
    start = time.time()
    req_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    try:
        response: Response = await call_next(request)
        status = response.status_code
        latency_ms = (time.time() - start) * 1000.0
    except Exception:
        status = 500
        latency_ms = (time.time() - start) * 1000.0
        logging.exception("gateway_exception", extra={"req_id": req_id})
        raise
    finally:
        logging.getLogger("access").info(
            "access",
            extra={
                "req_id": req_id,
                "path": request.url.path,
                "method": request.method,
                "status": status,
                "latency_ms": round(latency_ms, 2),
                "client_ip": request.client.host if request.client else None,
                "user_agent": request.headers.get("user-agent"),
            },
        )
    return response
