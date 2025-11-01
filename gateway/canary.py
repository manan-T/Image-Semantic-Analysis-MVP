import os
import random


def choose_model(default_model: str, canary_model: str | None = None) -> tuple[str, str]:
    """
    Returns (selected_model, reason).
    Env:
      CANARY_WEIGHT: "0.0..1.0"
      FORCE_MODEL: "v1" | "v2"  (QA override via header mapped to env by proxy or test harness)
    """
    force = os.getenv("FORCE_MODEL")
    if force in ("v1", "v2") and canary_model:
        return (default_model if force == "v1" else canary_model, f"forced:{force}")

    w = float(os.getenv("CANARY_WEIGHT", "0.0"))
    if (canary_model is None) or (w <= 0.0):
        return (default_model, "default_only")
    if w >= 1.0:
        return (canary_model, "full_canary")

    r = random.random()
    return (canary_model, "canary") if r < w else (default_model, "default")
