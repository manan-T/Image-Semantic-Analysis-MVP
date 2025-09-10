from __future__ import annotations

from pydantic import BaseModel, Field


class DrShymRecord(BaseModel):
    """Unified IO contract across domains (v0.1).
    Extend but do not break existing fields to preserve forward compatibility.
    """

    image_id: str
    domain: str = Field(pattern="^(medical|satellite|industrial)$")
    modality: str | None = None  # e.g., "xray", "rgb"
    crs: str | None = None  # EPSG code or WKT (satellite)
    pixel_spacing: list[float] | None = None  # mm for medical, meters/pixel for geo
    channel_schema: str  # e.g., "L" (grayscale), "RGB"
    shape: list[int]  # [H, W] or [H, W, C]
    dtype: str  # numpy dtype string, e.g., "uint8"
    provenance: dict[str, str]  # paths, hash, loader version, etc.
    label_set: list[str] = []  # optional labels present
