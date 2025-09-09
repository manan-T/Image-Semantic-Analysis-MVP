from __future__ import annotations
from pydantic import BaseModel, Field
from typing import List, Dict, Optional


class DrShymRecord(BaseModel):
    """Unified IO contract across domains (v0.1).
    Extend but do not break existing fields to preserve forward compatibility.
    """
    image_id: str
    domain: str = Field(pattern="^(medical|satellite|industrial)$")
    modality: Optional[str] = None # e.g., "xray", "rgb"
    crs: Optional[str] = None # EPSG code or WKT (satellite)
    pixel_spacing: Optional[List[float]] = None # mm for medical, meters/pixel for geo
    channel_schema: str # e.g., "L" (grayscale), "RGB"
    shape: List[int] # [H, W] or [H, W, C]
    dtype: str # numpy dtype string, e.g., "uint8"
    provenance: Dict[str, str] # paths, hash, loader version, etc.
    label_set: List[str] = [] # optional labels present