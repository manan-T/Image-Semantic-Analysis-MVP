# DrShym v0.1.0 — 5-min Demo

**What:** Segmentation across Medical, Satellite, Industrial QC  
**How:** DINOv2-S + U-Net, FastAPI, Prometheus, Repro scripts  
**Why it matters:** Faster triage, mapping, defect screening

**Live Flow:**  
1) Health check → `/health`  
2) Segment 3 images via `scripts/demo_walkthrough.py`  
3) Show masks + logs + metrics

**Guardrails:** seed control, model cards, risk register