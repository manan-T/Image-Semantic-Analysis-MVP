# DrShym: Image Semantic Analysis MVP

## Overview
DrShym is AllyIn’s image semantic analysis engine.  
It parses, segments, detects, and describes objects across three critical domains:

- **Medical imaging**: chest X-ray triage, lesion segmentation  
- **Satellite/remote sensing**: building footprint segmentation, road extraction  
- **Industrial QC (hard mode)**: PCB or turbine blade defect detection

The MVP is designed to be **production-ready**, reproducible, and portable (on-prem or VPC).  
It integrates with AllyIn’s governance stack: NexusOne orchestration, MemoSynth memory, TruthNet verification, and FortiCore policy:contentReference[oaicite:2]{index=2}.

---

## Architecture (MVP)
- **Ingest Layer**: DICOM, GeoTIFF, PNG/TIFF loaders; normalization (windowing, CRS, tiling).  
- **Ontology & Schema**: Shared `DrShymRecord v0.1` with provenance, modality, CRS, and label set.  
- **Model Layer**: DINOv2/CLIP encoders, UNet/DeepLabv3 segmentation heads, YOLO detection heads.  
- **Reasoning & Verification**: TruthNet sanity checks, MemoSynth retrieval, FortiCore compliance gates.  
- **Serving**: FastAPI gateway + gRPC, Triton/TorchServe backends, Prometheus metrics, MLflow tracking:contentReference[oaicite:3]{index=3}.

---

## Quick Bootstrap (≤ 2 hours)

```bash
# 1) Python env
python3.11 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"  # dev extras: pytest, coverage, ruff, fastapi, uvicorn, prometheus-client, albumentations, opencv-python, etc.

# 2) Smoke tests (deterministic)
pytest

# 3) Run API (mock mode)
export MOCK_INFER=1
uvicorn drshym.serve.api:app --host 127.0.0.1 --port 9000

# 4) Demo (mock mode)
python scripts/demo_walkthrough.py \
  --medical_img samples/medical.png \
  --satellite_img samples/satellite.png \
  --industrial_img samples/industrial.png \
  --out_dir outputs/demo_mock

## Reproducibility

```bash
# Training repro
python scripts/repro_train.py \
  --config configs/medical.yaml \
  --task seg \
  --out_dir outputs/repro_med

# Inference repro
python scripts/repro_infer.py \
  --ckpt exports/medical/best.pth \
  --glob "data/test/*.png" \
  --out_dir outputs/repro_infer

## Demo Scenarios
- **Medical triage**: auto lesion proposals + caution caption.  
- **Satellite mapping**: batch tiles → building masks + road graph (GeoJSON export).  
- **Industrial QC**: defect detection with calibrated thresholds for 95% recall.  

Run all three via:
```bash
python scripts/demo_walkthrough.py --help

## Documentation

- **[docs/model_cards/](docs/model_cards/)**  
  Architecture, metrics, limitations per domain

- **[docs/dataset_cards/](docs/dataset_cards/)**  
  Provenance, splits, licenses

- **[docs/risk_register.md](docs/risk_register.md)**  
  Operational + compliance risks

- **[docs/handoff_notes_week2.md](docs/handoff_notes_week2.md)**  
  Backlog and roadmap

---

## Testing

- **Unit tests**: loaders, metrics, ckpt resolution, seeding  
- **Integration**: FastAPI smoke tests with `MOCK_INFER=1`  
- **Coverage**: target ≥70% in core libs

Run:
```bash
pytest --cov=drshym --cov-report=term-missing
