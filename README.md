# DrShym — Image Semantic Analysis Engine (MVP)

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://github.com/<your-username>/DrShym/actions/workflows/tests.yml/badge.svg)]()
[![Made with PyTorch](https://img.shields.io/badge/Made%20with-PyTorch-red)]()

> **DrShym** is a modular semantic analysis engine that parses, segments, detects, and explains visual scenes across **medical**, **satellite**, and **industrial** domains.
> Built for reproducibility, modularity, and real-time inference on-prem or in VPC.

## Overview

**DrShym (Doctor-Shym)** is a cross-domain image semantic analysis engine.  
It unifies **segmentation**, **detection**, and **description** under a shared ontology spanning three critical domains:

- **Medical Imaging** — chest X-ray triage, lesion segmentation  
- **Satellite / Remote Sensing** — building footprint segmentation, road extraction  
- **Industrial Quality Control** — PCB and turbine blade defect detection

The MVP demonstrates a **production-ready**, **portable**, and **reproducible** pipeline suitable for on-prem or VPC deployments.

---

## Architecture

The MVP follows a layered, modular design:

- **Ingest Layer** — DICOM, GeoTIFF, PNG/TIFF loaders; normalization (windowing, CRS, tiling)
- **Ontology & Schema** — Shared `DrShymRecord v0.1` schema (provenance, modality, CRS, label set)
- **Model Layer** — DINOv2 / CLIP encoders; UNet / DeepLabv3 segmentation heads; YOLO detection heads
- **Reasoning & Verification** — TruthNet sanity checks, MemoSynth retrieval, FortiCore compliance gates
- **Serving Layer** — FastAPI + gRPC gateway; Triton / TorchServe backend; Prometheus metrics; MLflow logging

---

## Repository Structure
```
drshym/
├── configs/ # Hydra/YAML configs per domain
├── drshym/ # Core library modules
├── serve/ # API, Triton/TorchServe backends
├── scripts/ # Training, inference, and demo scripts
├── tests/ # Unit and integration tests
├── docs/ # Model cards, dataset cards, risk register
└── samples/ # Small demo images
```


## Installation

```bash
git clone https://github.com/<your-username>/DrShym.git
cd DrShym
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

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
