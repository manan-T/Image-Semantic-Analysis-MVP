# Handoff Notes (Week-2)

## What’s Done (v0.1.0)
- Training pipeline (seg), eval, FastAPI gateway, Prometheus, repro scripts.

## What’s Next
- [ ] Add TTA in inference
- [ ] Triton ensemble for satellite
- [ ] Improve small-lesion recall (loss tweaks)
- [ ] Model drift dashboard

## Envs & Paths
- Python 3.11, Torch …  
- `scripts/repro_train.py` and `scripts/repro_infer.py` entrypoints.

## Gotchas
- Albumentations expects CHW float in loader.  
- `MOCK_INFER=1` path for demos/tests.