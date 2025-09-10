# Model Card — medical_seg

**Task:** seg**Domain:** medical**Encoder:** resnet18**Epochs:** 80**Image Size:** 256

## Data
- Records file: `/home/manan/mtiwari3/DrShym/data/processed/medical/records.jsonl`
- Classes: 2

## Metrics (best)
- train_loss: 0.0002
- val_loss: 0.0002
- val_mIoU (if seg): 0.9997

## Usage
- See Hydra config used for this run in `mlflow` params/artifacts.

## Caveats
- Tiny baseline intended to verify plumbing; not tuned.
- For CLIP/DINOv2 encoders, feature maps are coarse — decoder can be improved.
- Detection head is intentionally minimal (1 anchor per cell).
