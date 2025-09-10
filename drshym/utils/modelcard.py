from __future__ import annotations

from pathlib import Path

TEMPLATE = """# Model Card — {title}

**Task:** {task}\
**Domain:** {domain}\
**Encoder:** {encoder}\
**Epochs:** {epochs}\
**Image Size:** {image_size}

## Data
- Records file: `{records_jsonl}`
- Classes: {num_classes}

## Metrics (best)
- train_loss: {best_train_loss}
- val_loss: {best_val_loss}
- val_mIoU (if seg): {best_val_miou}

## Usage
- See Hydra config used for this run in `mlflow` params/artifacts.

## Caveats
- Tiny baseline intended to verify plumbing; not tuned.
- For CLIP/DINOv2 encoders, feature maps are coarse — decoder can be improved.
- Detection head is intentionally minimal (1 anchor per cell).
"""


def write_model_card(path: str | Path, meta: dict):
    path = Path(path)
    card = TEMPLATE.format(**meta)
    path.write_text(card)
