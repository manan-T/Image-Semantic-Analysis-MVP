# Model Card — Medical (Segmentation)

## Overview
- **Task**: Binary lesion segmentation
- **Backbone/Head**: DINOv2-S encoder + U-Net decoder
- **Input**: 384×384 PNG
- **Output**: Binary mask (RLE in API)

## Training
- Data split, augmentations, loss (Dice+CE), class balance notes.
- Seed: 1337, image_size: 384, lr: 3e-4.

## Evaluation (Val)
- **Dice**: …  
- **mIoU**: …  
- Notes on failure cases.

## Intended Use & Limitations
Screening/triage assistance; **not** a diagnostic device.

## Ethical/Risk
- Mis-segmentation can mislead clinicians.
- Distribution shifts (scanner/protocol).

## Mitigations
- Confidence threshold, human-in-the-loop review.

## Versioning
- v0.1.0 (commit …), config snapshot attached.