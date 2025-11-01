# Model Card — Satellite (Segmentation)

## Overview
- **Task**: Building footprint segmentation and road extraction  
- **Backbone/Head**: CLIP-ViT-B/32 encoder + DeepLabv3 decoder  
- **Input**: 512×512 RGB GeoTIFF tiles (with overlap 64px)  
- **Output**: Binary building mask + road graph (GeoJSON export option)

## Training
- Data: subset of open building/road labels from two cities  
- Augmentations: tiling, rotation, brightness/contrast  
- Loss: Dice + CE  
- Seed: 1337, tile_size: 512, lr: 3e-4  

## Evaluation (Val)
- **IoU (Buildings)**: …  
- **Road F1 @ 3-pixel tolerance**: …  
- CRS robustness: tested on multiple coordinate systems  
- Notes: tile boundary artifacts, sparse road connectivity errors  

## Intended Use & Limitations
Urban mapping, planning, disaster response.  
**Not** intended for military targeting or fine-grained cadastral mapping.  

## Ethical/Risk
- Geospatial license or usage restrictions  
- Mis-segmentation can misinform planning decisions  
- Risk of misuse in surveillance or military contexts  

## Mitigations
- Clear license documentation  
- Include confidence scores per tile  
- Require human analyst review for critical uses  

## Versioning
- v0.1.0 (commit …), config snapshot attached