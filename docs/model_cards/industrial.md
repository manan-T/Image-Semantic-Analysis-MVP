# Model Card — Industrial (Defect Detection)

## Overview
- **Task**: PCB or turbine blade defect detection  
- **Backbone/Head**: CLIP-ViT-B/32 encoder + YOLOv8n detector  
- **Input**: High-resolution RGB PNG/TIFF  
- **Output**: Bounding boxes with defect class labels and confidence

## Training
- Data: curated PCB/blade images with synthetic defects for bootstrap  
- Augmentations: random crop, flip, blur, synthetic overlays  
- Loss: YOLO detection loss (cls + box + obj)  
- Seed: 1337, image_size: 640, lr: 1e-3  

## Evaluation (Val)
- **AP50**: …  
- **AP75**: …  
- Precision-recall curves across defect categories  
- Notes: small, subtle defects remain challenging  

## Intended Use & Limitations
Quality control in manufacturing pipelines.  
**Not** intended for medical devices or safety-critical certifications without further validation.  

## Ethical/Risk
- False negatives → defective parts passing QC  
- False positives → unnecessary scrapping of valid parts  

## Mitigations
- Calibrate thresholds for ≥95% recall in pilot runs  
- Human inspector verification loop  
- Active learning with incremental defect samples  

## Versioning
- v0.1.0 (commit …), config snapshot attached