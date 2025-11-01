# Dataset Card — Industrial

## Summary
High-resolution images of printed circuit boards (PCBs) or turbine blades with annotated defects, used for defect detection and quality control.

## Composition
- Number of images: small curated set.
- Labels: defect bounding boxes and categories (synthetic defects included).

## Collection & Processing
- Source: curated internal dataset with some synthetic defect injection for bootstrap.
- Preprocessing: optional background removal, resolution checks.
- Augmentations: train-time only (flips, rotations, brightness jitter).

## Uses & Limitations
- Intended for defect detection benchmarks in industrial QC.
- Not representative of all defect types or manufacturing processes.

## Licensing
- Internal research dataset with restricted use; check compliance terms (e.g., ITAR for turbine images, IPC standards for PCB).

## Splits
- Train/Val/Test partitions stratified by defect type with fixed random seed.

## Known Issues
- Data scarcity; many defect types underrepresented.
- Synthetic defects may not fully reflect real-world failure modes.