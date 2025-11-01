# Dataset Card — Satellite

## Summary
RGB GeoTIFF tiles with building footprint and road labels, designed for segmentation tasks on 512×512 grids.

## Composition
- Number of images: small subset of open data from two cities.
- Labels: building polygons and road centerlines rasterized to masks.

## Collection & Processing
- Source: open geospatial datasets (public building/road labels).
- Preprocessing: tiling to 512×512 with 64px overlap; CRS retained.
- Augmentations: applied during training (scale, brightness, rotation).

## Uses & Limitations
- Suitable for research in building/road extraction.
- Not representative of all geographic regions, imagery resolutions, or spectral bands (RGB only).

## Licensing
- Derived from open geospatial datasets; subject to original dataset licenses.
- Internal use terms apply.

## Splits
- Train/Val/Test splits balanced across city samples with fixed random seed.

## Known Issues
- CRS mismatches possible across sources.
- Limited to daylight RGB; does not cover SAR/nighttime imagery.