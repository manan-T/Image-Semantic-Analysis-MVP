from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch


def _refine_mask(mask: np.ndarray, image_rgb: np.ndarray, method: str = "morph"):
    if method == "crf":
        try:
            import pydensecrf.densecrf as dcrf
            from pydensecrf.utils import (
                create_pairwise_bilateral,
                create_pairwise_gaussian,
                unary_from_labels,
            )

            H, W = mask.shape
            labels = (mask > 0).astype(np.int32)
            n_labels = 2
            d = dcrf.DenseCRF2D(W, H, n_labels)
            U = unary_from_labels(labels, n_labels, gt_prob=0.7, zero_unsure=False)
            d.setUnaryEnergy(U)
            d.addPairwiseEnergy(create_pairwise_gaussian((3, 3), (H, W)), compat=3)
            d.addPairwiseEnergy(
                create_pairwise_bilateral(sxy=(60, 60), srgb=(5, 5, 5), rgbim=image_rgb, chdim=2),
                compat=5,
            )
            Q = d.inference(5)
            pred = np.argmax(np.array(Q), axis=0).reshape(H, W)
            return (pred.astype(np.uint8) > 0).astype(np.uint8)
        except Exception:
            method = "morph"
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    return (m > 0).astype(np.uint8)


def _read_dicom_rgb(p: Path, window: str | None = None) -> np.ndarray:
    import pydicom

    ds = pydicom.dcmread(str(p))
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    inter = float(getattr(ds, "RescaleIntercept", 0.0))
    arr = arr * slope + inter
    if window is None:
        wc = getattr(ds, "WindowCenter", None)
        ww = getattr(ds, "WindowWidth", None)
        if hasattr(wc, "__len__"):
            wc = float(wc[0])
        if hasattr(ww, "__len__"):
            ww = float(ww[0])
        if wc is not None and ww is not None and ww > 1e-3:
            lo, hi = wc - ww / 2, wc + ww / 2
        else:
            lo, hi = np.percentile(arr, 1), np.percentile(arr, 99)
    else:
        preset = window.lower()
        if preset == "lung":
            lo, hi = -1000.0, 400.0
        elif preset == "bone":
            lo, hi = 300.0, 2000.0
        elif preset in ("soft", "soft_tissue", "abdomen"):
            lo, hi = -100.0, 300.0
        else:
            lo, hi = np.percentile(arr, 1), np.percentile(arr, 99)
    arr = np.clip((arr - lo) / max(1e-6, (hi - lo)), 0, 1)
    img8 = (arr * 255).astype(np.uint8)
    return np.stack([img8] * 3, axis=-1)


def _read_image_any(img_path: str, window: str | None = None) -> np.ndarray:
    p = Path(img_path)
    suf = p.suffix.lower()
    if suf in {".dcm", ".dicom"}:
        return _read_dicom_rgb(p, window=window)
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        if p.exists():
            raise RuntimeError(f"Unsupported image format for OpenCV: {p}")
        raise FileNotFoundError(str(p))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _maybe_resize(img: np.ndarray, resize_long: int | None):
    if not resize_long:
        return img
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side <= resize_long:
        return img
    scale = resize_long / float(long_side)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def _select_mask_filtered(props, img, area_min=0.005, area_max=0.6):
    """Pick one mask within area bounds, favoring stable + edge-rich regions."""
    H, W = img.shape[:2]
    area_img = float(H * W)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    cand = []
    for p in props:
        m = p["segmentation"].astype(np.uint8)
        ar = float(m.sum()) / area_img
        if ar < area_min or ar > area_max:
            continue
        edge_density = 0.0 if m.sum() == 0 else float(edges[m > 0].mean()) / 255.0
        score = 2.0 * float(p.get("stability_score", 0.0)) + edge_density
        cand.append((score, m))

    if cand:
        cand.sort(key=lambda t: t[0], reverse=True)
        return cand[0][1]

    # fallback: smallest not-all mask above area_min
    props_sorted = sorted(props, key=lambda p: p.get("area", 0))
    for p in props_sorted:
        m = p["segmentation"].astype(np.uint8)
        ar = float(m.sum()) / area_img
        if ar >= area_min and ar < 0.95:
            return m

    return np.zeros((H, W), dtype=np.uint8)


def _load_sam(
    model_type: str,
    ckpt_path: str,
    device: str | None = None,
    points_per_side: int = 12,
    pred_iou_thresh: float = 0.89,
    stability_score_thresh: float = 0.93,
    crop_n_layers: int = 1,
    crop_n_points_downscale_factor: int = 2,
    min_mask_region_area: int = 128,
):
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    ckpt = Path(ckpt_path).expanduser().resolve()
    if not ckpt.exists():
        raise FileNotFoundError(
            f"SAM checkpoint not found at: {ckpt}\n"
            'Pass an absolute path, e.g. --sam_ckpt "$(pwd)/data/weights/sam/sam_vit_b_01ec64.pth"'
        )
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SAM] Loading {model_type} on {device} from {ckpt}")
    sam = sam_model_registry[model_type](checkpoint=str(ckpt))
    sam.to(device)
    return SamAutomaticMaskGenerator(
        sam,
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        crop_n_layers=crop_n_layers,
        crop_n_points_downscale_factor=crop_n_points_downscale_factor,
        min_mask_region_area=min_mask_region_area,
    )


def _cap_mask_area(m: np.ndarray, target_ratio: float = 0.40) -> np.ndarray:
    """
    Shrink mask so foreground area ~= target_ratio of the whole image by
    thresholding the distance transform (keeps the 'core' and erodes borders).
    Always returns a binary uint8 mask (0/1). If target_ratio >= current ratio,
    returns the mask unchanged.
    """
    m = (m > 0).astype(np.uint8)
    H, W = m.shape
    area_img = float(H * W)
    if area_img <= 0:
        return m

    cur = float(m.sum()) / area_img
    if cur == 0.0 or cur <= float(target_ratio):
        return m  # already small enough, or empty

    # Distance transform on foreground; larger = deeper inside object
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    dt_fg = dt[m > 0]
    keep_pixels = max(1, int(round(float(target_ratio) * area_img)))

    # If the target is larger than current fg, keep as-is
    if keep_pixels >= int(m.sum()):
        return m

    # Choose a threshold so that about 'keep_pixels' remain
    # (select the deepest pixels first)
    kth = np.partition(dt_fg, dt_fg.size - keep_pixels)[dt_fg.size - keep_pixels]
    out = ((dt >= float(kth)) & (m > 0)).astype(np.uint8)
    return out


def sam_mask_for_image(
    img_path: str,
    amg,
    combine="union_topk",
    topk=3,
    refine="morph",
    resize_long: int | None = None,
    read_window: str | None = None,
    area_min: float = 0.005,
    area_max: float = 0.60,
):
    img0 = _read_image_any(img_path, window=read_window)
    H0, W0 = img0.shape[:2]

    # optional downsized copy for SAM (speed)
    img = _maybe_resize(img0, resize_long)
    props = amg.generate(img)
    H, W = img.shape[:2]
    if len(props) == 0:
        return np.zeros((H0, W0), dtype=np.uint8)

    # sanitize area bounds
    area_min = max(0.0, float(area_min))
    area_max = min(0.95, float(area_max))
    if area_min >= area_max:
        area_min = max(0.0, area_max - 0.05)

    # 1) choose a candidate mask
    if combine == "largest":
        m = max(props, key=lambda p: p.get("area", 0))["segmentation"].astype(np.uint8)
    elif combine == "best_filtered":
        m = _select_mask_filtered(props, img, area_min=area_min, area_max=area_max)
    else:  # "union_topk"
        props_sorted = sorted(
            props, key=lambda p: (p.get("stability_score", 0.0), p.get("area", 0)), reverse=True
        )

        # pre-filter by area bounds to avoid over-coverage
        def _ok(p):
            m_i = p["segmentation"].astype(np.uint8)
            ar = float(m_i.sum()) / float(H * W)
            return (ar >= area_min) and (ar <= area_max)

        filtered = [p for p in props_sorted if _ok(p)]
        top = filtered[: max(1, int(topk))] if filtered else props_sorted[: max(1, int(topk))]

        m = np.zeros_like(top[0]["segmentation"], dtype=np.uint8)
        for p in top:
            m |= p["segmentation"].astype(np.uint8)

    # 2) if empty, fall back to smallest non-empty proposal
    if m.sum() == 0:
        for p in sorted(props, key=lambda p: p.get("area", 0)):
            mc = p["segmentation"].astype(np.uint8)
            if mc.sum() > 0:
                m = mc
                break

    # 3) cap overly large masks to area_max (now precise)
    if m.sum() > 0 and 0.0 < float(area_max) < 1.0:
        ratio = float(m.sum()) / float(H * W)
        if ratio > float(area_max):
            m = _cap_mask_area(m, target_ratio=float(area_max))

    if (H, W) != (H0, W0):
        m = cv2.resize(m, (W0, H0), interpolation=cv2.INTER_NEAREST)

    return _refine_mask(m, img, method=refine)
