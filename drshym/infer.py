# drshym/infer.py
from __future__ import annotations

import argparse
import inspect
import json
import os
import time
from collections.abc import Mapping
from glob import glob
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from drshym.ckpt import load_segmenter_from_ckpt

# =========================
# Dataset
# =========================


def _make_pad(image_size: int):
    # Build PadIfNeeded kwargs compatible with *your* albumentations version.
    import albumentations as A
    import cv2

    sig = inspect.signature(A.PadIfNeeded.__init__).parameters
    kwargs = {}
    if "border_mode" in sig:
        kwargs["border_mode"] = cv2.BORDER_CONSTANT
    # Older vs newer albumentations differ here:
    if "value" in sig:
        kwargs["value"] = 0
    elif "border_value" in sig:
        kwargs["border_value"] = 0
    # If neither is supported, we just don’t pass a fill value (defaults apply).
    return A.PadIfNeeded(min_height=image_size, min_width=image_size, **kwargs)


class ImageFolderDataset(Dataset):
    def __init__(self, image_paths: list[str], image_size: int = 384):
        self.paths = image_paths
        self.t = A.Compose(
            [
                A.LongestMaxSize(max_size=image_size),
                _make_pad(image_size),
            ]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        p = self.paths[idx]
        ext = Path(p).suffix.lower()

        if ext == ".dcm":
            try:
                import pydicom

                d = pydicom.dcmread(p)
                arr = d.pixel_array
                if arr.ndim == 2:
                    img = np.stack([arr, arr, arr], axis=-1)  # grayscale -> 3ch
                else:
                    img = arr[..., :3]
                arr = img.astype(np.float32)
                arr -= arr.min()
                if arr.max() > 0:
                    arr /= arr.max()
                img = (arr * 255.0).clip(0, 255).astype(np.uint8)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
            except Exception as e:
                raise RuntimeError(f"Failed to read DICOM: {p} ({e})")
        else:
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(p)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if img.dtype == np.uint16:
                img = (img.astype(np.float32) / 65535.0 * 255.0).astype(np.uint8)

        h0, w0 = img.shape[:2]
        out = self.t(image=img)
        img = out["image"].astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # HWC->CHW
        return torch.from_numpy(img), {"path": p, "orig_hw": (h0, w0)}


# =========================
# Checkpoint utilities
# =========================
def _resolve_ckpt(ckpt_path: str) -> str:
    """Accept a direct path or a glob; pick first lexical match for reproducibility."""
    if os.path.isfile(ckpt_path):
        return ckpt_path
    matches = sorted(glob(ckpt_path))
    if not matches:
        raise FileNotFoundError(f"No checkpoint matched: {ckpt_path}")
    return matches[0]


def _to_hw(x):
    import numpy as _np
    import torch as _torch

    if isinstance(x, (tuple, list)) and len(x) >= 2:
        return int(x[0]), int(x[1])
    if isinstance(x, _np.ndarray):
        x = x.reshape(-1)
        return int(x[0]), int(x[1])
    if _torch.is_tensor(x):
        x = x.flatten()
        return int(x[0].item()), int(x[1].item())
    raise ValueError(f"Bad orig_hw entry: {x!r}")


def _pick_state_dict(ckpt: dict) -> dict | None:
    """
    Find model weights in common checkpoint layouts.
    Returns a state_dict-like mapping or None.
    """
    # Common top-level keys used by various trainers
    candidate_keys = [
        "state_dict",
        "model_state_dict",
        "model_state",  # <-- your file uses this
        "ema_state_dict",
        "weights",
        "params",
        "state",
        "net",
        "module",
        "model",
    ]

    for k in candidate_keys:
        if k in ckpt:
            obj = ckpt[k]
            # Case 1: already a state-dict mapping
            if isinstance(obj, Mapping) and all(
                isinstance(v, (torch.Tensor, np.ndarray)) or hasattr(v, "shape")
                for v in obj.values()
            ):
                return obj  # looks like a flat param dict
            # Case 2: nested bundle like {"state_dict": {...}}
            if (
                isinstance(obj, Mapping)
                and "state_dict" in obj
                and isinstance(obj["state_dict"], Mapping)
            ):
                return obj["state_dict"]
            # Case 3: actual nn.Module was serialized here; caller will handle
            # by returning None (so load_model() tries .state_dict() path)
    # Rare: whole file is a raw state_dict (no wrapper keys)
    if isinstance(ckpt, Mapping) and all(
        isinstance(v, (torch.Tensor, np.ndarray)) or hasattr(v, "shape") for v in ckpt.values()
    ):
        return ckpt
    return None


def _strip_prefix(
    state_dict: dict[str, torch.Tensor], prefixes=("module.", "model.", "net.")
) -> dict[str, torch.Tensor]:
    new_sd = {}
    for k, v in state_dict.items():
        new_k = k
        for pref in prefixes:
            if new_k.startswith(pref):
                new_k = new_k[len(pref) :]
        new_sd[new_k] = v
    return new_sd


def _infer_meta(ckpt: dict) -> dict[str, str | None]:
    """
    Try to infer arch/encoder/num_classes from common config blocks.
    Looks in: arch/encoder/num_classes, hparams/config/cfg (recursively).
    """

    def deep_find(d: Mapping, want_keys: set[str]) -> object | None:
        for kk, vv in d.items():
            k_low = str(kk).lower()
            if k_low in want_keys:
                return vv
            if isinstance(vv, Mapping):
                hit = deep_find(vv, want_keys)
                if hit is not None:
                    return hit
        return None

    meta = {
        "arch": ckpt.get("arch"),
        "encoder": ckpt.get("encoder"),
        "num_classes": ckpt.get("num_classes"),
    }

    for key in ("hparams", "config", "cfg"):
        if key in ckpt and isinstance(ckpt[key], Mapping):
            blob = ckpt[key]
            meta["arch"] = meta["arch"] or deep_find(
                blob, {"arch", "architecture", "model_arch", "model"}
            )
            meta["encoder"] = meta["encoder"] or deep_find(
                blob, {"encoder", "backbone", "backbone_name"}
            )
            nc = meta["num_classes"] or deep_find(
                blob, {"num_classes", "n_classes", "classes", "out_classes"}
            )
            meta["num_classes"] = nc

    return meta


# =========================
# Model loader
# =========================
def load_model(
    ckpt_path: str,
    device: str = "cuda",
    arch: str | None = None,
    encoder: str | None = None,
    num_classes: int | None = None,
):
    """
    Robustly load a segmentation model from diverse checkpoint formats.
    Priority for metadata: CLI args > checkpoint hints > sane defaults.
    """
    resolved = _resolve_ckpt(ckpt_path)
    ckpt = torch.load(resolved, map_location=device)

    # Direct serialized model path
    if isinstance(ckpt, torch.nn.Module):
        model = ckpt.eval().to(device)
        return model, {
            "arch": arch,
            "encoder": encoder,
            "num_classes": num_classes,
            "ckpt_path": resolved,
        }

    # If checkpoint contains a serialized model object
    if "model" in ckpt and isinstance(ckpt["model"], torch.nn.Module):
        model = ckpt["model"].to(device).eval()
        return model, {
            "arch": ckpt.get("arch"),
            "encoder": ckpt.get("encoder"),
            "num_classes": ckpt.get("num_classes"),
            "ckpt_path": resolved,
        }

    # Else we need to build a model and load weights
    hints = _infer_meta(ckpt)
    arch = arch or hints["arch"] or "unet"
    encoder = encoder or hints["encoder"] or "dino_v2_small"
    num_classes = int(num_classes or hints["num_classes"] or 2)

    # Build model via factory
    try:
        from drshym.models import build_segmenter
    except Exception as e:
        raise RuntimeError(f"Failed to import build_segmenter from drshym.models: {e}")

    model = build_segmenter(arch, encoder, num_classes)
    model.to(device).eval()

    # Extract state_dict
    sd = _pick_state_dict(ckpt)
    if sd is None:
        keys = list(ckpt.keys())
        raise RuntimeError(
            "Could not find a usable state_dict in checkpoint. "
            f"Top-level keys: {keys[:20]} (total {len(keys)})."
        )

    sd = _strip_prefix(sd, prefixes=("module.", "model.", "net.", "backbone."))

    model_sd = model.state_dict()
    filtered = {}
    skipped = []

    for k, v in sd.items():
        if k in model_sd and tuple(v.shape) == tuple(model_sd[k].shape):
            filtered[k] = v
        else:
            # keep a short record for debug
            exp = tuple(model_sd[k].shape) if k in model_sd else None
            got = tuple(v.shape) if hasattr(v, "shape") else None
            skipped.append((k, got, exp))

    # Load only the compatible params
    missing, unexpected = model.load_state_dict(filtered, strict=False)

    print(
        f"[infer] loaded {len(filtered)} tensors | "
        f"skipped shape-mismatch {len(skipped)} | "
        f"missing {len(missing)} | unexpected {len(unexpected)}"
    )
    if skipped[:5]:
        print("[infer] first few skipped:", skipped[:5])

    # <<< ADD THIS RETURN >>>
    return model, {
        "arch": arch,
        "encoder": encoder,
        "num_classes": num_classes,
        "ckpt_path": resolved,
    }


# =========================
# TTA + postproc
# =========================
def predict_with_tta(model, x: torch.Tensor) -> torch.Tensor:
    logits = model(x)
    xf = torch.flip(x, dims=[-1])
    logits_h = torch.flip(model(xf), dims=[-1])
    yf = torch.flip(x, dims=[-2])
    logits_v = torch.flip(model(yf), dims=[-2])
    return (logits + logits_h + logits_v) / 3.0


def probs_to_mask(probs: np.ndarray, thr: float = 0.5) -> np.ndarray:
    return (probs >= thr).astype(np.uint8)


def resize_back(mask: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    h, w = hw
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    over = rgb.copy()
    color = np.array([255, 0, 0], dtype=np.uint8)
    over[mask == 1] = (alpha * color + (1 - alpha) * over[mask == 1]).astype(np.uint8)
    return over


# =========================
# Main
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True, help="Folder of images to run inference on.")
    ap.add_argument(
        "--ckpt",
        required=True,
        help="Path or glob to .pth (e.g., outputs/2025-09-12/**/checkpoints/best_miou_*.pth)",
    )
    ap.add_argument("--out_dir", required=True, help="Output directory to save masks/overlays.")
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--tta", action="store_true", help="Use flip TTA (H/V).")
    ap.add_argument("--save_overlays", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    # NEW: allow overrides if ckpt lacks metadata or you changed arch/encoder after training
    ap.add_argument("--arch", type=str, default=None, help="Override architecture, e.g., unet")
    ap.add_argument(
        "--encoder", type=str, default=None, help="Override encoder, e.g., dino_v2_small"
    )
    ap.add_argument(
        "--num_classes", type=int, default=None, help="Override number of classes, e.g., 2"
    )

    args = ap.parse_args()

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".dcm"}

    img_paths = [
        str(p)
        for p in sorted(Path(args.images_dir).glob("*"))
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".dcm"}
    ]
    if not img_paths:
        raise FileNotFoundError(f"No images found under: {args.images_dir}")

    Path(args.out_dir, "masks").mkdir(parents=True, exist_ok=True)
    if args.save_overlays:
        Path(args.out_dir, "overlays").mkdir(parents=True, exist_ok=True)

    model, meta = load_segmenter_from_ckpt(
        args.ckpt,
        device=args.device,
        arch=args.arch,
        encoder=args.encoder,
        num_classes=args.num_classes,
    )

    ds = ImageFolderDataset(img_paths, image_size=args.image_size)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=2,
        pin_memory=(args.device != "cpu"),  # avoids the CPU warning
    )

    t0 = time.time()
    with torch.no_grad():
        for batch, metas in dl:
            batch = batch.to(args.device, non_blocking=True)
            logits = predict_with_tta(model, batch) if args.tta else model(batch)
            probs = torch.softmax(logits, dim=1)[:, 1]  # BxHxW (foreground prob)
            probs = probs.float().cpu().numpy()

            for p, hw, prob in zip(metas["path"], metas["orig_hw"], probs, strict=False):
                h0, w0 = _to_hw(hw)
                mask = probs_to_mask(prob, thr=args.thr)
                mask = resize_back(mask, (h0, w0))

                stem = Path(p).stem
                cv2.imwrite(
                    str(Path(args.out_dir, "masks", f"{stem}_mask.png")),
                    (mask * 255).astype(np.uint8),
                )

                if args.save_overlays:
                    rgb0 = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                    ov = overlay_mask(rgb0, mask)
                    cv2.imwrite(
                        str(Path(args.out_dir, "overlays", f"{stem}_overlay.png")),
                        cv2.cvtColor(ov, cv2.COLOR_RGB2BGR),
                    )

                stem = Path(p).stem
                cv2.imwrite(
                    str(Path(args.out_dir, "masks", f"{stem}_mask.png")),
                    (mask * 255).astype(np.uint8),
                )

                if args.save_overlays:
                    rgb = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                    ov = overlay_mask(rgb, mask)
                    cv2.imwrite(
                        str(Path(args.out_dir, "overlays", f"{stem}_overlay.png")),
                        cv2.cvtColor(ov, cv2.COLOR_RGB2BGR),
                    )

    meta_out = {
        "ckpt": meta.get("ckpt_path"),
        "arch": meta.get("arch"),
        "encoder": meta.get("encoder"),
        "num_classes": meta.get("num_classes"),
        "thr": args.thr,
        "image_size": args.image_size,
        "tta": args.tta,
        "images_dir": args.images_dir,
    }
    Path(args.out_dir, "infer_meta.json").write_text(json.dumps(meta_out, indent=2))
    print(f"[infer] Done in {time.time() - t0:.2f}s | wrote: {args.out_dir}")


if __name__ == "__main__":
    main()
