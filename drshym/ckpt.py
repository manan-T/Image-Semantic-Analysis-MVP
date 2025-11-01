from __future__ import annotations

import os
from collections.abc import Mapping
from glob import glob

import numpy as np
import torch

# ---------- helpers ----------


def _coerce_name(x, default=None):
    """Return a string for arch/encoder; if a dict looks like a model cfg, pick a sensible default."""
    if isinstance(x, str):
        return x
    if isinstance(x, Mapping):
        for k in ("name", "type", "arch", "model", "id"):
            v = x.get(k)
            if isinstance(v, str):
                return v
        # Looks like a model config: fall back to 'unet'
        if any(k in x for k in ("seg_channels", "decoder", "heads", "det")):
            return default or "unet"
    return str(x) if x is not None else default


def _coerce_int(x):
    try:
        return int(x)
    except Exception:
        pass
    if isinstance(x, Mapping):
        for k in ("num_classes", "n_classes", "classes", "out_classes"):
            if k in x:
                return int(x[k])
    return None


def _guess_in_ch_and_width(sd: Mapping) -> tuple[int | None, int | None]:
    """Heuristically infer input channels and a base 'width' from conv weights."""
    in_ch_guess, width_guess = None, None
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.ndim == 4:  # conv weight: (out_c, in_c, kH, kW)
            oc, ic, kh, kw = map(int, v.shape)
            if kh == 3 and kw == 3:
                # Prefer plausible image inputs
                if ic in (1, 2, 3, 4) and in_ch_guess is None:
                    in_ch_guess = ic
                # Keep the smallest early 'width' we see (common: 32 or 64)
                if width_guess is None or oc < width_guess:
                    width_guess = oc
    return in_ch_guess, width_guess


def resolve_ckpt(path_or_glob: str) -> str:
    if os.path.isfile(path_or_glob):
        return path_or_glob
    matches = sorted(glob(path_or_glob))
    if not matches:
        raise FileNotFoundError(f"No checkpoint matched: {path_or_glob}")
    return matches[0]


def strip_prefix(
    sd: dict[str, torch.Tensor], prefixes=("module.", "model.", "net.", "backbone.")
) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        nk = k
        for p in prefixes:
            if nk.startswith(p):
                nk = nk[len(p) :]
        out[nk] = v
    return out


def pick_state_dict(ckpt: dict) -> dict | None:
    """Find a tensor-only mapping inside arbitrary checkpoint formats."""
    keys = [
        "state_dict",
        "model_state_dict",
        "model_state",
        "ema_state_dict",
        "weights",
        "params",
        "state",
        "net",
        "module",
        "model",
    ]
    for k in keys:
        if k in ckpt:
            obj = ckpt[k]
            if isinstance(obj, Mapping) and all(
                isinstance(v, (torch.Tensor, np.ndarray)) or hasattr(v, "shape")
                for v in obj.values()
            ):
                return obj
            if (
                isinstance(obj, Mapping)
                and "state_dict" in obj
                and isinstance(obj["state_dict"], Mapping)
            ):
                return obj["state_dict"]
    # Fallback: whole file is a tensor mapping
    if isinstance(ckpt, Mapping) and all(
        isinstance(v, (torch.Tensor, np.ndarray)) or hasattr(v, "shape") for v in ckpt.values()
    ):
        return ckpt
    return None


def infer_meta(ckpt: dict) -> dict:
    """Try to guess arch/encoder/num_classes hidden in nested blobs."""

    def deep_find(d: Mapping, want: set[str]):
        for kk, vv in d.items():
            k = str(kk).lower()
            if k in want:
                return vv
            if isinstance(vv, Mapping):
                hit = deep_find(vv, want)
                if hit is not None:
                    return hit
        return None

    meta = {
        "arch": ckpt.get("arch"),
        "encoder": ckpt.get("encoder"),
        "num_classes": ckpt.get("num_classes"),
    }
    for blob_key in ("hparams", "config", "cfg"):
        blob = ckpt.get(blob_key)
        if isinstance(blob, Mapping):
            meta["arch"] = meta["arch"] or deep_find(
                blob, {"arch", "architecture", "model_arch", "model"}
            )
            meta["encoder"] = meta["encoder"] or deep_find(
                blob, {"encoder", "backbone", "backbone_name"}
            )
            meta["num_classes"] = meta["num_classes"] or deep_find(
                blob, {"num_classes", "n_classes", "classes", "out_classes"}
            )
    if meta["num_classes"] is not None:
        meta["num_classes"] = int(meta["num_classes"])
    return meta


# ---------- public API ----------


def load_segmenter_from_ckpt(
    ckpt_path_or_glob: str,
    device: str = "cuda",
    arch: str | None = None,
    encoder: str | None = None,
    num_classes: int | None = None,
) -> tuple[torch.nn.Module, dict]:
    """Load a segmentation model from many common checkpoint layouts.
    If the project's own builder isn't present, falls back to a minimal UNet.
    """
    resolved = resolve_ckpt(ckpt_path_or_glob)
    ckpt = torch.load(resolved, map_location=device)

    # Entire module checkpoint?
    if isinstance(ckpt, torch.nn.Module):
        return ckpt.eval().to(device), {"ckpt_path": resolved}

    if "model" in ckpt and isinstance(ckpt["model"], torch.nn.Module):
        return ckpt["model"].to(device).eval(), {"ckpt_path": resolved}

    # Use the project's builder if available (your repo exposes build_segmenter); else fallback UNet inside models/__init__.py
    from drshym.models import build_segmenter

    hints = infer_meta(ckpt)
    arch_raw = arch if arch is not None else (hints.get("arch") or "unet")

    # Some checkpoints keep a dict in "arch" — mine encoder/classes out of it
    if isinstance(arch_raw, Mapping):
        encoder_raw = (
            encoder
            if encoder is not None
            else (hints.get("encoder") or arch_raw.get("encoder") or "resnet18")
        )
        num_classes_raw = (
            num_classes
            if num_classes is not None
            else (hints.get("num_classes") or arch_raw.get("num_classes") or 2)
        )
        arch = _coerce_name(arch_raw, default="unet")
    else:
        encoder_raw = encoder if encoder is not None else (hints.get("encoder") or "dino_v2_small")
        num_classes_raw = (
            num_classes if num_classes is not None else (hints.get("num_classes") or 2)
        )
        arch = _coerce_name(arch_raw) or "unet"

    encoder = _coerce_name(encoder_raw) or "dino_v2_small"
    nc = _coerce_int(num_classes_raw)
    num_classes = nc if nc is not None else 2

    sd = pick_state_dict(ckpt)
    if sd is None:
        raise RuntimeError(
            f"Could not find a usable state_dict in checkpoint (keys={list(ckpt.keys())[:20]})"
        )

    # Guess architecture hints from checkpoint tensors
    in_ch_guess, width_guess = _guess_in_ch_and_width(sd)

    # Try to pass guessed hints to the builder; fall back if unsupported
    build_kwargs = {}
    if in_ch_guess is not None:
        build_kwargs["in_ch"] = int(in_ch_guess)
    if width_guess is not None:
        build_kwargs["width"] = int(width_guess)

    try:
        model = build_segmenter(arch, encoder, num_classes, **build_kwargs).to(device).eval()
    except TypeError:
        # Builder doesn’t accept hints; try without them
        model = build_segmenter(arch, encoder, num_classes).to(device).eval()

    sd = strip_prefix(sd)
    model_sd = model.state_dict()
    first_conv = next((k for k, v in model_sd.items() if v.ndim == 4), None)
    if first_conv:
        print(f"[boot] first conv expects {int(model_sd[first_conv].shape[1])} input channels")

    filtered, skipped = {}, []
    for k, v in sd.items():
        exp = tuple(model_sd[k].shape) if k in model_sd else None
        got = tuple(getattr(v, "shape", ()))

        # Exact match → take it
        if k in model_sd and got == exp:
            filtered[k] = v
            continue

        # ---- Small shape repair: 2→3 input channels on a conv2d weight ----
        # If only in_channels differ (got 2, need 3) and shapes look like conv weights, expand by copying.
        if (
            k in model_sd
            and isinstance(v, torch.Tensor)
            and v.ndim == 4
            and model_sd[k].ndim == 4
            and got[0] == exp[0]  # same out_channels
            and got[2:] == exp[2:]  # same kernel H,W
            and got[1] < exp[1]  # need to expand in_channels
            and got[1] in (1, 2)  # we know how to expand 1 or 2 → N
        ):
            reps = int(np.ceil(exp[1] / got[1]))
            w = v.repeat(1, reps, 1, 1)  # tile along input-channel dim
            w = w[:, : exp[1], :, :]  # trim to target in_channels
            filtered[k] = w
            continue

        skipped.append((k, got, exp))

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(
        f"[ckpt] loaded {len(filtered)} | skipped {len(skipped)} | missing {len(missing)} | unexpected {len(unexpected)}"
    )
    if skipped[:5]:
        print("[ckpt] first few skipped:", skipped[:5])

    num_loaded = len(filtered)
    num_total = len(model.state_dict())
    loaded_ratio = num_loaded / max(1, num_total)

    if loaded_ratio < 0.50:
        print(
            f"[ckpt] WARNING: low match ratio {num_loaded}/{num_total} "
            f"({loaded_ratio:.1%}). Predictions may be poor. "
            "arch/encoder/num_classes likely differ from training."
        )

    meta = {
        "ckpt_path": resolved,
        "arch": arch,
        "encoder": encoder,
        "num_classes": num_classes,
        "in_ch": build_kwargs.get("in_ch"),
        "width": build_kwargs.get("width"),
    }
    return model, meta
