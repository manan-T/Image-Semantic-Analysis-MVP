# drshym/models/factory.py
from __future__ import annotations

import inspect

import torch.nn as nn


def _instantiate_unet(num_classes: int) -> nn.Module:
    """
    Instantiates the UNet implementation that exists in drshym.models.unet,
    regardless of the exact class name / ctor signature.

    It prefers UNetV2 if present, otherwise falls back to UNet.
    We pass only the kwargs the ctor actually supports.
    """
    # Import your UNet module
    from . import unet as unet_mod  # drshym.models.unet

    # Pick the class that exists in your file
    UnetCls = getattr(unet_mod, "UNetV2", None) or getattr(unet_mod, "UNet", None)
    if UnetCls is None:
        raise ImportError(
            "Could not find UNet/UNetV2 in drshym.models.unet. "
            "Please expose your model class there."
        )

    # Build kwargs dynamically so it works with either `n_classes` or `num_classes`,
    # and with/without `base_channels`, etc.
    sig = inspect.signature(UnetCls.__init__).parameters
    kwargs = {}

    # Most checkpoints you’ve shown use 32 as the base width; set it if supported.
    if "base_channels" in sig:
        kwargs["base_channels"] = 32

    # We run the demo on RGB images → 3 input channels if supported.
    if "in_channels" in sig:
        kwargs["in_channels"] = 3

    # Class-count arg might be named either way in different UNet files.
    if "n_classes" in sig:
        kwargs["n_classes"] = num_classes
    elif "num_classes" in sig:
        kwargs["num_classes"] = num_classes

    return UnetCls(**kwargs)


def build_segmenter(arch: str, encoder: str, num_classes: int) -> nn.Module:
    """
    Factory used by drshym.ckpt.load_segmenter_from_ckpt(...).
    `encoder` is ignored for this UNet-only demo (your UNet file doesn’t use it),
    but we keep it in the signature for compatibility.
    """
    if (arch or "unet").lower() != "unet":
        raise ValueError(f"Unsupported arch: {arch!r}. Only 'unet' is wired here.")
    return _instantiate_unet(num_classes)
