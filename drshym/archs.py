from __future__ import annotations

import torch.nn as nn


# TODO: replace this skeleton with your real model class/blocks.
class RealSegModel(nn.Module):
    def __init__(self, encoder: str, num_classes: int):
        super().__init__()
        # build EXACT encoder/decoder you trained (names must match ckpt keys)
        # e.g., modules named "d1", "d2", ... if your keys start with "d1.block..."
        # self.d1 = ...
        # self.head = nn.Conv2d(64, num_classes, 1)
        raise NotImplementedError("Fill in RealSegModel to match your training graph")

    def forward(self, x):  # keep identical forward
        raise NotImplementedError


def build_segmenter(arch: str, encoder: str, num_classes: int):
    arch = (arch or "unet").lower()
    if arch in ("unet", "custom", "real"):
        return RealSegModel(encoder=encoder, num_classes=num_classes)
    # add other arch names if your cfg uses them
    return RealSegModel(encoder=encoder, num_classes=num_classes)
