from __future__ import annotations

import importlib

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .unet import UNetV2 as UNet
except ImportError:
    from .unet import UNet


# ---------- tiny built-in UNet (fallback if your local UNet class isn't available) ----------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # pad if needed (in case of odd sizes)
        diffY = x2.size(-2) - x1.size(-2)
        diffX = x2.size(-1) - x1.size(-1)
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        return self.conv(x)


class TinyUNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, channels=(64, 128, 256, 512)):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.inc = DoubleConv(in_channels, c1)
        self.down1 = Down(c1, c2)
        self.down2 = Down(c2, c3)
        self.down3 = Down(c3, c4)
        self.up1 = Up(c4, c3)
        self.up2 = Up(c3, c2)
        self.up3 = Up(c2, c1)
        self.up4 = Up(c1, c1)
        self.outc = OutConv(c1, num_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        x = self.up4(x, x1)  # extra refinement; safe even if redundant
        return self.outc(x)


# ---------- try to reuse your project’s UNet class if it exists ----------
def _get_project_unet_class():
    """
    Try common class names your repo might use. If none are present, return None.
    """
    try:
        from . import unet as _unet  # your drshym/models/unet.py
    except Exception:
        return None

    for name in ("UNet", "Unet", "UNetSmall", "SmallUNet", "Model"):
        if hasattr(_unet, name):
            return getattr(_unet, name)
    return None


_PROJECT_UNET = _get_project_unet_class()


def build_segmenter(arch, encoder, num_classes, in_ch=3, width=None):
    if arch is None or str(arch).lower().startswith("unet"):
        kw = dict(in_ch=in_ch, num_classes=num_classes)
        if encoder is not None:
            kw["encoder"] = encoder
        if width is not None:
            kw["base_ch"] = width  # <— map width -> base_ch
        return UNet(**kw)
