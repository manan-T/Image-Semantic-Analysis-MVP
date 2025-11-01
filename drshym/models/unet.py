from __future__ import annotations

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNetV1(nn.Module):
    def __init__(self, in_ch=3, n_classes=2, channels=(32, 64, 128, 256)):
        super().__init__()
        c1, c2, c3, c4 = channels
        # Encoder
        self.d1 = DoubleConv(in_ch, c1)
        self.p1 = nn.MaxPool2d(2)
        self.d2 = DoubleConv(c1, c2)
        self.p2 = nn.MaxPool2d(2)
        self.d3 = DoubleConv(c2, c3)
        self.p3 = nn.MaxPool2d(2)
        self.d4 = DoubleConv(c3, c4)
        self.p4 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(c4, c4)
        # Decoder
        self.up4 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.u4 = DoubleConv(c3 + c4, c3)
        self.up3 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.u3 = DoubleConv(c2 + c3, c2)
        self.up2 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.u2 = DoubleConv(c1 + c2, c1)

        self.up1 = nn.ConvTranspose2d(c1, c1, 2, stride=2)
        self.u1 = DoubleConv(c1 + c1, c1)

        self.out = nn.Conv2d(c1, n_classes, 1)

    def forward(self, x):
        # Encoder
        x1 = self.d1(x)  # c1
        x2 = self.d2(self.p1(x1))  # c2
        x3 = self.d3(self.p2(x2))  # c3
        x4 = self.d4(self.p3(x3))  # c4
        x5 = self.bottleneck(self.p4(x4))  # c4
        # Decoder
        x = self.up4(x5)  # -> c3
        x = self.u4(torch.cat([x, x4], dim=1))  # (c3 + c4) -> c3
        x = self.up3(x)  # -> c2
        x = self.u3(torch.cat([x, x3], dim=1))  # (c2 + c3) -> c2
        x = self.up2(x)  # -> c1
        x = self.u2(torch.cat([x, x2], dim=1))  # (c1 + c2) -> c1
        return self.out(x)


import torch.nn.functional as F


def conv_bn_relu(in_ch, out_ch, k=3, s=1, p=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, k, s, p, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            conv_bn_relu(in_ch, out_ch),
            conv_bn_relu(out_ch, out_ch),
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.block(x)
        skip = x
        x = self.pool(x)
        return x, skip


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.block = nn.Sequential(
            conv_bn_relu(in_ch, out_ch),
            conv_bn_relu(out_ch, out_ch),
        )

    def forward(self, x, skip):
        x = self.up(x)
        # handle odd shapes
        dh = skip.size(2) - x.size(2)
        dw = skip.size(3) - x.size(3)
        if dh != 0 or dw != 0:
            x = F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
        x = torch.cat([skip, x], dim=1)
        return self.block(x)


class UNetV2(nn.Module):
    """UNet with explicit Down/Up blocks; width configurable to match ckpt."""

    def __init__(
        self,
        in_ch: int = 3,
        num_classes: int = 2,
        base_ch: int = 64,
        encoder: str | None = None,  # accepted for compatibility (unused)
        width: int | None = None,  # alias for checkpoints/builders that pass `width`
        **_,
    ):
        super().__init__()
        if width is not None:
            base_ch = width
        self.d1 = Down(in_ch, base_ch)
        self.d2 = Down(base_ch, base_ch * 2)
        self.d3 = Down(base_ch * 2, base_ch * 4)
        self.d4 = Down(base_ch * 4, base_ch * 8)

        self.bottleneck = nn.Sequential(
            conv_bn_relu(base_ch * 8, base_ch * 16),
            conv_bn_relu(base_ch * 16, base_ch * 16),
        )

        self.u4 = Up(base_ch * 16, base_ch * 8)
        self.u3 = Up(base_ch * 8, base_ch * 4)
        self.u2 = Up(base_ch * 4, base_ch * 2)
        self.u1 = Up(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, num_classes, 1)

    def forward(self, x):
        x, s1 = self.d1(x)
        x, s2 = self.d2(x)
        x, s3 = self.d3(x)
        x, s4 = self.d4(x)
        x = self.bottleneck(x)
        x = self.u4(x, s4)
        x = self.u3(x, s3)
        x = self.u2(x, s2)
        x = self.u1(x, s1)
        return self.head(x)


UNetSmall = UNetV2
UNet = UNetV2
