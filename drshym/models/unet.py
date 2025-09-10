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


class UNet(nn.Module):
    def __init__(self, in_ch=3, n_classes=2, channels=(64, 128, 256, 512)):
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
        self.u4 = DoubleConv(c3 + c4, c3)  # <-- fix: c3 (up) + c4 (skip)
        self.up3 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.u3 = DoubleConv(c2 + c3, c2)  # <-- fix: c2 (up) + c3 (skip)
        self.up2 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.u2 = DoubleConv(c1 + c2, c1)  # <-- fix: c1 (up) + c2 (skip)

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
