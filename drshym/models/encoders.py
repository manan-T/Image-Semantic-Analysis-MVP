from __future__ import annotations

import torch
import torch.nn as nn


class IdentityEncoder(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class ResNet18Backbone(nn.Module):
    def __init__(self, out_indices: tuple[int, ...] = (1, 2, 3, 4)):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        m = resnet18(weights=ResNet18_Weights.DEFAULT)
        # keep stem & stages for UNet skip connections
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu)
        self.maxpool = m.maxpool
        self.layer1 = m.layer1
        self.layer2 = m.layer2
        self.layer3 = m.layer3
        self.layer4 = m.layer4
        self.out_indices = out_indices

    def forward(self, x: torch.Tensor):
        x0 = self.stem(x)
        x1 = self.maxpool(x0)
        x1 = self.layer1(x1)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        all_feats = [x0, x1, x2, x3, x4]
        return [all_feats[i] for i in self.out_indices]


def build_backbone(name: str) -> nn.Module:
    name = (name or "resnet18").lower()
    if name == "resnet18":
        return ResNet18Backbone()
    if name == "clip_vit_b32":
        try:
            import open_clip

            model, _, _ = open_clip.create_model_and_transforms(
                "ViT-B-32", pretrained="laion2b_s34b_b79k"
            )
            vit = model.visual

            class ClipBackbone(nn.Module):
                def __init__(self, vit):
                    super().__init__()
                    self.vit = vit

                def forward(self, x):
                    B, C, H, W = x.shape
                    # CLIP internals: returns (B, 768) for CLS by default; we need patch tokens
                    x = self.vit.conv1(x)  # shape: B, C, grid, grid
                    x = x.reshape(B, x.shape[1], -1).permute(0, 2, 1)  # B, tokens, C
                    cls_token = self.vit.class_embedding.to(x.dtype)
                    cls_tokens = cls_token + torch.zeros(
                        B, 1, cls_token.shape[0], dtype=x.dtype, device=x.device
                    )
                    x = torch.cat([cls_tokens, x], dim=1)
                    x = x + self.vit.positional_embedding.to(x.dtype)
                    x = self.vit.ln_pre(x)
                    x = x.permute(1, 0, 2)  # NLD -> LND
                    x = self.vit.transformer(x)
                    x = x.permute(1, 0, 2)
                    x = self.vit.ln_post(x)
                    # drop CLS, reshape to grid (7x7)
                    tokens = x[:, 1:, :]
                    S = int(tokens.shape[1] ** 0.5)
                    fmap = tokens.permute(0, 2, 1).reshape(B, tokens.shape[2], S, S)
                    return [fmap]

            return ClipBackbone(vit)
        except Exception:
            return ResNet18Backbone()
    if name == "dinov2_vits14":
        try:
            vit = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")

            class DINOBackbone(nn.Module):
                def __init__(self, vit):
                    super().__init__()
                    self.vit = vit

                def forward(self, x):
                    feats = self.vit.forward_features(x)
                    tokens = feats["x_norm_patchtokens"]  # B, N, C
                    B, N, C = tokens.shape
                    S = int(N**0.5)
                    fmap = tokens.permute(0, 2, 1).reshape(B, C, S, S)
                    return [fmap]

            return DINOBackbone(vit)
        except Exception:
            return ResNet18Backbone()
    return ResNet18Backbone()
