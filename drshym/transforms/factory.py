from __future__ import annotations

import albumentations as A
from albumentations.pytorch import ToTensorV2


def seg_transforms(mode: str, size: int = 512, policy: str = "heavy"):
    """mode: 'train'|'val'|'test'; policy: 'light'|'heavy'"""
    common = [A.Resize(size, size, always_apply=True)]
    if mode == "train":
        if policy == "heavy":
            aug = [
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.2, rotate_limit=20, p=0.7),
                A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
                A.GaussianBlur(blur_limit=(3, 5), p=0.3),
            ]
        else:  # light
            aug = [A.HorizontalFlip(p=0.5)]
        tfm = A.Compose(common + aug + [A.Normalize(), ToTensorV2()])
    else:
        tfm = A.Compose(common + [A.Normalize(), ToTensorV2()])
    return tfm
