from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class YoloTiny(nn.Module):
    # Super‑simple YOLO‑style detector: one box per grid cell.
    # Output per cell: [obj, tx, ty, tw, th, Cx classes]

    def __init__(self, in_ch=3, grid_size=14, num_classes=2):
        super().__init__()
        self.S = grid_size
        self.num_classes = num_classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, padding=1, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, padding=1, stride=2),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(256, 5 + num_classes, 1)

    def forward(self, x):
        x = self.stem(x)
        x = F.adaptive_avg_pool2d(x, (self.S, self.S))
        out = self.head(x)  # B, 5+K, S, S
        out = out.permute(0, 2, 3, 1)  # B, S, S, 5+K
        return out


def yolo_loss(pred, targets, num_classes: int, lambda_box=5.0, lambda_noobj=0.5):
    """pred: (B,S,S,5+K) with [obj, tx,ty,tw,th, class_logits]
    targets: list of dict per image with keys 'cx', 'cy', 'w', 'h', 'label' in cell space [0,S)
    """
    B, S, _, D = pred.shape
    obj_pred = pred[..., 0]
    box_pred = pred[..., 1:5]
    cls_logits = pred[..., 5:]

    obj_tgt = torch.zeros_like(obj_pred)
    box_tgt = torch.zeros_like(box_pred)
    cls_tgt = torch.zeros_like(cls_logits)

    for b, t in enumerate(targets):
        for cx, cy, w, h, c in t:  # all in cell units
            i = min(max(int(cy), 0), S - 1)
            j = min(max(int(cx), 0), S - 1)
            obj_tgt[b, i, j] = 1.0
            # offsets inside cell
            box_tgt[b, i, j, 0] = cy - i
            box_tgt[b, i, j, 1] = cx - j
            box_tgt[b, i, j, 2] = w
            box_tgt[b, i, j, 3] = h
            cls_tgt[b, i, j, int(c)] = 1.0

    bce = nn.BCEWithLogitsLoss(reduction="mean")
    ce = nn.BCEWithLogitsLoss(reduction="mean")  # multi‑label one‑hot

    obj_loss = bce(obj_pred, obj_tgt)
    noobj_loss = bce(obj_pred[obj_tgt == 0], obj_tgt[obj_tgt == 0]) * lambda_noobj
    box_loss = (
        F.mse_loss(box_pred[obj_tgt == 1], box_tgt[obj_tgt == 1]) * lambda_box
        if obj_tgt.sum() > 0
        else torch.tensor(0.0, device=pred.device)
    )
    cls_loss = (
        ce(cls_logits[obj_tgt == 1], cls_tgt[obj_tgt == 1])
        if obj_tgt.sum() > 0
        else torch.tensor(0.0, device=pred.device)
    )

    loss = obj_loss + noobj_loss + box_loss + cls_loss
    return loss, {
        "obj_loss": obj_loss.detach(),
        "noobj_loss": noobj_loss.detach(),
        "box_loss": box_loss.detach() if isinstance(box_loss, torch.Tensor) else box_loss,
        "cls_loss": cls_loss.detach() if isinstance(cls_loss, torch.Tensor) else cls_loss,
    }


def to_cell_targets(bboxes_rel, labels, S: int):
    # bboxes_rel: Nx4 in [0,1] YOLO (cx,cy,w,h), labels: N
    # Convert to cell‑space targets list[(cx_cell,cy_cell,w_cell,h_cell,cls)]
    out = []
    for (cx, cy, w, h), c in zip(bboxes_rel, labels, strict=False):
        out.append([cx * S, cy * S, w * S, h * S, int(c)])
    return out
