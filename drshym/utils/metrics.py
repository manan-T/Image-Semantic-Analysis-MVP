import torch
import torch.nn.functional as F


def area_ratio_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Encourage the predicted foreground AREA ratio to match the mask's.
    logits: [B,C,H,W] (softmax over C, foreground is class 1)
    target: [B,H,W] (0/1)
    """
    probs_fg = torch.softmax(logits, dim=1)[:, 1]  # [B,H,W]
    tgt_fg = (target == 1).float()  # [B,H,W]
    pred_r = probs_fg.mean(dim=(1, 2))  # [B]
    true_r = tgt_fg.mean(dim=(1, 2))  # [B]
    return F.mse_loss(pred_r, true_r)


def entropy_reg_loss(logits: torch.Tensor) -> torch.Tensor:
    """
    Encourage higher prediction entropy (avoid over-confident 0/1 collapse).
    Returns NEGATIVE mean entropy so adding a positive weight maximizes entropy.
    """
    p = torch.softmax(logits, dim=1).clamp(1e-6, 1 - 1e-6)  # [B,C,H,W]
    ent = -(p * p.log()).sum(dim=1)  # [B,H,W]
    return -ent.mean()


def _dice_loss_from_logits(logits, target, eps: float = 1e-6):
    # logits: [B, C, H, W], target: [B, H, W] (long)
    # foreground = class 1
    probs = torch.softmax(logits, dim=1)[:, 1]  # [B, H, W]
    tgt = (target == 1).float()  # [B, H, W]
    inter = (probs * tgt).sum(dim=(1, 2))
    denom = probs.sum(dim=(1, 2)) + tgt.sum(dim=(1, 2)) + eps
    dice = 1.0 - (2.0 * inter + eps) / denom
    return dice.mean()


def _weighted_ce(logits, target, fg_weight: float = 1.0):
    # class 0 = background, class 1 = foreground
    w = torch.tensor([1.0, float(fg_weight)], device=logits.device, dtype=logits.dtype)
    return F.cross_entropy(logits, target, weight=w)


def _tp_fp_fn(pred: torch.Tensor, true: torch.Tensor, num_classes: int = 2):
    # pred can be logits (B,C,H,W) or class map (B,H,W)
    if pred.dim() == 4:  # logits
        pred = pred.argmax(1)
    pred = pred.view(-1)
    true = true.view(-1)
    device = pred.device
    tp = torch.zeros(num_classes, device=device)
    fp = torch.zeros(num_classes, device=device)
    fn = torch.zeros(num_classes, device=device)
    for c in range(num_classes):
        p = pred == c
        t = true == c
        tp[c] = (p & t).sum()
        fp[c] = (p & ~t).sum()
        fn[c] = (~p & t).sum()
    return tp, fp, fn


class _MeanIoURobust:
    """
    Robust mIoU:
      • averages only over classes present in GT (tp+fn>0)
      • ignores background (class 0) by default
      • returns 0.0 if no foreground present (instead of ~1.0 illusions)
    """

    def __init__(self, num_classes: int, ignore_background: bool = True):
        self.num_classes = num_classes
        self.ignore_background = ignore_background
        self.tp = torch.zeros(num_classes)
        self.fp = torch.zeros(num_classes)
        self.fn = torch.zeros(num_classes)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, target: torch.Tensor):
        tp, fp, fn = _tp_fp_fn(preds, target, self.num_classes)
        dev = tp.device
        if self.tp.device != dev:
            self.tp = self.tp.to(dev)
            self.fp = self.fp.to(dev)
            self.fn = self.fn.to(dev)
        self.tp += tp
        self.fp += fp
        self.fn += fn

    @torch.no_grad()
    def compute_per_class(self):
        eps = 1e-6
        denom = self.tp + self.fp + self.fn + eps
        iou_c = (self.tp + eps) / denom  # (C,)
        present = (self.tp + self.fn) > 0
        if self.ignore_background and self.num_classes > 1:
            present[0] = False
        return iou_c, present

    @torch.no_grad()
    def compute(self):
        iou_c, present = self.compute_per_class()
        return iou_c[present].mean() if present.any() else torch.tensor(0.0, device=iou_c.device)

    def reset(self):
        dev = self.tp.device
        self.tp = torch.zeros(self.num_classes, device=dev)
        self.fp = torch.zeros(self.num_classes, device=dev)
        self.fn = torch.zeros(self.num_classes, device=dev)


def make_miou(num_classes: int):
    return _MeanIoURobust(num_classes=num_classes, ignore_background=True)


def dice_loss_binary(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Binary Dice, assumes class-1 is foreground."""
    probs_fg = torch.softmax(logits, dim=1)[:, 1, ...]
    target_fg = (target == 1).float()
    inter = (probs_fg * target_fg).sum(dim=(1, 2))
    union = probs_fg.sum(dim=(1, 2)) + target_fg.sum(dim=(1, 2))
    dice = (2 * inter + eps) / (union + eps)
    return 1 - dice.mean()


def dice_loss_multiclass(
    logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Generalized multiclass Dice."""
    num_classes = logits.shape[1]
    probs = torch.softmax(logits, dim=1)
    tgt_1h = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
    inter = (probs * tgt_1h).sum(dim=(2, 3))
    denom = (probs + tgt_1h).sum(dim=(2, 3)).clamp_min(eps)
    dice_c = 1 - (2 * inter + eps) / (denom + eps)  # per-class dice loss
    return dice_c.mean()


def seg_losses(logits, masks, kind: str = "ce", fg_weight: float = 1.0):
    kind = (kind or "ce").lower()
    if kind == "ce":
        return F.cross_entropy(logits, masks)
    if kind in ("dice", "soft_dice"):
        return _dice_loss_from_logits(logits, masks)
    if kind in ("dice_ce", "cedice", "ce_dice"):
        return 0.5 * F.cross_entropy(logits, masks) + 0.5 * _dice_loss_from_logits(logits, masks)
    if kind in ("dice_wce", "wce_dice", "dice+weightedce"):
        return 0.5 * _weighted_ce(
            logits, masks, fg_weight=fg_weight
        ) + 0.5 * _dice_loss_from_logits(logits, masks)
    if kind in ("wce", "weighted_ce"):
        return _weighted_ce(logits, masks, fg_weight=fg_weight)
    # fallback
    return F.cross_entropy(logits, masks)
