import torch
import torch.nn.functional as F


def to_onehot(pred: torch.Tensor, num_classes: int) -> torch.Tensor:
    # pred: BxCxHxW (logits or probs)
    if pred.shape[1] == 1 and num_classes == 2:
        # binary logits/probs -> stack background and foreground
        p1 = torch.sigmoid(pred)
        p0 = 1.0 - p1
        return torch.cat([p0, p1], dim=1)
    # assume probs already
    return pred


@torch.no_grad()
def binarize_masks(pred: torch.Tensor, thr: float = 0.5) -> torch.Tensor:
    # pred: Bx1xHxW (prob for foreground)
    return (pred >= thr).to(torch.uint8)


@torch.no_grad()
def dice_coef(pred_mask: torch.Tensor, gt_mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # pred_mask, gt_mask: Bx1xHxW (0/1)
    inter = (pred_mask & gt_mask).sum(dim=(1, 2, 3)).float()
    union = pred_mask.sum(dim=(1, 2, 3)).float() + gt_mask.sum(dim=(1, 2, 3)).float()
    return (2.0 * inter + eps) / (union + eps)  # B


@torch.no_grad()
def iou(pred_mask: torch.Tensor, gt_mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inter = (pred_mask & gt_mask).sum(dim=(1, 2, 3)).float()
    union = (pred_mask | gt_mask).sum(dim=(1, 2, 3)).float()
    return (inter + eps) / (union + eps)


@torch.no_grad()
def sensitivity(pred_mask: torch.Tensor, gt_mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # TP / (TP + FN)
    tp = (pred_mask & gt_mask).sum(dim=(1, 2, 3)).float()
    fn = ((~pred_mask.bool()) & gt_mask.bool()).sum(dim=(1, 2, 3)).float()
    return (tp + eps) / (tp + fn + eps)


@torch.no_grad()
def soft_to_probs(logits: torch.Tensor, num_classes: int) -> torch.Tensor:
    if num_classes == 1:
        return torch.sigmoid(logits)
    return F.softmax(logits, dim=1)
