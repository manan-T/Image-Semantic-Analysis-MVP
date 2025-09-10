import torch
import torch.nn.functional as F
from torchmetrics.classification import JaccardIndex


def make_miou(num_classes: int):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if num_classes == 2:
        return JaccardIndex(task="binary").to(device)  # measure foreground IoU
    return JaccardIndex(task="multiclass", num_classes=num_classes).to(device)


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


def seg_losses(logits: torch.Tensor, target: torch.Tensor, kind: str = "ce") -> torch.Tensor:
    """kind: 'ce' | 'dice' | 'dice_ce'."""
    if kind == "ce":
        return F.cross_entropy(logits, target)
    if kind == "dice":
        return (
            dice_loss_binary(logits, target)
            if logits.shape[1] == 2
            else dice_loss_multiclass(logits, target)
        )
    if kind == "dice_ce":
        ce = F.cross_entropy(logits, target)
        d = (
            dice_loss_binary(logits, target)
            if logits.shape[1] == 2
            else dice_loss_multiclass(logits, target)
        )
        return 0.5 * ce + 0.5 * d
    # fallback
    return F.cross_entropy(logits, target)
