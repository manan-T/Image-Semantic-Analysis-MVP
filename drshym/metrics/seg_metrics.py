import torch


def _tp_fp_fn(pred: torch.Tensor, true: torch.Tensor, num_classes: int = 2):
    if pred.dim() == 4:
        pred = pred.argmax(1)
    # flatten
    pred = pred.view(-1)
    true = true.view(-1)
    tp = torch.zeros(num_classes, device=pred.device)
    fp = torch.zeros_like(tp)
    fn = torch.zeros_like(tp)
    for c in range(num_classes):
        p = pred == c
        t = true == c
        tp[c] = (p & t).sum()
        fp[c] = (p & ~t).sum()
        fn[c] = (~p & t).sum()
    return tp, fp, fn


@torch.no_grad()
def dice_score(logits, y, num_classes=2, eps=1e-6):
    tp, fp, fn = _tp_fp_fn(logits, y, num_classes)
    dice_c = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    return dice_c.mean().item()


@torch.no_grad()
def miou(logits, y, num_classes=2, eps=1e-6):
    tp, fp, fn = _tp_fp_fn(logits, y, num_classes)
    iou_c = (tp + eps) / (tp + fp + fn + eps)
    return iou_c.mean().item()


@torch.no_grad()
def sensitivity(logits, y, num_classes=2, positive_class=1, eps=1e-6):
    tp, fp, fn = _tp_fp_fn(logits, y, num_classes)
    # recall of positive_class
    return (tp[positive_class] + eps).item() / (
        tp[positive_class] + fn[positive_class] + eps
    ).item()
