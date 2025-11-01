# drshym/evaluate.py
import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from drshym.data.datasets import JsonlSegDataset, make_seg_transform
from drshym.models.unet import UNet


def keep_largest_cc(mask_uint8: np.ndarray) -> np.ndarray:
    num, labels = cv2.connectedComponents(mask_uint8.astype(np.uint8))
    if num <= 2:
        return mask_uint8
    counts = np.bincount(labels.ravel())[1:]
    largest = 1 + np.argmax(counts)
    return (labels == largest).astype(np.uint8)


def erode_mask(mask_uint8: np.ndarray, k: int = 3, it: int = 1) -> np.ndarray:
    k = max(1, int(k))
    k = k if k % 2 == 1 else k + 1
    kernel = np.ones((k, k), np.uint8)
    return cv2.erode(mask_uint8.astype(np.uint8), kernel, iterations=int(it))


def logits_to_fg_prob(
    logits: torch.Tensor, temp: float = 1.0, bg_bias: float = 0.0
) -> torch.Tensor:
    """
    Return foreground probability (B,1,H,W).
    If C==1: sigmoid(logit/temp).
    If C>=2: assume ch0 = background, apply bg_bias to bg logit, then softmax(logits/temp).
    """
    if logits.shape[1] == 1:
        return torch.sigmoid(logits / temp)
    x = logits / temp
    x = x.clone()
    x[:, 0:1, ...] = x[:, 0:1, ...] + bg_bias
    sm = torch.softmax(x, dim=1)
    return 1.0 - sm[:, 0:1, ...]


def resolve_key(rec: dict, dotted: str, default=None):
    if not dotted:
        return default
    cur = rec
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur


def build_unet_from_cfg(saved_cfg: dict | None, num_classes_cli: int):
    import inspect

    in_channels = 3
    num_classes = num_classes_cli
    channels = [64, 128, 256, 512]
    if saved_cfg:
        m = saved_cfg.get("model", {})
        d = saved_cfg.get("domain", {})
        in_channels = m.get("in_channels", in_channels)
        num_classes = d.get("num_classes", m.get("num_classes", num_classes))
        channels = m.get("seg_channels", channels)

    unet_sig = inspect.signature(UNet).parameters
    kwargs = {}
    if "in_ch" in unet_sig:
        kwargs["in_ch"] = in_channels
    elif "in_channels" in unet_sig:
        kwargs["in_channels"] = in_channels
    if "num_classes" in unet_sig:
        kwargs["num_classes"] = num_classes
    elif "n_classes" in unet_sig:
        kwargs["n_classes"] = num_classes
    if "channels" in unet_sig:
        kwargs["channels"] = channels
    elif "widths" in unet_sig:
        kwargs["widths"] = channels
    elif "base" in unet_sig:
        kwargs["base"] = channels[0]
    return UNet(**kwargs)


def make_overlay(img_bgr: np.ndarray, pred_mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    overlay = img_bgr.copy()
    color = (0, 255, 0)
    m3 = np.stack([pred_mask] * 3, axis=-1).astype(bool)
    overlay[m3] = (overlay[m3] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    return overlay


@torch.no_grad()
def binarize_masks(pred_probs: torch.Tensor, thr: float = 0.5) -> torch.Tensor:
    return (pred_probs >= thr).to(torch.uint8)  # Bx1xHxW


@torch.no_grad()
def dice_coef(pred_mask: torch.Tensor, gt_mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inter = (pred_mask & gt_mask).sum(dim=(1, 2, 3)).float()
    union = pred_mask.sum(dim=(1, 2, 3)).float() + gt_mask.sum(dim=(1, 2, 3)).float()
    return (2 * inter + eps) / (union + eps)


@torch.no_grad()
def iou(pred_mask: torch.Tensor, gt_mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inter = (pred_mask & gt_mask).sum(dim=(1, 2, 3)).float()
    union = (pred_mask | gt_mask).sum(dim=(1, 2, 3)).float()
    return (inter + eps) / (union + eps)


@torch.no_grad()
def sensitivity(pred_mask: torch.Tensor, gt_mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    tp = (pred_mask & gt_mask).sum(dim=(1, 2, 3)).float()
    fn = ((~pred_mask.bool()) & gt_mask.bool()).sum(dim=(1, 2, 3)).float()
    return (tp + eps) / (tp + fn + eps)


# -------- main --------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records_jsonl", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--out_dir", default="eval_out")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument(
        "--bg_bias",
        type=float,
        default=0.0,
        help="additive bias to background logit before softmax",
    )
    ap.add_argument(
        "--temp", type=float, default=1.0, help="temperature for logits (softmax/sigmoid)"
    )
    ap.add_argument("--image_key", default=None)
    ap.add_argument(
        "--post",
        choices=["none", "lcc", "lcc_erode"],
        default="none",
        help="post-process predicted binary mask",
    )
    ap.add_argument("--erode_k", type=int, default=3, help="erosion kernel size (odd)")
    ap.add_argument("--erode_iter", type=int, default=1, help="erosion iterations")
    ap.add_argument("--mask_key", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load checkpoint & cfg
    state = torch.load(args.ckpt, map_location="cpu")
    saved_cfg = state.get("cfg", None)

    # build model compatible with your UNet signature
    num_classes_cli = 2
    if saved_cfg and "domain" in saved_cfg and "num_classes" in saved_cfg["domain"]:
        num_classes_cli = int(saved_cfg["domain"]["num_classes"])
    model = build_unet_from_cfg(saved_cfg, num_classes_cli).to(device)
    model.load_state_dict(state["model_state"] if "model_state" in state else state)
    model.eval()

    # dataset + loader (no aug; just resize/normalize)
    tf = make_seg_transform(args.image_size, 0.0)
    ik = (
        (saved_cfg or {}).get("domain", {}).get("seg_image_key", "image_path")
        if args.image_key is None
        else args.image_key
    )
    mk = (
        (saved_cfg or {}).get("domain", {}).get("seg_mask_key", "mask_path")
        if args.mask_key is None
        else args.mask_key
    )

    ds = JsonlSegDataset(
        args.records_jsonl,
        tf,
        subset=None,
        image_key=ik,
        mask_key=mk,
        image_window=(saved_cfg or {}).get("domain", {}).get("image_window", None),
        generate_synthetic_mask=False,
    )
    dl = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True
    )

    per_case = []
    dice_list, iou_list, sens_list = [], [], []
    global_idx = 0

    with torch.no_grad():
        for imgs, gts in tqdm(dl, desc="Evaluating"):
            imgs = imgs.to(device, non_blocking=True)
            gts = gts.to(device).unsqueeze(1).to(torch.uint8)

            if args.tta:
                outs = []
                x = imgs
                outs.append(model(x))
                outs.append(model(torch.flip(x, dims=[-1])))  # hflip
                outs.append(model(torch.flip(x, dims=[-2])))  # vflip
                outs.append(model(torch.flip(x, dims=[-1, -2])))  # hvflip

                probs = logits_to_fg_prob(outs[0], temp=args.temp, bg_bias=args.bg_bias)
                probs += torch.flip(
                    logits_to_fg_prob(outs[1], temp=args.temp, bg_bias=args.bg_bias), dims=[-1]
                )
                probs += torch.flip(
                    logits_to_fg_prob(outs[2], temp=args.temp, bg_bias=args.bg_bias), dims=[-2]
                )
                probs += torch.flip(
                    logits_to_fg_prob(outs[3], temp=args.temp, bg_bias=args.bg_bias), dims=[-1, -2]
                )
                probs = probs / 4.0
            else:
                logits = model(imgs)
                probs = logits_to_fg_prob(logits, temp=args.temp, bg_bias=args.bg_bias)

            preds = binarize_masks(probs, thr=args.thr)
            d = dice_coef(preds, gts)
            j = iou(preds, gts)
            s = sensitivity(preds, gts)

            dice_list.extend(d.cpu().tolist())
            iou_list.extend(j.cpu().tolist())
            sens_list.extend(s.cpu().tolist())

            # overlays using original file path if available
            for i in range(preds.size(0)):
                pm = preds[i, 0].cpu().numpy().astype(np.uint8)
                if args.post in ("lcc", "lcc_erode"):
                    pm = keep_largest_cc(pm)
                if args.post == "lcc_erode":
                    pm = erode_mask(pm, k=args.erode_k, it=args.erode_iter)
                try:
                    rec = ds.items[global_idx]
                    img_path = resolve_key(rec, ik, None) if isinstance(rec, dict) else None
                    if img_path and os.path.exists(img_path):
                        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
                        pm_resized = cv2.resize(
                            pm,
                            (img_bgr.shape[1], img_bgr.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        )
                        ov = make_overlay(img_bgr, pm_resized)
                        cv2.imwrite(str(out_dir / f"overlay_{global_idx:05d}.png"), ov)
                except Exception:
                    pass
                per_case.append(
                    {
                        "idx": global_idx,
                        "dice": float(d[i].cpu()),
                        "iou": float(j[i].cpu()),
                        "sensitivity": float(s[i].cpu()),
                    }
                )
                global_idx += 1

    csv_path = out_dir / "per_case_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["idx", "dice", "iou", "sensitivity"])
        w.writeheader()
        for r in per_case:
            w.writerow(r)

    print(
        f"Dice: {np.mean(dice_list):.4f} | mIoU: {np.mean(iou_list):.4f} | Sensitivity: {np.mean(sens_list):.4f}"
    )
    print(f"Per-case CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()
