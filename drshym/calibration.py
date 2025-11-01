import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from drshym.data.datasets import JsonlSegDataset
from drshym.models.unet import UNet


# ---- minimal UNet builder (matches your predict.py logic) ----
def build_unet_from_cfg(saved_cfg: dict | None):
    import inspect

    in_channels, num_classes, channels = 3, 2, [64, 128, 256, 512]
    if saved_cfg:
        m = saved_cfg.get("model", {})
        d = saved_cfg.get("domain", {})
        in_channels = m.get("in_channels", in_channels)
        num_classes = d.get("num_classes", m.get("num_classes", num_classes))
        channels = m.get("seg_channels", channels)
    sig = inspect.signature(UNet).parameters
    kw = {}
    if "in_ch" in sig:
        kw["in_ch"] = in_channels
    elif "in_channels" in sig:
        kw["in_channels"] = in_channels
    if "num_classes" in sig:
        kw["num_classes"] = num_classes
    elif "n_classes" in sig:
        kw["n_classes"] = num_classes
    if "channels" in sig:
        kw["channels"] = channels
    elif "widths" in sig:
        kw["widths"] = channels
    elif "base" in sig:
        kw["base"] = channels[0]
    return UNet(**kw)


@torch.no_grad()
def collect_logits_labels(loader, model, device, image_size: int | None = None):
    import torch.nn.functional as F

    model.eval()
    all_logits, all_y = [], []
    for x, y in loader:
        if y.ndim == 4:
            y = y[:, 0]

        if image_size is not None:
            x = F.interpolate(
                x, size=(image_size, image_size), mode="bilinear", align_corners=False
            )
            y = (
                F.interpolate(y.unsqueeze(1).float(), size=(image_size, image_size), mode="nearest")
                .squeeze(1)
                .long()
            )

        x = x.to(device, non_blocking=True)
        logits = model(x).detach().cpu()  # [B,C,H,W]
        y = y.detach().cpu()  # [B,H,W]

        B, C, H, W = logits.shape
        all_logits.append(logits.permute(0, 2, 3, 1).reshape(-1, C))
        all_y.append(y.reshape(-1))
    return torch.cat(all_logits, 0), torch.cat(all_y, 0)


def probs_from_logits(logits, T: float = 1.0):
    # 2-class softmax; return p_fg in [0,1] as torch.Tensor [N]
    x = logits / T
    sm = torch.softmax(x, dim=1)
    p_bg = sm[:, 0]
    p_fg = 1.0 - p_bg
    return p_fg


def expected_calibration_error(p_fg: torch.Tensor, y: torch.Tensor, n_bins: int = 15):
    # ECE for binary via "predicted class confidence"
    # confidence = max(p_fg, 1-p_fg); predicted = 1 if p_fg>=0.5 else 0
    p = p_fg.clamp(1e-6, 1 - 1e-6)
    pred = (p >= 0.5).long()
    conf = torch.where(pred == 1, p, 1.0 - p)
    correct = (pred == y).float()
    bins = torch.linspace(0, 1, steps=n_bins + 1)
    ece = torch.tensor(0.0)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf >= lo) & (conf < hi) if i < n_bins - 1 else (conf >= lo) & (conf <= hi)
        if m.any():
            conf_mean = conf[m].mean()
            acc = correct[m].mean()
            w = m.float().mean()
            ece += w * (conf_mean - acc).abs()
    return ece.item()


def brier_score(p_fg: torch.Tensor, y: torch.Tensor):
    yf = y.float()
    return torch.mean((p_fg - yf) ** 2).item()


def fit_temperature(logits: torch.Tensor, y: torch.Tensor, max_iter: int = 250, lr: float = 0.1):
    # optimize a single temperature T>0 by minimizing CE over 2-class logits
    device = logits.device
    ce = nn.CrossEntropyLoss()
    log_T = torch.zeros([], device=device, requires_grad=True)  # T=1 init
    opt = torch.optim.LBFGS([log_T], lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe")

    y = y.to(device)
    logits = logits.to(device)

    def closure():
        opt.zero_grad()
        T = torch.exp(log_T) + 1e-6
        loss = ce(logits / T, y)
        loss.backward()
        return loss

    opt.step(closure)
    T = torch.exp(log_T).item()
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records_jsonl", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--bins", type=int, default=15)
    ap.add_argument("--out_json", default="calibration_results.json")
    ap.add_argument("--plot", default=None)  # optional reliability plot png
    args = ap.parse_args()

    # dataset (val) — use same keys your JsonlSegDataset expects
    ds = JsonlSegDataset(
        args.records_jsonl, image_key="provenance.path", mask_key="mask_path", transform=None
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True
    )

    # model
    state = torch.load(args.ckpt, map_location="cpu")
    saved_cfg = state.get("cfg")
    model = build_unet_from_cfg(saved_cfg)
    model.load_state_dict(state["model_state"] if "model_state" in state else state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # collect logits/labels
    logits, y = collect_logits_labels(loader, model, device, image_size=args.image_size)

    # uncalibrated
    p0 = probs_from_logits(logits, T=1.0)
    ece0 = expected_calibration_error(p0, y, n_bins=args.bins)
    brier0 = brier_score(p0, y)

    # fit temperature
    T_star = fit_temperature(logits, y)
    p1 = probs_from_logits(logits, T=T_star)
    ece1 = expected_calibration_error(p1, y, n_bins=args.bins)
    brier1 = brier_score(p1, y)

    red = 100.0 * (ece0 - ece1) / max(ece0, 1e-12)

    out = {
        "ckpt": args.ckpt,
        "image_size": args.image_size,
        "bins": args.bins,
        "ece_before": ece0,
        "ece_after": ece1,
        "ece_reduction_pct": red,
        "brier_before": brier0,
        "brier_after": brier1,
        "temperature": T_star,
        "recommended_thr": 0.45,  # from your sweep
        "post": {"type": "lcc_erode", "erode_k": 3, "erode_iter": 1},
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)

    print(f"ECE (uncal): {ece0:.4f} | ECE (temp T={T_star:.3f}): {ece1:.4f} | ↓ {red:.1f}%")
    print(f"Brier: {brier0:.4f} -> {brier1:.4f}")
    print(f"Saved: {args.out_json}")

    # optional simple reliability diagram
    if args.plot:
        import matplotlib.pyplot as plt

        def rel_points(p, y, bins):
            p = p.clamp(1e-6, 1 - 1e-6)
            pred = (p >= 0.5).long()
            conf = torch.where(pred == 1, p, 1.0 - p)
            corr = (pred == y).float()
            edges = torch.linspace(0, 1, bins + 1)
            xs, ys, ws = [], [], []
            for i in range(bins):
                lo, hi = edges[i], edges[i + 1]
                m = (conf >= lo) & (conf < hi) if i < bins - 1 else (conf >= lo) & (conf <= hi)
                if m.any():
                    xs.append(conf[m].mean().item())
                    ys.append(corr[m].mean().item())
                    ws.append(m.float().mean().item())
            return np.array(xs), np.array(ys), np.array(ws)

        x0, y0, w0 = rel_points(p0, y, args.bins)
        x1, y1, w1 = rel_points(p1, y, args.bins)
        plt.figure()
        plt.plot([0, 1], [0, 1], "k--", linewidth=1)
        plt.scatter(x0, y0, s=200 * w0, label=f"uncal (ECE {ece0:.3f})")
        plt.scatter(x1, y1, s=200 * w1, label=f"temp T={T_star:.2f} (ECE {ece1:.3f})")
        plt.xlabel("Confidence")
        plt.ylabel("Empirical accuracy")
        plt.legend()
        plt.title("Reliability diagram (binary seg, per-pixel)")
        plt.tight_layout()
        plt.savefig(args.plot, dpi=160)
        print(f"Plot: {args.plot}")


if __name__ == "__main__":
    main()
