import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from drshym.models.unet import UNet
from drshym.postproc import apply_post


def logits_to_fg_prob(
    logits: torch.Tensor, temp: float = 1.0, bg_bias: float = 0.0
) -> torch.Tensor:
    if logits.shape[1] == 1:
        return torch.sigmoid(logits / temp)
    x = logits / temp
    x = x.clone()
    x[:, 0:1, ...] = x[:, 0:1, ...] + bg_bias
    sm = torch.softmax(x, dim=1)
    return 1.0 - sm[:, 0:1, ...]


def build_unet_from_cfg(saved_cfg: dict | None):
    import inspect

    in_channels = 3
    num_classes = 2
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


def load_image_rgb(path: str, size: int) -> torch.Tensor:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    img = torch.from_numpy(np.transpose(img, (2, 0, 1))).unsqueeze(0)  # 1x3xHxW
    return img


def make_overlay(img_bgr: np.ndarray, pred_mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    overlay = img_bgr.copy()
    color = (0, 255, 0)
    m3 = np.stack([pred_mask] * 3, axis=-1).astype(bool)
    overlay[m3] = (overlay[m3] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    return overlay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="image file or folder")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--out_dir", default="pred_out")
    ap.add_argument("--bg_bias", type=float, default=0.0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument(
        "--post",
        choices=["none", "lcc", "erode", "lcc_erode"],
        default="none",
        help="Optional post-processing for predicted masks.",
    )
    ap.add_argument(
        "--erode_k",
        type=int,
        default=3,
        help="Erosion kernel size (odd integer). Used if --post includes 'erode'.",
    )
    ap.add_argument(
        "--erode_iter",
        type=int,
        default=1,
        help="Erosion iterations. Used if --post includes 'erode'.",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    state = torch.load(args.ckpt, map_location="cpu")
    saved_cfg = state.get("cfg", None)
    model = build_unet_from_cfg(saved_cfg).to(device)
    model.load_state_dict(state["model_state"] if "model_state" in state else state)
    model.eval()

    p = Path(args.input)
    files = (
        [p]
        if p.is_file()
        else sorted([*p.glob("*.png"), *p.glob("*.jpg"), *p.glob("*.jpeg"), *p.glob("*.bmp")])
    )

    with torch.no_grad():
        for f in files:
            x = load_image_rgb(str(f), args.image_size).to(device)
            logits = model(x)
            prob_fg = logits_to_fg_prob(logits, temp=args.temp, bg_bias=args.bg_bias)
            pm = (prob_fg[0, 0].cpu().numpy() >= args.thr).astype(np.uint8)
            img_bgr = cv2.imread(str(f), cv2.IMREAD_COLOR)
            pm = cv2.resize(
                pm, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST
            )
            if args.post is not None:
                pm = apply_post(
                    pm, method=args.post, erode_k=args.erode_k, erode_iter=args.erode_iter
                )
            pm = apply_post(pm, method=args.post, erode_k=args.erode_k, erode_iter=args.erode_iter)
            ov = make_overlay(img_bgr, pm)
            cv2.imwrite(str(out_dir / f"{f.stem}_mask.png"), pm * 255)
            cv2.imwrite(str(out_dir / f"{f.stem}_overlay.png"), ov)

    print(f"Saved outputs in {out_dir}")


if __name__ == "__main__":
    main()
