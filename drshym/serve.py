from __future__ import annotations

import argparse
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn as nn

from drshym.ckpt import load_segmenter_from_ckpt

# --- Gradio imports + a tiny compatibility shim (prevents "argument of type 'bool' is not iterable") ---
try:
    import gradio as gr
except ImportError:
    raise SystemExit("Gradio not installed. Run: pip install 'gradio>=4.44,<5'")


def _first_conv_in_channels(model: nn.Module) -> int:
    """Find the first Conv2d's in_channels; default to 3 if not found."""
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            return m.in_channels
    return 3


# Some gradio versions blow up while building the API schema for Blocks;
# this monkeypatch keeps the app alive instead of raising.
try:
    import gradio_client.utils as _gc_utils

    _orig_json2py = _gc_utils.json_schema_to_python_type

    def _json_schema_to_python_type_safe(schema, defs=None):
        try:
            return _orig_json2py(schema, defs)
        except Exception:
            return "Any"  # fall back to a generic type

    _gc_utils.json_schema_to_python_type = _json_schema_to_python_type_safe
except Exception:
    pass
# -----------------------------------------------------------------------------------------------


def _make_pad(image_size: int):
    """Pad to a square image_size using whatever parameter names your Albumentations has."""
    import inspect

    sig = inspect.signature(A.PadIfNeeded.__init__).parameters
    import cv2 as _cv2

    kwargs = {}
    if "border_mode" in sig:
        kwargs["border_mode"] = _cv2.BORDER_CONSTANT
    if "value" in sig:
        kwargs["value"] = 0
    elif "border_value" in sig:
        kwargs["border_value"] = 0
    return A.PadIfNeeded(min_height=image_size, min_width=image_size, **kwargs)


def preprocess(img: np.ndarray, image_size: int = 384, expected_in_ch: int | None = None):
    t = A.Compose([A.LongestMaxSize(max_size=image_size), _make_pad(image_size)])
    out = t(image=img)
    ten = np.transpose(out["image"].astype(np.float32) / 255.0, (2, 0, 1))  # (C,H,W)

    if expected_in_ch is not None and ten.shape[0] != expected_in_ch:
        c = ten.shape[0]
        if expected_in_ch == 1:
            # grayscale
            ten = ten.mean(axis=0, keepdims=True)
        elif expected_in_ch == 2:
            # take first two channels or duplicate if fewer
            ten = ten[:2] if c >= 2 else np.concatenate([ten, ten], axis=0)
        elif expected_in_ch > c:
            pad = np.zeros((expected_in_ch - c, ten.shape[1], ten.shape[2]), dtype=ten.dtype)
            ten = np.concatenate([ten, pad], axis=0)
        else:
            ten = ten[:expected_in_ch]

    return torch.from_numpy(ten), img.shape[:2]


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    over = rgb.copy()
    color = np.array([255, 0, 0], dtype=np.uint8)  # red overlay
    over[mask == 1] = (alpha * color + (1 - alpha) * over[mask == 1]).astype(np.uint8)
    return over


def make_app(ckpt_path: str, image_size: int, thr: float, device: str, arch, encoder, num_classes):
    model, meta = load_segmenter_from_ckpt(ckpt_path, device, arch, encoder, num_classes)
    exp_in_ch = _first_conv_in_channels(model)
    print(f"[boot] first conv expects {exp_in_ch} input channels")

    def predict(img, thr_in, fg_idx):
        if img is None:
            return None, None
        rgb = img  # gr.Image(type="numpy") gives RGB or RGBA/gray depending on source

        # Robustly coerce to 3-channel RGB
        if rgb.ndim == 2:  # grayscale -> RGB
            rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
        elif rgb.shape[2] == 4:  # RGBA -> RGB
            rgb = cv2.cvtColor(rgb, cv2.COLOR_RGBA2RGB)

        x, (h0, w0) = preprocess(rgb, image_size, expected_in_ch=exp_in_ch)
        with torch.no_grad():
            logits = model(x.unsqueeze(0).to(device))
            probs = torch.softmax(logits, dim=1)[0].float().cpu().numpy()  # shape: (C,H,W)
            prob = probs[int(fg_idx)]
        print(
            f"[debug] prob stats: min={prob.min():.3f}  max={prob.max():.3f}  mean={prob.mean():.3f}"
        )
        mask = (prob >= float(thr_in)).astype(np.uint8)
        kernel1 = np.ones((3, 3), np.uint8)
        kernel2 = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel2)
        mask = cv2.resize(mask, (w0, h0), interpolation=cv2.INTER_NEAREST)

        over = overlay_mask(rgb, mask)
        return over, (mask * 255).astype(np.uint8)

    title = "DrShym — Segmentation Demo"
    desc = f"ckpt: {Path(ckpt_path).name} | thr={thr} | size={image_size}"

    with gr.Blocks(analytics_enabled=False) as demo:
        gr.Markdown(f"## {title}\n{desc}")
        inp = gr.Image(type="numpy", label="Input image", sources=["upload", "clipboard"])
        thr_slider = gr.Slider(0.0, 1.0, step=0.01, value=thr, label="Threshold")
        fg_radio = gr.Radio(choices=[0, 1], value=1, label="Foreground class channel")
        out_overlay = gr.Image(type="numpy", label="Overlay")
        out_mask = gr.Image(type="numpy", label="Mask", image_mode="L")
        btn = gr.Button("Predict")

        # Give the endpoint an explicit api_name so the frontend *always* binds.
        btn.click(
            predict,
            inputs=[inp, thr_slider, fg_radio],
            outputs=[out_overlay, out_mask],
            concurrency_limit=2,
            api_name="predict",
        )

    # queue for responsiveness; new API signature across gradio versions
    try:
        demo.queue(max_size=32)
    except TypeError:
        demo.queue()

    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--share", action="store_true", help="Create a public Gradio link (tunnel).")
    ap.add_argument("--server_port", type=int, default=7860)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--encoder", default=None)
    ap.add_argument("--num_classes", type=int, default=None)
    args = ap.parse_args()

    app = make_app(
        args.ckpt, args.image_size, args.thr, args.device, args.arch, args.encoder, args.num_classes
    )

    app.launch(
        server_name="127.0.0.1",  # works on your machine; use --share for public
        server_port=args.server_port,
        share=args.share,
        max_threads=10,
        show_api=False,  # avoids API schema route that triggers older-client bug
    )


if __name__ == "__main__":
    main()
