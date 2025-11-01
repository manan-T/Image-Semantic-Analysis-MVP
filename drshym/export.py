from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from drshym.ckpt import load_segmenter_from_ckpt


def load_model(ckpt_path: str, device: str = "cpu"):
    ckpt = torch.load(ckpt_path, map_location=device)
    model = ckpt["model"] if "model" in ckpt else None
    if model is None and "state_dict" in ckpt:
        from drshym.models import build_segmenter

        model = build_segmenter(
            ckpt.get("arch", "unet"), ckpt.get("encoder", "dino_v2_small"), num_classes=2
        )
        model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval().to(device)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--image_size", type=int, default=384)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--arch", default=None)
    ap.add_argument("--encoder", default=None)
    ap.add_argument("--num_classes", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model, _ = load_segmenter_from_ckpt(
        args.ckpt,
        device=args.device,
        arch=args.arch,
        encoder=args.encoder,
        num_classes=args.num_classes,
    )

    ex = torch.randn(1, 3, args.image_size, args.image_size, device=args.device)

    ts_path = str(Path(args.out_dir, "model.ts"))
    traced = torch.jit.trace(model, ex)
    traced.save(ts_path)
    print(f"[export] TorchScript -> {ts_path}")

    onnx_path = str(Path(args.out_dir, "model.onnx"))
    torch.onnx.export(
        model,
        ex,
        onnx_path,
        input_names=["images"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"images": {2: "h", 3: "w"}, "logits": {2: "h", 3: "w"}},
        do_constant_folding=True,
    )
    print(f"[export] ONNX -> {onnx_path}")


if __name__ == "__main__":
    main()
