import argparse
from pathlib import Path

import torch

from drshym.models.unet import UNet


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument(
        "--image_size",
        type=int,
        default=None,
        help="defaults to saved cfg.train.image_size if present",
    )
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--out_dir", default="exports")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    state = torch.load(args.ckpt, map_location="cpu")
    saved_cfg = state.get("cfg", None)
    model = build_unet_from_cfg(saved_cfg).to(device)
    model.load_state_dict(state["model_state"] if "model_state" in state else state)
    model.eval()

    img_size = args.image_size
    if img_size is None and saved_cfg:
        img_size = int(saved_cfg.get("train", {}).get("image_size", 384))
    if img_size is None:
        img_size = 384

    dummy = torch.randn(1, 3, img_size, img_size, device=device)

    # TorchScript
    traced = torch.jit.trace(model, dummy)
    ts_path = out / "segmenter_ts.pt"
    traced.save(str(ts_path))

    # ONNX
    onnx_path = out / "segmenter.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=args.opset,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    print(f"Saved: {ts_path} and {onnx_path}")


if __name__ == "__main__":
    main()
