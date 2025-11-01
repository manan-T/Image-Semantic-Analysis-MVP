from __future__ import annotations

import inspect
import random
from pathlib import Path

import cv2
import hydra
import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.optim.swa_utils import SWALR, AveragedModel
from torch.utils.data import DataLoader, Subset

from drshym.data.datasets import (
    JsonlDetDataset,
    JsonlSegDataset,
    det_collate,
    make_det_transform,
    make_seg_transform,
)

# detection bits already in your repo; not needed for this seg fix
from drshym.models.det_yolo import YoloTiny, to_cell_targets, yolo_loss
from drshym.models.unet import UNet
from drshym.utils.metrics import area_ratio_loss, entropy_reg_loss, make_miou, seg_losses
from drshym.utils.modelcard import write_model_card


def _set_softmax_prior_bias(model: torch.nn.Module, priors):
    """
    Set the final 1x1 conv bias to log class priors (for softmax).
    Example priors for 2 classes (bg, fg): [0.75, 0.25]
    """
    logp = torch.log(torch.tensor(priors))
    for m in model.modules():
        if (
            isinstance(m, torch.nn.Conv2d)
            and m.kernel_size == (1, 1)
            and m.out_channels == len(priors)
        ):
            with torch.no_grad():
                if m.bias is None:
                    m.bias = torch.nn.Parameter(torch.zeros_like(logp))
                m.bias.copy_(logp.to(m.weight.device, dtype=m.weight.dtype))
            print(f"[Init] set final bias to log-priors={priors}")
            return


def _overlay(mask, color=(255, 0, 0)):
    m = mask.astype(np.uint8) * 255
    m3 = np.stack([m, m, m], axis=-1)
    col = np.zeros_like(m3)
    col[..., 0] = color[0]
    col[..., 1] = color[1]
    col[..., 2] = color[2]
    return np.where(m3 > 0, col, 0)


def save_preds_grid(model, loader, device, out_path: Path, max_items=8):
    model.eval()
    rows = []
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            if i * 2 >= max_items:
                break
            x = x.to(device)
            logits = model(x)
            pred = torch.argmax(logits, dim=1).cpu().numpy()
            y = y.cpu().numpy()
            xnp = (x.cpu().numpy().transpose(0, 2, 3, 1) * 255).astype(np.uint8)
            for j in range(min(len(xnp), 2)):
                img = xnp[j]
                gt = _overlay(y[j] > 0, (0, 255, 0))
                pr = _overlay(pred[j] > 0, (255, 0, 0))
                row = np.hstack(
                    [
                        img,
                        cv2.addWeighted(img, 0.7, gt, 0.3, 0),
                        cv2.addWeighted(img, 0.7, pr, 0.3, 0),
                    ]
                )
                rows.append(row)
    if rows:
        grid = np.vstack(rows)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_optimizer(params, cfg):
    if cfg.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(
            params,
            lr=cfg.train.lr,
            momentum=0.9,
            weight_decay=cfg.train.weight_decay,
        )
    return torch.optim.AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    set_seed(cfg.seed)

    device = get_device()
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment)

    # -----------------------
    # Data
    # -----------------------

    def _assert_nonempty(name, ds, path):
        n = len(ds)
        if n == 0:
            raise RuntimeError(
                f"{name} dataset is empty (0 samples). "
                f"JSONL: {path}\n"
                f"Check that each line has the keys set in config "
                f"(seg_image_key='{cfg.domain.get('seg_image_key','image_path')}', "
                f"seg_mask_key='{cfg.domain.get('seg_mask_key','mask_path')}') "
                f"and that files exist on disk."
            )

    if cfg.task == "seg":
        tf = make_seg_transform(cfg.train.image_size, cfg.augment.hflip_p)
        ik = cfg.domain.get("seg_image_key", "image_path")
        mk = cfg.domain.get("seg_mask_key", "mask_path")
        imwin = cfg.domain.get("image_window", None)
        synth = bool(cfg.domain.get("generate_synthetic_mask", False))

        # If a separate VAL file is provided, use two datasets directly.
        val_path = cfg.domain.get("val_records_jsonl", None)
        if val_path:
            subset_n = (
                int(cfg.train.train_subset)
                if bool(getattr(cfg.train, "overfit_small", False))
                else None
            )
            train_ds = JsonlSegDataset(
                cfg.domain.records_jsonl,
                tf,
                subset=subset_n,
                image_key=ik,
                mask_key=mk,
                image_window=imwin,
                generate_synthetic_mask=synth,
                synthetic_mode=str(cfg.domain.get("synthetic_mode_train", "otsu")),
            )
            val_ds = JsonlSegDataset(
                val_path,
                tf,
                subset=subset_n,  # use same subset for a strict overfit check
                image_key=ik,
                mask_key=mk,
                image_window=imwin,
                generate_synthetic_mask=synth,
                synthetic_mode=str(cfg.domain.get("synthetic_mode_val", "otsu")),
            )
            _assert_nonempty("Train", train_ds, cfg.domain.records_jsonl)
            _assert_nonempty("Val", val_ds, val_path)

        else:
            # Single JSONL → make one dataset and split indices
            full_ds = JsonlSegDataset(
                cfg.domain.records_jsonl,
                tf,
                subset=None,
                image_key=ik,
                mask_key=mk,
                image_window=imwin,
                generate_synthetic_mask=synth,
            )
            _assert_nonempty("Full", full_ds, cfg.domain.records_jsonl)

            N = len(full_ds)
            idx = list(range(N))
            if not cfg.train.overfit_small:
                random.Random(cfg.seed).shuffle(idx)

            def split_counts():
                if cfg.train.overfit_small:
                    n_train = min(int(cfg.train.train_subset), N)
                    return n_train, n_train
                if cfg.train.train_count is not None and cfg.train.val_count is not None:
                    return min(int(cfg.train.train_count), N), min(int(cfg.train.val_count), N)
                vr = float(cfg.train.val_ratio)
                n_val = max(1, int(round(vr * N)))
                n_train = max(1, N - n_val)
                return n_train, n_val

            n_train, n_val = split_counts()
            train_idx = idx[:n_train]
            val_idx = train_idx if cfg.train.overfit_small else idx[n_train : n_train + n_val]

            train_ds = Subset(full_ds, train_idx)
            val_ds = Subset(full_ds, val_idx)

        collate_fn = None

    elif cfg.task == "det":
        tf = make_det_transform(cfg.train.image_size, cfg.augment.hflip_p)
        ik = cfg.domain.get("det_image_key", "image_path")
        bk = cfg.domain.get("det_boxes_key", "boxes")
        lk = cfg.domain.get("det_labels_key", "labels")
        full_ds = JsonlDetDataset(
            cfg.domain.records_jsonl,
            tf,
            subset=None,
            image_key=ik,
            boxes_key=bk,
            labels_key=lk,
        )
        if len(full_ds) == 0:
            raise RuntimeError(f"Detection dataset empty: {cfg.domain.records_jsonl}")
        # Keep your existing split logic for det if needed:
        N = len(full_ds)
        idx = list(range(N))
        if not cfg.train.overfit_small:
            random.Random(cfg.seed).shuffle(idx)

        def split_counts_det():
            if cfg.train.overfit_small:
                n_train = min(int(cfg.train.train_subset), N)
                return n_train, n_train
            if cfg.train.train_count is not None and cfg.train.val_count is not None:
                return min(int(cfg.train.train_count), N), min(int(cfg.train.val_count), N)
            vr = float(cfg.train.val_ratio)
            n_val = max(1, int(round(vr * N)))
            n_train = max(1, N - n_val)
            return n_train, n_val

        n_train, n_val = split_counts_det()
        train_idx = idx[:n_train]
        val_idx = train_idx if cfg.train.overfit_small else idx[n_train : n_train + n_val]
        train_ds = Subset(full_ds, train_idx)
        val_ds = Subset(full_ds, val_idx)
        collate_fn = det_collate

    else:
        raise ValueError("task must be 'seg' or 'det'")

    train_dl = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        collate_fn=collate_fn,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        collate_fn=collate_fn,
    )

    print(f"[Split] train={len(train_ds)} val={len(val_ds)} (seed={cfg.seed})")

    # -----------------------
    # Model
    # -----------------------

    if cfg.task == "seg":
        # Build UNet but adapt to whatever its constructor expects.
        # Tries (in_ch|in_channels), (num_classes|n_classes), and (channels|widths|base).
        unet_sig = inspect.signature(UNet).parameters
        kwargs = {}
        if "in_ch" in unet_sig:
            kwargs["in_ch"] = cfg.model.in_channels
        elif "in_channels" in unet_sig:
            kwargs["in_channels"] = cfg.model.in_channels

        if "num_classes" in unet_sig:
            kwargs["num_classes"] = cfg.model.num_classes
        elif "n_classes" in unet_sig:
            kwargs["n_classes"] = cfg.model.num_classes

        if "channels" in unet_sig:
            kwargs["channels"] = tuple(cfg.model.seg_channels)
        elif "widths" in unet_sig:
            kwargs["widths"] = tuple(cfg.model.seg_channels)
        elif "base" in unet_sig and len(cfg.model.seg_channels) > 0:
            kwargs["base"] = int(cfg.model.seg_channels[0])

        net = UNet(**kwargs).to(device)
        _set_softmax_prior_bias(net, [0.55, 0.45])
        miou = make_miou(cfg.model.num_classes)
    else:
        net = YoloTiny(
            in_ch=cfg.model.in_channels,
            grid_size=cfg.model.det.grid_size,
            num_classes=cfg.model.det.num_classes,
        ).to(device)
        miou = None

    opt = make_optimizer(net.parameters(), cfg)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=2, min_lr=1e-6
    )

    use_swa = bool(getattr(cfg.train, "swa", False))
    if use_swa:
        swa_model = AveragedModel(net)
        # start SWA at 75% of training by default; override via cfg.train.swa_start
        swa_start_epoch = int(cfg.train.epochs * float(getattr(cfg.train, "swa_start", 0.75)))
        swa_scheduler = SWALR(opt, swa_lr=float(getattr(cfg.train, "swa_lr", 1e-4)))
    # patience, bad = 5, 0

    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.train.amp and device.type == "cuda"))

    best_val = float("inf")
    best_miou = -1.0

    with mlflow.start_run():
        mlflow.log_params(
            {
                "task": cfg.task,
                "domain": cfg.domain.name,
                "epochs": cfg.train.epochs,
                "batch_size": cfg.train.batch_size,
                "lr": cfg.train.lr,
                "image_size": cfg.train.image_size,
                "encoder": cfg.model.encoder,
                "freeze_encoder": cfg.model.freeze_encoder,
            }
        )
        ckpt_dir = Path("checkpoints")
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        patience = int(getattr(cfg.train, "early_stop_patience", 1000000))  # off unless set
        no_improve = 0

        for epoch in range(cfg.train.epochs):
            warm = int(getattr(cfg.train, "prior_warmup_epochs", 0))
            bg0 = float(getattr(cfg.train, "prior_warmup_bg_start", 0.65))  # was 0.60
            fg0 = 1.0 - bg0
            if warm > 0 and epoch < warm:
                # linear schedule from (bg0,fg0) -> (0.5,0.5)
                t = 1.0 - float(epoch + 1) / float(warm)
                bg = bg0 * t + 0.50 * (1.0 - t)
                fg = fg0 * t + 0.50 * (1.0 - t)
                _set_softmax_prior_bias(net, [bg, fg])
            net.train()
            train_loss = 0.0
            for batch in train_dl:
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(cfg.train.amp and device.type == "cuda")):
                    if cfg.task == "seg":
                        imgs, masks = batch
                        if isinstance(imgs, np.ndarray):
                            imgs = torch.from_numpy(imgs)
                        if isinstance(masks, np.ndarray):
                            masks = torch.from_numpy(masks)
                        imgs = imgs.to(device).float()
                        masks = masks.to(device).long()

                        logits = net(imgs)  # <-- use net

                        # Ensure spatial dims match masks before loss
                        if logits.shape[-2:] != masks.shape[-2:]:
                            logits = F.interpolate(
                                logits, size=masks.shape[-2:], mode="bilinear", align_corners=False
                            )

                        base_w = float(cfg.domain.get("fg_weight", 1.0))
                        fg_w = base_w
                        if bool(getattr(cfg.train, "dynamic_fg_weight", False)):
                            fg_frac = float((masks > 0).float().mean().item())
                            if fg_frac > 0:
                                # inverse-frequency style, but bounded
                                fg_w = max(base_w, min(20.0, (1.0 - fg_frac) / (fg_frac + 1e-6)))

                        base_loss = seg_losses(
                            logits,
                            masks,
                            kind=str(cfg.domain.get("loss", "ce")),  # e.g. "dice_wce"
                            fg_weight=fg_w,
                        )

                        extra_loss = 0.0

                        # match predicted FG coverage to mask's FG coverage
                        lambda_area = float(cfg.domain.get("lambda_area", 0.0))
                        if lambda_area > 0:
                            extra_loss += lambda_area * area_ratio_loss(logits, masks)

                        # encourage higher entropy (less extreme 0/1 early on)
                        lambda_ent = float(getattr(cfg.train, "lambda_entropy", 0.0))
                        if lambda_ent > 0:
                            extra_loss += lambda_ent * entropy_reg_loss(logits)

                        loss = base_loss + extra_loss

                    else:
                        imgs, bboxes, labels = batch
                        imgs = torch.from_numpy(imgs).to(device)
                        targets = []
                        S = cfg.model.det.grid_size
                        for bs, ls in zip(bboxes, labels, strict=False):
                            t = to_cell_targets(bs.tolist(), ls.tolist(), S)
                            targets.append(t)
                        pred = net(imgs)  # <-- use net
                        loss, _ = yolo_loss(pred, targets, cfg.model.det.num_classes)

                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                train_loss += float(loss.detach().cpu())
            train_loss /= max(1, len(train_dl))

            # -----------------------
            # Validation
            # -----------------------

            val_loss = 0.0
            val_miou = None
            val_fg_ratio_sum = 0.0
            pred_fg_ratio_sum = 0.0
            val_batches = 0
            net.eval()
            with torch.no_grad():
                for batch in val_dl:
                    if cfg.task == "seg":
                        imgs, masks = batch
                        if isinstance(imgs, np.ndarray):
                            imgs = torch.from_numpy(imgs)
                        if isinstance(masks, np.ndarray):
                            masks = torch.from_numpy(masks)
                        imgs = imgs.to(device).float()
                        masks = masks.to(device).long()

                        logits = net(imgs)  # <-- use net

                        # Match logits spatial size to masks before loss/metrics
                        if logits.shape[-2:] != masks.shape[-2:]:
                            logits = F.interpolate(
                                logits, size=masks.shape[-2:], mode="bilinear", align_corners=False
                            )

                        fg_w = float(cfg.domain.get("fg_weight", 1.0))
                        if bool(getattr(cfg.train, "dynamic_fg_weight", False)):
                            fg_frac = float((masks > 0).float().mean().item())
                            if fg_frac > 0:
                                # inverse-frequency style cap to keep it sane
                                fg_w = max(1.0, min(10.0, (1.0 - fg_frac) / (fg_frac + 1e-6)))

                        loss = seg_losses(
                            logits,
                            masks,
                            kind=str(cfg.domain.get("loss", "ce")),
                            fg_weight=float(cfg.domain.get("fg_weight", 1.0)),
                        )

                        val_loss += float(loss.detach().cpu())
                        if miou is not None:
                            preds = torch.argmax(logits, dim=1)
                            miou.update(preds, masks)
                            val_fg_ratio_sum += masks.float().mean().item()
                            pred_fg_ratio_sum += preds.float().mean().item()
                            val_batches += 1

                    else:
                        imgs, bboxes, labels = batch
                        imgs = torch.from_numpy(imgs).to(device)
                        S = cfg.model.det.grid_size
                        targets = [
                            to_cell_targets(bb.tolist(), lb.tolist(), S)
                            for bb, lb in zip(bboxes, labels, strict=False)
                        ]
                        pred = net(imgs)  # <-- use net
                        loss, _ = yolo_loss(pred, targets, cfg.model.det.num_classes)
                        val_loss += float(loss.detach().cpu())
                val_loss /= max(1, len(val_dl))

            if miou is not None:
                try:
                    val_miou = float(miou.compute().cpu())
                    try:
                        iou_c, present = miou.compute_per_class()
                        fg_iou = (
                            float(iou_c[1].detach().cpu()) if iou_c.numel() > 1 else float("nan")
                        )
                    except Exception:
                        fg_iou = float("nan")
                finally:
                    miou.reset()

            sched.step(val_loss)

            # Log metrics
            val_fg_ratio = val_fg_ratio_sum / max(1, val_batches)
            pred_fg_ratio = pred_fg_ratio_sum / max(1, val_batches)

            metrics = {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_fg_ratio": val_fg_ratio,
                "val_pred_fg_ratio": pred_fg_ratio,
            }
            if val_miou is not None:
                metrics["val_mIoU"] = val_miou
                metrics["val_fgIoU"] = fg_iou

            mlflow.log_metrics(metrics, step=epoch)
            print({"epoch": epoch + 1, **metrics})

            # Save best checkpoint on val_loss
            if val_loss < best_val - 1e-5:
                best_val = val_loss
                no_improve = 0
                path = ckpt_dir / "best_val.pt"
                torch.save(
                    {
                        "model_state": net.state_dict(),
                        "cfg": OmegaConf.to_container(cfg, resolve=True),
                    },
                    path,
                )
                mlflow.log_artifact(str(path), artifact_path="checkpoints")
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"Early stop at epoch {epoch + 1} (best val_loss={best_val:.4f})")
                    break

            # 2) metric-based checkpoint (primary selector for deployment)
            if val_miou is not None:
                if val_miou > best_miou + 1e-6:
                    best_miou = val_miou
                    miou_path = ckpt_dir / f"best_miou_{best_miou:.4f}.pth"
                    torch.save(
                        {
                            "model_state": net.state_dict(),
                            "cfg": OmegaConf.to_container(cfg, resolve=True),
                            "epoch": epoch,
                        },
                        miou_path,
                    )
                    mlflow.log_artifact(str(miou_path), artifact_path="checkpoints")

            # 3) SWA update (only after swa_start_epoch)
            if use_swa and epoch >= swa_start_epoch:
                swa_model.update_parameters(net)
                swa_scheduler.step()

            if val_miou is not None:
                best_miou = max(best_miou, val_miou)

        if use_swa:
            # refresh BN statistics with the training loader on the averaged weights
            torch.optim.swa_utils.update_bn(train_dl, swa_model, device=device)
            swa_out = ckpt_dir / "swa_final.pth"
            torch.save(
                {
                    "model_state": (
                        swa_model.module.state_dict()
                        if hasattr(swa_model, "module")
                        else swa_model.state_dict()
                    ),
                    "cfg": OmegaConf.to_container(cfg, resolve=True),
                },
                swa_out,
            )
            mlflow.log_artifact(str(swa_out), artifact_path="checkpoints")

        # Model card
        meta = {
            "title": f"{cfg.domain.name}_{cfg.task}",
            "task": cfg.task,
            "domain": cfg.domain.name,
            "encoder": cfg.model.encoder,
            "epochs": cfg.train.epochs,
            "image_size": cfg.train.image_size,
            "records_jsonl": cfg.domain.records_jsonl,
            "num_classes": cfg.domain.num_classes,
            "best_train_loss": round(train_loss, 4),
            "best_val_loss": round(best_val, 4),
            "best_val_miou": round(best_miou, 4) if best_miou >= 0 else "n/a",
        }
        card_path = Path("model_card.md")
        write_model_card(card_path, meta)
        mlflow.log_artifact(str(card_path))
        vis_path = Path("outputs/day4/val_preds.png")
        save_preds_grid(net, val_dl, device, vis_path, max_items=8)
        mlflow.log_artifact(str(vis_path))


if __name__ == "__main__":
    main()
