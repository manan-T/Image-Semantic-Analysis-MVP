from __future__ import annotations

import random
from pathlib import Path

import hydra
import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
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
from drshym.utils.metrics import make_miou, seg_losses
from drshym.utils.modelcard import write_model_card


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

    if cfg.task == "seg":
        tf = make_seg_transform(cfg.train.image_size, cfg.augment.hflip_p)
        ik = cfg.domain.get("seg_image_key", "image_path")
        mk = cfg.domain.get("seg_mask_key", "mask_path")  # can be None
        imwin = cfg.domain.get("image_window", None)  # e.g., "lung"
        synth = bool(cfg.domain.get("generate_synthetic_mask", False))

        full_ds = JsonlSegDataset(
            cfg.domain.records_jsonl,
            tf,
            subset=None,
            image_key=ik,
            mask_key=mk,
            image_window=imwin,
            generate_synthetic_mask=synth,
        )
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
        collate_fn = det_collate

    else:
        raise ValueError("task must be 'seg' or 'det'")

    N = len(full_ds)
    idx = list(range(N))
    if not cfg.train.overfit_small:
        random.Random(cfg.seed).shuffle(idx)

    def split_counts():
        # overfit_small: take the first K for train, next M for val (deterministic)
        if cfg.train.overfit_small:
            n_train = min(int(cfg.train.train_subset), N)
            return n_train, n_train
        # explicit counts take precedence
        if cfg.train.train_count is not None and cfg.train.val_count is not None:
            return min(int(cfg.train.train_count), N), min(int(cfg.train.val_count), N)
        # ratio fallback
        vr = float(cfg.train.val_ratio)
        n_val = max(1, int(round(vr * N)))
        n_train = max(1, N - n_val)
        return n_train, n_val

    n_train, n_val = split_counts()
    train_idx = idx[:n_train]
    val_idx = train_idx if cfg.train.overfit_small else idx[n_train : n_train + n_val]

    train_ds = Subset(full_ds, train_idx)
    val_ds = Subset(full_ds, val_idx)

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

    print(f"[Split] total={N} -> train={len(train_ds)} val={len(val_ds)} (seed={cfg.seed})")

    # -----------------------
    # Model
    # -----------------------

    if cfg.task == "seg":
        net = UNet(
            in_ch=cfg.model.in_channels,
            n_classes=cfg.model.num_classes,
            channels=tuple(cfg.model.seg_channels),
        ).to(device)
        miou = make_miou(cfg.model.num_classes)
    else:
        net = YoloTiny(
            in_ch=cfg.model.in_channels,
            grid_size=cfg.model.det.grid_size,
            num_classes=cfg.model.det.num_classes,
        ).to(device)
        miou = None

    opt = make_optimizer(net.parameters(), cfg)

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

        for epoch in range(cfg.train.epochs):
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

                        loss = seg_losses(logits, masks, kind=str(cfg.domain.get("loss", "ce")))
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

                        loss = seg_losses(logits, masks, kind=str(cfg.domain.get("loss", "ce")))
                        val_loss += float(loss.detach().cpu())
                        if miou is not None:
                            preds = torch.argmax(logits, dim=1)
                            miou.update(preds, masks)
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
                finally:
                    miou.reset()

            # Log metrics
            metrics = {"train_loss": train_loss, "val_loss": val_loss}
            if val_miou is not None:
                metrics["val_mIoU"] = val_miou
            mlflow.log_metrics(metrics, step=epoch)
            print({"epoch": epoch + 1, **metrics})

            # Save best checkpoint on val_loss
            if val_loss < best_val:
                best_val = val_loss
                path = ckpt_dir / "best.pt"
                torch.save(
                    {
                        "model_state": net.state_dict(),
                        "cfg": OmegaConf.to_container(cfg, resolve=True),
                    },
                    path,
                )
                mlflow.log_artifact(str(path), artifact_path="checkpoints")
            if val_miou is not None:
                best_miou = max(best_miou, val_miou)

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


if __name__ == "__main__":
    main()
