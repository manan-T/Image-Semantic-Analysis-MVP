from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlflow
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from ..data.records import load_records, split_records
from ..data.seg_dataset import JsonlSegDataset
from ..metrics.seg_metrics import dice_score, miou, sensitivity
from ..models.unet import UNet


def seed_all(s=1337):
    import random

    import numpy as np

    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def loss_fn(logits, y):
    # Dice + CE (stable for class imbalance)
    ce = nn.CrossEntropyLoss()
    ce_loss = ce(logits, y)
    # dice
    probs = torch.softmax(logits, dim=1)
    y_one = torch.nn.functional.one_hot(y, num_classes=probs.size(1)).permute(0, 3, 1, 2).float()
    inter = (probs * y_one).sum(dim=(0, 2, 3))
    union = probs.sum(dim=(0, 2, 3)) + y_one.sum(dim=(0, 2, 3))
    dice = (2 * inter + 1e-6) / (union + 1e-6)
    dice_loss = 1 - dice.mean()
    return 0.5 * ce_loss + 0.5 * dice_loss


@torch.no_grad()
def evaluate(model, loader, device, num_classes=2):
    model.eval()
    m_dice = m_miou = m_sens = 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        m_dice += dice_score(logits, y, num_classes=num_classes)
        m_miou += miou(logits, y, num_classes=num_classes)
        m_sens += sensitivity(logits, y, num_classes=num_classes, positive_class=1)
        n += 1
    return m_dice / n, m_miou / n, m_sens / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records_jsonl", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--policy", type=str, default="heavy", choices=["light", "heavy"])
    ap.add_argument("--num_classes", type=int, default=2)
    ap.add_argument("--outdir", type=Path, default=Path("outputs/day3"))
    args = ap.parse_args()

    seed_all()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.outdir.mkdir(parents=True, exist_ok=True)

    # data
    recs = load_records(args.records_jsonl)
    train_r, val_r, test_r = split_records(recs)
    ds_tr = JsonlSegDataset(train_r, "train", size=args.size, policy=args.policy)
    ds_va = JsonlSegDataset(val_r, "val", size=args.size, policy=args.policy)
    dl_tr = DataLoader(
        ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True
    )
    dl_va = DataLoader(
        ds_va, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True
    )

    # model/opt
    model = UNet(in_ch=3, num_classes=args.num_classes, base=32).to(device)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=(device == "cuda"))
    sched = CosineAnnealingLR(opt, T_max=args.epochs)

    best_miou, best_path = -1.0, None
    patience, bad = 5, 0

    with mlflow.start_run():
        mlflow.log_params(
            {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "size": args.size,
                "policy": args.policy,
            }
        )

        for ep in range(1, args.epochs + 1):
            model.train()
            t0 = time.time()
            total_loss = 0.0
            for x, y in dl_tr:
                x, y = x.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                with autocast(enabled=(device == "cuda")):
                    logits = model(x)
                    loss = loss_fn(logits, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total_loss += loss.item()

            sched.step()
            tr_loss = total_loss / max(1, len(dl_tr))
            d, m, s = evaluate(model, dl_va, device, num_classes=args.num_classes)

            mlflow.log_metrics(
                {
                    "train_loss": tr_loss,
                    "val_dice": d,
                    "val_mIoU": m,
                    "val_sensitivity": s,
                    "lr": sched.get_last_lr()[0],
                },
                step=ep,
            )

            # Early stopping on mIoU
            if m > best_miou:
                best_miou = m
                bad = 0
                best_path = args.outdir / f"best_ep{ep}_miou{best_miou:.4f}.pt"
                torch.save({"state_dict": model.state_dict(), "miou": best_miou}, best_path)
                mlflow.log_artifact(str(best_path))
            else:
                bad += 1

            print(
                f"[Epoch {ep:03d}] loss={tr_loss:.4f} | val Dice={d:.4f} mIoU={m:.4f} Sens={s:.4f} | bad={bad} | {time.time()-t0:.1f}s"
            )

            if bad >= patience:
                print(f"Early stop at epoch {ep} (best mIoU={best_miou:.4f})")
                break

        # Log final best
        if best_path is not None:
            mlflow.log_param("best_checkpoint", best_path.name)
            mlflow.log_metric("best_val_mIoU", best_miou)


if __name__ == "__main__":
    main()
