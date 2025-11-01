from __future__ import annotations

import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from drshym.data.datasets import JsonlSegDataset, make_seg_transform


@torch.no_grad()
def mean_entropy_map(logits: torch.Tensor):
    # logits: (B,C,H,W)
    p = torch.softmax(logits, dim=1).clamp_min(1e-8)
    ent = -(p * torch.log(p)).sum(dim=1)  # (B,H,W)
    return ent.mean(dim=(1, 2))  # (B,)


def queue_from_model(
    model,
    records_jsonl: str,
    img_key="provenance.path",
    batch=2,
    image_size=256,
    k_frac=0.05,
    device="cuda",
):
    ds = JsonlSegDataset(
        records_jsonl,
        make_seg_transform(image_size),
        subset=None,
        image_key=img_key,
        mask_key=None,
        generate_synthetic_mask=False,
        auto_guess_keys=True,
    )
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=2)
    model.eval().to(device)
    scores = []
    idx0 = 0
    for x, _ in dl:
        x = torch.from_numpy(x).to(device) if isinstance(x, np.ndarray) else x.to(device)
        logits = model(x)
        if logits.shape[-2:] != x.shape[-2:]:
            logits = torch.nn.functional.interpolate(
                logits, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
        s = mean_entropy_map(logits).detach().cpu().numpy().tolist()
        for i, score in enumerate(s):
            scores.append((idx0 + i, float(score)))
        idx0 += len(s)

    # pick top k%
    k = max(1, int(len(scores) * k_frac))
    top = sorted(scores, key=lambda t: t[1], reverse=True)[:k]

    # collect records
    items = []
    with open(records_jsonl) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    for i, score in top:
        rec = rows[i]
        rec["_uncertainty"] = score
        items.append(rec)
    return items
