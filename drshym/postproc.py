from __future__ import annotations

import numpy as np


def _largest_cc(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest 8-connected component in a binary mask (0/1)."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    labels = np.zeros((h, w), dtype=np.int32)
    label = 0
    best_label, best_size = 0, 0
    # 8-neighborhood
    nbrs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for i in range(h):
        for j in range(w):
            if mask[i, j] and not visited[i, j]:
                label += 1
                stack = [(i, j)]
                visited[i, j] = True
                size = 0
                while stack:
                    x, y = stack.pop()
                    labels[x, y] = label
                    size += 1
                    for dx, dy in nbrs:
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < h and 0 <= ny < w and mask[nx, ny] and not visited[nx, ny]:
                            visited[nx, ny] = True
                            stack.append((nx, ny))
                if size > best_size:
                    best_size, best_label = size, label
    if best_size == 0:
        return mask
    return (labels == best_label).astype(np.uint8)


def _erode(mask: np.ndarray, k: int = 3, iters: int = 1) -> np.ndarray:
    """Binary erosion using PyTorch pooling (no extra deps)."""
    if k < 1 or k % 2 == 0:
        raise ValueError("erode_k must be an odd integer >= 1")
    import torch
    import torch.nn.functional as F

    x = torch.from_numpy(mask.astype(np.float32))[None, None]  # 1x1xHxW
    for _ in range(iters):
        # Erode = min-pool; use 1 - maxpool on inverted
        x = 1.0 - F.max_pool2d(1.0 - x, kernel_size=k, stride=1, padding=k // 2)
    out = (x[0, 0].numpy() > 0.5).astype(np.uint8)
    return out


def apply_post(
    mask: np.ndarray,
    method: str = "none",
    erode_k: int = 3,
    erode_iter: int = 1,
) -> np.ndarray:
    """
    method: 'none' | 'lcc' | 'erode' | 'lcc_erode'
    mask must be 0/1 uint8.
    """
    method = (method or "none").lower()
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)

    if method == "none":
        return mask
    if method == "lcc":
        return _largest_cc(mask)
    if method == "erode":
        return _erode(mask, k=erode_k, iters=erode_iter)
    if method in ("lcc_erode", "lcc+erode"):
        return _erode(_largest_cc(mask), k=erode_k, iters=erode_iter)

    raise ValueError(f"Unknown post method: {method}")
