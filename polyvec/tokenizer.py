"""Ring resampling helpers used by the PolyVec losses."""

from __future__ import annotations

import torch

EPS = 1e-8


def resample_ring(closed_ring: torch.Tensor, n: int) -> torch.Tensor:
    """Arc-length resample a closed ring to exactly n points (open, no closure).

    closed_ring: (N, 2) with first == last. Returns (n, 2), same dtype/device.
    """
    pts = closed_ring[:-1]
    seg = closed_ring[1:] - closed_ring[:-1]  # (N-1, 2)
    lens = seg.norm(dim=-1)  # (N-1,)
    total = lens.sum()
    if total <= 1e-8:
        return closed_ring[:1].repeat(n, 1)
    dtype, device = pts.dtype, pts.device
    cum = torch.cat(
        [torch.zeros(1, dtype=dtype, device=device), torch.cumsum(lens, 0)]
    )
    t = torch.arange(n, dtype=dtype, device=device) * (total / n)  # [0, total)
    seg_idx = (torch.searchsorted(cum, t, right=True) - 1).clamp(
        max=lens.shape[0] - 1
    )
    local = ((t - cum[seg_idx]) / lens[seg_idx].clamp(min=EPS)).unsqueeze(-1)
    return pts[seg_idx] + local * seg[seg_idx]
