"""Dense residual targets for PolyVec training."""

from __future__ import annotations

import torch


def dense_residual_targets(
    verts_gt: torch.Tensor,
    num_verts: torch.Tensor,
    contour: torch.Tensor,
    max_res_px: float = 16.0,
) -> torch.Tensor:
    """Dense residual-walk targets.

    For each contour point, the target is the normalized residual
    ``(GT vertex - contour point) / max_res_px`` of the GT vertex that maps to
    it; contour points without a GT vertex get residual 0.

    verts_gt: (B, T+1, 2) px (padded); num_verts: (B,) long; contour:
    (B, Nc, 2) px. Returns (B, Nc, 2) normalized residuals.
    """
    B, Nc, _ = contour.shape
    res = torch.zeros(B, Nc, 2, device=contour.device, dtype=contour.dtype)
    if Nc == 0:
        return res
    for b in range(B):
        n = int(num_verts[b])
        v = verts_gt[b, :n]
        d = torch.cdist(v, contour[b])  # (n, Nc)
        j = d.argmin(-1)
        res[b] = res[b].scatter(
            0, j[:, None].expand(n, 2),
            (v - contour[b][j]) / max_res_px)
    return torch.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
