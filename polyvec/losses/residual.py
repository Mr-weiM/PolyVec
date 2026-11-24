"""PolyVec residual loss functions."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from polyvec.geometry import chamfer_dist
from polyvec.tokenizer import resample_ring

DEFAULT_WEIGHTS = {"delta_res": 1.0, "vertex": 1.0, "chamfer": 0.1}


def residual_smooth_l1(
    delta: torch.Tensor, target_delta: torch.Tensor
) -> torch.Tensor:
    """Mean SmoothL1 over all contour-point residuals."""
    return F.smooth_l1_loss(delta, target_delta, reduction="mean")


def vertex_boundary_loss(
    pred_verts: torch.Tensor,
    gt_verts: torch.Tensor,
    num_verts: torch.Tensor,
    width: float | None = None,
    num_samples: int = 200,
) -> torch.Tensor:
    """Mean distance from the predicted ring to the GT boundary.

    ``pred_verts`` is supplied by the caller, so the PolyVec decoder stays out
    of this module. Instances with no vertices or non-finite coordinates are
    skipped.
    """
    total = pred_verts.new_zeros(())
    count = 0
    for b in range(pred_verts.shape[0]):
        n = int(num_verts[b])
        if n == 0:
            continue
        pred = pred_verts[b]
        gt = gt_verts[b, :n]
        if not torch.isfinite(pred).all() or not torch.isfinite(gt).all():
            continue
        closed = torch.cat([gt, gt[:1]], dim=0)
        dense = resample_ring(closed, num_samples)
        d = torch.cdist(pred, dense).min(dim=-1).values
        total = total + d.sum()
        count += d.numel()
    if count == 0:
        return pred_verts.new_zeros(())
    loss = total / count
    if width is not None:
        loss = loss / width
    return loss


def chamfer_loss(
    pred_verts: torch.Tensor,
    gt_verts: torch.Tensor,
    num_verts: torch.Tensor,
    width: float | None = None,
) -> torch.Tensor:
    """Mean symmetric Chamfer distance over non-empty instances."""
    total = pred_verts.new_zeros(())
    count = 0
    for b in range(pred_verts.shape[0]):
        n = int(num_verts[b])
        if n == 0:
            continue
        pred = pred_verts[b]
        gt = gt_verts[b, :n]
        if pred.numel() == 0:
            continue
        if not torch.isfinite(pred).all() or not torch.isfinite(gt).all():
            continue
        total = total + chamfer_dist(pred, gt)
        count += 1
    if count == 0:
        return pred_verts.new_zeros(())
    loss = total / count
    if width is not None:
        loss = loss / width
    return loss


def polyvec_loss(
    delta: torch.Tensor,
    target_delta: torch.Tensor,
    pred_verts: torch.Tensor,
    gt_verts: torch.Tensor,
    num_verts: torch.Tensor,
    width: float | None = None,
    weights: dict[str, float] | None = None,
    use_chamfer: bool = False,
) -> dict[str, torch.Tensor]:
    """Combined PolyVec loss terms with the delivered weights."""
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)
    losses: dict[str, torch.Tensor] = {}
    losses["delta_res"] = residual_smooth_l1(delta, target_delta)
    losses["vertex"] = vertex_boundary_loss(
        pred_verts, gt_verts, num_verts, width=width
    )
    if use_chamfer:
        losses["chamfer"] = chamfer_loss(
            pred_verts, gt_verts, num_verts, width=width
        )
    else:
        losses["chamfer"] = pred_verts.new_zeros(())
    total = w["delta_res"] * losses["delta_res"]
    total = total + w["vertex"] * losses["vertex"]
    if use_chamfer:
        total = total + w["chamfer"] * losses["chamfer"]
    losses["total"] = total
    return losses
