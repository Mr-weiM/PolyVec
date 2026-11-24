"""Geometry helpers used by the PolyVec losses."""

from __future__ import annotations

import torch


def chamfer_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Symmetric chamfer distance. a: (N,2), b: (M,2) -> scalar."""
    d = torch.cdist(a, b)  # (N, M)
    return d.min(1).values.mean() + d.min(0).values.mean()
