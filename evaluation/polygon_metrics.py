"""Polygon metrics for building polygonization.

The definitions follow the paper's protocol: IoU and N-ratio are vector
measures; C-IoU is image-level (union mask IoU times the vertex-count score);
MTA is a clean-room implementation of the FFL maximum tangent-angle difference
with uniform arc-length sampling. It does not replicate the GCP evaluator's
precision/stretch filtering, so values can differ slightly from the authors'
internal harness.
"""

from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import Polygon


def polygon_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Vector IoU of two polygons; invalid/degenerate inputs return 0."""
    try:
        pred = np.asarray(pred, dtype=np.float64)
        gt = np.asarray(gt, dtype=np.float64)
        if (
            pred.size == 0
            or gt.size == 0
            or not np.isfinite(pred).all()
            or not np.isfinite(gt).all()
        ):
            return 0.0
        p = Polygon(pred).buffer(0.0)
        g = Polygon(gt).buffer(0.0)
        if p.is_empty or g.is_empty or p.area <= 0 or g.area <= 0:
            return 0.0
        union = p.union(g).area
        if union <= 0:
            return 0.0
        return float(p.intersection(g).area / union)
    except Exception:
        return 0.0


def sample_boundary(
    ring: np.ndarray, spacing: float = 0.25, min_points: int = 20
) -> np.ndarray:
    """Uniform arc-length resample of an open ring (N, 2)."""
    ring = np.asarray(ring, dtype=np.float64)
    if ring.ndim != 2 or ring.shape[0] == 0 or ring.shape[1] != 2:
        return np.empty((0, 2), dtype=np.float64)
    if not np.isfinite(ring).all():
        return np.empty((0, 2), dtype=np.float64)
    if ring.shape[0] < 3:
        return ring
    closed = np.concatenate([ring, ring[:1]], axis=0)
    seg = np.diff(closed, axis=0)
    lens = np.linalg.norm(seg, axis=1)
    total = lens.sum()
    if total <= 1e-8:
        return ring
    n = max(int(round(total / spacing)), min_points)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    t = np.linspace(0, total, n, endpoint=False)
    idx = np.searchsorted(cum, t, side="right") - 1
    idx = np.clip(idx, 0, len(lens) - 1)
    local = ((t - cum[idx]) / np.maximum(lens[idx], 1e-9))[:, None]
    return closed[:-1][idx] + local * seg[idx]


def polis(pred: np.ndarray, gt: np.ndarray, spacing: float = 0.25) -> float:
    """PoLiS distance in pixels; lower is better."""
    sp = sample_boundary(pred, spacing)
    sq = sample_boundary(gt, spacing)
    if sp.size == 0 or sq.size == 0:
        return 0.0
    d = np.linalg.norm(sp[:, None, :] - sq[None, :, :], axis=-1)
    p2q = np.mean(d.min(axis=1) ** 2)
    q2p = np.mean(d.min(axis=0) ** 2)
    return float(np.sqrt(0.5 * (p2q + q2p)))


def nratio(pred: np.ndarray, gt: np.ndarray) -> float:
    """Vertex-count ratio |pred| / |gt|."""
    if len(gt) == 0:
        return 0.0
    return float(len(pred) / len(gt))


def _tangent_angles(pts: np.ndarray) -> np.ndarray:
    prev = np.roll(pts, 1, axis=0)
    nxt = np.roll(pts, -1, axis=0)
    d = nxt - prev
    return np.degrees(np.arctan2(d[:, 1], d[:, 0]))


def mta(pred: np.ndarray, gt: np.ndarray, sampling: float = 2.0) -> float:
    """Maximum absolute tangent-angle difference in degrees; lower is better."""
    p = sample_boundary(pred, sampling)
    g = sample_boundary(gt, sampling)
    if p.shape[0] < 2 or g.shape[0] < 2:
        return 0.0
    pa = _tangent_angles(p)
    ga = _tangent_angles(g)
    d = np.linalg.norm(p[:, None, :] - g[None, :, :], axis=-1)
    idx = d.argmin(axis=1)
    diff = ((pa - ga[idx] + 180.0) % 360.0) - 180.0
    return float(np.abs(diff).max())


def _rasterize(polys: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for poly in polys:
        pts = np.asarray(poly, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
            continue
        if not np.isfinite(pts).all():
            continue
        if len(np.unique(pts, axis=0)) < 3:
            continue
        pts = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts.reshape(-1, 1, 2)], 1)
    return mask.astype(bool)


def ciou(
    pred_polys: list[np.ndarray],
    gt_polys: list[np.ndarray],
    scores: list[float],
    image_shape: tuple[int, int],
    score_thr: float = 0.5,
) -> tuple[float, float, float]:
    """Image-level (IoU, C-IoU, ps) for one image."""
    kept = [p for p, s in zip(pred_polys, scores) if s > score_thr]
    pred_mask = _rasterize(kept, image_shape)
    gt_mask = _rasterize(gt_polys, image_shape)
    union = np.logical_or(pred_mask, gt_mask).sum()
    if union == 0:
        iou = 1.0
    else:
        iou = float(np.logical_and(pred_mask, gt_mask).sum() / union)
    n_pred = sum(len(p) for p in kept)
    n_gt = sum(len(g) for g in gt_polys)
    ps = 1.0 - abs(n_pred - n_gt) / (n_pred + n_gt + 1e-9)
    return iou, iou * ps, ps
