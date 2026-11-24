"""Pure COCO annotation parsing for CrowdAI (no mmdet dependency).

Reimplements the CrowdAI annotation protocol from GCP's ``crowd_ai.py``
(Apache-2.0). The bbox covers every polygon part (GCP used the first part and
called ``pdb.set_trace()``); malformed, RLE, non-finite, and out-of-image
annotations are skipped.
"""

from __future__ import annotations

import numpy as np


def parse_crowdai_instances(
    img_info: dict, ann_info: list[dict], cat_ids: list[int] | None = None
) -> list[dict]:
    """Parse CrowdAI annotations into mmdet instance dicts.

    A single annotation may contain several polygon parts; the bbox covers the
    union of all parts with a 5% margin, clipped to the image. Degenerate
    polygons (w or h < 1 px) are skipped. RLE segmentations are skipped because
    the baseline uses polygon annotations.
    """
    instances: list[dict] = []
    width = float(img_info["width"])
    height = float(img_info["height"])
    for ann in ann_info:
        if ann.get("ignore", False):
            continue
        if cat_ids is not None and ann.get("category_id") not in cat_ids:
            continue
        seg = ann.get("segmentation", None)
        if not seg or isinstance(seg, dict):
            continue
        xs: list[float] = []
        ys: list[float] = []
        try:
            for poly in seg:
                if isinstance(poly, dict):
                    raise ValueError("RLE part inside a polygon list")
                pts = np.asarray(poly, dtype=np.float64)
                if pts.ndim != 1 or pts.size < 6 or pts.size % 2 != 0:
                    raise ValueError("malformed polygon")
                pts = pts.reshape(-1, 2)
                if not np.isfinite(pts).all():
                    raise ValueError("non-finite polygon")
                xs.extend(pts[:, 0].tolist())
                ys.extend(pts[:, 1].tolist())
        except (TypeError, ValueError):
            continue
        if not xs:
            continue
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        if not np.isfinite([x1, x2, y1, y2]).all():
            continue
        inter_w = max(0.0, min(x2, width) - max(x1, 0.0))
        inter_h = max(0.0, min(y2, height) - max(y1, 0.0))
        if inter_w * inter_h == 0:
            continue
        w, h = x2 - x1, y2 - y1
        area = float(ann.get("area", w * h))
        if area <= 0 or w < 1 or h < 1:
            continue
        margin = 0.05
        bbox = [
            max(x1 - w * margin, 0.0),
            max(y1 - h * margin, 0.0),
            min(x2 + w * margin, width),
            min(y2 + h * margin, height),
        ]
        instances.append(
            {
                "bbox": bbox,
                "bbox_label": 0,
                "ignore_flag": 1 if ann.get("iscrowd", False) else 0,
                "mask": seg,
            }
        )
    return instances
