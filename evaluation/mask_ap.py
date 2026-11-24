"""COCO mask AP evaluator."""

from __future__ import annotations

import contextlib
import io
import json

from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

_STAT_KEYS = {
    "AP": 0,
    "AP50": 1,
    "AP75": 2,
    "APs": 3,
    "APm": 4,
    "APl": 5,
    "AR1": 6,
    "AR10": 7,
    "AR100": 8,
    "ARs": 9,
    "ARm": 10,
    "ARl": 11,
}


def _polygons_to_rle(predictions: list[dict], coco: COCO) -> list[dict]:
    """Convert polygon predictions to RLE, which COCOeval expects for segm."""
    images = {img["id"]: img for img in coco.dataset["images"]}
    converted = []
    for pred in predictions:
        pred = dict(pred)
        seg = pred.get("segmentation")
        if isinstance(seg, list):
            img = images[pred["image_id"]]
            rles = mask_utils.frPyObjects(seg, img["height"], img["width"])
            pred["segmentation"] = mask_utils.merge(rles)
        converted.append(pred)
    return converted


def evaluate_mask_ap(gt_json: str, pred_json: str) -> dict[str, float]:
    """Evaluate COCO mask AP for a prediction JSON.

    ``pred_json`` is a COCO results list with ``image_id``, ``category_id``,
    ``segmentation`` (polygon or RLE), and ``score``. An empty prediction list
    returns zeros.
    """
    with open(pred_json) as f:
        predictions = json.load(f)
    if not predictions:
        return {key: 0.0 for key in _STAT_KEYS}

    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(gt_json)
        predictions = _polygons_to_rle(predictions, coco)
        coco_dt = coco.loadRes(predictions)
        evaluator = COCOeval(coco, coco_dt, "segm")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

    return {
        key: float(evaluator.stats[index])
        for key, index in _STAT_KEYS.items()
    }
