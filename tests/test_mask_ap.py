import json
import pytest
from evaluation.mask_ap import evaluate_mask_ap


def _write(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(json.dumps(obj))
    return str(p)


def _gt():
    return {
        "images": [{"id": 1, "file_name": "a.png", "height": 100, "width": 100}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                         "iscrowd": 0, "area": 100.0,
                         "segmentation": [[10, 10, 20, 10, 20, 20, 10, 20]],
                         "bbox": [10, 10, 10, 10]}],
        "categories": [{"id": 1, "name": "building"}],
    }


def _five_gt_and_pred(box=30):
    annotations = []
    predictions = []
    for i in range(5):
        x = 10 + i * box
        annotations.append({
            "id": i + 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
            "area": 100.0,
            "segmentation": [[x, 10, x + 10, 10, x + 10, 20, x, 20]],
            "bbox": [x, 10, 10, 10],
        })
        predictions.append({
            "image_id": 1, "category_id": 1, "score": 1.0 - i * 0.1,
            "segmentation": [[x, 10, x + 10, 10, x + 10, 20, x, 20]],
        })
    gt = {
        "images": [{"id": 1, "file_name": "a.png", "height": 60, "width": 180}],
        "annotations": annotations,
        "categories": [{"id": 1, "name": "building"}],
    }
    return gt, predictions


def test_perfect_prediction_has_ap_one(tmp_path):
    gt = _write(tmp_path, "gt.json", _gt())
    pred = _write(tmp_path, "pred.json", [{
        "image_id": 1, "category_id": 1, "score": 1.0,
        "segmentation": [[10, 10, 20, 10, 20, 20, 10, 20]],
    }])
    out = evaluate_mask_ap(gt, pred)
    assert out["AP"] == pytest.approx(1.0)
    assert out["AP50"] == pytest.approx(1.0)
    assert out["AR100"] == pytest.approx(1.0)


def test_ar_keys_follow_standard_coco_indices(tmp_path):
    gt_obj, preds = _five_gt_and_pred()
    gt = _write(tmp_path, "gt.json", gt_obj)
    pred = _write(tmp_path, "pred.json", preds)
    out = evaluate_mask_ap(gt, pred)
    # maxDets=1 can match one of five objects; maxDets=10/100 can match all.
    assert out["AR1"] == pytest.approx(0.2)
    assert out["AR10"] == pytest.approx(1.0)
    assert out["AR100"] == pytest.approx(1.0)


def test_empty_prediction_has_ap_zero(tmp_path):
    gt = _write(tmp_path, "gt.json", _gt())
    pred = _write(tmp_path, "pred.json", [])
    out = evaluate_mask_ap(gt, pred)
    assert out["AP"] == 0.0
