# Evaluation

## Mask AP

```bash
python tools/test.py \
    --config configs/crowdai/mask2former_r50_q100_320_100e.py \
    --checkpoint work_dirs/crowdai/epoch_100.pth \
    --out-dir outputs/crowdai
```

`--out-dir` sets `outfile_prefix` on every evaluator, so the COCO prediction
JSON is written under that directory. The `CocoMetric` reports mask AP, AP50,
AP75, and the AR statistics; `evaluation/mask_ap.py` returns the 12 standard
COCO statistics including AR1/AR10/AR100.

Dry-run (no data or checkpoint needed):

```bash
python tools/test.py \
    --config configs/crowdai/mask2former_r50_q100_320_100e.py --dry-run
```

## Polygon metrics

`evaluation/polygon_metrics.py` provides the polygon-level measures used in the
paper:

- `polygon_iou(pred, gt)` — vector IoU.
- `polis(pred, gt, spacing=0.25)` — PoLiS in pixels.
- `nratio(pred, gt)` — vertex-count ratio.
- `mta(pred, gt, sampling=2.0)` — maximum tangent-angle difference in degrees.
- `ciou(pred_polys, gt_polys, scores, image_shape, score_thr=0.5)` —
  image-level `(IoU, C-IoU, ps)`.

`evaluation/mask_ap.py` provides `evaluate_mask_ap(gt_json, pred_json)`, which
accepts polygon or RLE predictions and returns the 12 standard COCO mask
statistics.

Phase 1's `tools/test.py` reports mask AP. The polygon metric functions are a
library for polygon-output methods; the Mask2Former baseline emits masks, so
the CLI does not compute them automatically. Phase 2 wires them into the full
PolyVec pipeline.

See [`evaluation.md`](evaluation.md) for definitions and the protocol note.
