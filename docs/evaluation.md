# Evaluation protocol

## Detection metrics

`evaluation/mask_ap.py` runs standard pycocotools `COCOeval` with `segm` masks.
It reports the standard COCO statistics: AP, AP50, AP75, APs, APm, APl, AR1,
AR10, AR100, ARs, ARm, and ARl. Predictions are matched at IoU thresholds
0.50:0.05:0.95; AR1/AR10/AR100 are average recall at maxDets 1/10/100.

## Geometry metrics

- **IoU** — vector intersection-over-union of the predicted and ground-truth
  polygons.
- **MTA** — maximum absolute tangent-angle difference along the contour,
  sampled every 2.0 px; lower is better.
- **C-IoU** — image-level: union-mask IoU over predictions with score > 0.5,
  multiplied by `ps = 1 - |N - N_GT| / (N + N_GT)`, where `N` and `N_GT` are
  the total predicted and ground-truth vertex counts in the image.
- **N-ratio** — vertex-count ratio `|pred| / |gt|`; closer to 1 is better.
- **PoLiS** — boundary-point mean positional error, sampled every 0.25 px;
  lower is better.

## Protocol difference from the authors' internal harness

The authors' paper numbers were produced with a custom evaluator in the GCP fork
(`COCOevalBuilding`). This release uses standard pycocotools mask AP plus a
clean-room implementation of the polygon metrics. In particular, the MTA
implementation does not replicate the GCP evaluator's precision/stretch
filtering. Values may therefore differ slightly from the paper's tables; exact
numerical matching is not claimed. Report the protocol alongside the numbers
when comparing against the paper.
