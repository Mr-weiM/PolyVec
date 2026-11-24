# PolyVec

Standalone Mask2Former-R50 building-mask baseline, PolyVec loss functions, and
evaluation tools for building polygonization from remote sensing imagery.

This is a **code-only** release. No pretrained weights are distributed. The
ResNet-50 backbone initializes from torchvision ImageNet weights at runtime.
Exact numerical reproduction of the paper is **not** claimed.

## Phase 1 (this release)

- Mask2Former-R50 building-mask baseline for CrowdAI and WHU-Mix.
- Standard Mask2Former losses and PolyVec residual-loss functions.
- COCO mask AP and polygon evaluation tools (IoU, MTA, C-IoU, N-ratio, PoLiS).
- Deterministic split generation for CrowdAI holdout and WHU-Mix validation.
- CPU tests that run without datasets.

## Coming at acceptance

- PolyVec decoder, head, MDL vertex selection, and the full inference pipeline.
- Full training and evaluation entry points for the complete method.
- Exact paper configurations.

## Install

See [`docs/install.md`](docs/install.md) for the pinned environment and the
mmcv/mmdet notes. The short version:

```bash
pip install -e .
pip install openmim
mim install mmcv==2.1.0
pip install mmdet==3.3.0
```

## Quick start

```bash
# Dry-run: build the model and print its parameter count, no data needed.
python tools/train.py \
    --config configs/crowdai/mask2former_r50_q100_320_100e.py --dry-run

# Train (CrowdAI example; set POLYVEC_DATA_ROOT first).
python tools/train.py \
    --config configs/crowdai/mask2former_r50_q100_320_100e.py \
    --work-dir work_dirs/crowdai --amp
```

See [`docs/data.md`](docs/data.md), [`docs/train.md`](docs/train.md), and
[`docs/evaluate.md`](docs/evaluate.md).

## Data and weights

The CrowdAI and WHU-Mix datasets are not redistributed; download them from their
official providers. No model weights are distributed in this repository. See
[`docs/data.md`](docs/data.md) and [`docs/release_roadmap.md`](docs/release_roadmap.md).

## Evaluation protocol

The authors' internal numbers were produced with a custom evaluator in the GCP
fork (`COCOevalBuilding`). This release uses standard pycocotools mask AP plus a
clean-room implementation of the polygon metrics, so values may differ slightly.
See [`docs/evaluation.md`](docs/evaluation.md).

## Citation

See [`CITATION.cff`](CITATION.cff). Replace the placeholder author entry with the
final paper author list before publishing.

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). The front-end
protocol is informed by GCP; no GCP source code or weights are included.
