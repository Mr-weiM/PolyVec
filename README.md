# PolyVec

Standalone Mask2Former-R50 building-mask baseline, PolyVec loss functions, and
evaluation tools for building polygonization from remote sensing imagery.

This is a code-only release. No pretrained weights are included. Exact
numerical reproduction of the paper is not claimed.

## Phase 1 (this release)

- Mask2Former-R50 building-mask baseline for CrowdAI and WHU-Mix.
- Standard Mask2Former losses and PolyVec residual-loss functions.
- COCO mask AP and polygon evaluation tools.
- Deterministic split generation.
- CPU tests that run without datasets.

## Coming at acceptance

- PolyVec decoder, head, MDL vertex selection, and the full inference pipeline.
- Full training and evaluation entry points for the complete method.
- Exact paper configurations.

## Install

See `docs/install.md` for the pinned environment and the mmcv/mmdet install
notes.

## License

Apache-2.0. See `LICENSE` and `NOTICE`.
