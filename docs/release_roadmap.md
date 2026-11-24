# Release roadmap

## Phase 1 — this release

- Standalone Mask2Former-R50 building-mask baseline for CrowdAI and WHU-Mix.
- Standard Mask2Former loss functions.
- PolyVec residual-loss functions and dense residual target construction, as
  pure functions that do not require the PolyVec decoder.
- COCO mask AP and polygon evaluation tools.
- Deterministic split generation.
- CPU tests that run without datasets.

## Phase 2 — at acceptance

- PolyVec decoder, head, MDL vertex selection, and the full inference pipeline.
- Full training and evaluation entry points for the complete method.
- Exact paper configurations.
- Optional integration patches or an independent adapter for the exact
  paper pipeline.

## Not included

- Trained weights. The release is code-only; exact numerical reproduction is
  not claimed.
- CrowdAI or WHU-Mix images/annotations. Use the official providers.
- Paper drafts, internal notes, third-party papers, or comparison-method
  repositories.
