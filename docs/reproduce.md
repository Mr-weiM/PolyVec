# Reproducing the baseline

This is a code-only release. No pretrained weights are included, and exact
numerical reproduction of the paper is not claimed.

## 1. Install

Follow [`install.md`](install.md). Verify the non-mmdet tests:

```bash
pytest -q -m "not mmdet"
```

In an environment with mmcv/mmdet, run the full suite:

```bash
pytest -q
```

## 2. Prepare data

Follow [`data.md`](data.md). Set `POLYVEC_DATA_ROOT` for CrowdAI and
`POLYVEC_WHU_ROOT` for WHU-Mix.

## 3. Train

CrowdAI:

```bash
python tools/train.py \
    --config configs/crowdai/mask2former_r50_q100_320_100e.py \
    --work-dir work_dirs/crowdai --amp
```

WHU-Mix:

```bash
python tools/train.py \
    --config configs/whu_mix/mask2former_r50_q300_512_60e.py \
    --work-dir work_dirs/whu --amp
```

## 4. Evaluate

```bash
python tools/test.py \
    --config configs/crowdai/mask2former_r50_q100_320_100e.py \
    --checkpoint work_dirs/crowdai/epoch_100.pth \
    --out-dir outputs/crowdai
```

## Notes

- The baseline configs are single-run recipes. Checkpoint-to-checkpoint
  variability is expected; do not interpret small differences as a method
  effect.
- The configs use `bgr_to_rgb=True`. Keep it; inheriting `False` silently
  degrades AP.
- If you compare against the paper, read
  [`evaluation.md`](evaluation.md) for the protocol difference.
