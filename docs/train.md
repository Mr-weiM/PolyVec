# Training

## CrowdAI

```bash
export POLYVEC_DATA_ROOT=/path/to/CrowdAI
python tools/train.py \
    --config configs/crowdai/mask2former_r50_q100_320_100e.py \
    --work-dir work_dirs/crowdai --amp
```

Recipe: 320x320, 100 queries, batch size 16, 100 epochs, AdamW lr 1e-4,
weight decay 0.05, horizontal/vertical flips, `Rotate90` p=0.75.

## WHU-Mix

```bash
export POLYVEC_WHU_ROOT=/path/to/WHU-Mix
python tools/train.py \
    --config configs/whu_mix/mask2former_r50_q300_512_60e.py \
    --work-dir work_dirs/whu --amp
```

Recipe: 512x512, 300 queries, batch size 8, 60 epochs, AdamW lr 1e-4,
weight decay 0.05, horizontal/vertical/diagonal flips, `Rotate90` p=0.75.

## Hardware

The paper used a single 24 GB GPU (RTX 4090). The baseline configs use the batch
sizes above; reduce them if your GPU cannot fit the model.

## Dry-run

`--dry-run` loads the config, builds the model, prints the class name and
parameter count, and exits without touching the data:

```bash
python tools/train.py \
    --config configs/crowdai/mask2former_r50_q100_320_100e.py --dry-run
```

## Resuming

```bash
python tools/train.py \
    --config configs/crowdai/mask2former_r50_q100_320_100e.py \
    --work-dir work_dirs/crowdai --resume work_dirs/crowdai/epoch_10.pth
```

## Notes

- No pretrained weights are included; the baseline trains the front-end from
  scratch.
- Config loading uses `Config.fromfile(..., lazy_import=False)` because the
  configs import `frontend.model`. The CLI handles this for you.
- Both configs set `bgr_to_rgb=True`; do not inherit a base value of `False`.
