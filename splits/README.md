# Split files

- `val-small` is the official CrowdAI `annotation-small.json`; no split file is
  needed.
- CrowdAI holdout and WHU-Mix validation splits are generated deterministically
  with `tools/prepare_data.py`.
- If the authors supply the exact `annotation-holdout1200.json`, use its image
  IDs and label the resulting file as the paper split; otherwise the generated
  file is a release split and does not claim to match the paper.

Generate a 1,200-image CrowdAI holdout, excluding val-small IDs:

```bash
python tools/prepare_data.py --dataset crowdai \
    --ann-file /path/to/val/annotation.json \
    --exclude-ann /path/to/val/annotation-small.json \
    --num-images 1200 --seed 0 --out splits/crowdai_holdout.json
```

`--exclude-ann` (or `--exclude` with an `image_ids` JSON) is required for a
CrowdAI holdout, so the generated IDs are disjoint from val-small.

Generate a 900-image WHU-Mix validation split:

```bash
python tools/prepare_data.py --dataset whu \
    --ann-file /path/to/train/train.json \
    --num-images 900 --seed 0 --out splits/whu_val_900.json
```
