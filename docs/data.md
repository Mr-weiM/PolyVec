# Data

The repository does **not** redistribute the datasets. Download them from the
official providers and follow their licenses.

## CrowdAI Mapping Challenge

Official challenge page: <https://www.aicrowd.com/challenges/mapping-challenge>

Expected layout:

```text
data/CrowdAI/
├── train/
│   ├── annotation.json
│   └── images/
└── val/
    ├── annotation-small.json
    └── images/
```

The baseline uses `train/annotation.json` for training and the official
`val/annotation-small.json` (val-small) for validation and testing.

## WHU-Mix (vector)

Official page:
<http://gpcv.whu.edu.cn/data/whu-mix%20(vector)/whu_mix(vector).html>

Expected layout:

```text
data/WHU-Mix/
├── train/
│   ├── train.json
│   └── image/
├── val/
│   ├── val.json
│   └── image/
└── test1/
    ├── test-1.json
    └── image/
```

The baseline uses `val/val.json` for validation and `test1` for testing.
Change the `ann_file`/`data_prefix` entries in
`configs/_base_/whu_mix.py` to evaluate `test2` instead.

## Splits

`val-small` is the official CrowdAI `annotation-small.json`. The CrowdAI holdout
and WHU-Mix validation splits are generated deterministically:

```bash
python tools/prepare_data.py --dataset crowdai \
    --ann-file /path/to/val/annotation.json \
    --exclude-ann /path/to/val/annotation-small.json \
    --num-images 1200 --seed 0 --out splits/crowdai_holdout.json

python tools/prepare_data.py --dataset whu \
    --ann-file /path/to/train/train.json \
    --num-images 900 --seed 0 --out splits/whu_val_900.json
```

For CrowdAI, `--exclude` (a JSON with an `image_ids` list) or `--exclude-ann`
(the official val-small COCO annotation) is required, so the holdout is
disjoint from val-small.

If the authors' exact `annotation-holdout1200.json` is available, use its image
IDs and label the file as the paper split. Otherwise the generated file is a
release split and does not claim to match the paper.

## Licenses

CrowdAI and WHU-Mix remain under their original terms; do not redistribute the
images or annotations with this repository.
