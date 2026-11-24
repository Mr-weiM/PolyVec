# Installation

## Python

Use Python 3.10 (3.11 is also supported by the code and tests).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e .
```

## mmcv and mmdet

The baseline uses upstream mmdet's `Mask2Former`. Install mmcv 2.1.0 for your
CUDA/PyTorch combination, then mmdet:

```bash
mim install mmcv==2.1.0
pip install mmdet==3.3.0
```

For a CPU-only environment, `pip install mmcv==2.1.0` may build from source and
take a while. The non-mmdet tests do not need mmcv/mmdet:

```bash
pip install pytest numpy<2 shapely opencv-python-headless pycocotools
pytest -q -m "not mmdet"
```

## Important: channel order

Both baseline configs set `data_preprocessor.bgr_to_rgb=True`. The GCP/mmdet
base configs use `False`; inheriting that value feeds BGR images to an
RGB-trained front-end and silently costs AP. Do not override this field unless
you know the front-end was trained with BGR inputs.

## Verified versions

- Python 3.10 / 3.11
- torch 2.1.2 (the pinned requirement), torchvision 0.16.2
- mmengine 0.10.7
- mmcv 2.1.0
- mmdet 3.3.0
- numpy 1.26
- shapely 2.x
- opencv-python-headless 4.x
- pycocotools 2.x
