"""WHU-Mix vector building-mask dataset."""

from mmdet.datasets import CocoDataset
from mmdet.registry import DATASETS


@DATASETS.register_module()
class WHUMixVectorDataset(CocoDataset):
    """WHU-Mix (vector) single-class building dataset."""

    METAINFO = dict(classes=("building",), palette=[(0, 0, 255)])
