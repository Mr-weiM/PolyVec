"""Augmentations for the Mask2Former building baseline."""

import numpy as np
from mmdet.datasets.transforms import Rotate
from mmdet.registry import TRANSFORMS


@TRANSFORMS.register_module()
class Rotate90(Rotate):
    """Random 90/180/270-degree rotation."""

    def __init__(self, prob: float = 0.75, **kwargs):
        super().__init__(prob=prob, **kwargs)

    def _get_mag(self):
        return np.random.choice([90, 180, 270])
