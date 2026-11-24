"""Augmentations for the Mask2Former building baseline.

Adapted from GCP's ``Rotate90`` (Apache-2.0). Modified to pass the image
center to mask rotation, so PolygonMasks and BitmapMasks rotate about the same
point as the image.
"""

import numpy as np
from mmcv.transforms.utils import cache_randomness
from mmdet.datasets.transforms import Rotate
from mmdet.registry import TRANSFORMS


@TRANSFORMS.register_module()
class Rotate90(Rotate):
    """Random 90/180/270-degree rotation about the image center."""

    def __init__(self, prob: float = 0.75, **kwargs):
        super().__init__(prob=prob, **kwargs)

    @cache_randomness
    def _get_mag(self):
        return np.random.choice([90, 180, 270])

    def _transform_masks(self, results: dict, mag: float) -> None:
        img_shape = results["img_shape"]
        center = ((img_shape[1] - 1) * 0.5, (img_shape[0] - 1) * 0.5)
        results["gt_masks"] = results["gt_masks"].rotate(
            results["img_shape"],
            mag,
            center=center,
            border_value=self.mask_border_value,
            interpolation=self.interpolation,
        )
