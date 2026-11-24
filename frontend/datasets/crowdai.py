"""CrowdAI building-mask dataset."""

from __future__ import annotations

import os.path as osp
from typing import List, Union

from mmdet.datasets import CocoDataset
from mmdet.registry import DATASETS

from frontend.datasets.crowdai_parse import parse_crowdai_instances


@DATASETS.register_module()
class CrowdAIDataset(CocoDataset):
    """CrowdAI single-class building dataset.

    The mmdet-facing wrapper; the annotation parsing lives in
    ``crowdai_parse.parse_crowdai_instances`` and is importable without mmdet.
    """

    METAINFO = dict(classes=("building",), palette=[(0, 0, 255)])

    def parse_data_info(
        self, raw_data_info: dict
    ) -> Union[dict, List[dict]]:
        img_info = raw_data_info["raw_img_info"]
        ann_info = raw_data_info["raw_ann_info"]
        data_info = {
            "img_path": osp.join(
                self.data_prefix["img"], img_info["file_name"]
            ),
            "img_id": img_info["img_id"],
            "height": img_info["height"],
            "width": img_info["width"],
        }
        data_info["instances"] = parse_crowdai_instances(
            img_info, ann_info, self.cat_ids
        )
        return data_info
