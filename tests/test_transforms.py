import numpy as np
import pytest

pytest.importorskip("mmdet")
pytestmark = pytest.mark.mmdet


def test_rotate90_turns_image_and_boxes(monkeypatch):
    from mmdet.structures.bbox import HorizontalBoxes
    from mmdet.structures.mask import PolygonMasks
    from frontend.transforms import Rotate90

    monkeypatch.setattr(Rotate90, "_get_mag", lambda self: 90)
    results = dict(
        img=np.zeros((2, 3, 3), dtype=np.uint8),
        img_shape=(2, 3, 3),
        gt_bboxes=HorizontalBoxes(np.array([[0.0, 0.0, 2.0, 3.0]], dtype=np.float32)),
        gt_masks=PolygonMasks(
            [[np.array([[0, 0], [2, 0], [2, 3], [0, 3]], dtype=np.float32)]],
            height=2, width=3,
        ),
    )
    out = Rotate90(prob=1.0)(results)
    assert out["img"].shape == (3, 2, 3)
    assert out["gt_masks"].height == 3
    assert out["gt_masks"].width == 2
