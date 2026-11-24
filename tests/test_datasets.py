import json
import pytest

pytest.importorskip("mmdet")
pytestmark = pytest.mark.mmdet


def _write_coco(tmp_path, annotations, height=100, width=100):
    ann = {
        "images": [{"id": 1, "file_name": "a.png", "height": height, "width": width}],
        "annotations": annotations,
        "categories": [{"id": 1, "name": "building"}],
    }
    p = tmp_path / "ann.json"
    p.write_text(json.dumps(ann))
    return str(p)


def test_bbox_has_five_percent_margin(tmp_path):
    from frontend.datasets.crowdai import CrowdAIDataset
    ann = [{"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
            "area": 100.0, "segmentation": [[10, 10, 20, 10, 20, 20, 10, 20]],
            "bbox": [10, 10, 10, 10]}]
    ds = CrowdAIDataset(data_root=str(tmp_path),
                        ann_file=_write_coco(tmp_path, ann),
                        data_prefix=dict(img="images"))
    inst = ds.load_data_list()[0]["instances"][0]
    assert inst["bbox"] == pytest.approx([9.5, 9.5, 20.5, 20.5])
    assert inst["bbox_label"] == 0
    assert inst["ignore_flag"] == 0


def test_border_polygon_is_clipped(tmp_path):
    from frontend.datasets.crowdai import CrowdAIDataset
    ann = [{"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
            "area": 100.0, "segmentation": [[0, 0, 10, 0, 10, 10, 0, 10]],
            "bbox": [0, 0, 10, 10]}]
    ds = CrowdAIDataset(data_root=str(tmp_path),
                        ann_file=_write_coco(tmp_path, ann),
                        data_prefix=dict(img="images"))
    inst = ds.load_data_list()[0]["instances"][0]
    assert inst["bbox"] == pytest.approx([0.0, 0.0, 10.5, 10.5])


def test_degenerate_polygon_is_skipped(tmp_path):
    from frontend.datasets.crowdai import CrowdAIDataset
    ann = [{"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
            "area": 0.25, "segmentation": [[10, 10, 10.5, 10, 10.5, 10.5, 10, 10.5]],
            "bbox": [10, 10, 0.5, 0.5]}]
    ds = CrowdAIDataset(data_root=str(tmp_path),
                        ann_file=_write_coco(tmp_path, ann),
                        data_prefix=dict(img="images"))
    assert ds.load_data_list()[0]["instances"] == []


def test_crowd_annotation_is_ignored(tmp_path):
    from frontend.datasets.crowdai import CrowdAIDataset
    ann = [{"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 1,
            "area": 100.0, "segmentation": [[10, 10, 20, 10, 20, 20, 10, 20]],
            "bbox": [10, 10, 10, 10]}]
    ds = CrowdAIDataset(data_root=str(tmp_path),
                        ann_file=_write_coco(tmp_path, ann),
                        data_prefix=dict(img="images"))
    assert ds.load_data_list()[0]["instances"][0]["ignore_flag"] == 1


def test_multi_polygon_annotation_keeps_all_parts(tmp_path):
    from frontend.datasets.crowdai import CrowdAIDataset
    ann = [{"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
            "area": 200.0,
            "segmentation": [[10, 10, 20, 10, 20, 20, 10, 20],
                             [30, 30, 40, 30, 40, 40, 30, 40]],
            "bbox": [10, 10, 30, 30]}]
    ds = CrowdAIDataset(data_root=str(tmp_path),
                        ann_file=_write_coco(tmp_path, ann),
                        data_prefix=dict(img="images"))
    inst = ds.load_data_list()[0]["instances"][0]
    assert len(inst["mask"]) == 2
    assert inst["bbox"] == pytest.approx([8.5, 8.5, 41.5, 41.5])


def test_whu_mix_dataset_uses_single_class(tmp_path):
    from frontend.datasets.whu_mix import WHUMixVectorDataset
    ann = [{"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
            "area": 100.0, "segmentation": [[10, 10, 20, 10, 20, 20, 10, 20]],
            "bbox": [10, 10, 10, 10]}]
    ds = WHUMixVectorDataset(data_root=str(tmp_path),
                             ann_file=_write_coco(tmp_path, ann),
                             data_prefix=dict(img="images"))
    assert ds.metainfo["classes"] == ("building",)
    assert len(ds.load_data_list()) == 1
