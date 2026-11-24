from frontend.datasets.crowdai_parse import parse_crowdai_instances

IMG = {"file_name": "a.png", "height": 100, "width": 100}


def test_bbox_has_five_percent_margin():
    ann = [{"id": 1, "category_id": 1, "iscrowd": 0,
            "area": 100.0, "segmentation": [[10, 10, 20, 10, 20, 20, 10, 20]]}]
    inst = parse_crowdai_instances(IMG, ann)[0]
    assert inst["bbox"] == [9.5, 9.5, 20.5, 20.5]
    assert inst["bbox_label"] == 0
    assert inst["ignore_flag"] == 0


def test_border_polygon_is_clipped():
    ann = [{"id": 1, "category_id": 1, "iscrowd": 0,
            "area": 100.0, "segmentation": [[0, 0, 10, 0, 10, 10, 0, 10]]}]
    inst = parse_crowdai_instances(IMG, ann)[0]
    assert inst["bbox"] == [0.0, 0.0, 10.5, 10.5]


def test_degenerate_polygon_is_skipped():
    ann = [{"id": 1, "category_id": 1, "iscrowd": 0,
            "area": 0.25, "segmentation": [[10, 10, 10.5, 10, 10.5, 10.5, 10, 10.5]]}]
    assert parse_crowdai_instances(IMG, ann) == []


def test_crowd_annotation_is_ignored():
    ann = [{"id": 1, "category_id": 1, "iscrowd": 1,
            "area": 100.0, "segmentation": [[10, 10, 20, 10, 20, 20, 10, 20]]}]
    assert parse_crowdai_instances(IMG, ann)[0]["ignore_flag"] == 1


def test_multi_polygon_annotation_keeps_all_parts():
    ann = [{"id": 1, "category_id": 1, "iscrowd": 0,
            "area": 200.0,
            "segmentation": [[10, 10, 20, 10, 20, 20, 10, 20],
                             [30, 30, 40, 30, 40, 40, 30, 40]]}]
    inst = parse_crowdai_instances(IMG, ann)[0]
    assert len(inst["mask"]) == 2
    assert inst["bbox"] == [8.5, 8.5, 41.5, 41.5]


def test_rle_segmentation_is_skipped():
    ann = [{"id": 1, "category_id": 1, "iscrowd": 1,
            "area": 100.0, "segmentation": {"counts": "...", "size": [100, 100]}}]
    assert parse_crowdai_instances(IMG, ann) == []


def test_out_of_image_polygon_is_skipped():
    ann = [{"id": 1, "category_id": 1, "iscrowd": 0, "area": 100.0,
            "segmentation": [[150, 10, 160, 10, 160, 20, 150, 20]]}]
    assert parse_crowdai_instances(IMG, ann) == []


def test_nan_polygon_is_skipped():
    ann = [{"id": 1, "category_id": 1, "iscrowd": 0, "area": 100.0,
            "segmentation": [[float("nan"), 10, 20, 10, 20, 20, 10, 20]]}]
    assert parse_crowdai_instances(IMG, ann) == []


def test_odd_length_polygon_is_skipped():
    ann = [{"id": 1, "category_id": 1, "iscrowd": 0, "area": 100.0,
            "segmentation": [[10, 10, 20, 10, 20]]}]
    assert parse_crowdai_instances(IMG, ann) == []


def test_list_of_rle_dicts_is_skipped():
    ann = [{"id": 1, "category_id": 1, "iscrowd": 1, "area": 100.0,
            "segmentation": [{"counts": "...", "size": [100, 100]}]}]
    assert parse_crowdai_instances(IMG, ann) == []
