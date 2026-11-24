import json
from tools.prepare_data import make_holdout_split, make_whu_val_split


def _ann(tmp_path):
    obj = {
        "images": [{"id": i, "file_name": f"{i}.png", "height": 10, "width": 10}
                   for i in range(1, 11)],
        "annotations": [],
        "categories": [{"id": 1, "name": "building"}],
    }
    p = tmp_path / "ann.json"
    p.write_text(json.dumps(obj))
    return str(p)


def test_holdout_is_deterministic_and_disjoint(tmp_path):
    ann = _ann(tmp_path)
    a = make_holdout_split(ann, num_images=3, seed=0)
    b = make_holdout_split(ann, num_images=3, seed=0)
    assert a == b
    assert len(a) == 3
    assert len(set(a)) == 3


def test_holdout_excludes_given_ids(tmp_path):
    ann = _ann(tmp_path)
    ids = make_holdout_split(ann, num_images=5, seed=0, exclude_ids={1, 2})
    assert 1 not in ids and 2 not in ids


def test_whu_split_is_deterministic_and_partitions(tmp_path):
    ann = _ann(tmp_path)
    val, rest = make_whu_val_split(ann, num_val=3, seed=0)
    assert val == make_whu_val_split(ann, num_val=3, seed=0)[0]
    assert set(val).isdisjoint(rest)
    assert set(val) | set(rest) == set(range(1, 11))


def test_cli_exclude_ann_keeps_holdout_disjoint(tmp_path):
    from tools.prepare_data import main

    train = _ann(tmp_path)
    val = {
        "images": [{"id": i, "file_name": f"{i}.png", "height": 10, "width": 10}
                   for i in range(1, 6)],
        "annotations": [],
        "categories": [{"id": 1, "name": "building"}],
    }
    val_path = tmp_path / "val.json"
    val_path.write_text(json.dumps(val))
    out = tmp_path / "holdout.json"

    code = main([
        "--dataset", "crowdai", "--ann-file", train,
        "--exclude-ann", str(val_path),
        "--num-images", "5", "--seed", "0", "--out", str(out),
    ])
    assert code == 0
    ids = json.loads(out.read_text())["image_ids"]
    assert set(ids).isdisjoint(set(range(1, 6)))
