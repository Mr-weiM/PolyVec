import os

custom_imports = dict(
    imports=["frontend.datasets.whu_mix", "frontend.transforms"],
    allow_failed_imports=False,
)

data_root = os.environ.get("POLYVEC_WHU_ROOT", "data/WHU-Mix")
dataset_type = "WHUMixVectorDataset"
crop_size = (512, 512)
backend_args = None

train_pipeline = [
    dict(type="LoadImageFromFile", backend_args=backend_args),
    dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
    dict(type="Resize", scale=crop_size, keep_ratio=True),
    dict(
        type="RandomFlip",
        prob=0.75,
        direction=["horizontal", "vertical", "diagonal"],
    ),
    dict(type="Rotate90", prob=0.75),
    dict(
        type="PackDetInputs",
        meta_keys=(
            "img_id",
            "img_path",
            "ori_shape",
            "img_shape",
            "scale_factor",
        ),
    ),
]

test_pipeline = [
    dict(type="LoadImageFromFile", backend_args=backend_args),
    dict(type="Resize", scale=crop_size, keep_ratio=True),
    dict(type="LoadAnnotations", with_bbox=False, with_mask=True),
    dict(
        type="PackDetInputs",
        meta_keys=(
            "img_id",
            "img_path",
            "ori_shape",
            "img_shape",
            "scale_factor",
        ),
    ),
]

train_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=False,
    sampler=dict(type="DefaultSampler", shuffle=True),
    batch_sampler=dict(type="AspectRatioBatchSampler"),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file="train/train.json",
        data_prefix=dict(img="train/image"),
        pipeline=train_pipeline,
        backend_args=backend_args,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=False,
    drop_last=False,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file="val/val.json",
        data_prefix=dict(img="val/image"),
        pipeline=test_pipeline,
        test_mode=True,
        backend_args=backend_args,
    ),
)

test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=False,
    drop_last=False,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file="test1/test-1.json",
        data_prefix=dict(img="test1/image"),
        pipeline=test_pipeline,
        test_mode=True,
        backend_args=backend_args,
    ),
)

val_evaluator = dict(
    type="CocoMetric",
    ann_file=os.path.join(data_root, "val/val.json"),
    metric=["segm"],
    backend_args=backend_args,
)

test_evaluator = dict(
    type="CocoMetric",
    ann_file=os.path.join(data_root, "test1/test-1.json"),
    metric=["segm"],
    backend_args=backend_args,
)
