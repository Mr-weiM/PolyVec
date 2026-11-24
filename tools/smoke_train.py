"""Synthetic 2-iteration smoke train for the baseline (requires mmcv/mmdet)."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import cv2

from frontend.model import mask2former_r50_cfg


def _write_dataset(root: Path) -> None:
    for split in ("train", "val"):
        img_dir = root / split / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        annotations = []
        images = []
        for i in range(2):
            name = f"{i + 1:04d}.png"
            cv2.imwrite(
                str(img_dir / name),
                np.full((64, 64, 3), 128, dtype=np.uint8),
            )
            images.append(
                {"id": i + 1, "file_name": name, "height": 64, "width": 64}
            )
            annotations.append(
                {
                    "id": i + 1,
                    "image_id": i + 1,
                    "category_id": 1,
                    "iscrowd": 0,
                    "area": 100.0,
                    "segmentation": [[10, 10, 20, 10, 20, 20, 10, 20]],
                    "bbox": [10, 10, 10, 10],
                }
            )
        (root / split / "annotation.json").write_text(
            json.dumps(
                {
                    "images": images,
                    "annotations": annotations,
                    "categories": [{"id": 1, "name": "building"}],
                }
            )
        )


def build_cfg(data_root: str, work_dir: str) -> dict:
    backend_args = None
    crop_size = (64, 64)
    train_pipeline = [
        dict(type="LoadImageFromFile", backend_args=backend_args),
        dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
        dict(type="Resize", scale=crop_size, keep_ratio=True),
        dict(type="RandomFlip", prob=0.5, direction="horizontal"),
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
    train_dataset = dict(
        type="CrowdAIDataset",
        data_root=data_root,
        ann_file="train/annotation.json",
        data_prefix=dict(img="train/images"),
        pipeline=train_pipeline,
        backend_args=backend_args,
    )
    val_dataset = dict(
        type="CrowdAIDataset",
        data_root=data_root,
        ann_file="val/annotation.json",
        data_prefix=dict(img="val/images"),
        pipeline=test_pipeline,
        test_mode=True,
        backend_args=backend_args,
    )
    val_evaluator = dict(
        type="CocoMetric",
        ann_file=str(Path(data_root) / "val" / "annotation.json"),
        metric=["segm"],
        backend_args=backend_args,
    )
    return dict(
        default_scope="mmdet",
        custom_imports=dict(
            imports=["frontend.datasets.crowdai", "frontend.transforms"],
            allow_failed_imports=False,
        ),
        work_dir=work_dir,
        model=mask2former_r50_cfg(1, max_per_image=10),
        train_dataloader=dict(
            batch_size=1,
            num_workers=0,
            sampler=dict(type="DefaultSampler", shuffle=True),
            dataset=train_dataset,
        ),
        val_dataloader=dict(
            batch_size=1,
            num_workers=0,
            sampler=dict(type="DefaultSampler", shuffle=False),
            dataset=val_dataset,
        ),
        test_dataloader=dict(
            batch_size=1,
            num_workers=0,
            sampler=dict(type="DefaultSampler", shuffle=False),
            dataset=val_dataset,
        ),
        val_evaluator=val_evaluator,
        test_evaluator=val_evaluator,
        optim_wrapper=dict(
            type="OptimWrapper",
            optimizer=dict(type="AdamW", lr=1e-4, weight_decay=0.05),
            clip_grad=dict(max_norm=0.01, norm_type=2),
        ),
        param_scheduler=[
            dict(
                type="MultiStepLR",
                begin=0,
                end=1,
                milestones=[1],
                gamma=0.1,
                by_epoch=True,
            )
        ],
        train_cfg=dict(
            type="EpochBasedTrainLoop", max_epochs=1, val_interval=1
        ),
        val_cfg=dict(type="ValLoop"),
        test_cfg=dict(type="TestLoop"),
        default_hooks=dict(
            timer=dict(type="IterTimerHook"),
            logger=dict(type="LoggerHook", interval=1),
            param_scheduler=dict(type="ParamSchedulerHook"),
            checkpoint=dict(
                type="CheckpointHook", by_epoch=True, interval=1
            ),
            sampler_seed=dict(type="DistSamplerSeedHook"),
        ),
        vis_backends=[dict(type="LocalVisBackend")],
        visualizer=dict(
            type="DetVisualizer",
            vis_backends=[dict(type="LocalVisBackend")],
            name="visualizer",
        ),
        randomness=dict(seed=0, deterministic=False),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a 2-iteration synthetic smoke train (needs mmcv/mmdet)."
    )
    parser.add_argument(
        "--work-dir", default=None, help="Output directory for logs/checkpoints."
    )
    args = parser.parse_args(argv)

    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmengine.utils import import_modules_from_strings

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"
        _write_dataset(root)
        work_dir = args.work_dir or str(Path(tmp) / "work")
        cfg = Config(build_cfg(str(root), work_dir))
        import_modules_from_strings(**cfg.custom_imports)
        runner = Runner.from_cfg(cfg)
        runner.train()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
