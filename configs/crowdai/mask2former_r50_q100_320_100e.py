from frontend.model import mask2former_r50_cfg

_base_ = ["../_base_/crowdai.py", "../_base_/default_runtime.py"]

model = mask2former_r50_cfg(100, max_per_image=100)

max_epochs = 100

optim_wrapper = dict(
    type="OptimWrapper",
    optimizer=dict(type="AdamW", lr=1e-4, weight_decay=0.05),
    clip_grad=dict(max_norm=0.01, norm_type=2),
    paramwise_cfg=dict(
        custom_keys=dict(
            backbone=dict(lr_mult=0.1, decay_mult=1.0),
        ),
        norm_decay_mult=0.0,
    ),
)

param_scheduler = [
    dict(
        type="MultiStepLR",
        begin=0,
        end=max_epochs,
        milestones=[80],
        gamma=0.1,
        by_epoch=True,
    )
]

train_cfg = dict(
    type="EpochBasedTrainLoop", max_epochs=max_epochs, val_interval=1
)
val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")

randomness = dict(seed=0, deterministic=False)
