from mmengine.config import Config

CROWD = "configs/crowdai/mask2former_r50_q100_320_100e.py"
WHU = "configs/whu_mix/mask2former_r50_q300_512_60e.py"


def test_crowdai_config_values():
    cfg = Config.fromfile(CROWD, lazy_import=False, import_custom_modules=False)
    assert cfg.train_cfg.max_epochs == 100
    assert cfg.model.type == "Mask2Former"
    assert cfg.model.panoptic_head.num_queries == 100
    assert cfg.model.data_preprocessor.bgr_to_rgb is True
    assert cfg.train_dataloader.dataset.type == "CrowdAIDataset"
    assert cfg.train_dataloader.batch_size == 16


def test_whu_config_values():
    cfg = Config.fromfile(WHU, lazy_import=False, import_custom_modules=False)
    assert cfg.train_cfg.max_epochs == 60
    assert cfg.model.type == "Mask2Former"
    assert cfg.model.panoptic_head.num_queries == 300
    assert cfg.model.data_preprocessor.bgr_to_rgb is True
    assert cfg.train_dataloader.dataset.type == "WHUMixVectorDataset"
    assert cfg.train_dataloader.batch_size == 8
    assert cfg.val_dataloader.dataset.ann_file == "val/val.json"
    assert cfg.test_dataloader.dataset.ann_file == "test1/test-1.json"
    assert cfg.val_evaluator.ann_file.endswith("val/val.json")


def test_model_spec():
    from frontend.model import mask2former_r50_cfg
    cfg = mask2former_r50_cfg(100)
    assert cfg["type"] == "Mask2Former"
    assert cfg["panoptic_head"]["num_queries"] == 100
    assert cfg["panoptic_head"]["loss_cls"]["loss_weight"] == 2.0
    assert cfg["panoptic_head"]["loss_mask"]["loss_weight"] == 5.0
    assert cfg["panoptic_head"]["loss_dice"]["loss_weight"] == 5.0
