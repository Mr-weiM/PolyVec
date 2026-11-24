import os
import pytest


def test_set_outfile_prefix_on_list():
    from mmengine.config import Config
    from tools.test import set_outfile_prefix

    cfg = Config(dict(test_evaluator=[
        dict(type="CocoMetric", outfile_prefix=None),
        dict(type="CocoMetric", outfile_prefix=None),
    ]))
    set_outfile_prefix(cfg, "outputs")
    expected = os.path.join("outputs", "pred")
    assert cfg.test_evaluator[0].outfile_prefix == expected
    assert cfg.test_evaluator[1].outfile_prefix == expected


def test_test_help_exits_zero():
    from tools.test import main

    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


@pytest.mark.mmdet
def test_test_dry_run(capsys):
    pytest.importorskip("mmdet")
    from tools.test import main

    code = main([
        "--config", "configs/crowdai/mask2former_r50_q100_320_100e.py",
        "--dry-run",
    ])
    out = capsys.readouterr().out
    assert code == 0
    assert "Mask2Former" in out
