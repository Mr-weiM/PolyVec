import pytest


def test_train_help_exits_zero():
    from tools.train import main

    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


@pytest.mark.mmdet
def test_train_dry_run(capsys):
    pytest.importorskip("mmdet")
    from tools.train import main

    code = main([
        "--config", "configs/crowdai/mask2former_r50_q100_320_100e.py",
        "--dry-run",
    ])
    out = capsys.readouterr().out
    assert code == 0
    assert "Mask2Former" in out
    assert "parameters" in out
