import pytest

pytest.importorskip("mmdet")
pytestmark = [pytest.mark.mmdet, pytest.mark.slow]


def test_smoke_train(tmp_path):
    from tools.smoke_train import main

    assert main(["--work-dir", str(tmp_path / "work")]) == 0
