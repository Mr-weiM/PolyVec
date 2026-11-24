import polyvec
import frontend


def test_version():
    assert polyvec.__version__ == "0.1.0"


def test_frontend_import():
    assert frontend is not None
