try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from pathlib import Path


def test_pyproject_declares_runtime_dependencies():
    data = tomllib.loads(Path("pyproject.toml").read_text())
    deps = " ".join(data["project"]["dependencies"])
    for name in (
        "torch==",
        "mmengine==",
        "numpy<2",
        "shapely",
        "opencv-python-headless",
        "pycocotools",
    ):
        assert name in deps


def test_ci_quotes_numpy_and_installs_runtime_deps():
    text = Path(".github/workflows/ci.yml").read_text()
    assert '"numpy<2"' in text
    assert "torch" in text
    assert "mmengine" in text
