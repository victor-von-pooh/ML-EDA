"""
バージョンの番号のテスト
"""
from pathlib import Path

import ml_eda


def test_version_matches_the_project() -> None:
    """
    ライブラリの中のバージョンの番号が, pip が見る pyproject.toml の番号と同じ
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    project = Path(__file__).parents[1] / "pyproject.toml"
    lines = project.read_text(encoding="utf-8").splitlines()
    assert f'version = "{ml_eda.__version__}"' in lines
