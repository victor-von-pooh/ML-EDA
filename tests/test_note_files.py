"""
README.txt や log.txt のような, 説明や記録のファイルが混ざるフォルダのテスト

写真や配列のフォルダを文のデータと取り違えないことと, 文のフォルダで説明を 1 件に
数えないことを確かめる
"""
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

from ml_eda import detect, load_data, profile
from ml_eda.media import is_readme
from ml_eda.place import check_place

# 件の数と, クラスの名前
COUNT = 6
CLASSES = ("良い", "悪い")


def write_text(path: Path, text: str = "今日は良い天気です") -> None:
    """
    文のファイルを, 上のフォルダも作って書く関数

    Parameters
    ----------
    path: Path
        ファイル
    text: str = "今日は良い天気です"
        中身

    Returns
    ----------
    None
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def arrays(root: Path) -> None:
    """
    1 件 1 つの .npy を並べる関数

    Parameters
    ----------
    root: Path
        書くフォルダ

    Returns
    ----------
    None
    """
    for index in range(COUNT):
        np.save(root / f"{index}.npy", np.full((4, 4), index, dtype=float))


def runs(root: Path) -> None:
    """
    計算ごとのフォルダに 1 つの配列と, log.txt, config.yaml, 計算の時間の記録を置く関
    数

    Parameters
    ----------
    root: Path
        書くフォルダ

    Returns
    ----------
    None
    """
    for index in range(COUNT):
        place = root / f"run_{index:03}"
        write_text(place / "log.txt", "計算を始めました")
        write_text(place / "config.yaml", "dt: 0.1")
        write_text(place / "time.json", "3.5")
        np.save(place / "heat.npy", np.full((4, 4), index, dtype=float))


def captions(root: Path) -> None:
    """
    写真と, 同じ名前の説明の文を並べる関数

    Parameters
    ----------
    root: Path
        書くフォルダ

    Returns
    ----------
    None
    """
    images = pytest.importorskip("PIL.Image")
    for index in range(COUNT):
        images.new("RGB", (4, 4), (index, 0, 0)).save(root / f"{index}.png")
        write_text(root / f"{index}.txt")


def texts(root: Path) -> None:
    """
    クラスごとのフォルダに, 同じ番号の文を並べる関数. 1 つだけの写真と配列も置く

    Parameters
    ----------
    root: Path
        書くフォルダ

    Returns
    ----------
    None
    """
    for name in CLASSES:
        for index in range(COUNT):
            write_text(root / name / f"{index:03}.txt")
    (root / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    np.save(root / "vectors.npy", np.zeros((4, 4)))


@pytest.mark.parametrize("note", [
    None, "README.txt", "LICENSE.txt", "readme_ja.txt", "説明.txt"
])
@pytest.mark.parametrize("make, loader, count", [
    (arrays, "array_folder", COUNT), (runs, "array_folder", COUNT),
    (captions, "image_folder", COUNT),
    (texts, "text_lines", COUNT * len(CLASSES))
])
def test_notes_do_not_change_reading(
    tmp_path: Path, make: Callable, loader: str, count: int, note: str
) -> None:
    """
    説明のファイルが 1 つ混ざっても, 無いときと同じ読み方と件の数になることを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    make: Callable
        データを書く関数
    loader: str
        ねらいの読み込みの名前
    count: int
        ねらいの件の数
    note: str
        説明のファイルの名前 (None なら置かない)

    Returns
    ----------
    None
    """
    make(tmp_path)
    if note is not None:
        write_text(tmp_path / note, "このデータの説明")
    data = load_data(tmp_path)
    assert (data.source["loader"], len(data.frame)) == (loader, count)
    if loader == "text_lines":
        assert sorted(data.frame["label"].unique()) == sorted(CLASSES)


def test_skipped_notes_are_told(tmp_path: Path) -> None:
    """
    文の件に入れなかった説明のファイルを気付きで伝えることと, 説明のファイルしか無い
    フォルダは, 文の読み込みを選んだときだけ読むことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    texts(tmp_path)
    for name in ("README.txt", "LICENSE.txt", "良い/README.txt",
                 "悪い/README.txt"):
        write_text(tmp_path / name, "説明")
    found = {item["code"]: item["message"]
             for item in profile(load_data(tmp_path))["findings"]}
    assert "LICENSE.txt、README.txt、" in found["skipped_notes"]
    assert " など 4 個 は、データの説明" in found["skipped_notes"]

    alone = tmp_path / "alone"
    write_text(alone / "README.txt", "説明")
    assert detect(alone) == []
    data = load_data(alone, loader="text_lines")
    assert data.frame["text"].tolist() == ["説明"]
    assert "skipped_notes" not in [
        item["code"] for item in profile(data)["findings"]
    ]


@pytest.mark.parametrize("beside, told", [
    ((), "フォルダを開いて tables/a.csv を選び、入れ直してください。"),
    (("README.md", "LICENSE"), "フォルダを開いて tables/a.csv を選び、"),
    (("README.txt", "図.pdf", "run.py"), "フォルダを開いて tables/a.csv を"),
    (("README.md", "b.csv"), "表のファイルが 2 個あり"),
    (("README.md", "1.pdf", "2.pdf"), "文書の形式 (.pdf) なので"),
    (("README.md", "LICENSE", "a.h5"), "HDF5 の形式なので")
])
def test_one_table_is_named(
    tmp_path: Path, beside: tuple[str, ...], told: str
) -> None:
    """
    表が 1 つだけのフォルダでは, 説明のファイルや文書があっても, その表の名前を出し
    て選び方を伝えることと, ほかのデータがあれば, その理由を伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    beside: tuple[str, ...]
        表の横に置くファイル
    told: str
        読めない理由の文の一部

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    write_text(root / "tables/a.csv", "a,b\n1,2\n")
    for name in beside:
        write_text(root / name, "a,b\n1,2\n")
    result = check_place(root)
    assert told in result["reason"] and not result["readable"]
    with pytest.raises(ValueError) as found:
        load_data(root)
    assert told in str(found.value)


def test_readme_names() -> None:
    """
    説明のファイルの名前と, 似た名前のデータを見分けることを確認する関数

    Returns
    ----------
    None
    """
    for name in ("README", "ReadMe.md", "README.ja.txt", "LICENSE-MIT.txt",
                 "はじめに.txt", "はし\u3099めに.txt", "requirements.txt"):
        assert is_readme(name), name
    for name in ("citation_001.txt", "licenseplates.txt", "説明01.txt",
                 "001.txt", "readme_12.txt", ".txt"):
        assert not is_readme(name), name
