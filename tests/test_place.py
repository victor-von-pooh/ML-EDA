"""
データの場所を読む前に確認する関数 (check_place) のテスト
"""
import zipfile
from pathlib import Path

import pytest

from ml_eda import check_place, load_data


def write_images(folder: Path, count: int = 3) -> None:
    """
    画像の拡張子のファイルを書く関数 (確認は中身を読まないので, 中身は
    png の先頭だけ)

    Parameters
    ----------
    folder: Path
        書くフォルダ (無ければ作る)
    count: int = 3
        枚数

    Returns
    ----------
    None
    """
    # pillow が無い環境でも書けるように, png の印だけ
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        (folder / f"{index}.png").write_bytes(b"\x89PNG\r\n\x1a\n")


def test_readable_table(tmp_path: Path) -> None:
    """
    読める表は, 読み込みの名前と大きさを返し, 理由と通知は無いことを確認
    する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 行の CSV
    path = tmp_path / "ok.csv"
    path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    result = check_place(path)
    assert result["readable"] is True
    assert result["loader"] == "csv"
    assert result["reason"] is None and result["notes"] == []
    assert result["bytes"] == path.stat().st_size and result["files"] == 1


@pytest.mark.parametrize(("name", "content", "words"), [
    ("images.zip", None, "圧縮ファイル"),
    ("old.xls", b"\xd0\xcf\x11\xe0" + b"\0" * 64, ".xlsx か CSV"),
    ("papers.bib", b"@article{a, title={X}}\n", "要旨を列にした CSV"),
    ("doc.pdf", b"%PDF-1.4\n", "1 行に 1 つずつ文を書いた txt"),
    ("photo.HEIC", b"\0\0\0\x18ftypheic", "jpg か png"),
    ("model.bin", b"\0\1\2", "どれかの形にして"),
])
def test_unreadable_file(
    tmp_path: Path, name: str, content: "bytes | None", words: str
) -> None:
    """
    読めないファイルは, 理由と直し方を返し, 読み込みのエラーも同じ文に
    なることを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        ファイルの名前
    content: bytes | None
        中身 (None なら画像を入れた zip)
    words: str
        直し方に入る語

    Returns
    ----------
    None
    """
    # zip は中身が画像でも読まない
    path = tmp_path / name
    if content is None:
        write_images(tmp_path / "images")
        with zipfile.ZipFile(path, "w") as archive:
            for image in (tmp_path / "images").iterdir():
                archive.write(image, image.name)
    else:
        path.write_bytes(content)
    result = check_place(path)
    assert result["readable"] is False and result["loader"] is None
    assert result["reason"].startswith(f"{name} ")
    assert words in result["reason"]
    assert "audio_folder" not in result["reason"]
    with pytest.raises(ValueError) as error:
        load_data(path)
    assert str(error.value) == result["reason"]


@pytest.mark.parametrize(("text", "words"), [
    ("", "空のファイル"),
    ("a,b,c\n", "0 行"),
    ("a,b,c\n\n\n", "0 行"),
])
def test_empty_table(tmp_path: Path, text: str, words: str) -> None:
    """
    データの行が無い CSV は, 読む前に止めることを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    text: str
        CSV の中身
    words: str
        理由に入る語

    Returns
    ----------
    None
    """
    # 見出しだけと, まったく空
    path = tmp_path / "rows.csv"
    path.write_text(text, encoding="utf-8")
    result = check_place(path)
    assert result["readable"] is False
    assert words in result["reason"]


def test_unreadable_folders(tmp_path: Path) -> None:
    """
    読めないフォルダは, 空, 深い画像, 複数の表, 読めない画像で理由を
    分けることを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 空のフォルダ
    empty = tmp_path / "empty"
    empty.mkdir()
    assert "空のフォルダ" in check_place(empty)["reason"]

    # 2 段以上深い画像
    write_images(tmp_path / "deep" / "a" / "b")
    assert "1 つ下までなので" in check_place(tmp_path / "deep")["reason"]

    # 表のファイルが 2 つ
    tables = tmp_path / "tables"
    tables.mkdir()
    for name in ("a.csv", "b.csv"):
        (tables / name).write_text("a,b\n1,2\n", encoding="utf-8")
    assert "1 つだけ選んで" in check_place(tables)["reason"]

    # 読めない画像の形式だけ
    heic = tmp_path / "heic"
    heic.mkdir()
    (heic / "0.heic").write_bytes(b"\0\0\0\x18ftypheic")
    reason = check_place(heic)["reason"]
    assert reason.startswith("heic の中のファイルは、")
    assert "jpg か png" in reason


def test_unused_label_table(tmp_path: Path) -> None:
    """
    画像のフォルダに置いた表は使わないことを, 読める場所の通知で必ず
    言うことを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 画像と labels.csv
    folder = tmp_path / "photos"
    write_images(folder)
    (folder / "labels.csv").write_text("file,label\n0.png,a\n",
                                       encoding="utf-8")
    result = check_place(folder)
    assert result["readable"] is True and result["loader"] == "image_folder"
    assert len(result["notes"]) == 1
    assert result["notes"][0].startswith(
        "表のファイル 1 個 (labels.csv) は使っていません。"
    )
    assert "クラスごとのフォルダ" in result["notes"][0]


def test_missing_place(tmp_path: Path) -> None:
    """
    無い場所は FileNotFoundError にすることを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 作っていない名前
    with pytest.raises(FileNotFoundError):
        check_place(tmp_path / "none.csv")
