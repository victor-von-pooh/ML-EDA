"""
データの場所を読む前に確認する関数 (check_place) のテスト
"""
import os
import sys
import zipfile
from pathlib import Path

import pytest

from ml_eda import check_place, load_data, place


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


def test_wide_table(tmp_path: Path) -> None:
    """
    見出しの行が HEAD_BYTES を超える列の多い CSV も, データの行があれば
    読めると判定することを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 8000 列の見出し (約 120 KB) とデータ 1 行. 見出しだけで先頭を超える
    count = 8000
    header = ",".join(f"feature_{index:06d}" for index in range(count))
    assert len(header) > place.HEAD_BYTES
    path = tmp_path / "wide.csv"
    path.write_text(header + "\n" + ",".join(["1"] * count) + "\n",
                    encoding="utf-8")
    result = check_place(path)
    assert result["readable"] is True, result["reason"]
    assert result["loader"] == "csv"


def test_header_only_edge(tmp_path: Path) -> None:
    """
    見出しだけの CSV は, ちょうど HEAD_BYTES なら 0 行で止め, それより
    大きければ止めないことを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 改行を含めて HEAD_BYTES ちょうどの見出し. 全体を読めるので 0 行と分かる
    path = tmp_path / "edge.csv"
    columns = place.HEAD_BYTES // 8
    header = ",".join(f"c{index:06d}" for index in range(columns))
    header = header[:place.HEAD_BYTES - 1]
    path.write_text(header + "\n", encoding="utf-8")
    assert path.stat().st_size == place.HEAD_BYTES
    result = check_place(path)
    assert result["readable"] is False
    assert "0 行" in result["reason"]
    # 1 バイト大きいと先頭に収まらないので, ここでは決めない
    path.write_text(header + "0\n", encoding="utf-8")
    assert path.stat().st_size == place.HEAD_BYTES + 1
    result = check_place(path)
    assert result["readable"] is True, result["reason"]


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

    # 6 段より深い画像
    write_images(tmp_path / "deep" / "a" / "b" / "c" / "d" / "e" / "f")
    assert "6 段より深い" in check_place(tmp_path / "deep")["reason"]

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
    画像のフォルダに置いた表は, ラベルに使うか使わないかを, 読める場所の
    通知で必ず言うことを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 画像と直下の labels.csv はラベルに使う
    folder = tmp_path / "photos"
    write_images(folder)
    (folder / "labels.csv").write_text("file,label\n0.png,a\n",
                                       encoding="utf-8")
    result = check_place(folder)
    assert result["readable"] is True and result["loader"] == "image_folder"
    assert result["notes"] == [(
        "画像のラベルは、表 labels.csv の列 label から付けます。表に無い"
        "画像と、ラベルが空の画像は読みません。"
    )]

    # ラベルの列の無い labels.xlsx は使わない
    (folder / "labels.csv").unlink()
    (folder / "labels.xlsx").write_bytes(b"PK")
    result = check_place(folder)
    assert len(result["notes"]) == 1
    assert result["notes"][0].startswith(
        "表のファイル 1 個 (labels.xlsx) は使っていません。"
    )
    assert "クラスごとのフォルダ" in result["notes"][0]
    assert "直下に置いても" in result["notes"][0]


@pytest.mark.parametrize("text", [
    "a,b\r1,2\r3,4\r", "a,b\r\n1,2\r\n", "a,b\n1,2\n"
])
def test_line_endings(tmp_path: Path, text: str) -> None:
    """
    CR だけ, CRLF, LF のどの改行の CSV も, データの行を数えて読めると
    することを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    text: str
        CSV の中身

    Returns
    ----------
    None
    """
    # 古い Mac の Excel が書く CR だけの CSV も読み込みは読める
    path = tmp_path / "rows.csv"
    path.write_bytes(text.encode("utf-8"))
    assert check_place(path)["readable"] is True
    assert len(load_data(path).frame) >= 1


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0,
                    reason="権限で読めなくする確認は POSIX の一般のユーザーで")
def test_unreadable_folder_skipped(tmp_path: Path) -> None:
    """
    中に読めないフォルダがあっても止まらず, 読めるファイルだけを数える
    ことを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # クラスのフォルダの 1 つを, 中を並べられない権限にする
    root = tmp_path / "photos"
    write_images(root / "cat")
    write_images(root / "dog")
    locked = root / "dog"
    locked.chmod(0o000)
    try:
        result = check_place(root)
    finally:
        locked.chmod(0o755)
    assert result["readable"] is True
    assert result["files"] == 3


def test_skipped_folders(tmp_path: Path) -> None:
    """
    隠しのフォルダと道具のフォルダには入らず, 隠しのファイルも数えない
    ことを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 画像 3 枚と, .git, node_modules, 隠しのファイル
    root = tmp_path / "photos"
    write_images(root)
    write_images(root / ".git", 5)
    write_images(root / "node_modules", 5)
    (root / ".DS_Store").write_bytes(b"\0")
    assert check_place(root)["files"] == 3


def test_scan_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ファイルの数は上限を超えたところで数えるのをやめ, 画像が読み込みの
    上限を超えれば通知することを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        上限を小さくする

    Returns
    ----------
    None
    """
    # 上限 5 枚に 10 枚
    monkeypatch.setattr(place, "MAX_FILES", 5)
    monkeypatch.setattr(place, "SCAN_FILES", 6)
    root = tmp_path / "photos"
    write_images(root, 10)
    assert len(place.list_place(root)) == 7
    result = check_place(root)
    assert result["truncated"] is True and result["files"] == 6
    assert result["notes"] == [
        "画像が 5 枚を超えるので、名前の順で先頭の 5 枚だけを読みます。"
        "残りも使うなら、使わない画像を消すか別のフォルダに移して、5 枚以下"
        "にしてから選び直してください。"
    ]
    assert place.count_text(100_000) == "10 万"


def test_unrelated_table(tmp_path: Path) -> None:
    """
    ラベルの表に見えない表には, ラベルの案内を付けず, データセットの
    フォルダでは通知しないことを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # クラスのフォルダの中の関係の無い json
    root = tmp_path / "photos"
    write_images(root / "cat")
    write_images(root / "dog")
    (root / "cat" / "meta.json").write_text("{}", encoding="utf-8")
    notes = check_place(root)["notes"]
    assert notes == ["表のファイル 1 個 (meta.json) は使っていません。"]

    # 見出しがファイルとラベルの表は, 名前に label が無くても案内する
    # (1 つ下のフォルダの表はラベルに使わない)
    (root / "cat" / "meta.json").unlink()
    (root / "cat" / "answers.csv").write_text("filename,class\n0.png,cat\n",
                                             encoding="utf-8")
    notes = check_place(root)["notes"]
    assert "クラスごとのフォルダ" in notes[0]

    # dataset.yaml があるフォルダは通知しない
    (root / "dataset.yaml").write_text("format_version: 1\n",
                                       encoding="utf-8")
    assert place.unused_notes(root, place.list_place(root),
                              "image_folder") == []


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


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0,
                    reason="権限で読めなくする確認は POSIX の一般のユーザーで")
def test_locked_files(tmp_path: Path) -> None:
    """
    名前は並べられるが中を読めないファイルがあれば, 数と場所を挙げて
    止めることを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 0o444 のフォルダは名前を並べられるが, 中のファイルを調べられない
    root = tmp_path / "photos"
    write_images(root / "cat")
    write_images(root / "dog")
    locked = root / "dog"
    locked.chmod(0o444)
    try:
        result = check_place(root)
    finally:
        locked.chmod(0o755)
    assert result["readable"] is False and result["loader"] is None
    assert result["reason"] == (
        "photos には、読み出しの権限が無くて読めないファイルが 3 個あります "
        "(dog/0.png、dog/1.png、dog/2.png)。権限を付けてから、選び直して"
        "ください。"
    )

    # 選んだフォルダ自体が 0o444 でも落ちずに止める
    root.chmod(0o444)
    try:
        result = check_place(root)
    finally:
        root.chmod(0o755)
    assert result["readable"] is False
    assert result["reason"] == (
        "photos は、読み出しの権限が無くて中を読めません。権限を付けてから、"
        "選び直してください。"
    )

    # 読めないファイル 1 つ
    table = tmp_path / "rows.csv"
    table.write_text("a,b\n1,2\n", encoding="utf-8")
    table.chmod(0o000)
    reason = ("rows.csv は、読み出しの権限が無くて読めません。権限を付けて"
              "から、選び直してください。")
    try:
        assert check_place(table)["reason"] == reason
        with pytest.raises(ValueError) as error:
            load_data(table)
        assert str(error.value) == reason
    finally:
        table.chmod(0o644)


def test_hidden_only(tmp_path: Path) -> None:
    """
    名前が . で始まるものしか無いフォルダは, 名前を変えるよう案内し,
    OS の置くファイルだけのフォルダは空のフォルダとすることを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 隠しのフォルダの画像と隠しの表. 読み込みも同じ文
    root = tmp_path / "photos"
    write_images(root / ".cat")
    (root / ".rows.csv").write_text("a\n1\n", encoding="utf-8")
    reason = ("photos の中のファイルとフォルダは、名前が「.」で始まるので"
              "読みません。「.」で始まらない名前に変えてください。")
    assert check_place(root)["reason"] == reason
    with pytest.raises(ValueError) as error:
        load_data(root)
    assert str(error.value) == reason

    # .DS_Store と .git が混ざっていても隠しの文
    mixed = tmp_path / "mixed"
    write_images(mixed / ".git")
    (mixed / ".DS_Store").write_bytes(b"\0")
    assert check_place(mixed)["reason"].startswith(
        "mixed の中のファイルとフォルダは、名前が「.」で始まるので"
    )

    # .DS_Store だけは空のフォルダ
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / ".DS_Store").write_bytes(b"\0")
    assert check_place(empty)["reason"].startswith("empty は空のフォルダです。")


def test_quiet_folders(tmp_path: Path) -> None:
    """
    クラスごとのフォルダに説明の txt と .DS_Store を置いても, データ
    セットのフォルダに表を置いても, 読めて通知が出ないことを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # クラスごとのフォルダ, README.txt, .DS_Store
    root = tmp_path / "photos"
    write_images(root / "cat")
    write_images(root / "dog")
    (root / "README.txt").write_text("猫と犬の写真\n", encoding="utf-8")
    (root / ".DS_Store").write_bytes(b"\0")
    (root / "cat" / ".DS_Store").write_bytes(b"\0")
    result = check_place(root)
    assert result["readable"] is True and result["notes"] == []
    assert result["loader"] == "image_folder"

    # dataset.yaml のあるフォルダの labels.csv
    (root / "README.txt").unlink()
    (root / "labels.csv").write_text("file,label\ncat/0.png,cat\n",
                                     encoding="utf-8")
    (root / "dataset.yaml").write_text("format_version: 1\n",
                                       encoding="utf-8")
    result = check_place(root)
    assert result["readable"] is True and result["notes"] == []


def test_items_dataset(tmp_path: Path) -> None:
    """
    ファイルの組のデータセットは, load_data の候補に無くても読めるとする
    ことを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 画像と領域の対を書き出したデータセット
    pytest.importorskip("PIL")
    from ml_eda import export_image_masks, synthetic
    written = synthetic.write_image_masks(tmp_path / "raw", count=6,
                                          size=(16, 16))
    items = tmp_path / "items"
    export_image_masks(written["images"], written["masks"], items)
    result = check_place(items)
    assert result["readable"] is True and result["loader"] == "items"
    assert result["notes"] == []
    assert place.is_items(items) is True


@pytest.mark.parametrize("text", ["format_version: 1\n", "format_version: [\n",
                                  "- 2\n", "format_version: '2'\n",
                                  "format_version: 2.0\n"])
def test_not_items(tmp_path: Path, text: str) -> None:
    """
    バージョン 1, 壊れた YAML, 辞書でない YAML, 文字列のバージョンの
    dataset.yaml は, ファイルの組のデータセットとしないことを確認する
    (ML-Quest の is_items と同じ)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    text: str
        dataset.yaml の中身

    Returns
    ----------
    None
    """
    # dataset.yaml だけのフォルダ
    (tmp_path / "dataset.yaml").write_text(text, encoding="utf-8")
    assert place.is_items(tmp_path) is False
