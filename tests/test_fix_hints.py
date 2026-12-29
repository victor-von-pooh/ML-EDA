"""
読めない形式, 置き方, 大きさのときに, 何が読めないかと外での直し方を出し,
直し方のとおりに直したデータは読めることのテスト
"""
import gzip
import sqlite3
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_eda import check_place, load_data, load_trajectory
from ml_eda import trajectory as trajectory_module
from ml_eda.synthetic import write_png

# ML-Found の save_trajectory が書いた軌跡 (説明付き)
SAMPLES = Path(__file__).parent / "data" / "trajectories"

# ASCII の PCD の見本 (点 3 つ)
ASCII_PCD = (
    "VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
    "WIDTH 3\nHEIGHT 1\nPOINTS 3\nDATA ascii\n0 0 0\n1 0 0\n0 1 0\n"
)


def write_wav(path: Path) -> None:
    """
    短い無音の wav を書く関数 (ffmpeg で変換したものの代わり)

    Parameters
    ----------
    path: Path
        書くファイル

    Returns
    ----------
    None
    """
    # 16 bit, 1 チャンネル, 0.1 秒
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(8000)
        file.writeframes(b"\0\0" * 800)


def write_frames(folder: Path, count: int = 3) -> None:
    """
    1 コマずつ書き出した png のフォルダを書く関数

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
    # 8 x 8 の灰色の画像
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        write_png(folder / f"{index:05d}.png",
                  np.full((8, 8), index * 10, dtype=np.uint8))


def assert_unreadable(path: Path, words: str) -> str:
    """
    読む前の確認が読めないとし, 理由に直し方の語が入ることを確かめる関数

    Parameters
    ----------
    path: Path
        場所
    words: str
        直し方に入る語

    Returns
    ----------
    reason: str
        理由
    """
    # 確認と読み込みのエラーが同じ文
    result = check_place(path)
    assert result["readable"] is False and result["loader"] is None
    reason = result["reason"]
    assert reason.startswith(f"{path.name} ") and words in reason
    assert reason.endswith("。")

    return reason


@pytest.mark.parametrize(("name", "content", "words"), [
    ("voice.m4a", b"\0\0\0\x20ftypM4A ", "ffmpeg -i 入力.m4a 出力.wav"),
    ("clip.mp4", b"\0\0\0\x20ftypisom", "動画 1 本につき 1 つのフォルダを作り"),
    ("move.mov", b"\0\0\0\x14ftypqt  ",
     "ffmpeg -i 入力.mov 動画1/%05d.png)。1 枚ずつの写真として使うなら"),
    ("scan.dcm", b"\0" * 128 + b"DICM", "3D Slicer"),
    ("scan", b"\0" * 128 + b"DICM", "pydicom"),
    ("brain.nii", b"\x5c\x01\0\0", "ITK-SNAP"),
    ("brain.nii.gz", gzip.compress(b"\x5c\x01\0\0"), "nibabel"),
    ("ground.las", b"LASF", "pdal translate 入力.las 出力.ply"),
    ("ground.laz", b"LASF", "CloudCompare などで開いて PLY で保存"),
    ("data.h5", b"\x89HDF\r\n\x1a\n", "HDFView"),
    ("data.bin", b"\x89HDF\r\n\x1a\n", "2 つの配列を .npz に"),
    ("flow.mat", b"MATLAB 5.0 MAT-file", "scipy の loadmat"),
    ("flow73.mat", b"\x89HDF\r\n\x1a\n", "v7.3 の形式は h5py"),
    ("ocean.nc", b"CDF\x01", "xarray で読めます"),
    ("shop.sqlite", b"SQLite format 3\0", "DB Browser for SQLite"),
])
def test_format_hints(
    tmp_path: Path, name: str, content: bytes, words: str
) -> None:
    """
    読めない形式のファイルは, 形式の名前と外での直し方を返し, 読み込みの
    エラーも同じ文になることを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        ファイルの名前
    content: bytes
        中身 (形式の目印)
    words: str
        直し方に入る語

    Returns
    ----------
    None
    """
    # ファイル 1 つと, 同じ形式のファイルを集めたフォルダ
    path = tmp_path / name
    path.write_bytes(content)
    reason = assert_unreadable(path, words)
    with pytest.raises(ValueError) as error:
        load_data(path)
    assert str(error.value) == reason
    folder = tmp_path / "many"
    folder.mkdir()
    for index in range(2):
        (folder / f"{index}{name.partition('.')[1]}"
         f"{name.partition('.')[2]}").write_bytes(content)
    assert_unreadable(folder, words)


def test_sqlite_db(tmp_path: Path) -> None:
    """
    拡張子が .db の SQLite を中身で見分け, 直し方のとおりに表を CSV に
    書き出すと読めることを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 本物の SQLite のファイル
    path = tmp_path / "shop.db"
    with sqlite3.connect(path) as connection:
        connection.execute("create table sales (day text, units integer)")
        connection.executemany(
            "insert into sales values (?, ?)",
            [("2024-01-01", 3), ("2024-01-02", 5), ("2024-01-03", 4)]
        )
    connection.close()
    assert_unreadable(path, "SQLite")

    # pandas で使う表を CSV に書き出す
    with sqlite3.connect(path) as connection:
        frame = pd.read_sql("select * from sales", connection)
    connection.close()
    fixed = tmp_path / "sales.csv"
    frame.to_csv(fixed, index=False)
    assert check_place(fixed)["readable"] is True
    assert len(load_data(fixed).frame) == 3


@pytest.mark.parametrize(("name", "content"), [
    ("voice.m4a", b"\0\0\0\x20ftypM4A "),
    ("clip.mp4", b"\0\0\0\x20ftypisom"),
    ("scan.dcm", b"\0" * 128 + b"DICM"),
    ("brain.nii.gz", gzip.compress(b"\x5c\x01\0\0")),
    ("ground.las", b"LASF"),
    ("data.h5", b"\x89HDF\r\n\x1a\n"),
])
def test_fixed_formats(tmp_path: Path, name: str, content: bytes) -> None:
    """
    直し方のとおりに外で変換したデータ (wav, 画像のフォルダ, PLY, CSV)
    は読めることを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        読めないファイルの名前
    content: bytes
        読めないファイルの中身

    Returns
    ----------
    None
    """
    # 変換の前は読めず, 変換した後は読める
    path = tmp_path / name
    path.write_bytes(content)
    assert check_place(path)["readable"] is False
    if name.endswith(".m4a"):
        fixed = tmp_path / "voice.wav"
        write_wav(fixed)
        loader = "audio_folder"
    elif name.endswith(".las"):
        fixed = tmp_path / "ground.ply"
        fixed.write_text(
            "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\n"
            "property float y\nproperty float z\nend_header\n"
            "0 0 0\n1 0 0\n0 1 0\n", encoding="utf-8"
        )
        loader = "pointcloud"
    elif name.endswith(".h5"):
        fixed = tmp_path / "data.csv"
        fixed.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
        loader = "csv"
    else:
        fixed = tmp_path / "frames"
        write_frames(fixed)
        loader = "image_folder"
    result = check_place(fixed)
    assert result["readable"] is True and result["loader"] == loader


def test_binary_pcd(tmp_path: Path) -> None:
    """
    バイナリの PCD は, 確認でも 1 件ずつの理由でも直し方を出し, ASCII の
    PCD に書き出すと読めることを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 確認と, ファイル 1 つを読んだときの理由
    header = ASCII_PCD.split("DATA")[0]
    path = tmp_path / "scan.pcd"
    path.write_bytes(header.encode() + b"DATA binary\n" + b"\0" * 36)
    reason = assert_unreadable(path, "CloudCompare などで開いて、PLY か ASCII の PCD")
    assert "バイナリの PCD" in reason
    errors = load_data(path).frame["error"].tolist()
    assert "ASCII の PCD で保存してから選び直して" in errors[0]

    # フォルダの中の 1 件ずつの理由
    folder = tmp_path / "clouds"
    folder.mkdir()
    (folder / "a.pcd").write_bytes(path.read_bytes())
    (folder / "b.pcd").write_text(ASCII_PCD, encoding="utf-8")
    errors = load_data(folder).frame["error"].dropna().tolist()
    assert len(errors) == 1 and "ASCII の PCD で保存してから選び直して" in errors[0]

    # ASCII に書き出したものは読める
    path.write_text(ASCII_PCD, encoding="utf-8")
    result = check_place(path)
    assert result["readable"] is True and result["loader"] == "pointcloud"
    frame = load_data(path).frame
    assert "error" not in frame or frame["error"].isna().all()
    assert frame["points"].tolist() == [3]


@pytest.mark.parametrize("rows", [
    [["売上の表"], [], ["日付", "数"]],
    [[], ["日付", "数"]],
])
def test_excel_title(tmp_path: Path, rows: list) -> None:
    """
    Excel のシートで表の上に題か空の行があると, 確認と読み込みが理由と
    直し方を出し, 上の行を消すと読めることを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    rows: list
        表の上の行と列の名前の行

    Returns
    ----------
    None
    """
    # 題の行の下に表
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "sales.xlsx"
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "売上"
    for row in rows + [["2024-01-01", 3], ["2024-01-02", 5]]:
        sheet.append(row)
    book.save(path)
    result = check_place(path)
    assert result["readable"] is False
    assert "シート「売上」は、表の上に題か空の行がある" in result["reason"]
    assert "表より上の行を消し" in result["reason"]
    assert "空の列にも名前を入れて保存し直してから選び直して" in result["reason"]
    with pytest.raises(ValueError) as error:
        load_data(path)
    assert str(error.value) == result["reason"]

    # Excel で表より上の行を消す
    book = openpyxl.load_workbook(path)
    book.active.delete_rows(1, len(rows) - 1)
    book.save(path)
    assert check_place(path)["readable"] is True
    frame = load_data(path).frame
    assert list(frame.columns) == ["日付", "数"] and len(frame) == 2


def test_excel_unnamed_column(tmp_path: Path) -> None:
    """
    列の名前の無い列があるだけの表 (pandas が行の名前を書いた表など) は,
    題と取り違えずに読むことを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 行の名前の列と, 名前のある列が 1 つ
    pytest.importorskip("openpyxl")
    path = tmp_path / "plain.xlsx"
    pd.DataFrame({"units": [3, 5, 4]}).to_excel(path)
    assert check_place(path)["readable"] is True
    assert len(load_data(path).frame) == 3


def test_quoted_break(tmp_path: Path) -> None:
    """
    データの始まる行より前に引用符の中の改行がある CSV を, 改行を行の
    区切りとしない数え方で読めることと, データの始まる行までに引用符が
    閉じていない CSV は理由と直し方を出すことを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 行目の説明の欄に改行がある (行の位置は Excel の行の番号と同じ)
    path = tmp_path / "weather.csv"
    path.write_text(
        '観測地点,"東京\n(都心)"\n\n日付,気温\n2024-01-01,5.1\n'
        "2024-01-02,6.3\n", encoding="utf-8"
    )
    frame = load_data(path, header_row=2, data_start=3).frame
    assert list(frame.columns) == ["日付", "気温"] and len(frame) == 2

    # データの中の改行は今までどおり読む
    path.write_text(
        '日付,メモ\n2024-01-01,"晴れ\nのち雨"\n2024-01-02,曇り\n',
        encoding="utf-8"
    )
    frame = load_data(path, header_row=0, data_start=1).frame
    assert len(frame) == 2

    # データの始まる行までに閉じない引用符がある小さい CSV (列の名前の行,
    # その後の行)
    for text, options, line in (
        ('a,"b,c\n1,2,3\n4,5,6\n', {"header_row": 0}, 1),
        ('a,b,c\n"note\n1,2,3\n4,5,6\n',
         {"header_row": 0, "data_start": 2}, 2),
    ):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError) as error:
            load_data(path, **options)
        message = str(error.value)
        assert f"上から {line} 行目までに、引用符「\"」が閉じていない" in (
            message
        )
        assert "閉じていない「\"」を直して保存してください。" in message
        assert "読み方を決め直してから選び直して" in message

    # 閉じない引用符で大きくなりすぎた欄がある
    path.write_text(
        '説明,"' + "あ" * 200_000 + "\n日付,気温\n2024-01-01,5.1\n",
        encoding="utf-8"
    )
    with pytest.raises(ValueError) as error:
        load_data(path, header_row=1, data_start=2)
    assert "閉じていない「\"」を直して保存してください。" in str(
        error.value
    )


def test_mask_names(tmp_path: Path) -> None:
    """
    画像と領域の名前が対応しないと理由と直し方を出し, 直し方のとおりに
    名前をそろえると書き出せることを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 領域の名前の頭に mask_ を付けた置き方
    pytest.importorskip("PIL.Image")
    from ml_eda import export_image_masks
    from ml_eda.synthetic import write_image_masks
    made = write_image_masks(tmp_path / "raw", count=4)
    for mask in list(made["masks"].glob("*.png")):
        mask.rename(mask.with_name(f"mask_{mask.name}"))
    with pytest.raises(ValueError) as error:
        export_image_masks(made["images"], made["masks"], tmp_path / "x")
    message = str(error.value)
    assert "画像と領域の名前が対応しないので、組にできません" in message
    assert "mask_sample_000.png" in message
    assert "(sample_000.png) か" in message
    assert message.endswith("そろえたら選び直してください。")

    # 画像と同じ名前にそろえる
    for mask in list(made["masks"].glob("*.png")):
        mask.rename(mask.with_name(mask.name.removeprefix("mask_")))
    info = export_image_masks(
        made["images"], made["masks"], tmp_path / "ds",
        split={"method": "none"}
    )
    assert info["splits"] == {"train": {"items": 4}}


def test_trajectory_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    軌跡の表が大きさの上限を超えると直し方を出し, エピソードで表を分ける
    と読めることを確認する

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
    # 上限を表より 1 バイト小さく
    path = tmp_path / "valid.csv"
    path.write_bytes((SAMPLES / "valid.csv").read_bytes())
    monkeypatch.setattr(trajectory_module, "MAX_TABLE_BYTES",
                        path.stat().st_size - 1)
    with pytest.raises(ValueError) as error:
        load_trajectory(path)
    assert "どの表も 64 MiB 以下にしてから選び直して" in str(error.value)

    # pandas で episode の列で行を選んで書き出す
    frame = pd.read_csv(path)
    assert frame["episode"].nunique() >= 2
    for episode, part in frame.groupby("episode"):
        piece = tmp_path / f"valid_{episode}.csv"
        part.to_csv(piece, index=False)
        trajectory = load_trajectory(piece)
        assert len(trajectory.frame) == len(part)


@pytest.mark.parametrize(("name", "content", "words"), [
    ("0.dcm", b"\0" * 128 + b"DICM", "DICOM"),
    ("0.nii.gz", gzip.compress(b"\x5c\x01\0\0"), "NIfTI"),
    ("0.las", b"LASF", "LAS"),
    ("0.h5", b"\x89HDF\r\n\x1a\n", "HDF5"),
    ("0.sqlite", b"SQLite format 3\0", "SQLite"),
])
def test_folder_reason(
    tmp_path: Path, name: str, content: bytes, words: str
) -> None:
    """
    英字の形式の名前で始まる理由も, フォルダの文で「、」の後に空白を
    入れずにつなぐことを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        中のファイルの名前
    content: bytes
        中身 (形式の目印)
    words: str
        形式の名前

    Returns
    ----------
    None
    """
    # 同じ形式のファイル 1 つだけのフォルダ
    folder = tmp_path / "many"
    folder.mkdir()
    (folder / name).write_bytes(content)
    reason = check_place(folder)["reason"]
    assert reason.startswith(f"many の中のファイルは、{words} ")
    assert "、 " not in reason
