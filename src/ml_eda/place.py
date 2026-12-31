"""
データの場所を, 読む前に確認する関数

読み込みは表の全ての行や全ての画像を読むので, 大きなデータでは何分も
かかる. 読む前に, 読めるか, 読めないなら何が悪くてどうすればよいか,
読めても黙って使わないファイルが無いか, どれだけの大きさかを, 拡張子と
ファイルの数と先頭の数行だけから決める
"""
import csv
import io
import os
from collections import Counter
from pathlib import Path

import yaml
from typing import NamedTuple, Optional, Union

from ml_eda.graphs import folder_hint
from ml_eda.loaders import detect, excel_title_reason, place_name, read_head
from ml_eda.pipeline import GRAPHS_FORMAT_VERSION, ITEMS_FORMAT_VERSIONS
from ml_eda.media import (
    BINARY_PCD_FIX, CLOUD_EXTENSIONS, IMAGE_EXTENSIONS, IMAGE_LEVELS,
    LABEL_COLUMNS, MAX_FILES, METADATA_KINDS, SKIP_DIRS, binary_pcd,
    entry_is_dir, entry_is_file, folder_classes, is_readme, label_tables,
    metadata_plan, renamed_text, scan_dir
)
from ml_eda.hdf5files import (
    HDF5_EXTENSIONS, hdf5_files, hdf5_notes, read_plan
)
from ml_eda.npzfiles import packs_problem

# 圧縮ファイルの拡張子 (中は読まない)
ARCHIVE_EXTENSIONS = (".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z",
                      ".rar")

# 読めない文書の拡張子
DOCUMENT_EXTENSIONS = (".pdf", ".doc", ".docx", ".ppt", ".pptx", ".rtf",
                       ".odt", ".pages", ".key", ".html", ".htm", ".md")

# 論文の一覧の書き出しの拡張子 (文献管理のアプリが書くもの)
REFERENCE_EXTENSIONS = (".bib", ".ris", ".enw", ".nbib")

# 読めない画像の拡張子 (iPhone の写真と, カメラの RAW)
OTHER_IMAGE_EXTENSIONS = (".heic", ".heif", ".avif", ".dng", ".cr2",
                          ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2")

# 読めない音声の拡張子 (ffmpeg で wav に変換できるもの)
OTHER_AUDIO_EXTENSIONS = (".m4a", ".aac", ".wma", ".amr", ".caf")

# 動画の拡張子
VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".wmv",
                    ".mpg", ".mpeg", ".3gp")

# 医用画像の拡張子 (DICOM と NIfTI. NIfTI は gzip で圧縮したものも)
DICOM_EXTENSIONS = (".dcm", ".dicom")
NIFTI_EXTENSIONS = (".nii", ".nii.gz")

# LAS の点群の拡張子 (LAZ は圧縮したもの)
LAS_EXTENSIONS = (".las", ".laz")

# SQLite の拡張子 (.db は他の形式にも使われるので, 中身の目印で見分ける)
SQLITE_EXTENSIONS = (".sqlite", ".sqlite3", ".db3")

# 数値の配列の, .npz に保存し直せば読める形式の拡張子 (MATLAB と NetCDF)
MATLAB_EXTENSIONS = (".mat",)
NETCDF_EXTENSIONS = (".nc", ".nc4", ".cdf")

# 中身の目印 (始まる位置, 目印, 形式を表す拡張子). 拡張子の無い DICOM
# と, .db などの拡張子の SQLite を見分けるため
MAGIC_FORMS = (
    (128, b"DICM", ".dcm"),
    (0, b"\x89HDF\r\n\x1a\n", ".h5"),
    (0, b"SQLite format 3\x00", ".sqlite"),
)

# 表のファイルの拡張子 (画像のフォルダに置いても使わない)
TABLE_EXTENSIONS = (".csv", ".tsv", ".xlsx", ".xlsm", ".xls", ".json",
                    ".jsonl", ".parquet")

# 行を数える区切りの表の拡張子
LINE_TABLE_EXTENSIONS = (".csv", ".tsv")

# 中を調べるファイルの数の上限 (読み込みが読む画像の上限を超えるかが分かる数.
# それより多くは数えずにすぐ返す)
SCAN_FILES = MAX_FILES + 1

# OS が置く隠しのファイル (これだけのフォルダは空のフォルダとして扱う)
SYSTEM_FILES = (".DS_Store", ".localized")

# 先頭の行を読む大きさ (行の数え方と, ラベルの表の見出しを見るため)
HEAD_BYTES = 1 << 16

# ラベルの表に見えるファイルの列の名前 (小文字にして比べる. ラベルの列は
# 読み込みと同じ LABEL_COLUMNS)
FILE_COLUMNS = ("file", "filename", "file_name", "path", "image", "img",
                "name", "id")

# 読み込みが直下と 1 つ下だけを探す種類の深さ (画像は IMAGE_LEVELS)
FOLDER_LEVELS = 2

# 読める形の案内 (読めない理由が分からないときに出す)
READABLE_FORMS = (
    "表 (csv、tsv、xlsx、json、parquet)、画像のフォルダ (png、jpg など)、"
    "1 行に 1 つずつ文を書いた txt、音声 (wav など)、点群 (ply など)、"
    "数値の配列 (npz) のどれかの形にして、選び直してください。"
)

# 数値の配列を保存し直す形の案内
ARRAY_FORM = (
    "先頭の軸に件を並べた入力と正解の 2 つの配列を .npz に保存し直して"
    "から、選び直してください"
)


class Found(NamedTuple):
    """
    場所の中の 1 つのファイル

    Attributes
    ----------
    path: Path
        場所
    size: int
        大きさ (バイト. 調べられなければ 0)
    depth: int
        選んだ場所からの深さ (直下が 1. ファイルを選んだ場合は 0)
    readable: bool
        調べられたか (権限が無いなどで調べられなければ False)
    """
    path: Path
    size: int
    depth: int
    readable: bool = True


def check_place(path: Union[str, Path]) -> dict:
    """
    データの場所を読む前に確認する関数

    Parameters
    ----------
    path: Union[str, Path]
        ファイルかディレクトリ

    Returns
    ----------
    result: dict
        readable (読めそうか), reason (読めない理由と直し方の 2 文.
        読めるなら None), notes (読めても黙って使わないものなどの
        通知の文の並び), bytes (大きさの合計. ディレクトリは調べた
        ファイルまで), files (ファイルの数. ディレクトリは調べた数まで),
        truncated (ファイルが多く, 数え切らずに止めたか), loader (最も
        確からしい読み込みの名前. ファイルの組のデータセットは items.
        読めなければ None)

    Raises
    ----------
    FileNotFoundError
        場所が無い場合
    """
    # 大きさ, 読み込みの候補, 読めない理由, 使わないものの順
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"{place_name(target)} がありません。")
    files = list_place(target)
    truncated = len(files) > SCAN_FILES
    files = files[:SCAN_FILES]
    size = sum(file.size for file in files)
    # ファイルの組のデータセットは load_items で読む (load_data の候補には
    # 出ない)
    if is_items(target):
        candidates = [{"loader": "items"}]
    else:
        candidates = detect(target)
    loader = candidates[0]["loader"] if candidates else None
    # 権限の無いファイルがあると, 読み込みは途中で止まるので先に断る
    reason = None
    levels = IMAGE_LEVELS if loader == "image_folder" else FOLDER_LEVELS
    if written_version(target) == GRAPHS_FORMAT_VERSION:
        reason = ("学習用に書き出した、グラフのデータセットです。読み込むには、"
                  "元の頂点と辺の表を選んでください。")
    elif loader is None or locked_files(files, levels):
        reason = unreadable_reason(target, files)
    elif target.is_file() and target.suffix.lower() in LINE_TABLE_EXTENSIONS:
        reason = empty_table_reason(target)
    elif target.is_file() and target.suffix.lower() in (".xlsx", ".xlsm"):
        reason = excel_title_reason(target)
    elif target.is_file() and target.suffix.lower() == ".pcd":
        reason = binary_pcd_reason(target)
    notes = [] if reason else hdf5_notes(target) if hdf5_files(target) else (
        unused_notes(target, files, loader)
    )
    result = {
        "readable": reason is None, "reason": reason, "notes": notes,
        "bytes": size, "files": len(files), "truncated": truncated,
        "loader": loader if reason is None else None,
    }

    return result


def list_place(target: Path) -> list[Found]:
    """
    場所の中のファイルを, 調べる上限より 1 つ多いところまで並べる関数

    数十万のファイルでもすぐ返すように, os.scandir の項目の種類と大きさ
    を使い, 上限を超えたら止める. 隠しのディレクトリと道具のディレクトリ
    (node_modules など) には入らず, 隠しのファイルは数えない. 調べられない
    項目 (権限の無いディレクトリなど) は飛ばす

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ

    Returns
    ----------
    files: list[Found]
        ファイル (上限より 1 つ多いところまで)
    """
    # ファイル 1 つはそのもの. ディレクトリは浅い順にたどる
    if target.is_file():
        size = file_size(target)
        readable = size is not None and os.access(target, os.R_OK)
        files = [Found(target, size or 0, 0, readable)]
        return files
    files = []
    pending = [(str(target), 1)]
    while pending and len(files) <= SCAN_FILES:
        folder, depth = pending.pop(0)
        for entry in scan_dir(folder):
            if entry_is_dir(entry):
                if entry.name not in SKIP_DIRS:
                    pending.append((entry.path, depth + 1))
            elif entry_is_file(entry):
                size = entry_size(entry)
                files.append(Found(Path(entry.path), size or 0, depth,
                                   size is not None))
                if len(files) > SCAN_FILES:
                    break

    return files


def entry_size(entry: os.DirEntry) -> Optional[int]:
    """
    項目の大きさを返す関数 (調べられなければ None)

    Parameters
    ----------
    entry: os.DirEntry
        ファイルの項目

    Returns
    ----------
    size: Optional[int]
        バイトの数 (調べられなければ None)
    """
    # 消えたファイルや, 権限の無いフォルダの中のファイル
    try:
        size = entry.stat().st_size
    except OSError:
        size = None

    return size


def file_size(file: Path) -> Optional[int]:
    """
    ファイルの大きさを返す関数 (調べられなければ None)

    Parameters
    ----------
    file: Path
        ファイル

    Returns
    ----------
    size: Optional[int]
        バイトの数 (調べられなければ None)
    """
    # 消えたファイルや, 権限の無いフォルダの中のファイル
    try:
        size = file.stat().st_size
    except OSError:
        size = None

    return size


def unreadable_reason(
    target: Path, files: Optional[list[Found]] = None
) -> str:
    """
    読める読み込みが無い場所について, 何が起きたかとどうすればよいかの
    2 文を返す関数

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ
    files: Optional[list[Found]] = None
        中のファイル (list_place の結果. None なら並べる)

    Returns
    ----------
    reason: str
        読めない理由と直し方
    """
    # 権限, ファイルは拡張子から, ディレクトリは中のファイルの拡張子から
    name = target.name
    found = (list_place(target) if files is None else files)[:SCAN_FILES]
    locked = locked_files(found)
    if locked:
        reason = locked_reason(target, locked)
        return reason
    if hdf5_files(target):
        reason = hdf5_reason(target)
        return reason
    if target.is_file():
        reason = form_reason(name, target)
        return reason
    if not found and not os.access(target, os.R_OK | os.X_OK):
        reason = (f"{name} は、読み出しの権限が無くて中を読めません。権限を"
                  "付けてから、選び直してください。")
        return reason
    if not found and hidden_only(target):
        reason = (f"{name} の中のファイルとフォルダは、名前が「.」で始まるので"
                  "読みません。「.」で始まらない名前に変えてください。")
        return reason
    if not found:
        reason = (f"{name} は空のフォルダです。データのファイルを入れてから"
                  "選んでください。")
        return reason
    suffixes = [name_suffix(file.path) for file in found]
    images = [file for file in found
              if file.path.suffix.lower() in IMAGE_EXTENSIONS]
    if images and all(file.depth > IMAGE_LEVELS for file in images):
        reason = (f"{name} の画像は、選んだフォルダから {IMAGE_LEVELS} 段より"
                  "深いフォルダにあるので読めません。画像のある下のフォルダを"
                  "選び直してください。")
        return reason
    tables = [suffix for suffix in suffixes if suffix in TABLE_EXTENSIONS]
    if len(tables) >= 2:
        reason = (f"{name} には表のファイルが {len(tables)} 個あり、まとめては"
                  "読めません。フォルダを開いて、読みたいファイルを 1 つだけ"
                  "選んで、入れ直してください。")
        reason += folder_hint([
            file.path for file in found if file.depth == 1
            and file.path.suffix.lower() in TABLE_EXTENSIONS
        ])
        return reason
    # 説明のファイル (README.md など) は, 理由を決めるのに数えない
    main = [file for file in found if not is_readme(file.path.name)] or found
    suffixes = [name_suffix(file.path) for file in main]
    table = lone_table([file.path for file in main])
    if table is not None:
        reason = (f"{name} の中の表は、フォルダのままでは読めません。フォルダを開い"
                  f"て {table.relative_to(target).as_posix()} を選び、入れ直して"
                  "ください。")
        return reason
    # 最も多い拡張子が, 理由の分かる読めない形なら, その理由を使う.
    # 拡張子から分からなければ, その拡張子の 1 つ目のファイルの中身の目印
    common = most_common(suffixes)
    if common == ".npz":
        reason = packed_reason(target, suffixes.count(common))
        return reason
    known = file_reason("", common)
    if known.startswith("の形式"):
        sample = next(file.path for file in main
                      if name_suffix(file.path) == common)
        known = form_reason("", sample)
    if not known.startswith("の形式"):
        reason = f"{name} の中のファイルは、{known.lstrip('は').lstrip()}"
        return reason
    reason = f"{name} は読める形のデータではありません。{READABLE_FORMS}"

    return reason


def hdf5_reason(target: Path) -> str:
    """
    HDF5 を読めない理由と, 直し方の文を返す関数

    Parameters
    ----------
    target: Path
        HDF5 のファイルか, HDF5 を並べたディレクトリ

    Returns
    ----------
    reason: str
        読めない理由と直し方
    """
    # 広げられるのに読み込みの候補が無いときは, ほかの形式と同じ文
    try:
        read_plan(target)
        reason = (f"{target.name} は読める形のデータではありません。"
                  f"{READABLE_FORMS}")
    except ValueError as error:
        reason = str(error)

    return reason


def packed_reason(target: Path, count: int) -> str:
    """
    .npz を集めたフォルダを読めない理由と, 直し方の文を返す関数

    Parameters
    ----------
    target: Path
        フォルダ
    count: int
        .npz のファイルの数

    Returns
    ----------
    reason: str
        読めない理由と直し方
    """
    # 1 つだけなら, 先頭の軸に件を並べたファイルのことが多いので, そのファイルを
    # 選んでもらう. 1 件ずつ並べた .npz は, 中の配列の名前がそろえば読める
    name = target.name
    if count == 1:
        reason = (f"{name} の .npz はフォルダのままでは読めません。フォルダを"
                  "開いて、その .npz を選んでください。")
        return reason
    reason = packs_problem(target) or (
        f"{name} の .npz {count} 個は、ほかのファイルと混ざっているので読めませ"
        "ん。1 件を 1 つの .npz に入れて並べたデータなら、その .npz だけを入れた"
        "フォルダを選び直してください。"
    )

    return reason


def is_explained(suffix: str) -> bool:
    """
    フォルダの中のファイルを読めない理由が, 拡張子から分かるかを返す関数

    Parameters
    ----------
    suffix: str
        拡張子 (小文字, 点付き)

    Returns
    ----------
    explained: bool
        理由が分かるか
    """
    explained = suffix == ".npz" or (
        not file_reason("", suffix).startswith("の形式")
    )

    return explained


def most_common(suffixes: list[str]) -> str:
    """
    最も多い拡張子を返す関数

    Parameters
    ----------
    suffixes: list[str]
        ファイルの拡張子

    Returns
    ----------
    common: str
        最も多い拡張子 (同じ数なら, 読めない理由の分かる方, 先に出た方の順)
    """
    counts = Counter(suffixes)
    common = max(counts, key=lambda key: (counts[key], is_explained(key)))

    return common


def lone_table(files: list[Path]) -> Optional[Path]:
    """
    表を 1 つだけ置いたフォルダの, その表のファイルを返す関数

    Parameters
    ----------
    files: list[Path]
        フォルダの中の, 説明のファイルを除いたファイル

    Returns
    ----------
    table: Optional[Path]
        表のファイル. 表が 1 つでないか, 2 個以上ある種類か, 文書ではないデータの
        形式 (動画, HDF5 など) があれば, そちらを読みたいのかもしれないので None
    """
    counts = Counter(map(name_suffix, files))
    tables = [file for file in files if name_suffix(file) in TABLE_EXTENSIONS]
    others = any(is_explained(suffix) and suffix not in DOCUMENT_EXTENSIONS
                 for suffix in counts)
    if len(tables) != 1 or max(counts.values()) > 1 or others:
        return None

    return tables[0]


def written_version(target: Path) -> Optional[int]:
    """
    場所が書き出したデータセットなら, dataset.yaml のバージョンを返す関数

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ

    Returns
    ----------
    version: Optional[int]
        バージョン (dataset.yaml が無いか, 読めなければ None)
    """
    # format_version だけを見る. 調べられない場所 (権限の無いフォルダ
    # など) は, 読めない理由の側で扱う
    path = target / "dataset.yaml"
    try:
        if not path.is_file():
            return None
        info = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    # True == 1 などの取り違えを除く (ML-Quest の is_items と同じ)
    version = info.get("format_version") if isinstance(info, dict) else None
    if not isinstance(version, int) or isinstance(version, bool):
        version = None

    return version


def is_items(target: Path) -> bool:
    """
    場所がファイルの組のデータセット (dataset.yaml のバージョンが 2 か 3
    のディレクトリ) かを返す関数

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ

    Returns
    ----------
    items: bool
        ファイルの組のデータセットか (dataset.yaml が読めなければ False)
    """
    items = written_version(target) in ITEMS_FORMAT_VERSIONS

    return items


def hidden_only(target: Path) -> bool:
    """
    フォルダに, 名前が . で始まるもの (OS が置くファイルを除く) がある
    かを返す関数

    Parameters
    ----------
    target: Path
        ディレクトリ

    Returns
    ----------
    hidden: bool
        名前が . で始まるファイルかフォルダがあるか
    """
    # .DS_Store などだけなら空のフォルダ
    try:
        with os.scandir(target) as found:
            hidden = any(entry.name.startswith(".")
                         and entry.name not in SYSTEM_FILES
                         for entry in found)
    except OSError:
        hidden = False

    return hidden


def locked_files(
    files: list[Found], levels: int = FOLDER_LEVELS
) -> list[Found]:
    """
    読み込みが読む深さの, 調べられなかったファイルを返す関数

    Parameters
    ----------
    files: list[Found]
        中のファイル (list_place の結果)
    levels: int = FOLDER_LEVELS
        読み込みが読む深さ (直下が 1. 画像は IMAGE_LEVELS)

    Returns
    ----------
    locked: list[Found]
        調べられなかったファイル
    """
    # 深いファイルは読み込みが読まないので除く
    locked = [file for file in files
              if not file.readable and file.depth <= levels]

    return locked


def locked_reason(target: Path, locked: list[Found]) -> str:
    """
    権限が無くて読めないファイルについて, 何が起きたかとどうすればよいか
    の 2 文を返す関数

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ
    locked: list[Found]
        読めないファイル (1 つ以上)

    Returns
    ----------
    reason: str
        読めない理由と直し方
    """
    # フォルダなら数と, 選んだ場所からのパスを名前の順に 3 つまで
    fix = "権限を付けてから、選び直してください。"
    if target.is_file():
        reason = f"{target.name} は、読み出しの権限が無くて読めません。{fix}"
        return reason
    paths = sorted(file.path.relative_to(target).as_posix()
                   for file in locked)
    names = "、".join(paths[:3])
    more = " など" if len(paths) > 3 else ""
    reason = (f"{target.name} には、読み出しの権限が無くて読めないファイルが "
              f"{len(paths)} 個あります ({names}{more})。{fix}")

    return reason


def file_reason(name: str, suffix: str) -> str:
    """
    読めないファイルについて, 拡張子から理由と直し方の 2 文を返す関数

    Parameters
    ----------
    name: str
        ファイルの名前 (空なら名前を付けずに「は」から始める)
    suffix: str
        拡張子 (小文字, 点付き)

    Returns
    ----------
    reason: str
        読めない理由と直し方 (拡張子から分からなければ「の形式」で始まる
        読める形の案内)
    """
    # 形式ごとの理由. 圧縮した NIfTI (.nii.gz) は圧縮ファイルより先に見る.
    # 直し方の道具は, コードを書かずに使えるものを先に挙げる
    head = f"{name} " if name else ""
    if suffix in NIFTI_EXTENSIONS:
        reason = (f"{head}は NIfTI (医用画像) の形式なので読めません。3D Slicer"
                  " や ITK-SNAP などで断面を 1 枚ずつ png に書き出し (コード"
                  "なら nibabel)、できたフォルダを選んでください。")
    elif suffix in ARCHIVE_EXTENSIONS:
        reason = (f"{head}は圧縮ファイルなので読めません。展開して、できた"
                  "フォルダを選んでください。")
    elif suffix == ".xls":
        reason = (f"{head}は古い Excel の形式 (.xls) なので読めません。Excel で、"
                  ".xlsx か CSV の形式で保存し直してください。")
    elif suffix in REFERENCE_EXTENSIONS:
        reason = (f"{head}は論文の一覧の形式 ({suffix}) なので読めません。"
                  "文献管理のアプリから、題や要旨を列にした CSV で書き出して"
                  "ください。")
    elif suffix in DOCUMENT_EXTENSIONS:
        reason = (f"{head}は文書の形式 ({suffix}) なので読めません。文章なら"
                  " 1 行に 1 つずつ文を書いた txt に、表なら CSV に書き出して"
                  "ください。")
    elif suffix in OTHER_IMAGE_EXTENSIONS:
        reason = (f"{head}は読めない画像の形式 ({suffix}) です。jpg か png に"
                  "変換してください。")
    elif suffix in OTHER_AUDIO_EXTENSIONS:
        reason = (f"{head}は読めない音声の形式 ({suffix}) です。ffmpeg などで"
                  " wav に変換してから選び直してください (例: ffmpeg -i "
                  f"入力{suffix} 出力.wav)。")
    elif suffix in VIDEO_EXTENSIONS:
        reason = (f"{head}は動画の形式 ({suffix}) なので読めません。動画 1 本"
                  "につき 1 つのフォルダを作り、ffmpeg などで 1 コマずつ画像に"
                  "書き出して、そのフォルダを並べたフォルダを選んでください。動"
                  "きを学ぶなら、全てのコマを書き出します (例: ffmpeg -i "
                  f"入力{suffix} 動画1/%05d.png)。1 枚ずつの写真として使うなら、"
                  "似たコマが並ばないように間を空けます (1 秒に 1 枚の例: ffmpeg"
                  f" -i 入力{suffix} -vf fps=1 動画1/%05d.png)。")
    elif suffix in DICOM_EXTENSIONS:
        reason = (f"{head}は DICOM (医用画像) の形式なので読めません。3D Slicer"
                  " などで 1 枚ずつ png に書き出し (コードなら pydicom)、できた"
                  "フォルダを選んでください。")
    elif suffix in LAS_EXTENSIONS:
        reason = (f"{head}は LAS (点群) の形式なので読めません。CloudCompare "
                  "などで開いて PLY で保存してから選び直してください "
                  f"(コマンドなら pdal translate 入力{suffix} 出力.ply)。")
    elif suffix in HDF5_EXTENSIONS:
        reason = (f"{head}は HDF5 の形式なので、ほかの種類のファイルと一緒に"
                  "は読めません。HDF5 のファイルを 1 つ選ぶか、HDF5 だけを入れた"
                  "フォルダを選び直してください。")
    elif suffix in MATLAB_EXTENSIONS:
        reason = (f"{head}は MATLAB の形式なので読めません。{ARRAY_FORM} "
                  "(コードなら scipy の loadmat か、v7.3 の形式は h5py で"
                  "読めます)。")
    elif suffix in NETCDF_EXTENSIONS:
        reason = (f"{head}は NetCDF の形式なので読めません。{ARRAY_FORM} "
                  "(コードなら xarray で読めます)。")
    elif suffix in SQLITE_EXTENSIONS:
        reason = (f"{head}は SQLite のデータベースなので読めません。DB Browser "
                  "for SQLite などで、使う表を CSV に書き出してから選び直して"
                  "ください。")
    else:
        label = f" ({suffix}) " if suffix else ""
        reason = f"{head}の形式{label}は読めません。{READABLE_FORMS}"

    return reason


def form_reason(name: str, path: Path) -> str:
    """
    読めないファイルについて, 名前と中身の目印から理由と直し方を返す関数

    Parameters
    ----------
    name: str
        文の頭に書くファイルの名前 (空なら「は」から始める)
    path: Path
        ファイル

    Returns
    ----------
    reason: str
        読めない理由と直し方 (file_reason と同じ形)
    """
    # HDF5 は名前だけで見分けて読むので, 名前を変えれば読める
    suffix = form_suffix(path)
    if suffix in HDF5_EXTENSIONS and name_suffix(path) != suffix:
        reason = (f"{name} は HDF5 の形式ですが、名前の終わりが違うので読めませ"
                  "ん。名前の終わりを .h5 に変えてから、選び直してください。")
        reason = reason if name else reason.lstrip()
    else:
        reason = file_reason(name, suffix)

    return reason


def name_suffix(path: Path) -> str:
    """
    ファイルの名前から形式を表す拡張子を返す関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    suffix: str
        小文字の点付きの拡張子 (圧縮した NIfTI は .nii.gz)
    """
    # .nii.gz は 2 つの拡張子で 1 つの形式
    if path.name.lower().endswith(".nii.gz"):
        suffix = ".nii.gz"
    else:
        suffix = path.suffix.lower()

    return suffix


def form_suffix(path: Path) -> str:
    """
    ファイルの形式を表す拡張子を, 名前と中身の目印から返す関数

    名前から理由の分かる形式なら名前の拡張子. 分からなければ, 先頭の
    目印 (DICOM, HDF5, SQLite) からその形式の拡張子を返す

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    suffix: str
        小文字の点付きの拡張子 (目印も無ければ名前の拡張子)
    """
    # 名前で分かれば中身を読まない
    suffix = name_suffix(path)
    if not file_reason("", suffix).startswith("の形式"):
        return suffix
    try:
        head = read_head(path, 132)
    except OSError:
        return suffix
    for start, magic, form in MAGIC_FORMS:
        if head[start:start + len(magic)] == magic:
            suffix = form
            break

    return suffix


def binary_pcd_reason(target: Path) -> Optional[str]:
    """
    バイナリの PCD のときの理由と直し方を返す関数

    Parameters
    ----------
    target: Path
        pcd のファイル

    Returns
    ----------
    reason: Optional[str]
        バイナリなら理由と直し方. ASCII か, 読めなければ None
    """
    # ヘッダーの DATA の行だけを見る
    if not binary_pcd(target):
        return None
    reason = (f"{target.name} はバイナリの PCD なので読めません (読めるのは"
              f" ASCII の PCD だけです)。{BINARY_PCD_FIX}")

    return reason


def head_lines(target: Path) -> Optional[list[str]]:
    """
    ファイルの先頭の, 空でない行を返す関数

    改行は LF, CRLF, CR のどれでも行を分ける (古い Mac の Excel が書く
    CR だけの CSV も読み込みは読めるため)

    Parameters
    ----------
    target: Path
        ファイル

    Returns
    ----------
    lines: Optional[list[str]]
        先頭 (HEAD_BYTES まで) の空でない行 (読めなければ None. 文字
        コードが分からない文字は置き換える)
    """
    # 行の区切りは splitlines (CR だけも区切る)
    try:
        with target.open("rb") as handle:
            head = handle.read(HEAD_BYTES)
    except OSError:
        return None
    text = head.decode("utf-8", errors="replace")
    lines = [line for line in text.splitlines() if line.strip()]

    return lines


def empty_table_reason(target: Path) -> Optional[str]:
    """
    区切りの表に, 見出しの後のデータの行が無いときの理由を返す関数

    読み込みは見出しだけの表も 0 行の表として読めるが, 後の段階で使えない
    ので, 確認では読めないとする

    Parameters
    ----------
    target: Path
        csv か tsv のファイル

    Returns
    ----------
    reason: Optional[str]
        データが 0 行なら理由と直し方. 1 行以上ある, 読めない, または
        ファイルが HEAD_BYTES より大きいときは None
    """
    # 空でない行が 1 行以下なら, 見出しだけかまったく空. ただし, ファイル
    # が HEAD_BYTES より大きいときは決めない (列の多い表は見出しの行だけで
    # HEAD_BYTES を超え, データの行が先頭に入らないため)
    lines = head_lines(target)
    if lines is None or len(lines) >= 2:
        return None
    try:
        if target.stat().st_size > HEAD_BYTES:
            return None
    except OSError:
        return None
    if not lines:
        reason = (f"{target.name} は空のファイルです。データを書いてから"
                  "選んでください。")
        return reason
    reason = (f"{target.name} のデータは 0 行です (見出しの行しかありません)。"
              "データの行を足してから選んでください。")

    return reason


def unused_notes(
    target: Path, files: list[Found], loader: str
) -> list[str]:
    """
    読めても黙って使わないものと, ラベルの付け方についての通知の文を
    返す関数

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ
    files: list[Found]
        中のファイル (調べた分)
    loader: str
        読み込みの名前

    Returns
    ----------
    notes: list[str]
        通知の文の並び (無ければ空)
    """
    # ラベルの付け方, 画像のフォルダに置いた表, 読む数の上限. データ
    # セット (dataset.yaml がある) は表を説明として持つので除く. 点群は, 一緒
    # に置いた表だけを伝える
    notes: list[str] = []
    if loader == "pointcloud" and target.is_dir() and not (
        target / "dataset.yaml"
    ).is_file():
        return cloud_notes(target, files)
    if loader != "image_folder" or not target.is_dir():
        return notes
    images = [file for file in files if file.depth <= IMAGE_LEVELS
              and file.path.suffix.lower() in IMAGE_EXTENSIONS]
    if not (target / "dataset.yaml").is_file():
        notes.extend(label_notes(target, files, images))
    if len(images) > MAX_FILES:
        limit = count_text(MAX_FILES)
        notes.append(
            f"画像が {limit}枚を超えるので、名前の順で先頭の {limit}枚だけを"
            "読みます。残りも使うなら、使わない画像を消すか別のフォルダに"
            f"移して、{limit}枚以下にしてから選び直してください。"
        )

    return notes


def label_notes(
    target: Path, files: list[Found], images: list[Found]
) -> list[str]:
    """
    画像のラベルの付け方と, 使わない表についての通知の文を返す関数

    読み込みと同じ順で決める. クラスのフォルダでラベルが決まればフォルダ,
    決まらず直下のラベルの表が 1 つならその表. 直下の正解の表
    (metadata_plan) は, 使っていない表に入れず, 列を足すことを通知する

    Parameters
    ----------
    target: Path
        画像のディレクトリ
    files: list[Found]
        中のファイル (調べた分)
    images: list[Found]
        中の画像 (読み込みが読む深さまで)

    Returns
    ----------
    notes: list[str]
        通知の文の並び (無ければ空)
    """
    # クラスのフォルダ, 次にラベルの表
    notes: list[str] = []
    paths = [file.path for file in images]
    labels, skipped = folder_classes(target, paths, splits=True)
    found = label_tables(target)
    used = found[0] if labels is None and len(found) == 1 else None
    if used is not None:
        notes.append(
            f"画像のラベルは、表 {used[0].name} の列 {used[1]} から"
            "付けます。表に無い画像と、ラベルが空の画像は読みません。"
        )
    elif skipped:
        notes.append(split_note(target, paths, labels, skipped))
    ignored = [table for table, _ in found] if labels is not None else []
    if ignored:
        notes.append(ignored_note(ignored, labels or []))

    # 正解の表 (metadata_plan) の列の, 画像ごとの行への追加の通知
    plan = metadata_plan(target)
    metadata = None if plan is None else plan["table"]
    if plan is not None:
        notes.append(columns_note(plan, "image"))
    tables = sorted(file.path for file in files
                    if file.path.suffix.lower() in TABLE_EXTENSIONS
                    and (used is None or file.path != used[0])
                    and file.path not in ignored
                    and file.path != metadata)
    if tables:
        notes.append(table_note(tables, labels is None and len(found) >= 2))

    return notes


def columns_note(plan: dict, kind: str) -> str:
    """
    正解の表の列を, 画像か点群の行に足して読むことの通知の文を返す関数

    Parameters
    ----------
    plan: dict
        表の読み方 (metadata_plan の結果)
    kind: str
        読むデータの種類 (image か pointcloud)

    Returns
    ----------
    note: str
        通知の文
    """
    # ラベルの列などのある表と点群の表では, どの列を足すかも書く
    noun = METADATA_KINDS[kind]["noun"]
    named = "" if not plan["optional"] else (
        f" ({'、'.join(plan['columns'][:5])}"
        f"{' など' if len(plan['columns']) > 5 else ''}) "
    )
    note = (
        f"表 {plan['table'].name} の列{named}を、{noun}ごとの行に足して読みま"
        f"す。列 file_name に書いた場所の{noun}と結び付けます。"
        + (renamed_text(plan["renamed"]) if plan["renamed"] else "")
    )

    return note


def cloud_notes(target: Path, files: list[Found]) -> list[str]:
    """
    点群と一緒に置いた表を読むか, 読まないならどう置けば読めるかの通知の文を返
    す関数

    Parameters
    ----------
    target: Path
        点群のディレクトリ
    files: list[Found]
        中のファイル (調べた分)

    Returns
    ----------
    notes: list[str]
        通知の文の並び (表が無ければ空)
    """
    # 列 label の名前が重なるかは, 読み込みと同じくクラスのフォルダで決まる
    clouds = [file.path for file in files
              if file.path.suffix.lower() in CLOUD_EXTENSIONS]
    plan = metadata_plan(
        target, "pointcloud",
        folder_classes(target, clouds, splits=True)[0] is not None
    )
    tables = sorted(
        file.path for file in files
        if file.path.suffix.lower() in TABLE_EXTENSIONS
        and (plan is None or file.path != plan["table"])
    )
    notes = [] if plan is None else [columns_note(plan, "pointcloud")]
    if tables and plan is None:
        notes.append(
            f"表のファイル {len(tables)} 個 ("
            f"{'、'.join(table.name for table in tables[:3])}"
            f"{' など' if len(tables) > 3 else ''}) は使っていません。点群ごと"
            "の数や文字の列を使うなら、列 file_name に点群の場所 (0001.ply な"
            "ど) を書いた表を、metadata.csv の名前で、選んだフォルダの直下に置"
            "いてください。"
        )

    return notes


def ignored_note(tables: list[Path], labels: list[str]) -> str:
    """
    クラスのフォルダでラベルが決まり, 直下のラベルの表を使わないことの
    通知の文を返す関数

    Parameters
    ----------
    tables: list[Path]
        使わないラベルの表 (1 つ以上)
    labels: list[str]
        画像ごとのクラス

    Returns
    ----------
    note: str
        通知の文
    """
    # 表とクラスの名前は 3 つまで並べる
    names = "、".join(table.name for table in tables[:3])
    classes = sorted(set(labels))
    shown = "、".join(classes[:3]) + (" など" if len(classes) > 3 else "")
    note = (f"表 {names} にはラベルの列がありますが、使っていません。"
            f"ラベルは、クラスごとのフォルダ ({shown}) の名前で付けます。"
            "表のラベルを使うなら、画像をクラスごとのフォルダに分けずに"
            "置いてから、選び直してください。")

    return note


def split_note(
    target: Path, paths: list[Path], labels: Optional[list[str]],
    skipped: list[str]
) -> str:
    """
    分割の名前のフォルダ (train, val など) をまとめて読むときの通知の文
    を返す関数

    Parameters
    ----------
    target: Path
        画像のディレクトリ
    paths: list[Path]
        中の画像 (読み込みが読む深さまで)
    labels: Optional[list[str]]
        画像ごとのクラス (決まらなければ None)
    skipped: list[str]
        飛ばした分割の名前 (1 つ以上)

    Returns
    ----------
    note: str
        通知の文
    """
    # クラスが決まれば, まとめて読むこと
    names = "、".join(skipped)
    if labels is not None:
        note = (f"{names} のフォルダの画像をまとめて読み、その下のフォルダの"
                "名前をクラスにします。前処理では、フォルダの分け方をそのまま"
                "使うことも、分け直すこともできます。")
        return note

    # 決まらなければ, 直接の画像がある分割と, クラスのフォルダがある分割
    flat, classed = split_kinds(target, paths, skipped)
    if flat and classed:
        note = (f"{'、'.join(flat)} のフォルダには、クラスごとのフォルダに"
                "分けていない画像があるので、ラベルを付けられません。")
        if len(classed) >= 2:
            note += (f"{'、'.join(classed)} のどれか 1 つのフォルダを選び"
                     "直すと、その下のフォルダの名前をクラスにします。ほかの"
                     "フォルダの画像は読みません。")
        else:
            note += (f"{classed[0]} のフォルダを選び直すと、その下のフォルダの"
                     "名前をクラスにします。")
    else:
        note = (f"{names} のフォルダの画像をまとめて読みます。クラスにできる"
                "フォルダが無いので、ラベルは付きません。")

    return note


def split_kinds(
    target: Path, paths: list[Path], skipped: list[str]
) -> tuple[list[str], list[str]]:
    """
    分割のフォルダを, 直接の画像があるものと, 下のクラスのフォルダが 2 つ
    以上あるものに分ける関数

    Parameters
    ----------
    target: Path
        画像のディレクトリ
    paths: list[Path]
        中の画像
    skipped: list[str]
        分割の名前

    Returns
    ----------
    kinds: tuple[list[str], list[str]]
        直接の画像がある分割と, クラスのフォルダがある分割 (名前の順)
    """
    # 分割の名前の次の段を見る
    flat: set[str] = set()
    below: dict[str, set[str]] = {}
    for path in paths:
        folders = path.relative_to(target).parts[:-1]
        for index, name in enumerate(folders):
            if name in skipped:
                if index + 1 == len(folders):
                    flat.add(name)
                else:
                    below.setdefault(name, set()).add(folders[index + 1])
                break
    classed = sorted(name for name, inner in below.items()
                     if name not in flat and len(inner) >= 2)
    kinds = (sorted(flat), classed)

    return kinds


def table_note(tables: list[Path], several: bool = False) -> str:
    """
    画像のフォルダに置いた表を使わないことの通知の文を返す関数

    ラベルの付け方の案内は, ラベルの表に見えるとき (名前に label を
    含むか, 見出しにファイルの列とラベルの列がある) だけ足す (関係の
    無い表に出すと, 読む人が迷うため)

    Parameters
    ----------
    tables: list[Path]
        表のファイル
    several: bool = False
        直下にラベルの表が 2 つ以上あり, どれも使わないか

    Returns
    ----------
    note: str
        通知の文
    """
    # 名前は 3 つまで並べる
    names = "、".join(table.name for table in tables[:3])
    more = " など" if len(tables) > 3 else ""
    note = f"表のファイル {len(tables)} 個 ({names}{more}) は使っていません。"
    if several:
        note += ("ラベルの表は、選んだフォルダの直下に 1 つだけ置いてから、"
                 "選び直してください。")
    elif any(looks_like_labels(table) for table in tables[:20]):
        note += ("画像のラベルは、クラスごとのフォルダ (cat、dog など) に"
                 "分けると付きます。ファイルの列とラベルの列 (label、class "
                 "など) を持つ CSV を、選んだフォルダの直下に置いても"
                 "付きます。")

    return note


def looks_like_labels(table: Path) -> bool:
    """
    表がラベルの表に見えるかを返す関数

    Parameters
    ----------
    table: Path
        表のファイル

    Returns
    ----------
    labels: bool
        名前に label を含むか, csv か tsv の見出しにファイルの列とラベルの
        列があるか
    """
    # 名前, 次に見出しの列の名前
    if "label" in table.name.lower():
        return True
    if table.suffix.lower() not in LINE_TABLE_EXTENSIONS:
        return False
    lines = head_lines(table)
    if not lines:
        return False
    delimiter = "\t" if table.suffix.lower() == ".tsv" else ","
    header = next(csv.reader(io.StringIO(lines[0]), delimiter=delimiter), [])
    columns = {column.strip().lower() for column in header}
    labels = bool(columns & set(FILE_COLUMNS)) and bool(
        columns & set(LABEL_COLUMNS)
    )

    return labels


def count_text(count: int) -> str:
    """
    数を画面の言い方 (1 万で割り切れれば「10 万 」, それ以外は桁区切り)
    にする関数

    Parameters
    ----------
    count: int
        数

    Returns
    ----------
    text: str
        後ろに単位を続ける形 (末尾に空白を付ける)
    """
    # 万の単位
    if count % 10_000 == 0:
        text = f"{count // 10_000} 万"
    else:
        text = f"{count:,} "

    return text
