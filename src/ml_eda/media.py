import csv
import hashlib
import io
import logging
import os
import re
import struct
import unicodedata
from collections.abc import Iterable, Iterator
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
import pandas as pd

from ml_eda.data import Data
from ml_eda.frames import (
    DEPTH_LAST, depth_millimeters, frame_of, read_cell, read_video,
    video_header
)
from ml_eda.loaders import (
    FOLLOW_LINKS_HELP, Loader, check_inside, encoding_of, error_reason,
    guess_encoding, option_flag, outside_message, points_outside, read_head,
    register_loader
)
from ml_eda.itemprep import picture_of
from ml_eda.names import SPLIT_METHOD_NAMES, quoted_step

# 開発者向けのログ (読めなかった元の例外を残す)
LOGGER = logging.getLogger(__name__)

# 画像の拡張子
IMAGE_EXTENSIONS = (
    ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"
)

# 画素の数が明るさとは限らない, 1 色の 16 ビットと浮動小数の画像のモード (Pillow
# の名前の始まり)
NUMBER_MODES = ("I", "F")

# 点群の拡張子
POINT_EXTENSIONS = (".ply", ".pcd", ".xyz", ".pts", ".npy")

# ディレクトリから点群として集める拡張子 (.npy は数値の配列として読む)
CLOUD_EXTENSIONS = (".ply", ".pcd", ".xyz", ".pts")

# 点群のファイルの中の, 色と法線の列の名前
COLOR_KEYS = (("red", "green", "blue"), ("r", "g", "b"))
NORMAL_KEYS = (("nx", "ny", "nz"), ("normal_x", "normal_y", "normal_z"))

# バイナリの PCD の直し方 (画面の文)
BINARY_PCD_FIX = (
    "CloudCompare などで開いて、PLY か ASCII の PCD で保存してから選び直して"
    "ください。"
)

# PCD のヘッダーを探す大きさ (DATA の行はこの中にある)
PCD_HEADER_BYTES = 4096

# 1 つのディレクトリから読むファイルの上限
MAX_FILES = 100_000

# 画像を探す深さ (選んだフォルダの直下が 1)
IMAGE_LEVELS = 6

# 中に入らないディレクトリ (隠しの名前は別に除く. 道具が作る大きな
# ディレクトリで, データではないもの)
SKIP_DIRS = ("node_modules", "__pycache__")

# 分割の名前 (小文字にして比べる. 画像, 音声, 点群と配列の, クラスの段を決めるとき
# に飛ばす)
SPLIT_NAMES = ("train", "training", "val", "valid", "validation", "test",
               "testing", "dev")

# 音声と点群の, 分割のフォルダの名前を入れる表の列
FOLDER_SPLIT = "folder_split"

# ラベルの表の拡張子 (選んだフォルダの直下に置いたものだけを使う)
LABEL_TABLE_EXTENSIONS = (".csv", ".tsv")

# 1 件ごとの数値の配列の拡張子
ARRAY_SUFFIX = ".npy"

# ラベルの列の名前 (小文字にして比べる. 先にあるものを使う)
LABEL_COLUMNS = ("label", "labels", "class", "category", "target", "tag")

# 先頭の行を読む大きさ (ラベルの表の見出しを見るため)
HEADER_BYTES = 1 << 16

# 通知の文に挙げる例の数
EXAMPLES = 3

# 正解の表の名前 (読むディレクトリの直下に置く. Hugging Face の
# audiofolder と同じ置き方)
METADATA_TABLE = "metadata.csv"

# 正解の表の, 読むディレクトリからのファイルの場所の列
METADATA_FILE = "file_name"

# 正解の表を読む種類ごとの, 文に書く件の呼び方, 場所の例, 場所の列,
# 読み込みが作る列 (表の列と重なれば止める. 画像と点群では, 表の列の名前の後
# ろに _ を付けて読む. label はクラスのフォルダで作ったときだけ重なりとし, 平
# らなフォルダでは表の label をラベルに使う), 気付きのコード
METADATA_KINDS = {
    "audio": {
        "noun": "音声", "example": "0001.wav", "column": "path",
        "made": ("path", "sample_rate", "channels", "bits", "format",
                 "frames", "duration", "bytes", "error"),
        "unlisted": "unlisted_audio", "missing": "missing_audio",
    },
    "text": {
        "noun": "ファイル", "example": "0001.txt", "column": "file",
        "made": ("text", "file", "error", "length", "words"),
        "unlisted": "unlisted_texts", "missing": "missing_texts",
    },
    "image": {
        "noun": "画像", "example": "0001.png", "column": "path",
        "made": ("path", "width", "height", "channels", "mode", "format",
                 "bytes", "digest", "error"),
        "unlisted": "unlisted_images", "missing": "missing_images",
    },
    "pointcloud": {
        "noun": "点群", "example": "0001.ply", "column": "path",
        "made": ("path", "points", "x_min", "x_max", "x_extent", "y_min",
                 "y_max", "y_extent", "z_min", "z_max", "z_extent",
                 "center_x", "center_y", "center_z", "has_color",
                 "has_normal", "invalid_points", "error"),
        "unlisted": "unlisted_clouds", "missing": "missing_clouds",
    },
    "array": {
        "noun": "配列", "example": "inputs/0001.npy", "column": "path",
        "made": ("path", "target", "min", "max", "mean", "target_min",
                 "target_max", "target_mean"),
        "unlisted": "unlisted_arrays", "missing": "missing_arrays",
    },
}

# 読み込みの設定 folders の説明 (画像と音声)
FOLDERS_HELP = (
    "フォルダの分け方 (既定 class。class はフォルダの名前をクラスにする。pair "
    "は、blur/001.png と sharp/001.png のように名前の 1 か所だけが違うファイル"
    "を組にし、片方を 1 件ずつのデータ、もう片方をその相手にする。image/001.png "
    "と audio/001.wav のような画像と音声の組や、画像と点群の組も同じ。"
    "pair_all は、left/001.png と right/001.png の組に cloud/001.ply も並ぶとき"
    "に、種類の違う相手も全て足す。pair_folder はフォルダの名前、pair_file はファイルの名前だけを、違う所とみ"
    "なす)"
)

# 種類ごとの写真の数の下限 (索引と問いの両方に 1 枚ずつ配れる数)
SPARSE_CLASS = 2

# 文として読む 1 ファイルの上限 (バイト)
MAX_TEXT_BYTES = 1 << 20

# データの説明を書いたファイルの名前 (小文字にして, 拡張子を除いて比べる.
# README_ja や LICENSE-MIT のように, 後ろに言葉が付いてもよい. 番号の付いた
# citation_001 はデータとみる)
README_NAME = re.compile(
    r"(readme|licen[sc]e|citation|changelog|requirements)([._ -][a-z]+)*"
    "|説明|はじめに|(最初に)?お読みください"
)

# 1 件ごとのフォルダに置く, 記録や設定のファイル (log.txt, config.yaml など) の
# 拡張子
NOTE_SUFFIXES = (".txt", ".md", ".log", ".json", ".yaml", ".yml", ".toml",
                 ".ini", ".cfg")

# 文のファイルの方が少ないか, 記録に見えるフォルダを, 文として読む確率. 写真や配列と
# して読めれば, そちらを先にする
NOTED_SCORE = 0.2


def list_files(
    root: Path, extensions: tuple, levels: int = 2
) -> list[Path]:
    """
    ディレクトリの下 (既定は 2 階層まで) の, 拡張子の合うファイルを並べる
    関数

    Parameters
    ----------
    root: Path
        ディレクトリ
    extensions: tuple
        拡張子 (小文字, 点付き)
    levels: int = 2
        探す深さ (直下が 1. 画像は IMAGE_LEVELS)

    Returns
    ----------
    files: list[Path]
        名前の順のファイル (隠しファイルを除く, 上限まで)
    """
    # 直下と, 下のディレクトリ (クラスごとのフォルダなど) を探す. 隠しの
    # 判定は root より下の名前だけで行う. 数十万のファイルでも速く並べる
    # ため, os.scandir の項目の種類 (リンクは指す先) で見分ける
    # 並びは Path の比べ方 (root からの名前の組の順) と同じにする
    found = []
    for entry, parts in scan_levels(root, levels):
        if os.path.splitext(entry.name)[1].lower() in extensions and (
            entry_is_file(entry)
        ):
            found.append((parts, entry.path))
    found.sort()
    files = [Path(path) for _, path in found[:MAX_FILES]]

    return files


def scan_levels(
    root: Path, levels: int
) -> Iterator[tuple[os.DirEntry, tuple[str, ...]]]:
    """
    ディレクトリの下の, 決めた深さまでの隠しでない項目を返す関数

    Parameters
    ----------
    root: Path
        ディレクトリ
    levels: int
        返す深さ (直下が 1)

    Returns
    ----------
    entries: Iterator[tuple[os.DirEntry, tuple[str, ...]]]
        項目と, root からの名前の組 (読めないディレクトリと, 道具の
        ディレクトリ (node_modules など) の中は飛ばす)
    """
    # 入ったディレクトリは (st_dev, st_ino) で覚え, 二度入らない (リンクの
    # 輪で同じ画像を何度も読まないため)
    seen = {folder_key(str(root))}
    pending: list[tuple[str, tuple[str, ...]]] = [(str(root), ())]
    while pending:
        folder, parents = pending.pop()
        for entry in scan_dir(folder):
            parts = parents + (entry.name,)
            yield entry, parts
            if len(parts) < levels and entry.name not in SKIP_DIRS and (
                entry_is_dir(entry)
            ):
                key = folder_key(entry.path)
                if key is not None and key in seen:
                    continue
                seen.add(key)
                pending.append((entry.path, parts))


def folder_key(path: str) -> Optional[tuple[int, int]]:
    """
    ディレクトリ (リンクは指す先) を見分ける組を返す関数

    Parameters
    ----------
    path: str
        ディレクトリ

    Returns
    ----------
    key: Optional[tuple[int, int]]
        (st_dev, st_ino) (調べられなければ None)
    """
    # 権限の無いディレクトリなどは見分けない
    try:
        info = os.stat(path)
    except OSError:
        return None
    key = (info.st_dev, info.st_ino)

    return key


def scan_dir(path: str) -> list[os.DirEntry]:
    """
    ディレクトリの隠しでない項目を並べる関数 (読めなければ空)

    Parameters
    ----------
    path: str
        ディレクトリ

    Returns
    ----------
    entries: list[os.DirEntry]
        項目
    """
    # 権限の無いディレクトリは飛ばす
    try:
        with os.scandir(path) as found:
            entries = [entry for entry in found
                       if not entry.name.startswith(".")]
    except OSError:
        entries = []

    return entries


def entry_is_file(entry: os.DirEntry) -> bool:
    """
    項目がファイル (リンクは指す先) かを返す関数 (調べられなければ False)

    Parameters
    ----------
    entry: os.DirEntry
        項目

    Returns
    ----------
    is_file: bool
        ファイルか
    """
    # 壊れたリンクや権限の無い項目は数えない
    try:
        is_file = entry.is_file()
    except OSError:
        is_file = False

    return is_file


def entry_is_dir(entry: os.DirEntry) -> bool:
    """
    項目がディレクトリ (リンクは指す先) かを返す関数 (調べられなければ
    False)

    Parameters
    ----------
    entry: os.DirEntry
        項目

    Returns
    ----------
    is_dir: bool
        ディレクトリか
    """
    # 壊れたリンクや権限の無い項目はたどらない
    try:
        is_dir = entry.is_dir()
    except OSError:
        is_dir = False

    return is_dir


def link_base(path: Path, options: dict) -> Optional[Path]:
    """
    外を指すリンクを確かめるときのルートを返す関数

    Parameters
    ----------
    path: Path
        渡した場所 (絶対パス)
    options: dict
        読み込みの設定 (follow_links)

    Returns
    ----------
    base: Optional[Path]
        渡したディレクトリ. ファイル 1 つか, follow_links が true なら None
        (確かめない)
    """
    # 渡したもの自体 (ファイル 1 つも) は信頼する
    base: Optional[Path] = path if path.is_dir() and not option_flag(
        options, "follow_links", False
    ) else None

    return base


def labels_of(
    root: Path, files: list[Path], splits: bool = False
) -> Optional[list[str]]:
    """
    クラスごとのフォルダの形なら, フォルダの名前をラベルにする関数

    Parameters
    ----------
    root: Path
        ディレクトリ
    files: list[Path]
        ファイル
    splits: bool = False
        分割の名前 (train, val など) だけが並ぶ段を飛ばすか (文では飛ばさない)

    Returns
    ----------
    labels: Optional[list[str]]
        ファイルごとのラベル, クラスのフォルダが決まらなければ None
    """
    # クラスの段と, 飛ばした分割の名前
    labels, _ = folder_classes(root, files, splits)

    return labels


def folder_classes(
    root: Path, files: list[Path], splits: bool = False
) -> tuple[Optional[list[str]], list[str]]:
    """
    ファイルの場所から, クラスの名前にするフォルダの段を決める関数

    全てのファイルに共通する上のフォルダを除き (splits なら, 分割の名前
    だけが並ぶ段も除き), 残った最初の段のフォルダの名前をクラスにする.
    その段にファイルがあるか, クラスが 1 つなら, クラスは無い

    Parameters
    ----------
    root: Path
        ディレクトリ
    files: list[Path]
        ファイル
    splits: bool = False
        分割の名前 (train, val など) だけが並ぶ段を飛ばすか

    Returns
    ----------
    found: tuple[Optional[list[str]], list[str]]
        ファイルごとのクラス (決まらなければ None) と, 飛ばした分割の
        名前 (名前の順)
    """
    # 段を上から 1 つずつ見る (images/ だけのフォルダはクラスにしない)
    folders = [path.relative_to(root).parts[:-1] for path in files]
    skipped: set[str] = set()
    level = 0
    while folders:
        if any(len(folder) <= level for folder in folders):
            return None, sorted(skipped)
        names = {folder[level] for folder in folders}
        if len(names) == 1:
            level += 1
        elif splits and all(name.lower() in SPLIT_NAMES for name in names):
            skipped |= names
            level += 1
        else:
            labels = [folder[level] for folder in folders]
            return labels, sorted(skipped)

    return None, sorted(skipped)


def has_classes(labels: Optional[list[str]]) -> bool:
    """
    フォルダの名前を, クラスとみなせるかを返す関数

    Parameters
    ----------
    labels: Optional[list[str]]
        件ごとのフォルダの名前 (labels_of の結果)

    Returns
    ----------
    found: bool
        2 件以上に付いた名前があれば True. room00/scan.ply のように 1 つのフォルダ
        に 1 件ずつなら, 件の名前とみて False
    """
    found = labels is not None and len(set(labels)) < len(labels)

    return found


def split_levels(places: Iterable[str]) -> list[tuple[str, ...]]:
    """
    フォルダの段のうち, 分割の名前だけが並ぶものを返す関数

    Parameters
    ----------
    places: Iterable[str]
        件ごとの, 読むディレクトリからの場所

    Returns
    ----------
    levels: list[tuple[str, ...]]
        上の段から順の, 件ごとのフォルダの名前 (SPLIT_NAMES. 1 種類だけの段も入れ
        る. 浅い所に置いた件があれば, それより深い段は見ない)
    """
    folders = [place.split("/")[:-1] for place in places]
    levels = [level for level in zip(*folders)
              if all(name.lower() in SPLIT_NAMES for name in level)]

    return levels


def attach_splits(
    frame: pd.DataFrame, names: Optional[list[str]] = None
) -> tuple[pd.DataFrame, dict]:
    """
    学習用とテスト用などに分けたフォルダの名前を, 表の列に足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        1 行が 1 件の表 (列 path に, 読むディレクトリからの場所)
    names: Optional[list[str]] = None
        行ごとの分割の名前 (ファイルの名前で分けてあるときに渡す. 省くと, path の
        フォルダから決める)

    Returns
    ----------
    attached: tuple[pd.DataFrame, dict]
        列を足した表と, 読み込みの記録に足す項目 (folder_split に, 列の名前 column
        と, フォルダの名前から件の数 counts). 名前は, 分割の名前 (SPLIT_NAMES) だけ
        が 2 種類以上並ぶ最初の段のもので, クラスのフォルダの上でも下でもよい. その
        ような段が無ければ, 元の表と空の辞書
    """
    # 列の名前の部品は, この部品を使う側なので使うときに読む
    from ml_eda.paired import free_column

    levels = split_levels(frame["path"] if names is None else [
        f"{name}/" for name in names
    ])
    found = [level for level in levels if len(set(level)) > 1]
    if not found:
        return frame, {}
    names = [*found[0]]
    column = free_column(FOLDER_SPLIT, {*frame.columns})
    counts = {name: names.count(name) for name in dict.fromkeys(names)}
    attached = frame.assign(**{column: names}), {
        "folder_split": {"column": column, "counts": counts}
    }

    return attached


def split_advice(what: str, column: str) -> str:
    """
    分け方の名前を入れた列と, その使い方の文を返す関数

    Parameters
    ----------
    what: str
        列に入れたもの (フォルダの名前など)
    column: str
        列の名前

    Returns
    ----------
    advice: str
        列の名前と, 書き出しの分割で選ぶものの文
    """
    advice = (
        f"{what}は、列「{column}」に入れました。分割の方法を"
        f"「{SPLIT_METHOD_NAMES['given']}」にして、この列を選ぶと、同じ分け方で"
        "書き出せます。"
    )

    return advice


def split_folder_findings(source: dict, kind: str) -> list[dict]:
    """
    学習用とテスト用などに分けたフォルダを, まとめて読んだことの気付きを返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)
    kind: str
        データの種類 (METADATA_KINDS のキー)

    Returns
    ----------
    findings: list[dict]
        folder_splits の気付き (分けていなければ空)
    """
    record = source.get("folder_split")
    if record is None:
        return []
    shown = "、".join(f"{name} が {count:,} 個"
                     for name, count in record["counts"].items())
    findings = [{
        "severity": "info", "code": "folder_splits",
        "message": (
            f"フォルダに分けてある{METADATA_KINDS[kind]['noun']}を、まとめて読みま"
            f"した ({shown})。"
            f"{split_advice('フォルダの名前', record['column'])}"
        ),
        "columns": [record["column"]],
    }]

    return findings


def table_header(table: Path) -> list[str]:
    """
    csv か tsv の表の, 列の名前の行を返す関数

    Parameters
    ----------
    table: Path
        表のファイル

    Returns
    ----------
    header: list[str]
        前後の空白を除いた列の名前 (読めなければ空)
    """
    # 先頭だけを読み, 文字コードは推定する
    try:
        head = read_head(table, HEADER_BYTES)
    except OSError:
        return []
    text = head.decode(guess_encoding(head), errors="replace")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    delimiter = "\t" if table.suffix.lower() == ".tsv" else ","
    row = next(csv.reader(io.StringIO(lines[0]), delimiter=delimiter), [])
    header = [name.strip().lstrip("\ufeff").strip() for name in row]

    return header


def label_column(header: list[str]) -> Optional[str]:
    """
    列の名前から, ラベルの列を返す関数

    Parameters
    ----------
    header: list[str]
        列の名前

    Returns
    ----------
    column: Optional[str]
        ラベルの列 (LABEL_COLUMNS の先にある名前を使う). 列が 2 つ未満か,
        ラベルの列が無ければ None
    """
    # ファイルの列が要るので, 2 列以上
    if len(header) < 2:
        return None
    lowered = [name.lower() for name in header]
    for name in LABEL_COLUMNS:
        if name in lowered:
            column = header[lowered.index(name)]
            return column

    return None


def head_rows(table: Path) -> list[list[str]]:
    """
    csv か tsv の表の, 先頭の分の行を返す関数

    Parameters
    ----------
    table: Path
        表のファイル

    Returns
    ----------
    rows: list[list[str]]
        列の名前の行を除いた行 (値は文字)
    """
    # 先頭の分だけを読む. 途中で切れた最後の行は見ない
    head = read_head(table, HEADER_BYTES)
    text = head.decode(guess_encoding(head), errors="replace")
    delimiter = "\t" if table.suffix.lower() == ".tsv" else ","
    lines = [line for line in text.splitlines() if line.strip()]
    if len(head) == HEADER_BYTES and len(lines) > 2:
        lines = lines[:-1]
    rows = list(csv.reader(lines[1:], delimiter=delimiter))

    return rows


def value_label(table: Path, header: list[str]) -> Optional[str]:
    """
    表のラベルの列を, .npy か画像の場所を書いた列を除いて返す関数

    Parameters
    ----------
    table: Path
        表のファイル
    header: list[str]
        列の名前 (table_header)

    Returns
    ----------
    column: Optional[str]
        ラベルの列 (無ければ None). target などの名前でも, 値が全て数値の配列か
        画像の場所なら, ラベルではない
    """
    if label_column(header) is None:
        return None

    rows = head_rows(table)
    names = []
    for index, name in enumerate(header):
        values = [row[index].strip().lower() for row in rows
                  if len(row) > index and row[index].strip()]
        places = bool(values) and any(
            all(value.endswith(tails) for value in values)
            for tails in (ARRAY_SUFFIX, IMAGE_EXTENSIONS)
        )
        names.append("" if places else name)
    column = label_column(names)

    return column


def label_tables(root: Path) -> list[tuple[Path, str]]:
    """
    選んだフォルダの直下にある, ラベルの表に見える csv と tsv を並べる関数

    Parameters
    ----------
    root: Path
        画像のディレクトリ

    Returns
    ----------
    tables: list[tuple[Path, str]]
        名前の順の, 表とラベルの列の組. 書き出したデータセット
        (dataset.yaml がある) では空
    """
    # データセットは表を説明として持つので除く
    if (root / "dataset.yaml").is_file():
        return []
    tables = []
    for entry in sorted(scan_dir(str(root)), key=lambda item: item.name):
        if os.path.splitext(entry.name)[1].lower() not in (
            LABEL_TABLE_EXTENSIONS
        ) or not entry_is_file(entry):
            continue
        table = Path(entry.path)
        column = value_label(table, table_header(table))
        if column is not None:
            tables.append((table, column))

    return tables


def metadata_plan(
    root: Path, kind: str = "image", classes: bool = False
) -> Optional[dict]:
    """
    画像か点群のフォルダの直下の metadata.csv を, 正解の表として読むかと, 読み
    方を決める関数

    画像のラベルの列 (LABEL_COLUMNS) は, ラベルの付け方とは別に, 値が数なら数
    の列としても読む

    Parameters
    ----------
    root: Path
        画像か点群のディレクトリ
    kind: str = "image"
        読むデータの種類 (image か pointcloud)
    classes: bool = False
        クラスのフォルダから列 label を作ったか (点群で使う)

    Returns
    ----------
    plan: Optional[dict]
        読み方. table (metadata.csv の場所), columns (足す列. 表での名前),
        dropped (足さない列), renamed (表での名前から, 読む名前. 読み込みが
        作る列と重なる名前の後ろに _ を付ける), optional (読めなくても止めない
        か. 点群の表と, ラベルの列か重なる名前の列がある表なら True). 表が無い, 列
        file_name が無い, 書き出したデータセット (dataset.yaml がある) の場合
        と, ラベルの列の他に足す列が無い場合と, 点群で足す列が無い場合は None
    """
    # 表の先頭だけで決める (読む前の確認でも同じ判定をするため)
    table = root / METADATA_TABLE
    if (root / "dataset.yaml").is_file() or not table.is_file():
        return None
    header = table_header(table)
    if METADATA_FILE not in header:
        return None

    # 文字のラベルの列は, ラベルに使うだけ (点群のラベルは表から付けない)
    label = value_label(table, header) if kind == "image" else None
    dropped = [] if label is None or is_number_column(table, label) else [
        label
    ]
    columns = [name for name in header
               if name and name not in (METADATA_FILE, *dropped)]
    if not columns and (label is not None or kind == "pointcloud"):
        return None

    # ラベルの列の名前が label なら, 読み込みが作る列 label と重なる. ラベルを付け
    # ない推論の読み方でも, 同じ名前にする
    made = METADATA_KINDS[kind]["made"]
    renamed: dict[str, str] = {}
    for name in columns:
        if name in made or name == "label" and (classes or label == name):
            other = f"{name}_"
            while other in header:
                other += "_"
            renamed[name] = other
    # 点群は表が無くても使えるので, 表を読めないだけでは止めない
    plan = {"table": table, "columns": columns, "dropped": dropped,
            "renamed": renamed,
            "optional": (kind == "pointcloud" or label is not None
                         or bool(renamed))}

    return plan


def is_number_column(table: Path, column: str) -> bool:
    """
    表の列の値が, 全て数かを返す関数

    Parameters
    ----------
    table: Path
        表のファイル
    column: str
        列の名前

    Returns
    ----------
    numeric: bool
        空でない値が 1 つ以上あり, 全て数なら True (表の先頭の分で決める)
    """
    index = table_header(table).index(column)
    values = pd.Series([row[index].strip() for row in head_rows(table)
                        if len(row) > index and row[index].strip()])
    numeric = len(values) > 0 and bool(
        pd.to_numeric(values, errors="coerce").notna().all()
    )

    return numeric


def read_planned(
    plan: dict, root: Path, files: list[Path], base: Optional[Path],
    kind: str = "image"
) -> tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    画像か点群のフォルダの直下の正解の表を, 読み方のとおりに読む関数

    Parameters
    ----------
    plan: dict
        読み方 (metadata_plan の結果)
    root: Path
        画像か点群のディレクトリ
    files: list[Path]
        画像か点群のファイル
    base: Optional[Path]
        リンクが中を指すかを見る起点 (外も読むなら None)
    kind: str = "image"
        読むデータの種類 (image か pointcloud)

    Returns
    ----------
    read: tuple[Optional[pd.DataFrame], Optional[str]]
        正解の表 (名前を替えた後) と, 読まない理由の文 (読めれば None)

    Raises
    ----------
    ValueError
        表を使えない場合 (読めなくても止めない表では, 理由の文を返す)
    """
    try:
        check_inside(base, plan["table"], METADATA_TABLE)
        table = read_metadata(plan["table"], kind)
        if plan["optional"]:
            # ファイルとの結び付け方は, ラベルの表と同じ (拡張子の無い名前も当てる)
            keys = file_keys(root, files)
            places = [find_file(keys, value)
                      for value in table[METADATA_FILE].fillna("")]
            table[METADATA_FILE] = [
                value if index < 0 else
                files[index].relative_to(root).as_posix()
                for value, index in zip(table[METADATA_FILE], places)
            ]
            check_doubled(table, kind)
    except ValueError as error:
        if not plan["optional"]:
            raise
        return None, str(error)
    table = table.drop(columns=plan["dropped"]).rename(
        columns=plan["renamed"]
    )

    return table, None


def file_keys(root: Path, files: list[Path]) -> list[dict[str, int]]:
    """
    表のファイルの列の値から画像か点群を引く辞書を作る関数

    Parameters
    ----------
    root: Path
        画像か点群のディレクトリ
    files: list[Path]
        画像か点群のファイル

    Returns
    ----------
    keys: list[dict[str, int]]
        選んだフォルダからの場所, ファイルの名前, 拡張子を除いた名前の
        順の辞書 (値は files の番号. 2 つ以上に当たる名前は -1)
    """
    # 名前と拡張子を除いた名前は, 別のフォルダに同じ名前があると決まらない
    keys: list[dict[str, int]] = [{}, {}, {}]
    for index, file in enumerate(files):
        place = file.relative_to(root).as_posix()
        for key, value in zip(keys, (place, file.name, file.stem)):
            key[value] = -1 if value in key else index

    return keys


def find_file(keys: list[dict[str, int]], value: str) -> int:
    """
    表のファイルの列の 1 つの値に当たる画像か点群の番号を返す関数

    Parameters
    ----------
    keys: list[dict[str, int]]
        file_keys の辞書
    value: str
        ファイルの列の値

    Returns
    ----------
    index: int
        files の番号 (当たらないか, 2 つ以上に当たれば -1)
    """
    # 区切りを / にそろえ, 先頭の ./ を除く. 場所, 名前の順に引く
    value = value.strip().replace("\\", "/")
    while value.startswith("./"):
        value = value[2:]
    for key in keys:
        if value in key:
            return key[value]

    return -1


def table_labels(
    root: Path, files: list[Path], table: Path, column: str
) -> tuple[list[Path], list[str], dict]:
    """
    ラベルの表で, 画像にラベルを付ける関数

    Parameters
    ----------
    root: Path
        画像のディレクトリ
    files: list[Path]
        画像
    table: Path
        ラベルの表
    column: str
        ラベルの列

    Returns
    ----------
    labeled: tuple[list[Path], list[str], dict]
        ラベルの付いた画像 (files の順), そのラベル, 表の記録 (table,
        file_column, label_column, unlisted, missing, missing_examples)

    Raises
    ----------
    ValueError
        表を読めない場合, どの列も画像と合わない場合, 合った画像の
        ラベルが全て空の場合
    """
    # 全ての値を文字で読む (0001 などの先頭の 0 を残す)
    try:
        encoding = encoding_of(table.read_bytes())
        sep = "\t" if table.suffix.lower() == ".tsv" else ","
        frame = pd.read_csv(table, sep=sep, dtype=str, encoding=encoding,
                            keep_default_na=False)
    except Exception as error:
        raise ValueError(
            f"ラベルの表 {table.name} を読めません ({error_reason(error)})。"
            "表を CSV で保存し直してから、選び直してください。"
        ) from error
    frame.columns = [str(name).strip().lstrip("\ufeff").strip()
                     for name in frame.columns]

    # ファイルの列は, ラベルの列の他で, 画像に最も多く当たる列
    keys = file_keys(root, files)
    found: dict[str, list[int]] = {}
    for name in frame.columns:
        if name != column:
            found[name] = [find_file(keys, str(value))
                           for value in frame[name]]
    hits = {name: sum(index >= 0 for index in indexes)
            for name, indexes in found.items()}
    best = max(hits, key=lambda name: hits[name]) if hits else None
    if best is None or hits[best] == 0:
        raise ValueError(
            f"ラベルの表 {table.name} のどの列も、画像のファイルの名前と"
            "合いません。表の 1 つの列に、画像のファイルの名前 (0001.png "
            "など) か、選んだフォルダからの場所 (images/0001.png など) を"
            "書いてから、選び直してください。"
        )

    # 同じ画像の行は先の行を使う. ラベルが空の行は付けない
    labels: dict[int, str] = {}
    missing = []
    values = frame[column].astype(str).str.strip().tolist()
    for row, (value, index) in enumerate(zip(frame[best], found[best])):
        if index < 0:
            missing.append(str(value).strip())
        elif index not in labels and values[row]:
            labels[index] = values[row]
    if not labels:
        raise ValueError(
            f"ラベルの表 {table.name} の列 {column} が、画像に当たる行で"
            f"全て空です。列 {column} にラベルを書いてから、選び直して"
            "ください。"
        )
    order = sorted(labels)
    record = {
        "table": table.name, "file_column": best, "label_column": column,
        "unlisted": len(files) - len(order), "missing": len(missing),
        "missing_examples": missing[:EXAMPLES],
    }
    labeled = ([files[index] for index in order],
               [labels[index] for index in order], record)

    return labeled


def is_readme(name: str) -> bool:
    """
    データの説明を書いたファイル (README.txt, LICENSE など) の名前かを返す関数

    Parameters
    ----------
    name: str
        ファイルの名前

    Returns
    ----------
    readme: bool
        説明のファイルなら True
    """
    # ファイルシステムによっては, 濁点が分かれた字で返る
    stem = Path(unicodedata.normalize("NFC", name)).stem.lower()
    readme = README_NAME.fullmatch(stem) is not None

    return readme


def text_files(path: Path) -> list[Path]:
    """
    1 つを 1 件の文として読むファイルを並べる関数

    Parameters
    ----------
    path: Path
        ディレクトリ

    Returns
    ----------
    files: list[Path]
        .txt のファイル (説明のファイルは除く. それしか無ければ, 全て)
    """
    every = list_files(path, (".txt",))
    files = [file for file in every if not is_readme(file.name)] or every

    return files


def count_files(path: Path, limit: int = 2000, noted: bool = True) -> int:
    """
    ディレクトリの下のファイルを, 深さを問わず上限まで数える関数
    (読めないディレクトリと, README などの説明のファイルは飛ばす)

    Parameters
    ----------
    path: Path
        ディレクトリ
    limit: int = 2000
        数える上限
    noted: bool = True
        1 件ごとのフォルダに同じ名前で置いた, 記録や設定のファイル (log.txt と
        config.yaml など) も数えるか. 数えなければ, 計算ごとに 1 つの配列と何種類か
        の記録を置いたフォルダでも, 配列の方が多いとみなせる

    Returns
    ----------
    count: int
        ファイルの数 (上限で止める)
    """
    # 権限の無いディレクトリでも例外を出さないよう, onerror で無視
    count = 0
    notes: dict[str, int] = {}
    for _, _, names in os.walk(path, onerror=lambda error: None):
        kept = [name for name in names if not is_readme(name)]
        count += len(kept)
        for name in kept if not noted else []:
            if name.lower().endswith(NOTE_SUFFIXES):
                notes[name] = notes.get(name, 0) + 1
        if count >= limit:
            count = limit
            break
    count -= sum(times for times in notes.values() if times > 1)

    return count


def sniff_image(path: Path) -> float:
    """
    画像 (1 枚か, 画像を集めたディレクトリ) として読めるかの確率を
    返す関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    score: float
        確率
    """
    # 1 枚の画像か, 画像が多いディレクトリ
    if path.is_file():
        return 0.7 if path.suffix.lower() in IMAGE_EXTENSIONS else 0.0
    files = list_files(path, IMAGE_EXTENSIONS, IMAGE_LEVELS)
    every = count_files(path)
    if not files:
        return 0.0
    score = 0.9 if len(files) >= 0.5 * max(every, 1) else 0.4

    return score


def image_header(path: Path) -> dict:
    """
    画像のヘッダーだけを読み, 幅, 高さ, モードを返す関数

    Parameters
    ----------
    path: Path
        画像のファイルか, 動画のコマなどを指す場所 (frames.py)

    Returns
    ----------
    info: dict
        width, height, channels, mode, format (読めなければ None)
    """
    # 画素は読まずにヘッダーだけ. EXIF の向きが縦横を入れ替える場合は,
    # 見えるとおりの幅と高さにする
    from PIL import Image

    try:
        frame = frame_of(path)
        if frame is not None and frame.seconds is not None:
            header = video_header(frame.file, frame.file.stat().st_mtime_ns)
            return {**header, **(
                {} if frame.depth is None else {"channels": 1, "mode": "F"}
            )}
        with Image.open(path if frame is None else read_cell(frame)) as image:
            mode = image.mode
            channels = len(image.getbands())
            width, height = image.width, image.height
            try:
                if image.getexif().get(0x0112, 1) in (5, 6, 7, 8):
                    width, height = height, width
            except Exception:
                pass
            info = {
                "width": width, "height": height,
                "channels": 3 if mode == "P" else channels, "mode": mode,
                "format": image.format,
            }
    except Exception:
        info = {
            "width": None, "height": None, "channels": None, "mode": None,
            "format": None,
        }

    return info


def file_digest(path: Path) -> Optional[str]:
    """
    ファイルの中身の SHA-256 を求める関数

    同じ画像を見つけるため

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    digest: Optional[str]
        16 進の文字 (読めなければ None)
    """
    # 大きなファイルでもメモリに載せないよう, 1 MiB ずつの読み込み
    hasher = hashlib.sha256()
    digest: Optional[str] = None
    try:
        with open(path, "rb") as stream:
            for chunk in iter(partial(stream.read, 1 << 20), b""):
                hasher.update(chunk)
        digest = hasher.hexdigest()
    except OSError:
        digest = None

    return digest


def read_image(path: Path) -> np.ndarray:
    """
    画像を numpy の配列として読む関数

    Parameters
    ----------
    path: Path
        画像のファイルか, 動画のコマなどを指す場所 (frames.py)

    Returns
    ----------
    array: np.ndarray
        (高さ, 幅) か (高さ, 幅, チャンネル) の uint8 の配列 (書き込める
        コピー. Pillow の画像の配列は書き込めないため). 1 色の 16 ビットと浮
        動小数の画像は, 元の数も numbers に持つ (itemprep.Picture)
    """
    # 動画のコマは, 動画から 1 枚だけを取り出す
    frame = frame_of(path)
    if frame is not None and frame.seconds is not None:
        array = read_video(frame)
        if frame.depth is not None:
            # 見るための明るさは, 番号の大きさ
            pixels = (array * (255 / DEPTH_LAST)).astype(np.uint8)
            array = picture_of(pixels, depth_millimeters(array, frame.depth))
        return array

    # EXIF の向きを直し, パレットは RGB, 16 ビットと浮動小数は値の範囲を
    # 0 から 255 に縮めた 1 チャンネル, 2 値は 0 と 255 の uint8 にそろえる
    from PIL import Image, ImageOps

    with Image.open(path if frame is None else read_cell(frame)) as opened:
        image = ImageOps.exif_transpose(opened)
        if image.mode.startswith(NUMBER_MODES):
            values = np.asarray(image, dtype=np.float64)
            numbers = values.astype(np.float32)
            values = np.nan_to_num(values, posinf=0.0, neginf=0.0)
            top = 65535.0 if image.mode.startswith("I;16") else float(
                max(values.max(initial=0), 1)
            )
            array = np.clip(values / top * 255, 0, 255).astype(np.uint8)
            return picture_of(array, numbers)
        if image.mode == "1":
            return np.asarray(image, dtype=np.uint8) * 255
        if image.mode in ("P", "PA", "CMYK", "LA", "YCbCr", "LAB", "HSV"):
            image = image.convert("RGBA" if "A" in image.mode else "RGB")
        array = np.array(image)

    return array


def load_images(
    path: Path, label_table: bool = True, partner_kind: Optional[str] = None,
    **options: Any
) -> Data:
    """
    画像のディレクトリ (か 1 枚の画像) を読み込む関数

    Parameters
    ----------
    path: Path
        ディレクトリか画像のファイル
    label_table: bool = True
        クラスのフォルダでラベルが決まらないときに, 直下のラベルの表を
        使うか (推論がディレクトリを読むときに False を渡す内側の引数.
        読み込みの設定の一覧には出さない)
    partner_kind: Optional[str] = None
        組の相手の種類 (image か audio). None なら, ファイルの名前と中身から決
        める. 推論が, 学習のときと同じ種類の組にするために渡す内側の引数で, 読
        み込みの設定の一覧には出さない
    **options: Any
        digest (既定 True. False なら中身の hash を求めない. 大きな
        フォルダで全てのファイルを読む時間を省くため), follow_links
        (既定 False. True なら外を指すリンクの先も読む), folders (既定
        class. pair なら, 名前の 1 か所だけが違う画像を組にし, 片方だけを
        行にする. 組の相手は音声でもよい)

    Returns
    ----------
    data: Data
        1 行が 1 枚の画像のデータ (path, label, width, height, channels,
        mode, format, bytes, digest). 画素は load_item で読む. ラベルの表
        を使った場合は, 表に無い画像を除き, source の label_table に表の
        記録を残す. 直下の metadata.csv を正解の表として読んだ場合は
        (metadata_plan), その列も足し, source の metadata に表の記録を
        残す. ラベルの列などのある表の列を読めなかった場合は, source の
        unread_metadata に理由を残す. 画像と組になる .npy があればその場所の列,
        画像ごとのカメラの位置を書いたファイルがあればその値の列も足す
        (paired.attach_arrays). 組の相手の画像 (transforms.json に場所を書いた
        深度なども) は行にせず, その場所の列を足す (file_loader で読める.
        filepairs.attach_files)

    Raises
    ----------
    ValueError
        画像が無い場合, folders の値を知らないか, pair なのに組にできる画像が
        無い場合と, ラベルの表か正解の表を使えない場合
    """
    # 組の部品は, この部品を使う側なので使うときに読む
    from ml_eda.filepairs import (
        attach_files, folder_way, pair_labels, split_frames, split_listed,
        split_pointed
    )
    from ml_eda.mixedkinds import (
        EVERY_WAY, Mixed, item_files, read_partner, turned_table
    )

    # ファイルの一覧 (無い場合は置き方を案内). ルートは絶対パス
    path = path.absolute()
    root = path if path.is_dir() else path.parent
    files = (list_files(path, IMAGE_EXTENSIONS, IMAGE_LEVELS)
             if path.is_dir() else [path])
    if not files:
        raise ValueError(
            f"{path.name} の中 ({IMAGE_LEVELS} 段下のフォルダまで) に画像が"
            "ありません。画像のあるフォルダを選び直してください。"
        )

    # 直下の正解の表と transforms.json が組の相手として指す画像と, 名前で決まる
    # 組の相手の, 件からの除外. クラスのフォルダも外した後の画像での決定
    base = link_base(path, options)
    every = {metadata_key(file.relative_to(root).as_posix())
             for file in files}
    plan = metadata_plan(path) if path.is_dir() else None
    written, unread = (None, None) if plan is None else (
        read_planned(plan, root, files, base)
    )
    way = folder_way(options.get("folders"), (EVERY_WAY,))
    pointed: dict = {}
    if written is not None and not plan["optional"]:
        files, pointed = split_pointed(written, root, files)
    elif written is not None and way != "class":
        # ラベルの列などもある表では, 組として読むときだけ. 何も選んでいないときの件
        # の数は変えない
        files, pointed = split_listed(written, root, files)
    mixed, beside = Mixed(None, {}, None), []
    if path.is_dir() and way != "class":
        turned = turned_table(written, "image") if (
            way in ("pair", EVERY_WAY) and not pointed
        ) else None
        written = written if turned is None else turned
        files, mixed = item_files(root, files, "image", bool(pointed), base,
                                  way, written, partner_kind)
    elif path.is_dir():
        files, beside = split_frames(root, files, base)

    # ラベルは, クラスのフォルダで決まればフォルダ (今まで読めた置き方の
    # ラベルを変えないため), 決まらず直下のラベルの表が 1 つならその表.
    # ファイル 1 枚 (推論の入力) には付けない
    labels: Optional[list[str]] = None
    record = None
    if path.is_dir():
        labels = pair_labels(root, files, mixed.parts, splits=True)
    tables = label_tables(path) if (
        path.is_dir() and labels is None and label_table
    ) else []
    items = [file.relative_to(root).as_posix() for file in files]
    if len(tables) == 1:
        files, labels, record = table_labels(root, files, *tables[0])

    # ヘッダーから大きさとモード (外を指すリンクは読まずに理由を残す)
    hashing = option_flag(options, "digest", True)
    rows = []
    for index, file in enumerate(files):
        row = {"path": file.relative_to(root).as_posix()}
        if labels:
            row["label"] = labels[index]
        if base is not None and points_outside(base, file):
            row.update({
                "width": None, "height": None, "channels": None,
                "mode": None, "format": None,
                "error": outside_message(row["path"]),
            })
            rows.append(row)
            continue
        row.update(image_header(file))
        row["bytes"] = file.stat().st_size
        if hashing:
            row["digest"] = file_digest(file)
        rows.append(row)
    frame = pd.DataFrame(rows)

    # 直下の正解の表の列 (画像の説明文など) の, 画像の行への追加. ラベル
    # の表で除いた画像の行は, 画像の無い行に数えない
    metadata = None
    if written is not None:
        frame, metadata = attach_metadata(frame, written, "image", every)
        if plan["renamed"]:
            metadata["renamed"] = plan["renamed"]
        if record is not None and record["table"] == METADATA_TABLE:
            # 画像の無い行は, 同じ表のラベルの記録に数えてある
            metadata.update({"missing": 0, "missing_examples": []})

    # 画像と組になる数値の配列 (カメラの位置, 深度など)
    paired: dict = {}
    if path.is_dir():
        # 配列の部品は, この部品を使う側なので使うときに読む
        from ml_eda.cameras import is_scene_label
        from ml_eda.paired import attach_arrays

        frame, paired = attach_arrays(
            frame, root, "image", items,
            metadata["columns"] if metadata else [], base
        )

        # 場面のフォルダの名前は, 場面の列に入っているのでクラスにしない (設定で
        # クラスを選んでいれば残す)
        scenes = (paired.get("cameras") or {}).get("scenes")
        if labels and record is None and scenes and (
            options.get("folders") != "class"
        ) and is_scene_label(labels, frame[scenes["column"]].tolist()):
            labels, frame = None, frame.drop(columns="label")
        # 組の相手の画像
        frame = attach_files(
            frame, root, "image", mixed.parts,
            metadata["columns"] if metadata else [], pointed, base, paired,
            beside, mixed.columns, mixed.same, mixed.more
        )
    # 学習用とテスト用などに分けたフォルダの名前 (カメラの位置のファイルに書いた分け
    # 方の列があれば, 同じ列を 2 つ作らない)
    frame, divided = (frame, {}) if (
        (paired.get("cameras") or {}).get("splits")
    ) else attach_splits(frame)
    roles = {"path": "path"}
    if record is not None or has_classes(labels):
        roles["label"] = "label"
    data = Data(
        kind="image", frame=frame, roles=roles,
        item_loader=lambda i: read_image(check_inside(
            base, root / frame["path"].iloc[i], frame["path"].iloc[i]
        )),
        file_loader=lambda place: read_partner(base, root, place, "image")
    )
    data.source = {"root": str(root), **divided}
    if record is not None:
        data.source["label_table"] = record
    if metadata is not None:
        data.source["metadata"] = metadata
    elif unread is not None:
        data.source["unread_metadata"] = unread
    changed = [paired.pop("modified")] if "modified" in paired else []
    data.source.update(paired)
    if plan is not None or changed:
        # 表や配列だけを書き直してもディレクトリの更新時刻は変わらないので, 最も
        # 新しい時刻を残す (取り込んだ後の変化に気付けるように)
        data.source["modified"] = max(
            path.stat().st_mtime, *changed,
            *([] if plan is None else [plan["table"].stat().st_mtime])
        )

    return data


def text_folder_score(path: Path) -> float:
    """
    ディレクトリを, 1 ファイル 1 文のデータとして読めるかの確率を返す関数

    Parameters
    ----------
    path: Path
        ディレクトリ

    Returns
    ----------
    score: float
        確率 (説明のファイルしか無ければ 0. ほかのファイルの方が多いか, どのフォルダ
        にも同じ名前の .txt があれば, 写真や配列に添えた記録とみて低く)
    """
    files = text_files(path)
    if not files or is_readme(files[0].name):
        return 0.0
    fewer = 2 * len(files) < count_files(path, 2 * len(files) + 1)

    # クラスのフォルダにも同じ番号の文が並ぶので, 名前の種類がフォルダの数より少ない
    # ものだけを記録とみる
    names = {file.name for file in files}
    repeated = 2 * len(names) <= len(files) and (
        len(names) <= len({file.parent for file in files})
    )
    score = 0.85 if labels_of(path, files) else 0.5
    score = NOTED_SCORE if fewer or repeated else score

    return score


def sniff_text(path: Path) -> float:
    """
    文 (1 行 1 文のファイルか, 文のファイルを集めたディレクトリ) として
    読めるかの確率を返す関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    score: float
        確率
    """
    # 区切りの揃わない .txt か, .txt の多いディレクトリ
    if path.is_dir():
        score = text_folder_score(path)
        return score
    if path.suffix.lower() not in (".txt", ".text", ".md", ""):
        return 0.0
    head = read_head(path)
    if b"\x00" in head[:4096]:
        return 0.0
    lines = [
        line
        for line in head.decode(guess_encoding(head), errors="replace")
        .splitlines()
        if line.strip()
    ]
    # 先頭だけを読んだ場合, 最後の行は途中で切れているので除く
    if len(head) >= 64 * 1024:
        lines = lines[:-1]
    lines = lines[:50]
    if not lines:
        return 0.0
    # 全ての行が数の並びなら, 文ではなく表か点群
    numeric = all(
        re.fullmatch(r"[\s\d.,eE+-]+", line) is not None for line in lines
    )
    if numeric:
        return 0.1
    # どれかの区切り文字が全ての行で同じ数 (1 以上) なら表らしい
    tabular = any(
        len(counts) == 1 and counts != {0}
        for counts in (
            {line.count(mark) for line in lines}
            for mark in (",", "\t", ";", "|")
        )
    )
    score = 0.4 if tabular else 0.7

    return score


def text_item(frame: pd.DataFrame, index: int) -> str:
    """
    1 件の文を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        文の表
    index: int
        件の位置

    Returns
    ----------
    text: str
        文

    Raises
    ----------
    ValueError
        外を指すリンクで読まなかった件の場合
    """
    # 読まなかった件は理由付きのエラー
    error = frame["error"].iloc[index] if "error" in frame.columns else None
    if isinstance(error, str):
        raise ValueError(error)
    text = frame["text"].iloc[index]

    return text


def read_string_table(table: Path, title: str) -> pd.DataFrame:
    """
    フォルダに置いた表 (正解の表と区間の表) を, 全ての列を文字のまま読む
    関数

    Parameters
    ----------
    table: Path
        表のファイル
    title: str
        エラーの文に書く表の呼び方 (「正解の表 metadata.csv」など)

    Returns
    ----------
    frame: pd.DataFrame
        表 (全ての列は文字. 空か空白だけの値は欠損. 名前の無い空の列は
        除く)

    Raises
    ----------
    ValueError
        表を読めない場合
    """
    # 文字コードは推定し, 全ての列を文字で読む (数字だけの正解の文の
    # 007 を 7.0 に変えないため). 空の値だけを欠損にする (NA などの文字の
    # 正解を欠損と取り違えないため)
    try:
        encoding = encoding_of(table.read_bytes())
        frame = pd.read_csv(
            table, encoding=encoding, dtype=str, keep_default_na=False,
            na_values=[""]
        )
    except Exception as error:
        LOGGER.warning("表を読めません: %s", error)
        raise ValueError(
            f"{title} を読めません ({error_reason(error)})。"
            "表を CSV で保存し直してから、選び直してください。"
        ) from error
    frame.columns = [str(name).strip().lstrip("\ufeff").strip()
                     for name in frame.columns]

    # 空白だけの値は欠損にする. 行末の余分なカンマでできた名前の無い空の
    # 列は捨てる
    frame = frame.apply(
        lambda column: column.mask(column.str.strip() == "")
    )
    empty = [name for name in frame.columns
             if name.startswith("Unnamed: ") and frame[name].isna().all()]
    frame = frame.drop(columns=empty)

    return frame


def read_metadata(table: Path, kind: str) -> pd.DataFrame:
    """
    正解の表 (metadata.csv) を読む関数

    Parameters
    ----------
    table: Path
        正解の表のファイル
    kind: str
        読むデータの種類 (METADATA_KINDS のキー. エラーの文に使う)

    Returns
    ----------
    frame: pd.DataFrame
        正解の表 (全ての列は文字. 空か空白だけの値は欠損. 名前の無い空の列は
        除く)

    Raises
    ----------
    ValueError
        表を読めない場合と, file_name の列が無い場合
    """
    # 読み方は区間の表と同じ. 音声などの場所の列が要る
    frame = read_string_table(table, f"正解の表 {METADATA_TABLE}")
    if METADATA_FILE not in frame.columns:
        noun = METADATA_KINDS[kind]["noun"]
        example = METADATA_KINDS[kind]["example"]
        places = example if "/" in example else f"{example} や a/{example}"
        raise ValueError(
            f"正解の表 {METADATA_TABLE} に列 {METADATA_FILE} がありません。"
            f"列 {METADATA_FILE} に、選んだフォルダからの{noun}の場所 "
            f"({places} など) を書いてから、選び直してください。"
        )

    return frame


def metadata_key(value: Any) -> str:
    """
    正解の表の file_name の値を, 読み込みの行の場所と比べる形にする関数

    Parameters
    ----------
    value: Any
        file_name の値

    Returns
    ----------
    key: str
        区切りを / にそろえ, 前後の空白と先頭の ./ を除き, Unicode の NFC に
        そろえた場所 (欠損は空の文字)
    """
    # 欠損は当たらない空の文字. 日本語の名前は NFC にそろえる (ディスクの
    # 名前が NFD で表が NFC のときも当てるため)
    if not isinstance(value, str):
        return ""
    key = unicodedata.normalize("NFC", value.strip().replace("\\", "/"))
    while key.startswith("./"):
        key = key[2:]

    return key


def attach_metadata(
    frame: pd.DataFrame, table: pd.DataFrame, kind: str,
    present: Optional[set] = None, reserved: Optional[tuple] = None
) -> tuple[pd.DataFrame, dict]:
    """
    正解の表の列を, 同じ場所のファイルの行に足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        読み込みの行 (METADATA_KINDS の場所の列を持つ)
    table: pd.DataFrame
        正解の表 (file_name を持つ)
    kind: str
        読むデータの種類 (METADATA_KINDS のキー)
    present: Optional[set] = None
        読み込みの行の他に, ファイルがあるとみなす場所 (画像のラベルの表で
        除いた画像. 表の行をファイルの無い行に数えないため)
    reserved: Optional[tuple] = None
        読み込みが作る列の名前 (None なら METADATA_KINDS の made)

    Returns
    ----------
    attached: tuple[pd.DataFrame, dict]
        列を足した行 (表に行が無いファイルは欠損) と, 表の記録 (columns,
        unlisted, missing, missing_examples)

    Raises
    ----------
    ValueError
        同じファイルに当たる行が 2 つ以上ある場合と, 足す列の名前が読み込み
        の列と重なる場合
    """
    # 足す列は file_name の他. 読み込みの列 (作りうる列と, クラスのフォルダ
    # の label) と重なれば, 作る列を挙げて止める (黙って名前を替えると,
    # 目的変数に選ぶ列を取り違えるため)
    made = [*(reserved or METADATA_KINDS[kind]["made"]),
            *(["label"] if "label" in frame.columns else [])]
    columns = [name for name in table.columns if name != METADATA_FILE]
    clashes = [name for name in columns
               if name in frame.columns or name in made]
    if clashes:
        raise ValueError(
            f"正解の表 {METADATA_TABLE} の列 {'、'.join(clashes)} は、"
            "読み込みが作る列と名前が重なります。表の列の名前を、読み込みが"
            f"作る列 ({'、'.join(made)}) と重ならない名前に変えてから、"
            "選び直してください。"
        )

    check_doubled(table, kind)

    # 場所の同じ行の列を並べる. 表に行が無いファイルは欠損
    keys = table[METADATA_FILE].map(metadata_key)
    paths = frame[METADATA_KINDS[kind]["column"]].map(metadata_key)
    found = keys.isin(set(paths))
    indexed = table.loc[found, columns].set_axis(keys[found])
    added = indexed.reindex(paths).reset_index(drop=True)
    attached = pd.concat([frame.reset_index(drop=True), added], axis=1)
    known = found | keys.isin(present or set())
    missing = table.loc[~known, METADATA_FILE].fillna("").astype(str)
    record = {
        "columns": columns,
        "unlisted": int((~paths.isin(set(keys[found]))).sum()),
        "missing": int(len(missing)),
        "missing_examples": [
            value.strip() for value in missing.tolist() if value.strip()
        ][:EXAMPLES],
    }

    return attached, record


def check_doubled(table: pd.DataFrame, kind: str) -> None:
    """
    正解の表に, 同じファイルの行が 2 つ以上無いかを確かめる関数

    Parameters
    ----------
    table: pd.DataFrame
        正解の表 (file_name を持つ)
    kind: str
        読むデータの種類 (METADATA_KINDS のキー)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        同じファイルに当たる行が 2 つ以上ある場合
    """
    # 1 つのファイルに 1 行だけ (2 つの正解のどちらを使うかを決められない
    # ため)
    noun = METADATA_KINDS[kind]["noun"]
    keys = table[METADATA_FILE].map(metadata_key)
    doubled = keys[(keys != "") & keys.duplicated()].unique().tolist()
    if doubled:
        raise ValueError(
            f"正解の表 {METADATA_TABLE} に、同じ{noun}の行が 2 つ以上あります "
            f"(例: {'、'.join(doubled[:EXAMPLES])})。1 つの{noun}に 1 行だけを"
            "書いてから、選び直してください。"
        )


def renamed_text(renamed: dict[str, str]) -> str:
    """
    読み込みが作る列と重なる名前を替えて読むことの文を作る関数 (読む前の通知
    と, 読んだ後の気付きで同じ文にする)

    Parameters
    ----------
    renamed: dict[str, str]
        表での名前から, 読む名前

    Returns
    ----------
    text: str
        文
    """
    # 名前は 5 つまで並べる
    pairs = [f"{name} は {other}" for name, other in renamed.items()]
    more = " など" if len(pairs) > 5 else ""
    text = (f"表 {METADATA_TABLE} の、読み込みが作る列と同じ名前の列は、名前の"
            f"後ろに _ を付けて読みます ({'、'.join(pairs[:5])}{more})。")

    return text


def unread_findings(source: dict, kind: str = "image") -> list[dict]:
    """
    画像か点群と一緒に置いた正解の表の, 名前を替えて読んだ列と, 列を読めなかっ
    た理由の気付きを返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)
    kind: str = "image"
        読んだデータの種類 (image か pointcloud)

    Returns
    ----------
    findings: list[dict]
        気付きの並び (renamed_columns と unread_metadata. 無ければ空)
    """
    findings: list[dict] = []
    noun = METADATA_KINDS[kind]["noun"]
    renamed = (source.get("metadata") or {}).get("renamed")
    if renamed:
        findings.append({
            "severity": "info", "code": "renamed_columns",
            "message": renamed_text(renamed),
            "columns": list(renamed.values()),
        })
    if source.get("unread_metadata"):
        findings.append({
            "severity": "warning", "code": "unread_metadata",
            "message": (f"{noun}と一緒に置いた表の列は、{noun}ごとの行に足して"
                        f"いません。{source['unread_metadata']}"),
            "columns": [],
        })

    return findings


def note_findings(record: Optional[dict]) -> list[dict]:
    """
    文の件に入れなかった説明のファイルの気付きを返す関数

    Parameters
    ----------
    record: Optional[dict]
        読み込みが source の text_notes に残した記録 (無ければ None)

    Returns
    ----------
    findings: list[dict]
        気付きの並び (skipped_notes. 無ければ空)
    """
    findings: list[dict] = []
    if record:
        count, examples = record["count"], record["examples"]
        more = f" など {count} 個" if count > len(examples) else ""
        findings.append({
            "severity": "info", "code": "skipped_notes",
            "message": (
                f"{'、'.join(examples)}{more} は、データの説明のファイルとみなし"
                "て、文の件に入れていません。件として使う場合は、ファイルの名前を変"
                "えて読み直してください。"
            ),
            "columns": [],
        })

    return findings


def metadata_findings(record: Optional[dict], kind: str) -> list[dict]:
    """
    正解の表に行の無いファイルと, ファイルの無い行の気付きを返す関数

    Parameters
    ----------
    record: Optional[dict]
        読み込みが source の metadata に残した表の記録 (無ければ None)
    kind: str
        読んだデータの種類 (METADATA_KINDS のキー)

    Returns
    ----------
    findings: list[dict]
        気付きの並び (音声は unlisted_audio と missing_audio, 文は
        unlisted_texts と missing_texts, 画像は unlisted_images と
        missing_images, 数値の配列は unlisted_arrays と missing_arrays,
        点群は unlisted_clouds と missing_clouds. 無ければ空)
    """
    # 表を使っていなければ無い
    findings: list[dict] = []
    if not record:
        return findings
    names = METADATA_KINDS[kind]
    noun, example = names["noun"], names["example"]
    example = example if "/" in example else f"a/{example}"
    if record.get("unlisted"):
        findings.append({
            "severity": "warning", "code": names["unlisted"],
            "message": (
                f"正解の表 {METADATA_TABLE} に行が無い{noun}が "
                f"{record['unlisted']} 件あります。その件では表の列が欠損に"
                "なり、表の列を目的変数にすると正解の無い件として扱います。"
                f"使うなら、表にその{noun}の行を足してから、選び直して"
                "ください。"
            ),
            "columns": list(record.get("columns") or []),
        })
    if record.get("missing"):
        examples = "、".join(record.get("missing_examples") or [])
        findings.append({
            "severity": "warning", "code": names["missing"],
            "message": (
                f"正解の表 {METADATA_TABLE} に、{noun}の見つからない行が "
                f"{record['missing']} 行あります"
                + (f" (例: {examples})" if examples else "")
                + f"。列 {METADATA_FILE} の値が、選んだフォルダからの{noun}の"
                f"場所 ({example} など) と合っているかを確認してください。"
            ),
            "columns": [names["column"]],
        })

    return findings


def load_text(path: Path, **options: Any) -> Data:
    """
    文を読み込む関数 (1 行 1 文のファイルか, 1 ファイル 1 文の <文>.txt か
    <クラス>/<文>.txt のディレクトリ)

    Parameters
    ----------
    path: Path
        ファイルかディレクトリ
    **options: Any
        encoding (文字コード, 既定 utf-8), follow_links (既定 False. True
        なら外を指すリンクの先も読む)

    Returns
    ----------
    data: Data
        1 行が 1 つの文のデータ (text, file, label, length, words. 外を指す
        リンクの件は文が欠損で, error に理由). ディレクトリの直下に
        metadata.csv があれば, その列も足し, source の metadata に表の記録を
        残す

    Raises
    ----------
    ValueError
        文が無い場合と, 正解の表を使えない場合 (読めない, file_name が無い,
        同じファイルの行が 2 つ以上, 列の名前が読み込みの列と重なる)
    """
    # ディレクトリはファイルごとに 1 つの文 (末尾の改行は文に含めない),
    # ファイルは 1 行ごとに 1 つの文. 文字コードは指定が無ければファイル
    # ごとに推定. 外を指すリンクは読まずに理由を残す
    encoding = options.get("encoding")
    base = link_base(path.absolute(), options)
    rows, notes = [], []
    if path.is_dir():
        files = text_files(path)
        labels = labels_of(path, files)
        notes = [
            file.relative_to(path).as_posix()
            for file in list_files(path, (".txt",))
            if is_readme(file.name) and not is_readme(files[0].name)
        ]
        for index, file in enumerate(files):
            name = file.relative_to(path).as_posix()
            if base is not None and points_outside(base, file):
                row = {"text": None, "file": name,
                       "error": outside_message(name)}
                if labels:
                    row["label"] = labels[index]
                rows.append(row)
                continue
            raw = file.read_bytes()[:MAX_TEXT_BYTES]
            text = raw.decode(
                encoding or guess_encoding(raw), errors="replace"
            )
            row = {"text": text.rstrip("\r\n"), "file": name}
            if labels:
                row["label"] = labels[index]
            rows.append(row)
    else:
        raw = path.read_bytes()
        content = raw.decode(
            encoding or encoding_of(raw), errors="replace"
        )
        rows = [
            {"text": line} for line in content.splitlines() if line.strip()
        ]
    if not rows:
        raise ValueError(f"{path.name} に文がありません。")
    frame = pd.DataFrame(rows)

    # 文の長さと語の数 (分析と絞り込みのため. 読まなかった件は欠損)
    frame["length"] = frame["text"].str.len()
    frame["words"] = frame["text"].str.split().map(
        lambda words: len(words) if isinstance(words, list) else None
    )

    # 直下の正解の表の列 (翻訳の正解の文など) を文の行に足す
    record = None
    table = path / METADATA_TABLE
    if path.is_dir() and table.is_file():
        check_inside(base, table, METADATA_TABLE)
        frame, record = attach_metadata(
            frame, read_metadata(table, "text"), "text"
        )
    roles = {"text": "text"}
    if "label" in frame.columns:
        roles["label"] = "label"
    data = Data(
        kind="text", frame=frame, roles=roles,
        item_loader=partial(text_item, frame)
    )
    if record is not None:
        # 表だけを書き直してもディレクトリの更新時刻は変わらないので, 新しい
        # 方の時刻を残す (取り込んだ後の変化に気付けるように)
        data.source = {
            "metadata": record,
            "modified": max(path.stat().st_mtime, table.stat().st_mtime),
        }
    if notes:
        data.source["text_notes"] = {
            "count": len(notes), "examples": notes[:EXAMPLES]
        }

    return data


def parse_ply(path: Path) -> dict:
    """
    PLY (ASCII かバイナリ) の頂点の属性を読む関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    table: dict
        属性の名前から, 頂点ごとの値の配列

    Raises
    ----------
    ValueError
        PLY でない場合と, 頂点の属性を読めない場合
    """
    # ヘッダーの読み込み
    raw = path.read_bytes()
    found = re.search(rb"^end_header\r?$", raw, re.M)
    if not raw.startswith(b"ply") or found is None:
        raise ValueError(f"{path.name} は PLY ではありません。")
    end = found.start()
    header = raw[:end].decode("ascii", errors="replace").splitlines()
    body = raw[raw.index(b"\n", end) + 1:]
    form = next(
        line.split()[1] for line in header if line.startswith("format")
    )
    elements = []
    for line in header:
        parts = line.split()
        if parts[:1] == ["element"]:
            elements.append({"name": parts[1], "count": int(parts[2]),
                             "props": []})
        elif parts[:1] == ["property"] and elements:
            elements[-1]["props"].append(parts[1:])

    # 頂点の要素の前にある要素の大きさは分からないので, 頂点が最初の場合だけ
    vertex = elements[0] if elements else None
    if not vertex or vertex["name"] != "vertex":
        raise ValueError("PLY の最初の要素が頂点ではありません。")
    if any(prop[0] == "list" for prop in vertex["props"]):
        raise ValueError("頂点にリストの属性がある PLY は読めません。")
    types = {
        "char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2",
        "int": "i4", "uint": "u4", "float": "f4", "double": "f8",
        "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
        "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8",
    }
    names = [prop[1] for prop in vertex["props"]]
    count = vertex["count"]
    if form == "ascii":
        values = np.loadtxt(
            body.decode("ascii", errors="replace").splitlines()[:count],
            ndmin=2
        )
        table = {name: values[:, k] for k, name in enumerate(names)}
    else:
        order = "<" if form == "binary_little_endian" else ">"
        dtype = np.dtype([
            (prop[1], order + types[prop[0]]) for prop in vertex["props"]
        ])
        array = np.frombuffer(body, dtype=dtype, count=count)
        table = {name: array[name] for name in names}

    return table


def cloud_from_columns(table: dict) -> dict:
    """
    列の名前から, 座標, 色, 法線を取り出す関数

    Parameters
    ----------
    table: dict
        列の名前から値の配列

    Returns
    ----------
    cloud: dict
        points, colors, normals

    Raises
    ----------
    ValueError
        x, y, z が無い場合
    """
    # 名前の決まりで取り出す
    # 座標は精度を保つ float64 (地理座標など). 色は浮動小数で 1 以下なら
    # 0 から 1 の値として 255 倍する
    if not all(axis in table for axis in "xyz"):
        raise ValueError("点群に x, y, z の座標がありません。")
    points = np.stack([table[a] for a in "xyz"], axis=1).astype(np.float64)
    if len(points) == 0:
        raise ValueError("点が 1 つもありません。")
    colors = None
    for keys in COLOR_KEYS:
        if all(key in table for key in keys):
            colors = np.stack([table[k] for k in keys], axis=1)
            floating = np.issubdtype(colors.dtype, np.floating)
            if floating and colors.max(initial=0) <= 1.0:
                colors = colors * 255
            colors = colors.clip(0, 255).astype(np.uint8)
    normals = None
    for keys in NORMAL_KEYS:
        if all(key in table for key in keys):
            normals = np.stack([table[k] for k in keys], axis=1)
    cloud = {"points": points, "colors": colors, "normals": normals}

    return cloud


def parse_pcd(path: Path) -> dict:
    """
    PCD (ASCII) の点の属性を読む関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    table: dict
        属性の名前から, 点ごとの値の配列 (詰めた色 rgb は red, green, blue に分ける)

    Raises
    ----------
    ValueError
        ASCII でない場合
    """
    # ヘッダーの FIELDS, TYPE, COUNT と DATA を読む (COUNT が 2 以上の
    # フィールドは 名前_番号 の列に分ける)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    fields: list[str] = []
    types: list[str] = []
    counts: list[int] = []
    start = 0
    for number, line in enumerate(lines):
        parts = line.split()
        if parts[:1] == ["FIELDS"]:
            fields = parts[1:]
        if parts[:1] == ["TYPE"]:
            types = parts[1:]
        if parts[:1] == ["COUNT"]:
            counts = [int(value) for value in parts[1:]]
        if parts[:1] == ["DATA"]:
            if parts[1] != "ascii":
                raise ValueError(
                    "バイナリの PCD は読めません (読めるのは ASCII の PCD "
                    f"だけです)。{BINARY_PCD_FIX}"
                )
            start = number + 1
            break
    values = np.loadtxt(lines[start:], ndmin=2)
    counts = counts or [1] * len(fields)
    names = [
        name if count == 1 else f"{name}_{k}"
        for name, count in zip(fields, counts) for k in range(count)
    ]
    table = {name: values[:, k] for k, name in enumerate(names)}
    kinds = dict(zip(fields, types or ["F"] * len(fields)))
    for key in ("rgb", "rgba"):
        if key not in table:
            continue
        # F は float の中に詰めた値, U と I は整数のまま
        packed = (
            table[key].astype(np.float32).view(np.uint32)
            if kinds.get(key, "F") == "F"
            else table[key].astype(np.uint64).astype(np.uint32)
        )
        table["red"] = ((packed >> 16) & 255).astype(np.uint8)
        table["green"] = ((packed >> 8) & 255).astype(np.uint8)
        table["blue"] = (packed & 255).astype(np.uint8)

    return table


def binary_pcd(path: Path) -> bool:
    """
    PCD のヘッダーの DATA の行が ascii でないかを返す関数

    Parameters
    ----------
    path: Path
        pcd のファイル

    Returns
    ----------
    binary: bool
        DATA の行があり, ascii でなければ True (読めないか, DATA の行が
        先頭に無ければ False)
    """
    # 先頭だけを行に分け, DATA の行を探す
    try:
        with open(path, "rb") as file:
            head = file.read(PCD_HEADER_BYTES)
    except OSError:
        return False
    binary = False
    for line in head.split(b"\n"):
        parts = line.split()
        if parts[:1] == [b"DATA"]:
            binary = parts[1:2] != [b"ascii"]
            break

    return binary


def parse_xyz(path: Path) -> dict:
    """
    空白区切りの点 (.xyz, .pts) と numpy の配列 (.npy) の列を読む関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    table: dict
        列の名前から, 点ごとの値の配列. 名前の行が無ければ, 4 列目からを色 (red,
        green, blue) か法線 (nx, ny, nz) とみなし, どちらでもない列は column_4 のよう
        に列の番号で呼ぶ (.pts の 4 列目は intensity)
    """
    # .npy は pickle を許さずに, それ以外は空白かカンマ区切りの表として
    # 読む. 先頭の行が数でなければ列の名前にする (1 語なら点の数)
    header: list[str] = []
    if path.suffix.lower() == ".npy":
        values = np.load(path, allow_pickle=False)
    else:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        rows = [line.replace(",", " ") for line in lines if line.strip()]
        if rows and not re.fullmatch(r"[\s\d.eE+-]+", rows[0]):
            header = rows.pop(0).split()
        elif rows and len(rows[0].split()) == 1:
            rows = rows[1:]
        values = np.loadtxt(rows, ndmin=2)
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 3:
        raise ValueError(
            f"点群は (点の数, 3 以上) の形にしてください (今は {values.shape})。"
        )
    if len(header) == values.shape[1]:
        table = {name.lower(): values[:, k] for k, name in enumerate(header)}
        return table
    names = [*"xyz", *(f"column_{k + 1}" for k in range(3, values.shape[1]))]
    scanned = path.suffix.lower() == ".pts"
    if scanned:
        names[3:4] = ["intensity"] * len(names[3:4])
    table = {name: values[:, k] for k, name in enumerate(names)}

    # .pts は x y z 強度 r g b. 他は 6 列目まで, 0 から 255 の整数なら色,
    # 長さ 1 のベクトルなら法線
    start = 4 if scanned and values.shape[1] >= 7 else 3
    if values.shape[1] >= 6:
        extra = values[:, start:start + 3]
        whole = np.all(np.mod(extra, 1) == 0) and extra.min() >= 0 and (
            extra.max() <= 255
        )
        unit = np.allclose(np.linalg.norm(extra, axis=1), 1, atol=1e-3)
        if whole:
            table.update({"red": extra[:, 0], "green": extra[:, 1],
                          "blue": extra[:, 2]})
        elif unit:
            table.update({"nx": extra[:, 0], "ny": extra[:, 1],
                          "nz": extra[:, 2]})
        if whole or unit:
            for name in names[start:start + 3]:
                del table[name]

    return table


def cloud_table(path: Path) -> dict:
    """
    拡張子に合わせて, 点群の点ごとの値を全て読む関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    table: dict
        列か属性の名前から, 点ごとの値の配列 (座標, 色, 法線も含む)
    """
    readers: dict[str, Callable[[Path], dict]] = {
        ".ply": parse_ply, ".pcd": parse_pcd,
    }
    table = readers.get(path.suffix.lower(), parse_xyz)(path)

    return table


def read_cloud(path: Union[str, Path]) -> dict:
    """
    拡張子に合わせて点群を読む関数

    PLY, PCD, .xyz などと .npy を読む. 単位は変えない. 圧力のような, 座標と色と法線の
    ほかの値は read_cloud_values で読む

    Parameters
    ----------
    path: Union[str, Path]
        ファイル

    Returns
    ----------
    cloud: dict
        points ((点の数, 3) の float64), colors ((点の数, 3) の uint8 か
        None), normals (None もある)
    """
    # 形式ごとの読み込み (文字の場所も)
    path = Path(path).expanduser()
    cloud = cloud_from_columns(cloud_table(path))

    return cloud


def sniff_points(path: Path) -> float:
    """
    点群 (1 つのファイルか, 点群のファイルを集めたディレクトリ) として
    読めるかの確率を返す関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    score: float
        確率
    """
    # PLY と PCD は目印, .xyz などは拡張子, .npy は (N, 3 以上) の形
    if path.is_dir():
        if list_files(path, CLOUD_EXTENSIONS):
            return 0.85
        # 深い所の点群は, 写真から作った 1 つの点群のように, ほかの種類のデータに
        # 添えたものかもしれない. 点群ごとの配列が 3 種類あっても低くしない
        files = cloud_files(path)
        few = 4 * len(files) < count_files(path, 4 * len(files) + 1)
        return 0.0 if not files else 0.1 if few else 0.85
    suffix = path.suffix.lower()
    if suffix == ".ply":
        return 0.95 if read_head(path, 3) == b"ply" else 0.0
    if suffix == ".pcd":
        return 0.9
    if suffix in (".xyz", ".pts"):
        return 0.8
    if suffix == ".npy" and read_head(path, 6) == b"\x93NUMPY":
        try:
            shape = np.load(path, mmap_mode="r", allow_pickle=False).shape
        except ValueError:
            return 0.0
        named = re.search(
            r"(^|[_\-.])(points?|cloud|pcd|xyz|lidar)([_\-.]|$)",
            path.name, re.I
        )
        if len(shape) == 2 and 3 <= shape[1] <= 9 and shape[0] > 50:
            return 0.85 if named else 0.5
    score = 0.0

    return score


def cloud_files(path: Path) -> list[Path]:
    """
    ディレクトリの下の点群を並べる関数

    Parameters
    ----------
    path: Path
        ディレクトリ

    Returns
    ----------
    files: list[Path]
        名前の順の点群 (2 段下までに 1 つも無ければ, train/chair/001.ply のような深い
        所も探す)
    """
    files = list_files(path, CLOUD_EXTENSIONS) or list_files(
        path, CLOUD_EXTENSIONS, IMAGE_LEVELS
    )

    return files


def describe_cloud(cloud: dict) -> dict:
    """
    点群の点の数, 範囲, 属性を求める関数

    Parameters
    ----------
    cloud: dict
        points, colors, normals

    Returns
    ----------
    info: dict
        points (点の数), 各軸の最小と最大と幅, 中心, 色と法線の有無
    """
    # 軸ごとの範囲
    points = cloud["points"]
    finite = points[np.isfinite(points).all(axis=1)]
    low = finite.min(axis=0) if len(finite) else np.zeros(3)
    high = finite.max(axis=0) if len(finite) else np.zeros(3)
    info: dict = {"points": int(len(points))}
    for k, axis in enumerate("xyz"):
        info[f"{axis}_min"] = float(low[k])
        info[f"{axis}_max"] = float(high[k])
        info[f"{axis}_extent"] = float(high[k] - low[k])
    center = finite.mean(axis=0) if len(finite) else np.zeros(3)
    info.update({
        "center_x": float(center[0]), "center_y": float(center[1]),
        "center_z": float(center[2]),
        "has_color": cloud.get("colors") is not None,
        "has_normal": cloud.get("normals") is not None,
        "invalid_points": int(len(points) - len(finite)),
    })

    return info


def load_points(path: Path, **options: Any) -> Data:
    """
    点群 (1 つのファイルか, 点群のファイルを集めたディレクトリ) を読む関数

    Parameters
    ----------
    path: Path
        ファイルかディレクトリ
    **options: Any
        follow_links (既定 False. True なら外を指すリンクの先も読む)

    Returns
    ----------
    data: Data
        1 行が 1 つの点群のデータ (path, label, 点の数, 範囲, 属性). 学習用とテスト
        用に分けたフォルダなら, その名前の列 folder_split も足す.
        点は load_item で読む. ディレクトリの直下に正解の表があれば
        (metadata_plan), その列も足し, source の metadata に表の記録を残す.
        読めなければ列を足さず, unread_metadata に理由を残す. 点群ごとの数値の配列
        (点ごとの圧力など) があれば, その場所の列も足す (paired.attach_arrays). 点群
        のファイルの中に, 座標と色と法線のほかの値があれば, その列も足す
        (cloudfields.attach_fields)
    """
    # ファイルの一覧とラベル (無い場合はエラー). ルートは絶対パス
    path = path.absolute()
    root = path if path.is_dir() else path.parent
    files = cloud_files(path) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"{path.name} に点群のファイルがありません。")
    labels = labels_of(root, files, True) if path.is_dir() else None
    classed = has_classes(labels)

    # 組の部品は, この部品を使う側なので使うときに読む
    from ml_eda.cloudfields import attach_fields, cloud_fields
    from ml_eda.paired import attach_arrays

    # ファイルごとの点の数と範囲 (外を指すリンクは読まずに理由を残す)
    base = link_base(path, options)
    rows: list[dict] = []
    fields = []
    for index, file in enumerate(files):
        row: dict = {"path": file.relative_to(root).as_posix()}
        held: dict = {}
        if labels:
            row["label"] = labels[index]
        try:
            check_inside(base, file, row["path"])
            table = cloud_table(file)
            row.update(describe_cloud(cloud_from_columns(table)))
            held = cloud_fields(table)
        except (ValueError, OSError, struct.error, IndexError) as error:
            row["error"] = error_reason(error)
        rows.append(row)
        fields.append(held)
    frame = pd.DataFrame(rows)

    # 直下の正解の表の列 (形の寸法や, 測ったときの条件など) を点群の行に足す
    source: dict = {"root": str(root)}
    plan = metadata_plan(
        path, "pointcloud", bool(labels)
    ) if path.is_dir() else None
    if plan is not None:
        written, unread = read_planned(plan, root, files, base, "pointcloud")
        if written is None:
            source["unread_metadata"] = unread
        else:
            frame, record = attach_metadata(frame, written, "pointcloud")
            if plan["renamed"]:
                record["renamed"] = plan["renamed"]
            source["metadata"] = record
        # 表だけを書き直しても, 取り込んだ後の変化に気付けるように
        source["modified"] = max(path.stat().st_mtime,
                                 plan["table"].stat().st_mtime)
    if path.is_dir():
        frame, paired = attach_arrays(
            frame, root, "pointcloud", [row["path"] for row in rows],
            (source.get("metadata") or {}).get("columns") or [], base,
            [row.get("points") for row in rows]
        )
        changed = [paired.pop("modified")] if "modified" in paired else []
        source.update(paired)
        if changed:
            source["modified"] = max(
                path.stat().st_mtime, *changed, source.get("modified", 0.0)
            )
    if files[0].suffix.lower() in CLOUD_EXTENSIONS:
        # (1 つのファイルとして渡した .npy は, 値の場所を書く形が無い)
        records = source.get("paired_arrays") or []
        frame, inside = attach_fields(
            frame, root, [row["path"] for row in rows], fields, records,
            bool(classed or records or source.get("metadata"))
        )
        if inside:
            source["paired_arrays"] = [*records, *inside]
    frame, divided = attach_splits(frame)
    source.update(divided)
    roles = {"path": "path"}
    if classed:
        roles["label"] = "label"
    data = Data(
        kind="pointcloud", frame=frame, roles=roles,
        item_loader=lambda i: read_cloud(check_inside(
            base, root / frame["path"].iloc[i], frame["path"].iloc[i]
        ))
    )
    data.source = source

    return data


def describe_items(data: Data, seed: int = 0, sample: int = 200) -> dict:
    """
    画像, 文, 点群の種類ごとの分析と気付きを求める関数

    Parameters
    ----------
    data: Data
        中身を持つデータ
    seed: int = 0
        見本を選ぶ乱数のシード
    sample: int = 200
        中身を読む見本の件数 (画像の明るさなど)

    Returns
    ----------
    result: dict
        種類ごとの集計 (sizes, channels, brightness など) と, 気付き
        (findings)
    """
    # 種類ごとの集計 (ファイルが上限を超えて切った場合は気付きに)
    frame = data.frame
    result: dict = {"kind": data.kind, "count": int(len(frame))}
    findings = []
    # (ロボットの実演は, 件がファイルでなく時刻なので切らない)
    if len(frame) >= MAX_FILES and "demonstrations" not in data.source:
        findings.append({
            "severity": "warning", "code": "too_many_files",
            "message": (
                f"ファイルが多いので、名前の順で先頭の {MAX_FILES} 件だけを"
                "読みました (後ろのクラスが欠けている場合があります)。"
            ),
            "columns": [],
        })
    if data.kind == "image":
        valid = frame.dropna(subset=["width"])
        unreadable = int(len(frame) - len(valid))
        sizes = valid.groupby(["width", "height"]).size().sort_values(
            ascending=False
        )
        result["sizes"] = [
            {"width": int(w), "height": int(h), "count": int(c)}
            for (w, h), c in sizes.head(20).items()
        ]
        result["modes"] = {
            str(k): int(v) for k, v in valid["mode"].value_counts().items()
        }
        result["unreadable"] = unreadable

        # 見本の画像の明るさ (チャンネルごとの平均)
        rng = np.random.default_rng(seed)
        chosen = rng.choice(
            valid.index.to_numpy(), min(sample, len(valid)), replace=False
        ) if len(valid) else []
        means = []
        for index in chosen:
            try:
                array = np.asarray(
                    data.load_item(int(frame.index.get_loc(index))),
                    dtype=np.float32
                )
            except Exception:
                continue
            array = array[:, :, None] if array.ndim == 2 else array
            means.append(array[:, :, :3].mean(axis=(0, 1)))
        if means:
            result["brightness"] = np.mean(
                [m.mean() for m in means]
            ).round(2).item()
        if len(sizes) > 1:
            findings.append({
                "severity": "warning", "code": "mixed_sizes",
                "message": (
                    f"画像の大きさが {len(sizes)} 種類あります (最も多いのは "
                    f"{result['sizes'][0]['width']}x"
                    f"{result['sizes'][0]['height']})。学習の前に"
                    f"{quoted_step('resize')}でそろえてください。"
                ),
                "columns": ["width", "height"],
            })
        if "digest" in frame.columns:
            # 同じ画像 (ファイルの中身が同じ. 分割をまたぐと検証が甘くなる)
            digests = frame["digest"].dropna()
            repeated = int(digests.duplicated().sum())
            result["duplicates"] = repeated
            if repeated:
                findings.append({
                    "severity": "warning", "code": "duplicate_items",
                    "message": (
                        f"同じ画像 (ファイルの中身が同じ) が {repeated} 件"
                        "あります (2 回目以降の数)。学習用と検証用に分かれる"
                        "と accuracy が実際より高く出るので、"
                        f"{quoted_step('drop_duplicates')}で列 digest が同じ行を"
                        "除いてください。"
                    ),
                    "columns": ["digest"],
                })
        if "label" in frame.columns:
            # 読めた写真が 2 枚未満の種類 (索引と問いの両方に配れず, 同じ
            # 種類を正解にする評価で正解が無くなる)
            counts = valid["label"].astype(str).value_counts()
            sparse = sorted(
                (str(name), int(count)) for name, count in counts.items()
                if count < SPARSE_CLASS
            )
            result["sparse_classes"] = [
                {"label": name, "count": count} for name, count in sparse
            ]
            if sparse:
                listed = ", ".join(
                    f"{name} ({count} 枚)" for name, count in sparse[:5]
                )
                findings.append({
                    "severity": "warning", "code": "sparse_classes",
                    "message": (
                        f"読めた写真が {SPARSE_CLASS} 枚未満の種類が "
                        f"{len(sparse)} 個あります (例: {listed})。似た写真の"
                        "検索では、索引とクエリの両方に振り分けられず、同じ"
                        "種類を正解にする評価で正解が無くなります。写真を"
                        "足すか、種類をまとめてください。"
                    ),
                    "columns": ["label"],
                })
        findings.extend(table_findings(data.source.get("label_table")))
        findings.extend(
            metadata_findings(data.source.get("metadata"), "image")
        )
        findings.extend(unread_findings(data.source))
        findings.extend(split_folder_findings(data.source, "image"))
        add_paired(result, findings, data)
        if len(result["modes"]) > 1:
            findings.append({
                "severity": "info", "code": "mixed_modes",
                "message": (
                    "色の形式がそろいません ("
                    + ", ".join(result["modes"]) + ")。灰色にそろえるなら"
                    f"{quoted_step('grayscale')}を使ってください。"
                ),
                "columns": ["mode"],
            })
    elif data.kind == "pointcloud":
        unreadable = int(frame["error"].notna().sum()) if (
            "error" in frame.columns
        ) else 0
        result["unreadable"] = unreadable
        if "points" in frame.columns and frame["points"].nunique() > 1:
            findings.append({
                "severity": "info", "code": "mixed_points",
                "message": (
                    "点の数が点群ごとに違います (最少 "
                    f"{int(frame['points'].min())}、最多 "
                    f"{int(frame['points'].max())})。学習の前に"
                    f"{quoted_step('sample_points')}でそろえてください。"
                ),
                "columns": ["points"],
            })
        invalid = frame.get("invalid_points")
        if invalid is not None and invalid.fillna(0).sum() > 0:
            # 距離のセンサーの欠けなど. sample_points は有限の点だけを使う
            clouds = int((invalid.fillna(0) > 0).sum())
            findings.append({
                "severity": "info", "code": "invalid_points",
                "message": (
                    f"座標が数でない点 (NaN, inf) が {clouds} 件の点群に計 "
                    f"{int(invalid.fillna(0).sum())} 点あります。"
                    f"{quoted_step('sample_points')}は有限の点だけを使います。"
                ),
                "columns": ["invalid_points"],
            })
        findings.extend(
            metadata_findings(data.source.get("metadata"), "pointcloud")
        )
        findings.extend(unread_findings(data.source, "pointcloud"))

        # 組の部品は, この部品を使う側なので使うときに読む
        from ml_eda.mixedkinds import cloud_findings
        from ml_eda.paired import paired_findings

        findings.extend(split_folder_findings(data.source, "pointcloud"))
        findings.extend(paired_findings(data.source, "pointcloud"))
        add_drafts(result, data.source)
        findings.extend(cloud_findings(data))
    elif data.kind == "text":
        # 外を指すリンクで読まなかった件
        unreadable = int(frame["error"].notna().sum()) if (
            "error" in frame.columns
        ) else 0
        result["unreadable"] = unreadable
    else:
        unreadable = 0
    if unreadable:
        findings.append({
            "severity": "warning", "code": "unreadable_items",
            "message": f"読めないファイルが {unreadable} 件あります。",
            "columns": [],
        })
    if data.kind == "text":
        # 同じ文 (分割をまたぐと検証が甘くなる) と空の文
        text = data.roles.get("text", "text")
        read = frame[frame["error"].isna()] if (
            "error" in frame.columns
        ) else frame
        values = read[text].fillna("").astype(str).str.strip()
        empty = int((values == "").sum())
        repeated = int(values[values != ""].duplicated().sum())
        result["empty"] = empty
        result["duplicates"] = repeated

        # 文を区切る単位 (文字, 語, 部分語) の比較と vocabulary の勧め
        from ml_eda.textunits import compare_tokenizers

        result["tokenizers"] = compare_tokenizers(
            values[values != ""].tolist(), seed
        )
        if repeated:
            findings.append({
                "severity": "warning", "code": "duplicate_items",
                "message": (
                    f"同じ文が {repeated} 件あります (2 回目以降の数)。"
                    "学習用と検証用に分かれると accuracy が実際より高く出るので、"
                    f"{quoted_step('drop_duplicates')}で列 {text} が同じ行を"
                    "除いてください。"
                ),
                "columns": [text],
            })
        if empty:
            findings.append({
                "severity": "info", "code": "empty_items",
                "message": (
                    f"空の文が {empty} 件あります。全てがパディングになるので、"
                    f"{quoted_step('filter_rows')}で列 "
                    f"{data.roles.get('length', 'length')} が 0 より大きい"
                    "行だけを残すことを検討してください。"
                ),
                "columns": [text],
            })

        # 正解の表に行の無いファイルと, ファイルの無い行
        findings.extend(
            metadata_findings(data.source.get("metadata"), "text")
            + note_findings(data.source.get("text_notes"))
        )
    result["findings"] = findings

    return result


def add_paired(result: dict, findings: list[dict], data: Data) -> None:
    """
    件と組にした数値の配列, 画像, 音声の, 気付きと前処理の下書きを足す関数

    Parameters
    ----------
    result: dict
        種類ごとの分析 (add_drafts の下書きを足す)
    findings: list[dict]
        気付きの並び (足す)
    data: Data
        画像か音声のデータ

    Returns
    ----------
    None
    """
    # 組の部品は, この部品を使う側なので使うときに読む
    from ml_eda.filepairs import class_findings, file_findings
    from ml_eda.mixedkinds import every_findings
    from ml_eda.paired import paired_findings

    findings.extend(paired_findings(data.source, data.kind))
    findings.extend(file_findings(data.source, data.kind))
    findings.extend(class_findings(data))
    findings.extend(every_findings(data))
    add_drafts(result, data.source)


def add_drafts(result: dict, source: dict) -> None:
    """
    組にしたものを書き出すレシピの下書きを, 種類ごとの分析に足す関数

    Parameters
    ----------
    result: dict
        種類ごとの分析. 組にしたものがあれば recommended (レシピに足す materials
        と steps) を, 下書きに入れていないが選べば使えるものがあれば optional
        (同じ形) を足す
    source: dict
        読み込みの記録 (Data.source)

    Returns
    ----------
    None
    """
    # 組の部品は, この部品を使う側なので使うときに読む
    from ml_eda.paired import optional_recipe, paired_recipe

    drafts = {"recommended": paired_recipe(source),
              "optional": optional_recipe(source)}
    result.update({
        name: draft for name, draft in drafts.items() if draft is not None
    })


def table_findings(record: Optional[dict]) -> list[dict]:
    """
    ラベルの表で読まなかった画像と, 画像の無い行の気付きを返す関数

    Parameters
    ----------
    record: Optional[dict]
        読み込みが source の label_table に残した表の記録 (無ければ None)

    Returns
    ----------
    findings: list[dict]
        気付きの並び (unlisted_images, missing_images. 無ければ空)
    """
    # 表を使っていなければ無い
    findings: list[dict] = []
    if not record:
        return findings
    table = record["table"]
    if record.get("unlisted"):
        findings.append({
            "severity": "warning", "code": "unlisted_images",
            "message": (
                f"ラベルの表 {table} に行が無い画像と、ラベルが空の画像が"
                f"合わせて {record['unlisted']} 枚あり、読んでいません。"
                "使うなら、表にその画像の行とラベルを足してから、選び直して"
                "ください。"
            ),
            "columns": ["label"],
        })
    if record.get("missing"):
        examples = "、".join(record.get("missing_examples") or [])
        findings.append({
            "severity": "warning", "code": "missing_images",
            "message": (
                f"ラベルの表 {table} に、画像の見つからない行が "
                f"{record['missing']} 行あります (例: {examples})。列 "
                f"{record['file_column']} の値が画像のファイルの名前と"
                "合っているか、画像が選んだフォルダの中にあるかを確認して"
                "ください。同じ名前の画像が 2 つ以上あるときは、選んだ"
                "フォルダからの場所 (a/0001.png など) を書いてください。"
            ),
            "columns": ["label"],
        })

    return findings


def register_collections() -> None:
    """
    画像, 文, 点群の読み込みを登録する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 件ずつの中身を持つ種類
    register_loader(Loader(
        "image_folder", "image", IMAGE_EXTENSIONS, sniff_image, load_images,
        {"digest": "中身のハッシュを求めるか (既定 true。false で、大きな"
                   "フォルダの全てのファイルを読む時間を省く。同じ画像の"
                   "気付きは出ない)",
         "follow_links": FOLLOW_LINKS_HELP, "folders": FOLDERS_HELP},
        "画像 (1 枚か、<クラス>/<画像> のディレクトリか、ラベルの表を直下に"
        "置いたディレクトリか、ぼけた画像ときれいな画像のような画像の組の"
        "ディレクトリ。直下に列 file_name を持つ metadata.csv があれば、"
        "その列も画像ごとに読む。画像と同じ名前の"
        " .npy と、transforms.json、COLMAP、LLFF のカメラの位置も、画像ごとに"
        "読む。Pillow が必要)"
    ))
    register_loader(Loader(
        "text_lines", "text", (".txt",), sniff_text, load_text,
        {"encoding": "文字コード (既定 utf-8)",
         "follow_links": FOLLOW_LINKS_HELP},
        "文 (1 行 1 文の .txt か、1 ファイル 1 文の .txt のディレクトリ。"
        "<クラス>/<文>.txt ならラベル付き。直下に metadata.csv があれば、"
        "その列も文ごとに読む)"
    ))
    register_loader(Loader(
        "pointcloud", "pointcloud", POINT_EXTENSIONS, sniff_points,
        load_points, {"follow_links": FOLLOW_LINKS_HELP},
        "点群 (.ply, .pcd (ASCII), .xyz, .pts, .npy。1 つかディレクトリ。直下"
        "に列 file_name を持つ metadata.csv があれば、その列も点群ごとに読む)"
    ))


register_collections()
