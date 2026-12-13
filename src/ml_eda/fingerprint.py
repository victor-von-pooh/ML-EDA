"""
学習用と検証用に入った元の行の指紋 (推論で学習に使った行を見分けるため)
"""
import datetime as dt
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# 書き出したデータセットに置く指紋のファイルと, その形のバージョン
LEARNED_FILE = "learned.npz"
LEARNED_FORMAT_VERSION = 1

# 学習用と検証用の行の中で, 指紋の重なる行の割合の上限. これを超える表
# (ID の列が無く, 値の種類が少ない表など) では, 指紋で行を見分けられない
# とする. 新しい行の多くが学習に使った行と同じ指紋になり, 答え合わせから
# 大きく行が抜けるため
LEARNED_OVERLAP_LIMIT = 0.01

# 指紋を取る分割 (学習用と, 学習を止める時点と最良の重みを選んだ検証用)
LEARNED_SPLITS = ("train", "valid")

# 比べる列の名前を入れる配列の名前
COLUMNS_KEY = "columns"

# 指紋の長さ (SHA-256 の先頭のバイト数)
DIGEST_BYTES = 16

# 欠損の印と, 値の区切り (値の文字に出ない制御文字)
MISSING_MARK = "\x00"
VALUE_SEP = "\x1f"


def cell_text(value: Any) -> str:
    """
    表の 1 つの値を, 指紋に使う文字にする関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    text: str
        欠損は印, 真偽は True か False, 整数と整数の値の小数は整数の文字
        (整数の列が欠損で小数の列になっても同じ文字にし, 大きな整数の ID
        を丸めないため), 他の小数は float の repr, 時刻は ISO の形, 他は
        str
    """
    if value is None or value is pd.NaT:
        return MISSING_MARK
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number):
            return MISSING_MARK
        return str(int(number)) if number.is_integer() else repr(number)
    if isinstance(value, (pd.Timestamp, dt.datetime, dt.date)):
        return value.isoformat()
    try:
        missing = bool(pd.isna(value))
    except (TypeError, ValueError):
        missing = False
    text = MISSING_MARK if missing else str(value)

    return text


def column_texts(column: pd.Series) -> list[str]:
    """
    1 つの列の値を, 指紋に使う文字の並びにする関数

    小数と整数の列は, 値ごとに型を調べずにまとめて直す (cell_text と同じ
    文字になる. 行の多い表の書き出しを遅くしないため)

    Parameters
    ----------
    column: pd.Series
        列

    Returns
    ----------
    texts: list[str]
        行ごとの文字
    """
    dtype = column.dtype
    if isinstance(dtype, np.dtype) and dtype.kind == "f":
        texts = [
            MISSING_MARK if value != value
            else str(int(value)) if value.is_integer() else repr(value)
            for value in column.to_numpy(dtype=float).tolist()
        ]
    elif isinstance(dtype, np.dtype) and dtype.kind in "iu":
        texts = [str(value) for value in column.tolist()]
    else:
        texts = column.map(cell_text).tolist()

    return texts


def row_digests(frame: pd.DataFrame, columns: list[str]) -> list[bytes]:
    """
    表の行ごとに, 決めた列の値の指紋を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        前処理の前の元の表
    columns: list[str]
        比べる列 (この順に並べる)

    Returns
    ----------
    digests: list[bytes]
        行ごとの SHA-256 の先頭 16 バイト
    """
    # 列ごとに文字へ直してから, 行ごとにつなぐ
    texts = [column_texts(frame[name]) for name in columns]
    digests = [
        hashlib.sha256(VALUE_SEP.join(values).encode("utf-8"))
        .digest()[:DIGEST_BYTES]
        for values in zip(*texts)
    ] if texts else [b""] * len(frame)

    return digests


def compared_columns(
    frame: pd.DataFrame, targets: list[str], options: dict
) -> list[str]:
    """
    元の行で比べる列を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        読み込みが返した元の表
    targets: list[str]
        目的変数 (正解の列) の名前
    options: dict
        読み込みの設定 (作る列 derive を見る)

    Returns
    ----------
    columns: list[str]
        元の表の列から, 目的変数と読み込みで作る列を除いたもの (列の名前が
        文字でない列も除く. 推論で読み直した表と名前で突き合わせるため)
    """
    derive = options.get("derive") or []
    specs = [derive] if isinstance(derive, dict) else derive
    made = {spec.get("name") for spec in specs if isinstance(spec, dict)} \
        if isinstance(specs, list) else set()
    skipped = set(targets) | made
    columns = [name for name in frame.columns
               if isinstance(name, str) and name not in skipped]

    return columns


def write_learned(
    frame: pd.DataFrame, positions: dict, columns: list[str],
    directory: Path
) -> bool:
    """
    学習用と検証用に入った元の行の指紋をファイルに書く関数

    Parameters
    ----------
    frame: pd.DataFrame
        読み込みが返した元の表
    positions: dict
        分割の名前から, その分割に入った元の行の位置の並び
    columns: list[str]
        比べる列
    directory: Path
        書くディレクトリ (書き出すデータセット)

    Returns
    ----------
    written: bool
        書いたか (比べる列が無ければ書かない)
    """
    if not columns:
        return False
    # 指紋は学習用と検証用の行だけで作る (テスト用の行は使わない)
    arrays: dict[str, np.ndarray] = {}
    rows = 0
    found_all: set = set()
    for name in LEARNED_SPLITS:
        picked = [int(row) for row in positions.get(name, [])]
        digests = row_digests(frame.iloc[picked], columns)
        rows += len(digests)
        found_all.update(digests)
        arrays[name] = np.array(sorted(set(digests)),
                                dtype=f"S{DIGEST_BYTES}")
    arrays[COLUMNS_KEY] = np.array(columns, dtype=str)
    # 形のバージョンと, 行の数と重なりを除いた指紋の数 (読む側が, 行を
    # 見分けられる表かを決めるため)
    arrays["format_version"] = np.array(LEARNED_FORMAT_VERSION)
    arrays["rows"] = np.array(rows)
    arrays["unique"] = np.array(len(found_all))
    np.savez(directory / LEARNED_FILE, **arrays)

    return True


def distinguishable(rows: int, unique: int) -> bool:
    """
    学習用と検証用の行を, 指紋で見分けられる表かを返す関数

    Parameters
    ----------
    rows: int
        学習用と検証用の行の数
    unique: int
        その中の, 重なりを除いた指紋の数

    Returns
    ----------
    found: bool
        指紋の重なる行 (行の数 - 指紋の数) の割合が LEARNED_OVERLAP_LIMIT
        以下なら True. 行が無ければ False
    """
    if rows <= 0 or unique <= 0 or unique > rows:
        return False
    found = (rows - unique) / rows <= LEARNED_OVERLAP_LIMIT

    return found
