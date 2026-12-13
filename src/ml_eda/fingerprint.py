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

# 書き出したデータセットに置く指紋のファイル
LEARNED_FILE = "learned.npz"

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
        欠損は印, 真偽は True か False, 数は float の repr (整数の列が
        欠損で小数の列になっても同じ文字にするため), 時刻は ISO の形, 他は
        str
    """
    if value is None or value is pd.NaT:
        return MISSING_MARK
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        return MISSING_MARK if math.isnan(number) else repr(number)
    if isinstance(value, (pd.Timestamp, dt.datetime, dt.date)):
        return value.isoformat()
    try:
        missing = bool(pd.isna(value))
    except (TypeError, ValueError):
        missing = False
    text = MISSING_MARK if missing else str(value)

    return text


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
    digests = []
    for values in frame[columns].itertuples(index=False, name=None):
        text = VALUE_SEP.join(cell_text(value) for value in values)
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        digests.append(digest[:DIGEST_BYTES])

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
        元の表の列から, 目的変数と読み込みで作る列を除いたもの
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
    digests = row_digests(frame, columns)
    arrays: dict[str, np.ndarray] = {}
    for name in LEARNED_SPLITS:
        found = {digests[int(row)] for row in positions.get(name, [])}
        arrays[name] = np.array(sorted(found), dtype=f"S{DIGEST_BYTES}")
    arrays[COLUMNS_KEY] = np.array(columns, dtype=str)
    np.savez(directory / LEARNED_FILE, **arrays)

    return True
