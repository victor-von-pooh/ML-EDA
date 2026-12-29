"""
1 件に 1 つの値だけを入れた .npy (計算ごとの速さの run_000/speed.npy など) を, 表の
列として読む部品

全ての件を 1 つにまとめた配列 (.npz の中の speed など) の 1 件に 1 つの値は, 表の列に
なる. 1 件 1 ファイルに分けて置いても, 同じ名前の同じ種類の列になるようにする
"""
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import pandas as pd

from ml_eda.arrays import decode_column, placed_header
from ml_eda.media import EXAMPLES
from ml_eda.npzfiles import load_array
from ml_eda.paired import BESIDE

# 1 つの列にまとめられる numpy の型の種類 (数, 文字, 日時). 複素数は表の列に書けない
# ので, 長さ 1 の配列のまま読む
VALUE_GROUPS = ("biuf", "US", "M")


class Values(NamedTuple):
    # 計算や件ごとのファイルの場所 (無ければ None) と, 1 つのファイルから作る件の数
    files: list[Optional[str]]
    lengths: list[int]
    # ファイルの値が時刻ごとに並ぶか (並ばなければ, どの時刻も同じ値)
    timed: bool


def all_values(
    root: Path, files: list[Optional[str]], base: Optional[Path],
    counts: Optional[list[int]] = None
) -> bool:
    """
    配列のファイルが, 全て 1 件に 1 つの値だけを持つかを返す関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    files: list[Optional[str]]
        読むディレクトリからの場所 (無い件は None)
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)
    counts: Optional[list[int]] = None
        ファイルに並べた時刻の数 (None なら, 1 つのファイルが 1 件)

    Returns
    ----------
    values: bool
        形が () か, どの軸の長さも 1 (MATLAB から移した値の (1, 1) など. 時刻を並べ
        たファイルでは, 先頭の軸を除いて) で, 型を 1 つの列にまとめられれば True. 1
        つでも違うか, 読めないか, ファイルが無ければ False
    """
    found = None
    for index, place in enumerate(files):
        if place is None:
            continue
        try:
            shape, dtype = placed_header(root / place, place, base)
        except (ValueError, OSError):
            return False
        if counts is not None:
            shape = shape[1:] if shape[:1] == (counts[index],) else (0,)
        group = next((kinds for kinds in VALUE_GROUPS
                      if dtype.kind in kinds), None)
        if any(size != 1 for size in shape) or group is None or (
            found not in (None, group)
        ):
            return False
        found = group
    values = found is not None

    return values


def read_values(root: Path, values: Values) -> pd.Series:
    """
    1 件に 1 つの値のファイルを読んで, 表の列にする関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    values: Values
        ファイルの場所と, 件との対応 (all_values で確かめたもの)

    Returns
    ----------
    column: pd.Series
        件ごとの値 (ファイルの無い件と, 空か空白だけの文字は欠損)

    Raises
    ----------
    ValueError
        文字を読めない場合
    """
    ends = np.cumsum(values.lengths)
    parts, spots = [], []
    for place, length, end in zip(values.files, values.lengths, ends):
        if place is None:
            continue
        held = load_array(root / place).reshape(-1)
        if held.dtype.kind == "S":
            held = decode_column(held, place)
        parts.append(held if values.timed else np.repeat(held, length))
        spots.append(np.arange(end - length, end))
    joined = np.concatenate(parts)
    column = pd.Series(joined)
    if joined.dtype.kind == "U":
        column[np.char.strip(joined) == ""] = np.nan
    column.index = np.concatenate(spots)
    column = column.reindex(range(int(ends[-1])))

    return column


def value_kind(column: str, places: list[str]) -> str:
    """
    1 件に 1 つの値の列の名前から, 種類の名前を返す関数

    種類の名前が, 読み込みが作る列 (mean など) と重なると, 列の名前の後ろに _array
    が付く (free_column). 書き出したデータセットの設定には, 列の名前が残る

    Parameters
    ----------
    column: str
        設定で選んだ正解の名前
    places: list[str]
        読むディレクトリからの, 配列のファイルの場所

    Returns
    ----------
    name: str
        種類の名前 (場所のどれかに入っている名前なら, そのまま)
    """
    name = column
    while name.endswith(f"_{BESIDE}") and not any(
        name in place for place in places
    ):
        name = name.removesuffix(f"_{BESIDE}")

    return name


def value_record(
    name: str, column: str, values: Values, items: list[str],
    extra: list[str]
) -> dict:
    """
    表の列にした種類の, 記録を作る関数

    Parameters
    ----------
    name: str
        種類の名前
    column: str
        表の列の名前
    values: Values
        ファイルの場所と, 件との対応
    items: list[str]
        入力のファイルの場所 (values の files と同じ並び)
    extra: list[str]
        組になる入力の無いファイルの場所

    Returns
    ----------
    record: dict
        place (種類の名前), column (列の名前), missing (値の無い入力のファイルの
        数), missing_examples, extra (使わないファイルの数), extra_examples
    """
    lost = [item for item, file in zip(items, values.files) if file is None]
    record = {
        "place": name, "column": column,
        "missing": len(lost), "missing_examples": lost[:EXAMPLES],
        "extra": len(extra), "extra_examples": extra[:EXAMPLES],
    }

    return record
