"""
学習用と検証用に入った元の行の指紋 (推論で学習に使った行を見分けるため)
"""
import datetime as dt
import hashlib
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ml_eda.neighbors import NEIGHBOR_STEP, neighbor_names
from ml_eda.recipe import BUILTIN_STEPS, STEPS
from ml_eda.written import made_columns, used_columns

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

# モデルが使う列だけで作った指紋を入れる配列の名前の, 頭に付ける文字
USED_PREFIX = "used_"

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
    digests = text_digests(texts) if texts else [b""] * len(frame)

    return digests


def text_digests(texts: list[list[str]]) -> list[bytes]:
    """
    列ごとの文字の並びから, 行ごとの指紋を作る関数

    Parameters
    ----------
    texts: list[list[str]]
        列ごとの column_texts の値 (1 列以上)

    Returns
    ----------
    digests: list[bytes]
        行ごとの SHA-256 の先頭 16 バイト
    """
    digests = [
        hashlib.sha256(VALUE_SEP.join(values).encode("utf-8"))
        .digest()[:DIGEST_BYTES]
        for values in zip(*texts)
    ]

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


def model_columns(
    frame: pd.DataFrame, recipe: dict, features: list[str],
    columns: list[str], targets: list[str]
) -> list[str]:
    """
    元の行で比べる列から, 値がモデルの入力に届く列を選ぶ関数

    条件の印か, 日時の一部だけが届く列は入れない. データセットは人に渡すことが
    あり, 外した列 (生年月日や年収など) の値を, 残した列の値と指紋から総当たりで
    当てられるため

    Parameters
    ----------
    frame: pd.DataFrame
        読み込みが返した元の表
    recipe: dict
        当てはめた値を含むレシピ (steps と materials を見る)
    features: list[str]
        学習に使う列 (前処理の後の名前)
    columns: list[str]
        元の行で比べる列 (compared_columns)
    targets: list[str]
        目的変数 (正解の列) の名前

    Returns
    ----------
    used: list[str]
        列の名前 (columns の順). 使う列を全て選べなければ空 (足りない列で
        比べると, 違う行を同じ行と読むため). 選べないのは, 入力データを足した表,
        register_step で足した手順のある表と, neighbor_rows か読み込みで作る
        列を使う表
    """
    steps = recipe.get("steps") or []
    if recipe.get("materials") or any(
        spec["op"] not in BUILTIN_STEPS
        or STEPS[spec["op"]] is not BUILTIN_STEPS[spec["op"]]
        for spec in steps
    ):
        return []
    # neighbor_rows が作る列 (外した元の列と同じ名前にもなる) と, その列から
    # 作った列は, 元の列が分からない
    names = [str(name) for name in frame.columns]
    known = set(names)
    for spec in steps:
        if spec["op"] == NEIGHBOR_STEP:
            # (columns が auto なら, 選んだ列は当てはめた値 state にある)
            known.difference_update(
                neighbor_names({**spec, **(spec.get("state") or {})})
            )
        for name, origin in made_columns(spec).items():
            if origin in known:
                known.add(name)
            else:
                known.discard(name)
    if not known.issuperset(features):
        return []
    reached, marked, _ = used_columns(names, steps, features)
    if not (reached | marked) - set(targets) <= set(columns):
        return []
    used = [name for name in columns if name in reached]

    return used


def split_digests(
    texts: dict[str, dict[str, list[str]]], columns: Sequence[str]
) -> tuple[dict[str, np.ndarray], int]:
    """
    選んだ列の値の指紋を, 分割ごとに並べる関数

    Parameters
    ----------
    texts: dict[str, dict[str, list[str]]]
        分割の名前と列の名前から, column_texts の値
    columns: Sequence[str]
        比べる列 (1 列以上)

    Returns
    ----------
    found: tuple[dict[str, np.ndarray], int]
        分割の名前から指紋の並び (重なりを除いて小さい順) と, 全ての分割を
        合わせて重なりを除いた指紋の数
    """
    arrays: dict[str, np.ndarray] = {}
    found_all: set = set()
    for split, values in texts.items():
        digests = set(text_digests([values[name] for name in columns]))
        found_all |= digests
        arrays[split] = np.array(sorted(digests), dtype=f"S{DIGEST_BYTES}")
    found = (arrays, len(found_all))

    return found


def write_learned(
    frame: pd.DataFrame, positions: dict, columns: list[str],
    directory: Path, used: Sequence[str] = ()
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
    used: Sequence[str] = ()
        モデルが値を使う列 (model_columns. 選べなければ空)

    Returns
    ----------
    written: bool
        書いたか (比べる列が無ければ書かない)
    """
    if not columns:
        return False
    # 指紋は学習用と検証用の行だけで作る (テスト用の行は使わない)
    parts = {
        name: frame.iloc[[int(row) for row in positions.get(name, [])]]
        for name in LEARNED_SPLITS
    }
    rows = sum(len(part) for part in parts.values())
    texts = {
        split: {name: column_texts(part[name]) for name in columns}
        for split, part in parts.items()
    }
    arrays, unique = split_digests(texts, columns)
    arrays[COLUMNS_KEY] = np.array(columns, dtype=str)
    # 形のバージョンと, 行の数と重なりを除いた指紋の数 (読む側が, 行を
    # 見分けられる表かを決めるため)
    arrays["format_version"] = np.array(LEARNED_FORMAT_VERSION)
    arrays["rows"] = np.array(rows)
    arrays["unique"] = np.array(unique)

    # 使わない列の値だけが違う行も分かるように, 使う列だけの指紋も足す.
    # 行を見分けられないときは書かない (読む側が使わない値を残さないため)
    if used and list(used) != columns:
        picked, unique = split_digests(texts, used)
        if distinguishable(rows, unique):
            arrays.update({f"{USED_PREFIX}{name}": value
                           for name, value in picked.items()})
            arrays[f"{USED_PREFIX}{COLUMNS_KEY}"] = np.array(used, dtype=str)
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
