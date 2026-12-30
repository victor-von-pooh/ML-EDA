"""
点群のファイルの中に, 座標と並べて書いた点ごとの値 (.ply の property float pressure な
ど) を, 点群と組にした配列として読む部品

- 座標, 色, 法線のほかの列を, 点ごとの値とみなす. ux, uy, uz や f_dc_0, f_dc_1, f_dc_2
  のように 1 つの量を分けて書いた列は, 1 点に 3 個の値としてまとめる
- 表の列には shape/000.ply/pressure のように, ファイルの場所と値の名前を書く. 中身は使う
  ときに読む
- 正解がほかにあるデータと, 全ての点で同じ値は, 書き出しの下書きに入れない. 強度や印の列
  を持つファイルは多く, 今まで読めていたデータの課題を変えないため
"""
import re
from pathlib import Path
from typing import Any, NamedTuple, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ml_eda.media import (
    COLOR_KEYS, METADATA_KINDS, NORMAL_KEYS, cloud_table
)
from ml_eda.paired import (
    CLOUD_LAYOUT, Group, describe_group, free_column, material_name
)

# 値とみなさない列. 詰めた色と透明度は, 色の列があるときだけ
PACKED_COLORS = ("rgb", "rgba", "alpha", "a")

# 1 つの量を分けて書いた列の名前. 前半が量の名前
PARTED = re.compile(r"(.+?)(_?)([xyz]|[0-9]+)")


class Field(NamedTuple):
    """
    点群のファイルの中の, 点ごとの値の 1 つ

    Attributes
    ----------
    columns: list[str]
        まとめた列の名前 (1 点に 1 個の値なら 1 つ)
    shape: tuple[int, ...]
        配列の形
    dtype: Any
        型
    low: float
        最小 (数でない値は除く. 数の値が無ければ inf)
    high: float
        最大 (数の値が無ければ -inf)
    """
    columns: list[str]
    shape: tuple[int, ...]
    dtype: Any
    low: float
    high: float


def value_columns(names: Sequence[str]) -> dict[str, list[str]]:
    """
    点群の列の名前から, 点ごとの値の列を選び, 分けて書いた量をまとめる関数

    Parameters
    ----------
    names: Sequence[str]
        列の名前 (ファイルの順)

    Returns
    ----------
    groups: dict[str, list[str]]
        値の名前から, まとめる列の名前. x, y, z が全てそろう量と, 番号が 0 か 1 から続
        く量だけをまとめる. まとめた名前がほかの列と重なれば, 分けたままにする
    """
    known = {*"xyz"}
    for keys in (*COLOR_KEYS, *NORMAL_KEYS):
        if {*keys} <= {*names}:
            known.update(keys)
            known.update(PACKED_COLORS if keys in COLOR_KEYS else ())
    # (PCD は, 詰め物の列を _ と書く. 数が 2 つ以上なら __0, __1 の列になる)
    rest = [name for name in names
            if name not in known and name.strip("_0123456789")]

    # 分けて書いた量の候補. 前半と区切りが同じ列を集める
    parts: dict[tuple[str, str, bool], dict[str, str]] = {}
    for name in rest:
        match = PARTED.fullmatch(name)
        if match is not None:
            key = (match[1], match[2], match[3].isdigit())
            parts.setdefault(key, {})[match[3]] = name
    merged: dict[str, list[str]] = {}
    taken = {*names}
    for (stem, _, numbered), found in parts.items():
        ends = sorted(found, key=lambda end: (len(end), end))
        first = ends[0]
        whole = len(ends) > 1 and first in ("0", "1") and ends == [
            str(int(first) + k) for k in range(len(ends))
        ] if numbered else ends == [*"xyz"]
        if whole and stem not in taken:
            taken.add(stem)
            merged[stem] = [found[end] for end in ends]
    owners = {name: stem for stem, columns in merged.items()
              for name in columns}
    groups = {
        owners.get(name, name): merged.get(owners.get(name, ""), [name])
        for name in rest
    }

    return groups


def field_array(table: dict, columns: list[str]) -> np.ndarray:
    """
    点群の列の表から, 値の 1 つを配列にする関数

    Parameters
    ----------
    table: dict
        列の名前から, 点ごとの値の配列 (cloud_table)
    columns: list[str]
        まとめる列の名前

    Returns
    ----------
    array: np.ndarray
        (点の数) か, 2 つ以上の列なら (点の数, 列の数) の配列
    """
    array = np.asarray(table[columns[0]]) if len(columns) == 1 else (
        np.stack([table[name] for name in columns], axis=1)
    )

    return array


def cloud_fields(table: dict) -> dict[str, Field]:
    """
    点群の列の表から, 点ごとの値の形と範囲を求める関数

    Parameters
    ----------
    table: dict
        列の名前から, 点ごとの値の配列 (cloud_table)

    Returns
    ----------
    fields: dict[str, Field]
        値の名前から, 列と形と範囲 (座標と色と法線だけの点群なら空)
    """
    fields = {}
    for name, columns in value_columns([*table]).items():
        array = field_array(table, columns)
        known = array[np.isfinite(array)]
        low, high = (float(known.min()), float(known.max())) if (
            known.size
        ) else (np.inf, -np.inf)
        fields[name] = Field(columns, array.shape, array.dtype, low, high)

    return fields


def read_cloud_values(path: Union[str, Path], name: str) -> np.ndarray:
    """
    点群のファイルの中の, 点ごとの値の 1 つを読む関数

    Parameters
    ----------
    path: Union[str, Path]
        点群のファイル
    name: str
        値の名前. ux, uy, uz のように分けて書いた量は u

    Returns
    ----------
    values: np.ndarray
        (点の数) か (点の数, 1 点の値の数) の配列 (点群のファイルの順)

    Raises
    ----------
    ValueError
        その名前の値が無い場合
    """
    path = Path(path).expanduser()
    table = cloud_table(path)
    columns = value_columns([*table]).get(name)
    if columns is None:
        raise ValueError(f"{path.name} の中に、点ごとの値 {name} がありません。")
    values = field_array(table, columns)

    return values


def attach_fields(
    frame: pd.DataFrame, root: Path, items: list[str],
    fields: list[dict[str, Field]], records: list[dict], answered: bool
) -> tuple[pd.DataFrame, list[dict]]:
    """
    点群のファイルの中の点ごとの値の場所を, 表の列に足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        1 行が 1 件の表
    root: Path
        読むディレクトリ
    items: list[str]
        行ごとの点群の場所
    fields: list[dict[str, Field]]
        行ごとの cloud_fields の結果 (読めない点群は空)
    records: list[dict]
        組にした .npy の記録 (describe_group. 名前を重ねないために使う)
    answered: bool
        クラスのフォルダか, 正解の表か, 組にした .npy があるか

    Returns
    ----------
    attached: tuple[pd.DataFrame, list[dict]]
        列を足した表と, 値ごとの記録. describe_group の記録に, columns_inside (まと
        めた列の名前) と, 書き出しの下書きに入れないなら aside (全ての点で同じ値なら
        constant, ほかは answered) を足したもの
    """
    # 点群の件の順に初めて出てきた順
    names = [*dict.fromkeys(name for held in fields for name in held)]
    taken = {*frame.columns, *METADATA_KINDS["pointcloud"]["made"], "label"}
    used = {item["name"].lower() for item in records}
    counts: list[Optional[int]] = [
        next(iter(held.values())).shape[0] if held else None
        for held in fields
    ]
    frame, added = frame.copy(), []
    for name in names:
        held = {f"{item}/{name}": found[name]
                for item, found in zip(items, fields) if name in found}
        group = Group(free_column(name, taken), name, CLOUD_LAYOUT, [
            f"{item}/{name}" if name in found else None
            for item, found in zip(items, fields)
        ], [])
        places, record = describe_group(
            root, items, group, material_name(group.column, used), None,
            lambda _, place, base: (*held[place][1:3], None), counts
        )
        low = min(field.low for field in held.values())
        high = max(field.high for field in held.values())
        aside = "constant" if low >= high else (
            "answered" if answered else None
        )
        record["columns_inside"] = next(iter(held.values())).columns
        if aside is not None:
            record["aside"] = aside
        frame[group.column] = pd.Series(places, dtype=object)
        added.append(record)

    return frame, added
