"""
点群の 1 点ずつに値のある配列 (形の面の圧力や温度, 点ごとの向きなど) を, 点群の点と
同じ番号でそろえる部品

- 点群と組にした配列 (paired) の先頭の数が, 点の数と同じなら, 点ごとの値とみなす
- 点の数をそろえる手順は, 点群ごとに使う点を選ぶ. 値も同じ番号のものを選ぶ. 別々に選
  ぶと, 点と値の組が崩れるため
- 1 点に 1 つの値も, (点の数, 1) の形で書き出す. 点群の (点の数, 3) と軸の並びをそろ
  えるため. 1 点の値が行列 (応力の 3 x 3 など) なら, 行ごとに並べて (点の数, 9) にする
"""
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Optional, Sequence

import numpy as np

from ml_eda.itemprep import chosen_points

# 点の数と違う配列を, 点ごとの値の書き間違いかもしれないとみなす, 点の数に対する割合.
# カメラの位置のような, 点ごとでない小さな配列には伝えない
NEAR = 0.5

# 点の数と違う配列の 1 点の値が行列のときに, 書き間違いかもしれないとみなす, 行と列の
# 数の上限. 写真のような 3 つの軸の配列には伝えない
MATRIX_SIDE = 16


class Along(NamedTuple):
    """
    点群と組にした配列が, 点ごとの値かどうか

    Attributes
    ----------
    values: bool
        点ごとの値として読むか
    different: list[int]
        値の数が点の数と違う件の番号
    near: bool
        点ごとの値として読まないが, 値の数が点の数に近い件が半分より多いか
    """
    values: bool
    different: list[int]
    near: bool


def along_points(
    shapes: Mapping[int, tuple], counts: list[Optional[int]]
) -> Along:
    """
    組にした配列の形と点の数から, 点ごとの値かを決める関数

    Parameters
    ----------
    shapes: Mapping[int, tuple]
        件の番号から, 配列の形 (点の数, 1 点の値の軸...)
    counts: list[Optional[int]]
        件ごとの点の数 (読めない点群は None)

    Returns
    ----------
    along: Along
        半分より多い件で数が同じなら, 点ごとの値として読む
    """
    known = {index: shape for index, shape in shapes.items()
             if counts[index]}
    different = [index for index, shape in known.items()
                 if shape[:1] != (counts[index],)]
    values = 2 * len(different) < len(known)
    close = [
        index for index in different if known[index]
        and NEAR <= known[index][0] / counts[index] <= 1 / NEAR
        and (len(known[index]) < 3 or max(known[index][1:]) <= MATRIX_SIDE)
    ]
    along = Along(values, different, not values and (
        2 * len(close) > len(known)
    ))

    return along


def different_text(
    place: str, shape: Sequence[int], item: str, points: int
) -> str:
    """
    値の数が点の数と違うことを伝える文を作る関数

    Parameters
    ----------
    place: str
        配列の場所
    shape: Sequence[int]
        配列の形
    item: str
        点群の場所
    points: int
        点の数

    Returns
    ----------
    text: str
        文 (句点は付けない)
    """
    count = shape[0] if shape else 1
    text = f"{place} の値は {count:,} 点の分で、{item} の点の数 {points:,} と違います"

    return text


def mark_point_values(source: dict, kind: str, recipe: dict) -> None:
    """
    点ごとの値の入力データに, 点群と同じ点を選ぶ印を付ける関数

    レシピに書いていなくても付ける. 付けないと, 点を選んだ点群と値の組が崩れたまま書
    き出すため

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)
    kind: str
        先頭の入力データの種類
    recipe: dict
        レシピ (materials を書き換える)

    Returns
    ----------
    None
    """
    columns = {item["column"] for item in source.get("paired_arrays") or []
               if item.get("along")} if kind == "pointcloud" else set()
    for material in recipe.get("materials") or []:
        if material["kind"] != "array":
            continue
        material.pop("align", None)
        if material["column"] in columns:
            material["align"] = True


def is_point_values(material: dict) -> bool:
    """
    点ごとの値の入力データかを返す関数

    Parameters
    ----------
    material: dict
        mark_point_values を通したレシピの入力データ

    Returns
    ----------
    values: bool
        点群と同じ点を選ぶ配列か
    """
    values = material["kind"] == "array" and bool(material.get("align"))

    return values


def picked_values(
    values: np.ndarray, cloud: Any, steps: Optional[list]
) -> np.ndarray:
    """
    点ごとの値から, 点群の手順が選んだ点の値を取り出す関数

    Parameters
    ----------
    values: np.ndarray
        (点の数, 1 点の値の軸...) の配列. 1 点に 1 つなら (点の数) だけでもよい
    cloud: Any
        組の点群 (points を持つ辞書. 手順をかける前のもの) か, その場所
    steps: Optional[list]
        点群の手順 (item_steps)

    Returns
    ----------
    picked: np.ndarray
        (値の数, 選んだ点の数) の配列. 行列の値は, 行ごとに並べる. 数値の配列の手順をか
        けられるように, 値の軸を先頭に置く. 書き出すときは last_axis で (点の数, 値の数)
        に戻す

    Raises
    ----------
    ValueError
        値の数が点の数と違う場合
    """
    # 読み込みの部品は, この部品を使う側なので使うときに読む
    from ml_eda.media import read_cloud

    if isinstance(cloud, (str, Path)):
        cloud = read_cloud(cloud)
    points = np.asarray(cloud["points"], dtype=np.float64)
    table = np.atleast_1d(values)
    table = table.reshape(len(table), -1)
    if len(table) != len(points):
        raise ValueError(
            f"値の数 {len(table):,} が、点群の点の数 {len(points):,} と違います。"
        )
    for step in steps or []:
        if step["op"] == "sample_points":
            chosen = chosen_points(points, step)
            points, table = points[chosen], table[chosen]
    picked = table.T

    return picked


def last_axis(array: np.ndarray) -> np.ndarray:
    """
    点ごとの値の軸を, 点の軸の後ろに戻す関数

    Parameters
    ----------
    array: np.ndarray
        (値の数, 点の数) の配列

    Returns
    ----------
    turned: np.ndarray
        (点の数, 値の数) の配列
    """
    turned = array.T

    return turned
