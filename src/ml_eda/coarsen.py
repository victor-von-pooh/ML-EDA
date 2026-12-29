"""
数値の配列の格子を粗くする, 1 件ごとの前処理 coarsen_array. 細かい格子のままでは
学習のメモリが足りない課題のために, 隣り合う点を決めた数ずつ 1 点にまとめる

- 正解も同じ格子なら, 正解にも同じ割合でかける (align_array が, まとめる点の数を
  この手順から読む). 入力だけを粗くすると, 正解の位置と合わなくなるため
- 小数と複素数は平均する. 測れなかった所の印 (0 や -9999) や種類の番号がある配列は
  平均しない. 印と測れた値や, 違う種類の番号が混ざるのを防ぐため. 入力と正解の
  どちらかにあれば, 全てのチャンネルで同じ位置の 1 点を使う
- 割り切れない軸は, 終わりの点を使わない. 点の間隔を全ての位置でそろえるため
- dataset.yaml の arrays の shape は粗くした後の形で, 元の形は coarsened に書く.
  新しい 1 件は, 元の形で受け取る
"""
from itertools import chain
from math import prod
from typing import Any, Callable, Iterable, NamedTuple, Optional

import numpy as np

from ml_eda.arrayprep import magnitude
from ml_eda.data import Data
from ml_eda.names import PARAM_NAMES, STEP_PARAM_NAMES, quoted_step

# 格子を粗くする手順の名前
COARSE_STEP = "coarsen_array"

# まとめ方 (値を見て決める, 平均, 真ん中に近い 1 点)
METHODS = ("auto", "mean", "point")

# 整数だけの配列を, 印か種類の番号とみなす値の種類の数の上限 (8 ビットの画像の
# 明るさは, 1 枚に 100 種類ほどある)
KIND_LIMIT = 64

# 端の値 (最小か最大) を印とみなす, 他の値との隔たりの下限 (他の値の標準偏差の
# 倍数と, 最大の大きさに占める割合. 割合は, 同じ値の丸めの差を除くため) と, 他の
# 値が占める割合の下限 (点の音源のような, ほとんどが 0 で数点だけ値がある場の 0
# は, 印ではないため)
MARK_GAP = 2
MARK_SHARE = 0.001
FIELD_SHARE = 0.01

# 印と, 消える変化を調べる学習用の件数の上限. 書き出しの前に画面で伝えるときは, 手順を
# 変えるたびに読むので少なくする
CHECKED_ITEMS, EARLY_ITEMS = 10, 3

# 粗くして消える変化を伝える, 値のばらつきに占める割合の下限 (波では, 1 つの波長に
# 残る点が 4 つより少なくなると, この割合を超える)
LOST_LIMIT = 0.2


class Plan(NamedTuple):
    # 入力と正解の, 軸ごとの 1 つにまとめる点の数 (正解の配列が無ければ None)
    cells: list[int]
    target_cells: Optional[list[int]]


def quoted_param(name: str) -> str:
    """
    格子を粗くする手順の引数を, 画面の文に書く形にする関数

    Parameters
    ----------
    name: str
        引数の名前

    Returns
    ----------
    text: str
        「1 つにまとめる点の数」の形の文字
    """
    own = STEP_PARAM_NAMES.get(COARSE_STEP, {})
    text = f"「{own.get(name, PARAM_NAMES[name])}」"

    return text


def is_count(value: Any) -> bool:
    """
    値が 1 以上の整数かを返す関数

    Parameters
    ----------
    value: Any
        レシピの値

    Returns
    ----------
    found: bool
        1 以上の整数なら True (真偽値は False)
    """
    found = isinstance(value, (int, np.integer)) and not isinstance(
        value, bool
    ) and value >= 1

    return found


def check_coarse_params(spec: dict) -> None:
    """
    格子を粗くする手順の引数を, 中身を読まずに確かめる関数

    Parameters
    ----------
    spec: dict
        手順 (op と引数)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        まとめる点の数が 1 以上の整数でも, その並びでもない場合と, まとめ方が
        決まった値でない場合
    """
    for name in ("cells", "target_cells"):
        value = spec.get(name)
        if value is None or is_count(value):
            continue
        if not isinstance(value, (list, tuple)) or not value or not all(
            is_count(size) for size in value
        ):
            raise ValueError(
                f"{quoted_step(COARSE_STEP)}の{quoted_param(name)}は、1 以上の"
                "整数か、軸ごとの整数の並び ([1, 2, 2] など) にしてください: "
                f"{value}"
            )
    method = spec.get("method")
    if method is not None and method not in METHODS:
        raise ValueError(
            f"{quoted_step(COARSE_STEP)}の{quoted_param('method')}は "
            f"{', '.join(METHODS)} のどれかにしてください: {method}"
        )


def axis_cells(value: Any, space: tuple, name: str) -> list[int]:
    """
    まとめる点の数を, 空間の軸ごとの並びにする関数

    Parameters
    ----------
    value: Any
        レシピの値 (整数か, 軸ごとの整数の並び)
    space: tuple
        1 件の空間の軸の長さ
    name: str
        引数の名前 (cells か target_cells)

    Returns
    ----------
    cells: list[int]
        軸ごとのまとめる点の数

    Raises
    ----------
    ValueError
        並びの長さが軸の数と違う場合と, まとめる点の数が軸の長さを超える場合
    """
    cells = [int(value)] * len(space) if is_count(value) else [
        int(size) for size in value
    ]
    head = f"{quoted_step(COARSE_STEP)}の{quoted_param(name)}"
    if len(cells) != len(space):
        raise ValueError(
            f"{head}を {len(cells)} つ書いていますが、1 件の格子 {space} の軸は "
            f"{len(space)} つです。軸の数だけ書いてください。"
        )
    if any(cell > size for cell, size in zip(cells, space)):
        one = " 短い軸をまとめないときは、その軸を 1 にして [1, 2, 2] のように"
        raise ValueError(
            f"{head} ({', '.join(map(str, cells))}) が、1 件の格子 {space} の"
            f"軸の長さを超えています。{one.strip()}書いてください。"
        )

    return cells


def coarse_step(steps: Optional[list]) -> Optional[dict]:
    """
    1 件ごとの前処理から, 格子を粗くする手順を返す関数

    Parameters
    ----------
    steps: Optional[list]
        item_steps

    Returns
    ----------
    found: Optional[dict]
        手順 (無ければ None)
    """
    found = next((
        spec for spec in steps or []
        if isinstance(spec, dict) and spec.get("op") == COARSE_STEP
    ), None)

    return found


def coarse_plan(step: dict, sides: dict, paired: bool) -> Plan:
    """
    入力と正解の格子から, 軸ごとのまとめる点の数を決める関数

    Parameters
    ----------
    step: dict
        格子を粗くする手順
    sides: dict
        読み込みの記録の arrays (input と target の shape を読む)
    paired: bool
        正解の配列を書き出すか

    Returns
    ----------
    plan: Plan
        入力と正解の, 軸ごとのまとめる点の数

    Raises
    ----------
    ValueError
        まとめる点の数が格子と合わない場合, 正解の配列が無いのに正解でまとめる
        点の数を書いた場合, 同じ格子なのに入力と違う数を書いた場合, 格子が
        違うのに正解でまとめる点の数を書いていない場合
    """
    space = tuple(int(size) for size in sides["input"]["shape"][1:])
    cells = axis_cells(step["cells"], space, "cells")
    asked = step.get("target_cells")
    head = f"{quoted_step(COARSE_STEP)}の{quoted_param('target_cells')}"
    if not paired:
        if asked is not None:
            raise ValueError(
                f"{head}は、正解も数値の配列のときだけ書けます。消してください。"
            )
        return Plan(cells, None)

    # 格子が同じなら同じ割合. 違うときは, 片方だけが粗くなったことに気付けない
    # ので, 書いてもらう
    other = tuple(int(size) for size in sides["target"]["shape"][1:])
    if asked is None:
        if other != space:
            raise ValueError(
                f"入力の格子 {space} と正解の格子 {other} が違うので、{head}も"
                "書いてください。正解を粗くしないなら 1 と書きます。"
            )
        return Plan(cells, list(cells))
    target_cells = axis_cells(asked, other, "target_cells")
    if other == space and target_cells != cells:
        raise ValueError(
            f"入力と正解は同じ格子 {space} なので、同じ割合で粗くします。{head}を"
            "消すか、入力と同じ数にしてください。"
        )

    return Plan(cells, target_cells)


def coarse_space(space: Iterable[int], cells: list[int]) -> tuple:
    """
    粗くした後の, 空間の軸の長さを返す関数

    Parameters
    ----------
    space: Iterable[int]
        元の空間の軸の長さ
    cells: list[int]
        軸ごとのまとめる点の数

    Returns
    ----------
    coarse: tuple
        粗くした後の長さ (割り切れない分は切り捨て)
    """
    coarse = tuple(int(size) // cell for size, cell in zip(space, cells))

    return coarse


def block_means(item: np.ndarray, cells: list[int]) -> np.ndarray:
    """
    隣り合う点を決めた数ずつ平均する関数

    Parameters
    ----------
    item: np.ndarray
        (チャンネル, 空間...) の配列
    cells: list[int]
        軸ごとのまとめる点の数

    Returns
    ----------
    means: np.ndarray
        (チャンネル, 粗くした空間...) の float64 か complex128 の配列
    """
    # 軸ごとに (区切りの番号, 区切りの中の位置) に分け, 中の位置で平均
    counts = coarse_space(item.shape[1:], cells)
    kept = item[(slice(None), *(
        slice(count * cell) for count, cell in zip(counts, cells)
    ))]
    blocks = kept.reshape(
        item.shape[0], *chain.from_iterable(zip(counts, cells))
    )
    means = blocks.mean(
        axis=tuple(range(2, blocks.ndim, 2)),
        dtype=np.complex128 if np.iscomplexobj(item) else np.float64
    )

    return means


def coarsen(item: np.ndarray, cells: list[int], method: str) -> np.ndarray:
    """
    1 件の配列の格子を粗くする関数

    Parameters
    ----------
    item: np.ndarray
        (チャンネル, 空間...) の配列
    cells: list[int]
        軸ごとのまとめる点の数
    method: str
        mean (平均) か point (真ん中に近い 1 点)

    Returns
    ----------
    coarse: np.ndarray
        (チャンネル, 粗くした空間...) の, 同じ型の配列
    """
    if all(cell == 1 for cell in cells):
        return item
    if method == "mean":
        coarse = block_means(item, cells).astype(item.dtype)
        return coarse

    # 偶数個の真ん中は点の間にあるので, 後ろ側の点
    counts = coarse_space(item.shape[1:], cells)
    coarse = np.ascontiguousarray(item[(slice(None), *(
        slice(cell // 2, count * cell, cell)
        for count, cell in zip(counts, cells)
    ))])

    return coarse


def coarsen_array(item: np.ndarray, params: dict, state: dict) -> np.ndarray:
    """
    1 件ごとの前処理として, 入力の格子を粗くする関数

    Parameters
    ----------
    item: np.ndarray
        (チャンネル, 空間...) の配列
    params: dict
        使わない (軸ごとの数とまとめ方は state)
    state: dict
        cells と method (settle_coarse が決めた値)

    Returns
    ----------
    coarse: np.ndarray
        (チャンネル, 粗くした空間...) の配列

    Raises
    ----------
    ValueError
        軸の数か長さが, 決めたときと合わない場合
    """
    cells = [int(cell) for cell in state["cells"]]
    axis_cells(cells, item.shape[1:], "cells")
    coarse = coarsen(item, cells, state["method"])

    return coarse


def coarsen_target(item: np.ndarray, steps: Optional[list]) -> np.ndarray:
    """
    正解の配列の格子を, 入力の手順で決めた値で粗くする関数

    Parameters
    ----------
    item: np.ndarray
        (チャンネル, 空間...) の配列
    steps: Optional[list]
        1 件ごとの前処理 (settle_coarse が値を決めたもの)

    Returns
    ----------
    coarse: np.ndarray
        粗くした配列 (格子を粗くする手順が無ければ, 元のまま)
    """
    step = coarse_step(steps)
    if step is None:
        return item
    state = step["state"]
    coarse = coarsen(item, state["target_cells"], state["method"])

    return coarse


def is_marked(values: np.ndarray) -> bool:
    """
    1 つのチャンネルに, 平均してはいけない値 (測れなかった所の印か種類の番号) が
    ありそうかを返す関数

    Parameters
    ----------
    values: np.ndarray
        1 件の 1 つのチャンネル

    Returns
    ----------
    marked: bool
        種類の少ない整数だけの場合と, 最小か最大の値が 2 か所以上にあり, 他の値
        から離れている場合に True. 全て同じ値なら False (平均しても変わらない)
    """
    whole = not np.iscomplexobj(values)
    flat = (values if whole else magnitude(values)).ravel()
    low, high = flat.min(), flat.max()
    if low == high:
        return False
    if whole and np.array_equal(flat, np.rint(flat)) and (
        len(np.unique(flat)) <= KIND_LIMIT
    ):
        return True

    # 測れなかった所を 0 や -9999 で埋めた場. 値がその値まで続いている場 (壁で 0 に
    # なる流れなど) は離れないので, 印とみなさない. 複素数は, 大きさが場所ごとに
    # 一定の波もあるので, 0 で埋めた所だけを見る
    marked = False
    edges = (low, high) if whole else ((low,) if low == 0 else ())
    least = MARK_SHARE * float(max(abs(low), abs(high)))
    for edge in edges:
        same = flat == edge
        rest = flat[~same].astype(np.float64)
        if same.sum() < 2 or len(rest) < max(2, FIELD_SHARE * len(flat)):
            continue
        # 他の値が全て同じなら, 測った場ではない (0 の中の音源など)
        gap, spread = np.abs(rest - float(edge)).min(), rest.std()
        marked = marked or bool(
            spread > 0 and gap > max(MARK_GAP * spread, least)
        )

    return marked


def detail_sums(
    item: np.ndarray, cells: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """
    1 件の値のばらつきのうち, まとめる点の中の変化を, チャンネルごとに求める関数

    Parameters
    ----------
    item: np.ndarray
        (チャンネル, 空間...) の配列
    cells: list[int]
        軸ごとのまとめる点の数

    Returns
    ----------
    sums: tuple[np.ndarray, np.ndarray]
        まとめる点の中の変化の二乗和と, 全ての点の二乗和 (どちらもチャンネル
        ごとの float64 の配列で, 件の平均からの差で求める)
    """
    # 使わない終わりの点を除いてから, 件の平均との差を取る
    counts = coarse_space(item.shape[1:], cells)
    kept = item[(slice(None), *(
        slice(count * cell) for count, cell in zip(counts, cells)
    ))]
    axes = tuple(range(1, item.ndim))
    wide = np.complex128 if np.iscomplexobj(item) else np.float64
    moved = kept - kept.mean(axis=axes, keepdims=True, dtype=wide)
    whole = (np.abs(moved) ** 2).sum(axis=axes)
    left = (np.abs(block_means(moved, cells)) ** 2).sum(axis=axes)
    sums = (np.maximum(whole - left * prod(cells), 0), whole)

    return sums


def survey(
    items: Iterable[np.ndarray], cells: list[int]
) -> tuple[bool, np.ndarray]:
    """
    学習用の件から, 平均してはいけない値があるかと, 粗くして消える変化の割合を
    求める関数

    Parameters
    ----------
    items: Iterable[np.ndarray]
        (チャンネル, 空間...) の配列の並び (1 件以上)
    cells: list[int]
        軸ごとのまとめる点の数

    Returns
    ----------
    found: tuple[bool, np.ndarray]
        平均してはいけない値がありそうかと, チャンネルごとの消える割合 (0 から
        1. 値の変化が無いチャンネルは 0)
    """
    marked = False
    inside: Any = 0.0
    whole: Any = 0.0
    for item in items:
        marked = marked or any(is_marked(channel) for channel in item)
        part, total = detail_sums(item, cells)
        inside, whole = inside + part, whole + total
    shares = np.divide(
        inside, whole, out=np.zeros_like(whole), where=whole > 0
    )

    return marked, shares


def settle_coarse(
    data: Data, recipe: dict, load: Callable[[int], np.ndarray],
    rows: list[int], limit: int = CHECKED_ITEMS
) -> list[str]:
    """
    格子を粗くする手順の, 軸ごとの数とまとめ方を学習用の件から決める関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        レシピ (格子を粗くする手順の state に, 決めた値を書き込む)
    load: Callable[[int], np.ndarray]
        元のデータの位置から入力の 1 件を読む関数
    rows: list[int]
        学習用の件の, 元のデータの位置 (1 件以上)
    limit: int = CHECKED_ITEMS
        調べる件数の上限

    Returns
    ----------
    notes: list[str]
        まとめ方と, 粗くして消える変化の注意 (手順が無ければ空)

    Raises
    ----------
    ValueError
        まとめる点の数が格子と合わない場合 (coarse_plan)
    """
    step = coarse_step(recipe.get("item_steps"))
    if step is None:
        return []

    # 入力と正解の片方にだけ印があっても, 両方で同じ位置の値を使う
    sides = data.source["arrays"]
    plan = coarse_plan(step, sides, bool(recipe.get("target_steps")))
    readers = {"input": load, "target": lambda index: target_item(
        data, recipe["target"], index
    )}
    chosen = np.linspace(
        0, len(rows) - 1, min(len(rows), limit)
    ).astype(int)
    planned = {"input": plan.cells}
    if plan.target_cells is not None:
        planned["target"] = plan.target_cells
    found = {
        key: survey((readers[key](rows[index]) for index in chosen), cells)
        for key, cells in planned.items() if any(cell > 1 for cell in cells)
    }
    marked = any(result[0] for result in found.values())
    asked = step.get("method") or "auto"
    method = ("point" if marked else "mean") if asked == "auto" else asked
    step["state"] = {
        "cells": plan.cells, "target_cells": plan.target_cells,
        "method": method
    }

    # 平均しない理由と, 平均すると混ざること
    notes = []
    if marked and asked == "auto":
        notes.append(
            "測れなかった所の印か、種類の番号とみられる値があるので、平均せずに"
            "真ん中に近い 1 点の値を使います。平均してよい値なら、"
            f"{quoted_step(COARSE_STEP)}の{quoted_param('method')}を mean に"
            "してください。"
        )
    if marked and asked == "mean":
        notes.append(
            "測れなかった所の印か、種類の番号とみられる値も平均しています。混ぜて"
            f"はいけない値なら、{quoted_step(COARSE_STEP)}の"
            f"{quoted_param('method')}を point にしてください。"
        )
    lost = {key: shares for key, (_, shares) in found.items()
            if shares.max() >= LOST_LIMIT}
    notes += [lost_note(sides, lost)] if lost else []

    return notes


def target_item(data: Data, column: str, index: int) -> np.ndarray:
    """
    元のデータの位置から, 正解の配列の 1 件を読む関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    column: str
        正解の件の名前を持つ列
    index: int
        元のデータの位置

    Returns
    ----------
    item: np.ndarray
        (チャンネル, 空間...) の配列

    Raises
    ----------
    ValueError
        正解の配列を読む関数の無いデータの場合
    """
    if data.file_loader is None:
        raise ValueError(
            "このデータからは正解の配列を読めません。読み込みの設定で正解の"
            "配列を選んで、読み込み直してください。"
        )
    item = data.file_loader(data.frame[column].iloc[index])

    return item


def lost_note(sides: dict, lost: dict[str, np.ndarray]) -> str:
    """
    粗くして消える変化が大きいことの注意を作る関数

    Parameters
    ----------
    sides: dict
        読み込みの記録の arrays (channels を読む)
    lost: dict[str, np.ndarray]
        input か target から, チャンネルごとの消える割合

    Returns
    ----------
    note: str
        入力と正解の, 最も多く消えるチャンネルの割合と, 直し方
    """
    labels = {"input": "入力", "target": "正解"}
    parts = "、".join(
        f"{labels[key]}の「{sides[key]['channels'][int(shares.argmax())]}」で "
        f"{shares.max():.0%}" for key, shares in lost.items()
    )
    note = (
        "粗くすると、細かい変化の多くが消えて学習に渡りません。1 点にまとめる点の"
        f"中の変化が、値のばらつきのうち、{parts} を占めます。細かい波や小さい領域、"
        f"細い線が要る課題では、{quoted_param('cells')}を小さくしてください。"
    )

    return note


def cells_text(cells: list[int]) -> str:
    """
    まとめる点の数を, 文に書く形にする関数

    Parameters
    ----------
    cells: list[int]
        軸ごとのまとめる点の数

    Returns
    ----------
    text: str
        「どの軸も 2 点」か「軸ごとに 1、2、2 点」
    """
    text = f"どの軸も {cells[0]} 点" if len(set(cells)) == 1 else (
        f"軸ごとに {'、'.join(map(str, cells))} 点"
    )

    return text


def shape_notes(data: Data, recipe: dict) -> list[str]:
    """
    格子がどう変わるかと, 使わない点の注意を, 中身を読まずに作る関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        レシピ

    Returns
    ----------
    notes: list[str]
        元の格子, まとめる点の数, 粗くした格子と, 割り切れない軸の点. 正解も
        粗くするなら, 推論の答えの格子も (手順が無ければ空)

    Raises
    ----------
    ValueError
        まとめる点の数が格子と合わない場合 (coarse_plan)
    """
    step = coarse_step(recipe.get("item_steps"))
    if step is None:
        return []
    sides = data.source["arrays"]
    plan = coarse_plan(step, sides, bool(recipe.get("target_steps")))
    planned = [("入力", sides["input"], plan.cells)]
    if plan.target_cells is not None:
        same = sides["target"]["shape"][1:] == sides["input"]["shape"][1:]
        planned = (
            [("入力と正解", sides["input"], plan.cells)] if same
            else [*planned, ("正解", sides["target"], plan.target_cells)]
        )
    notes = []
    for label, side, cells in planned:
        if all(cell == 1 for cell in cells):
            continue
        space = tuple(int(size) for size in side["shape"][1:])
        coarse = coarse_space(space, cells)
        notes.append(
            f"{label}の格子を、{cells_text(cells)}ずつまとめて {space} から "
            f"{coarse} にします。"
            + ("" if label == "入力" else
               "推論の答えも、この粗い格子で出ます。")
        )
        left = sorted({
            (size, cell) for size, cell in zip(space, cells) if size % cell
        })
        notes += [
            f"{label}の長さ {size} の軸は {cell} で割り切れないので、終わりの "
            f"{size % cell} 点は使いません。" for size, cell in left
        ]

    return notes


def coarse_side(side: dict, cells: list[int], method: str) -> dict:
    """
    入力か正解の説明を, 粗くした後の形にする関数

    Parameters
    ----------
    side: dict
        読み込みの記録の arrays の input か target
    cells: list[int]
        軸ごとのまとめる点の数
    method: str
        まとめ方 (mean か point)

    Returns
    ----------
    described: dict
        shape を粗くした後の形にし, coarsened に元の形 (shape), まとめる点の数
        (cells), まとめ方 (method) を足した説明. 粗くしない配列は元のまま
    """
    if all(cell == 1 for cell in cells):
        return side
    channels, *space = [int(size) for size in side["shape"]]
    described = {
        **side, "shape": [channels, *coarse_space(space, cells)],
        "coarsened": {"shape": [channels, *space], "cells": list(cells),
                      "method": method},
    }

    return described


def coarse_sides(sides: dict, steps: Optional[list]) -> dict:
    """
    書き出す説明の arrays を, 格子を粗くした後の形にする関数

    Parameters
    ----------
    sides: dict
        読み込みの記録の arrays
    steps: Optional[list]
        1 件ごとの前処理 (settle_coarse が値を決めたもの)

    Returns
    ----------
    described: dict
        input と target の説明 (格子を粗くする手順が無ければ元のまま)
    """
    step = coarse_step(steps)
    if step is None:
        return sides
    state = step["state"]
    planned = {"input": state["cells"], "target": state["target_cells"]}
    described = {
        key: side if side is None or planned.get(key) is None
        else coarse_side(side, planned[key], state["method"])
        for key, side in sides.items()
    }

    return described
