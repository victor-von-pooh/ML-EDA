"""
数値の配列の 1 件の並びをそろえる関数と, 1 件ごとの前処理 standardize_array.
1 件の配列は, 元のファイルの軸の並びによらず (チャンネル, 空間...) に
そろえて扱う. 元の並びは channel_axis に残す (None はチャンネルの軸が無い, 0 は
1 件の配列の先頭, -1 は最後の軸がチャンネル). 値は標準化の引き算が終わるまで
元の桁のまま (to_float) 持ち, 書き出しで float32 にする
"""
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import numpy as np

# 数値として読む numpy の型の種類 (真偽値, 整数, 符号なしの整数, 小数)
NUMBER_KINDS = "biuf"

# float32 で表せる絶対値の上限
FLOAT32_LIMIT = float(np.finfo(np.float32).max)


def dtype_reason(dtype: np.dtype) -> Optional[str]:
    """
    数値の配列として読めない型なら, 理由と直し方の文を返す関数

    Parameters
    ----------
    dtype: np.dtype
        配列の型

    Returns
    ----------
    reason: Optional[str]
        「は」に続く理由と直し方 (読める型なら None)
    """
    # Python のオブジェクトの配列は pickle を使うので読まない. 形の違う
    # 件を並べて保存したときもこの型になる
    if dtype.hasobject:
        reason = (
            " Python のオブジェクトの配列なので読みません。件ごとに大きさが"
            "違う場合は同じ大きさにそろえ、数値の型に直して保存し直して"
            "ください。"
        )
        return reason
    if dtype.kind == "c":
        reason = (
            "複素数の配列なので読めません。実部と虚部を 2 つのチャンネルに"
            "分けて保存し直してください。"
        )
        return reason
    if dtype.kind not in NUMBER_KINDS:
        reason = (
            f"数値の配列ではないので読めません (型 {dtype})。数値の型に"
            "直して保存し直してください。"
        )
        return reason

    return None


def to_float32(array: np.ndarray) -> np.ndarray:
    """
    数値の配列を float32 にする関数

    Parameters
    ----------
    array: np.ndarray
        数値の配列

    Returns
    ----------
    converted: np.ndarray
        float32 の配列 (float32 で表せない大きさの値は無限大)
    """
    # 大きすぎる値は無限大になり, 無限大の確認で止まるので警告を出さない
    with np.errstate(over="ignore"):
        converted = np.asarray(array, dtype=np.float32)

    return converted


def to_float(array: np.ndarray) -> np.ndarray:
    """
    数値の配列を, 元の桁を落とさない小数の型にする関数

    Parameters
    ----------
    array: np.ndarray
        数値の配列

    Returns
    ----------
    converted: np.ndarray
        float32 で全ての値を表せる型 (float16, float32, 16 ビットまでの整数,
        真偽値) なら float32, 他は float64 の配列
    """
    # 101325 Pa の周りの 0.01 Pa の揺れは, 平均を引く前に float32 にすると
    # 消えるため. float64 を超える型の大きな値は無限大
    values = np.asarray(array)
    kept = np.float32 if np.can_cast(values.dtype, np.float32) else np.float64
    with np.errstate(over="ignore"):
        converted = np.asarray(values, dtype=kept)

    return converted


def read_array(path: Path) -> np.ndarray:
    """
    .npy のファイルから数値の配列を読む関数

    Parameters
    ----------
    path: Path
        .npy のファイル

    Returns
    ----------
    array: np.ndarray
        元の軸の並びの配列 (型は to_float と同じ. 1 つの数だけのファイルは
        長さ 1 の配列)

    Raises
    ----------
    ValueError
        .npy でない場合と, 数値の配列でない場合
    """
    # pickle は読まない. 型は中身より先に頭で確かめる
    with path.open("rb") as file:
        _, dtype = read_header(file)
    reason = dtype_reason(dtype)
    if reason is not None:
        raise ValueError(f"{path.name} は{reason}")
    array = np.atleast_1d(to_float(np.load(path, allow_pickle=False)))

    return array


def read_header(file: Any) -> tuple[tuple, np.dtype]:
    """
    .npy の頭から, 中身を読まずに形と型を読む関数

    Parameters
    ----------
    file: Any
        バイナリで開いた .npy のファイル

    Returns
    ----------
    header: tuple[tuple, np.dtype]
        配列の形と型

    Raises
    ----------
    ValueError
        .npy でない場合と, 頭の形式を知らない場合
    """
    # 1.0 と 2.0 の他 (3.0) は, 列の名前に日本語などを使う表の形だけ
    version = np.lib.format.read_magic(file)
    if version == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(file)
    elif version == (2, 0):
        shape, _, dtype = np.lib.format.read_array_header_2_0(file)
    else:
        raise ValueError(f".npy のバージョン {version} は読めません。")
    header = (tuple(int(size) for size in shape), dtype)

    return header


def channels_first(
    array: np.ndarray, channel_axis: Optional[int]
) -> np.ndarray:
    """
    1 件の配列を, 元の軸の並びから (チャンネル, 空間...) にする関数

    Parameters
    ----------
    array: np.ndarray
        元の軸の並びの 1 件
    channel_axis: Optional[int]
        チャンネルの軸 (None は無い, 0 は先頭, -1 は最後)

    Returns
    ----------
    item: np.ndarray
        (チャンネル, 空間...) の配列 (チャンネルの軸が無ければチャンネルは
        1 つ. 型は to_float と同じ)
    """
    # 軸の無い配列には長さ 1 の軸を足す
    moved = (
        array[None] if channel_axis is None
        else np.moveaxis(array, channel_axis, 0)
    )
    item = np.ascontiguousarray(to_float(moved))

    return item


def original_axes(
    array: np.ndarray, channel_axis: Optional[int]
) -> np.ndarray:
    """
    (チャンネル, 空間...) の 1 件を, 元の軸の並びに戻す関数 (推論の出力を,
    正解のファイルと同じ並びで保存するため)

    Parameters
    ----------
    array: np.ndarray
        (チャンネル, 空間...) の配列
    channel_axis: Optional[int]
        元の並びのチャンネルの軸 (dataset.yaml の arrays の
        channel_axis)

    Returns
    ----------
    restored: np.ndarray
        元の軸の並びの配列 (channels_first の逆)

    Raises
    ----------
    ValueError
        チャンネルの軸の無い並びに, 2 つ以上のチャンネルを戻す場合
    """
    # 軸の無い並びに戻せるのは 1 チャンネルだけ
    if channel_axis is None and array.shape[0] != 1:
        raise ValueError(
            f"チャンネルが {array.shape[0]} つある配列は、チャンネルの軸の"
            "無い並びに戻せません。"
        )
    restored = np.ascontiguousarray(
        array[0] if channel_axis is None
        else np.moveaxis(array, 0, channel_axis)
    )

    return restored


def array_item(
    item: Union[str, Path, np.ndarray], side: dict
) -> np.ndarray:
    """
    新しい 1 件の配列を, 学習のときと同じ (チャンネル, 空間...) の並びに
    そろえる関数

    Parameters
    ----------
    item: Union[str, Path, np.ndarray]
        元の軸の並びの .npy の場所か配列. 既に (チャンネル, 空間...) に
        そろえた配列 (Data.load_item の結果など) と, 元の並びに長さ 1 の
        チャンネルを足した配列も渡せる
    side: dict
        dataset.yaml の arrays の input か target (shape と channel_axis
        を使う)

    Returns
    ----------
    array: np.ndarray
        side の shape の配列 (型は to_float と同じ)

    Raises
    ----------
    ValueError
        数値の配列でない場合, 形が学習のときと違う場合, NaN か無限大が
        ある場合, float32 で表せない大きさの値がある場合
    """
    # 場所はファイルから読み, 配列は型を確かめる
    stored = False
    if isinstance(item, (str, Path)):
        stored = True
        raw = read_array(Path(item).expanduser())
    else:
        raw = np.asarray(item)
        reason = dtype_reason(raw.dtype)
        if reason is not None:
            raise ValueError(f"渡した配列は{reason}")

    # 元の並びか, そろえ終えた並びのどちらかだけ. 2 つの形が同じ (軸の
    # 長さが全て同じ) なら, ファイルは元の並び, 配列はそろえ終えた並び
    ready, original = tuple(side["shape"]), raw_shape(side)

    # 入力だけのファイルは, 正解の形からチャンネルの軸を決められず, 軸の無い
    # 並びとして読むことがある. 足した長さ 1 の軸を除けば元の並び
    if raw.shape == (1, *original) and raw.shape != ready:
        raw, stored = raw[0], True
    if raw.shape not in (ready, original):
        raise ValueError(
            f"配列の形 {raw.shape} が、学習に使った形 {original} と"
            "違います。同じ形にそろえてください。"
        )
    aligned = raw.shape == ready and not (stored and ready == original)
    array = (
        to_float(raw) if aligned
        else channels_first(raw, side["channel_axis"])
    )
    if not np.isfinite(array).all():
        raise ValueError(
            "配列に値の無い位置 (NaN) か無限大があります。値を埋めてから"
            "渡してください。"
        )
    if np.abs(array).max() > FLOAT32_LIMIT:
        raise ValueError(
            "配列に、大きすぎて学習に使う float32 で表せない値があります。"
            "学習に使った配列と同じ単位の値を渡してください。"
        )

    return array


def raw_shape(side: dict) -> tuple:
    """
    (チャンネル, 空間...) の形から, 元の軸の並びの形を返す関数 (画面の文に
    元のファイルの形で書くため)

    Parameters
    ----------
    side: dict
        shape と channel_axis を持つ辞書

    Returns
    ----------
    shape: tuple
        元の軸の並びの形
    """
    # チャンネルの長さを元の位置に戻す
    channels, *space = [int(size) for size in side["shape"]]
    axis = side["channel_axis"]
    if axis is None:
        shape = tuple(space)
    elif axis == 0:
        shape = (channels, *space)
    else:
        shape = (*space, channels)

    return shape


def channel_stats(items: Iterable[np.ndarray]) -> dict:
    """
    (チャンネル, 空間...) の配列の並びから, チャンネルごとの平均, 標準偏差,
    最小, 最大を求める関数

    Parameters
    ----------
    items: Iterable[np.ndarray]
        (チャンネル, 空間...) の配列の並び

    Returns
    ----------
    stats: dict
        mean, std, min, max (どれもチャンネルごとの float64 の配列)

    Raises
    ----------
    ValueError
        件が無い場合と, チャンネルの数がそろわない場合
    """
    # チャンネルごとの和と二乗和を 1 件ずつ足す (全てを並べない).
    # 最初の値を引いてから足すのは, 101325 Pa の周りの小さな揺れのように
    # 平均に比べて標準偏差が小さい量で, 二乗和の桁が落ちるのを防ぐため
    shift = None
    count = 0
    for item in items:
        flat = np.asarray(item, dtype=np.float64)
        flat = flat.reshape(flat.shape[0], -1)
        if shift is None:
            shift = flat[:, :1].copy()
            total = np.zeros(len(flat))
            squares = np.zeros(len(flat))
            low = np.full(len(flat), np.inf)
            high = np.full(len(flat), -np.inf)
        if len(flat) != len(shift):
            raise ValueError(
                f"チャンネルの数がそろいません ({len(shift)} と "
                f"{len(flat)})。"
            )
        low = np.minimum(low, flat.min(axis=1))
        high = np.maximum(high, flat.max(axis=1))
        moved = flat - shift
        total += moved.sum(axis=1)
        squares += (moved ** 2).sum(axis=1)
        count += flat.shape[1]
    if shift is None:
        raise ValueError("平均と標準偏差を求める件がありません。")
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 0))
    stats = {"mean": mean + shift[:, 0], "std": std, "min": low,
             "max": high}

    return stats


def fit_standardize_array(items: list, params: dict) -> dict:
    """
    標準化の平均と標準偏差を, 学習用の配列からチャンネルごとに求める関数

    Parameters
    ----------
    items: list
        学習用の (チャンネル, 空間...) の配列
    params: dict
        使わない

    Returns
    ----------
    state: dict
        チャンネルごとの center (引く値. 平均) と scale (割る値. 標準偏差.
        全て同じ値のチャンネルは 1)
    """
    # 画像の正規化と違い, 値を丸めない (0.000001 のような小さな単位の量を
    # 小数点以下 6 桁に丸めると, 標準偏差が 0 になるため)
    stats = channel_stats(items)
    state = {
        "center": stats["mean"].tolist(),
        "scale": np.where(stats["std"] > 0, stats["std"], 1.0).tolist(),
    }

    return state


def standardize_array(
    item: np.ndarray, params: dict, state: dict
) -> np.ndarray:
    """
    1 件の配列を, 学習用のチャンネルごとの平均と標準偏差で標準化する関数

    Parameters
    ----------
    item: np.ndarray
        (チャンネル, 空間...) の配列
    params: dict
        使わない
    state: dict
        チャンネルごとの center と scale

    Returns
    ----------
    standardized: np.ndarray
        同じ形の float32 の配列

    Raises
    ----------
    ValueError
        チャンネルの数が当てはめたときと違う場合
    """
    # 引き算は float64 で行う (平均に近い値どうしの差の桁を残すため)
    array = np.asarray(item, dtype=np.float64)
    if array.shape[0] != len(state["center"]):
        raise ValueError(
            f"チャンネルの数 {array.shape[0]} が、標準化の値を求めたとき "
            f"({len(state['center'])}) と違います。"
        )
    sizes = (-1, *([1] * (array.ndim - 1)))
    center = np.array(state["center"], dtype=np.float64).reshape(sizes)
    scale = np.array(state["scale"], dtype=np.float64).reshape(sizes)
    standardized = ((array - center) / scale).astype(np.float32)

    return standardized
