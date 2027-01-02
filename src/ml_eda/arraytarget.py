"""
数値の配列の正解. 読み込みが読んだ正解の配列を, 正解の手順 align_array で
(チャンネル, 空間...) の配列にする. 値は元の単位のまま書く (標準化は学習の
側が決めるため)
"""
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np

from ml_eda.arrayprep import array_item, to_single
from ml_eda.coarsen import coarsen, coarsen_target
from ml_eda.itemprep import stack_items
from ml_eda.names import quoted_step

# 正解の配列をそろえる正解の手順の名前
ARRAY_STEP = "align_array"

# 正解の配列の件の名前を持つ列 (読み込みが作る)
TARGET_COLUMN = "target"

# 正解の配列のファイルの名前 (分割ごと)
TARGET_FILE = "{split}_target"

# 正解の配列を書く分割 (unlabeled には正解が無い)
TARGET_SPLITS = ("train", "valid", "test")


def check_array_step(kind: str) -> None:
    """
    正解の配列をそろえる手順を, 中身を読まずに種類で確かめる関数

    Parameters
    ----------
    kind: str
        データの種類

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        数値の配列でない場合
    """
    # 正解の配列を読めるのは数値の配列の読み込みだけ
    if kind != "array":
        raise ValueError(
            f"{quoted_step(ARRAY_STEP)}は数値の配列のデータだけで使え"
            "ます。"
        )


def align_target_array(
    item: Union[str, Path, np.ndarray], side: dict
) -> np.ndarray:
    """
    正解の配列の 1 件を, 学習の正解と同じ並びにする関数

    Parameters
    ----------
    item: Union[str, Path, np.ndarray]
        元の軸の並びの .npy の場所か配列 (そろえた配列も渡せる)
    side: dict
        dataset.yaml の arrays の target

    Returns
    ----------
    array: np.ndarray
        (チャンネル, 空間...) の float32 (複素数は complex64) の配列. 値は
        元の単位で, 格子を粗くして学習したときは同じ割合で粗くする

    Raises
    ----------
    ValueError
        数値の配列でない場合, 学習のときと形か, 実数か複素数かが違う場合, NaN
        か無限大がある場合, float32 で表せない値がある場合
    """
    # 入力と同じそろえ方. 正解は引き算をせずに書くので単精度
    aligned = array_item(item, side)
    coarsened = side.get("coarsened")
    if coarsened is not None:
        aligned = coarsen(aligned, coarsened["cells"], coarsened["method"])
    array = to_single(aligned)

    return array


def apply_align_array(
    item: np.ndarray, params: dict, state: dict
) -> np.ndarray:
    """
    読み込みがそろえた正解の配列の 1 件を, 学習に渡す型で返す関数

    Parameters
    ----------
    item: np.ndarray
        (チャンネル, 空間...) の配列
    params: dict
        使わない
    state: dict
        使わない

    Returns
    ----------
    array: np.ndarray
        同じ形と値の float32 の配列 (複素数は complex64)
    """
    # 軸の並びは読み込みがそろえ終えている
    array = to_single(item)

    return array


def read_target_array(
    reader: Callable[[str], Any], place: str,
    item_steps: Optional[list] = None
) -> np.ndarray:
    """
    1 件の正解の配列を読む関数

    Parameters
    ----------
    reader: Callable[[str], Any]
        正解の件の名前で配列を読む関数
    place: str
        正解の件の名前
    item_steps: Optional[list] = None
        1 件ごとの前処理 (入力の格子を粗くする手順を読む)

    Returns
    ----------
    array: np.ndarray
        (チャンネル, 空間...) の配列

    Raises
    ----------
    ValueError
        正解の配列を読めない場合
    """
    # 読めない件には名前と理由を添える
    from ml_eda.loaders import error_reason

    try:
        array = apply_align_array(
            coarsen_target(reader(place), item_steps), {}, {}
        )
    except (ValueError, OSError) as error:
        raise ValueError(
            f"正解の配列 {place} を読めません "
            f"({error_reason(error).removesuffix('。')})。"
        ) from error

    return array


def run_array_step(
    frames: dict, target: str, step: dict,
    reader: Optional[Callable[[str], Any]], out_dir: Optional[Any] = None,
    item_steps: Optional[list] = None
) -> dict:
    """
    分割ごとに正解の配列を読み, 1 つの配列に積む関数

    Parameters
    ----------
    frames: dict
        分割の名前から分割の表
    target: str
        目的変数の列 (正解の件の名前)
    step: dict
        正解の配列をそろえる手順 (空の state を書き込む)
    reader: Optional[Callable[[str], Any]]
        正解の件の名前で配列を読む関数 (Data.file_loader)
    out_dir: Optional[Any] = None
        配列を書くディレクトリ (Path)
    item_steps: Optional[list] = None
        1 件ごとの前処理 (入力の格子を粗くする手順があれば, 正解も粗くする)

    Returns
    ----------
    arrays: dict
        分割の名前から (件数, チャンネル, 空間...) の配列

    Raises
    ----------
    ValueError
        file_loader の無いデータの場合と, 正解の配列を読めない場合
    """
    # 当てはめる値は無し
    if reader is None:
        raise ValueError(
            "このデータからは正解の配列を読めません。読み込みの設定で正解の"
            "配列を選んで、読み込み直してください。"
        )
    step["state"] = {}
    arrays = {
        name: stack_items(
            (read_target_array(reader, place, item_steps)
             for place in frames[name][target]),
            len(frames[name]), out_dir, TARGET_FILE.format(split=name)
        )
        for name in TARGET_SPLITS if name in frames
    }

    return arrays
