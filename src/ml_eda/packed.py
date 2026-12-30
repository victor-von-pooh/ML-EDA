"""
1 つの .npz に入れた, 入力と正解のほかの配列を, 1 件ごとの配列として読む部品 (力,
形, 温度, 動いた量を 1 つのファイルに保存した計算の結果など)

読み込みの設定 extra_arrays を選んだときだけ使う. 件の数が入力と同じ配列が, 組の配
列 (paired) になる. 表の列に書く 1 件の場所は membrane.npz/heat[3] の形
"""
from functools import partial
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from ml_eda.names import OPTION_NAMES
from ml_eda.paired import (
    PACKED_PLACE, Group, describe_group, free_column, material_name
)

# 残りの配列も読むかの設定の名前
EXTRA_OPTION = "extra_arrays"

# array_kinds の way のうち, 1 つのファイルの中の配列の名前が種類であるもの
ARRAY_WAY = "array"

# 種類の名前が使えない (英数字が無い) ときの, 学習のコードでの名前
EXTRA_NAME = "other"


def packed_form(
    headers: dict, root: Path, place: str, base: Optional[Path]
) -> tuple[tuple, Any, Optional[str]]:
    """
    .npz の中の配列の, 1 件の形と型を返す関数 (paired の array_form と同じ形)

    Parameters
    ----------
    headers: dict
        arrays の file_headers の結果
    root: Path
        ファイルのあるディレクトリ (使わない)
    place: str
        1 件の場所 (membrane.npz/heat[3])
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (使わない)

    Returns
    ----------
    form: tuple[tuple, Any, Optional[str]]
        1 件の形, 型, 使えない理由 (読む前に使える配列だけを選んでいるので None)
    """
    name = PACKED_PLACE.fullmatch(place.rpartition("[")[0])[2]
    shape, dtype = headers[name]
    form = (shape[1:], dtype, None)

    return form


def attach_packed(
    frame: pd.DataFrame, path: Path, headers: dict, chosen: dict
) -> tuple[pd.DataFrame, dict]:
    """
    入力と正解のほかの配列を, 組の配列の列として足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        件の行 (列 path を持つ)
    path: Path
        .npz のファイル
    headers: dict
        arrays の file_headers の結果
    chosen: dict
        arrays の choose_arrays の結果

    Returns
    ----------
    attached: tuple[pd.DataFrame, dict]
        列を足した行と, 読み込みの記録に足すもの. paired_arrays (describe_group の
        記録に main (入力の配列の名前) を足したもの) と, array_kinds (フォルダの組
        と同じ項目. way は array)
    """
    main, target, count = chosen["input"], chosen["target"], len(frame)
    names = extra_names(chosen)
    taken, used = {*frame.columns, "label"}, set()
    frame, records = frame.copy(), []
    for name in names:
        group = Group(free_column(name, taken), name, ARRAY_WAY, [
            f"{path.name}/{name}[{index}]" for index in range(count)
        ], [])
        places, record = describe_group(
            path.parent, frame["path"].tolist(), group,
            material_name(group.column, used, EXTRA_NAME), None,
            partial(packed_form, headers)
        )
        frame[group.column] = pd.Series(places, dtype=object)
        records.append({**record, "main": main})
    source = {
        "paired_arrays": records,
        "array_kinds": {
            "way": ARRAY_WAY, "main": main, "target": target, "items": count,
            "names": [name for name in (main, *names, target) if name],
            "missing": 0, "missing_examples": [], "extra": 0,
            "extra_examples": [], "outside": 0, "outside_examples": [],
            "rival": None,
        },
    }

    return frame, source


def extra_names(chosen: dict) -> list[str]:
    """
    入力と正解のほかの, 1 件ごとの配列にできるものの名前を返す関数

    Parameters
    ----------
    chosen: dict
        arrays の choose_arrays の結果

    Returns
    ----------
    names: list[str]
        件の数が入力と同じ配列の名前 (検証用とテスト用に分けたものは除く)
    """
    names = [name for name in chosen["others"]
             if name != chosen["target"] and name not in chosen["held"]]

    return names


def extra_advice(names: list[str]) -> str:
    """
    使っていない配列を, 1 件に一緒に使う設定を伝える文を返す関数

    Parameters
    ----------
    names: list[str]
        使っていない配列の名前

    Returns
    ----------
    text: str
        画面の文
    """
    text = (
        f"使っていない配列 {'、'.join(names)} もあります。1 件に一緒に使うなら、"
        f"読み込みの設定の「{OPTION_NAMES[EXTRA_OPTION]}」を true にしてください。"
    )

    return text
