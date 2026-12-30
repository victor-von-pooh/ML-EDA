"""
表の列に書いた分け方 (train, valid, test など) で分けるときの, 列の候補と, 書いて
ある分け方に検証用が無いときに, 学習用の一部を検証用にする部品

学習用とテスト用だけに分けて配るデータは多いが, 検証用が無いと, 学習の途中で最も良
いモデルを選べない. テスト用は最後の確認に残し, 学習用から取る
"""
from dataclasses import replace
from typing import Any, Optional

import pandas as pd

from ml_eda.data import Data
from ml_eda.demonstrations import EPISODE_COLUMN, FRAME_COLUMN
from ml_eda.longsounds import group_name
from ml_eda.media import FOLDER_SPLIT, METADATA_KINDS, split_levels
from ml_eda.paired import free_column
from ml_eda.pipeline import (
    ROW_COLUMN, SPLIT_COLUMN, assign_splits, read_splits
)
from ml_eda.recipe import PART_RATIO, TRAIN_PART
from ml_eda.stacked import split_mark


def written_splits(data: Data) -> list[dict]:
    """
    学習用とテスト用などの分け方を書いた列と, その列で分ける分割の下書きを返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ (1 行でも分割の名前でない値があると, その列では分けられない
        ので, 全ての行を見る)

    Returns
    ----------
    splits: list[dict]
        列の名前 column と, 分割の名前 (train, valid, test) から行の数 counts と,
        レシピの分割の下書き split (検証用が無ければ from_train も). 全ての行に分割
        の名前が書いてあり, 学習用と, ほかの分割の両方がある列だけ
    """
    splits = []
    for column in data.frame.columns:
        # 大きな表の全ての列を読まないように, 先頭の値で見分ける
        values = data.frame[column]
        if not isinstance(values, pd.Series) or (
            read_splits(values.iloc[:1]).isna().any()
        ):
            continue
        named = read_splits(values)
        counts = {
            name: int((named == name).sum())
            for name in ("train", "valid", "test")
        }
        known = {name: count for name, count in counts.items() if count}
        if named.isna().any() or "train" not in known or len(known) < 2:
            continue
        split = {"method": "given", "column": str(column)}
        if "valid" not in known:
            split[TRAIN_PART] = part_draft(
                data, data.frame[(named == "train").to_numpy()]
            )
        splits.append({"column": str(column), "counts": known,
                       "split": split})

    return splits


def with_lone_split(data: Data, split: dict) -> tuple[Data, list[str]]:
    """
    分割のフォルダが 1 つだけになったデータに, レシピの使う分け方の列を足す関数

    フォルダの名前の列 (media.attach_splits) は, train と test のように 2 つ以上に
    分けたデータにだけ付く. 評価に使う件を取り分けた残りのように, train だけになっ
    たデータでも, 同じレシピで書き出せるようにする

    Parameters
    ----------
    data: Data
        読み込んだデータ
    split: dict
        レシピの分割

    Returns
    ----------
    held: tuple[Data, list[str]]
        列を足したデータと, テスト用が無いことを伝える文 (レシピがこの列を使ってい
        ないか, 列があるか, 分割のフォルダに置いていなければ, 渡したものと空)

    Raises
    ----------
    ValueError
        全ての件が, 学習用でない分割のフォルダにある場合
    """
    column, columns = split.get("column"), {*map(str, data.frame.columns)}
    if split.get("method") != "given" or data.kind not in METADATA_KINDS or (
        column in columns or column != free_column(FOLDER_SPLIT, {*columns})
        or "path" not in columns or not len(data.frame)
    ):
        return data, []
    places = data.frame["path"]
    if (data.source.get("array_choice") or {}).get("stacked") is not None:
        # まとめた配列は, ファイルの名前で分けてあることもある
        places = [f"{(split_mark(place) or [''])[0]}/" for place in places]
    names = next((level for level in split_levels(places)
                  if len(set(level)) == 1), None)
    if names is None:
        return data, []
    name = names[0]
    if read_splits(pd.Series([name]))[0] != "train":
        raise ValueError(
            f"分け方の列「{column}」は、学習用とテスト用などに分けたフォルダかファ"
            f"イルの名前の列ですが、今のデータは {name} の件だけで、学習用がありま"
            "せん。分割の方法を選び直してください。"
        )
    held = replace(data, frame=data.frame.assign(**{column: names})), [
        f"データが {name} の件だけなので、テスト用はありません。"
    ]

    return held


def part_draft(data: Data, rows: pd.DataFrame) -> dict:
    """
    学習用から検証用に取る取り方の下書きを返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    rows: pd.DataFrame
        学習用の行

    Returns
    ----------
    part: dict
        取り方 method と, 割合 valid と, 乱数の種 seed. 似ている行が両方に入らないよ
        うに, 区間に分けた録音は録音ごと (column. 1 本だけなら後ろの区間), ロボット
        の実演は 1 回ごと, 時系列は時刻の後ろ (time) から取り, ほかは無作為に取る
    """
    base: dict[str, Any] = {"valid": PART_RATIO, "seed": 0}
    time = data.roles.get("time") if data.kind == "timeseries" else None
    group = None
    if data.source.get("sound_split"):
        group = group_name(rows)
    elif data.source.get("demonstrations"):
        group = EPISODE_COLUMN
    if group is not None and rows[group].nunique() < 2:
        group, time = None, FRAME_COLUMN
    if group is not None:
        part = {"method": "group", "column": group, **base}
    elif time is not None:
        part = {"method": "time", "time": time, **base}
    else:
        part = {"method": "random", **base}

    return part


def take_valid(
    data: Data, frame: pd.DataFrame, split: dict, assigned: pd.Series
) -> pd.Series:
    """
    書いてある分け方に検証用が無いとき, 学習用の一部を検証用にする関数

    テスト用の行は動かさない

    Parameters
    ----------
    data: Data
        読み込んだデータ
    frame: pd.DataFrame
        分割の前の手順をかけた表 (ROW_COLUMN に元の行の位置)
    split: dict
        レシピの分割 (from_train に取り方. 書いていなければ取らない)
    assigned: pd.Series
        列に書いてあるとおりの, 行ごとの分割の名前

    Returns
    ----------
    taken: pd.Series
        学習用の一部を valid にした分割の名前 (検証用があるか, 取り方を書いていない
        か, 割合が 0 なら, 渡したもの)

    Raises
    ----------
    ValueError
        取り方の列が無い場合と, 学習用が 1 件か 1 つのまとまりだけで取れない場合
    """
    part = split.get(TRAIN_PART)
    if split.get("method") != "given" or part is None or (
        float(part.get("valid", PART_RATIO)) == 0
    ) or (assigned == "valid").any():
        return assigned

    # 手順で値を変えた列でも同じまとまりになるように, 元の値で分ける
    chosen = (assigned == "train").to_numpy()
    rows = data.frame.iloc[frame[ROW_COLUMN].to_numpy()[chosen]]
    rows = rows.set_axis([str(name) for name in rows.columns], axis=1)
    rows = rows.reset_index(drop=True)
    method = part.get("method", "random")
    column = part.get({"group": "column", "time": "time"}.get(method, ""))
    if column is not None and column not in rows.columns:
        raise ValueError(
            f"学習用から検証用に取るときに使う列「{column}」が、表にありません。"
        )
    labels = assign_splits(rows, {**part, "test": 0.0}, {"time": column})
    if not (labels == "valid").any():
        reason = (
            f"学習用の「{column}」が 1 種類だけで、分けると同じまとまりが"
            "両方に入ります" if method == "group" and len(rows) > 1
            else f"学習用が {len(rows):,} 件だけです"
        )
        raise ValueError(
            "書いてある分け方に検証用が無く、学習用からも取れません。"
            f"{reason}。検証用のデータを足して、分け方の列に valid と書くか、"
            "分割の方法を変えてください。"
        )
    taken = assigned.astype(object).copy()
    taken[chosen] = labels.to_numpy()

    return taken


def part_record(
    data: Data, split: dict, result: pd.DataFrame
) -> Optional[dict]:
    """
    学習用から検証用に取った行の記録を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    split: dict
        レシピの分割
    result: pd.DataFrame
        分割の列と元の行の位置の列を持つ, 手順をかけた表

    Returns
    ----------
    record: Optional[dict]
        取った行の数 rows と, 学習用と書いてあった行の数 of と, 取り方 method と, あれ
        ばその列 (column か time). 取っていなければ None
    """
    part = split.get(TRAIN_PART)
    if split.get("method") != "given" or part is None:
        return None
    names = [str(name) for name in data.frame.columns]
    values = data.frame.iloc[:, names.index(split["column"])]
    named = read_splits(values.iloc[result[ROW_COLUMN].to_numpy()])
    trained = (named == "train").to_numpy()
    taken = trained & (result[SPLIT_COLUMN] == "valid").to_numpy()
    if not taken.any():
        return None
    record = {
        "rows": int(taken.sum()), "of": int(trained.sum()),
        "method": part.get("method", "random"),
        **{key: part[key] for key in ("column", "time") if part.get(key)}
    }

    return record


def part_text(record: dict) -> str:
    """
    学習用の一部を検証用にしたことを伝える文を作る関数

    Parameters
    ----------
    record: dict
        取った行の記録 (part_record)

    Returns
    ----------
    text: str
        画面に出す文
    """
    way = {
        "group": f"同じ「{record.get('column')}」の行が両方に入らないように",
        "time": "時刻の後ろから",
    }.get(record["method"], "無作為に")
    text = (f"書いてある分け方に検証用が無いので、学習用の {record['of']:,} 件の"
            f"うち {record['rows']:,} 件を、{way}選んで検証用にしました。")

    return text
