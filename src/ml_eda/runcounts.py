"""
回の番号が無い記録で, 始まりと終わりの印や次の状態から何回目かを数え, 列に足す部品

ロボットの強化学習の公開のデータには, 観測, 動作, 報酬, 終わりの印を時刻の順に並べただ
けで, 回の番号を持たないものがある. 同じ回の行を同じ分割に入れるには番号が要る
"""
from collections import Counter
from typing import Any, Callable, Mapping, NamedTuple, Optional

import numpy as np
import pandas as pd

from ml_eda.demonstrations import EPISODE_COLUMN
from ml_eda.names import SPLIT_METHOD_NAMES
from ml_eda.runs import (
    END, LEAST_GROUPS, NEXT_WORD, START, edge_of, is_run, words_of
)

# 印の無い行のうち, 次の状態が次の行と合わない割合の上限. これより多ければ, 行の順が時刻
# の順でない (混ぜてあるか, 一部だけを抜き出してある) とみて数えない
MOST_BROKEN = 0.2

# 次の状態と次の行の状態を同じとみなす差 (値の散らばりとの比と, 値の大きさとの比. 保存
# の型の違いの分)
SAME_RATIO = 1e-4
TYPE_RATIO = 1e-6

# 一度に比べる行の数
ROWS = 4096


class Follow(NamedTuple):
    # 状態と, 次の時刻の状態の配列の名前
    state: str
    following: str


class Runs(NamedTuple):
    # 行ごとの, 何回目か
    numbers: np.ndarray
    # 使った始まりの印と終わりの印の名前と, 次の状態の配列 (印だけで数えたら None)
    starts: list[str]
    ends: list[str]
    follow: Optional[Follow]


def run_marks(values: Mapping[str, Any], edge: str) -> dict[str, np.ndarray]:
    """
    1 件に 1 つの値から, 回の始まりか終わりの印を選び, 区切る行に直す関数

    Parameters
    ----------
    values: Mapping[str, Any]
        名前から, 件ごとの値
    edge: str
        選ぶ印 (START か END)

    Returns
    ----------
    marks: dict[str, np.ndarray]
        名前から, その行の後で区切るか. 印の名前で, 値が 0 と 1 (か真偽) だけのもの.
        続けて立っている印は, 始まりなら最初の行だけ, 終わりなら最後の行だけを使う
        (終わりに着いた後も記録を続けたデータで, 1 行ずつに分けないため). 区切る行の
        無い印は除く
    """
    marks = {}
    for name, held in values.items():
        array = np.asarray(held)
        if edge_of(name) != edge or array.dtype.kind not in "biuf" or (
            not np.isin(array, (0, 1)).all()
        ):
            continue
        flags = array.astype(bool)
        if edge == START:
            breaks = np.append(flags[1:] & ~flags[:-1], False)
        else:
            breaks = flags & np.append(~flags[1:], True)
        if breaks.any():
            marks[name] = breaks

    return marks


def find_follow(shapes: Mapping[str, tuple]) -> Optional[Follow]:
    """
    状態と, 次の時刻の状態の配列の組を, 名前と形から見つける関数

    Parameters
    ----------
    shapes: Mapping[str, tuple]
        配列の名前から形

    Returns
    ----------
    follow: Optional[Follow]
        next_obs と obs, 次の状態 と 状態 のように, 名前の違いが next か「次の」だけ
        で形が同じ, 最初の組 (無ければ None)
    """
    plain = {}
    for name in shapes:
        words = words_of(name)
        if NEXT_WORD not in words:
            plain.setdefault((*words,), name)
    follow = None
    for name, shape in shapes.items():
        words = words_of(name)
        state = plain.get((*(word for word in words if word != NEXT_WORD),))
        if follow is None and NEXT_WORD in words and (
            state is not None and shapes[state] == shape and len(shape) > 1
        ):
            follow = Follow(state, name)

    return follow


def broken_rows(state: np.ndarray, following: np.ndarray) -> np.ndarray:
    """
    次の時刻の状態が, 次の行の状態と違う行を見つける関数

    Parameters
    ----------
    state: np.ndarray
        行ごとの状態
    following: np.ndarray
        行ごとの, 次の時刻の状態

    Returns
    ----------
    broken: np.ndarray
        行ごとの, 次の行と続いていないか (最後の行は False)
    """
    count = len(state)
    broken = np.zeros(count, bool)
    for start in range(0, count - 1, ROWS):
        stop = min(start + ROWS, count - 1)
        first = np.asarray(following[start:stop]).reshape(stop - start, -1)
        second = np.asarray(state[start + 1:stop + 1]).reshape(first.shape)
        if first.dtype.kind in "biu":
            first, second = first.astype(float), second.astype(float)
        near = SAME_RATIO * second.std(axis=0) + TYPE_RATIO * np.abs(second)
        broken[start:stop] = ~(np.abs(first - second) <= near).all(axis=1)

    return broken


def count_runs(
    values: Mapping[str, Any], shapes: Mapping[str, tuple],
    read: Callable[[str], np.ndarray]
) -> Optional[Runs]:
    """
    始まりと終わりの印と次の状態から, 行ごとに何回目かを数える関数

    Parameters
    ----------
    values: Mapping[str, Any]
        1 件に 1 つの値の, 名前から件ごとの値
    shapes: Mapping[str, tuple]
        先頭の軸が件の配列の, 名前から形
    read: Callable[[str], np.ndarray]
        名前から配列を開く関数

    Returns
    ----------
    runs: Optional[Runs]
        数えた結果. 回の番号がもうあるか, 印も続きの切れ目も無いか, 行の順が時刻の順
        でないか, 回が LEAST_GROUPS に満たないか, 1 回が 1 行ほどしか無ければ None
    """
    if any(map(is_run, (*values, *shapes))):
        return None
    starts, ends = run_marks(values, START), run_marks(values, END)
    follow = find_follow(shapes)
    if not starts and not ends and follow is None:
        return None

    # 終わりの印と次の回の始まりの印は同じ所を区切るので, どちらかがあれば 1 度だけ区切る
    count = next(iter(shapes.values()))[0]
    breaks = np.zeros(count, bool)
    for held in (*starts.values(), *ends.values()):
        breaks |= held

    # 途中で打ち切った回の終わりには印が無いことがあるので, 次の状態が続かない行でも
    # 区切る
    if follow is not None:
        broken = broken_rows(*map(read, follow)) & ~breaks
        if broken.sum() > MOST_BROKEN * (~breaks).sum():
            return None
        breaks |= broken
        follow = follow if broken.any() else None
    numbers = np.concatenate([[0], np.cumsum(breaks[:-1])])
    runs = Runs(numbers, [*starts], [*ends], follow) if (
        LEAST_GROUPS <= numbers[-1] + 1 <= count / 2
    ) else None

    return runs


def attach_runs(
    frame: pd.DataFrame, values: Mapping[str, Any],
    shapes: Mapping[str, tuple], read: Callable[[str], np.ndarray]
) -> tuple[pd.DataFrame, dict]:
    """
    数えた回の番号の列を, 件の行に足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        件の行
    values: Mapping[str, Any]
        1 件に 1 つの値の, 名前から件ごとの値
    shapes: Mapping[str, tuple]
        先頭の軸が件の配列の, 名前から形
    read: Callable[[str], np.ndarray]
        名前から配列を開く関数

    Returns
    ----------
    attached: tuple[pd.DataFrame, dict]
        列を足した行と, 読み込みの記録に足すもの. counted_runs (column, count, most
        と least (1 回の行の数の幅), starts と ends (使った始まりの印と終わりの印),
        follow (続きの切れ目を見た配列の名前)). 数えなければ, 行はそのままで空
    """
    runs = count_runs(values, shapes, read)
    if runs is None:
        return frame, {}
    column = EPISODE_COLUMN
    while column in frame:
        column += "_"
    lengths = Counter(runs.numbers.tolist()).values()
    record = {"counted_runs": {
        "column": column, "count": len(lengths), "least": min(lengths),
        "most": max(lengths), "starts": runs.starts, "ends": runs.ends,
        "follow": None if runs.follow is None else [*runs.follow],
    }}
    attached = (frame.assign(**{column: runs.numbers}), record)

    return attached


def runs_findings(source: dict) -> list[dict]:
    """
    回の番号を数えて足したことを伝える気付きを返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)

    Returns
    ----------
    findings: list[dict]
        数えた元, 回の数, まとめて分ける選び方の気付き (数えていなければ空)
    """
    record = source.get("counted_runs")
    if record is None:
        return []
    origins = [
        f"{word}の印 {'、'.join(names)} "
        f"{'のどれかが' if len(names) > 1 else 'が'}立った行の{side}"
        for word, names, side in (
            ("始まり", record["starts"], "前"), ("終わり", record["ends"], "後")
        ) if names
    ]
    if record["follow"]:
        state, following = record["follow"]
        origins.append(f"{following} が次の行の {state} と違う行の後")
    size = f"{record['least']:,}" if record["least"] == record["most"] else (
        f"{record['least']:,}〜{record['most']:,}"
    )
    findings = [{
        "severity": "info", "code": "counted_runs", "message": (
            f"{'と、'.join(origins)}で区切って、{record['count']:,} 回分 (1 回は "
            f"{size} 行) と数え、何回目かを列 {record['column']} に入れました。分割"
            f"を「{SPLIT_METHOD_NAMES['group']}」にし、グループの列に "
            f"{record['column']} を選ぶと、同じ回の行は同じ分割に入ります。行が時刻の"
            "順に並んでいない記録では、選ばないでください。"
        ), "columns": [record["column"]],
    }]

    return findings
