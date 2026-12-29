from typing import Any, Optional

import pandas as pd

from ml_eda.names import quoted_step

# 前後の行の値を並べる手順の名前
NEIGHBOR_STEP = "neighbor_rows"

# 前後の行に書ける, 行のずれの大きさの上限 (1 つの列から作る列が増え過ぎない
# ように)
MAX_OFFSET = 1000

# 時刻の列で回を区切るとき, いつもの間隔の何倍より長く空いたら別の回とみなす
# か (1 行だけ抜けた所も 2 倍空くので, その前後を続いた行にしない)
LONGEST_GAP = 1.5

# 並べる行が同じ回に無い所の扱い (欠損にするか, 同じ回の端の行の値を繰り返すか)
EDGES = ("missing", "repeat")


def offset_name(name: str, offset: int) -> str:
    """
    前後の行の値を入れる列の名前を作る関数

    Parameters
    ----------
    name: str
        元の列の名前
    offset: int
        行のずれ (正なら先の行, 負なら前の行)

    Returns
    ----------
    made: str
        列の名前 (1 行先の速さなら 速さ_next1, 2 行前なら 速さ_prev2)
    """
    made = f"{name}_{'next' if offset > 0 else 'prev'}{abs(offset)}"

    return made


def neighbor_names(params: dict) -> list[str]:
    """
    前後の行の値を並べる手順が作る列の名前を返す関数

    Parameters
    ----------
    params: dict
        apply_neighbor_rows の params (columns, offsets, run を見る)

    Returns
    ----------
    names: list[str]
        前後の行の値の列と, 作るなら回の番号の列
    """
    columns = params.get("columns")
    columns = [columns] if isinstance(columns, str) else list(columns or [])
    names = [offset_name(name, offset) for name in columns
             for offset in read_offsets(params.get("offsets", [1]))]
    names += [params["run"]] if params.get("run") else []

    return names


def read_offsets(value: Any) -> list[int]:
    """
    行のずれの並び (offsets) を確かめて返す関数

    Parameters
    ----------
    value: Any
        手順に書いた値

    Returns
    ----------
    offsets: list[int]
        0 でない整数の並び (同じ値は 1 つにまとめる)

    Raises
    ----------
    ValueError
        整数の並びでない場合, 空の場合, 0 か大き過ぎる値がある場合
    """
    offsets = value if isinstance(value, (list, tuple)) else [value]
    valid = bool(offsets) and all(
        isinstance(item, int) and not isinstance(item, bool)
        and 1 <= abs(item) <= MAX_OFFSET for item in offsets
    )
    if not valid:
        raise ValueError(
            "行のずれ (offsets) は、0 でない整数を並べてください。次の行なら "
            f"[1]、2 つ前の行なら [-2] です。{MAX_OFFSET} 行より遠い行は使え"
            f"ません: {value}"
        )
    offsets = list(dict.fromkeys(offsets))

    return offsets


def clock_values(values: pd.Series, name: str) -> pd.Series:
    """
    時刻の列を, 差を取れる数にする関数

    Parameters
    ----------
    values: pd.Series
        時刻の列 (数か日時)
    name: str
        列の名前 (エラーの文に使う)

    Returns
    ----------
    clock: pd.Series
        時刻 (日時なら, 最も早い日時からの秒数. 欠けた行は欠損)

    Raises
    ----------
    ValueError
        数でも日時でもない場合
    """
    # 文字の日時は, 読み込みで日時の列になっている
    if pd.api.types.is_datetime64_any_dtype(values):
        clock = (values - values.min()).dt.total_seconds()
        return clock
    if not pd.api.types.is_numeric_dtype(values):
        raise ValueError(f"時刻の列 {name} は、数か日時の列にしてください。")
    clock = values.astype(float)

    return clock


def number_runs(
    frame: pd.DataFrame, by: list[str], time: Optional[str]
) -> pd.Series:
    """
    行ごとに, 続けて記録した何回目の行かの番号を付ける関数

    Parameters
    ----------
    frame: pd.DataFrame
        記録した順に並んだ表
    by: list[str]
        回を分ける列 (値の組が同じ行を 1 回とみなす. 空なら全体で 1 回)
    time: Optional[str]
        時刻の列. 書いてあれば, 時刻が前の行より先へ進んでいない所と, いつもの
        間隔 (中央値) の LONGEST_GAP 倍より長く空いた所でも回を分ける

    Returns
    ----------
    runs: pd.Series
        0 からの番号
    """
    # 回を分ける列の値の組 (欠けた値も 1 つの値とみなす)
    runs = pd.Series(0, index=frame.index)
    if by:
        runs = frame.groupby(by, dropna=False, sort=False).ngroup()
    if time is None:
        return runs

    # 同じ組の中で, 時刻が続いていない行から次の回にする
    passed = clock_values(frame[time], time).groupby(runs).diff()
    usual = passed[passed > 0].median()
    follows = (passed > 0) & (passed <= LONGEST_GAP * usual)
    parts = (~follows).groupby(runs).cumsum()
    runs = frame.groupby([runs, parts], sort=False).ngroup()

    return runs


def apply_neighbor_rows(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    続けて記録した表の行に, 同じ回の前後の行の値を並べる関数

    ロボットや乗り物の動きの記録では, 今の状態と操作から, 次の時刻の状態がどう
    なるかを学ぶ. 学習では行を混ぜて使うので, 先に次の行の値を同じ行に置く

    Parameters
    ----------
    frame: pd.DataFrame
        記録した順に並んだ表
    params: dict
        columns (値を並べる列), offsets (行のずれの並び. 1 が次の行, -1 が前の
        行), by (回を分ける列の並び), time (時刻の列. number_runs), run (回の
        番号を入れる列の名前. 省略すると作らない), edge (その行が同じ回に無い
        所の扱い. missing なら欠損, repeat なら, 先の行は同じ回の最後の行の
        値, 前の行は最初の行の値. 既定は missing)
    state: dict
        repeat のときに, repeated (繰り返した行の数. next が先の行の足りない
        行, prev が前の行の足りない行) を書き込む. 書いてあれば変えない (推論
        で, 学習に使った行の数を残すため)

    Returns
    ----------
    result: pd.DataFrame
        <列>_next<行のずれ> か <列>_prev<行のずれ> の列を足した表. 元の値が
        欠けた行の値は, edge によらず欠損

    Raises
    ----------
    ValueError
        列が無い場合, 行のずれを読めない場合, 作る列の名前が表の列と重なる場
        合, edge が決まった値でない場合
    """
    # 列の確認
    names, offsets = params.get("columns"), read_offsets(
        params.get("offsets", [1])
    )
    names = [names] if isinstance(names, str) else list(names or [])
    by = params.get("by") or []
    by = [by] if isinstance(by, str) else list(by)
    time, run = params.get("time") or None, params.get("run") or None
    used = [*names, *by, *([time] if time else [])]
    missing = [name for name in dict.fromkeys(used) if name not in frame]
    if missing:
        raise ValueError(f"列がありません: {', '.join(missing)}")
    taken = [name for name in neighbor_names(params) if name in frame]
    if taken:
        raise ValueError(
            f"作る列と同じ名前の列があります: {', '.join(taken)}。元の列の名前"
            "を変えてください。"
        )

    edge = params.get("edge") or EDGES[0]
    if edge not in EDGES:
        raise ValueError(
            f"足りない行の扱い (edge) は、{' か '.join(EDGES)} にしてください: "
            f"{edge}"
        )

    # 同じ回の中だけでずらす
    result, runs = frame.copy(), number_runs(frame, by, time)
    if run:
        result[run] = runs
    if edge == "repeat":
        result = repeat_edges(result, runs, names, offsets)
        state.setdefault("repeated", repeated_rows(runs, offsets))
        return result
    for name in names:
        rows = frame[name].groupby(runs)
        for offset in offsets:
            result[offset_name(name, offset)] = rows.shift(-offset)

    return result


def repeat_edges(
    frame: pd.DataFrame, runs: pd.Series, names: list[str],
    offsets: list[int]
) -> pd.DataFrame:
    """
    前後の行の値の列を, 足りない所に同じ回の端の行の値を繰り返して足す関数

    LeRobot の学習と同じ決まり. 実演の最後の動きを学ぶ行が無くならない

    Parameters
    ----------
    frame: pd.DataFrame
        記録した順に並んだ表
    runs: pd.Series
        行ごとの回の番号 (number_runs)
    names: list[str]
        値を並べる列
    offsets: list[int]
        行のずれの並び

    Returns
    ----------
    result: pd.DataFrame
        列を足した表
    """
    # 値でなく行の位置をずらすので, 欠けた値を, 足りない行と取り違えない
    result = frame.copy()
    places = pd.Series(range(len(frame)), index=frame.index)
    rows = places.groupby(runs)
    for offset in offsets:
        end = rows.transform("last" if offset > 0 else "first")
        chosen = rows.shift(-offset).fillna(end).astype(int).to_numpy()
        for name in names:
            values = frame[name].iloc[chosen]
            result[offset_name(name, offset)] = values.set_axis(frame.index)

    return result


def repeated_rows(runs: pd.Series, offsets: list[int]) -> dict[str, int]:
    """
    並べる行のどれかが同じ回に足りず, 端の行の値を繰り返した行の数を数える関数

    Parameters
    ----------
    runs: pd.Series
        行ごとの回の番号 (number_runs)
    offsets: list[int]
        行のずれの並び

    Returns
    ----------
    counts: dict[str, int]
        next (先の行が足りない行の数) と prev (前の行が足りない行の数)
    """
    rows = runs.groupby(runs)
    after, before = max(max(offsets), 0), max(-min(offsets), 0)
    counts = {
        "next": int((rows.cumcount(ascending=False) < after).sum()),
        "prev": int((rows.cumcount() < before).sum())
    }

    return counts


def edge_notes(steps: list) -> list[str]:
    """
    前後の行の値を並べる手順で, 端の行の値を繰り返した行の数の文を返す関数

    Parameters
    ----------
    steps: list
        かけた後の手順 (当てはめた値 state を持つ)

    Returns
    ----------
    notes: list[str]
        文 (繰り返した行が無ければ空)
    """
    notes = []
    for number, spec in enumerate(steps, 1):
        counts = (spec.get("state") or {}).get("repeated") or {}
        parts = [
            f"先の行が足りない {counts['next']:,} 行に、同じ回の最後の行の値"
        ] if counts.get("next") else []
        parts += [
            f"前の行が足りない {counts['prev']:,} 行に、同じ回の最初の行の値"
        ] if counts.get("prev") else []
        if spec["op"] == NEIGHBOR_STEP and parts:
            notes.append(
                f"手順 {number} の{quoted_step(NEIGHBOR_STEP)}は、"
                f"{'を、'.join(parts)}を繰り返して入れました。"
            )

    return notes


def made_runs(steps: list) -> list[str]:
    """
    前後の行の値を並べる手順が作る, 回の番号の列の名前を返す関数

    Parameters
    ----------
    steps: list
        レシピの手順

    Returns
    ----------
    names: list[str]
        列の名前 (無ければ空)
    """
    names = [str(spec["run"]) for spec in steps
             if spec["op"] == NEIGHBOR_STEP and spec.get("run")]

    return names


def check_neighbor_steps(
    steps: list, target: Any, head: int
) -> None:
    """
    前後の行の値を並べる手順の置き方を確かめる関数

    Parameters
    ----------
    steps: list
        レシピの手順
    target: Any
        目的の列 (無ければ None)
    head: int
        値を学ぶ最初の手順の位置 (無ければ手順の数)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        目的の列を当てる課題で先の行を使う場合と, 値を学ぶ最初の手順より後に
        ある場合
    """
    for number, spec in enumerate(steps, 1):
        if spec["op"] != NEIGHBOR_STEP:
            continue
        ahead = max(read_offsets(spec.get("offsets", [1]))) > 0
        if target and ahead:
            raise ValueError(
                f"手順 {number} の{quoted_step(NEIGHBOR_STEP)}は、目的変数のあ"
                "る表では先の行の値を使えません。予測するときにはまだ分からな"
                "い値が、学習に使う列に入るためです。前の行だけにするか、目的"
                "変数を選ばずに書き出してください。"
            )
        if number > head:
            raise ValueError(
                f"手順 {number} の{quoted_step(NEIGHBOR_STEP)}は、値を学ぶ最初"
                "の手順より前に置いてください。学習用と検証用に分けた後では、"
                "隣の行が別の側に入っているためです。"
            )
