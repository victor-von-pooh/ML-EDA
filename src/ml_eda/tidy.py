from typing import Any, Collection

import numpy as np
import pandas as pd

from ml_eda.names import quoted_step

# 表を整える手順 (手順の先頭にだけ置け, 読み込んだ表の行の形を変える)
SHAPE_STEPS = ("aggregate_rows", "fill_dates")

# 行の集計の集計の仕方
AGGREGATE_HOWS = ("sum", "mean", "max", "min", "count")

# 記録の無い日の 0 埋めの埋める範囲の終わり (系列ごとの最後の日と, 全ての
# 系列の最後の日)
FILL_UNTILS = ("series", "all")

# 埋めた日数を文に挙げる系列の数の上限
FILLED_EXAMPLES = 10

# 系列を分ける列が無いときの系列の名前
WHOLE = "全体"

# 処理の間だけ使う列 (日と, 系列の番号)
DAY_COLUMN = "__day__"
SERIES_COLUMN = "__series__"


def date_values(values: pd.Series) -> tuple[pd.Series, np.ndarray]:
    """
    日付の列を日ごとの日時に読み, 読めない行と時刻のある行を見分ける関数

    Parameters
    ----------
    values: pd.Series
        日付の列の値

    Returns
    ----------
    days: pd.Series
        日ごとの日時 (読めない行と時刻のある行は NaT)
    timed: np.ndarray
        時刻 (0 時の他) のある行の目印

    Raises
    ----------
    ValueError
        数か真偽値の列の場合 (日付として読まない)
    """
    # 時刻のある行は日にせず NaT
    days, timed = read_days(values)
    days = days.where(~timed)

    return days, timed


def read_days(values: pd.Series) -> tuple[pd.Series, np.ndarray]:
    """
    日付の列を読み, 時刻を切り捨てた日と, 時刻のある行の目印を返す関数

    Parameters
    ----------
    values: pd.Series
        日付の列の値

    Returns
    ----------
    days: pd.Series
        時刻を切り捨てた日ごとの日時 (読めない行は NaT)
    timed: np.ndarray
        時刻 (0 時の他) のある行の目印

    Raises
    ----------
    ValueError
        数か真偽値の列の場合 (日付として読まない)
    """
    # 数は日付として読まない (整数を日時に読むと 1970 年からの数になる)
    if pd.api.types.is_bool_dtype(values) or (
        pd.api.types.is_numeric_dtype(values)
    ):
        raise ValueError(
            f"日付の列 {values.name} が日付ではありません ({values.dtype})。"
        )
    parsed = values
    if not pd.api.types.is_datetime64_any_dtype(values):
        # 書き方の混ざる値も 1 つずつ読む (時差の違う値は UTC にそろえる)
        parsed = pd.to_datetime(values, errors="coerce", format="mixed")
        if not pd.api.types.is_datetime64_any_dtype(parsed):
            parsed = pd.to_datetime(
                values, errors="coerce", format="mixed", utc=True
            )
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    days = parsed.dt.normalize()
    timed = (parsed.notna() & (parsed != days)).to_numpy()

    return days, timed


def name_list(value: Any, key: str, op: str) -> list[str]:
    """
    手順の引数の列の名前 (1 つの名前か並び) を名前の並びにする関数

    Parameters
    ----------
    value: Any
        引数の値
    key: str
        引数の名前 (エラーの文に使う)
    op: str
        手順の名前 (エラーの文に使う)

    Returns
    ----------
    names: list[str]
        列の名前の並び (書いていなければ空)

    Raises
    ----------
    ValueError
        名前か名前の並びでない場合
    """
    # 1 つの名前は 1 つの並びに
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(name, str) for name in value
    ):
        raise ValueError(
            f"{op} の {key} は列の名前か、列の名前の並びにしてください。"
        )
    names = list(value)

    return names


def check_names(
    frame: pd.DataFrame, names: list[str], label: str
) -> None:
    """
    手順の引数の列が表にあり, 重ならないことを確かめる関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    names: list[str]
        列の名前の並び
    label: str
        引数の説明 (エラーの文に使う)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        無い列か, 同じ列を 2 回書いた場合
    """
    # 無い列と重なり
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise ValueError(
            f"{label}に、表に無い列があります: {', '.join(missing)}。列の"
            "名前を確認してください。"
        )
    twins = sorted({name for name in names if names.count(name) > 1})
    if twins:
        raise ValueError(
            f"{label}に同じ列を 2 回書いています: {', '.join(twins)}"
        )


def is_number(values: pd.Series) -> bool:
    """
    列が数 (真偽値を除く) かを返す関数

    Parameters
    ----------
    values: pd.Series
        列の値

    Returns
    ----------
    number: bool
        数の列か
    """
    # 真偽値は数として扱わない
    number = pd.api.types.is_numeric_dtype(values) and not (
        pd.api.types.is_bool_dtype(values)
    )

    return number


def day_column(values: pd.Series, name: str, op: str) -> pd.Series:
    """
    日にそろえる列を読み, 時刻を切り捨てた日にする関数

    Parameters
    ----------
    values: pd.Series
        列の値
    name: str
        列の名前
    op: str
        手順の名前 (エラーの文に使う)

    Returns
    ----------
    days: pd.Series
        日ごとの日時 (欠損の行は NaT)

    Raises
    ----------
    ValueError
        日付でない列と, 欠損でないのに読めない値がある場合
    """
    # 欠損でないのに読めない値はエラー
    days, _ = read_days(values.rename(name))
    unread = int((days.isna() & values.notna()).sum())
    if unread:
        examples = values[days.isna() & values.notna()].astype(str)
        raise ValueError(
            f"{quoted_step(op)}で、列 {name} に日付として読めない値が "
            f"{unread} 行あります (例: "
            f"{', '.join(examples.unique().tolist()[:3])})。日付の形 "
            "(2024-01-31 など) にそろえてください。"
        )

    return days


def aggregate_rows(
    frame: pd.DataFrame, params: dict, allow_empty: bool = False
) -> tuple[pd.DataFrame, list[str]]:
    """
    まとめる列の値が同じ行を 1 行にまとめ, 集計する列を集計する関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        by (まとめる列), columns (集計する列), how (集計の仕方),
        time (時刻を切り捨てて日ごとにまとめる列. 任意)
    allow_empty: bool = False
        集計する列が空でもよいか (推論で, 表に無い目的変数を外した場合)

    Returns
    ----------
    result: pd.DataFrame
        まとめた表 (行は by の値の順)
    notes: list[str]
        まとめた行の数と, まとまりの中で値の違う列の文

    Raises
    ----------
    ValueError
        引数が決まりに合わない場合
    """
    # 引数の確認
    op = "aggregate_rows"
    by = name_list(params.get("by"), "by", op)
    columns = name_list(params.get("columns"), "columns", op)
    how = params.get("how", "sum")
    time = params.get("time")
    if not by:
        raise ValueError("まとめる列 (by) を書いてください。")
    if not columns and not allow_empty:
        raise ValueError("集計する列 (columns) を書いてください。")
    if how not in AGGREGATE_HOWS:
        raise ValueError(
            f"集計の仕方 (how) は {', '.join(AGGREGATE_HOWS)} のどれかに"
            f"してください: {how}"
        )
    check_names(frame, by, "まとめる列")
    check_names(frame, columns, "集計する列")
    both = [name for name in columns if name in by]
    if both:
        raise ValueError(
            f"まとめる列と集計する列に同じ列を書いています: {', '.join(both)}"
        )
    if time is not None and time not in by:
        raise ValueError(
            f"日にそろえる列 (time) {time} は、まとめる列 (by) にも"
            "書いてください。"
        )
    if how != "count":
        texts = [name for name in columns if not is_number(frame[name])]
        if texts:
            raise ValueError(
                f"集計する列 {', '.join(texts)} が数ではありません。数で"
                "ない列は、集計の仕方を count にするか、集計する列から"
                "外してください。"
            )

    # 日にそろえてから, まとまりごとの集計と他の列の最初の値
    source = frame.copy()
    if time is not None:
        source[time] = day_column(source[time], time, op)
    # observed は, 既定が pandas のバージョンで違うので書く (分類の型の列で
    # まとめると, pandas 2 の既定では表に無い組み合わせの行もできる)
    groups = source.groupby(by, dropna=False, sort=True, observed=True)
    if not columns:
        counted = groups.size().to_frame()[[]]
    elif how == "count":
        counted = groups[columns].count()
    else:
        counted = groups[columns].agg(how)
        if how == "sum":
            # 全てが欠損のまとまりは 0 でなく欠損
            present = groups[columns].count() > 0
            counted = counted.where(present)
    others = [
        name for name in source.columns
        if name not in by and name not in columns
    ]
    firsts = groups[others].first() if others else None
    result = counted if firsts is None else counted.join(firsts)
    result = result.reset_index()[list(source.columns)]

    # まとめた行の数と, まとまりの中で値の違う列
    mixed = [
        name for name in others
        if bool((groups[name].nunique(dropna=True) > 1).any())
    ]
    notes = [
        f"{quoted_step(op)}で {len(frame)} 行を {len(result)} 行に"
        "まとめました。"
    ]
    if mixed:
        notes.append(
            f"{quoted_step(op)}でまとめた行の中に、値の違う列 "
            f"{', '.join(mixed)} があります。まとまりごとに、欠損でない最初"
            "の値を使いました。この値を使いたくなければ、集計する列に足すか"
            f"、{quoted_step('drop_columns')}で外してください。"
        )

    return result, notes


def fill_dates(
    frame: pd.DataFrame, params: dict, allow_empty: bool = False
) -> tuple[pd.DataFrame, list[str]]:
    """
    系列ごとに記録の無い日の行を足し, 埋める列を 0 にする関数

    足した行の他の列は前の日の値を引き継ぐので, 販売数に連動する列
    (売上金額など) は 0 で埋める列にも入れる. 入れ忘れると, 販売数 0 の
    日に前の日の値が入る

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        time (日付の列), columns (0 で埋める列), by (系列を分ける列.
        任意), until (series か all. 既定 series)
    allow_empty: bool = False
        0 で埋める列が空でもよいか (推論で, 表に無い目的変数を外した場合)

    Returns
    ----------
    result: pd.DataFrame
        日を埋めた表 (系列が最初に現れた順, 日の順. 日付の欠損した行は
        最後)
    notes: list[str]
        埋めた日数の合計と系列ごとの日数の文

    Raises
    ----------
    ValueError
        引数が決まりに合わない場合, 時刻のある値か, 同じ系列の同じ日の
        行がある場合
    """
    # 引数の確認
    op = "fill_dates"
    by = name_list(params.get("by"), "by", op)
    columns = name_list(params.get("columns"), "columns", op)
    time = params.get("time")
    until = params.get("until", "series")
    if not isinstance(time, str) or not time:
        raise ValueError("日付の列 (time) を書いてください。")
    if not columns and not allow_empty:
        raise ValueError("0 で埋める列 (columns) を書いてください。")
    if until not in FILL_UNTILS:
        raise ValueError(
            f"埋める範囲の終わり (until) は {', '.join(FILL_UNTILS)} の"
            f"どちらかにしてください: {until}"
        )
    check_names(frame, by + [time], "系列を分ける列と日付の列")
    check_names(frame, columns, "0 で埋める列")
    clash = [name for name in columns if name in by or name == time]
    if clash:
        raise ValueError(
            f"0 で埋める列に、系列を分ける列か日付の列を書いています: "
            f"{', '.join(clash)}"
        )
    texts = [name for name in columns if not is_number(frame[name])]
    if texts:
        raise ValueError(
            f"0 で埋める列 {', '.join(texts)} が数ではありません。0 で埋め"
            "られるのは数の列だけなので、0 で埋める列から外してください。"
        )

    # 日付 (時刻のある値と, 同じ系列の同じ日の行はエラー)
    source = frame.reset_index(drop=True)
    days = day_column(source[time], time, op)
    _, timed = read_days(source[time].rename(time))
    if timed.any():
        examples = source[time][timed].astype(str).unique().tolist()[:3]
        raise ValueError(
            f"日付の列 {time} に時刻のある行があります ({int(timed.sum())}"
            f" 行。例: {', '.join(examples)})。先に"
            f"{quoted_step('aggregate_rows')}で、日にそろえる列に {time} を"
            "書いて日ごとにまとめてください。"
        )
    series = (
        source.groupby(by, dropna=False, sort=False).ngroup().to_numpy()
        if by else np.zeros(len(source), dtype=int)
    )
    keyed = pd.DataFrame({SERIES_COLUMN: series, DAY_COLUMN: days})
    dated = keyed[DAY_COLUMN].notna().to_numpy()
    twins = keyed[dated].duplicated().sum()
    if twins:
        raise ValueError(
            f"同じ系列の同じ日の行が {int(twins)} 行あります。先に"
            f"{quoted_step('aggregate_rows')}で 1 日 1 行にまとめてください。"
        )

    # 系列ごとの抜けた日の行 (前の日の行の値を引き継ぎ, 埋める列は 0)
    source = source.copy()
    source[time] = days
    source[SERIES_COLUMN] = series
    last = keyed.loc[dated, DAY_COLUMN].max()
    added = []
    counts: list[tuple[str, int]] = []
    for code, rows in source[dated].groupby(SERIES_COLUMN, sort=True):
        ordered = rows.sort_values(time)
        end = last if until == "all" else ordered[time].iloc[-1]
        calendar = pd.date_range(ordered[time].iloc[0], end, freq="D")
        absent = calendar[~calendar.isin(ordered[time])]
        if absent.empty:
            continue
        filled = pd.DataFrame({time: absent.astype(ordered[time].dtype)})
        filled[SERIES_COLUMN] = code
        filled = pd.merge_asof(
            filled, ordered.drop(columns=[SERIES_COLUMN]), on=time,
            direction="backward"
        )
        filled[SERIES_COLUMN] = code
        for name in columns:
            filled[name] = 0
        added.append(filled)
        counts.append((series_label(ordered.iloc[0], by), len(absent)))
    result = pd.concat([source, *added], ignore_index=True) if added else (
        source
    )

    # 系列が最初に現れた順と日の順 (日付の欠損した行は最後)
    result = result.sort_values(
        [SERIES_COLUMN, time], kind="stable", na_position="last"
    )
    result = result.drop(columns=[SERIES_COLUMN]).reset_index(drop=True)
    for name in columns:
        if pd.api.types.is_integer_dtype(frame[name]):
            result[name] = result[name].astype(frame[name].dtype)
    notes = [filled_note(counts, columns)]

    return result, notes


def series_label(row: pd.Series, by: list[str]) -> str:
    """
    系列を文に挙げる名前 (系列を分ける列の値) を返す関数

    Parameters
    ----------
    row: pd.Series
        系列の 1 行
    by: list[str]
        系列を分ける列

    Returns
    ----------
    label: str
        値を「/」でつないだ名前 (系列を分ける列が無ければ「全体」)
    """
    # 欠損は空の印
    if not by:
        return WHOLE
    label = " / ".join(
        "(欠損)" if pd.isna(row[name]) else str(row[name]) for name in by
    )

    return label


def filled_note(counts: list[tuple[str, int]], columns: list[str]) -> str:
    """
    埋めた日数の合計と, 系列ごとの日数の文を作る関数

    Parameters
    ----------
    counts: list[tuple[str, int]]
        系列の名前と埋めた日数の並び
    columns: list[str]
        0 で埋めた列

    Returns
    ----------
    note: str
        画面に出す文
    """
    # 埋めた日の無い場合
    op = quoted_step("fill_dates")
    if not counts:
        return f"記録の無い日が無かったので、{op}では行を足していません。"

    # 多い順に上限まで
    ordered = sorted(counts, key=lambda item: (-item[1], item[0]))
    total = sum(days for _, days in counts)
    listed = "、".join(
        f"{name}{'' if name == WHOLE else ' '}に {days} 日"
        for name, days in ordered[:FILLED_EXAMPLES]
    )
    if len(ordered) > FILLED_EXAMPLES:
        listed += f" ほか {len(ordered) - FILLED_EXAMPLES} 件"
    filled = (
        f"列 {', '.join(columns)} を 0 にしました" if columns
        else "0 で埋める列はありません"
    )
    note = (
        f"{op}で、記録の無い日 {total} 日分の行を足し、{filled} "
        f"(系列 {len(counts)} 件で、{listed})。"
    )

    return note


def apply_aggregate_rows(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    行の集計の手順を登録簿の形でかける関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        aggregate_rows の引数
    state: dict
        使わない

    Returns
    ----------
    result: pd.DataFrame
        まとめた表
    """
    # 文は捨てて表だけ
    result, _ = aggregate_rows(frame, params)

    return result


def apply_fill_dates(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    記録の無い日の 0 埋めの手順を登録簿の形でかける関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        fill_dates の引数
    state: dict
        使わない

    Returns
    ----------
    result: pd.DataFrame
        日を埋めた表
    """
    # 文は捨てて表だけ
    result, _ = fill_dates(frame, params)

    return result


def shape_frame(
    frame: pd.DataFrame, steps: list, optional: Collection[str] = ()
) -> tuple[pd.DataFrame, list[str]]:
    """
    手順の先頭の表を整える手順を, 表に順にかける関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    steps: list
        レシピの手順 (先頭の表を整える手順だけをかける)
    optional: Collection[str] = ()
        表に無ければ集計する列と 0 で埋める列から外す列 (推論のときの
        目的変数)

    Returns
    ----------
    result: pd.DataFrame
        整えた表 (行の名前は 0 からの位置)
    notes: list[str]
        手順ごとの文

    Raises
    ----------
    ValueError
        手順が失敗した場合 (番号と手順の名前を添える)
    """
    # 先頭から続く表を整える手順
    result = frame.copy()
    result.columns = [str(name) for name in result.columns]
    notes: list[str] = []
    shapers = {"aggregate_rows": aggregate_rows, "fill_dates": fill_dates}
    for number, spec in enumerate(steps, 1):
        if spec.get("op") not in SHAPE_STEPS:
            break
        params = {k: v for k, v in spec.items() if k not in ("op", "state")}
        try:
            # 表に無い目的変数は, 集計も 0 埋めもしない (他の手順と同じ)
            absent = [
                name for name in name_list(
                    params.get("columns"), "columns", spec["op"]
                )
                if name in optional and name not in result.columns
            ]
            if absent:
                params["columns"] = [
                    name for name in name_list(
                        params["columns"], "columns", spec["op"]
                    ) if name not in absent
                ]
            result, said = shapers[spec["op"]](
                result, params, bool(absent)
            )
        except (KeyError, ValueError, TypeError) as error:
            # 手順の名前は, 中の文に無いときだけ添える
            name = quoted_step(spec["op"])
            place = f"手順 {number}" + (
                " " if name in str(error) else name
            )
            raise ValueError(f"{place}で失敗しました: {error}") from error
        notes.extend(said)
    result = result.reset_index(drop=True)

    return result, notes


def shape_count(steps: list) -> int:
    """
    手順の先頭から続く, 表を整える手順の数を返す関数

    Parameters
    ----------
    steps: list
        レシピの手順

    Returns
    ----------
    count: int
        先頭の表を整える手順の数
    """
    # 最初の他の手順まで
    count = 0
    for spec in steps:
        if not isinstance(spec, dict) or spec.get("op") not in SHAPE_STEPS:
            break
        count += 1

    return count


def check_shape_steps(steps: list) -> None:
    """
    表を整える手順が手順の先頭にだけあることを確かめる関数

    Parameters
    ----------
    steps: list
        レシピの手順

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        他の手順より後に表を整える手順がある場合
    """
    # 先頭から続く分の後にあるもの
    head = shape_count(steps)
    late = [
        (number, spec["op"]) for number, spec in enumerate(steps, 1)
        if number > head and isinstance(spec, dict)
        and spec.get("op") in SHAPE_STEPS
    ]
    if late:
        names = "と".join(sorted({quoted_step(op) for _, op in late}))
        numbers = ", ".join(str(number) for number, _ in late)
        raise ValueError(
            f"{names}の手順は、手順の先頭 (他の手順より前) に置いてください"
            f" (手順 {numbers})。読み込んだ表の形を先に整えてから、他の手順"
            "をかけるためです。"
        )
