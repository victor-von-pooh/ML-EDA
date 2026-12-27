import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_eda.data import Data
from ml_eda.loaders import load_tables
from ml_eda.pipeline import assign_splits, prepare
from ml_eda.profile import (
    categorical_associations, correlation_ratio, describe_column
)
from ml_eda.recipe import STEPS, as_text, fit_one_hot
from ml_eda.tidy import aggregate_rows
from ml_eda.written import value_type

# pandas のバージョンで変わりやすい所を, 書いた値と比べる. CI は pandas 2 と
# 3 の両方で流すので, どちらかで変わればここで落ちる


def test_group_split_order() -> None:
    """
    件数の同じグループが多くても, 分割に入るグループが決まった組になること
    を確かめる関数

    Returns
    ----------
    None
    """
    # 同じ件数のグループが 17 個以上あると, value_counts の順はバージョンで
    # 違う
    names = [f"m{number:02}" for number in range(40)]
    frame = pd.DataFrame({"member": np.repeat(names, 3)})
    split = {"method": "group", "column": "member", "valid": 0.1,
             "test": 0.1, "seed": 0}
    labels = assign_splits(frame, split, {})
    found = {
        name: sorted(set(frame["member"][labels == name]))
        for name in ("test", "valid")
    }
    assert found == {"test": ["m04", "m11", "m24", "m27"],
                     "valid": ["m02", "m03", "m23", "m34"]}


def test_group_time_missing() -> None:
    """
    グループの列に空の行があり, 始まりの日が同じグループが並んでも, 空の
    行を先頭に並べて分割することを確かめる関数

    Returns
    ----------
    None
    """
    # 空の行の入った番号の列は小数になり, pandas 2 の astype(str) では空が
    # 「nan」の文字になって最後に並ぶ
    stores = [*range(1001, 1010), None]
    frame = pd.DataFrame({
        "store": np.tile(np.array(stores, dtype=float), 4),
        "day": np.repeat(pd.date_range("2026-01-01", periods=4), 10),
    })
    split = {"method": "group_time", "column": "store", "valid": 0.1,
             "test": 0.1, "seed": 0}
    labels = assign_splits(frame, split, {"time": "day"})
    found = {
        name: frame["store"][labels == name].unique().tolist()
        for name in ("test", "valid")
    }
    assert found == {"test": [1009.0], "valid": [1008.0]}


def test_strata_missing() -> None:
    """
    目的の列に空の行がある表でも, 層に分ける分割が決まった組になることを
    確かめる関数

    Returns
    ----------
    None
    """
    # 空の行は層に入れず, 学習用に残る
    frame = pd.DataFrame({
        "plan": ["a", "b", None, "a"] * 10,
        "member": [f"m{number // 4}" for number in range(40)],
    })
    split = {"method": "stratified", "valid": 0.2, "test": 0.2, "seed": 0}
    labels = assign_splits(frame, split, {"target": "plan"})
    assert set(labels[frame["plan"].isna()]) == {"train"}
    assert labels.value_counts().to_dict() == {
        "train": 24, "valid": 8, "test": 8
    }

    # グループの層は, 空でない行で最も多い値
    frame["plan"] = [None, None, None, "a", "b", "b", None, "b"] * 5
    split = {**split, "method": "stratified_group", "column": "member"}
    labels = assign_splits(frame, split, {"target": "plan"})
    found = {
        name: sorted(set(frame["member"][labels == name]))
        for name in ("test", "valid")
    }
    assert found == {"test": ["m4", "m9"], "valid": ["m3", "m8"]}


def test_overlap_missing(tmp_path: Path) -> None:
    """
    リストの列がある JSON をつなぐときに, 項目の無い行と null の行を同じ値と
    見て, 重なる行を外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    first = [{"tags": [1], "note": "x"}, {"tags": [2], "note": None}]
    second = [{"tags": [2]}, {"tags": [3], "note": "x"}]
    for name, rows in (("a", first), ("b", second)):
        (tmp_path / f"{name}.json").write_text(json.dumps(rows))
    data = load_tables([tmp_path / "a.json", tmp_path / "b.json"])
    assert data.frame["tags"].tolist() == [[1], [2], [3]]


def test_profile_missing() -> None:
    """
    列の様子で, 空の行を値の 1 種類と数えないことを確かめる関数

    Returns
    ----------
    None
    """
    # リストの列の種類の数
    lists = pd.Series([[1], [1], None, [2], None])
    assert describe_column(lists, {})["unique"] == 2

    # 空でない行では 2 つの列の値がそろう
    frame = pd.DataFrame({
        "plan": ["a", "b", None, "a", "b", None] * 10,
        "area": ["x", "y", "x", "x", "y", "y"] * 10,
    })
    columns = {name: describe_column(frame[name], {}) for name in frame}
    found = categorical_associations(frame, columns)
    assert found["cramers_v"][0][1] == pytest.approx(1.0)

    # カテゴリと数値の関連も, 空でない行だけで求める
    values = pd.Series([1.0, 2.0, 9.0, 1.0, 2.0, 5.0] * 10)
    assert correlation_ratio(frame["plan"], values) == pytest.approx(1.0)


def test_written_type_missing() -> None:
    """
    数える行で全て空になった文字の列は, 学習したときの値の記録に同じ型で
    書くことを確かめる関数

    Returns
    ----------
    None
    """
    names = pd.Series(["a", "b", None])
    assert value_type(names) == "text"
    assert value_type(names.iloc[2:]) == "other"


def test_one_hot_order() -> None:
    """
    件数の同じカテゴリは, 先に出たものから上限まで選ぶことを確かめる関数

    Returns
    ----------
    None
    """
    names = [f"c{number}" for number in reversed(range(60))]
    frame = pd.DataFrame({"plan": [*names, "c7", "c7", "c3"]})
    params = {"columns": ["plan"], "max_categories": 6}
    state = fit_one_hot(frame, params, {})
    assert state["categories"]["plan"] == [
        "c7", "c3", "c59", "c58", "c57", "c56"
    ]


@pytest.mark.parametrize("values, expected", [
    (["a", None, "b"], ["a", None, "b"]),
    ([1.0, None, 2.5], ["1.0", None, "2.5"]),
    (pd.to_datetime(["2026-01-01", None]), ["2026-01-01", None]),
    (pd.Categorical(["a", None]), ["a", None]),
])
def test_text_keeps_missing(values: object, expected: list) -> None:
    """
    文字に変える手順が, 欠損を「nan」や「None」の文字にしないことを確かめる
    関数

    Parameters
    ----------
    values: object
        列の値
    expected: list
        文字にした値 (欠損は None)

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({"plan": values})
    cast = STEPS["cast"].apply(frame, {"columns": ["plan"], "to": "str"}, {})
    for text in (cast["plan"], as_text(frame["plan"])):
        assert [None if pd.isna(value) else value for value in text] == (
            expected
        )


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_time_lag_units(unit: str) -> None:
    """
    日時の細かさ (Parquet ではミリ秒やマイクロ秒が多い) が違っても, 時刻で
    ずらす手順の値が同じことを確かめる関数

    Parameters
    ----------
    unit: str
        日時の細かさ

    Returns
    ----------
    None
    """
    days = pd.date_range("2026-01-01", periods=6, freq="D").as_unit(unit)
    frame = pd.DataFrame({"day": days, "sold": [1.0, 2.0, 4.0, 8.0, 16.0,
                                                32.0]})
    params = {"columns": ["sold"], "time": "day", "freq": "1D"}
    lagged = STEPS["lag"].apply(
        frame, {**params, "lags": [2], "windows": [2]}, {}
    )
    apart = STEPS["lag"].apply(
        frame, {**params, "lags": [], "windows": [2], "gap": 2}, {}
    )
    ahead = STEPS["lead"].apply(
        frame, {"column": "sold", "horizon": 2, "time": "day",
                "freq": "1D"}, {}
    )
    assert lagged["sold_lag2"].tolist()[2:] == [1.0, 2.0, 4.0, 8.0]
    assert lagged["sold_mean2"].tolist()[1:] == [1.0, 1.5, 3.0, 6.0, 12.0]
    assert apart["sold_mean2_gap2"].tolist()[2:] == [1.0, 1.5, 3.0, 6.0]
    assert ahead["sold"].tolist() == [4.0, 8.0, 16.0, 32.0]


def test_same_time_not_mixed() -> None:
    """
    移動平均に, 同じ時刻の行の値 (その行の値も) が混ざらないことを確かめる
    関数 (pandas 2.1 までは混ざるので, 入れる pandas は 2.2 から)

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({
        "day": pd.to_datetime(["2026-01-01"] * 3 + ["2026-01-02"]),
        "sold": [2.0, 3.0, 7.0, 9.0],
    })
    found = STEPS["lag"].apply(frame, {
        "columns": ["sold"], "lags": [], "windows": [3], "time": "day",
        "freq": "1D"
    }, {})
    assert found["sold_mean3"].isna().tolist() == [True] * 3 + [False]
    assert found["sold_mean3"].iloc[3] == 4.0


def test_aggregate_categories() -> None:
    """
    分類の型の列でまとめても, 表に無い組み合わせの行を作らないことを確かめる
    関数

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({
        "store": pd.Categorical(["a", "b", "b"]),
        "item": pd.Categorical(["x", "y", "y"]), "sold": [1, 2, 3],
    })
    result, _ = aggregate_rows(frame, {
        "by": ["store", "item"], "columns": ["sold"], "how": "sum"
    })
    assert result["store"].tolist() == ["a", "b"]
    assert result["sold"].tolist() == [1, 5]


def test_prepare_same_table() -> None:
    """
    グループの分割とワンホットを続けた前処理の結果が, 決まった列と行になる
    ことを確かめる関数

    Returns
    ----------
    None
    """
    numbers = np.arange(120)
    frame = pd.DataFrame({
        "member": [f"m{number // 3:02}" for number in numbers],
        "plan": [f"c{number * 7 % 40}" for number in numbers],
        "amount": numbers * 1.5,
    })
    recipe = {
        "format_version": 1, "target": "amount", "task": "regression",
        "steps": [
            {"op": "one_hot", "columns": ["plan"], "max_categories": 3},
            {"op": "drop_columns", "columns": ["member"]},
        ],
        "split": {"method": "group", "column": "member", "valid": 0.1,
                  "test": 0.1, "seed": 0},
    }
    made = prepare(Data(kind="table", frame=frame), recipe)
    assert made.features == ["plan=c0", "plan=c28", "plan=c35"]
    assert made.positions["test"] == [
        12, 13, 14, 33, 34, 35, 72, 73, 74, 81, 82, 83
    ]
