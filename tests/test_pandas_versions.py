import numpy as np
import pandas as pd
import pytest

from ml_eda.data import Data
from ml_eda.pipeline import assign_splits, prepare
from ml_eda.recipe import STEPS, as_text, fit_one_hot
from ml_eda.tidy import aggregate_rows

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
