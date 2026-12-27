from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from ml_eda import Dataset, export_dataset, load_data, load_dataset


def fitted(
    tmp_path: Path, frame: pd.DataFrame, steps: list[dict], **recipe
) -> Dataset:
    """
    表を学習用に書き出して, 推論の前処理に使えるように読み直す関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    frame: pd.DataFrame
        表
    steps: list[dict]
        レシピの手順
    recipe
        レシピの他の項目 (target など)

    Returns
    ----------
    dataset: Dataset
        読み直した学習用のデータ
    """
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    body = {
        "task": "regression", "steps": steps,
        "split": {"method": "random", "valid": 0.2, "seed": 0}, **recipe
    }
    export_dataset(load_data(path), body, tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")

    return dataset


def visits(count: int = 20) -> pd.DataFrame:
    """
    会員ごとに 2 行ずつある表を作る関数

    Parameters
    ----------
    count: int = 20
        行の数

    Returns
    ----------
    frame: pd.DataFrame
        会員, 来店の回数 (1 からの通し番号), 正解の表
    """
    frame = pd.DataFrame({
        "member": [f"m{row // 2}" for row in range(count)],
        "visits": np.arange(count) + 1.0,
        "sales": [float(row // 4) for row in range(count)],
    })

    return frame


def series() -> pd.DataFrame:
    """
    同じ日の行が重なる, 時刻の順の表を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    frame: pd.DataFrame
        日の番号, 気温, 後の手順で消すメモ, 2 つの正解の表
        (1 と 2 行目はメモだけ, 4 と 5 行目は気温が違う. 位置は 0 から)
    """
    frame = pd.DataFrame({
        "day": [0, 1, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9],
        "temp": [10.0, 11, 11, 12, 13, 30, 14, 15, 16, 17, 18, 19],
        "memo": list("abcdefghijkl"),
        "sales": np.arange(12) + 100.0,
        "guests": np.arange(12) + 200.0,
    })

    return frame


@pytest.mark.parametrize("columns", [
    ["member"], ["sales"], "sales", ["member", "sales"], None, []
])
def test_duplicates_keep_own_values(
    tmp_path: Path, columns: Optional[list[str]]
) -> None:
    """
    重複を除く手順があっても, 推論ではどの行も自分の値になり, 正解の列の
    有無や値で変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    columns: Optional[list[str]]
        重複を見る列 (None は書かない)

    Returns
    ----------
    None
    """
    step = {"op": "drop_duplicates"}
    if columns is not None:
        step["columns"] = columns
    frame = visits()
    dataset = fitted(
        tmp_path, frame, [step, {"op": "drop_columns", "columns": ["member"]}],
        target="sales"
    )
    kept = len(dataset.frames["train"]) + len(dataset.frames["valid"])
    assert kept == len(frame.drop_duplicates(columns or None))

    # 正解を知っている表, 知らない表, 全ての行で同じ値の表, 1 行ずつ
    tables = [
        frame, frame.drop(columns=["sales"]), frame.assign(sales=np.nan),
        frame.assign(sales=1.0)
    ]
    for table in tables:
        out = dataset.transform(table)
        assert out["visits"].tolist() == frame["visits"].tolist()
        assert out.attrs["dropped"] == {} and out.attrs["copied"] == {}
    for row in range(4):
        out = dataset.transform(frame.iloc[[row]])
        assert out["visits"].tolist() == [row + 1.0]


def test_duplicates_in_unlabeled_split(tmp_path: Path) -> None:
    """
    正解の無い行の書き出しでも, 重複とみなした行が自分の値のまま残ることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = visits()
    frame.loc[16:, "sales"] = np.nan
    dataset = fitted(
        tmp_path, frame, [
            {"op": "drop_duplicates", "columns": ["sales"]},
            {"op": "drop_columns", "columns": ["member"]},
        ],
        target="sales", split={
            "method": "random", "valid": 0.2, "seed": 0, "unlabeled": "keep"
        }
    )
    part = dataset.frames["unlabeled"]
    assert part["visits"].tolist() == [17.0, 18.0, 19.0, 20.0]


@pytest.mark.parametrize("columns", [None, "auto", ["guests", "temp"]])
def test_missing_second_target_is_predicted(
    tmp_path: Path, columns: Optional[list[str]]
) -> None:
    """
    欠損のある行を除く手順が, 推論では 2 つ目からの正解の欠損を見ず, 正解
    以外の列の欠損は今までどおり見ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    columns: Optional[list[str]]
        欠損を見る列 (None は書かない)

    Returns
    ----------
    None
    """
    step = {"op": "drop_missing"}
    if columns is not None:
        step["columns"] = columns
    frame = series()
    dataset = fitted(
        tmp_path, frame, [step, {"op": "drop_columns", "columns": ["memo"]}],
        target="sales", targets=["sales", "guests"]
    )

    # 1 つ目だけ, 2 つ目だけ, 両方の正解が空の行と, 気温が空の行
    frame.loc[[7, 9], "sales"] = np.nan
    frame.loc[[8, 9], "guests"] = np.nan
    frame.loc[10, "temp"] = np.nan
    out = dataset.transform(frame)
    assert out.attrs["dropped"] == {10: "drop_missing"}
    assert out["temp"].tolist()[:10] == frame["temp"].tolist()[:10]
    blind = dataset.transform(frame.drop(columns=["sales", "guests"]))
    pd.testing.assert_frame_equal(out, blind)
    assert blind.attrs == out.attrs


def test_missing_source_of_range_lead_is_predicted(tmp_path: Path) -> None:
    """
    先の範囲を正解にするとき, 元の正解の列が空の行も推論では落とさない
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = series().assign(
        day=pd.date_range("2024-01-01", periods=12).strftime("%Y-%m-%d")
    )
    dataset = fitted(
        tmp_path, frame, [
            {"op": "lead", "horizon": 2, "time": "day", "mode": "range"},
            {"op": "drop_missing"},
            {"op": "drop_columns", "columns": ["day", "memo", "guests"]},
        ],
        target="sales", task="forecasting"
    )
    assert dataset.targets == ["sales_lead1", "sales_lead2"]
    frame.loc[11, "sales"] = np.nan
    out = dataset.transform(frame)
    assert out.attrs["dropped"] == {}
    assert out["temp"].tolist() == frame["temp"].tolist()


def test_filter_by_second_target_keeps_unknown_rows(tmp_path: Path) -> None:
    """
    2 つ目からの正解の条件で行を絞る手順が, 推論では正解の分からない行を
    残し, 分かっていて条件に外れる行は落とすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = series()
    dataset = fitted(
        tmp_path, frame, [
            {"op": "filter_rows", "column": "guests", "compare": ">",
             "value": 200},
            {"op": "drop_columns", "columns": ["memo"]},
        ],
        target="sales", targets=["sales", "guests"]
    )
    frame.loc[11, "guests"] = np.nan
    out = dataset.transform(frame)
    assert out.attrs["dropped"] == {0: "filter_rows"}
    assert out["temp"].iloc[-1] == 19.0

    # 正解の列が表に無くても止まらない
    blind = dataset.transform(frame.drop(columns=["sales", "guests"]))
    assert blind.attrs["dropped"] == {}
    assert blind["temp"].tolist() == frame["temp"].tolist()


def test_copied_rows_before_lag(tmp_path: Path) -> None:
    """
    重複を除いてから過去の値の列を作るとき, 過去の値は学習のときとそろい,
    残した行の値が入った行のうち自分の値と違う行だけが分かることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = series()
    dataset = fitted(
        tmp_path, frame, [
            {"op": "drop_duplicates", "columns": ["day"]},
            {"op": "lag", "columns": ["temp"], "lags": [1]},
            {"op": "drop_columns", "columns": ["memo", "guests"]},
        ],
        target="sales"
    )
    out = dataset.transform(frame)
    assert out["temp"].tolist() == [
        10, 11, 11, 12, 13, 13, 14, 15, 16, 17, 18, 19
    ]
    assert out["temp_lag1"].tolist()[1:] == [
        10, 10, 11, 12, 12, 13, 14, 15, 16, 17, 18
    ]

    # 2 行目はメモと正解だけが違う (予測に使わない) ので, 印は 5 行目だけ
    assert out.attrs["copied"] == {5: 4}
    assert out.attrs["dropped"] == {}
    train = dataset.frames["train"].set_index("day")["temp_lag1"]
    ours = out.assign(day=frame["day"]).drop_duplicates("day")
    ours = ours.set_index("day")["temp_lag1"].loc[train.index]
    pd.testing.assert_series_equal(train, ours, check_dtype=False)


def test_copied_rows_through_two_steps(tmp_path: Path) -> None:
    """
    重複を除く手順が 2 つあるときも最後に残った行を指し, 残した行が後で
    落ちた行には印を付けないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 0 と 1 行目は気温まで同じ, 2 行目は気温だけが違う. 5 と 6 行目は同じ
    # 日で, 残した 5 行目は条件で落ちる
    frame = series().assign(
        day=[0, 0, 0, 1, 2, 3, 3, 4, 5, 6, 7, 8],
        temp=[10.0, 10, 12, 13, 14, 90, 16, 17, 18, 19, 20, 21],
    )
    dataset = fitted(
        tmp_path, frame, [
            {"op": "drop_duplicates", "columns": ["day", "temp"]},
            {"op": "drop_duplicates", "columns": ["day"]},
            {"op": "filter_rows", "column": "temp", "compare": "<",
             "value": 50},
            {"op": "lag", "columns": ["temp"], "lags": [1]},
            {"op": "drop_columns", "columns": ["memo", "guests"]},
        ],
        target="sales"
    )
    out = dataset.transform(frame)
    assert out.attrs["copied"] == {2: 0}
    assert out.attrs["dropped"] == {5: "filter_rows", 6: "filter_rows"}

    # 途中の行を挟んで 2 段で除かれた行も, 途中の違いから印が付く
    frame = frame.assign(
        day=[0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        temp=[10.0, 12, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    )
    out = dataset.transform(frame)
    assert out.attrs["copied"] == {1: 0, 2: 0}


def test_unknown_rows_keep_history(tmp_path: Path) -> None:
    """
    欠損のある行を除いてから過去の値の列を作るとき, 正解の分かる行の過去の
    値は学習のときとそろったままで, 分からない行も予測できることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習では 2 つ目の正解の空の 4 行目を除いてから過去の値を作る
    frame = series()
    frame.loc[4, "guests"] = np.nan
    dataset = fitted(
        tmp_path, frame, [
            {"op": "drop_missing"},
            {"op": "lag", "columns": ["temp"], "lags": [1]},
            {"op": "drop_columns", "columns": ["memo"]},
        ],
        target="sales", targets=["sales", "guests"]
    )
    out = dataset.transform(frame)
    lag = out["temp_lag1"].tolist()
    assert out.attrs["dropped"] == {}
    assert lag[1:4] == [10, 11, 11]
    assert lag[4] == 12 and lag[5] == 12
    assert lag[6:] == [30, 14, 15, 16, 17, 18]
    train = dataset.frames["train"].set_index("day")
    row = train[train["temp"] == 30]
    assert row.empty or row["temp_lag1"].tolist() == [12]

    # 1 つ目の正解だけが空の行は, 後ろの行にとっての過去の行に数える
    frame.loc[[4, 7], ["sales", "guests"]] = [[104, 204], [np.nan, 207]]
    lag = dataset.transform(frame)["temp_lag1"].tolist()
    assert lag[1:] == [10, 11, 11, 12, 13, 30, 14, 15, 16, 17, 18]


def test_copied_rows_with_unknown_target(tmp_path: Path) -> None:
    """
    過去の正解を読むモデルで, 正解の分かる行と分からない行が混ざっていても,
    残した行の値が入った行を元の位置で返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = series()
    dataset = fitted(
        tmp_path, frame, [
            {"op": "drop_duplicates", "columns": ["day"]},
            {"op": "lag", "columns": ["sales"], "lags": [1]},
            {"op": "drop_columns", "columns": ["memo", "guests"]},
        ],
        target="sales"
    )

    # 途中の 3 行目は分からず, 最後の 2 行は同じ日の先の予測
    frame.loc[[3, 10, 11], "sales"] = np.nan
    frame.loc[11, "day"] = 8
    out = dataset.transform(frame)
    assert out.attrs["copied"] == {5: 4, 11: 10}
    assert out["temp"].iloc[[5, 11]].tolist() == [13, 18]
    lag = out["sales_lag1"].tolist()
    assert lag[4:7] == [101, 101, 104] and lag[10:] == [109, 109]


def test_steps_after_lag_do_not_change_rows(tmp_path: Path) -> None:
    """
    過去の値の列を作った後に行を落とす手順は, 推論では重複を除かず, 正解の
    空の行も後ろの行にとっての過去の行に数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = series()
    dataset = fitted(
        tmp_path, frame, [
            {"op": "lag", "columns": ["temp"], "lags": [1]},
            {"op": "drop_duplicates", "columns": ["day"]},
            {"op": "drop_missing", "columns": ["guests"]},
            {"op": "drop_columns", "columns": ["memo"]},
        ],
        target="sales", targets=["sales", "guests"]
    )
    frame.loc[7, "guests"] = np.nan
    out = dataset.transform(frame)
    assert out["temp"].tolist() == frame["temp"].tolist()
    assert out["temp_lag1"].tolist()[1:] == frame["temp"].tolist()[:-1]
    assert out.attrs["dropped"] == {} and out.attrs["copied"] == {}


def test_filtered_target_keeps_history(tmp_path: Path) -> None:
    """
    2 つ目からの正解の条件で行を絞ってから過去の値の列を作るとき, 正解の
    分かる行の過去の値が学習のときとそろうことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習では正解の空の 4 行目が無く, 条件に外れる 6 行目も除かれる
    frame = series()
    frame.loc[4, "guests"] = np.nan
    dataset = fitted(
        tmp_path, frame, [
            {"op": "filter_rows", "column": "guests", "compare": "!=",
             "value": 206},
            {"op": "lag", "columns": ["temp"], "lags": [1]},
            {"op": "drop_columns", "columns": ["memo"]},
        ],
        target="sales", targets=["sales", "guests"]
    )
    out = dataset.transform(frame)
    assert out.attrs["dropped"] == {6: "filter_rows"}
    lag = out["temp_lag1"].tolist()
    assert lag[1:6] == [10, 11, 11, 12, 12]
    assert lag[7:] == [30, 15, 16, 17, 18]


@pytest.mark.parametrize("columns", [None, []])
def test_copied_rows_need_a_difference(
    tmp_path: Path, columns: Optional[list[str]]
) -> None:
    """
    全ての列が同じ行だけを除くときは印が付かないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    columns: Optional[list[str]]
        重複を見る列 (None は書かない)

    Returns
    ----------
    None
    """
    step = {"op": "drop_duplicates"}
    if columns is not None:
        step["columns"] = columns
    frame = series()
    frame.loc[2] = frame.loc[1]
    dataset = fitted(
        tmp_path, frame, [
            step, {"op": "lag", "columns": ["temp"], "lags": [1]},
            {"op": "drop_columns", "columns": ["memo", "guests"]},
        ],
        target="sales"
    )
    out = dataset.transform(frame)
    assert out["temp_lag1"].tolist()[1:4] == [10, 10, 11]
    assert out.attrs["copied"] == {}


def test_copied_rows_see_blanks_and_later_steps(tmp_path: Path) -> None:
    """
    片方だけが空の値と, 後ろの手順が読んでから消す列の違いでも, 残した行の
    値が入った行に印が付くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # memo は条件に合うかの列を作った後に消す
    frame = series()
    dataset = fitted(
        tmp_path, frame, [
            {"op": "drop_duplicates", "columns": ["day"]},
            {"op": "lag", "columns": ["temp"], "lags": [1]},
            {"op": "condition", "column": "memo", "compare": "==",
             "value": "b", "name": "mark"},
            {"op": "drop_columns", "columns": ["memo", "guests"]},
        ],
        target="sales"
    )
    assert dataset.transform(frame).attrs["copied"] == {2: 1, 5: 4}
    frame["memo"] = "a"
    frame.loc[5, "temp"] = np.nan
    assert dataset.transform(frame).attrs["copied"] == {5: 4}
    frame.loc[4, "temp"] = np.nan
    assert dataset.transform(frame).attrs["copied"] == {}


@pytest.mark.parametrize("removed", [None, 6, 12])
@pytest.mark.parametrize(("recipe", "columns", "blank"), [
    # 1 つ目の正解の過去の値を使うモデル
    ({"target": "sales"}, ["sales"], ["sales"]),
    # 2 つ目の正解が空の行を除いてから, 過去の値の列を作るモデル
    ({"target": "sales", "targets": ["sales", "guests"]}, ["temp"],
     ["guests"]),
    ({"target": "sales", "targets": ["sales", "guests"]}, ["temp", "sales"],
     ["sales", "guests"]),
], ids=["own", "second", "both"])
def test_partly_known_targets_keep_dtypes(
    tmp_path: Path, recipe: dict, columns: list[str], blank: list[str],
    removed: Optional[int]
) -> None:
    """
    真偽, 文字, 日付, 整数, 小数の列が混ざった表で, 正解が一部の行だけ空でも
    推論でき, 行の並びと列の型が変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    recipe: dict
        正解の列
    columns: list[str]
        過去の値を作る列
    blank: list[str]
        推論する表で一部の行を空にする正解の列
    removed: Optional[int]
        条件で落とす行の在庫の数 (6 は正解の分かる行, 12 は分からない行. 落ち
        た行は欠損になるので, 整数と真偽の列の型は元から変わる)

    Returns
    ----------
    None
    """
    count = 40
    days = pd.date_range("2026-01-01", periods=count)
    frame = pd.DataFrame({
        "date": days.strftime("%Y-%m-%d"),
        "opened": days.strftime("%Y-%m-%d"),
        "holiday": days.day_of_week >= 5,
        "weather": np.where(np.arange(count) % 3 == 0, "雨", "晴れ"),
        "stock": np.arange(count) + 1,
        "temp": np.arange(count) / 4 + 10,
        "guests": np.arange(count) + 200.0,
        "sales": np.arange(count) + 100.0,
    })
    dataset = fitted(tmp_path, frame, [
        {"op": "drop_missing"},
        *([{"op": "filter_rows", "column": "stock", "compare": "!=",
            "value": removed}] if removed else []),
        {"op": "lag", "columns": columns, "lags": [1]},
        {"op": "datetime_parts", "columns": ["date"],
         "parts": ["month", "dayofweek"]},
    ], **recipe)
    frame = load_data(tmp_path / "t.csv").frame
    whole = dataset.transform(frame)
    if removed is None:
        kinds = {dtype.kind for dtype in whole.dtypes}
        assert {"b", "i", "f", "M"} < kinds

    # 途中の 2 行と最後の行の正解が空の表. 行の名前が重なり, 位置の順でない表
    # でも, 渡した行の並びのまま
    lost = [11, 12, count - 1]
    part = frame.copy()
    part.loc[lost, blank] = np.nan
    names = np.arange(count)[::-1] // 2
    for given in (part, part.set_axis(names)):
        out = dataset.transform(given)
        assert out.index.tolist() == list(range(count))
        assert out["stock"].dropna().tolist() == [
            value for value in range(1, count + 1) if value != removed
        ]
        pd.testing.assert_series_equal(out.dtypes, whole.dtypes)
        # 過去の値の列のほかは, 正解を全て知っている表と同じ値
        kept = [name for name in out if "_lag" not in name]
        pd.testing.assert_frame_equal(out[kept], whole[kept])
        assert out.attrs["dropped"] == whole.attrs["dropped"]

    # 呼ぶ側が表に付けた値は, 配列でもそのまま残る
    part.attrs["note"] = np.arange(3)
    assert dataset.transform(part).attrs["note"].tolist() == [0, 1, 2]
