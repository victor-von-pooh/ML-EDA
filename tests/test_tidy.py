from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    describe_demand, describe_steps, export_dataset, load_dataset,
    load_recipe, prepare, preview
)
from ml_eda.data import Data
from ml_eda.tidy import aggregate_rows, fill_dates


def table_data(frame: pd.DataFrame) -> Data:
    """
    表から Data を作る関数

    Parameters
    ----------
    frame: pd.DataFrame
        表

    Returns
    ----------
    data: Data
        種類が表の Data
    """
    # 読み込みを通さない Data
    data = Data(kind="table", frame=frame, source={})

    return data


def make_receipts(days: int = 90) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    1 日に何回か売れた取引の記録と, 日ごとに足し合わせた正しい表を作る関数

    p0 は毎日売れ, p1 は 3 日に 1 日だけ売れる (他の日は記録が無い)

    Parameters
    ----------
    days: int = 90
        日数

    Returns
    ----------
    receipts: pd.DataFrame
        商品の id, 時刻のある日時, 大きさ, 売れた数の取引の表
    daily: pd.DataFrame
        商品の id と日ごとの売れた数 (売れなかった日は 0) の表
    """
    # 取引ごとの行 (同じ日に 2 回売れる日がある)
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    rows = []
    daily = []
    for product, size in (("p0", 1.0), ("p1", 2.0)):
        for number, date in enumerate(dates):
            sold = product == "p0" or number % 3 == 0
            total = 0
            if sold:
                for hour in (9, 15)[: 1 + number % 2]:
                    units = int(rng.integers(1, 6))
                    total += units
                    rows.append({
                        "product_id": product,
                        "time": date + pd.Timedelta(hours=hour),
                        "size": size, "units": units,
                    })
            daily.append({"product_id": product, "date": date,
                          "units": float(total)})
    receipts = pd.DataFrame(rows)
    frame = pd.DataFrame(daily)

    return receipts, frame


def receipt_recipe() -> dict:
    """
    取引の記録を日ごとにまとめ, 記録の無い日を 0 で埋める需要のレシピを
    作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    recipe: dict
        行の集計, 記録の無い日の 0 埋め, 過去の売れた数の列のレシピ
    """
    # 表を整える手順を先頭に
    recipe = {
        "format_version": 1, "task": "demand", "target": "units",
        "product": "product_id", "date": "time", "horizon": 7,
        "steps": [
            {"op": "aggregate_rows", "by": ["product_id", "time"],
             "columns": ["units"], "time": "time"},
            {"op": "fill_dates", "by": ["product_id"], "time": "time",
             "columns": ["units"], "until": "all"},
            {"op": "lag", "columns": ["units"], "lags": [1, 7],
             "windows": [7], "by": ["product_id"], "time": "time",
             "freq": "1D"},
        ],
        "split": {"method": "time", "valid": 0.2, "test": 0.2},
    }

    return recipe


def test_aggregate_sum_and_first() -> None:
    """
    同じ商品の同じ日の行を足し合わせ, 他の列はまとまりの最初の値にし,
    値の違う列を文に挙げることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 同じ日の 2 行と, 値の違う列 note
    frame = pd.DataFrame({
        "product_id": ["a", "a", "b", "a"],
        "date": ["2024-01-02", "2024-01-02", "2024-01-01", "2024-01-01"],
        "units": [1, 2, 5, np.nan],
        "note": ["x", "y", "z", np.nan],
    })
    result, notes = aggregate_rows(
        frame, {"by": ["product_id", "date"], "columns": ["units"]}
    )

    assert result.columns.tolist() == frame.columns.tolist()
    assert result[["product_id", "date"]].values.tolist() == [
        ["a", "2024-01-01"], ["a", "2024-01-02"], ["b", "2024-01-01"]
    ]
    # 全てが欠損のまとまりは 0 でなく欠損
    assert np.isnan(result["units"].iloc[0])
    assert result["units"].iloc[1:].tolist() == [3.0, 5.0]
    assert result["note"].tolist()[1:] == ["x", "z"]
    assert "4 行を 3 行に" in notes[0]
    assert "note" in notes[1] and "欠損でない最初の値" in notes[1]
    assert "「列の削除」" in notes[1]


@pytest.mark.parametrize(("how", "expected"), [
    ("mean", [1.5, 5.0]), ("max", [2.0, 5.0]), ("min", [1.0, 5.0]),
    ("count", [2, 1]),
])
def test_aggregate_hows(how: str, expected: list) -> None:
    """
    集計の仕方ごとの値を確かめる関数

    Parameters
    ----------
    how: str
        集計の仕方
    expected: list
        まとまりごとの値

    Returns
    ----------
    None
    """
    # 2 つのまとまり
    frame = pd.DataFrame({"key": ["a", "a", "b"], "value": [1, 2, 5]})
    result, _ = aggregate_rows(
        frame, {"by": "key", "columns": "value", "how": how}
    )

    assert result["value"].tolist() == expected


def test_aggregate_by_day() -> None:
    """
    日にそろえる列の時刻を切り捨てて, 日ごとにまとめることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 時差のある値も時差を外して日にそろえる
    receipts, daily = make_receipts(10)
    result, _ = aggregate_rows(receipts, {
        "by": ["product_id", "time"], "columns": ["units"], "time": "time"
    })
    sold = daily[daily["units"] > 0].reset_index(drop=True)

    assert result["time"].tolist() == sold["date"].tolist()
    assert result["units"].tolist() == sold["units"].tolist()


@pytest.mark.parametrize(("params", "message"), [
    ({"columns": ["units"]}, "まとめる列"),
    ({"by": ["key"]}, "集計する列"),
    ({"by": ["key"], "columns": ["units"], "how": "median"}, "集計の仕方"),
    ({"by": ["nothing"], "columns": ["units"]}, "まとめる列に、表に無い列"),
    ({"by": ["key"], "columns": ["key"]}, "同じ列"),
    ({"by": ["key"], "columns": ["name"]}, "数ではありません"),
    ({"by": ["key"], "columns": ["units"], "time": "day"}, "by"),
    ({"by": ["key", "day"], "columns": ["units"], "time": "day"},
     "読めない値"),
])
def test_aggregate_errors(params: dict, message: str) -> None:
    """
    行の集計の引数のエラーを確かめる関数

    Parameters
    ----------
    params: dict
        引数
    message: str
        エラーの文に含む文字

    Returns
    ----------
    None
    """
    # 引数ごとのエラー
    frame = pd.DataFrame({
        "key": ["a", "b"], "units": [1, 2], "name": ["x", "y"],
        "day": ["2024-01-01", "あした"],
    })
    with pytest.raises(ValueError, match=message):
        aggregate_rows(frame, params)


def test_fill_dates_series_and_all() -> None:
    """
    系列ごとの抜けた日を 0 で埋め, 他の列は前の日の値を引き継ぎ, 埋めた
    日数を系列ごとに挙げることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # a は 1/2 が抜け, b は 1/3 で終わる (全体の最後は 1/4)
    frame = pd.DataFrame({
        "product_id": ["a", "a", "a", "b"],
        "date": ["2024-01-01", "2024-01-03", "2024-01-04", "2024-01-03"],
        "units": [3, 4, 5, 6],
        "price": [10.0, 11.0, 12.0, 20.0],
    })
    result, notes = fill_dates(frame, {
        "by": ["product_id"], "time": "date", "columns": ["units"]
    })

    assert len(result) == 5
    added = result.iloc[1]
    assert added["product_id"] == "a"
    assert added["date"] == pd.Timestamp("2024-01-02")
    assert added["units"] == 0 and added["price"] == 10.0
    assert result["units"].dtype == frame["units"].dtype
    assert "系列 1 件で、a に 1 日" in notes[0]
    assert "記録の無い日 1 日分の行" in notes[0]

    # 全ての系列の最後の日まで
    result, notes = fill_dates(frame, {
        "by": ["product_id"], "time": "date", "columns": ["units"],
        "until": "all",
    })
    last = result.iloc[-1]
    assert len(result) == 6
    assert last["product_id"] == "b"
    assert last["date"] == pd.Timestamp("2024-01-04")
    assert last["units"] == 0 and last["price"] == 20.0
    assert "計" not in notes[0] and "2 日" in notes[0]


def test_fill_dates_nothing_and_errors() -> None:
    """
    埋める日が無い場合の文と, 記録の無い日の 0 埋めのエラーを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 抜けが無い
    frame = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=3), "units": [1, 2, 3],
    })
    result, notes = fill_dates(frame, {"time": "date", "columns": "units"})
    assert len(result) == 3
    assert notes[0] == (
        "記録の無い日が無かったので、「記録の無い日の 0 埋め」では行を"
        "足していません。"
    )

    # 同じ日の行, 時刻のある行, 数でない列, 範囲の値
    twins = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="行の集計"):
        fill_dates(twins, {"time": "date", "columns": ["units"]})
    timed = frame.assign(date=frame["date"] + pd.Timedelta(hours=3))
    with pytest.raises(ValueError, match="時刻のある行"):
        fill_dates(timed, {"time": "date", "columns": ["units"]})
    named = frame.assign(units=["x", "y", "z"])
    with pytest.raises(ValueError, match="数ではありません"):
        fill_dates(named, {"time": "date", "columns": ["units"]})
    with pytest.raises(ValueError, match="until"):
        fill_dates(frame, {"time": "date", "columns": ["units"],
                           "until": "end"})


def test_fill_dates_whole_series() -> None:
    """
    系列を分ける列が無いとき, 埋めた日数の文が「全体に」と続くことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1/2 が抜けた 1 つの系列
    frame = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-03"], "units": [1, 2],
    })
    _, notes = fill_dates(frame, {"time": "date", "columns": ["units"]})

    assert "(系列 1 件で、全体に 1 日)。" in notes[0]


def test_place_at_head_only() -> None:
    """
    表を整える手順は手順の先頭にだけ置けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 先頭に続けて置くのはよい
    recipe = receipt_recipe()
    load_recipe(recipe)

    # 手順の失敗の文は, 名前が中の文に無いときだけ添える
    data = table_data(pd.DataFrame({"x": [1]}))
    with pytest.raises(ValueError) as error:
        prepare(data, {"format_version": 1, "task": "none",
                       "steps": recipe["steps"][:1]})
    assert str(error.value).startswith(
        "手順 1「行の集計」で失敗しました: まとめる列に、表に無い列"
    )
    with pytest.raises(ValueError) as error:
        prepare(table_data(pd.DataFrame({"x": [1], "d": ["あした"]})), {
            "format_version": 1, "task": "none",
            "steps": [{"op": "aggregate_rows", "by": ["d"],
                       "columns": ["x"], "time": "d"}],
        })
    assert str(error.value).startswith(
        "手順 1 で失敗しました: 「行の集計」で、列 d に"
    )

    # 他の手順の後はエラー
    recipe["steps"] = [recipe["steps"][2], *recipe["steps"][:2]]
    with pytest.raises(ValueError, match="先頭") as error:
        load_recipe(recipe)
    assert "手順 2, 3" in str(error.value)
    assert "「行の集計」" in str(error.value)

    # 知らない引数も止める
    recipe = receipt_recipe()
    recipe["steps"][1]["value"] = 1
    with pytest.raises(ValueError, match="対応していない引数"):
        load_recipe(recipe)


def test_steps_listed() -> None:
    """
    手順の一覧に 2 つの手順があり, 列の説明に auto が無いことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 画面は列の説明の auto で「型から選ぶ」を出すので, 書かない
    steps = {step["op"]: step for step in describe_steps()}
    for op in ("aggregate_rows", "fill_dates"):
        assert not steps[op]["fits"]
        assert "auto" not in steps[op]["params"]["columns"]


def test_demand_end_to_end(tmp_path: Path) -> None:
    """
    取引の記録を外で整えずに, 組み込みの手順だけで書き出し, 推論の
    transform でも同じ集計と 0 埋めが当たることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 整えないと, 同じ日の行で止まる
    receipts, daily = make_receipts()
    plain = receipt_recipe()
    plain["steps"] = plain["steps"][2:]
    with pytest.raises(ValueError, match="「行の集計」"):
        prepare(table_data(receipts), plain)

    # 整えると, 外で整えた表と同じ目的の値
    shaped = prepare(table_data(receipts), receipt_recipe())
    tidy = daily.rename(columns={"date": "time"})
    manual = prepare(table_data(tidy), plain)
    for name, part in shaped.frames.items():
        expected = manual.frames[name]
        assert part["demand"].tolist() == expected["demand"].tolist()
        assert part["units_lag1"].tolist() == expected["units_lag1"].tolist()
    assert any("a に" in note or "p1 に" in note for note in shaped.notes)

    # 書き出しのレシピに残り, 推論でも同じ整えが当たる
    export_dataset(table_data(receipts), receipt_recipe(), tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    assert [step["op"] for step in dataset.recipe["steps"]][:2] == [
        "aggregate_rows", "fill_dates"
    ]
    assert not (tmp_path / "ds" / "learned.npz").exists()
    tail = receipts[receipts["time"] >= pd.Timestamp("2024-03-01")]
    shaped_tail = dataset.shape(tail)
    applied = dataset.transform(tail)
    assert len(applied) == len(shaped_tail)
    assert shaped_tail["time"].dt.normalize().equals(shaped_tail["time"])
    again = dataset.transform(shaped_tail, shaped=True)
    pd.testing.assert_frame_equal(applied, again)
    expected = daily[daily["date"] >= pd.Timestamp("2024-03-01")]
    p1 = shaped_tail[shaped_tail["product_id"] == "p1"]
    assert p1["units"].tolist() == expected.loc[
        expected["product_id"] == "p1", "units"
    ].tolist()[: len(p1)]


def test_keep_unlabeled_not_shaped_twice() -> None:
    """
    正解の分からない行の分割で, count の集計を 2 回かけないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 取引の数を販売数にする (2 回かけると全て 1 になる)
    receipts, _ = make_receipts()
    recipe = receipt_recipe()
    recipe["steps"][0]["how"] = "count"
    recipe["split"]["unlabeled"] = "keep"
    prepared = prepare(table_data(receipts), recipe)
    extra = prepared.frames["unlabeled"]

    assert len(extra) > 0
    assert (extra["units_lag1"].dropna() == 2).any()


def test_preview_step_notes() -> None:
    """
    前と後の様子が, 表を整える手順の文をその手順の分だけ返すことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 つ目は集計, 2 つ目は 0 埋め, 3 つ目は文なし
    receipts, _ = make_receipts(30)
    data = table_data(receipts)
    recipe = receipt_recipe()
    first = preview(data, recipe, 1)
    second = preview(data, recipe, 2)
    third = preview(data, recipe, 3)

    assert first["after"]["rows"] < first["before"]["rows"]
    assert len(first["step_notes"]) == 1
    assert "まとめました" in first["step_notes"][0]
    assert len(second["step_notes"]) == 1
    assert "p1 に" in second["step_notes"][0]
    assert second["after"]["rows"] == 60
    assert third["step_notes"] == []

    # 手順をかける前 (0) は今までどおり, 役割の列を確かめた表
    with pytest.raises(ValueError, match="時刻のある行"):
        preview(data, recipe, 0)


def test_findings_point_to_steps() -> None:
    """
    需要の記録の要約の気付きが, 表を整える手順を案内することを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 同じ日の行と, 記録の無い日
    receipts, _ = make_receipts(30)
    receipts["day"] = receipts["time"].dt.normalize()
    summary = describe_demand(
        table_data(receipts), "product_id", "day", "units"
    )
    messages = {item["code"]: item["message"] for item in summary["findings"]}

    assert "「行の集計」" in messages["duplicate_days"]
    assert "「記録の無い日の 0 埋め」" in messages["date_gaps"]


def test_shape_needs_table() -> None:
    """
    表と時系列でない種類では, 表を整える手順がエラーになることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 画像の種類の Data
    frame = pd.DataFrame({"path": ["a.png"], "label": ["x"]})
    data = Data(kind="image", frame=frame, source={})
    recipe = {
        "format_version": 1, "task": "classification", "target": "label",
        "steps": [{"op": "aggregate_rows", "by": ["label"],
                   "columns": ["path"], "how": "count"}],
    }
    with pytest.raises(ValueError, match="表と時系列のデータだけ"):
        prepare(data, recipe, read_items=False)


def test_shape_without_target_in_inference(tmp_path: Path) -> None:
    """
    推論で目的変数の列が無い表を渡すと, その列は集計も 0 埋めもせずに
    整え, 整える手順の無いレシピでは表をそのまま返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 店と日ごとに売上を足して当てる回帰 (気温は日ごとの特徴)
    rows = []
    for day in range(40):
        for store in ("s0", "s1"):
            for _ in range(1 + day % 2):
                rows.append({
                    "store": store, "day": f"2024-01-{day % 28 + 1:02d}",
                    "temp": float(day % 7), "sales": float(day % 5),
                })
    frame = pd.DataFrame(rows).drop_duplicates(
        ["store", "day"], keep="first"
    )
    frame = pd.concat([frame, frame.iloc[:5]], ignore_index=True)
    recipe = {
        "format_version": 1, "task": "regression", "target": "sales",
        "steps": [
            {"op": "aggregate_rows", "by": ["store", "day"],
             "columns": ["sales"]},
            {"op": "drop_columns", "columns": ["day"]},
            {"op": "one_hot", "columns": ["store"]},
        ],
        "split": {"method": "random", "valid": 0.2, "test": 0.2},
    }
    export_dataset(table_data(frame), recipe, tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    new = frame.drop(columns=["sales"]).iloc[:6]
    shaped = dataset.shape(new)
    applied = dataset.transform(new)

    assert "sales" not in shaped.columns
    assert len(shaped) == len(new.drop_duplicates(["store", "day"]))
    assert len(applied) == len(shaped)

    # 整える手順の無いレシピは, 入力の表をそのまま返す
    plain = {**recipe, "steps": recipe["steps"][1:]}
    export_dataset(table_data(frame), plain, tmp_path / "plain")
    other = load_dataset(tmp_path / "plain")
    assert other.shape(new) is new
