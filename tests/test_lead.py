import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    export_dataset, load_data, load_dataset, load_recipe, model_inputs,
    prepare, preview
)
from ml_eda.pipeline import NO_LEAD_TASK_NAMES, NO_LEAD_TASKS, check_lead_steps
from ml_eda.recipe import apply_condition, apply_lead


def weather(tmp_path: Path, days: int = 40) -> object:
    """
    2 つの地点の日ごとの降水量の表を読み込む関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    days: int = 40
        地点ごとの日数

    Returns
    ----------
    data: object
        読み込んだデータ (降水量は地点 a が日の番号, b が日の番号 + 100)
    """
    # 地点ごとに日の番号で分かる値
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    frame = pd.concat([
        pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "place": place,
                      "rain": np.arange(days, dtype=float) + base,
                      "temp": np.linspace(0, 10, days)})
        for place, base in (("a", 0.0), ("b", 100.0))
    ]).sort_values(["date", "place"])
    path = tmp_path / "weather.csv"
    frame.to_csv(path, index=False)
    data = load_data(path)

    return data


def test_lead_point_rows() -> None:
    """
    行でずらす lead が, 系列ごとに horizon 行先の値で目的の列を置き換え,
    先の値が無い行を削除することを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 系列 s ごとに 2 行先
    frame = pd.DataFrame({"s": ["a", "b"] * 4,
                          "y": [0.0, 10.0, 1.0, 11.0, 2.0, 12.0, 3.0, 13.0]})
    result = apply_lead(
        frame, {"column": "y", "horizon": 2, "by": ["s"]}, {}
    )
    assert result["y"].tolist() == [2.0, 12.0, 3.0, 13.0]
    assert result.index.tolist() == [0, 1, 2, 3]

    # range は 1 から horizon 期先の列を足し, 目的の列は今の値のまま
    result = apply_lead(
        frame, {"column": "y", "horizon": 2, "mode": "range", "by": "s"}, {}
    )
    assert result["y"].tolist() == [0.0, 10.0, 1.0, 11.0]
    assert result["y_lead1"].tolist() == [1.0, 11.0, 2.0, 12.0]
    assert result["y_lead2"].tolist() == [2.0, 12.0, 3.0, 13.0]

    # 引数のエラー
    for params, words in (({"horizon": 0}, "1 以上の整数"),
                          ({"horizon": True}, "1 以上の整数"),
                          ({"horizon": 1, "mode": "all"}, "point か range"),
                          ({"horizon": 1, "by": ["x"]}, "系列を分ける列"),
                          ({"horizon": 9}, "分かる行がありません")):
        with pytest.raises(ValueError, match=words):
            apply_lead(frame, {"column": "y", **params}, {})


def test_lead_time() -> None:
    """
    時刻でずらす lead が, horizon × freq 後の時刻の値を読み, その時刻の
    行が無ければ削除することを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 月 3 日が抜けた記録
    frame = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-02", "2024-01-04", "2024-01-05"],
        "y": [1.0, 2.0, 4.0, 5.0],
    })
    result = apply_lead(
        frame, {"column": "y", "horizon": 2, "time": "date"}, {}
    )
    assert result["date"].tolist() == ["2024-01-02"]
    assert result["y"].tolist() == [4.0]


def test_condition() -> None:
    """
    condition が比べた結果の 2 つの値の列を作り, 欠損を残すことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 以上なら yes, 欠損は欠損のまま
    frame = pd.DataFrame({"rain": [0.0, 1.0, np.nan, 3.5]})
    result = apply_condition(
        frame, {"column": "rain", "compare": ">=", "value": 1,
                "name": "umbrella", "positive": "yes", "negative": "no"}, {}
    )
    assert result["umbrella"].tolist()[:2] == ["no", "yes"]
    assert pd.isna(result["umbrella"].iloc[2])
    assert result["rain"].iloc[3] == 3.5

    # name を省くと書き換え (既定は 1 と 0), isna は欠損も比べる
    result = apply_condition(frame, {"column": "rain", "compare": "isna"}, {})
    assert result["rain"].tolist() == [0, 0, 1, 0]
    with pytest.raises(ValueError, match="対応していない比較"):
        apply_condition(frame, {"column": "rain", "compare": "~"}, {})


def test_lead_and_condition_dataset(tmp_path: Path) -> None:
    """
    lead と condition で「その日までの値から 3 日後に傘が要るか」の
    データセットを書き出し, 推論のときは正解をずらさないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 今日までの降水量 (lag) から 3 日後の降水量が 120 以上か
    data = weather(tmp_path)
    recipe = {
        "target": "rain", "task": "classification",
        "steps": [
            {"op": "lag", "columns": ["rain"], "lags": [1], "by": ["place"]},
            {"op": "lead", "horizon": 3, "by": ["place"]},
            {"op": "condition", "column": "rain", "compare": ">=",
             "value": 120, "positive": "yes", "negative": "no"},
            {"op": "drop_columns", "columns": ["date", "place"]},
            {"op": "drop_missing"},
        ],
        "split": {"method": "none"},
    }
    prepared = prepare(data, recipe)
    train = prepared.frames["train"]
    assert prepared.classes == ["no", "yes"]
    assert "rain" not in prepared.features
    assert "rain_lag1" in prepared.features
    # 各地点の最後の 3 日と, 過去の無い最初の日が落ちる
    assert len(train) == 2 * (40 - 3 - 1)
    # 地点 b の日 k の正解は日 k + 3 の値 (100 + k + 3) が 120 以上か
    yes = train["rain"] == prepared.classes.index("yes")
    assert ((train["rain_lag1"] + 4 >= 120) == yes).all()

    # 推論のときは行を落とさず, 目的の列が無くてもかけられる
    export_dataset(data, recipe, tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    frame = data.frame.drop(columns=["rain"]).assign(rain=np.nan)
    out = dataset.transform(data.frame)
    assert len(out) == len(data.frame)
    assert out.attrs["dropped"] == {0: "drop_missing", 1: "drop_missing"}
    assert len(dataset.transform(frame)) == len(frame)

    # 前と後の様子
    view = preview(data, recipe, 2)
    assert view["before"]["rows"] - view["after"]["rows"] == 6


def test_lead_time_split_boundary(tmp_path: Path) -> None:
    """
    時刻の順の分割で, 正解の時刻が後の分割に届く行を削除して注意に書く
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 80 行 (40 日) の 2 割が検証用. 3 日先なので境目の前の 3 日が落ちる
    data = weather(tmp_path)
    recipe = {
        "target": "rain", "task": "forecasting",
        "steps": [{"op": "lead", "horizon": 3, "by": ["place"],
                   "time": "date"}],
        "split": {"method": "time", "valid": 0.2},
    }
    prepared = prepare(data, recipe)
    train, valid = prepared.frames["train"], prepared.frames["valid"]
    assert pd.to_datetime(train["date"]).max() + pd.Timedelta(days=3) < (
        pd.to_datetime(valid["date"]).min()
    )
    assert any("後の分割に届く 6 行" in note for note in prepared.notes)


def test_lead_errors(tmp_path: Path) -> None:
    """
    lead と condition の置き方のエラーと, range の書き出しのエラーを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 値を学ぶ手順の後, 2 つ, 後に目的の列を読む lag, 決まったタスク
    data = weather(tmp_path)
    lead = {"op": "lead", "horizon": 1, "by": ["place"]}
    cases = [
        ([{"op": "standardize", "columns": ["temp"]}, lead], "classification",
         "値を学ぶ最初の手順より前"),
        ([lead, lead], "regression", "1 つだけ"),
        ([lead, {"op": "lag", "columns": "auto"}], "regression",
         "手順 1 の「目的変数を先へずらす」より前"),
        ([lead, {"op": "condition", "column": "rain", "compare": ">",
                 "value": 1, "name": "wet"}], "regression", "別の列 wet"),
        ([{"op": "condition", "column": "temp", "compare": ">", "value": 1,
           "name": "rain"}], "regression", "column も目的変数"),
    ]
    for steps, task, words in cases:
        recipe = {"target": "rain", "task": task, "steps": steps,
                  "split": {"method": "none"}}
        with pytest.raises(ValueError, match=words):
            prepare(data, recipe)

    # 正解の作り方が決まったタスクでは, 画面のタスクの名前で断る
    assert set(NO_LEAD_TASK_NAMES) == set(NO_LEAD_TASKS)
    for task, name in NO_LEAD_TASK_NAMES.items():
        words = re.escape(f"「{name}」のタスクでは「目的変数を先へ")
        with pytest.raises(ValueError, match=words):
            check_lead_steps([lead], "rain", task)

    # 目的変数が無い
    with pytest.raises(ValueError, match="目的変数が必要"):
        prepare(data, {"steps": [lead], "split": {"method": "none"}})

    # range は 1 から horizon 期先の列を正解の並びにし, 今の値の列を落とす.
    # 正解の列は標準化の auto でも選ばない (元の単位のまま)
    recipe = {"target": "rain", "task": "regression",
              "steps": [{**lead, "horizon": 3, "mode": "range"},
                        {"op": "drop_columns", "columns": ["date", "place"]},
                        {"op": "standardize", "columns": "auto"}],
              "split": {"method": "none"}}
    prepared = prepare(data, recipe)
    names = ["rain_lead1", "rain_lead2", "rain_lead3"]
    assert prepared.targets == names and prepared.target == "rain_lead1"
    assert set(names) <= set(prepared.frames["train"].columns)
    assert "rain" not in prepared.frames["train"].columns
    assert not set(names) & set(prepared.features)
    info = export_dataset(data, recipe, tmp_path / "ds")
    assert info["targets"] == names and info["target"] == "rain_lead1"
    dataset = load_dataset(tmp_path / "ds")
    x, y = dataset.arrays("train")
    assert y.shape == (len(x), 3) and y.dtype == np.float32
    train = dataset.frames["train"]
    assert np.allclose(y[:, 2], train["rain_lead3"])
    state = prepared.recipe["steps"][2]["state"]
    assert not set(names) & set(state["columns"])
    assert np.allclose(train["rain_lead2"] - train["rain_lead1"], 1.0)
    assert model_inputs(tmp_path / "ds")["outputs"] == 3

    # 分類ではエラー
    with pytest.raises(ValueError, match="回帰と時系列の予測だけ"):
        prepare(data, {**recipe, "task": "classification"})


def test_targets(tmp_path: Path) -> None:
    """
    レシピの targets で複数の正解の列を書き出し, 決まりに合わないレシピを
    止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 雨と気温をまとめて予測 (どちらも学習に使う列から除く. lag の auto
    # は両方の過去の値を作る)
    data = weather(tmp_path)
    recipe = {
        "targets": ["rain", "temp"], "task": "forecasting",
        "steps": [{"op": "lag", "columns": "auto", "lags": [1],
                   "by": ["place"]},
                  {"op": "drop_columns", "columns": ["date", "place"]},
                  {"op": "drop_missing"},
                  {"op": "standardize", "columns": "auto"}],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }
    prepared = prepare(data, recipe)
    assert prepared.target == "rain" and prepared.targets == ["rain", "temp"]
    assert sorted(prepared.features) == ["rain_lag1", "temp_lag1"]
    # 正解の列は標準化しない (auto で選ばない)
    train = prepared.frames["train"]
    assert train["temp"].max() > 5
    export_dataset(data, recipe, tmp_path / "ds")
    x, y = load_dataset(tmp_path / "ds").arrays("valid")
    assert y.shape == (len(x), 2)

    # 決まりに合わないレシピ
    cases = [
        ({"targets": []}, "1 つ以上"),
        ({"targets": "rain"}, "1 つ以上"),
        ({"targets": ["rain", "rain"]}, "1 つ以上"),
        ({"target": "temp"}, "最初の列"),
        ({"task": "classification"}, "回帰と時系列の予測だけ"),
        ({"split": {"method": "none", "unlabeled": "keep"}}, "keep"),
        ({"steps": [{"op": "lead", "horizon": 1, "mode": "range"}]},
         "一緒に書けません"),
    ]
    for change, words in cases:
        with pytest.raises(ValueError, match=words):
            load_recipe({**recipe, **change})
    with pytest.raises(ValueError, match="正解の列がありません"):
        prepare(data, {**recipe, "targets": ["rain", "wind"]})


@pytest.mark.parametrize("ahead", [False, True])
def test_single_targets(tmp_path: Path, ahead: bool) -> None:
    """
    1 列だけの targets が, その列を target に書いたときと同じデータセットに
    なることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    ahead: bool
        正解を先の値にずらすか

    Returns
    ----------
    None
    """
    data = weather(tmp_path)
    recipe = {
        "task": "forecasting",
        "steps": [{"op": "lag", "columns": "auto", "lags": [1],
                   "by": ["place"]},
                  *([{"op": "lead", "horizon": 2, "by": ["place"]}]
                    if ahead else []),
                  {"op": "drop_columns", "columns": ["date", "place"]},
                  {"op": "drop_missing"},
                  {"op": "standardize", "columns": "auto"}],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }
    single = export_dataset(data, {**recipe, "target": "rain"},
                            tmp_path / "single")
    listed = export_dataset(data, {**recipe, "targets": ["rain"]},
                            tmp_path / "listed")

    # 説明の違いは名前と時刻だけで, targets は書かない
    for info in (single, listed):
        assert info["target"] == "rain" and "targets" not in info
        del info["name"], info["created_at"]
    assert listed == single

    # 値も同じ. 1 件の正解は, 軸の無い値 1 つ
    first, second = (load_dataset(tmp_path / name)
                     for name in ("single", "listed"))
    assert first.targets == second.targets == ["rain"]
    assert {**first.recipe, "targets": ["rain"]} == second.recipe
    for one, other in zip(first.arrays("train"), second.arrays("train")):
        assert np.array_equal(one, other)
    assert second.arrays("train")[1].ndim == 1


def test_lead_targets(tmp_path: Path) -> None:
    """
    正解の列が複数のとき, lead (point) が全ての正解の列を先の値にずらし,
    lead の後に正解の列を読む lag を止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 地点ごとに 2 日先 (雨は日の番号, 気温は 0 から 10 の等間隔)
    data = weather(tmp_path)
    recipe = {
        "targets": ["rain", "temp"], "task": "forecasting",
        "steps": [{"op": "lag", "columns": ["rain", "temp"], "lags": [1],
                   "by": ["place"]},
                  {"op": "lead", "horizon": 2, "by": ["place"]},
                  {"op": "drop_missing"}],
        "split": {"method": "none"},
    }
    train = prepare(data, recipe).frames["train"]
    # 今の値は 1 日前の値 + 1 日分. 2 日先は 1 日前から 3 日分先
    assert np.allclose(train["rain"], train["rain_lag1"] + 3)
    step = 10 / 39
    assert np.allclose(train["temp"], train["temp_lag1"] + 3 * step)

    # lead の後に正解の列 (2 つ目も) を読む lag はエラー
    late = {**recipe, "steps": [
        recipe["steps"][1], {"op": "lag", "columns": ["temp"], "lags": [1]}
    ]}
    with pytest.raises(ValueError, match="「目的変数を先へずらす」"):
        prepare(data, late)
