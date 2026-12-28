from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    export_dataset, load_data, load_dataset, prepare, preview
)
from ml_eda.neighbors import apply_neighbor_rows


def drives(runs: int = 10, rows: int = 20) -> pd.DataFrame:
    """
    台車を何回も走らせて, 続けて 1 つの表に残した記録を作る関数

    Parameters
    ----------
    runs: int = 10
        走らせた回数
    rows: int = 20
        1 回の行の数

    Returns
    ----------
    frame: pd.DataFrame
        run (回の番号), clock (回ごとに 0 に戻る秒), place (回の番号 × 100 と
        行の番号の和なので, 値からどの行かが分かる), force
    """
    frame = pd.DataFrame({
        "run": np.repeat(np.arange(runs), rows),
        "clock": np.tile(np.arange(rows) * 0.1, runs),
        "place": np.repeat(np.arange(runs) * 100.0, rows)
        + np.tile(np.arange(rows), runs),
    })
    frame["force"] = frame["place"] * 2

    return frame


@pytest.mark.parametrize("how", [{"by": ["run"]}, {"by": "run"},
                                 {"time": "clock"},
                                 {"by": ["run"], "time": "clock"}])
def test_neighbors_stay_in_one_run(how: dict) -> None:
    """
    次の行と前の行の値が, 同じ回の中だけで並ぶことを確かめる関数

    Parameters
    ----------
    how: dict
        回の分け方

    Returns
    ----------
    None
    """
    frame = drives(3, 4)
    result = apply_neighbor_rows(
        frame, {"columns": ["place", "force"], "offsets": [1, 2, -1], **how},
        {}
    )

    # 回の終わりの行と, 次の回の始めの行を組にしない
    nan = np.nan
    np.testing.assert_array_equal(result["place_next1"], [
        1, 2, 3, nan, 101, 102, 103, nan, 201, 202, 203, nan
    ])
    np.testing.assert_array_equal(result["place_next2"], [
        2, 3, nan, nan, 102, 103, nan, nan, 202, 203, nan, nan
    ])
    np.testing.assert_array_equal(result["force_prev1"], [
        nan, 0, 2, 4, nan, 200, 202, 204, nan, 400, 402, 404
    ])

    # 元の列は変えない
    pd.testing.assert_frame_equal(result[list(frame.columns)], frame)


def test_neighbors_without_runs() -> None:
    """
    回の分け方を書かなければ, 表の全体を 1 回とみなすことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    result = apply_neighbor_rows(drives(2, 2), {"columns": ["place"]}, {})

    np.testing.assert_array_equal(result["place_next1"], [1, 100, 101, np.nan])


def test_neighbors_split_at_gaps() -> None:
    """
    時刻が戻った所, 進んでいない所, 長く空いた所, 読めない所で回を分けること
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 間隔の小さなずれでは分けない. 1 行抜けた所 (2 倍空く) では分ける
    clock = [0.0, 0.1, 0.21, 0.3, 0.5, 0.6, 0.6, 0.7, 0.0, 0.1, np.nan, 0.3]
    frame = pd.DataFrame({"clock": clock, "x": np.arange(12.0)})
    how = {"columns": ["x"], "time": "clock", "run": "drive"}
    result = apply_neighbor_rows(frame, how, {})
    assert result["drive"].tolist() == [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 5]

    # 日時の列も同じ. 日をまたいでも, 続いていれば分けない
    times = pd.to_datetime([
        "2024-01-01 23:59:58", "2024-01-01 23:59:59", "2024-01-02 00:00:00",
        "2024-01-02 09:00:00", "2024-01-02 09:00:01"
    ])
    for values in (times, times.tz_localize("Asia/Tokyo")):
        frame = pd.DataFrame({"clock": values, "x": np.arange(5.0)})
        result = apply_neighbor_rows(frame, how, {})
        assert result["drive"].tolist() == [0, 0, 0, 1, 1]


@pytest.mark.parametrize("params,words", [
    ({"offsets": [0]}, "0 でない整数"), ({"offsets": []}, "0 でない整数"),
    ({"offsets": [True]}, "0 でない整数"), ({"offsets": [1.5]}, "整数を並べ"),
    ({"offsets": [1001]}, "1000 行より遠い"), ({"by": ["day"]}, "day"),
    ({"time": "when"}, "列がありません: when"),
    ({"run": "force"}, "同じ名前の列があります: force"),
    ({"time": "label"}, "数か日時の列"),
])
def test_neighbor_faults(params: dict, words: str) -> None:
    """
    読めない書き方を断ることを確かめる関数

    Parameters
    ----------
    params: dict
        足す引数
    words: str
        エラーの文に入る語

    Returns
    ----------
    None
    """
    frame = drives(2, 3).assign(label="left")
    with pytest.raises(ValueError, match=words):
        apply_neighbor_rows(frame, {"columns": ["place"], **params}, {})

    # 作る列がもうある表
    made = frame.assign(place_next1=0.0)
    with pytest.raises(ValueError, match="place_next1"):
        apply_neighbor_rows(made, {"columns": ["place"]}, {})


def write_table(folder: Path, frame: pd.DataFrame) -> object:
    """
    表をファイルに書いて読み込む関数

    Parameters
    ----------
    folder: Path
        書く場所
    frame: pd.DataFrame
        表

    Returns
    ----------
    data: object
        読み込んだデータ
    """
    path = folder / "drives.csv"
    frame.to_csv(path, index=False)
    data = load_data(path)

    return data


def next_rows(split: dict, **how: object) -> dict:
    """
    次の行の値を並べ, 次の行の無い行を除くレシピを作る関数

    Parameters
    ----------
    split: dict
        分割
    **how: object
        手順に足す引数

    Returns
    ----------
    recipe: dict
        レシピ
    """
    recipe = {
        "format_version": 1, "task": "none",
        "steps": [
            {"op": "neighbor_rows", "columns": ["place"], "offsets": [1],
             **how},
            {"op": "drop_missing", "columns": ["place_next1"]},
        ],
        "split": {"valid": 0.2, "test": 0.2, "seed": 0, **split},
    }

    return recipe


@pytest.mark.parametrize("how,column", [
    ({"by": ["run"]}, "run"), ({"time": "clock", "run": "drive"}, "drive")
])
def test_runs_stay_in_one_split(
    tmp_path: Path, how: dict, column: str
) -> None:
    """
    先に次の行の値を並べてから分割し, 同じ回の行を同じ分割に入れて書き出すこ
    とを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    how: dict
        回の分け方
    column: str
        分割に使う列

    Returns
    ----------
    None
    """
    data = write_table(tmp_path, drives())
    recipe = next_rows({"method": "group", "column": column}, **how)
    export_dataset(data, recipe, tmp_path / "out")
    frames = load_dataset(tmp_path / "out").frames

    # どの分割でも, 次の行の値は 1 つ先. 回の終わりの行だけが無くなる
    assert sum(len(frame) for frame in frames.values()) == 10 * 19
    for frame in frames.values():
        assert (frame["place_next1"] == frame["place"] + 1).all()
    runs = {name: set(frame["place"] // 100)
            for name, frame in frames.items()}
    assert {name: len(found) for name, found in runs.items()} == {
        "train": 6, "valid": 2, "test": 2
    }
    assert len(set.union(*runs.values())) == 10


def test_preview_before_runs(tmp_path: Path) -> None:
    """
    分割に使う回の番号を作る前の様子も, 見られることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    data = write_table(tmp_path, drives())
    recipe = next_rows({"method": "group", "column": "drive"}, time="clock",
                       run="drive")
    for upto in (1, 2):
        preview(data, recipe, upto)

    # 分割の前に落とした場合は, 直す手順を伝える
    recipe["steps"].append({"op": "drop_columns", "columns": ["drive"]})
    with pytest.raises(ValueError, match="列の削除"):
        prepare(data, recipe)


def test_neighbors_are_kept_from_leaking(tmp_path: Path) -> None:
    """
    目的変数のある表では先の行を断り, 値を学ぶ手順の後にも置けないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    data = write_table(tmp_path, drives())
    recipe = next_rows({"method": "random"}, by=["run"])
    answer = {**recipe, "task": "regression", "target": "force"}
    with pytest.raises(ValueError, match="先の行の値を使えません"):
        prepare(data, answer)

    # 前の行の値は使える
    answer["steps"] = [{"op": "neighbor_rows", "columns": ["place"],
                        "offsets": [-1], "by": ["run"]},
                       {"op": "drop_missing"}]
    export_dataset(data, answer, tmp_path / "out")
    past = load_dataset(tmp_path / "out").frames["train"]
    assert (past["place_prev1"] == past["place"] - 1).all()

    # 平均と標準偏差を学んだ後では, 隣の行が別の分割にある
    recipe["steps"].insert(0, {"op": "standardize", "columns": ["force"]})
    with pytest.raises(ValueError, match="値を学ぶ最初の手順より前"):
        prepare(data, recipe)
