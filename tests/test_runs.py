"""
同じ計算や同じ回の件をまとめて分けるときに, 勧める列のテスト

ロボットの記録のように 1 件が 1 つの時刻のデータで, 報酬や終わりの印を勧めないことと,
回の番号や条件の値は今までどおり選べることを確かめる
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

from ml_eda import Data, export_dataset, load_data, load_dataset, profile
from ml_eda.runs import edge_of, is_moment, is_run

# 回の数と, 1 回の件数
RUNS = 6
LENGTH = 10
COUNT = RUNS * LENGTH


def end_marks() -> np.ndarray:
    """
    回の終わりの行だけを 1 にした印を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    marks: np.ndarray
        件ごとの印
    """
    marks = np.zeros(COUNT, bool)
    marks[LENGTH - 1::LENGTH] = True

    return marks


def load_records(root: Path, **columns: np.ndarray) -> Data:
    """
    観測と動作の記録を .npz に書いて読む関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    **columns: np.ndarray
        件ごとの値

    Returns
    ----------
    data: Data
        読み込んだデータ
    """
    rng = np.random.default_rng(0)
    path = root / "records.npz"
    np.savez(
        path, observations=rng.normal(size=(COUNT, 4)),
        actions=rng.normal(size=(COUNT, 2)), **columns
    )
    data = load_data(path, loader="array_file")

    return data


@pytest.mark.parametrize("columns, names", [
    ({"rewards": np.arange(COUNT) * 0.1, "terminals": end_marks(),
      "timeouts": np.zeros(COUNT, bool)}, ["episode"]),
    ({"rewards": np.arange(COUNT) % 4, "dones": end_marks() * 1.0},
     ["episode"]),
    ({"rewards": np.arange(COUNT) % 4, "dones": np.ones(COUNT)}, []),
    ({"timestep": np.arange(COUNT) % LENGTH, "action": np.arange(COUNT) % 5},
     []),
    ({"terminals": end_marks(), "speed": np.arange(COUNT) % 3 * 0.5,
      "episode": np.arange(COUNT) // LENGTH}, ["episode", "speed"]),
    ({"heated": np.arange(COUNT) % 2, "run": np.arange(COUNT) // 30},
     ["run"]),
])
def test_marks_are_not_offered_as_groups(
    tmp_path: Path, columns: dict[str, np.ndarray], names: list[str]
) -> None:
    """
    報酬, 終わりの印, 時刻の番号, 動作と, 2 種類だけの条件を勧めず, 回の番号 (無ければ,
    終わりの印から数えたもの) を先頭にするか. 問いの文にも同じ列だけが並ぶか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    columns: dict[str, np.ndarray]
        件ごとの値
    names: list[str]
        勧める列

    Returns
    ----------
    None
    """
    found = profile(load_records(tmp_path, **columns))
    assert found["items"]["groups"] == names
    message, = (item["message"] for item in found["findings"]
                if item["code"] == "grouped_items")
    assert ("選べる列" in message) == bool(names)
    assert f"選べる列: {'、'.join(names)})" in message or not names


@pytest.mark.parametrize("name, run, moment", [
    ("episode_index", True, False), ("trajId", True, False),
    ("run", True, False), ("demo_no", True, False),
    ("episode_length", False, False), ("next_state", False, True),
    ("isTerminal", False, True), ("time_step", False, True),
    ("discrete_actions", False, True), ("step_size", False, False),
    ("流速", False, False), ("speed", False, False),
    ("回", True, False), ("回数目", True, False), ("試行", True, False),
    ("試行番号", True, False), ("試行_No.", True, False),
    ("エピソードID", True, False), ("計算番号", True, False),
    ("実験番号", True, False), ("シーン", True, False),
    ("回転数", False, False), ("回数", False, False),
    ("計算時間", False, False), ("実験条件", False, False),
    ("報酬", False, True), ("終了フラグ", False, True),
    ("終わりの印", False, True), ("打ち切り", False, True),
    ("行動 1", False, True), ("動作", False, True),
    ("次の状態", False, True), ("時刻 (s)", False, True),
    ("時間［秒］", False, True), ("ステップ", False, True),
    ("フレーム番号", False, True), ("時間ステップ", False, True),
    ("反応時間", False, False), ("加熱時間", False, False),
    ("終了_温度", False, False), ("動作モード", False, False),
    ("ステップ幅", False, False), ("次元", False, False),
    ("t", False, True), ("t_index", False, True), ("T", False, False),
    ("T (K)", False, False), ("流速_t", False, False),
    ("is_first", False, True), ("episode_starts", False, True),
    ("start", False, True), ("is_last", False, True),
    ("始まり", False, True), ("開始フラグ", False, True),
    ("last_action", False, True), ("first_layer", False, False),
    ("start_speed", False, False), ("開始_温度", False, False),
])
def test_names_of_runs_and_moments(
    name: str, run: bool, moment: bool
) -> None:
    """
    回の番号の名前と, 1 つの時刻の値の名前を, 日本語でも見分けるか. 長さや条件の名前
    と, 温度のことが多い大文字の T は, どちらにもしないか

    Parameters
    ----------
    name: str
        列の名前
    run: bool
        回の番号か
    moment: bool
        1 つの時刻の値か

    Returns
    ----------
    None
    """
    assert (is_run(name), is_moment(name)) == (run, moment)


@pytest.mark.parametrize("name, edge", [
    ("is_first", "start"), ("isFirst", "start"), ("first", "start"),
    ("episode_start", "start"), ("episode_starts", "start"),
    ("始まりの印", "start"), ("開始", "start"),
    ("is_last", "end"), ("episode_end", "end"), ("is_terminal", "end"),
    ("dones_float", "end"), ("終了フラグ", "end"),
    ("last_action", None), ("first_layer", None), ("start_speed", None),
    ("開始_温度", None), ("終了_温度", None), ("next_done", None),
    ("not_done", None), ("episode", None), ("flag", None),
])
def test_names_of_edges(name: str, edge: Optional[str]) -> None:
    """
    回の始まりと終わりの行に立つ印の名前を見分けるか. 条件や動作の値の名前と, 次の時刻
    の印と, 反対の意味の印は, どちらにもしないか

    Parameters
    ----------
    name: str
        列の名前
    edge: Optional[str]
        始まりか終わりか

    Returns
    ----------
    None
    """
    assert edge_of(name) == edge


@pytest.mark.parametrize("column", ["terminals", "speed"])
def test_written_split_column_still_works(
    tmp_path: Path, column: str
) -> None:
    """
    勧めなくなった列でも, 前に保存したレシピや自分で選んだレシピでは, その列で分けて書
    き出せるか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    column: str
        分ける列

    Returns
    ----------
    None
    """
    data = load_records(
        tmp_path, terminals=end_marks(), speed=np.arange(COUNT) % 3
    )
    split = {"method": "group", "column": column, "valid": 0.2, "test": 0.2,
             "seed": 0}
    export_dataset(data, {
        "format_version": 1, "task": "none", "steps": [], "item_steps": [],
        "split": split
    }, tmp_path / "out")
    frames = load_dataset(tmp_path / "out").frames.values()
    kinds = [set(frame[column]) for frame in frames]
    assert len(kinds) > 1
    assert sum(map(len, kinds)) == len(set.union(*kinds))
