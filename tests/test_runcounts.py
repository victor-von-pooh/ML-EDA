"""
回の番号が無い記録で, 始まりと終わりの印と次の状態から何回目かを数えるテスト

本当の番号を伏せた記録で, 数えた番号が本当と同じになることと, 行の順が時刻の順でない
記録では数えないことを確かめる
"""
from pathlib import Path
from typing import Callable, NamedTuple, Optional

import numpy as np
import pytest

from ml_eda import Data, export_dataset, load_data, load_dataset, profile

# 回の数と, 1 回の行の数の幅
RUNS = 8
LENGTHS = (5, 12)


class World(NamedTuple):
    # 配列の名前から値と, 行ごとの本当の番号
    arrays: dict[str, np.ndarray]
    truth: np.ndarray


def make_world() -> World:
    """
    少しずつ動く状態の記録を, 時刻の順に何回分も並べて作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    world: World
        observations, actions, next_observations, terminals と, 本当の番号
    """
    rng = np.random.default_rng(0)
    states, followings, ends, truth = [], [], [], []
    for run in range(RUNS):
        count = int(rng.integers(*LENGTHS))
        path = np.cumsum(rng.normal(size=(count + 1, 3)), axis=0)
        states.append(path[:-1])
        followings.append(path[1:])
        ends.append(np.arange(count) == count - 1)
        truth.append(np.full(count, run))
    numbers = np.concatenate(truth)
    world = World({
        "observations": np.concatenate(states).astype("float32"),
        "actions": rng.normal(size=(len(numbers), 2)).astype("float32"),
        "next_observations": np.concatenate(followings).astype("float32"),
        "terminals": np.concatenate(ends),
    }, numbers)

    return world


def load_records(
    root: Path, arrays: dict[str, np.ndarray], apart: bool = False
) -> Data:
    """
    記録を書いて読む関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    arrays: dict[str, np.ndarray]
        配列の名前から値
    apart: bool = False
        配列ごとの .npy に分けるか (False なら 1 つの .npz)

    Returns
    ----------
    data: Data
        読み込んだデータ
    """
    root.mkdir(parents=True, exist_ok=True)
    if apart:
        for name, values in arrays.items():
            np.save(root / f"{name}.npy", values)
        data = load_data(root, loader="array_folder")
        return data
    np.savez(root / "log.npz", **arrays)
    data = load_data(root / "log.npz", loader="array_file")

    return data


def without(arrays: dict[str, np.ndarray], *names: str) -> dict:
    """
    いくつかの配列を除く関数

    Parameters
    ----------
    arrays: dict[str, np.ndarray]
        配列の名前から値
    *names: str
        除く名前

    Returns
    ----------
    left: dict
        残り
    """
    left = {name: values for name, values in arrays.items()
            if name not in names}

    return left


def half_marked(marks: np.ndarray) -> np.ndarray:
    """
    終わりの印を 1 つおきに消す関数 (時間切れで打ち切った回には印が無いデータの形)

    Parameters
    ----------
    marks: np.ndarray
        終わりの印

    Returns
    ----------
    cut: np.ndarray
        半分だけ残した印
    """
    cut = marks.copy()
    cut[np.flatnonzero(marks)[::2]] = False

    return cut


def lasting(marks: np.ndarray) -> np.ndarray:
    """
    終わりの前の行から続けて立つ印にする関数

    Parameters
    ----------
    marks: np.ndarray
        終わりの行だけに立つ印

    Returns
    ----------
    held: np.ndarray
        終わりとその前の行に立つ印
    """
    held = marks | np.append(marks[1:], False)

    return held


def first_marks(marks: np.ndarray) -> np.ndarray:
    """
    終わりの印から, 次の回の始まりの行に立つ印を作る関数

    Parameters
    ----------
    marks: np.ndarray
        終わりの行だけに立つ印

    Returns
    ----------
    starts: np.ndarray
        始まりの行だけに立つ印 (先頭の行にも立つ)
    """
    starts = np.append(True, marks[:-1])

    return starts


@pytest.mark.parametrize("change, origin", [
    (lambda held: held, "終わりの印 terminals が立った行の後で区切って"),
    (lambda held: without(held, "next_observations"),
     "終わりの印 terminals が立った行の後で区切って"),
    (lambda held: without(held, "terminals"),
     "next_observations が次の行の observations と違う行の後で区切って"),
    (lambda held: {**held, "terminals": half_marked(held["terminals"])},
     "終わりの印 terminals が立った行の後と、next_observations が"),
    (lambda held: {**without(held, "next_observations", "terminals"),
                   "done": held["terminals"] * 1.0,
                   "timeout": held["terminals"] & False},
     "終わりの印 done が立った行の後で区切って"),
    (lambda held: {**without(held, "next_observations"),
                   "terminals": half_marked(held["terminals"]),
                   "timeouts": held["terminals"]
                   & ~half_marked(held["terminals"])},
     "終わりの印 terminals、timeouts のどれかが立った行の後で区切って"),
    (lambda held: {**without(held, "next_observations"),
                   "terminals": lasting(held["terminals"])},
     "終わりの印 terminals が立った行の後で区切って"),
    (lambda held: {**held, "next_observations":
                   held["next_observations"].astype("float64") + 1e-9},
     "終わりの印 terminals が立った行の後で区切って"),
    (lambda held: {"状態": held["observations"], "行動": held["actions"],
                   "次の状態": held["next_observations"],
                   "報酬": held["terminals"] * 0.5,
                   "終了フラグ": half_marked(held["terminals"])},
     "終わりの印 終了フラグ が立った行の後と、次の状態 が次の行の 状態 と違う行の後で"),
    (lambda held: {**without(held, "next_observations", "terminals"),
                   "is_first": first_marks(held["terminals"]),
                   "is_last": held["terminals"],
                   "is_terminal": half_marked(held["terminals"])},
     "始まりの印 is_first が立った行の前と、終わりの印 is_last、is_terminal のどれかが"
     "立った行の後で区切って"),
    (lambda held: {**without(held, "next_observations", "terminals"),
                   "episode_starts": first_marks(held["terminals"]) * 1.0},
     "始まりの印 episode_starts が立った行の前で区切って"),
    (lambda held: {**without(held, "next_observations", "terminals"),
                   "first": lasting(
                       first_marks(held["terminals"])[::-1])[::-1]},
     "始まりの印 first が立った行の前で区切って"),
    (lambda held: {**without(held, "next_observations", "terminals"),
                   "is_last": held["terminals"],
                   "last_action": np.arange(len(held["actions"])) % 2,
                   "開始_温度": np.arange(len(held["actions"])) % 3 // 2},
     "終わりの印 is_last が立った行の後で区切って"),
    (lambda held: {**without(held, "next_observations", "terminals"),
                   "開始フラグ": first_marks(held["terminals"]),
                   "終了フラグ": half_marked(held["terminals"])},
     "始まりの印 開始フラグ が立った行の前と、終わりの印 終了フラグ が立った行の後で"),
    (lambda held: {**without(held, "terminals"),
                   "not_done": ~held["terminals"],
                   "start": np.arange(len(held["actions"])) == 0},
     "next_observations が次の行の observations と違う行の後で区切って"),
], ids=["both", "marks", "next", "cut", "numbers", "timeouts", "lasting",
        "types", "japanese", "first-last", "starts", "lasting-start",
        "conditions", "japanese-starts", "opposite"])
@pytest.mark.parametrize("apart", [False, True])
def test_runs_are_counted(
    tmp_path: Path, change: Callable[[dict], dict], origin: str, apart: bool
) -> None:
    """
    数えた番号が本当の番号と同じになり, 数えた元と回数を伝え, まとめて分ける列の先頭
    に入るか. 番号は正解の候補には入れないか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: Callable[[dict], dict]
        記録から, 読ませる配列を作る関数
    origin: str
        気付きの文の始めの, 数えた元
    apart: bool
        配列ごとの .npy に分けるか

    Returns
    ----------
    None
    """
    world = make_world()
    data = load_records(tmp_path, change(world.arrays), apart)
    assert data.frame["episode"].tolist() == world.truth.tolist()
    found = profile(data)
    assert found["items"]["groups"] == ["episode"]
    assert "episode" not in found["items"]["value_columns"]
    message, = (item["message"] for item in found["findings"]
                if item["code"] == "counted_runs")
    assert message.startswith(origin) and f"で区切って、{RUNS} 回分" in message


@pytest.mark.parametrize("change", [
    lambda held: {**held, "terminals": held["terminals"] & False,
                  "next_observations": held["next_observations"][::-1]},
    lambda held: {name: values[::2] for name, values in held.items()},
    lambda held: {name: np.random.default_rng(1).permutation(values)
                  for name, values in held.items()},
    lambda held: without({**held, "terminals": held["terminals"] & False},
                         "next_observations"),
    lambda held: without({**held, "terminals": held["terminals"] | True},
                         "next_observations"),
    lambda held: {name: values[:LENGTHS[0]] for name, values
                  in without(held, "next_observations").items()},
    lambda held: {**without(held, "terminals", "next_observations"),
                  "rewards": held["terminals"] * 1.0},
    lambda held: {**without(held, "terminals", "next_observations"),
                  "last_action": held["terminals"],
                  "開始_温度": first_marks(held["terminals"]),
                  "終了_温度": held["terminals"] * 1.0,
                  "not_done": ~held["terminals"]},
    lambda held: {**without(held, "terminals", "next_observations"),
                  "is_first": held["terminals"] | True},
], ids=["unrelated", "thinned", "mixed", "no-marks", "all-marked", "short",
        "rewards", "conditions", "all-started"])
def test_unclear_records_are_not_counted(
    tmp_path: Path, change: Callable[[dict], dict]
) -> None:
    """
    行の順が時刻の順でないか, 終わりが分からないか, 回が少ない記録では, 番号の列を作ら
    ず, 今までどおり読めるか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: Callable[[dict], dict]
        記録から, 読ませる配列を作る関数

    Returns
    ----------
    None
    """
    data = load_records(tmp_path, change(make_world().arrays))
    assert "episode" not in data.frame and "counted_runs" not in data.source
    codes = {item["code"] for item in profile(data)["findings"]}
    assert "counted_runs" not in codes and "grouped_items" in codes


@pytest.mark.parametrize("apart, counted", [(20, True), (21, False)])
def test_only_mostly_continuous_records_are_counted(
    tmp_path: Path, apart: int, counted: bool
) -> None:
    """
    次の状態が次の行と違う行が 2 割までなら, そこを区切りにして数え, 2 割を超えれば, 混
    ぜた記録とみて数えないか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    apart: int
        100 行のうち, 次の状態が次の行と違う行の数
    counted: bool
        数えるか

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    path = rng.normal(size=(101, 3))
    following = path[1:].copy()
    following[np.arange(apart) * 4 + 3] += 1
    data = load_records(tmp_path, {
        "obs": path[:-1], "action": rng.normal(size=(100, 2)),
        "next_obs": following
    })
    assert ("counted_runs" in data.source) == counted
    assert not counted or data.source["counted_runs"]["count"] == apart + 1


@pytest.mark.parametrize("name", ["episode", "traj_id", "run", "試行番号"])
def test_written_numbers_are_kept(tmp_path: Path, name: str) -> None:
    """
    回の番号がもうある記録では, 数えた列を足さないか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        番号の名前

    Returns
    ----------
    None
    """
    world = make_world()
    data = load_records(tmp_path, {**world.arrays, name: world.truth + 5})
    assert "counted_runs" not in data.source
    assert data.frame[name].tolist() == (world.truth + 5).tolist()
    assert profile(data)["items"]["groups"] == [name]


@pytest.mark.parametrize("column", ["episode", "terminals", None])
def test_records_are_divided(tmp_path: Path, column: Optional[str]) -> None:
    """
    数えた番号で分けると, 本当の同じ回の行が 1 つの分割だけに入るか. 終わりの印で分け
    る前に保存したレシピと, 無作為に分けるレシピも, 今までどおり書き出せるか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    column: Optional[str]
        分ける列 (None なら無作為に分ける)

    Returns
    ----------
    None
    """
    world = make_world()
    data = load_records(tmp_path, world.arrays)
    split = {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0} | (
        {} if column is None else {"method": "group", "column": column}
    )
    export_dataset(data, {
        "format_version": 1, "task": "none", "steps": [], "item_steps": [],
        "split": split
    }, tmp_path / "out")
    frames = load_dataset(tmp_path / "out").frames
    order = {place: index for index, place in enumerate(data.frame["path"])}
    held = [{world.truth[order[place]] for place in frame["path"]}
            for frame in frames.values()]
    assert sum(map(len, frames.values())) == len(world.truth)
    assert (sum(map(len, held)) == RUNS) == (column == "episode")
