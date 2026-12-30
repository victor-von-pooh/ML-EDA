"""
計算の結果の横に, 全ての件に共通の座標 (x と y) を置いたデータのテスト

入力によく使う名前の座標を 1 件とみなして, 計算の結果を捨てないことを確かめる
"""
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

from ml_eda import guess_kinds, load_data, profile
from ml_eda.arrays import coordinate_names

# 件の数と, 種類ごとの値の大きさ
COUNT = 6
SIZES = {"force": 1.0, "heat": 300.0, "moved": 0.01}

# 格子の, 縦と横の座標
AXIS = np.linspace(0, 1, 5)


def fields(count: int = COUNT) -> dict[str, np.ndarray]:
    """
    種類ごとに, 全ての件をまとめた配列を返す関数

    Parameters
    ----------
    count: int = COUNT
        件の数

    Returns
    ----------
    fields: dict[str, np.ndarray]
        種類から (件, 5, 5) の配列
    """
    rng = np.random.default_rng(0)
    fields = {name: rng.random((count, 5, 5)) * size
              for name, size in SIZES.items()}

    return fields


def packs(root: Path) -> None:
    """
    1 件を 1 つの .npz に入れて, 座標の grid.npz の横に並べる関数

    Parameters
    ----------
    root: Path
        書くフォルダ

    Returns
    ----------
    None
    """
    for index in range(COUNT):
        np.savez(root / f"run_{index}.npz", **{
            name: values[index] for name, values in fields().items()
        })
    np.savez(root / "grid.npz", x=AXIS, y=AXIS)


def runs(root: Path) -> None:
    """
    計算ごとのフォルダに分け, 座標のファイルを一番上に置く関数

    Parameters
    ----------
    root: Path
        書くフォルダ

    Returns
    ----------
    None
    """
    for name, values in fields().items():
        for index, value in enumerate(values):
            place = root / f"run_{index}"
            place.mkdir(exist_ok=True)
            np.save(place / f"{name}.npy", value)
    np.save(root / "x.npy", AXIS)
    np.save(root / "y.npy", AXIS)


def names(root: Path) -> None:
    """
    番号と種類を名前にしたファイルを並べ, 座標を grid のフォルダに置く関数

    Parameters
    ----------
    root: Path
        書くフォルダ

    Returns
    ----------
    None
    """
    for name, values in fields().items():
        for index, value in enumerate(values):
            np.save(root / f"{index:03}_{name}.npy", value)
    (root / "grid").mkdir()
    np.save(root / "grid/x.npy", AXIS)
    np.save(root / "grid/y.npy", AXIS)


def stacks(root: Path) -> None:
    """
    全ての件をまとめた種類ごとのファイルの横に, 座標を置く関数

    Parameters
    ----------
    root: Path
        書くフォルダ

    Returns
    ----------
    None
    """
    for name, values in fields().items():
        np.save(root / f"{name}.npy", values)
    np.save(root / "x.npy", AXIS)
    np.save(root / "y.npy", AXIS)


@pytest.mark.parametrize("make, way", [
    (packs, "pair"), (runs, "pair"), (names, "pair"), (stacks, "stacked")
])
def test_runs_beside_axes(tmp_path: Path, make: Callable, way: str) -> None:
    """
    座標を横に置いても, 全ての件が読め, 使わなかった座標が気付きに出て, どの配列を使
    うかの読み方も返ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    make: Callable
        データを書く関数
    way: str
        読み込みの設定 folders

    Returns
    ----------
    None
    """
    make(tmp_path)
    data = load_data(tmp_path, folders=way)
    assert len(data.frame) == COUNT
    assert data.source["arrays"]["input"]["name"] == "force"
    assert data.source["arrays"]["target"] is None
    assert {item["place"] for item in data.source["paired_arrays"]} == {
        "heat", "moved"
    }
    unused = {item["code"]: item["message"]
              for item in profile(data)["findings"]}["unpaired_files"]
    assert "配列 2 個は" in unused and "x" in unused and "y" in unused

    guess = guess_kinds(tmp_path)
    assert guess is not None
    [reading] = guess["readings"]
    assert reading["names"] == [*SIZES] and reading["items"] == COUNT
    assert reading["options"]["folders"] == way


@pytest.mark.parametrize("make, told", [
    (runs, "x.npy と y.npy は、ほかの配列とは別の、全ての件に共通の配列"),
    (names, "件ごとに大きさが違います")
])
def test_way_is_told(tmp_path: Path, make: Callable, told: str) -> None:
    """
    設定を選ばずに読んだときのエラーで, 1 件に何種類かの配列を使う読み方を伝えること
    を確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    make: Callable
        データを書く関数
    told: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    make(tmp_path)
    with pytest.raises(ValueError, match=told) as found:
        load_data(tmp_path, loader="array_folder")
    assert f"を「組」にすると、{COUNT} 件として読めます。" in str(found.value)


def test_runs_are_not_kinds(tmp_path: Path) -> None:
    """
    x と y だけの計算ごとのフォルダの横に, x と y を入れた grid のフォルダがあると
    き, 計算の番号を配列の種類とする案内を出さないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    values = [*fields().values()]
    for index in range(COUNT):
        place = tmp_path / f"run_{index}"
        place.mkdir()
        np.save(place / "x.npy", values[0][index])
        np.save(place / "y.npy", values[1][index])
    (tmp_path / "grid").mkdir()
    np.save(tmp_path / "grid/x.npy", AXIS)
    np.save(tmp_path / "grid/y.npy", AXIS)
    with pytest.raises(ValueError, match="件ごとに大きさが違います") as found:
        load_data(tmp_path, loader="array_folder")
    assert "run_1" not in str(found.value)


@pytest.mark.parametrize("mesh", [False, True])
def test_one_npz_with_axes(tmp_path: Path, mesh: bool) -> None:
    """
    全ての件を入れた 1 つの .npz に座標も入っているとき, 座標を入力と正解にしないこと
    と, 設定で選べばその配列を使うことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    mesh: bool
        座標を格子の形 (縦, 横) で入れるか

    Returns
    ----------
    None
    """
    x, y = np.meshgrid(AXIS, AXIS) if mesh else (AXIS, AXIS)
    file = tmp_path / "runs.npz"
    np.savez(file, **fields(), x=x, y=y)
    data = load_data(file, extra_arrays=True)
    assert len(data.frame) == COUNT
    assert data.source["arrays"]["input"]["name"] == "force"
    assert "x" in data.source["array_choice"]["candidates"] or not mesh
    told = {item["code"]: item["message"]
            for item in profile(data)["findings"]}["guessed_arrays"]
    assert "x、y は、座標とみなして使っていません。" in told
    if mesh:
        chosen = load_data(file, loader="array_file", input="x", target="y")
        assert len(chosen.frame) == len(AXIS)


def test_usual_names_are_kept(tmp_path: Path) -> None:
    """
    x と y が全ての件にあるデータと, 正解が一部の件にしか無いデータでは, 今までどおり
    名前で入力と正解を選ぶことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    values = [*fields().values()]
    for index in range(COUNT):
        held = {"x": values[0][index], "y": values[1][index],
                "speed_map": values[2][index]}
        np.savez(tmp_path / f"run_{index}.npz", **{
            name: value for name, value in held.items()
            if name != "y" or index < 2
        })
    data = load_data(tmp_path)
    assert data.source["arrays"]["input"]["name"] == "x"
    assert data.source["arrays"]["target"]["name"] == "y"
    assert int(data.frame["target"].notna().sum()) == 2


@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize("single, options, sides", [
    # 分類の番号は正解に. 条件の数は, 求めたい配列を選ぶと入力になる
    ("label", {}, ("speed_map", "label")),
    ("rate", {"target": "speed_map"}, ("rate", "speed_map")),
])
def test_values_beside_axes(
    tmp_path: Path, whole: bool, single: str, options: dict,
    sides: tuple[str, str]
) -> None:
    """
    1 件に 1 つの値があるデータでも, 座標を横に置いていないときと同じ入力と正解にな
    ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    whole: bool
        1 件を 1 つの .npz に入れるか (入れなければ, 計算ごとのフォルダ)
    single: str
        1 件に 1 つの値の名前
    options: dict
        読み込みの設定
    sides: tuple[str, str]
        入力の種類と, 正解の種類

    Returns
    ----------
    None
    """
    for index, value in enumerate(fields()["force"]):
        held = {"speed_map": value, single: np.int64(index % 3)}
        if whole:
            np.savez(tmp_path / f"run_{index}.npz", **held)
            continue
        (tmp_path / f"run_{index}").mkdir()
        for name, array in held.items():
            np.save(tmp_path / f"run_{index}" / f"{name}.npy", array)
    alone = load_data(tmp_path, folders="pair", **options)
    np.savez(tmp_path / "grid.npz", x=AXIS, y=AXIS)
    beside = load_data(tmp_path, folders="pair", **options)

    for data in (alone, beside):
        assert len(data.frame) == COUNT
        record = data.source["array_kinds"]
        choice = data.source.get("array_choice") or {}
        assert record["main"] == sides[0]
        assert (record["target"] or choice.get("single")) == sides[1]
    assert beside.frame.equals(alone.frame)


@pytest.mark.parametrize("held", [2, 4])
def test_input_of_some_runs(tmp_path: Path, held: int) -> None:
    """
    入力によく使う名前の配列が一部の件にしか無くても, ほかの種類と同じ件にあれば, 入
    力をほかの配列に替えないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    held: int
        入力の配列がある件の数

    Returns
    ----------
    None
    """
    values = [*fields().values()]
    for index in range(COUNT):
        kinds = {"image": values[0][index], "mask": values[1][index],
                 "depth": values[2][index]}
        np.savez(tmp_path / f"run_{index}.npz", **{
            name: value for name, value in kinds.items()
            if name != "image" or index < held
        })
    data = load_data(tmp_path, folders="pair")
    assert data.source["arrays"]["input"]["name"] == "image"
    assert len(data.frame) == held


def test_coordinate_names() -> None:
    """
    座標と, 件を並べた配列を, 形から見分けることを確認する関数

    Returns
    ----------
    None
    """
    field = (10, 3, 16, 8)
    for shape, found in (
        ((16,), True), ((8,), True), ((16, 8), True), ((10,), False),
        ((10, 16), False), ((7,), False), ((8, 16), False)
    ):
        assert coordinate_names({"x": shape, "u": field}) == (
            {"x"} if found else set()
        ), shape

    # テスト用の件の数が, 画像の幅と同じだけのとき
    held = {"x_train": (100, 28, 28), "x_test": (28, 28, 28), "y_test": (28,)}
    assert coordinate_names(held) == set()
