"""
計算ごとに, 全ての件に共通の座標 (x と y) も一緒に保存したデータのテスト

名前だけで座標を入力と正解に選ばないことと, 設定で選んだ読み方は変えないことを確かめ
る
"""
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pytest

from ml_eda import (
    Data, export_dataset, guess_kinds, load_data, load_dataset, profile
)

# 件の数
COUNT = 8

# 格子の座標
X, Y = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 5))

# 置き方. 1 件を 1 つの .npz, 計算ごとのフォルダ, 種類ごとのフォルダ
LAYOUTS = ("npz", "runs", "kinds")


def write_runs(
    root: Path, layout: str, kinds: dict[str, Optional[Callable]],
    count: int = COUNT
) -> Path:
    """
    計算ごとの配列を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    layout: str
        置き方 (LAYOUTS)
    kinds: dict[str, Optional[Callable]]
        種類の名前から, 件の番号を配列にする関数 (None なら, 件ごとに違う値)
    count: int = COUNT
        件の数

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    rng = np.random.default_rng(0)
    for index in range(count):
        held = {name: rng.random((5, 5)) if make is None else make(index)
                for name, make in kinds.items()}
        if layout == "npz":
            root.mkdir(parents=True, exist_ok=True)
            np.savez(root / f"run_{index}.npz", **held)
            continue
        for name, value in held.items():
            place = root / (f"run_{index}/{name}.npy" if layout == "runs"
                            else f"{name}/{index}.npy")
            place.parent.mkdir(parents=True, exist_ok=True)
            np.save(place, value)

    return root


def sides(data: Data) -> tuple[str, Optional[str], list[str]]:
    """
    読んだデータの, 入力, 正解, 組の配列の名前を返す関数

    Parameters
    ----------
    data: Data
        読んだデータ

    Returns
    ----------
    names: tuple[str, Optional[str], list[str]]
        入力の名前, 正解の名前 (無ければ None), 組の配列の名前
    """
    arrays = data.source["arrays"]
    target = arrays["target"]
    names = arrays["input"]["name"], target and target["name"], [
        item["place"] for item in data.source["paired_arrays"]
    ]

    return names


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("kinds, found", [
    (("a", "u", "x", "y"), ("a", "u", ["x", "y"])),
    (("force", "heat", "moved", "x", "y"),
     ("force", None, ["heat", "moved", "x", "y"])),
    (("u", "x", "y", "z"), ("u", None, ["x", "y", "z"])),
    (("u", "t"), ("u", None, ["t"]))
])
def test_shared_axes_are_left(
    tmp_path: Path, layout: str, kinds: tuple[str, ...], found: tuple
) -> None:
    """
    どの置き方でも, 全ての件で同じ値の座標を入力と正解に選ばず, 組の配列に残して, 選
    ばなかったことを伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        置き方
    kinds: tuple[str, ...]
        種類の名前 (x, y, z, t は全ての件で同じ値)
    found: tuple
        入力, 正解, 組の配列の名前

    Returns
    ----------
    None
    """
    axes = {"x": X, "y": Y, "z": X + Y, "t": np.arange(4.0)}
    write_runs(tmp_path, layout, {
        name: None if name not in axes else (
            lambda index, name=name: axes[name]
        ) for name in kinds
    })
    data = load_data(tmp_path, folders="pair")
    names = sides(data)
    assert (*names[:2], sorted(names[2])) == found
    held = {item["code"]: item["message"]
            for item in profile(data)["findings"]}
    same = "、".join(sorted(name for name in kinds if name in axes))
    assert f"{same} は、調べた全ての件で同じ値なので" in held["array_kinds"]
    if found[1] is None:
        told = "選べる配列: heat、moved)" if "heat" in kinds else (
            f"正解にする配列がありません ({same} は、調べた全ての件で同じ値です)。"
        )
        assert told in held["no_target_array"]

    guess = guess_kinds(tmp_path)
    assert guess is not None
    reading = guess["readings"][0]
    assert (reading["main"], reading["target"]) == found[:2]
    assert reading["options"] == {"folders": "pair", **(
        {} if found[1] is None else {"input": found[0], "target": found[1]}
    )}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_only_y_varies(tmp_path: Path, layout: str) -> None:
    """
    格子の x が全ての件で同じで, その場所の値の y だけが違うデータでは, 名前が正解に
    よく使う y でも入力にして, 正解が無いことを伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        置き方

    Returns
    ----------
    None
    """
    write_runs(tmp_path, layout, {"x": lambda _: X, "y": None})
    data = load_data(tmp_path, folders="pair")
    assert sides(data) == ("y", None, ["x"])
    told = {item["code"]: item["message"]
            for item in profile(data)["findings"]}["no_target_array"]
    assert "(x は、調べた全ての件で同じ値です)" in told
    assert "y だけを使う課題" in told

    # x から y を求める読み方は, 選べば今までどおり
    data = load_data(tmp_path, folders="pair", target="y")
    assert sides(data) == ("x", "y", [])


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("usual", [np.zeros((5, 5)), np.eye(5)[::-1]])
@pytest.mark.parametrize("kinds, found", [
    (("image", "mask"), ("image", "mask", [])),
    (("input", "target"), ("input", "target", [])),
    (("depth", "image", "mask"), ("image", "mask", ["depth"])),
    (("force", "moved"), ("force", "moved", [])),
    (("image", "mask", "x", "y"), ("image", "mask", ["x", "y"]))
])
def test_rare_values_are_kept(
    tmp_path: Path, layout: str, usual: np.ndarray, kinds: tuple[str, ...],
    found: tuple
) -> None:
    """
    不良のまれな写真のマスクや, ほとんどの件で 0 の力のように, 1 件だけが違う配列を
    座標とみなさないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        置き方
    usual: np.ndarray
        1 件のほかの全ての件の値 (全て 0 か, 正常の印のような 2 種類の値)
    kinds: tuple[str, ...]
        種類の名前 (mask, target, force は 1 件のほかは usual)
    found: tuple
        入力, 正解, 組の配列の名前

    Returns
    ----------
    None
    """
    # 先に比べるのは 0, 2, 4, 5, 7 番の件なので, 違う値は 3 番だけに置く
    shared: dict[str, Callable] = {"x": lambda _: X, "y": lambda _: Y}
    rare = ("mask", "target", "force")
    write_runs(tmp_path, layout, {
        name: shared.get(name) if name not in rare else (
            lambda index: np.eye(5) if index == 3 else usual
        ) for name in kinds
    })
    names = sides(load_data(tmp_path, folders="pair"))
    assert (*names[:2], sorted(names[2])) == found


@pytest.mark.parametrize("layout", LAYOUTS)
def test_empty_start(tmp_path: Path, layout: str) -> None:
    """
    どの件も全て 0 の始めの値は, 座標とみなさずに今までどおり選ぶことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        置き方

    Returns
    ----------
    None
    """
    write_runs(tmp_path, layout, {
        "force": lambda _: np.zeros((5, 5)), "moved": None
    })
    data = load_data(tmp_path, folders="pair")
    assert sides(data) == ("force", "moved", [])


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("name", ["x", "y"])
def test_missing_values_are_told(
    tmp_path: Path, layout: str, name: str
) -> None:
    """
    どの件も全て NaN の配列があるデータでは, 座標とみなさずに, 値の無い位置があるこ
    とを今までどおり伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        置き方
    name: str
        全て NaN の配列の名前

    Returns
    ----------
    None
    """
    kinds: dict[str, Optional[Callable]] = {"x": None, "y": None}
    write_runs(tmp_path, layout, {
        **kinds, name: lambda _: np.full((5, 5), np.nan)
    })
    with pytest.raises(ValueError, match=r"値の無い位置 \(NaN\)"):
        load_data(tmp_path, folders="pair")


@pytest.mark.parametrize("layout", LAYOUTS)
def test_chosen_names_are_kept(tmp_path: Path, layout: str) -> None:
    """
    入力か正解を設定で選んだデータは, 残りの片方を今までどおり名前で決めることを確認
    する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        置き方

    Returns
    ----------
    None
    """
    write_runs(tmp_path, layout, {
        "a": None, "u": None, "x": lambda _: X, "y": lambda _: Y
    })
    for chosen, found in (({"target": "u"}, ("x", "u")),
                          ({"input": "a"}, ("a", "y")),
                          ({"input": "x", "target": "y"}, ("x", "y"))):
        data = load_data(tmp_path, folders="pair", **chosen)
        assert sides(data)[:2] == found


@pytest.mark.parametrize("layout", LAYOUTS)
def test_values_with_axes(tmp_path: Path, layout: str) -> None:
    """
    1 件に 1 つの値と座標があるデータでは, 求めたい配列だけを選んだときも, 座標でなく
    値を入力にすることを確認する関数

    全ての件で同じ値 (時間の刻みの dt) は, 入力にも予測する列にも勧めない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        置き方

    Returns
    ----------
    None
    """
    write_runs(tmp_path, layout, {
        "dt": lambda _: np.float64(0.01), "re": lambda index: index + 0.5,
        "u": None, "x": lambda _: X, "y": lambda _: Y
    })
    data = load_data(tmp_path, folders="pair")
    assert sides(data) == ("u", None, ["x", "y"])
    assert data.source["array_kinds"]["same"] == ["dt", "x", "y"]
    assert {"re", "u"} <= {*profile(data)["items"]["candidates"]}
    told = {item["code"]: item["message"]
            for item in profile(data)["findings"]}["no_target_array"]
    assert "「入力の配列」で値 (re) を、「正解の配列」で u を" in told
    assert "(選べる列: re)" in told

    for chosen in ({"target": "u"}, {"input": "re", "target": "u"}):
        data = load_data(tmp_path, folders="pair", **chosen)
        assert sides(data) == ("re", "u", ["x", "y"])
        assert data.load_item(3).ravel().tolist() == [3.5]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_only_values_vary(tmp_path: Path, layout: str) -> None:
    """
    座標のほかに 1 件に 1 つの値しか無ければ, 今までどおり名前で選ぶことを確認する関
    数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        置き方

    Returns
    ----------
    None
    """
    write_runs(tmp_path, layout, {
        "re": lambda index: index + 0.5, "x": lambda _: X, "y": lambda _: Y
    })
    data = load_data(tmp_path, folders="pair")
    assert sides(data) == ("x", "y", [])
    assert "same" not in data.source["array_kinds"]


@pytest.mark.parametrize("count, x, y", [
    # 件ごとに違う
    (COUNT, None, None),
    # 初めの 3 件だけ同じ
    (COUNT, lambda index: X * max(1, index - 1),
     lambda index: Y * max(1, index - 1)),
    # 比べる件が無い
    (1, lambda _: X, lambda _: Y)
])
def test_varied_names_are_chosen(
    tmp_path: Path, count: int, x: Optional[Callable], y: Optional[Callable]
) -> None:
    """
    x と y が件によって違うデータと, 1 件だけのデータでは, 今までどおり名前で入力と正
    解を選ぶことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    count: int
        件の数
    x: Optional[Callable]
        件の番号を x の配列にする関数 (None なら, 件ごとに違う値)
    y: Optional[Callable]
        件の番号を y の配列にする関数

    Returns
    ----------
    None
    """
    write_runs(tmp_path, "runs", {"u": None, "x": x, "y": y}, count)
    data = load_data(tmp_path, folders="pair")
    assert sides(data) == ("x", "y", ["u"])
    assert "same" not in data.source["array_kinds"]


def test_all_same(tmp_path: Path) -> None:
    """
    どの種類も全ての件で同じ値なら, 今までどおり名前で選ぶことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_runs(tmp_path, "npz", {"u": lambda _: X + Y, "x": lambda _: X,
                                 "y": lambda _: Y})
    assert sides(load_data(tmp_path)) == ("x", "y", ["u"])


@pytest.mark.parametrize("layout", LAYOUTS[:2])
@pytest.mark.parametrize("kinds, found", [
    ({"u": None, "x": lambda _: X, "y": lambda _: Y},
     ("u", None, ["x", "y"])),
    ({"x": lambda _: X, "y": None}, ("y", None, ["x"]))
])
def test_new_data_keeps_partners(
    tmp_path: Path, layout: str, kinds: dict[str, Optional[Callable]],
    found: tuple
) -> None:
    """
    正解の配列が無いまま書き出したデータセットの設定で, 1 件だけの新しいデータを読ん
    でも, 組の配列を正解とみなさないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        置き方
    kinds: dict[str, Optional[Callable]]
        種類の名前から, 件の番号を配列にする関数
    found: tuple
        入力, 正解, 組の配列の名前

    Returns
    ----------
    None
    """
    data = load_data(write_runs(tmp_path / "data", layout, kinds),
                     folders="pair")
    export_dataset(data, {
        "format_version": 1, "task": "none", "split": {"method": "none"},
        "materials": [{"name": item["name"], "kind": "array",
                       "column": item["column"]}
                      for item in data.source["paired_arrays"]]
    }, tmp_path / "out")
    source = load_dataset(tmp_path / "out").info["source"]
    assert source["options"]["target"] == "(正解なし)"
    fresh = write_runs(tmp_path / "new", layout, kinds, 1)
    fresh_data = load_data(fresh, source["loader"], **source["options"])
    assert sides(fresh_data) == found
