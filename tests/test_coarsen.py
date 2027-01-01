"""
数値の配列の格子を粗くする手順 (coarsen_array) のテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from ml_eda import (
    align_target_array, describe_item_steps, export_dataset, load_data,
    load_dataset, model_inputs, prepare, preview_items
)

# 正解も配列のレシピ (手順は coarse で足す)
SPLIT = {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0}


def coarse(steps: Optional[list] = None, **params: Any) -> dict:
    """
    格子を粗くする手順を先頭に置いた, 正解も配列のレシピを作る関数

    Parameters
    ----------
    steps: Optional[list] = None
        後ろに置く 1 件ごとの前処理
    **params: Any
        格子を粗くする手順の引数

    Returns
    ----------
    recipe: dict
        レシピ
    """
    recipe = {
        "task": "regression", "target": "target",
        "item_steps": [{"op": "coarsen_array", **params}, *(steps or [])],
        "target_steps": [{"op": "align_array"}], "split": dict(SPLIT),
    }

    return recipe


def smooth(shape: tuple, count: int = 10, seed: int = 0) -> np.ndarray:
    """
    ゆっくり変わる小数の場を作る関数

    Parameters
    ----------
    shape: tuple
        1 件の空間の形
    count: int = 10
        件数
    seed: int = 0
        乱数のシード

    Returns
    ----------
    fields: np.ndarray
        (件数, 空間...) の float32 の配列
    """
    rng = np.random.default_rng(seed)
    axes = np.meshgrid(
        *[np.linspace(0, 1, size) for size in shape], indexing="ij"
    )
    fields = np.stack([
        sum(np.sin(2 * np.pi * (axis + rng.random())) for axis in axes)
        for _ in range(count)
    ]).astype(np.float32)

    return fields


def saved(folder: Path, **values: np.ndarray) -> Any:
    """
    配列を 1 つの .npz に保存して読み込む関数

    Parameters
    ----------
    folder: Path
        保存するディレクトリ
    **values: np.ndarray
        名前から配列

    Returns
    ----------
    data: Any
        読み込んだデータ
    """
    np.savez(folder / "a.npz", **values)
    data = load_data(folder / "a.npz")

    return data


def exported(folder: Path, data: Any, recipe: dict) -> tuple[Any, dict]:
    """
    書き出して読み直す関数

    Parameters
    ----------
    folder: Path
        書き出すディレクトリの親
    data: Any
        読み込んだデータ
    recipe: dict
        レシピ

    Returns
    ----------
    found: tuple[Any, dict]
        読み直したデータセットと, その説明
    """
    export_dataset(data, recipe, folder / "out")
    dataset = load_dataset(folder / "out")
    found = (dataset, dataset.info)

    return found


def places(dataset: Any, split: str) -> list[int]:
    """
    分割に入った件の, 元の配列での位置を返す関数

    Parameters
    ----------
    dataset: Any
        読み直したデータセット
    split: str
        分割の名前

    Returns
    ----------
    found: list[int]
        先頭の軸の位置 (分割の行の順)
    """
    found = [int(name.split("[")[1][:-1])
             for name in dataset.frames[split]["path"]]

    return found


def test_input_and_target_become_coarse_together(tmp_path: Path) -> None:
    """
    入力と正解が同じ割合で平均され, 説明に粗くした形と元の形が残ることと,
    新しい 1 件を元の細かい格子で受け取ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 奥行きだけまとめ方を変えた立体. 正解の値は入力と別の場
    x, y = smooth((6, 8, 12)), smooth((6, 8, 12), seed=1)
    data = saved(tmp_path, x=x, y=y)
    recipe = coarse(cells=[1, 2, 4])
    dataset, info = exported(tmp_path, data, recipe)
    wide = {
        name: values.reshape(10, 6, 4, 2, 3, 4).mean(axis=(3, 5))
        for name, values in (("x", x), ("y", y))
    }
    for split in ("train", "valid", "test"):
        inputs, targets = dataset.arrays(split)
        rows = places(dataset, split)
        np.testing.assert_allclose(inputs[:, 0], wide["x"][rows], atol=1e-6)
        np.testing.assert_allclose(targets[:, 0], wide["y"][rows], atol=1e-6)
    for key in ("input", "target"):
        assert info["arrays"][key]["shape"] == [1, 6, 4, 3]
        assert info["arrays"][key]["coarsened"] == {
            "shape": [1, 6, 8, 12], "cells": [1, 2, 4], "method": "mean"
        }
    assert model_inputs(tmp_path / "out")["target_shape"] == [1, 6, 4, 3]

    # 推論では元の格子の件を渡す. 正解も元の格子の配列から同じ割合で
    np.testing.assert_allclose(
        dataset.transform_item(x[0])[0], wide["x"][0], atol=1e-6
    )
    np.testing.assert_allclose(
        dataset.transform_item(data.load_item(0))[0], wide["x"][0], atol=1e-6
    )
    np.testing.assert_allclose(
        align_target_array(y[0], info["arrays"]["target"])[0], wide["y"][0],
        atol=1e-6
    )
    with pytest.raises(ValueError, match=r"学習に使った形 \(6, 8, 12\)"):
        dataset.transform_item(wide["x"][0])

    # 注意には, 粗くした格子と, 答えもその格子で出ること
    text = "\n".join(info["notes"])
    assert "軸ごとに 1、2、4 点ずつまとめて (6, 8, 12) から (6, 4, 3)" in text
    assert "推論の答えも、この粗い格子で出ます。" in text


def test_standardize_uses_the_coarse_values(tmp_path: Path) -> None:
    """
    後ろに置いた標準化が, 粗くした後の値から平均と標準偏差を求めることを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    x, y = smooth((16, 16)), smooth((16, 16), seed=1)
    data = saved(tmp_path, x=x, y=y)
    dataset, _ = exported(
        tmp_path, data, coarse([{"op": "standardize_array"}], cells=4)
    )
    inputs, _ = dataset.arrays("train")
    assert inputs.shape[1:] == (1, 4, 4)
    assert abs(inputs.mean()) < 1e-6 and abs(inputs.std() - 1) < 1e-6


@pytest.mark.parametrize("where", ["mask", "filled", "kinds"])
def test_marks_are_not_mixed(tmp_path: Path, where: str) -> None:
    """
    測れなかった所の印か種類の番号が, 入力と正解のどちらかにあれば, 平均せずに
    両方で同じ位置の 1 点を使うことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    where: str
        印のある所 (入力の別のチャンネル, 正解を埋めた値, 正解の種類の番号)

    Returns
    ----------
    None
    """
    # 温度のように 0 から離れた場. 左の 5 列は測れていない
    x = 280 + smooth((12, 12))
    y = 290 + smooth((12, 12), seed=1)
    if where == "mask":
        mask = np.ones_like(x)
        mask[:, :, :5] = 0
        x = np.stack([x, mask], axis=1)
        y = y[:, None]
    if where == "filled":
        y[:, :, :5] = -9999
    if where == "kinds":
        y = (y > 290).astype(np.int64) + 3
    data = saved(tmp_path, x=x, y=y)
    dataset, info = exported(tmp_path, data, coarse(cells=3))
    inputs, targets = dataset.arrays("train")
    rows = places(dataset, "train")
    np.testing.assert_allclose(
        inputs.reshape(len(rows), -1, 4, 4),
        x[rows].reshape(len(rows), -1, 12, 12)[..., 1::3, 1::3]
    )
    np.testing.assert_allclose(
        targets.reshape(len(rows), 4, 4),
        y[rows].reshape(len(rows), 12, 12)[:, 1::3, 1::3]
    )
    assert info["arrays"]["input"]["coarsened"]["method"] == "point"
    assert any("印か、種類の番号とみられる値" in note
               for note in info["notes"])

    # まとめ方を書けば, その通りにする (混ざることは伝える)
    recipe = coarse(cells=3, method="mean")
    found = prepare(data, recipe)
    assert found.recipe["item_steps"][0]["state"]["method"] == "mean"
    assert any("平均しています" in note for note in found.notes)


def test_values_that_reach_zero_are_averaged(tmp_path: Path) -> None:
    """
    0 まで続いて変わる場 (壁で 0 になる流れなど), 8 ビットの明るさの配列, 数点
    だけ値のある音源の場, 丸めの差だけの場は, 印とみなさずに平均することを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    flow = np.maximum(smooth((32, 32)), 0)
    rng = np.random.default_rng(0)
    gray = rng.integers(0, 256, size=(10, 32, 32)).astype(np.uint8)
    source = np.zeros((10, 32, 32), np.float32)
    source[:, 3, 4:6] = 1.5
    nearly = np.float32(1) + rng.integers(0, 2, size=(10, 32, 32)) * (
        np.finfo(np.float32).eps
    )
    for number, (x, y) in enumerate(((gray, flow), (source, nearly))):
        folder = tmp_path / str(number)
        folder.mkdir()
        found = prepare(saved(folder, x=x, y=y), coarse(cells=2))
        assert found.recipe["item_steps"][0]["state"] == {
            "cells": [2, 2], "target_cells": [2, 2], "method": "mean"
        }


@pytest.mark.parametrize(("cells", "told"), [(2, False), (8, True)])
def test_a_wave_finer_than_the_grid(
    tmp_path: Path, cells: int, told: bool
) -> None:
    """
    複素数の波を平均でき, 1 つの波長に残る点が足りなくなる粗さでは, 消えることを
    書き出す前の画面にも伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    cells: int
        まとめる点の数 (波長は 16 点)
    told: bool
        消えることを伝えるか

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    phase = rng.uniform(0, 2 * np.pi, size=(10, 1))
    wave = np.exp(1j * (2 * np.pi * np.arange(64) / 16 + phase))
    data = saved(tmp_path, x=wave, y=wave * 2)
    dataset, info = exported(tmp_path, data, coarse(cells=cells))
    inputs, targets = dataset.arrays("train")
    rows = places(dataset, "train")
    assert inputs.dtype == targets.dtype == np.complex64
    np.testing.assert_allclose(
        inputs[:, 0], wave[rows].reshape(len(rows), -1, cells).mean(axis=2),
        atol=1e-6
    )
    early = prepare(data, coarse(cells=cells), read_items=False).notes
    for notes in (info["notes"], early):
        assert told == any("細かい変化の多くが消えて" in note for note in notes)


def test_left_over_points_are_not_used(tmp_path: Path) -> None:
    """
    割り切れない軸の終わりの点を使わず, そのことを伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    x, y = smooth((9, 12)), smooth((9, 12), seed=1)
    data = saved(tmp_path, x=x, y=y)
    dataset, info = exported(tmp_path, data, coarse(cells=2))
    inputs, _ = dataset.arrays("train")
    expected = x[places(dataset, "train")][:, :8]
    np.testing.assert_allclose(
        inputs[:, 0],
        expected.reshape(-1, 4, 2, 6, 2).mean(axis=(2, 4)), atol=1e-6
    )
    assert any("長さ 9 の軸は 2 で割り切れないので、終わりの 1 点は使い"
               "ません" in note for note in info["notes"])

    # 書き出す前の確認の段階でも, 格子の変わり方は伝える
    early = prepare(data, coarse(cells=2), read_items=False)
    assert any("(9, 12) から (4, 6)" in note for note in early.notes)


def test_different_grids_need_both_numbers(tmp_path: Path) -> None:
    """
    入力と正解の格子が違うときは, 正解でまとめる点の数を書かないと止まり, 書けば
    別々の割合で粗くすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    x, y = smooth((8, 8)), smooth((32, 32), seed=1)
    data = saved(tmp_path, x=x, y=y)
    with pytest.raises(ValueError, match="正解で 1 つにまとめる点の数」も書いて"):
        prepare(data, coarse(cells=2))

    # 入力はそのままで, 正解だけを粗くする
    dataset, info = exported(
        tmp_path, data, coarse(cells=1, target_cells=4)
    )
    inputs, targets = dataset.arrays("train")
    assert inputs.shape[1:] == (1, 8, 8) and targets.shape[1:] == (1, 8, 8)
    assert "coarsened" not in info["arrays"]["input"]
    assert info["arrays"]["target"]["coarsened"]["cells"] == [4, 4]
    np.testing.assert_array_equal(
        dataset.transform_item(x[0])[0], x[0]
    )


def test_input_only_and_single_values(tmp_path: Path) -> None:
    """
    正解を使わない課題と, 1 件に 1 つの値を予測する課題でも, 入力を粗くできる
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    x = smooth((8, 8))
    np.savez(tmp_path / "a.npz", x=x, label=np.arange(10) % 2)
    data = load_data(tmp_path / "a.npz")
    steps = coarse(cells=2)["item_steps"]
    for name, recipe in (
        ("none", {"task": "none"}),
        ("kind", {"task": "classification", "target": "label"}),
    ):
        recipe = {**recipe, "item_steps": steps, "split": SPLIT}
        info = export_dataset(data, recipe, tmp_path / name)
        assert info["arrays"]["input"]["shape"] == [1, 4, 4]
        assert info["arrays"]["target"] is None
        assert not any("推論の答え" in note for note in info["notes"])
    steps[0]["target_cells"] = 2
    with pytest.raises(ValueError, match="正解も数値の配列のときだけ"):
        prepare(data, recipe)


@pytest.mark.parametrize(("params", "reason"), [
    ({}, "「格子を粗くする」の「1 つにまとめる点の数」を決めてください"),
    ({"cells": 0}, "1 以上の整数か"),
    ({"cells": 1.5}, "1 以上の整数か"),
    ({"cells": []}, "1 以上の整数か"),
    ({"cells": [2, True]}, "1 以上の整数か"),
    ({"cells": 2, "method": "max"}, "auto, mean, point のどれか"),
    ({"cells": [2, 2, 2]}, "軸は 2 つです"),
    ({"cells": 16}, "軸の長さを超えています"),
    ({"cells": 2, "target_cells": 4}, "同じ割合で粗くします"),
])
def test_wrong_numbers_stop(
    tmp_path: Path, params: dict, reason: str
) -> None:
    """
    まとめる点の数とまとめ方が合わないときに, 直し方を添えて止まることを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    params: dict
        手順の引数
    reason: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    data = saved(tmp_path, x=smooth((8, 12)), y=smooth((8, 12), seed=1))
    with pytest.raises(ValueError, match=reason):
        prepare(data, coarse(**params))


def test_only_one_and_only_for_the_main_array(tmp_path: Path) -> None:
    """
    手順を 2 つ置くことと, 足した入力データに使うことを止めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = saved(tmp_path, x=smooth((8, 8)), y=smooth((8, 8), seed=1))
    step = {"op": "coarsen_array", "cells": 2}
    with pytest.raises(ValueError, match="1 つだけ置いて"):
        prepare(data, coarse([step], cells=2))
    recipe = coarse(cells=2)
    recipe["materials"] = [
        {"name": "pose", "kind": "array", "column": "path",
         "item_steps": [step]}
    ]
    with pytest.raises(ValueError, match="入力データ pose には「格子を粗くする」"):
        prepare(data, recipe)


def test_preview_and_description(tmp_path: Path) -> None:
    """
    前と後の見本で粗くした配列を返すことと, 手順の一覧に引数の説明があることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    x = smooth((8, 8))
    data = saved(tmp_path, x=x, y=smooth((8, 8), seed=1))
    shown = preview_items(data, coarse(cells=2), count=2)["items"]
    for item in shown:
        assert item["before"].shape == (1, 8, 8)
        np.testing.assert_allclose(
            item["after"][0],
            x[item["index"]].reshape(4, 2, 4, 2).mean(axis=(1, 3)), atol=1e-6
        )
    found = next(step for step in describe_item_steps()
                 if step["op"] == "coarsen_array")
    assert list(found["params"]) == ["cells", "target_cells", "method"]
