"""
正解を使わない課題 (圧縮, 生成, 式から学ぶ課題など) のために, 入力だけを書き
出せることのテスト
"""
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from ml_eda import (
    export_dataset, load_data, load_dataset, model_inputs, prepare,
    preview_items, profile
)

# 予測するものを決めないレシピ (学習用 60%, 検証用 20%, テスト用 20%)
RECIPE = {
    "task": "none",
    "split": {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0},
}

# 入力をチャンネルごとに標準化する手順
STANDARDIZE = [{"op": "standardize_array"}]


def waves(dtype: str, count: int = 20) -> np.ndarray:
    """
    2 つのチャンネルの波を作る関数

    Parameters
    ----------
    dtype: str
        float32 か complex64
    count: int = 20
        件数

    Returns
    ----------
    values: np.ndarray
        (件数, 2, 16) の配列
    """
    # 複素数なら, 実部と虚部に違う波
    rng = np.random.default_rng(0)
    parts = rng.normal(size=(2, count, 2, 16))
    values = parts[0] + 1j * parts[1] if dtype == "complex64" else parts[0]
    values = values.astype(dtype)

    return values


def told(data: Any) -> Optional[dict]:
    """
    正解の配列が無い気付きを返す関数

    Parameters
    ----------
    data: Any
        読み込んだデータ

    Returns
    ----------
    found: Optional[dict]
        気付き (無ければ None)
    """
    found = next((item for item in profile(data)["findings"]
                  if item["code"] == "no_target_array"), None)

    return found


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_input_alone(tmp_path: Path, dtype: str) -> None:
    """
    入力の配列だけのファイルを書き出し, 学習のコードが使う読み方で, 元の値を
    読めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    dtype: str
        配列の型

    Returns
    ----------
    None
    """
    values = waves(dtype)
    np.save(tmp_path / "x.npy", values)
    data = load_data(tmp_path / "x.npy")
    info = export_dataset(data, RECIPE, tmp_path / "out")

    # 説明には, 正解が無いことが残る
    assert info["task"] == "none" and info["target"] is None
    assert info["arrays"]["input"]["shape"] == [2, 16]
    assert info["arrays"]["target"] is None and info["notes"] == []
    for split in info["splits"].values():
        assert "target_items" not in split
    assert not list((tmp_path / "out").glob("*_target_items.npy"))

    # 全ての件が, どれか 1 つの分割に元の値のまま入る
    dataset = load_dataset(tmp_path / "out")
    seen = []
    for split, count in (("train", 12), ("valid", 4), ("test", 4)):
        items, answers = dataset.arrays(split)
        assert answers is None and items.dtype == dtype
        assert items.shape == (count, 2, 16)
        places = [int(name.split("[")[1].rstrip("]"))
                  for name in dataset.frames[split]["path"]]
        np.testing.assert_array_equal(items, values[places])
        seen.extend(places)
    assert sorted(seen) == list(range(20))

    # モデルの入力の形
    found = model_inputs(tmp_path / "out")
    assert found["inputs"][0]["shape"] == [None, 2, 16]
    assert found["inputs"][0]["dtype"] == dtype and found["task"] is None


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_input_alone_as_tensors(tmp_path: Path, dtype: str) -> None:
    """
    入力だけのデータセットのテンソルが, 正解の無い 1 つの組になることを確認
    する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    dtype: str
        配列の型

    Returns
    ----------
    None
    """
    torch = pytest.importorskip("torch")
    np.save(tmp_path / "x.npy", waves(dtype))
    export_dataset(load_data(tmp_path / "x.npy"), RECIPE, tmp_path / "out")
    tensors = load_dataset(tmp_path / "out").tensors("train")
    assert len(tensors) == 1 and tensors[0].shape == (12, 2, 16)
    assert tensors[0].dtype == getattr(torch, dtype)


def test_recommended_recipe_works(tmp_path: Path) -> None:
    """
    分析が勧める前処理をそのまま使って, 入力だけを標準化して書き出せ, 新しい
    1 件にも同じ値で標準化できることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    values = 5 + 3 * waves("float32")
    np.savez(tmp_path / "x.npz", x=values)
    data = load_data(tmp_path / "x.npz")
    recommended = profile(data)["items"]["recommended"]
    assert recommended == {"item_steps": STANDARDIZE}
    export_dataset(data, {**RECIPE, **recommended}, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    items, _ = dataset.arrays("train")
    np.testing.assert_allclose(items.mean((0, 2)), 0, atol=1e-5)
    np.testing.assert_allclose(items.std((0, 2)), 1, atol=1e-5)
    place = int(dataset.frames["train"]["path"][0].split("[")[1].rstrip("]"))
    np.testing.assert_allclose(
        dataset.transform_item(values[place]), items[0], atol=1e-6
    )
    after = preview_items(data, {**RECIPE, **recommended}, 2)["items"]
    assert [item["after"].shape for item in after] == [(2, 16), (2, 16)]


@pytest.mark.parametrize("target", [{}, {"target": "target"}])
@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_paired_array_is_left_out(
    tmp_path: Path, dtype: str, target: dict
) -> None:
    """
    正解の配列があっても, 予測するものを決めないレシピでは入力だけを書き出し,
    正解を使っていないことを伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    dtype: str
        配列の型
    target: dict
        レシピに足す目的変数 (画面でタスクだけを変えると残る)

    Returns
    ----------
    None
    """
    values = waves(dtype)
    np.savez(tmp_path / "a.npz", x=values, y=2 * values)
    data = load_data(tmp_path / "a.npz")
    out = tmp_path / "out"
    info = export_dataset(data, {**RECIPE, **target}, out)
    assert info["target"] is None and info["arrays"]["target"] is None
    assert not list(out.glob("*_target_items.npy"))
    assert load_dataset(out).arrays("train")[1] is None
    assert len(info["notes"]) == 1
    assert "正解の配列 y は書き出しません" in info["notes"][0]

    # 新しいファイルを読むときに, y を入力と取り違えない
    assert info["source"]["options"] == {"input": "x", "target": "y"}

    # 渡したデータは変えない. 同じデータで, 正解を予測する書き出しもできる
    assert data.roles["target"] == "target"
    recipe = {**RECIPE, **profile(data)["items"]["recommended"]}
    info = export_dataset(data, recipe, tmp_path / "pair")
    assert info["target"] == "target" and info["notes"] == []
    assert info["arrays"]["target"]["name"] == "y"
    items, answers = load_dataset(tmp_path / "pair").arrays("train")
    assert items.shape == answers.shape == (12, 2, 16)


def test_value_column(tmp_path: Path) -> None:
    """
    1 件に 1 つの値の列は, 名前から正解と推定しただけなら使わず, レシピの
    目的変数に書けば, 他の種類と同じく値を残すことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    values = waves("float32")
    np.savez(tmp_path / "a.npz", x=values, y=np.arange(20.0))
    data = load_data(tmp_path / "a.npz")
    assert data.roles["target"] == "y"
    info = export_dataset(data, RECIPE, tmp_path / "alone")
    assert info["target"] is None and info["notes"] == []
    dataset = load_dataset(tmp_path / "alone")
    assert dataset.arrays("train")[1] is None

    # 列の値は, 使わなくても表に残る
    assert "y" in dataset.frames["train"].columns
    info = export_dataset(
        data, {**RECIPE, "target": "y"}, tmp_path / "kept"
    )
    assert info["target"] == "y"
    assert "目的変数はそのままの値で書き出します" in info["notes"][0]
    assert len(load_dataset(tmp_path / "kept").arrays("train")[1]) == 12

    # 正解の配列もあるファイルで値の列を書いても, 注意は 1 つだけ
    np.savez(tmp_path / "b.npz", x=values, y=values, drag=np.arange(20.0))
    prepared = prepare(
        load_data(tmp_path / "b.npz"), {**RECIPE, "target": "drag"}
    )
    assert prepared.target == "drag" and len(prepared.notes) == 1
    assert "そのままの値で" in prepared.notes[0]


def test_prediction_still_needs_target(tmp_path: Path) -> None:
    """
    予測するタスクでは, 正解が無いデータと, 正解の配列をそろえないレシピを
    止めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    values = waves("float32")
    np.savez(tmp_path / "x.npz", x=values)
    np.savez(tmp_path / "a.npz", x=values, y=values)
    for task in ("regression", "classification"):
        recipe = {**RECIPE, "task": task}
        with pytest.raises(ValueError, match="正解の配列をファイルに足して"):
            prepare(load_data(tmp_path / "x.npz"), recipe)
        with pytest.raises(ValueError, match="目的変数を列 target にし"):
            prepare(load_data(tmp_path / "a.npz"), recipe)


def test_told_how_to_export(tmp_path: Path) -> None:
    """
    入力だけのデータでは, 入力だけを書き出せることを情報として伝え, 正解を
    選び直すデータでは警告のままにすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    values = waves("float32")
    words = "タスクを「決めない」にすると、入力の配列だけを書き出せます"
    np.savez(tmp_path / "x.npz", x=values)
    np.savez(tmp_path / "many.npz", x=values, heat=values, flow=values)
    for data, severity in (
        (load_data(tmp_path / "x.npz"), "info"),
        (load_data(tmp_path / "x.npz", target="y"), "warning"),
        (load_data(tmp_path / "many.npz"), "warning"),
    ):
        found = told(data)
        assert found is not None and found["severity"] == severity
        assert words in found["message"]

        # 伝えたとおりに書き出せる
        assert prepare(data, RECIPE).arrays["train"].shape == (12, 2, 16)
    np.savez(tmp_path / "a.npz", x=values, y=values)
    assert told(load_data(tmp_path / "a.npz")) is None


@pytest.mark.parametrize("kind", ["image", "audio", "pointcloud"])
@pytest.mark.parametrize("labeled", [False, True])
def test_other_kinds(tmp_path: Path, kind: str, labeled: bool) -> None:
    """
    画像, 音声, 点群も, 正解が無くても, あっても使わなくても, 中身だけを書き
    出せることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        データの種類
    labeled: bool
        クラスの名前のフォルダに分けて置くか

    Returns
    ----------
    None
    """
    # 10 件ずつの 2 つのフォルダか, 20 件の 1 つのフォルダ (画像を読む依存は
    # 任意)
    pil = pytest.importorskip("PIL.Image") if kind == "image" else None
    rng = np.random.default_rng(0)
    root = tmp_path / "data"
    for index in range(20):
        place = root / ("ab"[index % 2] if labeled else "")
        place.mkdir(parents=True, exist_ok=True)
        if kind == "image":
            pil.fromarray(
                rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
            ).save(place / f"{index}.png")
        elif kind == "pointcloud":
            np.savetxt(place / f"{index}.xyz", rng.normal(size=(30, 3)))
        else:
            with wave.open(str(place / f"{index}.wav"), "wb") as file:
                file.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                file.writeframes(
                    rng.integers(-9000, 9000, 400, dtype=np.int16).tobytes()
                )
    shape = {"image": (3, 8, 8), "audio": (1, 400), "pointcloud": (30, 3)}
    data = load_data(root)
    assert data.kind == kind and ("label" in data.roles) is labeled
    info = export_dataset(data, RECIPE, tmp_path / "out")
    assert info["target"] is None
    items, answers = load_dataset(tmp_path / "out").arrays("train")
    assert items.shape == (12, *shape[kind]) and answers is None
