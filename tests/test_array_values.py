"""
数値の配列から, 1 件に 1 つの値 (クラスか数) を予測する課題の, 読み込み, 分析,
前処理, 書き出しのテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import yaml

from ml_eda import (
    export_dataset, load_data, load_dataset, model_inputs, prepare, profile
)

# 分割 (学習用 60%, 検証用 20%, テスト用 20%) と, 入力の標準化
SPLIT = {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0}
ITEM_STEPS = [{"op": "standardize_array"}]

# 1 つの値を正解にするレシピと, 配列を正解にするレシピ
VALUE_RECIPE = {
    "task": "regression", "target": "drag", "item_steps": ITEM_STEPS,
    "split": SPLIT,
}
ARRAY_RECIPE = {
    "task": "regression", "target": "target", "item_steps": ITEM_STEPS,
    "target_steps": [{"op": "align_array"}], "split": SPLIT,
}


def flow_fields(count: int = 20) -> dict[str, np.ndarray]:
    """
    2 チャンネルの場と, 場から決まる値とクラスを作る関数

    Parameters
    ----------
    count: int = 20
        件数

    Returns
    ----------
    arrays: dict[str, np.ndarray]
        x ((件数, 2, 8, 8) の場), drag (1 件に 1 つの数), lift (もう 1 つの
        数), regime (3 つのクラスの名前)
    """
    # 場の平均を件ごとに変え, 値は平均の 1 次の式
    rng = np.random.default_rng(0)
    speed = rng.uniform(1, 9, count)
    x = speed[:, None, None, None] + rng.normal(0, 0.1, (count, 2, 8, 8))
    names = np.array(["laminar", "mixed", "turbulent"])
    arrays = {
        "x": x, "drag": 3 * speed + 1, "lift": 5 - speed,
        "regime": names[np.arange(count) % 3],
    }

    return arrays


def write_fields(
    root: Path, columns: dict[str, list], targets: Optional[np.ndarray] = None
) -> Path:
    """
    1 件 1 ファイルの場と, 正解の表 (metadata.csv) を書く関数

    Parameters
    ----------
    root: Path
        データのフォルダ
    columns: dict[str, list]
        正解の表の列 (file_name の他)
    targets: Optional[np.ndarray] = None
        targets のフォルダに書く, 組になる正解の配列 (None なら書かない)

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    # 0000.npy から件の順
    count = len(next(iter(columns.values())))
    sides = {"inputs": flow_fields(count)["x"]}
    if targets is not None:
        sides["targets"] = targets
    for name, values in sides.items():
        (root / name).mkdir(parents=True)
        for index, value in enumerate(values):
            np.save(root / name / f"{index:04d}.npy", value)
    places = [f"inputs/{index:04d}.npy" for index in range(count)]
    pd.DataFrame({"file_name": places, **columns}).to_csv(
        root / "metadata.csv", index=False
    )

    return root


def read_info(root: Path) -> dict:
    """
    書き出したデータセットの説明を読む関数

    Parameters
    ----------
    root: Path
        データセットのディレクトリ

    Returns
    ----------
    info: dict
        dataset.yaml の中身
    """
    # 日本語を含むので UTF-8
    info = yaml.safe_load((root / "dataset.yaml").read_text("utf-8"))

    return info


def found_messages(data: Any, target: Optional[str] = None) -> dict:
    """
    分析の気付きの文を, コードから引く辞書にする関数

    Parameters
    ----------
    data: Any
        読み込んだデータ
    target: Optional[str] = None
        分析で選ぶ目的の列

    Returns
    ----------
    messages: dict
        コードから文
    """
    # 同じコードの気付きは 1 つだけの前提
    messages = {
        item["code"]: item["message"]
        for item in profile(data, target)["findings"]
    }

    return messages


def test_value_contract(tmp_path: Path) -> None:
    """
    場から 1 つの数を予測するデータセットの説明, 中身, model_inputs が, 段階の
    間の約束の形になることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    arrays = flow_fields()
    np.savez(tmp_path / "a.npz", x=arrays["x"], drag=arrays["drag"])
    data = load_data(tmp_path / "a.npz")
    export_dataset(data, VALUE_RECIPE, tmp_path / "out")
    info = read_info(tmp_path / "out")
    assert info["format_version"] == 1
    assert (info["kind"], info["task"], info["target"]) == (
        "array", "regression", "drag"
    )
    assert info["classes"] == [] and "targets" not in info
    assert info["arrays"] == {
        "input": {"name": "x", "shape": [2, 8, 8], "channel_axis": 0,
                  "channels": ["x0", "x1"]},
        "target": None,
    }
    assert info["splits"]["train"] == {
        "file": info["splits"]["train"]["file"], "rows": 12,
        "items": "train_items.npy", "shape": [12, 2, 8, 8],
    }

    # 正解は元の単位のまま, 同じ件の入力と並ぶ
    dataset = load_dataset(tmp_path / "out")
    scale = model_inputs(tmp_path / "out")["input_scale"]
    for split in ("train", "valid", "test"):
        x, y = dataset.arrays(split)
        rows = [int(name[2:-1]) for name in dataset.frames[split]["path"]]
        assert x.dtype == y.dtype == np.float32 and y.shape == (len(rows),)
        np.testing.assert_allclose(y, arrays["drag"][rows], rtol=1e-6)
        restored = x * np.reshape(scale["scale"], (2, 1, 1)) + (
            np.reshape(scale["center"], (2, 1, 1))
        )
        np.testing.assert_allclose(restored, arrays["x"][rows], rtol=1e-4)

    # 配列の正解の鍵は None のまま
    result = model_inputs(tmp_path / "out")
    assert result["inputs"] == [
        {"name": "x", "shape": [None, 2, 8, 8], "dtype": "float32"}
    ]
    assert (result["task"], result["target"], result["outputs"]) == (
        "regression", "drag", 1
    )
    assert result["target_kind"] is None and result["target_shape"] is None


def test_wave_classes(tmp_path: Path) -> None:
    """
    3 チャンネルの波形から故障の種類を予測するデータセットを, 既定の前処理で
    書き出し, 新しい波形にも同じ前処理をかけられることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 正解の名前の列は, 設定が無くても目的変数になる
    waves = np.random.default_rng(0).normal(size=(20, 3, 64))
    names = flow_fields()["regime"]
    np.savez(tmp_path / "a.npz", x=waves, label=names)
    data = load_data(tmp_path / "a.npz")
    assert data.roles["target"] == "label"
    result = profile(data)
    recommended = result["items"]["recommended"]
    assert recommended == {
        "task": "classification", "target": "label",
        "item_steps": ITEM_STEPS,
    }
    assert len(result["target"]["classes"]) == 3
    assert "accuracy が実際より高く" in found_messages(data)["grouped_items"]
    export_dataset(data, {**recommended, "split": SPLIT}, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    x, y = dataset.arrays("train")
    assert x.shape == (12, 3, 64) and y.dtype == np.int64
    assert dataset.info["classes"] == ["laminar", "mixed", "turbulent"]
    rows = [int(name[2:-1]) for name in dataset.frames["train"]["path"]]
    assert [dataset.info["classes"][index] for index in y] == (
        names[rows].tolist()
    )
    assert model_inputs(tmp_path / "out")["outputs"] == 3

    # 入力だけのファイルを, 学習のときの設定で読む
    np.savez(tmp_path / "new.npz", x=waves)
    source = dataset.info["source"]
    new = load_data(
        tmp_path / "new.npz", source["loader"], **source["options"]
    )
    np.testing.assert_array_equal(
        dataset.transform_item(new.load_item(rows[0])), x[0]
    )


def test_several_values(tmp_path: Path) -> None:
    """
    正解の列が 2 つなら, 両方を書き出し, 出力の数が 2 になることを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    arrays = flow_fields()
    np.savez(tmp_path / "a.npz", **arrays)
    recipe = {**VALUE_RECIPE, "targets": ["drag", "lift"]}
    export_dataset(load_data(tmp_path / "a.npz"), recipe, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    assert dataset.info["targets"] == ["drag", "lift"]
    rows = [int(name[2:-1]) for name in dataset.frames["train"]["path"]]
    np.testing.assert_allclose(
        dataset.arrays("train")[1],
        np.stack([arrays["drag"], arrays["lift"]], axis=1)[rows], rtol=1e-6
    )
    assert model_inputs(tmp_path / "out")["outputs"] == 2


def test_value_beside_target_array(tmp_path: Path) -> None:
    """
    組になる正解の配列もあるファイルで, 選んだ目的変数によって, 値も配列も
    正解にできることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    arrays = flow_fields()
    path = tmp_path / "a.npz"
    np.savez(path, x=arrays["x"], y=arrays["x"], drag=arrays["drag"])
    data = load_data(path)
    items = profile(data)["items"]
    assert items["value_columns"] == ["drag"]
    assert items["recommended"]["target"] == "target"
    assert profile(data, "drag")["items"]["recommended"] == {
        "task": "regression", "target": "drag", "item_steps": ITEM_STEPS,
    }
    export_dataset(data, VALUE_RECIPE, tmp_path / "value")
    export_dataset(data, ARRAY_RECIPE, tmp_path / "array")
    info = read_info(tmp_path / "value")
    assert info["arrays"]["target"] is None
    assert not list((tmp_path / "value").glob("*_target_items.npy"))
    info = read_info(tmp_path / "array")
    assert info["arrays"]["target"]["name"] == "y"
    assert model_inputs(tmp_path / "array")["target_shape"] == [2, 8, 8]

    # 読み込みの設定で値を正解に選ぶと, 正解の配列は使わない
    data = load_data(path, target="drag")
    assert data.roles["target"] == "drag"
    assert data.source["arrays"]["target"] is None
    assert "使っていない配列 y もあります" in (
        found_messages(data)["guessed_arrays"]
    )


def test_missing_values_are_dropped(tmp_path: Path) -> None:
    """
    正解の値が欠けた件を除いて書き出し, 同じ値の件が多くても, 正解の配列の
    重なりとして数えないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    arrays = flow_fields()
    drag = np.round(arrays["drag"] / 20)
    drag[[2, 5]] = np.nan
    np.savez(tmp_path / "a.npz", x=arrays["x"], drag=drag)
    prepared = prepare(load_data(tmp_path / "a.npz"), VALUE_RECIPE)
    assert sum(len(frame) for frame in prepared.frames.values()) == 18
    assert prepared.findings == []


@pytest.mark.parametrize(("change", "message"), [
    ({"target": "regime"}, "回帰の目的変数 regime が数値ではありません"),
    ({"targets": ["drag", "regime"]}, "正解の列 regime が数値ではありません"),
    ({"targets": ["drag", "mean"]}, "選べる列: drag、lift、regime"),
    ({"target": "mean"}, "選べる列: drag、lift、regime"),
    ({"target": "path"}, "選べる列: drag、lift、regime"),
    ({"target_steps": [{"op": "align_array"}]}, "選べる列: drag、lift"),
    ({"task": "none"}, "目的変数でその列を選んでください"),
])
def test_refused_recipes(tmp_path: Path, change: dict, message: str) -> None:
    """
    数でない列の回帰, 読み込みが作った列の予測, 正解の配列が無いのに配列を
    そろえるレシピを, 直し方の分かる文で止めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: dict
        レシピの変える所
    message: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    np.savez(tmp_path / "a.npz", **flow_fields())
    data = load_data(tmp_path / "a.npz")
    with pytest.raises(ValueError, match=message):
        prepare(data, {**VALUE_RECIPE, **change})


def test_refused_values(tmp_path: Path) -> None:
    """
    件数の違う値と, 読み込みが作る列と同じ名前の値を正解に選ぶと, 黙って別の
    列を使わずに止まることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    arrays = flow_fields()
    np.savez(
        tmp_path / "a.npz", x_train=arrays["x"], y_train=arrays["drag"],
        x_test=arrays["x"][:5], y_test=arrays["drag"][:5]
    )
    with pytest.raises(ValueError, match="正解の配列 y_test は 5 件で、件数が"):
        load_data(tmp_path / "a.npz", target="y_test")
    np.savez(tmp_path / "b.npz", x=arrays["x"], mean=arrays["drag"])
    with pytest.raises(ValueError, match="配列 mean は、読み込みが作る列"):
        load_data(tmp_path / "b.npz", target="mean")


def test_told_choices(tmp_path: Path) -> None:
    """
    目的変数が決まっていないときの選び方と, 使っていない配列があることを
    伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 正解の名前でない列は推定せず, 選び方を伝える. 選べば消える
    arrays = flow_fields()
    x = arrays["x"]
    path = tmp_path / "a.npz"
    np.savez(path, x=x, drag=arrays["drag"], run=np.arange(20) // 2)
    data = load_data(path)
    items = profile(data)["items"]
    assert "target" not in data.roles
    assert items["value_columns"] == ["drag", "run"]
    assert items["recommended"] == {"item_steps": ITEM_STEPS}
    assert "選べる列: drag、run" in found_messages(data)["no_target_array"]
    assert "no_target_array" not in found_messages(data, "drag")

    # 正解に選べる配列もあれば, 両方の選び方
    np.savez(path, x=x, heat=x, flow=x, drag=arrays["drag"])
    told = found_messages(load_data(path))["no_target_array"]
    assert "選べる配列: heat、flow" in told and "選べる列: drag" in told

    # 学習用とテスト用に分けた配列は, 使っていないことを伝える
    np.savez(path, x_train=x, y_train=arrays["drag"], x_test=x[:5])
    assert "x_test は使っていません。検証用とテスト用の件は、x_train と " in (
        found_messages(load_data(path))["held_arrays"]
    )


def test_folder_values(tmp_path: Path) -> None:
    """
    1 件 1 ファイルのフォルダで, 正解の表の数の列を回帰の正解に, 文字の列を
    クラスにできることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 数は数の型に, 数にすると元に戻せない番号は文字のまま. 空は欠損
    arrays = flow_fields()
    drag = [f"{value:.4f}" for value in arrays["drag"]]
    drag[3] = ""
    long = [str(2 ** 60 + index) for index in range(20)]
    root = write_fields(tmp_path / "flow", {
        "drag": drag, "case": [f"{index:03d}" for index in range(20)],
        "serial": long, "label": arrays["regime"].tolist(),
    })
    data = load_data(root)
    assert data.frame["drag"].dtype == np.float64
    assert data.frame["case"].tolist()[:2] == ["000", "001"]
    assert data.frame["serial"].tolist() == long
    assert data.roles["target"] == "label"
    export_dataset(data, VALUE_RECIPE, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    assert sum(len(frame) for frame in dataset.frames.values()) == 19
    rows = [int(name[7:11]) for name in dataset.frames["train"]["path"]]
    np.testing.assert_allclose(
        dataset.arrays("train")[1], arrays["drag"][rows], atol=1e-4
    )
    assert model_inputs(tmp_path / "out")["target_shape"] is None

    # 設定で選んだ列と, 正解の配列の列と同じ名前の target
    assert load_data(root, target="drag").roles["target"] == "drag"
    root = write_fields(tmp_path / "named", {"target": drag})
    data = load_data(root)
    assert data.roles["target"] == "target"
    assert profile(data)["target"] is not None
    recipe = {**VALUE_RECIPE, "target": "target"}
    export_dataset(data, recipe, tmp_path / "named_out")
    assert read_info(tmp_path / "named_out")["arrays"]["target"] is None

    # 1 つの値だけの .npy を並べた正解は, 正解の表への書き方を伝える
    root = write_fields(tmp_path / "files", {"run": drag}, arrays["drag"])
    with pytest.raises(ValueError, match="metadata.csv に、入力の場所の列"):
        load_data(root)


def test_paired_folder_is_unchanged(tmp_path: Path) -> None:
    """
    組になる正解の配列があるフォルダでは, 正解の表の数の列を文字のまま書き
    出し, グループの分割も文字の値で決めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 患者の番号は 1 から 10 で, 2 件ずつ
    patients = [index // 2 + 1 for index in range(20)]
    root = write_fields(
        tmp_path / "scan", {"patient": patients}, flow_fields()["x"]
    )
    data = load_data(root)
    assert data.frame["patient"].tolist() == [str(name) for name in patients]
    assert profile(data)["items"]["recommended"] == {
        "task": "regression", "target": "target", "item_steps": ITEM_STEPS,
        "target_steps": [{"op": "align_array"}],
    }
    split = {**SPLIT, "method": "group", "column": "patient"}
    recipe = {**ARRAY_RECIPE, "split": split}
    kept = pd.concat(list(prepare(data, recipe).frames.values()))["patient"]
    assert sorted(kept) == sorted(str(name) for name in patients)
    export_dataset(data, recipe, tmp_path / "out")
    assert read_info(tmp_path / "out")["arrays"]["target"]["name"] == (
        "targets"
    )


def test_several_values_of_images(tmp_path: Path) -> None:
    """
    画像でも, 正解の列を 2 つ選ぶと両方を書き出し, 1 つなら説明に targets を
    書かないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 明るさと, 画像ごとの 2 つの数
    images = pytest.importorskip("PIL.Image")
    root = tmp_path / "photos"
    root.mkdir()
    lines = ["file_name,width_mm,depth_mm"]
    for index in range(10):
        pixels = np.full((8, 8, 3), 20 * index, dtype=np.uint8)
        images.fromarray(pixels).save(root / f"{index}.png")
        lines.append(f"{index}.png,{index}.5,{index * 2}.5")
    (root / "metadata.csv").write_text("\n".join(lines), "utf-8")
    data = load_data(root)
    names = ["width_mm", "depth_mm"]
    recipe = {
        "task": "regression", "target": "width_mm", "split": SPLIT,
        "steps": [{"op": "cast", "columns": names, "to": "float"}],
        "item_steps": [{"op": "resize", "height": 8, "width": 8}],
    }
    export_dataset(data, {**recipe, "targets": names}, tmp_path / "both")
    dataset = load_dataset(tmp_path / "both")
    assert dataset.info["targets"] == names
    rows = [int(name[0]) for name in dataset.frames["train"]["path"]]
    np.testing.assert_allclose(
        dataset.arrays("train")[1],
        [[row + 0.5, row * 2 + 0.5] for row in rows]
    )
    assert model_inputs(tmp_path / "both")["outputs"] == 2

    # 正解が 1 つなら, 今までと同じ形
    export_dataset(data, recipe, tmp_path / "one")
    assert "targets" not in read_info(tmp_path / "one")
    assert load_dataset(tmp_path / "one").arrays("train")[1].ndim == 1
    assert model_inputs(tmp_path / "one")["outputs"] == 1
