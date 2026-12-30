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
from ml_eda.arrays import MISSING_TEXTS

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

    # 1 つの値だけの .npy を並べた正解は, フォルダの名前の列. 表の列も残る
    root = write_fields(tmp_path / "files", {"run": drag}, arrays["drag"])
    data = load_data(root)
    assert data.roles["target"] == "targets"
    np.testing.assert_allclose(data.frame["targets"], arrays["drag"])
    assert data.frame["run"].isna().sum() == 1

    # 複素数の値は表の列にできないので, 今までどおり配列の正解
    root = write_fields(tmp_path / "phase", {"run": drag},
                        arrays["drag"] * 1j)
    assert load_data(root).roles["target"] == "target"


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


def test_named_columns_stay_groups(tmp_path: Path) -> None:
    """
    目的の列のほかは, 正解によくある名前の列でも, グループの列に選べることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 配列から配列の課題では, 名前によらず全て選べる
    arrays = flow_fields()
    runs = np.arange(20) // 2
    path = tmp_path / "a.npz"
    np.savez(path, x=arrays["x"], y=arrays["x"], tag=runs, label=runs // 2)
    data = load_data(path)
    assert profile(data)["items"]["groups"] == ["tag", "label"]
    assert "選べる列: tag、label" in found_messages(data)["grouped_items"]

    # 値を当てる課題では, 分析で選んだ列だけを除く
    np.savez(path, x=arrays["x"], drag=arrays["drag"], category=runs)
    data = load_data(path)
    assert profile(data)["items"]["groups"] == []
    assert profile(data, "drag")["items"]["groups"] == ["category"]


def test_undecided_places(tmp_path: Path) -> None:
    """
    正解の配列の場所の列が 2 つあって決められないフォルダでは, 値の列を
    黙って正解にせず, 選び方を伝え, 場所の列は値の正解に出さないことを確認
    する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 同じ配列を, 速度と圧力の正解として 2 つのフォルダに置く
    arrays = flow_fields()
    columns: dict[str, list] = {"label": arrays["regime"].tolist()}
    for name in ("velocity", "pressure"):
        (tmp_path / "flow" / name).mkdir(parents=True)
        columns[name] = [f"{name}/{index:04d}.npy" for index in range(20)]
        for place, value in zip(columns[name], arrays["x"]):
            np.save(tmp_path / "flow" / place, value)
    root = write_fields(tmp_path / "flow", columns)
    data = load_data(root)
    assert "target" not in data.roles
    items = profile(data)["items"]
    assert items["value_columns"] == ["label"]
    assert items["recommended"] == {"item_steps": ITEM_STEPS}
    found = [item for item in profile(data)["findings"]
             if item["code"] == "no_target_array"]
    assert [item["severity"] for item in found] == ["warning"]
    assert "選べる配列: velocity、pressure" in found[0]["message"]
    assert "選べる列: label" in found[0]["message"]

    # 場所の列を分類の正解にするレシピは, ファイルの名前がクラスになるので
    # 止める
    recipe = {**VALUE_RECIPE, "task": "classification", "target": "velocity"}
    with pytest.raises(ValueError, match="正解にする配列を決められません"):
        prepare(data, recipe)

    # 設定で選べば, 配列も値も正解になる
    data = load_data(root, target="velocity")
    assert data.source["arrays"]["target"]["name"] == "velocity"
    assert profile(data)["items"]["value_columns"] == ["label"]
    assert load_data(root, target="label").roles["target"] == "label"


def test_paired_folder_numbers(tmp_path: Path) -> None:
    """
    正解の配列があるフォルダで, 文字で読んだ数の列を目的変数に選ぶと, 小数に
    変えて回帰にする前処理を勧め, そのまま書き出せることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    arrays = flow_fields()
    drag = [f"{value:.4f}" for value in arrays["drag"]]
    drag[3] = "N/A"
    root = write_fields(
        tmp_path / "flow", {
            "drag": drag, "kind": [index % 3 for index in range(20)],
            "regime": arrays["regime"].tolist(),
        }, arrays["x"]
    )
    data = load_data(root)
    assert data.frame["drag"].tolist() == drag
    recommended = profile(data, "drag")["items"]["recommended"]
    assert recommended == {
        "task": "regression", "target": "drag", "item_steps": ITEM_STEPS,
        "steps": [{"op": "cast", "columns": ["drag"], "to": "float"}],
    }
    export_dataset(data, {**recommended, "split": SPLIT}, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    assert sum(len(frame) for frame in dataset.frames.values()) == 19
    rows = [int(name[7:11]) for name in dataset.frames["train"]["path"]]
    np.testing.assert_allclose(
        dataset.arrays("train")[1], arrays["drag"][rows], atol=1e-4
    )

    # 欠けた件を残すと, 1 件が正解の無い分割に入る
    split = {**SPLIT, "unlabeled": "keep"}
    frames = prepare(data, {**recommended, "split": split}).frames
    assert len(frames["unlabeled"]) == 1

    # 種類の少ない番号と文字は, 分類のまま
    for name in ("kind", "regime"):
        assert profile(data, name)["items"]["recommended"] == {
            "task": "classification", "target": name,
            "item_steps": ITEM_STEPS,
        }


def test_paired_folder_is_analyzed_by_number(tmp_path: Path) -> None:
    """
    正解の配列があるフォルダでも, 数の列を正解に選ぶと, 分析の結果が, 正解の配
    列が無いフォルダと同じになり, 勧める前処理とそろうことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    arrays = flow_fields()
    drag = [f"{value:.4f}" for value in arrays["drag"]]
    columns: dict[str, list] = {
        "drag": drag, "lost": ["", "N/A", *drag[2:]],
        "kind": [index % 3 for index in range(20)],
        "code": [f"{index // 2:03d}" for index in range(20)],
        "regime": ["", *arrays["regime"].tolist()[1:]],
    }
    paired = load_data(write_fields(tmp_path / "a", columns, arrays["x"]))
    alone = load_data(write_fields(tmp_path / "b", columns))
    kept = paired.frame.copy()
    expected = {"drag": ("regression", 0), "lost": ("regression", 2),
                "kind": ("classification", 0), "code": ("classification", 0),
                "regime": ("classification", 1)}
    for name, (task, missing) in expected.items():
        results = [profile(data, name) for data in (paired, alone)]
        for result in results:
            assert result["target"]["task"] == task
            assert result["items"]["recommended"]["task"] == task
            found = [item["message"] for item in result["findings"]
                     if item["code"] == "target_missing"]
            assert [f"欠損が {missing} 件" in text for text in found] == (
                [True] if missing else []
            )
        assert results[0]["columns"][name] == results[1]["columns"][name]

    # 書き出す行は, 文字のまま変えない
    pd.testing.assert_frame_equal(paired.frame, kept)


def test_missing_texts(tmp_path: Path) -> None:
    """
    正解の表の数の列に混ざった NaN や N/A を, 表の CSV と同じく欠損として
    読むことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 欠損の書き方の全てを 1 件ずつ混ぜる. 表の CSV の読み方との比べ
    count = len(MISSING_TEXTS)
    numbers = [f"{value:.4f}" for value in flow_fields(2 * count)["drag"]]
    mixed = [*MISSING_TEXTS, *numbers[count:]]
    root = write_fields(tmp_path / "flow", {
        "drag": mixed, "note": ["なし", *mixed[1:]],
    })
    frame = load_data(root).frame
    table = load_data(root / "metadata.csv").frame
    assert frame["drag"].dtype == table["drag"].dtype == np.float64
    assert frame["drag"].isna().sum() == count
    np.testing.assert_array_equal(frame["drag"], table["drag"])

    # 数でない値もある列は, 文字のまま
    assert frame["note"].tolist()[:3] == ["なし", *mixed[1:3]]


@pytest.mark.parametrize(("texts", "kept"), [
    # 小数の番号. 1.10 を数にすると 1.1 と同じクラスになる
    (["1.1", "1.10", "1.2"], True),
    # 桁のそろった測定値と, 小数点の後の桁が違うだけの整数
    (["0.50", "0.25", "1.00"], False),
    (["1", "1.0", "2"], False),
])
def test_decimal_codes(
    tmp_path: Path, texts: list[str], kept: bool
) -> None:
    """
    数にすると違う番号が同じ値になる列は文字のまま, 小数の測定値の列は数と
    して読むことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    texts: list[str]
        繰り返す値
    kept: bool
        文字のままにするか

    Returns
    ----------
    None
    """
    values = [texts[index % 3] for index in range(20)]
    data = load_data(write_fields(tmp_path / "flow", {"label": values}))
    assert (data.frame["label"].tolist() == values) == kept
    assert pd.api.types.is_numeric_dtype(data.frame["label"]) != kept
    if kept:
        recommended = profile(data)["items"]["recommended"]
        export_dataset(
            data, {**recommended, "split": SPLIT}, tmp_path / "out"
        )
        assert read_info(tmp_path / "out")["classes"] == texts

    # 件ごとに違う測定値なら, 0.5 と 0.50 が混ざっていても数
    values = ["0.5", "0.50", *(f"{index}.5" for index in range(1, 19))]
    data = load_data(write_fields(tmp_path / "dose", {"label": values}))
    assert profile(data)["items"]["recommended"]["task"] == "regression"


def test_told_target_name(tmp_path: Path) -> None:
    """
    正解を名前から決めたときは, ほかの列も選べることを伝え, 設定か分析で
    選んだときは, 名前から決めたと伝えないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    arrays = flow_fields()
    x, labels = arrays["x"], arrays["regime"]
    path = tmp_path / "a.npz"
    np.savez(path, x=x, mask=x, label=labels, drag=arrays["drag"])
    told = found_messages(load_data(path))
    assert told["named_target"] == (
        "列の名前から、正解は label として読みました。ほかの列 (drag) を予測"
        "する場合は、目的変数で選び直してください。"
    )
    assert "正解は label として読みました" in told["guessed_arrays"]
    for told in (
        found_messages(load_data(path), "drag"),
        found_messages(load_data(path, target="drag")),
    ):
        assert "named_target" not in told
        assert "入力は x として読みました" in told["guessed_arrays"]
        assert "使っていない配列 mask もあります" in told["guessed_arrays"]

    # フォルダも同じ. 選べる列が 1 つなら, 伝えることは無い
    root = write_fields(tmp_path / "both", {
        "label": labels.tolist(), "drag": arrays["drag"].tolist(),
    })
    assert "(drag)" in found_messages(load_data(root))["named_target"]
    root = write_fields(tmp_path / "one", {"label": labels.tolist()})
    assert "named_target" not in found_messages(load_data(root))

    # 設定で選んだ正解が無ければ, ほかの列を名前で選ばない
    data = load_data(path, target="lift")
    assert "target" not in data.roles
    assert "選んだ正解の配列 lift がありません" in (
        found_messages(data)["no_target_array"]
    )


@pytest.mark.parametrize("target", ["label", "drag"])
def test_new_file_beside_mask(tmp_path: Path, target: str) -> None:
    """
    値の正解の名前を読み込みの設定に残し, 正解の無い新しいファイルで, 使って
    いない配列を正解と取り違えないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    target: str
        目的変数 (名前から決まる列か, 分析で選ぶ列)

    Returns
    ----------
    None
    """
    # 使っていない配列には NaN がある
    arrays = flow_fields()
    mask = np.where(arrays["x"] > 8, np.nan, arrays["x"])
    named = {"label": arrays["regime"], "drag": arrays["drag"]}
    np.savez(tmp_path / "a.npz", x=arrays["x"], mask=mask, **named)
    data = load_data(tmp_path / "a.npz")
    recommended = profile(data, target)["items"]["recommended"]
    export_dataset(data, {**recommended, "split": SPLIT}, tmp_path / "out")
    source = read_info(tmp_path / "out")["source"]
    assert source["options"] == {"input": "x", "target": target}
    np.savez(tmp_path / "new.npz", x=arrays["x"], mask=mask)
    new = load_data(
        tmp_path / "new.npz", source["loader"], **source["options"]
    )
    assert new.roles == {"path": "path"}
    np.testing.assert_array_equal(new.load_item(0), arrays["x"][0])


def test_told_target_folder(tmp_path: Path) -> None:
    """
    値の列だけのフォルダで, 値の列の選び方と, 正解の配列の置き方の両方を
    伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write_fields(
        tmp_path / "flow", {"run": [index // 2 for index in range(20)]}
    )
    found = [item for item in profile(load_data(root))["findings"]
             if item["code"] == "no_target_array"]
    assert [item["severity"] for item in found] == ["info"]
    assert "選べる列: run" in found[0]["message"]
    assert "targets のフォルダに入力 (inputs) と同じファイル名で" in (
        found[0]["message"]
    )


def test_blank_classes(tmp_path: Path) -> None:
    """
    .npz の文字の正解の空の値を, 空の名前のクラスにせず, 欠損として除くことを
    確認する関数. 正解の配列があれば, 書き出す表を変えない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    arrays = flow_fields()
    names = arrays["regime"].copy()
    names[[1, 4]] = ["", " "]
    path = tmp_path / "a.npz"
    np.savez(path, x=arrays["x"], label=names)
    data = load_data(path)
    recommended = profile(data)["items"]["recommended"]
    prepared = prepare(data, {**recommended, "split": SPLIT})
    assert prepared.classes == ["laminar", "mixed", "turbulent"]
    assert sum(len(frame) for frame in prepared.frames.values()) == 18
    np.savez(path, x=arrays["x"], y=arrays["x"], label=names)
    data = load_data(path)
    assert data.frame["label"].tolist() == names.tolist()

    # 値の列を正解に選べば, 正解の配列があっても除く
    recipe = {**VALUE_RECIPE, "task": "classification", "target": "label"}
    assert prepare(data, recipe).classes == prepared.classes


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
