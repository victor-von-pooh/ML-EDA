"""
数値の配列 (1 件が決まった形の数値の配列) の読み込み, 分析, 前処理, 書き出しの
テスト
"""
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import yaml

from ml_eda import (
    align_target_array, arrays, check_place, describe_item_steps, detect,
    export_dataset, load_data, load_dataset, load_recipe, model_inputs,
    original_axes, prepare, preview_items, profile
)
from ml_eda.arrayprep import (
    array_item, channels_first, fit_standardize_array, standardize_array
)

# 既定の前処理のレシピ (学習用 60%, 検証用 20%, テスト用 20%)
RECIPE = {
    "task": "regression", "target": "target",
    "item_steps": [{"op": "standardize_array"}],
    "target_steps": [{"op": "align_array"}],
    "split": {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0},
}

# 段階の間の約束の, 説明の arrays (32x32 の温度の場から温度の場)
ARRAYS = {
    "input": {"name": "x", "shape": [1, 32, 32], "channel_axis": None,
              "channels": ["x"]},
    "target": {"name": "y", "shape": [1, 32, 32], "channel_axis": None,
               "channels": ["y"]},
}


def heat_fields(
    count: int = 200, size: int = 32, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """
    熱が広がる計算の, 初めの温度と後の温度の場を作る関数

    端で熱の出入りが無い境界なので, 場は縦と横の余弦の波の和で表せる. 後の
    場は, 波の数 k の波を exp(-0.15 k^2) 倍にしたもの

    Parameters
    ----------
    count: int = 200
        件数
    size: int = 32
        縦と横の点の数
    seed: int = 0
        波の強さを決める乱数のシード

    Returns
    ----------
    fields: tuple[np.ndarray, np.ndarray]
        (件数, 縦, 横) の初めの温度と後の温度 (K)
    """
    # 波の数 1 から 4 の縦と横の波. 強さは波の数に反比例
    rng = np.random.default_rng(seed)
    waves = np.arange(1, 5)
    places = (np.arange(size) + 0.5) / size
    basis = np.cos(np.pi * waves[:, None] * places)
    rows, columns = rng.normal(size=(2, count, 4)) / waves
    decay = np.exp(-0.15 * waves ** 2)
    before, after = (
        (rows * scale @ basis)[:, :, None]
        + (columns * scale @ basis)[:, None, :]
        for scale in (np.ones(4), decay)
    )
    fields = (300 + 20 * before, 300 + 20 * after)

    return fields


def write_pair(
    path: Path, x: np.ndarray, y: Optional[np.ndarray] = None, **more: Any
) -> Path:
    """
    入力 x と正解 y の配列を .npz に書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    x: np.ndarray
        入力の配列
    y: Optional[np.ndarray] = None
        正解の配列 (None なら書かない)
    **more: Any
        足す配列

    Returns
    ----------
    path: Path
        書いたファイル
    """
    # 正解の無いファイルも作れるように, ある配列だけ
    given = {"x": x, **({} if y is None else {"y": y}), **more}
    np.savez(path, **given)

    return path


def write_folder(root: Path, name: str, values: np.ndarray) -> list[str]:
    """
    1 件 1 ファイルの .npy をフォルダに書く関数

    Parameters
    ----------
    root: Path
        データのフォルダ
    name: str
        中のフォルダの名前
    values: np.ndarray
        (件数, ...) の配列

    Returns
    ----------
    places: list[str]
        データのフォルダからの場所
    """
    # 0000.npy から件の順
    (root / name).mkdir(parents=True, exist_ok=True)
    places = [f"{name}/{index:04d}.npy" for index in range(len(values))]
    for place, value in zip(places, values):
        np.save(root / place, value)

    return places


def codes(data: Any) -> list[str]:
    """
    分析の気付きのコードを並べる関数

    Parameters
    ----------
    data: Any
        読み込んだデータ

    Returns
    ----------
    found: list[str]
        コードの並び
    """
    found = [item["code"] for item in profile(data)["findings"]]

    return found


def messages(data: Any) -> dict[str, str]:
    """
    分析の気付きの文を, コードごとにまとめる関数

    Parameters
    ----------
    data: Any
        読み込んだデータ

    Returns
    ----------
    found: dict[str, str]
        コードから文 (同じコードの文はつなぐ)
    """
    found: dict[str, str] = {}
    for item in profile(data)["findings"]:
        found[item["code"]] = found.get(item["code"], "") + item["message"]

    return found


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    全ての件と位置での RMSE を求める関数

    Parameters
    ----------
    actual: np.ndarray
        正解
    predicted: np.ndarray
        予測

    Returns
    ----------
    value: float
        RMSE
    """
    difference = np.asarray(actual, dtype=np.float64) - predicted
    value = float(np.sqrt((difference ** 2).mean()))

    return value


def test_contract(tmp_path: Path) -> None:
    """
    書き出した説明の arrays と model_inputs が, 段階の間の約束の形と一致する
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 300 と 20 に標準化の値が決まる配列 (320 と 280 が半分ずつ)
    x = np.where(np.arange(32 * 32).reshape(32, 32) % 2, 320.0, 280.0)
    x = np.broadcast_to(x, (10, 32, 32))
    data = load_data(write_pair(tmp_path / "a.npz", x, x + 1))
    export_dataset(data, RECIPE, tmp_path / "out")
    info = yaml.safe_load((tmp_path / "out/dataset.yaml").read_text("utf-8"))
    assert info["format_version"] == 1
    assert (info["kind"], info["task"], info["target"]) == (
        "array", "regression", "target"
    )
    assert info["arrays"] == ARRAYS
    assert info["splits"]["train"] == {
        "file": info["splits"]["train"]["file"], "rows": 6,
        "items": "train_items.npy", "shape": [6, 1, 32, 32],
        "target_items": "train_target_items.npy",
        "target_shape": [6, 1, 32, 32],
    }

    # 説明の arrays と同じものを source に二重に書かない
    assert not {"arrays", "array_choice", "path"} & set(info["source"])
    assert info["source"]["loader"] == "array_file"

    # 他の種類と同じ鍵に, 正解の形と入力の標準化の値を足した辞書
    result = json.loads(json.dumps(model_inputs(tmp_path / "out")))
    assert result == {
        "inputs": [
            {"name": "x", "shape": [None, 1, 32, 32], "dtype": "float32"}
        ],
        "task": "regression", "target": "target", "classes": None,
        "target_kind": "array", "target_tokenizer": None,
        "target_sequence": None, "target_segments": None, "outputs": 1,
        "target_shape": [1, 32, 32],
        "input_scale": {"center": [300.0], "scale": [20.0]},
    }

    # 標準化しなければ input_scale は None
    export_dataset(data, {**RECIPE, "item_steps": []}, tmp_path / "raw")
    assert model_inputs(tmp_path / "raw")["input_scale"] is None


def test_heat_baselines(tmp_path: Path) -> None:
    """
    熱が広がる見本を書き出し, 正解が元の単位のままで, 平均を返す相手と
    入力をそのまま返す相手の RMSE が見込みの範囲に入ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    x, y = heat_fields()
    data = load_data(write_pair(tmp_path / "heat.npz", x, y))
    recipe = {**RECIPE, **profile(data)["items"]["recommended"]}
    export_dataset(data, recipe, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    inputs, targets = dataset.arrays("train")
    assert inputs.shape == targets.shape == (120, 1, 32, 32)
    assert inputs.dtype == targets.dtype == np.float32
    assert abs(inputs.mean()) < 1e-3 and abs(inputs.std() - 1) < 1e-3

    # 正解は標準化しない (300 K の周り)
    test_inputs, test_targets = dataset.arrays("test")
    assert abs(test_targets.mean() - 300) < 5
    scale = model_inputs(tmp_path / "out")["input_scale"]
    restored = test_inputs * scale["scale"][0] + scale["center"][0]
    average = rmse(test_targets, targets.mean(dtype=np.float64))
    identity = rmse(test_targets, restored)
    assert 12 < average < 22 and 5 < identity < 11
    assert identity < average


def test_units_and_last_axis(tmp_path: Path) -> None:
    """
    単位の違う 2 チャンネルをチャンネルごとに標準化し, 最後の軸が
    チャンネルの正解を元の並びに戻せることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 300 K の周りの温度と 0.01 m/s の流れ
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(20, 16, 12, 2))
    x = noise * [5.0, 0.01] + [300.0, 0.0]
    data = load_data(write_pair(tmp_path / "a.npz", x, x[..., ::-1]))
    sides = data.source["arrays"]
    assert sides["input"]["shape"] == [2, 16, 12]
    assert sides["input"]["channel_axis"] == -1
    assert sides["input"]["channels"] == ["x0", "x1"]
    assert "channel_axis" in codes(data)

    # 入力は (チャンネル, 空間...) で, どちらのチャンネルも同じ大きさに
    export_dataset(data, RECIPE, tmp_path / "out")
    inputs, targets = load_dataset(tmp_path / "out").arrays("train")
    assert inputs.shape == (12, 2, 16, 12)
    np.testing.assert_allclose(inputs.std(axis=(0, 2, 3)), 1, atol=1e-3)
    np.testing.assert_allclose(inputs.mean(axis=(0, 2, 3)), 0, atol=1e-3)
    result = model_inputs(tmp_path / "out")
    assert result["outputs"] == 2 and result["target_shape"] == [2, 16, 12]
    assert result["input_scale"]["scale"][1] == pytest.approx(0.01, rel=0.1)

    # 正解の 1 件を, 元のファイルの並びに戻す
    frame = load_dataset(tmp_path / "out").frames["train"]
    row = int(frame["target"].iloc[0].split("[")[1][:-1])
    np.testing.assert_array_equal(
        original_axes(targets[0], -1), x[row, ..., ::-1].astype(np.float32)
    )


def test_small_scale_is_kept() -> None:
    """
    とても小さな値や, 平均に比べて小さな揺れの標準偏差を丸めず, 全て同じ
    値のチャンネルは 1 で割ることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(30, 1, 64))
    items = np.concatenate([
        noise * 1e-9, 101325 + noise, np.full_like(noise, 7.0)
    ], axis=1)
    state = fit_standardize_array(list(items), {})
    np.testing.assert_allclose(
        state["scale"], [noise.std() * 1e-9, noise.std(), 1.0], rtol=1e-6
    )
    result = standardize_array(items[0], {}, state)
    np.testing.assert_allclose(result[0], result[1], atol=1e-4)
    assert (result[2] == 0).all() and result.dtype == np.float32

    # チャンネルの数の違う配列は止める
    with pytest.raises(ValueError, match="チャンネルの数 2 が"):
        standardize_array(items[0][:2], {}, state)


@pytest.mark.parametrize(("shape", "axis"), [
    ((64,), None), ((32, 32), None), ((16, 16, 16), None),
    ((3, 32, 32), 0), ((32, 32, 3), -1), ((1, 32), 0), ((32, 1), -1),
    ((2, 8, 8, 8), 0), ((8, 8, 8, 2), -1), ((4, 6), None),
])
def test_guess_channel_axis(shape: tuple, axis: Optional[int]) -> None:
    """
    1 件の形からチャンネルの軸を推定し, (チャンネル, 空間...) にした配列を
    元の並びに戻せることを確認する関数

    Parameters
    ----------
    shape: tuple
        1 件の形
    axis: Optional[int]
        推定するチャンネルの軸

    Returns
    ----------
    None
    """
    assert arrays.guess_channel_axis(shape) == axis
    item = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    moved = channels_first(item, axis)
    side = arrays.describe_side("x", shape, None, "input_axis")
    assert list(moved.shape) == side["shape"]
    np.testing.assert_array_equal(original_axes(moved, axis), item)


def test_axis_options(tmp_path: Path) -> None:
    """
    チャンネルの軸の推定を設定で上書きできることと, 合わない設定を止める
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 4x32x32 は 4 チャンネルと推定するが, 奥行き 4 の空間とも読める
    x = np.random.default_rng(0).normal(size=(10, 4, 32, 32))
    path = write_pair(tmp_path / "a.npz", x, x[:, 0])
    assert load_data(path).source["arrays"]["input"]["channel_axis"] == 0
    data = load_data(path, input_axis="none")
    assert data.source["arrays"]["input"]["shape"] == [1, 4, 32, 32]
    found = messages(data)
    assert "space_3d" in found and "入力" not in found["channel_axis"]
    data = load_data(path, input_axis="last", target_axis="first")
    assert data.source["arrays"]["input"]["shape"] == [32, 4, 32]
    assert data.source["arrays"]["target"]["shape"] == [32, 32]

    # 知らない値と, 空間の軸の数が 1 から 3 でない件
    with pytest.raises(ValueError, match="none, first, last のどれか"):
        load_data(path, input_axis="middle")
    write_pair(tmp_path / "b.npz", np.zeros((5, 2, 3, 4, 5, 6)), x[:5])
    with pytest.raises(ValueError, match="1 次元から 3 次元まで"):
        load_data(tmp_path / "b.npz")


def test_choose_arrays(tmp_path: Path) -> None:
    """
    入力と正解の配列を, 名前, 設定, 件数の順に決めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 名前から決まらなければ並びの順と件数で決め, 気付きで伝える
    a = np.random.default_rng(0).normal(size=(10, 16, 16))
    np.savez(tmp_path / "a.npz", density=a, speed=a + 1, axis=np.arange(16))
    data = load_data(tmp_path / "a.npz")
    items = profile(data)["items"]
    assert items["input"]["name"] == "density"
    assert items["target"]["name"] == "speed"
    assert items["candidates"] == ["density", "speed"]
    assert "guessed_arrays" in codes(data)

    # 設定で選んだ配列
    data = load_data(tmp_path / "a.npz", input="speed", target="density")
    assert data.source["arrays"]["input"]["name"] == "speed"
    assert "guessed_arrays" not in codes(data)
    with pytest.raises(ValueError, match="配列 heat がありません"):
        load_data(tmp_path / "a.npz", input="heat")
    with pytest.raises(ValueError, match="同じ配列 speed を選んで"):
        load_data(tmp_path / "a.npz", input="speed", target="speed")

    # 件と同じ長さでない 1 次元の配列は列にしない
    assert "axis" not in data.frame.columns

    # 件の軸の無い 1 つの数は入力にできない. 使える配列が無ければ, 選び直し
    # でなく保存のし直し方を伝える
    np.savez(tmp_path / "b.npz", heat=a, dt=np.array(0.1))
    with pytest.raises(ValueError, match="dt は 1 つの数で、件の軸がありま"):
        load_data(tmp_path / "b.npz", "array_file", input="dt")
    np.savez(tmp_path / "c.npz", dt=np.array(0.1))
    with pytest.raises(ValueError, match="使える数値の配列がありません"):
        load_data(tmp_path / "c.npz", "array_file", input="heat")


def test_no_target(tmp_path: Path) -> None:
    """
    正解の配列が決まらないデータは, 読み込みと分析はでき, 予測する課題の
    書き出しは次にすることの分かる文で止まることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 入力だけのファイル
    a = np.random.default_rng(0).normal(size=(10, 16, 16))
    data = load_data(write_pair(tmp_path / "x.npz", a))
    assert data.source["arrays"]["target"] is None
    assert "target" not in data.roles and data.file_loader is None
    items = profile(data)["items"]
    recipe = {"item_steps": [{"op": "standardize_array"}]}
    assert items["target"] is None and items["recommended"] == recipe
    assert "no_target_array" in codes(data)
    recipe["task"] = "regression"
    with pytest.raises(ValueError, match="正解の配列をファイルに足して"):
        prepare(data, recipe)

    # 候補が 2 つ残って決められないときは, 選べる配列の名前を挙げる
    write_pair(tmp_path / "c.npz", a, heat=a, flow=a)
    with pytest.raises(
        ValueError, match=(
            r"選べる配列: heat、flow\).*予測する課題なら、.*正解の配列を選んで"
        )
    ):
        prepare(load_data(tmp_path / "c.npz"), recipe)

    # 正解の無いファイルも, 学習と同じ設定で読める (推論の入力のため)
    data = load_data(tmp_path / "x.npz", input="x", target="y")
    assert data.load_item(3).shape == (1, 16, 16)
    with pytest.raises(ValueError, match="選んだ正解の配列 y がありません"):
        prepare(data, recipe)


def test_recipe_must_align(tmp_path: Path) -> None:
    """
    正解の配列をそろえないレシピ, 1 件に 1 つの値の列に align_array を置いた
    レシピ, 数値の配列でないデータでの align_array を止めることを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 正解の配列と, 1 件に 1 つの値の両方の置き方を伝える
    a = np.random.default_rng(0).normal(size=(10, 16, 16))
    data = load_data(write_pair(tmp_path / "a.npz", a, a, load=a[:, 0, 0]))
    for recipe in (
        {**RECIPE, "target_steps": []}, {**RECIPE, "target": "load"}
    ):
        with pytest.raises(
            ValueError, match=r"目的変数を列 target にし.*選べる列: load\)"
        ):
            prepare(data, recipe)

    # 回帰でないレシピ, 2 つの標準化, 表のデータ
    with pytest.raises(ValueError, match="回帰 .* のレシピだけ"):
        load_recipe({**RECIPE, "task": "none"})
    twice = {**RECIPE, "item_steps": RECIPE["item_steps"] * 2}
    with pytest.raises(ValueError, match="1 つだけ置いて"):
        prepare(data, twice)
    (tmp_path / "t.csv").write_text("a,target\n1,2\n2,3\n3,4\n")
    table = {**RECIPE, "item_steps": []}
    with pytest.raises(ValueError, match="数値の配列のデータだけ"):
        prepare(load_data(tmp_path / "t.csv", kind="table"), table)


def test_group_split(tmp_path: Path) -> None:
    """
    .npz の 1 次元の配列を列として読み, その列で同じ計算の件を同じ分割に
    入れられることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 つの計算から 5 件ずつ
    a = np.random.default_rng(0).normal(size=(50, 16, 16))
    run = np.repeat([f"計算{index}" for index in range(10)], 5)
    data = load_data(write_pair(
        tmp_path / "a.npz", a, a, run=run, note=np.array(["同じ"] * 50)
    ))
    result = profile(data)
    assert result["items"]["groups"] == ["run"]
    message = next(item["message"] for item in result["findings"]
                   if item["code"] == "grouped_items")
    assert "同じ計算や同じ対象から取った件はありますか。" in message
    assert "選べる列: run" in message

    # 分割ごとの計算に重なりが無い
    split = {**RECIPE["split"], "method": "group", "column": "run"}
    prepared = prepare(data, {**RECIPE, "split": split})
    runs = [set(frame["run"]) for frame in prepared.frames.values()]
    assert len(runs) == 3 and sum(map(len, runs)) == 10

    # 読み込みが作る列と同じ名前の配列は止める
    write_pair(tmp_path / "b.npz", a, a, mean=np.arange(50))
    with pytest.raises(ValueError, match="配列 mean は、読み込みが作る列"):
        load_data(tmp_path / "b.npz")


def refused_arrays() -> dict[str, tuple[dict, str]]:
    """
    断る .npz の中身と, エラーの文にある言葉の組を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    cases: dict[str, tuple[dict, str]]
        場合の名前から, 配列の辞書と文の一部 (正規表現)
    """
    good = np.random.default_rng(0).normal(size=(10, 16, 16))
    broken = good.copy()
    broken[3, 2, 2] = np.nan
    endless = good.copy()
    endless[[4, 6], 0, 0] = np.inf
    ragged = np.empty(10, dtype=object)
    ragged[:] = [np.zeros((4, 4 + index)) for index in range(10)]
    cases = {
        "件数": ({"x": good, "y": good[:8]},
                 r"10 件.*8 件で、件数が違います \(x\[8\] から後"),
        "NaN": ({"x": broken, "y": good}, r"1 件あります \(例: x\[3\]\)"),
        "無限大": ({"x": good, "y": endless},
                   r"2 件あります \(例: y\[4\]、y\[6\]\)"),
        "float32 に収まらない値": (
            {"x": good, "y": good * 1e300},
            r"float32 で表せない件が 10 件あります \(例: y\[0\]、.*単位を変える"
        ),
        "object 型": ({"x": ragged, "y": good},
                      "配列 x は Python のオブジェクトの配列.*同じ大きさに"),
        "文字": ({"x": good.astype(str), "y": good},
                 "配列 x は数値の配列ではない"),
        "0 件": ({"x": good[:0], "y": good[:0]}, "件がありません"),
        "長さ 0 の軸": ({"x": good[:, :0], "y": good}, "長さが 0 の軸"),
        "1 次元だけ": ({"a": np.arange(10), "b": np.arange(10)},
                       "2 次元以上"),
        "float32 に収まらない負の値": (
            {"x": -1e300 * np.abs(good), "y": good},
            "float32 で表せない件が 10 件"
        ),
        "件数と他の候補": ({"x": good[:8], "y": good, "u": good},
                           r"件数が違います.*選べる配列: x、y、u\)"),
    }

    return cases


@pytest.mark.parametrize("case", list(refused_arrays()))
def test_refused_files(tmp_path: Path, case: str) -> None:
    """
    読めない配列を, 件の名前と直し方の分かる文で止めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        場合の名前

    Returns
    ----------
    None
    """
    content, words = refused_arrays()[case]
    np.savez(tmp_path / "bad.npz", **content)
    with pytest.raises(ValueError, match=words) as caught:
        load_data(tmp_path / "bad.npz", "array_file")
    assert str(caught.value).endswith("。")
    assert "ください。" in str(caught.value)


def test_broken_file(tmp_path: Path) -> None:
    """
    途中で切れた .npy を, 日本語の文で止めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 頭は読めるが, 中身が足りない
    np.save(tmp_path / "cut.npy", np.ones((10, 16, 16)))
    content = (tmp_path / "cut.npy").read_bytes()
    (tmp_path / "cut.npy").write_bytes(content[:len(content) // 2])
    with pytest.raises(ValueError, match="cut.npy の配列 cut を読めません"):
        load_data(tmp_path / "cut.npy")


class Trap:
    """
    pickle から読むとファイルを作る, 読んではいけない値
    """
    # 作るファイル (読まれたことの目印)
    mark = ""

    def __reduce__(self) -> tuple:
        """
        pickle から戻すときに呼ばれる関数と引数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        call: tuple
            目印のファイルを作る呼び出し
        """
        call = (open, (self.mark, "w"))

        return call


def test_never_unpickles(tmp_path: Path) -> None:
    """
    pickle の入った .npy と .npz を, 中身を読まずに止めることを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 件 1 ファイルのフォルダと 1 つのファイルの両方
    trap = Trap()
    trap.mark = str(tmp_path / "opened")
    bad = np.empty((3, 4, 4), dtype=object)
    bad[:] = trap
    np.save(tmp_path / "bad.npy", bad, allow_pickle=True)
    np.savez(tmp_path / "bad.npz", x=bad, y=bad)
    root = tmp_path / "folder"
    for name in ("inputs", "targets"):
        (root / name).mkdir(parents=True)
        np.save(root / name / "a.npy", bad, allow_pickle=True)
    for path in (tmp_path / "bad.npy", tmp_path / "bad.npz", root):
        with pytest.raises(ValueError, match="Python のオブジェクトの配列"):
            load_data(path)
    with pytest.raises(ValueError, match="Python のオブジェクトの配列"):
        array_item(root / "inputs/a.npy", ARRAYS["input"])
    assert not (tmp_path / "opened").exists()


def test_skipped_object_column(tmp_path: Path) -> None:
    """
    グループに使えそうな object 型の 1 次元の配列は, 読まずに直し方を
    気付きで伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    a = np.random.default_rng(0).normal(size=(10, 16, 16))
    run = np.array(["a", "b"] * 5, dtype=object)
    data = load_data(write_pair(tmp_path / "a.npz", a, a, run=run))
    assert "run" not in data.frame.columns
    assert "skipped_arrays" in codes(data)


def test_memory_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習でメモリに載らない量を, 中身を読む前に止めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        搭載メモリの差し替え

    Returns
    ----------
    None
    """
    # 入力と正解で 10 x 256 x 2 個の 4 バイトの 3 倍 = 61440 バイト
    a = np.random.default_rng(0).normal(size=(10, 16, 16))
    path = write_pair(tmp_path / "a.npz", a, a)
    monkeypatch.setattr(arrays, "total_memory", lambda: 61440 * 2)
    assert len(load_data(path).frame) == 10
    monkeypatch.setattr(arrays, "total_memory", lambda: 61440 * 2 - 1)
    monkeypatch.setattr(arrays, "read_block", None)
    with pytest.raises(ValueError, match="間引くか、件を減らして"):
        load_data(path)


def test_folder_pairs(tmp_path: Path) -> None:
    """
    inputs と targets の同じファイル名の .npy を組にして読み, 書き出せる
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 正解は 1 件ごとに 1 を足した配列
    root = tmp_path / "flow"
    x = np.random.default_rng(0).normal(size=(10, 16, 16, 2))
    write_folder(root, "inputs", x)
    write_folder(root, "targets", x[..., 0] + 1)
    assert detect(root)[0]["loader"] == "array_folder"
    data = load_data(root)
    assert data.frame["path"].iloc[1] == "inputs/0001.npy"
    assert data.frame["target"].iloc[1] == "targets/0001.npy"
    assert data.source["arrays"]["target"] == {
        "name": "targets", "shape": [1, 16, 16], "channel_axis": None,
        "channels": ["targets"],
    }
    np.testing.assert_array_equal(
        data.load_item(1), np.moveaxis(x[1], -1, 0)
    )
    np.testing.assert_array_equal(
        data.file_loader("targets/0001.npy")[0], x[1, ..., 0] + 1
    )
    info = export_dataset(data, RECIPE, tmp_path / "out")
    assert info["splits"]["train"]["target_shape"] == [6, 1, 16, 16]
    assert str(tmp_path) not in (tmp_path / "out/dataset.yaml").read_text(
        "utf-8"
    )
    assert "metadata.csv" in next(
        item["message"] for item in profile(data)["findings"]
        if item["code"] == "grouped_items"
    )

    # 読み込んだ後に消えた正解は, 名前を添えて止める
    (root / "targets/0001.npy").unlink()
    with pytest.raises(ValueError, match="正解の配列 targets/0001.npy を"):
        prepare(data, {**RECIPE, "split": {"method": "none"}})

    # 片方にしか無い件
    with pytest.raises(
        ValueError, match=r"targets に組の無い入力が 1 件 \(例: 0001.npy\)"
    ):
        load_data(root)


@pytest.mark.parametrize("names", [
    ("input", "target"), ("x", "y"), ("Source", "Target"),
    ("before", "after"), ("inputs", "labels"),
])
def test_other_folder_names(tmp_path: Path, names: tuple[str, str]) -> None:
    """
    inputs と targets の他の名前のフォルダも組として読み, 何を入力と正解に
    したかを伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    names: tuple[str, str]
        入力と正解のフォルダの名前

    Returns
    ----------
    None
    """
    # 入力と正解で大きさが違う
    root = tmp_path / "radar"
    x = np.random.default_rng(0).normal(size=(6, 8, 4, 4))
    inputs = write_folder(root, names[0], x)
    targets = write_folder(root, names[1], x[:, :5])
    assert detect(root)[0]["loader"] == "array_folder"
    data = load_data(root)
    assert data.frame["path"].tolist() == inputs
    assert data.frame["target"].tolist() == targets
    sides = data.source["arrays"]
    assert [sides[key]["name"] for key in ("input", "target")] == [
        "inputs", "targets"
    ]
    told = messages(data)["paired_folders"]
    assert f"「{names[0]}」を入力、「{names[1]}」を正解として" in told
    assert load_data(root, target="targets").roles["target"] == "target"

    # 片方だけの件は, 今の名前で伝える
    (root / targets[2]).unlink()
    with pytest.raises(ValueError, match=f"{names[1]} に組の無い入力が 1 件"):
        load_data(root)


def test_folders_not_paired(tmp_path: Path) -> None:
    """
    組とみなせる名前でも, ほかの配列のフォルダがあるか, 同じ名前のファイルが
    無ければ組にしないことと, 表に書いた正解を先に使うことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 座標ごとのフォルダ
    x = np.random.default_rng(0).normal(size=(8, 6, 6))
    for name in ("x", "y", "z"):
        write_folder(tmp_path / "axes", name, x)
    data = load_data(tmp_path / "axes")
    assert data.source["arrays"]["target"] is None and len(data.frame) == 24
    assert "「x」「y」「z」" in messages(data)["pairable_files"]

    # 同じ名前のファイルが無い
    root = tmp_path / "apart"
    write_folder(root, "before", x[:4])
    (root / "after").mkdir()
    np.save(root / "after/last.npy", x[4])
    data = load_data(root)
    assert data.source["arrays"]["target"] is None and len(data.frame) == 5
    assert "pairable_files" not in codes(data)

    # 場所の列のある表
    root = tmp_path / "table"
    first = write_folder(root, "input", x)
    second = write_folder(root, "output", x)
    lines = ["file_name,truth"] + [
        f"{one},{other}" for one, other in zip(first, reversed(second))
    ]
    (root / "metadata.csv").write_text("\n".join(lines), "utf-8")
    data = load_data(root)
    assert data.frame["target"].tolist() == second[::-1]
    assert data.source["arrays"]["input"]["name"] == "input"


def test_folder_label(tmp_path: Path) -> None:
    """
    計算ごとのフォルダの名前を列 label に入れることと, 決まった形の置き方と
    表に書いた値が今までと変わらないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 計算ごとに 3 つの時刻
    x = np.random.default_rng(0).normal(size=(12, 3, 8, 8, 8))
    root = tmp_path / "flow"
    for run in range(4):
        write_folder(root, f"run{run}", x[run * 3:run * 3 + 3])
    data = load_data(root)
    runs = [f"run{run}" for run in range(4) for _ in range(3)]
    assert data.frame["label"].tolist() == runs
    assert data.roles == {"path": "path", "target": "label"}
    assert "列 label" in messages(data)["grouped_items"]

    # 正解を使わない課題で, 計算ごとに分ける
    split = {"method": "group", "column": "label", "valid": 0.25,
             "test": 0.25, "seed": 0}
    recipe = {"format_version": 1, "task": "none", "steps": [],
              "item_steps": [], "split": split}
    export_dataset(data, recipe, tmp_path / "out")
    parts = [set(frame["label"]) for frame
             in load_dataset(tmp_path / "out").frames.values()]
    assert set.union(*parts) == set(runs) and sum(map(len, parts)) == 4

    # 計算ごとに分けた組
    pair = tmp_path / "pair"
    for run in range(2):
        for name in ("inputs", "targets"):
            write_folder(pair, f"{name}/run{run}", x[run * 3:run * 3 + 3])
    data = load_data(pair)
    assert data.frame["label"].tolist() == runs[:6]
    assert data.roles["target"] == "target"
    assert profile(data)["items"]["groups"] == ["label"]

    # 分けていないフォルダと, 学習用とテスト用に分けたフォルダ
    write_folder(tmp_path / "flat", "inputs", x[:4])
    for name in ("train", "test"):
        write_folder(tmp_path / "parts", name, x[:4])
    for name in ("flat", "parts"):
        data = load_data(tmp_path / name)
        assert "label" not in data.frame and "target" not in data.roles

    # 1 つのフォルダに 1 件ずつ. 列は作るが, 正解にはしない
    for run in range(4):
        write_folder(tmp_path / "ones", f"run{run}", x[run:run + 1])
    data = load_data(tmp_path / "ones")
    assert data.frame["label"].nunique() == 4 and "target" not in data.roles

    # 表の列. label は書いた値を使い, 値の列があれば正解を決めない
    for name, target in (("label", "label"), ("圧力", None)):
        lines = [f"file_name,{name}"] + [
            f"{place},{index % 2}"
            for index, place in enumerate(data_places(root))
        ]
        (root / "metadata.csv").write_text("\n".join(lines), "utf-8")
        data = load_data(root)
        assert data.roles.get("target") == target
        assert data.frame[name].tolist() == [0, 1] * 6
        assert data.frame["label"].nunique() == (2 if target else 4)
    assert load_data(root, target="label").roles["target"] == "label"


def test_file_of_frames(tmp_path: Path) -> None:
    """
    1 回の計算の全ての時刻を 1 つの .npy に並べたフォルダを, 時刻ごとの件に分けて
    読むことと, 計算ごとの分割を下書きにすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 計算ごとに時刻の数が違う立体の場と, 計算ごとの条件
    rng = np.random.default_rng(0)
    root = tmp_path / "runs"
    root.mkdir()
    runs = [rng.normal(size=(5 + run % 2, 3, 8, 8, 8)) for run in range(5)]
    for run, values in enumerate(runs):
        np.save(root / f"run{run}.npy", values)
    lines = ["file_name,粘性"] + [f"run{run}.npy,{run / 10}"
                                 for run in range(5)]
    (root / "metadata.csv").write_text("\n".join(lines), "utf-8")
    data = load_data(root)
    assert data.source["arrays"]["input"]["shape"] == [3, 8, 8, 8]
    assert data.frame["path"].tolist()[4:6] == ["run0.npy[4]", "run1.npy[0]"]
    assert data.frame["file"].tolist()[4:6] == ["run0", "run1"]
    assert data.frame["frame"].tolist()[4:6] == [4, 0]
    assert data.frame["粘性"].tolist()[4:6] == [0.0, 0.1]
    np.testing.assert_allclose(data.load_item(6), runs[1][1])
    assert data.frame["max"][6] == pytest.approx(runs[1][1].max())
    assert "unlisted_arrays" not in codes(data)
    assert "時刻の数は 5 から 6 です" in messages(data)["item_axis"]

    # 計算ごとの分割. 件ごとに分けると知らせる
    items = profile(data)["items"]
    assert items["groups"] == ["file", "粘性"]
    assert items["value_columns"] == ["粘性"]
    split = items["recommended"]["split"]
    assert (split["method"], split["column"]) == ("group", "file")
    recipe = {"format_version": 1, "task": "none", "steps": [],
              "item_steps": [], "split": split}
    info = export_dataset(data, recipe, tmp_path / "out")
    assert info["source"]["options"] == {"split_frames": True}
    parts = [set(frame["file"]) for frame
             in load_dataset(tmp_path / "out").frames.values()]
    assert set.union(*parts) == {f"run{run}" for run in range(5)}
    assert sum(map(len, parts)) == 5 and all(parts)
    mixed = {**recipe, "split": {**RECIPE["split"]}}
    [found] = prepare(data, mixed).findings
    assert found["code"] == "group_overlap" and "5 回の計算" in found["message"]

    # 計算が 1 つなら, 後ろの時刻を検証用とテスト用にする
    alone = load_data(root / "run1.npy", "array_folder", split_frames=True)
    assert alone.frame["file"].unique().tolist() == ["run1"]
    split = profile(alone)["items"]["recommended"]["split"]
    frames = prepare(alone, {**recipe, "split": split}).frames
    assert [frames[name]["frame"].tolist() for name
            in ("train", "valid", "test")] == [[0, 1, 2, 3], [4], [5]]
    assert "計算が 1 回分だけ" in messages(alone)["grouped_items"]


def test_frames_are_chosen(tmp_path: Path) -> None:
    """
    今まで読めた形は設定で選んだときだけ時刻ごとに分けることと, 入力と正解の組も
    同じ時刻どうしで分けることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 平面の場は, 立体の 1 件とも読める
    x = np.random.default_rng(0).normal(size=(4, 12, 16, 16))
    root = tmp_path / "plane"
    write_folder(root, "inputs", x)
    data = load_data(root)
    assert len(data.frame) == 4 and "file" not in data.frame
    assert "先頭の軸が時刻なら" in messages(data)["channel_axis"]
    data = load_data(root, split_frames="true")
    assert len(data.frame) == 48 and data.load_item(0).shape == (1, 16, 16)
    assert data.frame["file"].iloc[-1] == "0003"
    assert "先頭の軸が時刻なら" not in messages(data)["channel_axis"]

    # 時刻の数だけが違うときは, 設定を案内する
    np.save(root / "inputs/0000.npy", x[0, :10])
    with pytest.raises(ValueError, match="長さだけが違います.*時刻として分ける"):
        load_data(root)
    assert len(load_data(root, split_frames=True).frame) == 46

    # 組. 正解の軸が 1 つ少なくても, 時刻の数が同じなら分ける
    root = tmp_path / "pair"
    wind = np.random.default_rng(1).normal(size=(3, 4, 2, 6, 6, 6))
    write_folder(root, "input", wind)
    write_folder(root, "output", wind[:, :, 0])
    data = load_data(root)
    assert data.frame["target"].iloc[5] == "output/0001.npy[1]"
    np.testing.assert_allclose(
        data.file_loader("output/0001.npy[1]")[0], wind[1, 1, 0]
    )
    split = profile(data)["items"]["recommended"]["split"]
    parts = prepare(data, {**RECIPE, "split": split})
    assert parts.findings == [] and len(parts.frames) == 3

    # 分けない設定, 時刻の数が違う組, 時刻の無いファイル
    with pytest.raises(ValueError, match="4 次元です"):
        load_data(root, split_frames=False)
    write_folder(root, "output", wind[:, :3])
    with pytest.raises(ValueError, match="0000.npy は 4、output/0000.npy は 3"):
        load_data(root)
    np.save(root / "input/0002.npy", wind[0, :0])
    with pytest.raises(ValueError, match=r"長さが 0 の配列が 1 件"):
        load_data(root)


def data_places(root: Path) -> list[str]:
    """
    フォルダの中の .npy の場所を, 名前の順に並べる関数

    Parameters
    ----------
    root: Path
        データのフォルダ

    Returns
    ----------
    places: list[str]
        データのフォルダからの場所
    """
    places = sorted(
        path.relative_to(root).as_posix() for path in root.rglob("*.npy")
    )

    return places


def test_folder_metadata(tmp_path: Path) -> None:
    """
    正解の表の列で入力と正解の組とグループを決められることと, 同じ正解が
    分割をまたぐと気付きを返すことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 10 件の入力が, 2 件ずつ同じ正解を指す
    root = tmp_path / "scan"
    x = np.random.default_rng(0).normal(size=(10, 16, 16))
    before = write_folder(root, "before", x)
    after = write_folder(root, "after", x[:5])
    lines = ["file_name,truth,patient"] + [
        f"{place},{after[index // 2]},p{index // 2}"
        for index, place in enumerate(before)
    ]
    (root / "metadata.csv").write_text("\n".join(lines), "utf-8")
    assert detect(root)[0]["loader"] == "array_folder"
    data = load_data(root)
    assert data.frame["path"].tolist() == before
    assert data.frame["target"].iloc[9] == "after/0004.npy"
    assert "truth" not in data.frame.columns
    assert data.source["arrays"]["target"]["name"] == "truth"
    assert not {"unlisted_arrays", "missing_arrays"} & set(codes(data))
    assert profile(data)["items"]["groups"] == ["patient"]
    found = [item["code"] for item in prepare(data, RECIPE).findings]
    assert "target_overlap" in found
    split = {**RECIPE["split"], "method": "group", "column": "patient"}
    assert prepare(data, {**RECIPE, "split": split}).findings == []

    # 無い列を選ぶと正解は決まらず, 選べる列を挙げる
    data = load_data(root, target="nothing")
    assert data.source["arrays"]["target"] is None
    with pytest.raises(ValueError, match="nothing がありません .*truth"):
        prepare(data, RECIPE)

    # 正解のファイルの無い行
    (root / "after/0004.npy").unlink()
    with pytest.raises(ValueError, match=r"2 件あります \(例: before/0008"):
        load_data(root)


def test_folder_refused(tmp_path: Path) -> None:
    """
    件ごとに形の違うフォルダと, NaN のある件, 外を指すリンクを, 件の名前を
    挙げて止めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 形の違う 1 件 (名前の順の先頭でも, その件を挙げる)
    root = tmp_path / "flow"
    x = np.random.default_rng(0).normal(size=(5, 16, 16))
    write_folder(root, "inputs", x)
    write_folder(root, "targets", x)
    np.save(root / "inputs/0000.npy", x[0, :8])
    with pytest.raises(ValueError, match="inputs/0000.npy は 8"):
        load_data(root)

    # NaN のある件
    broken = x[0].copy()
    broken[0, 0] = np.nan
    np.save(root / "inputs/0000.npy", broken)
    with pytest.raises(ValueError, match=r"1 件あります \(例: inputs/0000"):
        load_data(root)

    # 外を指すリンク (設定したときだけ読む)
    np.save(tmp_path / "outside.npy", x[0])
    (root / "inputs/0000.npy").unlink()
    (root / "inputs/0000.npy").symlink_to(tmp_path / "outside.npy")
    with pytest.raises(ValueError, match="inputs/0000.npy"):
        load_data(root)
    assert len(load_data(root, follow_links=True).frame) == 5

    # .npy でない中身
    (root / "inputs/0000.npy").unlink()
    (root / "inputs/0000.npy").write_bytes(b"text")
    with pytest.raises(ValueError, match="inputs/0000.npy を読めません"):
        load_data(root)


def test_detect_keeps_others(tmp_path: Path) -> None:
    """
    今までの .npy の表と点群の判定が変わらず, 2 次元だけの .npz は読み方の
    候補として選べることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    np.save(tmp_path / "table.npy", rng.normal(size=(50, 5)))
    np.save(tmp_path / "cloud.npy", rng.normal(size=(2000, 3)))
    np.savez(tmp_path / "flat.npz", x=rng.normal(size=(50, 64)),
             y=rng.normal(size=(50, 64)))
    write_folder(tmp_path, "clouds", rng.normal(size=(4, 500, 3)))
    (tmp_path / "clouds/a.xyz").write_text("0 0 0\n1 1 1\n")
    found = {
        name: [item["loader"] for item in detect(tmp_path / name)]
        for name in ("table.npy", "cloud.npy", "flat.npz", "clouds")
    }
    assert found["table.npy"][0] == "npy"
    assert "array_file" not in found["table.npy"] + found["cloud.npy"]
    assert found["cloud.npy"][0] == "pointcloud"
    assert found["clouds"][0] == "pointcloud"
    assert found["flat.npz"] == ["npy", "array_file"]

    # 選び直すと, 1 件が 1 次元の配列
    data = load_data(tmp_path / "flat.npz", "array_file")
    assert data.source["arrays"]["input"]["shape"] == [1, 64]

    # 3 次元の .npy は, 入力だけの配列
    np.save(tmp_path / "stack.npy", rng.normal(size=(6, 16, 16)))
    assert detect(tmp_path / "stack.npy")[0]["loader"] == "array_file"
    data = load_data(tmp_path / "stack.npy")
    assert data.source["arrays"]["input"]["name"] == "stack"


def test_inference_forms(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    .npz で学習したときの設定のまま .npy を読めることと, 読み方の違う
    フォルダを, エラーのログを残さずに断ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    caplog: pytest.LogCaptureFixture
        ログの記録

    Returns
    ----------
    None
    """
    # .npy の配列は 1 つだけなので, 設定の名前と違っても, 正解の名前と
    # 同じでも入力として読む
    a = np.random.default_rng(0).normal(size=(10, 16, 16))
    options = {"input": "temp", "target": "heat"}
    np.savez(tmp_path / "train.npz", temp=a, heat=a, other=a)
    data = load_data(tmp_path / "train.npz", "array_file", **options)
    assert data.source["arrays"]["target"]["name"] == "heat"
    for name in ("new", "heat"):
        np.save(tmp_path / f"{name}.npy", a)
        data = load_data(tmp_path / f"{name}.npy", "array_file", **options)
        assert data.source["arrays"]["input"]["name"] == name
        assert data.source["arrays"]["target"] is None
        assert data.load_item(2).shape == (1, 16, 16)

    # .npz では, 設定の名前の配列が無く, 使える配列が 2 つ以上なら止める
    np.savez(tmp_path / "new.npz", density=a, speed=a)
    with pytest.raises(ValueError, match="配列 temp がありません"):
        load_data(tmp_path / "new.npz", "array_file", **options)

    # フォルダは array_file では断り, array_folder で同じ設定のまま読める
    write_folder(tmp_path / "folder", "inputs", a)
    with pytest.raises(ValueError, match="folder はフォルダです。"):
        load_data(tmp_path / "folder", "array_file", **options)
    data = load_data(tmp_path / "folder", **options)
    assert data.source["loader"] == "array_folder" and len(data.frame) == 10
    assert caplog.records == []


def test_transform_item(tmp_path: Path) -> None:
    """
    新しい 1 件を, 場所, 元の並びの配列, そろえた配列のどれで渡しても,
    学習のときと同じ配列にすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 最後の軸がチャンネル
    x = np.random.default_rng(0).normal(size=(10, 16, 12, 2))
    data = load_data(write_pair(tmp_path / "a.npz", x, x[..., 0]))
    recipe = {**RECIPE, "split": {"method": "none"}}
    export_dataset(data, recipe, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    expected = dataset.arrays("train")[0][4]
    np.save(tmp_path / "new.npy", x[4])
    for item in (tmp_path / "new.npy", str(tmp_path / "new.npy"), x[4],
                 data.load_item(4)):
        np.testing.assert_array_equal(dataset.transform_item(item), expected)

    # 正解の 1 件も同じそろえ方
    side = dataset.info["arrays"]["target"]
    np.testing.assert_array_equal(
        align_target_array(x[4, ..., 0], side), dataset.arrays("train")[1][4]
    )

    # 形の違う配列と NaN は止める
    with pytest.raises(ValueError, match=r"学習に使った形 \(16, 12, 2\)"):
        dataset.transform_item(x[4, :8])
    with pytest.raises(ValueError, match="値の無い位置"):
        dataset.transform_item(np.full((16, 12, 2), np.nan))


def test_square_axes_are_not_mixed(tmp_path: Path) -> None:
    """
    軸の長さが全て同じ件でも, ファイルは元の並びとして読むことを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # チャンネルが最後の 4x4x4. 配列で渡した場合は, そろえ終えた並び
    side = arrays.describe_side("x", (4, 4, 4), "last", "input_axis")
    raw = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
    np.save(tmp_path / "a.npy", raw)
    np.testing.assert_array_equal(
        array_item(tmp_path / "a.npy", side), np.moveaxis(raw, -1, 0)
    )
    np.testing.assert_array_equal(array_item(raw, side), raw)


def test_profile_and_preview(tmp_path: Path) -> None:
    """
    画面が読む分析の結果 (チャンネルごとの統計, 気付き) と, 前と後の配列を
    返すことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 正解の 2 つ目のチャンネルは全て 0
    x, y = heat_fields(count=20)
    target = np.stack([y, np.zeros_like(y)], axis=1)
    data = load_data(write_pair(tmp_path / "a.npz", x, target))
    result = profile(data)
    json.dumps(result)
    items = result["items"]
    assert result["target"] is None and items["kind"] == "array"
    assert items["count"] == items["stat_items"] == 20
    stats = items["input"]["stats"][0]
    assert stats["name"] == "x"
    assert stats["mean"] == pytest.approx(x.mean(), rel=1e-5)
    assert stats["std"] == pytest.approx(x.std(), rel=1e-5)
    assert stats["max"] == pytest.approx(x.max(), rel=1e-5)
    found = {item["code"]: item for item in result["findings"]}
    assert "正解のチャンネル y1 は" in found["constant_channels"]["message"]
    assert {"grouped_items", "neighbor_axes"} <= set(found)

    # 前は元の単位, 後は標準化した配列. label で正解の 1 件を読める
    recipe = {**RECIPE, **items["recommended"]}
    shown = preview_items(data, recipe, count=2)["items"]
    assert len(shown) == 2
    assert shown[0]["before"].shape == shown[0]["after"].shape == (1, 32, 32)
    assert shown[0]["before"].mean() > 250 and shown[0]["after"].max() < 10
    index = shown[0]["index"]
    np.testing.assert_array_equal(
        data.file_loader(shown[0]["label"]), target[index]
    )


def read_recorded(out: Path, path: Path) -> Any:
    """
    書き出したデータセットの記録にある読み方で, 新しいファイルを読む関数
    (推論の読み方)

    Parameters
    ----------
    out: Path
        書き出したデータセット
    path: Path
        新しいファイル

    Returns
    ----------
    data: Any
        読んだデータ
    """
    info = yaml.safe_load((out / "dataset.yaml").read_text("utf-8"))
    source = info["source"]
    data = load_data(path, source["loader"], **source["options"])

    return data


def test_new_file_keeps_names(tmp_path: Path) -> None:
    """
    配列の名前を推定して学習した後, 並びの違う .npz を渡しても, 学習と同じ
    配列を入力にすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 名前から決まらないので, 並びの順に a が入力, u が正解
    rng = np.random.default_rng(0)
    a, u = rng.normal(300, 5, (10, 16, 16)), rng.normal(50, 5, (10, 16, 16))
    np.savez(tmp_path / "train.npz", a=a, u=u)
    out = tmp_path / "out"
    recipe = {**RECIPE, "split": {"method": "none"}}
    export_dataset(load_data(tmp_path / "train.npz"), recipe, out)
    info = yaml.safe_load((out / "dataset.yaml").read_text("utf-8"))
    assert info["source"]["options"] == {"input": "a", "target": "u"}

    # 並びの違うもの, 別の配列が先頭にあるもの, 入力だけのもの, 名前の違う
    # 配列が 1 つだけのもの
    dataset = load_dataset(out)
    expected = dataset.arrays("train")[0]
    mask = np.ones_like(a)
    for given in ({"u": u, "a": a}, {"mask": mask, "a": a}, {"a": a},
                  {"field": a}):
        np.savez(tmp_path / "new.npz", **given)
        data = read_recorded(out, tmp_path / "new.npz")
        for index in (0, 7):
            np.testing.assert_array_equal(
                dataset.transform_item(data.load_item(index)),
                expected[index]
            )
    assert "入力の配列 a が無いので、1 つだけある配列 field を" in (
        messages(data)["guessed_arrays"]
    )

    # 正解だけのファイルは入力と取り違えない
    np.savez(tmp_path / "new.npz", u=u)
    with pytest.raises(ValueError, match="正解の配列 u だけがあり"):
        read_recorded(out, tmp_path / "new.npz")


def test_new_file_after_folder(tmp_path: Path) -> None:
    """
    フォルダで学習した後に, 1 件の .npy と .npz を渡したときの読み方を確認
    する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root, out = tmp_path / "flow", tmp_path / "out"
    x = np.random.default_rng(0).normal(size=(10, 16, 16))
    write_folder(root, "inputs", x)
    write_folder(root, "targets", x + 1)
    recipe = {**RECIPE, "split": {"method": "none"}}
    export_dataset(load_data(root), recipe, out)
    info = yaml.safe_load((out / "dataset.yaml").read_text("utf-8"))
    options = info["source"]["options"]
    assert options == {"target": "targets"}
    dataset = load_dataset(out)

    # 1 件だけの .npy は 1 件として読む
    np.save(tmp_path / "one.npy", x[3])
    data = read_recorded(out, tmp_path / "one.npy")
    assert data.frame["path"].tolist() == ["one.npy"]
    np.testing.assert_array_equal(
        dataset.transform_item(data.load_item(0)),
        dataset.arrays("train")[0][3]
    )

    # .npz では, 名前から決まる入力だけを使う
    np.savez(tmp_path / "named.npz", before=x, other=x)
    data = load_data(tmp_path / "named.npz", **options)
    assert data.source["arrays"]["input"]["name"] == "before"
    np.savez(tmp_path / "plain.npz", heat=x, flow=x)
    with pytest.raises(ValueError, match="入力にする配列を決められません"):
        load_data(tmp_path / "plain.npz", **options)


def test_told_axes(tmp_path: Path) -> None:
    """
    件の軸とチャンネルの軸の読み方を, 取り違えに気付けるように伝えることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 件の軸が最後にある 300 件の (64, 64) は, 64 件の (64, 300) と読む
    x = np.random.default_rng(0).normal(size=(64, 64, 300))
    found = messages(load_data(write_pair(tmp_path / "a.npz", x, x)))
    assert (
        "先頭の軸を件として、入力 x を 64 件の (64, 300) の配列、正解 y を "
        "64 件の (64, 300) の配列と読みました。"
    ) in found["item_axis"]
    assert "入力の 1 件の形 (64, 300) は、チャンネルの軸の無い" in (
        found["channel_axis"]
    )

    # フォルダは 1 ファイルが 1 件
    write_folder(tmp_path / "flow", "inputs", x[:3])
    found = messages(load_data(tmp_path / "flow"))
    assert "1 つのファイルを 1 件として、入力 inputs を 3 件の (64, 300)" in (
        found["item_axis"]
    )

    # 12 誘導の心電図. 正解も 12 誘導なら, チャンネルか空間かを決められない
    ecg = np.random.default_rng(0).normal(size=(10, 12, 500))
    data = load_data(write_pair(tmp_path / "b.npz", ecg, ecg))
    assert "入力の 1 件の形 (12, 500) は、" in messages(data)["channel_axis"]

    # 正解が 1 つの波形なら, 12 はチャンネル
    data = load_data(write_pair(tmp_path / "c.npz", ecg, ecg[:, 0]))
    assert data.source["arrays"]["input"]["shape"] == [12, 500]
    found = messages(data)["channel_axis"]
    assert "先頭の軸をチャンネル (数は 12)、残りを 1 次元の空間" in found
    assert "正解" not in found


@pytest.mark.parametrize(("shapes", "axes"), [
    (((12, 500), (500,)), (0, None)), (((500, 12), (500,)), (-1, None)),
    (((12, 500), (1, 500)), (0, 0)), (((12, 500), (12, 500)), (None, None)),
    (((32, 32), (10, 32, 32)), (None, 0)),
    (((3, 32, 32), (32, 32)), (0, None)),
    (((16, 16, 16), (16, 16)), (0, None)),
    (((3,), (3, 64)), (None, 0)), (((3, 64), (3,)), (0, None)),
    (((1,), (1, 40)), (None, 0)),
])
def test_axes_follow_other_side(shapes: tuple, axes: tuple) -> None:
    """
    入力と正解の空間の形が合うように, チャンネルの軸を推定することを確認
    する関数

    Parameters
    ----------
    shapes: tuple
        入力と正解の 1 件の形
    axes: tuple
        推定する入力と正解のチャンネルの軸

    Returns
    ----------
    None
    """
    given = {"input_axis": None, "target_axis": None}
    sides = arrays.describe_sides(["x", "y"], list(shapes), given)
    assert tuple(side["channel_axis"] for side in sides) == axes

    # 設定があれば, 設定の軸のまま
    given = {"input_axis": "none", "target_axis": None}
    sides = arrays.describe_sides(["x", "y"], list(shapes), given)
    assert sides[0]["channel_axis"] is None


def test_axes_follow_option() -> None:
    """
    正解を 2 次元の空間と設定すれば, 入力の短い先頭の軸でなく, 残りが正解と
    同じ空間になる最後の軸をチャンネルにすることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    given = {"input_axis": None, "target_axis": "none"}
    sides = arrays.describe_sides(
        ["x", "y"], [(8, 16, 32), (8, 16)], given
    )
    assert sides[0]["shape"] == [32, 8, 16]


def test_new_file_without_target(tmp_path: Path) -> None:
    """
    正解の形から決めたチャンネルの軸を, 正解の無い新しいファイルの 1 件にも
    使うことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    ecg = np.random.default_rng(0).normal(size=(10, 12, 500))
    path, out = write_pair(tmp_path / "a.npz", ecg, ecg[:, 0]), tmp_path / "o"
    recipe = {**RECIPE, "split": {"method": "none"}}
    export_dataset(load_data(path), recipe, out)
    dataset = load_dataset(out)
    data = read_recorded(out, write_pair(tmp_path / "new.npz", ecg))
    np.testing.assert_array_equal(
        dataset.transform_item(data.load_item(4)),
        dataset.arrays("train")[0][4]
    )


def test_told_left_arrays(tmp_path: Path) -> None:
    """
    名前で選んだ配列より軸の多い配列が残っていれば, 警告で伝えることを確認
    する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 件の表 X と正解 Y と, 形の合わない計算の結果 T0, T1
    rng = np.random.default_rng(0)
    heat = rng.normal(size=(10, 16, 16))
    path = tmp_path / "a.npz"
    np.savez(path, X=rng.normal(size=(20, 5)), Y=np.arange(20.0), T0=heat,
             T1=heat)
    data = load_data(path, "array_file")
    found = next(item for item in profile(data)["findings"]
                 if item["code"] == "guessed_arrays")
    assert found["severity"] == "warning"
    assert "入力は X、正解は Y として読みました" in found["message"]
    assert "軸の多い配列 T0、T1 もあります" in found["message"]

    # 設定で選べば伝えない
    data = load_data(path, "array_file", input="T0", target="T1")
    assert "guessed_arrays" not in messages(data)


def test_told_unused_arrays(tmp_path: Path) -> None:
    """
    名前で決めた入力と正解の他に, 件数の同じ配列が残っていれば伝えることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 座標 x, y を件ごとに持つ, 流れの場 u, v, p
    a = np.random.default_rng(0).normal(size=(6, 16, 16))
    path = write_pair(tmp_path / "a.npz", a, a, u=a, v=a, p=a)
    found = messages(load_data(path))["guessed_arrays"]
    assert "入力は x、正解は y として読みました" in found
    assert "使っていない配列 u、v、p もあります。1 件に一緒に使うなら、" in found
    assert "入力と正解が違う場合は、読み込みの設定の" in found
    data = load_data(path, input="u", target="p")
    assert "guessed_arrays" not in messages(data)

    # 正解より軸が多くても, 入力と同じ数なら座標の格子の疑いとしない
    deep = np.random.default_rng(0).normal(size=(6, 3, 16, 16))
    path = write_pair(tmp_path / "b.npz", deep, a, wind=deep)
    found = messages(load_data(path))["guessed_arrays"]
    assert "使っていない配列 wind もあります" in found
    assert "軸の多い" not in found


def test_told_held_arrays(tmp_path: Path) -> None:
    """
    学習用とテスト用に分けた .npz で, テスト用の配列を取り違えず, 使って
    いないことを伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 入力だけにチャンネルの軸がある
    rng = np.random.default_rng(0)
    path = tmp_path / "a.npz"
    np.savez(
        path, x_train=rng.normal(size=(6, 3, 16, 16)),
        y_train=rng.normal(size=(6, 16, 16)),
        x_test=rng.normal(size=(6, 3, 16, 16)),
        y_test=rng.normal(size=(6, 16, 16))
    )
    found = messages(load_data(path))
    assert "guessed_arrays" not in found
    assert "テスト用に分けた配列 x_test、y_test は使っていません" in (
        found["held_arrays"]
    )
    assert "x_train と y_train から分割の設定で" in found["held_arrays"]

    # 決めた名前でない場合も, 分けた配列を先に選ばない
    a = rng.normal(size=(6, 16, 16))
    np.savez(path, test_a=a, test_u=a, train_a=a, train_u=a)
    data = load_data(path)
    assert data.source["arrays"]["input"]["name"] == "train_a"
    assert data.source["arrays"]["target"]["name"] == "train_u"
    assert not arrays.is_held("val") and arrays.is_held("X_val")


@pytest.mark.parametrize("shape", [(10, 1), (10,)])
def test_single_value_input(tmp_path: Path, shape: tuple) -> None:
    """
    条件の数 1 つから場を予測する組を, 入力と正解を取り違えずに読み, 新しい
    条件の数にも同じ前処理をかけられることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    shape: tuple
        条件の数の配列の形

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=10), rng.normal(size=(10, 16, 16))
    path = write_pair(tmp_path / "a.npz", x.reshape(shape), y)
    assert detect(path)[0]["loader"] == "array_file"
    data = load_data(path)
    found = data.source["arrays"]
    assert found["input"]["shape"] == [1, 1]
    assert found["target"]["shape"] == [1, 16, 16]
    assert profile(data)["items"]["candidates"] == ["x", "y"]
    out = tmp_path / "out"
    recipe = {**RECIPE, "split": {"method": "none"}}
    export_dataset(data, recipe, out)
    dataset = load_dataset(out)
    expected = dataset.arrays("train")[0]
    np.testing.assert_allclose(
        expected[:, 0, 0], (x - x.mean()) / x.std(), rtol=1e-5
    )

    # 入力だけの新しいファイル (同じ名前, 違う名前, .npy)
    np.save(tmp_path / "c.npy", x.reshape(shape))
    np.savez(tmp_path / "b.npz", speed=x.reshape(shape))
    for new in (write_pair(tmp_path / "n.npz", x.reshape(shape)),
                tmp_path / "b.npz", tmp_path / "c.npy"):
        item = read_recorded(out, new).load_item(3)
        np.testing.assert_array_equal(
            dataset.transform_item(item), expected[3]
        )


def test_places_are_not_input(tmp_path: Path) -> None:
    """
    格子の座標の 1 次元の配列を入力と取り違えず, 名前から分からない条件の
    数は名前の付け方を伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 位置 x と時刻 t の座標を持つ, 1 つの場
    rng = np.random.default_rng(0)
    path = tmp_path / "a.npz"
    np.savez(path, x=np.arange(16.0), t=np.arange(20.0),
             usol=rng.normal(size=(16, 20, 8)))
    data = load_data(path)
    assert data.source["arrays"]["input"]["name"] == "usol"

    # 決めた名前でない条件の数と場
    np.savez(path, re=rng.normal(size=6), flow=rng.normal(size=(6, 16, 16)))
    found = messages(load_data(path))["no_target_array"]
    assert "配列 re から flow を予測する場合は、読み込みの設定の" in found
    np.savez(path, re=rng.normal(size=6), run=np.arange(6.0),
             flow=rng.normal(size=(6, 16, 16)))
    data = load_data(path)
    found = messages(data)["no_target_array"]
    assert "配列 re か run から flow を予測する場合は" in found
    # 画面の選択肢から, 文のとおりに選べる
    assert profile(data)["items"]["candidates"] == ["re", "run", "flow"]
    picked = load_data(path, input="re").source["arrays"]
    assert [picked[key]["name"] for key in ("input", "target")] == [
        "re", "flow"
    ]


def test_grid_is_not_input_after_target(tmp_path: Path) -> None:
    """
    件数と同じ長さの座標があっても, 正解を設定で選んだだけでは, 入力が座標に
    替わらないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    path = tmp_path / "a.npz"
    fields = {name: rng.normal(size=(6, 16, 16)) for name in ("u", "v", "p")}
    np.savez(path, x=np.arange(6.0), **fields)
    for options in ({}, {"target": "p"}):
        chosen = load_data(path, **options).source["arrays"]
        assert chosen["input"]["name"] == "u"

    # 他に入力になる配列が無ければ, 条件の数を入力にする
    np.savez(path, x=np.arange(6.0), p=fields["p"])
    chosen = load_data(path, target="p").source["arrays"]
    assert chosen["input"]["name"] == "x"


@pytest.mark.parametrize("names", [("x", "y"), ("inputs", "targets")])
def test_named_input_can_be_sought(
    tmp_path: Path, names: tuple[str, str]
) -> None:
    """
    名前が入力の配列も, 求める側に選べることを確認する関数 (y から x を求める逆問題)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    names: tuple[str, str]
        名前で入力と正解が分かる配列の名前

    Returns
    ----------
    None
    """
    first, second = names
    field = np.random.default_rng(0).normal(size=(10, 16, 16))
    path = tmp_path / "a.npz"
    np.savez(path, **{first: field, second: field * 2 + 1})
    for sought, given in ((second, first), (first, second)):
        chosen = load_data(path, target=sought).source["arrays"]
        assert [chosen[key]["name"] for key in ("input", "target")] == [
            given, sought
        ]

    # 両方に選べば, 今までどおり止まる
    with pytest.raises(ValueError, match=f"同じ配列 {first} を選んで"):
        load_data(path, input=first, target=first)


def write_table(root: Path, files: list[str], lines: list[str]) -> None:
    """
    中身の無いファイルと配列と, 正解の表を置いたフォルダを作る関数

    Parameters
    ----------
    root: Path
        作るフォルダ
    files: list[str]
        ファイルの場所 (.npy には 8x8 の配列を書く)
    lines: list[str]
        正解の表の行 (空なら表を置かない)

    Returns
    ----------
    None
    """
    for place in files:
        (root / place).parent.mkdir(parents=True, exist_ok=True)
        if place.endswith(".npy"):
            np.save(root / place, np.ones((8, 8)))
        else:
            (root / place).write_bytes(b"0")
    if lines:
        (root / "metadata.csv").write_text("\n".join(lines), "utf-8")


def test_detect_media_with_arrays(tmp_path: Path) -> None:
    """
    正解の表が深度や特徴の配列を指す画像と音声のフォルダを, 数値の配列の
    フォルダと取り違えないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name, suffix, loader in (("shot", "png", "image_folder"),
                                 ("talk", "wav", "audio_folder")):
        root = tmp_path / name
        write_table(
            root,
            [f"{index}.{suffix}" for index in range(6)]
            + [f"more/{index}.npy" for index in range(6)],
            ["file_name,more"] + [f"{index}.{suffix},more/{index}.npy"
                                  for index in range(6)]
        )
        assert detect(root)[0]["loader"] == loader

        # 表に書いていない配列が 1 つ混ざっても同じ
        np.save(root / "more/extra.npy", np.ones((8, 8)))
        assert [item["loader"] for item in detect(root)] == [loader]

        # 同じ数の配列を inputs に並べ, 表にラベルだけを書いた場合
        root = tmp_path / f"{name}_label"
        write_table(
            root, [f"inputs/{index}.{kind}" for index in range(6)
                   for kind in (suffix, "npy")],
            ["file_name,label"] + [f"inputs/{index}.{suffix},{index % 2}"
                                   for index in range(6)]
        )
        assert [item["loader"] for item in detect(root)] == [loader]
        extra = root / "inputs/extra.npy"
        np.save(extra, np.ones((8, 8)))
        assert [item["loader"] for item in detect(root)] == [loader]

        # 表が無ければ, 配列が半分を超えるときだけ決めた置き方とみなす
        (root / "metadata.csv").unlink()
        assert detect(root)[0]["loader"] == "array_folder"
        extra.unlink()
        found = {item["loader"]: item["score"] for item in detect(root)}
        assert found == {loader: 0.9, "array_folder": 0.4}

    # inputs のフォルダの中身がほとんど画像
    root = tmp_path / "mixed"
    write_table(root, [*(f"inputs/{index}.png" for index in range(6)),
                       "inputs/mean.npy"], [])
    assert detect(root)[0]["loader"] == "image_folder"


def test_detect_tables(tmp_path: Path) -> None:
    """
    先頭の 2 次元の配列を表として読めた .npz は表のまま読み, 入力か名前で
    決まった正解が 3 次元以上か, 画素を 1 列に並べたものでない 3 次元以上の
    配列と件数がそろえば, 数値の配列として読むことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 手書きの数字 (特徴の表, 正解, 元の画像) と, 座標の格子
    rng = np.random.default_rng(0)
    flat, deep = rng.normal(size=(50, 64)), rng.normal(size=(50, 8, 8))
    label = np.arange(50) % 10
    cases = {
        "digits": ({"data": flat, "target": label, "images": deep}, "npy"),
        "grid": ({"X": flat, "Y": flat, "T": deep}, "npy"),
        "input": ({"x": deep, "y": flat}, "array_file"),
        "target": ({"x": flat, "y": deep}, "array_file"),
        "first": ({"a": deep, "u": flat}, "array_file"),
        "second": ({"a": flat, "u": deep}, "npy"),
        "sizes": ({"a": flat[:, :3], "u": deep}, "array_file"),
        "features": ({"a": flat[:, :3], "b": flat, "u": deep}, "array_file"),
        "classes": ({"x_train": deep, "y_train": label}, "array_file"),
    }
    for name, (content, loader) in cases.items():
        np.savez(tmp_path / f"{name}.npz", **content)
        found = detect(tmp_path / f"{name}.npz")
        assert found[0]["loader"] == loader, name
        assert "array_file" in [item["loader"] for item in found], name
    data = load_data(tmp_path / "digits.npz")
    assert data.kind == "table" and data.frame.shape == (50, 64)

    # 表としても読めない形は, 直し方の分かる文で止める
    ragged = np.empty(3, dtype=object)
    ragged[:] = [np.zeros((4, 4 + index)) for index in range(3)]
    np.savez(tmp_path / "ragged.npz", x=ragged)
    with pytest.raises(ValueError, match="ragged.npz の配列 x は Python の"):
        load_data(tmp_path / "ragged.npz")


def test_single_value_target(tmp_path: Path) -> None:
    """
    クラスや 1 つの数が正解の .npz で, 別の配列を正解と取り違えず, その列を
    目的変数にして書き出せることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 正解が (件,) の mnist の形と, (件, 1) の cifar の形
    rng = np.random.default_rng(0)
    x, label = rng.normal(size=(20, 8, 8)), np.arange(20) % 4
    for index, y in enumerate((label, label[:, None])):
        path = tmp_path / f"{index}.npz"
        np.savez(path, x_test=x[:5], x_train=x, y_train=y)
        data = load_data(path)
        items = profile(data)["items"]
        assert items["input"]["name"] == "x_train"
        assert items["target"] is None and items["groups"] == []
        assert items["candidates"] == ["x_test", "x_train"]
        assert data.roles["target"] == "y_train"
        assert load_data(path, target="y_train").roles == data.roles
        prepared = prepare(data, items["recommended"])
        assert prepared.classes == ["0", "1", "2", "3"]
        assert "no_target_array" not in messages(data)

    # 正解の候補の配列が残っていれば, 使っていないことを伝える. target と
    # いう名前でも, 読み込みが作る列と重なるエラーにしない
    np.savez(tmp_path / "a.npz", images=x, target=label, mask=x)
    data = load_data(tmp_path / "a.npz")
    assert data.source["arrays"]["target"] is None
    assert data.frame["target"].tolist() == label.tolist()
    assert "使っていない配列 mask もあります" in (
        messages(data)["guessed_arrays"]
    )
    data = load_data(tmp_path / "a.npz", target="mask")
    assert data.frame["target"].iloc[3] == "mask[3]"
    assert "guessed_arrays" in messages(data)

    # 1 件が 1 軸の波形も同じ
    path = write_pair(tmp_path / "b.npz", x[:, 0], label)
    data = load_data(path, "array_file")
    assert data.load_item(0).shape == (1, 8)
    assert data.roles["target"] == "y"


def test_told_places(tmp_path: Path) -> None:
    """
    入力だけの .npy と, 決めた形でない置き方のフォルダで, 次にすることを
    伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 全ての件を入れた .npy を 1 つ選ぶ
    x = np.random.default_rng(0).normal(size=(10, 8, 8))
    np.save(tmp_path / "x.npy", x)
    pack = "x.npy と y.npy のように名前を付けて 1 つのフォルダに入れ"
    assert pack in messages(load_data(tmp_path / "x.npy"))["no_target_array"]

    # 全ての件を入れた .npy を 2 つ置いたフォルダを, 1 件ずつとして読む設定
    stacked = "「フォルダの分け方」を「まとめた配列」に"
    for names in (("x", "y"), ("X_train", "y_train")):
        root = tmp_path / names[0]
        root.mkdir()
        for name in names:
            np.save(root / f"{name}.npy", x)
        with pytest.raises(ValueError, match=stacked):
            load_data(root, folders="class")

    # 名前から入力と正解と分からない .npy を 2 つ置いたフォルダ. 大きさが
    # 違うときも同じ
    root = tmp_path / "plain"
    root.mkdir()
    np.save(root / "a.npy", x)
    np.save(root / "u.npy", x)
    assert stacked in messages(load_data(root))["no_target_array"]
    np.save(root / "u.npy", x[:, :4])
    with pytest.raises(ValueError, match=f"大きさが違います.*{stacked}"):
        load_data(root, folders="class")

    # 1 件に 1 つの値の正解は表の列にし, 列にできない複素数は長さ 1 の配列にする.
    # 表に場所を書いた値のファイルは読まないので, 値を表に書くように伝える
    for index, value in enumerate((np.array(1j), np.array([[1.0]]))):
        root = tmp_path / f"value{index}"
        write_folder(root, "inputs", x)
        write_folder(root, "targets", np.stack([value] * len(x)))
        assert load_data(root).roles["target"] == ("target", "targets")[index]
        places = [f"{item:04}.npy" for item in range(len(x))]
        write_table(root, [], ["file_name,answer"] + [
            f"inputs/{place},targets/{place}" for place in places
        ])
        if index:
            with pytest.raises(ValueError, match="正解 answer は 1 件に 1 つ"):
                load_data(root)

    # 組にできる名前でない 2 つのフォルダ. 大きさが違うときも, 名前の変え方を
    # 伝える
    rename = ("「a」「b」が入力と正解の組なら、入力のフォルダの名前を inputs、"
              "正解のフォルダの名前を targets に変えて")
    write_folder(tmp_path / "named", "a", x)
    write_folder(tmp_path / "named", "b", x)
    data = load_data(tmp_path / "named")
    assert rename in messages(data)["pairable_files"]
    write_folder(tmp_path / "named", "b", x[:, :4])
    with pytest.raises(ValueError, match=f"大きさが違います.*{rename}"):
        load_data(tmp_path / "named")

    # 正解の無い入力だけのフォルダ
    split = "正解の配列を、targets のフォルダに入力 (inputs) と同じファイル名で"
    write_folder(tmp_path / "alone", "inputs", x)
    data = load_data(tmp_path / "alone")
    assert split in messages(data)["no_target_array"]

    # 1 つだけの .npz のフォルダ (1 件 1 つの .npz は test_npz_items.py)
    root = tmp_path / "packed"
    root.mkdir()
    write_pair(root / "0.npz", x[0], x[0])
    words = "その .npz を選んでください"
    with pytest.raises(ValueError, match=words):
        load_data(root)
    assert words in check_place(root)["reason"]


def test_small_changes_on_offset(tmp_path: Path) -> None:
    """
    大きな値の周りの小さな揺れが, 標準化の前に消えないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 101325 Pa の周りの 0.01 Pa の揺れ (float32 の刻みは 0.0078 Pa)
    wave = np.random.default_rng(0).normal(size=(10, 16, 16))
    pressure = 101325 + 0.01 * wave
    path = write_pair(tmp_path / "a.npz", pressure, wave)
    write_folder(tmp_path / "flow", "inputs", pressure)
    write_folder(tmp_path / "flow", "targets", wave)
    recipe = {**RECIPE, "split": {"method": "none"}}
    expected = (wave - wave.mean()) / wave.std()
    for index, place in enumerate((path, tmp_path / "flow")):
        out = tmp_path / f"out{index}"
        export_dataset(load_data(place), recipe, out)
        dataset = load_dataset(out)
        found, _ = dataset.arrays("train")
        assert found.dtype == np.float32
        np.testing.assert_allclose(found[:, 0], expected, atol=1e-5)
        np.testing.assert_array_equal(
            dataset.transform_item(pressure[2]), found[2]
        )


def test_values_too_large() -> None:
    """
    float32 で表せない値を, 値の無い位置と区別して伝えることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    item = np.ones((32, 32))
    item[3, 3] = -1e39
    with pytest.raises(ValueError, match="大きすぎて学習に使う float32"):
        array_item(item, ARRAYS["input"])


def test_told_sample() -> None:
    """
    標準化の手順の説明に, 学習用の一部から求める場合を書くことを確認する
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    found = next(step for step in describe_item_steps()
                 if step["op"] == "standardize_array")
    assert "500 件を超える場合は、無作為に選んだ 500 件" in (
        found["description"]
    )


def test_byte_columns(tmp_path: Path) -> None:
    """
    バイト列の列を UTF-8 と cp932 で読み, 読めなければ日本語の文で止める
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    x = np.random.default_rng(0).normal(size=(4, 8, 8))
    names = ["東京", "大阪", "東京", "大阪"]
    for code in ("utf-8", "cp932"):
        place = np.array([name.encode(code) for name in names])
        data = load_data(write_pair(tmp_path / "a.npz", x, x, place=place))
        assert data.frame["place"].tolist() == names
    place = np.array([b"\x81"] * 4)
    path = write_pair(tmp_path / "a.npz", x, x, place=place)
    with pytest.raises(ValueError, match="配列 place の文字コードが分かり"):
        load_data(path)


def test_told_examples(tmp_path: Path) -> None:
    """
    正解の表の場所の書き方と, グループの列の足し方の例を確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # file_name に inputs/ を書き忘れた表
    root = tmp_path / "flow"
    x = np.random.default_rng(0).normal(size=(4, 8, 8))
    write_folder(root, "inputs", x)
    write_folder(root, "targets", x)
    table = root / "metadata.csv"
    table.write_text("file_name,run\n" + "\n".join(
        f"{index:04d}.npy,{index // 2}" for index in range(4)
    ), "utf-8")
    assert "(inputs/0001.npy など)" in messages(load_data(root))[
        "missing_arrays"
    ]

    # 正解の場所の列がある表と, file_name の無い表
    table.write_text("file_name,y\n" + "\n".join(
        f"{index:04d}.npy,targets/{index:04d}.npy" for index in range(4)
    ), "utf-8")
    with pytest.raises(ValueError, match=r"入力の場所 \(inputs/0001.npy"):
        load_data(root)
    table.write_text("name,run\na,1", "utf-8")
    with pytest.raises(ValueError, match=r"場所 \(inputs/0001.npy など\)"):
        load_data(root, "array_folder")

    # 直下に配列を置いた場合も, 読めない形でなく file_name のことを伝える
    write_folder(tmp_path / "flat", ".", x)
    (tmp_path / "flat/metadata.csv").write_text("name,run\na,1", "utf-8")
    with pytest.raises(ValueError, match="に列 file_name がありません"):
        load_data(tmp_path / "flat")

    # .npz に足すグループの列
    path = write_pair(tmp_path / "a.npz", x, x)
    assert (
        "件ごとに、どの計算から取ったかの番号を並べた 1 次元の配列を .npz に"
        "足し、"
    ) in messages(load_data(path))["grouped_items"]
