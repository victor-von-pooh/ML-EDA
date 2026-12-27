"""
複素数の配列 (電波や光の波など) の, 読み込み, 分析, 標準化, 書き出しのテスト
"""
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from ml_eda import (
    align_target_array, detect, export_dataset, load_data, load_dataset,
    model_inputs, polar_channels, preview_items, profile
)
from ml_eda import arrays

# 複素数を実数にすると虚部が黙って消えるので, 警告が出たら失敗にする
pytestmark = pytest.mark.filterwarnings("error:Casting complex")

# 配列を正解にするレシピ
RECIPE = {
    "task": "regression", "target": "target",
    "item_steps": [{"op": "standardize_array"}],
    "target_steps": [{"op": "align_array"}],
    "split": {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0},
}


def waves(count: int = 20, channels: int = 2, seed: int = 0) -> np.ndarray:
    """
    大きさと位相が位置ごとに違う, 複素数の波を作る関数

    Parameters
    ----------
    count: int = 20
        件数
    channels: int = 2
        チャンネルの数 (2 つ目からは大きさが 1000 分の 1 ずつ)
    seed: int = 0
        乱数のシード

    Returns
    ----------
    values: np.ndarray
        (件数, チャンネル, 32) の complex128 の配列
    """
    # 平均を引くと位相が変わることが分かるように, 0 から離れた値にずらす
    rng = np.random.default_rng(seed)
    shape = (count, channels, 32)
    values = rng.normal(size=shape) + 1j * rng.normal(size=shape) + (2 - 1j)
    values *= 1000.0 ** -np.arange(channels)[:, None]

    return values


def read_info(out: Path) -> dict:
    """
    書き出したデータセットの説明を読む関数

    Parameters
    ----------
    out: Path
        データセット

    Returns
    ----------
    info: dict
        dataset.yaml の中身
    """
    info = yaml.safe_load((out / "dataset.yaml").read_text("utf-8"))

    return info


def rows(dataset: Any, split: str) -> list[int]:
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


def findings(data: Any) -> dict[str, dict]:
    """
    分析の気付きを, コードで引ける辞書にする関数

    Parameters
    ----------
    data: Any
        読み込んだデータ

    Returns
    ----------
    found: dict[str, dict]
        コードから気付き
    """
    found = {item["code"]: item for item in profile(data)["findings"]}

    return found


def test_pair_round_trip(tmp_path: Path) -> None:
    """
    複素数の入力と複素数の正解の組を, 書き出して読み直すと同じ値になる
    ことと, 説明に複素数の型が残ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 標準化をせずに書き出した値は, complex64 にした元の値そのもの
    x, y = waves(), waves(channels=1, seed=1)
    np.savez(tmp_path / "a.npz", x=x, y=y)
    data = load_data(tmp_path / "a.npz")
    assert data.load_item(3).dtype == np.complex128
    export_dataset(data, {**RECIPE, "item_steps": []}, tmp_path / "raw")
    dataset = load_dataset(tmp_path / "raw")
    for split in ("train", "valid", "test"):
        inputs, targets = dataset.arrays(split)
        assert inputs.dtype == targets.dtype == np.complex64
        chosen = rows(dataset, split)
        np.testing.assert_array_equal(inputs, x[chosen].astype(np.complex64))
        np.testing.assert_array_equal(targets, y[chosen].astype(np.complex64))

    # 段階の間の約束の形. 実数のときに無い鍵は dtype と target_dtype だけ
    assert read_info(tmp_path / "raw")["arrays"] == {
        "input": {"name": "x", "shape": [2, 32], "channel_axis": 0,
                  "channels": ["x0", "x1"], "dtype": "complex64"},
        "target": {"name": "y", "shape": [1, 32], "channel_axis": 0,
                   "channels": ["y"], "dtype": "complex64"},
    }
    result = json.loads(json.dumps(model_inputs(tmp_path / "raw")))
    assert result["inputs"] == [
        {"name": "x", "shape": [None, 2, 32], "dtype": "complex64"}
    ]
    assert result["target_dtype"] == "complex64"
    assert result["target_shape"] == [1, 32] and result["outputs"] == 1


def test_standardize_keeps_phase(tmp_path: Path) -> None:
    """
    標準化が, 位相を変えずにチャンネルごとの大きさだけをそろえ, 戻すと元の
    値になることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    x, y = waves(), waves(seed=1)
    np.savez(tmp_path / "a.npz", x=x, y=y)
    export_dataset(load_data(tmp_path / "a.npz"), RECIPE, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    inputs, targets = dataset.arrays("train")
    original = x[rows(dataset, "train")]

    # 引く値は 0, 割る値は学習用の大きさの二乗平均平方根
    scale = model_inputs(tmp_path / "out")["input_scale"]
    assert scale["center"] == [0.0, 0.0]
    power = np.sqrt((np.abs(original) ** 2).mean(axis=(0, 2)))
    np.testing.assert_allclose(scale["scale"], power, rtol=1e-12)
    assert power[0] > 500 * power[1]
    np.testing.assert_allclose(
        (np.abs(inputs) ** 2).mean(axis=(0, 2)), 1, rtol=1e-5
    )

    # 位相はそのままで, 割った値を掛けると元の値
    turned = inputs * original.conj()
    np.testing.assert_allclose(np.angle(turned), 0, atol=1e-6)
    restored = inputs * np.array(scale["scale"])[:, None]
    np.testing.assert_allclose(restored, original, rtol=1e-6)

    # 正解は元の単位のまま
    np.testing.assert_array_equal(
        targets, y[rows(dataset, "train")].astype(np.complex64)
    )


def test_one_side_is_complex(tmp_path: Path) -> None:
    """
    入力と正解の片方だけが複素数の組 (強さから波を復元する課題など) と,
    複素数の入力からクラスを予測する組を書き出せることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 実数の側の説明には dtype を書かない
    wave = waves(channels=1)
    power = np.abs(wave) ** 2
    for name, x, y, kinds in (
        ("restore", power, wave, ("float32", "complex64")),
        ("detect", wave, power, ("complex64", "float32")),
    ):
        np.savez(tmp_path / f"{name}.npz", x=x, y=y)
        data = load_data(tmp_path / f"{name}.npz")
        export_dataset(data, RECIPE, tmp_path / name)
        pair = load_dataset(tmp_path / name).arrays("train")
        assert tuple(str(side.dtype) for side in pair) == kinds
        sides = read_info(tmp_path / name)["arrays"]
        for key, kind in zip(("input", "target"), kinds):
            assert ("dtype" in sides[key]) == (kind == "complex64")
        assert ("target_dtype" in model_inputs(tmp_path / name)) == (
            name == "restore"
        )

    # 実数の入力の標準化は, 今までどおり平均を引く
    scale = model_inputs(tmp_path / "restore")["input_scale"]
    assert scale["center"][0] > 1

    # 正解が 1 件に 1 つの値なら, 正解は表の列
    np.savez(tmp_path / "class.npz", x=wave, y=np.arange(20) % 2)
    data = load_data(tmp_path / "class.npz")
    recipe = {**profile(data)["items"]["recommended"],
              "split": RECIPE["split"]}
    export_dataset(data, recipe, tmp_path / "class")
    inputs, labels = load_dataset(tmp_path / "class").arrays("train")
    assert inputs.dtype == np.complex64 and labels.dtype == np.int64


def write_folder(root: Path, name: str, values: np.ndarray) -> None:
    """
    1 件ずつの .npy をフォルダに書く関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    name: str
        フォルダの名前 (inputs か targets)
    values: np.ndarray
        先頭の軸が件の配列

    Returns
    ----------
    None
    """
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    for index, value in enumerate(values):
        np.save(folder / f"{index:02}.npy", value)


def test_folder(tmp_path: Path) -> None:
    """
    1 件 1 ファイルのフォルダからも同じ値で書き出し, 複素数と実数の混ざった
    フォルダは止めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    x, y = waves().astype(np.complex64), waves(channels=1, seed=1)
    write_folder(tmp_path / "set", "inputs", x)
    write_folder(tmp_path / "set", "targets", y)
    data = load_data(tmp_path / "set")
    np.testing.assert_allclose(
        data.frame["target_max"], np.abs(y).max(axis=(1, 2))
    )
    export_dataset(data, {**RECIPE, "item_steps": []}, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    inputs, targets = dataset.arrays("train")
    chosen = [int(Path(place).stem)
              for place in dataset.frames["train"]["path"]]
    np.testing.assert_array_equal(inputs, x[chosen])
    np.testing.assert_array_equal(targets, y[chosen].astype(np.complex64))

    # 実数の件を複素数とみなすと位相が全て 0 になるので, 件の名前を挙げて
    # 止める
    np.save(tmp_path / "set/inputs/07.npy", np.abs(x[7]))
    with pytest.raises(ValueError, match=(
        r"混ざっています。複素数でない件が 1 件あります "
        r"\(例: inputs/07.npy は実数\)"
    )):
        load_data(tmp_path / "set")


def test_single_complex_target(tmp_path: Path) -> None:
    """
    1 件に 1 つの複素数 (反射の係数など) の正解を, 表の列ではなく長さ 1 の
    配列として書き出すことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    x, y = waves(), waves(channels=1, seed=1)[:, 0, 0]
    np.savez(tmp_path / "a.npz", x=x, y=y, case=np.repeat(np.arange(5), 4))
    write_folder(tmp_path / "set", "inputs", x)
    write_folder(tmp_path / "set", "targets", y)
    for name, out in (("a.npz", "file"), ("set", "folder")):
        data = load_data(tmp_path / name)
        assert data.source["arrays"]["target"]["shape"] == [1, 1]
        export_dataset(data, RECIPE, tmp_path / out)
        _, targets = load_dataset(tmp_path / out).arrays("train")
        assert targets.shape == (12, 1, 1)
        assert np.isin(targets.ravel(), y.astype(np.complex64)).all()

    # 同じ件数の実数の列は, 今までどおり表の列
    data = load_data(tmp_path / "a.npz")
    assert "case" in data.frame and "y" not in data.frame
    assert data.source["array_choice"]["values"] == ["case"]


@pytest.mark.parametrize("value, words", [
    (complex(1, np.nan), r"1 件あります \(例: x\[3\]\)"),
    (complex(np.inf, 1), r"1 件あります \(例: x\[3\]\)"),
    (complex(0, -1e300), r"float32 で表せない件が 1 件あります"),
])
def test_refused_values(tmp_path: Path, value: complex, words: str) -> None:
    """
    実部か虚部のどちらかだけがおかしい値も, 読み込みと新しい 1 件の両方で
    止めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    value: complex
        1 か所だけに入れる値
    words: str
        エラーの文にある言葉 (正規表現)

    Returns
    ----------
    None
    """
    good = waves()
    np.savez(tmp_path / "good.npz", x=good, y=good)
    export_dataset(load_data(tmp_path / "good.npz"), RECIPE, tmp_path / "out")
    bad = good.copy()
    bad[3, 1, 5] = value
    np.savez(tmp_path / "bad.npz", x=bad, y=good)
    with pytest.raises(ValueError, match=words):
        load_data(tmp_path / "bad.npz")
    write_folder(tmp_path / "set", "inputs", bad)
    write_folder(tmp_path / "set", "targets", good)
    with pytest.raises(ValueError, match="1 件あります"):
        load_data(tmp_path / "set")
    with pytest.raises(ValueError, match="配列に"):
        load_dataset(tmp_path / "out").transform_item(bad[3])


def test_new_item(tmp_path: Path) -> None:
    """
    新しい 1 件に学習のときと同じ標準化をかけることと, 実数と複素数を取り
    違えた配列を断ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    x, y = waves(), waves(seed=1)
    np.savez(tmp_path / "a.npz", x=x, y=y)
    recipe = {**RECIPE, "split": {"method": "none"}}
    export_dataset(load_data(tmp_path / "a.npz"), recipe, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    np.save(tmp_path / "new.npy", x[4])
    for item in (tmp_path / "new.npy", x[4]):
        np.testing.assert_array_equal(
            dataset.transform_item(item), dataset.arrays("train")[0][4]
        )
    side = dataset.info["arrays"]["target"]
    np.testing.assert_array_equal(
        align_target_array(y[4], side), y[4].astype(np.complex64)
    )

    # 位相の無い実数を, 位相が全て 0 の複素数とみなさない
    with pytest.raises(ValueError, match="渡した配列は実数ですが、学習に"):
        dataset.transform_item(np.abs(x[4]))
    with pytest.raises(ValueError, match="複素数の配列を渡してください。"):
        align_target_array(np.abs(y[4]), side)

    # 実数で学習したデータセットに渡した複素数から, 虚部を黙って捨てない
    np.savez(tmp_path / "real.npz", x=x.real, y=y.real)
    export_dataset(load_data(tmp_path / "real.npz"), recipe, tmp_path / "r")
    with pytest.raises(ValueError, match="渡した配列は複素数ですが、学習に"):
        load_dataset(tmp_path / "r").transform_item(x[4])


def test_magnitude_and_phase(tmp_path: Path) -> None:
    """
    分析が, チャンネルごとの大きさと位相の統計と, 件ごとの大きさの列を返す
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 つ目は位相が 3 rad の周り (π をまたぐ), 2 つ目は位相がばらばら,
    # 3 つ目は全て 0
    rng = np.random.default_rng(0)
    size = rng.uniform(1, 2, (20, 3, 400)) * [[1], [1], [0]]
    angle = rng.normal(3, 0.3, (20, 3, 400))
    angle[:, 1] = rng.uniform(-np.pi, np.pi, (20, 400))
    x = size * np.exp(1j * angle)
    np.savez(tmp_path / "a.npz", x=x, y=x)
    data = load_data(tmp_path / "a.npz", input_axis="first")
    result = profile(data)
    json.dumps(result, allow_nan=False)
    first, second, third = result["items"]["input"]["stats"]
    assert first["mean"] == pytest.approx(size[:, 0].mean())
    assert first["std"] == pytest.approx(size[:, 0].std())
    assert first["min"] == pytest.approx(size[:, 0].min())
    assert first["max"] == pytest.approx(size[:, 0].max())
    assert first["phase_mean"] == pytest.approx(3, abs=0.02)
    assert first["phase_alignment"] == pytest.approx(
        np.exp(-0.3 ** 2 / 2), abs=0.01
    )
    assert second["phase_alignment"] < 0.05
    assert third["phase_mean"] is None and third["phase_alignment"] is None
    messages = [item["message"] for item in result["findings"]
                if item["code"] == "constant_channels"]
    assert len(messages) == 2
    assert messages[0].startswith("入力のチャンネル x2 は、")

    # 実数の統計には位相の値が無い
    np.savez(tmp_path / "r.npz", x=x.real, y=x)
    stats = profile(load_data(tmp_path / "r.npz"))["items"]["input"]["stats"]
    assert set(stats[0]) == {"name", "mean", "std", "min", "max"}

    # 件ごとの列は大きさの値
    np.testing.assert_allclose(data.frame["max"], size.max(axis=(1, 2)))
    np.testing.assert_allclose(data.frame["mean"], size.mean(axis=(1, 2)))

    # 前と後の見本も複素数
    shown = preview_items(data, RECIPE, count=1)["items"][0]
    assert shown["before"].dtype == np.complex128
    assert shown["after"].dtype == np.complex64


def test_polar_channels() -> None:
    """
    画面で描くために, 複素数の 1 件を大きさと位相のチャンネルに分けることを
    確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    item = waves()[0]
    values, names = polar_channels(item, ["a", "b"])
    assert names == ["a の大きさ", "a の位相", "b の大きさ", "b の位相"]
    assert values.shape == (4, 32) and values.dtype == np.float64
    np.testing.assert_allclose(
        values[[0, 2]] * np.exp(1j * values[[1, 3]]), item
    )

    # 実数はそのまま
    values, names = polar_channels(item.real, ("a", "b"))
    assert names == ["a", "b"]
    np.testing.assert_array_equal(values, item.real)


def test_complex_findings(tmp_path: Path) -> None:
    """
    複素数として読んだことと, 位相の無い複素数を気付きで伝え, 位相だけが
    違う波を「全ての位置で同じ値」としないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 入力は大きさが全て 1 の波, 正解は絶対値を複素数の型で保存したもの
    wave = waves(channels=1)
    phase = np.exp(1j * np.round(np.angle(wave)) * np.pi / 2).round()
    np.savez(tmp_path / "a.npz", x=phase, y=np.abs(wave) + 0j)
    found = findings(load_data(tmp_path / "a.npz"))
    assert "constant_channels" not in found
    assert found["complex_values"]["message"].startswith(
        "入力 x と正解 y は複素数の配列として読みました。"
    )
    message = found["constant_phase"]["message"]
    assert message.startswith("正解のチャンネル y は複素数ですが、")

    # 値も位相も同じなら, 同じ値の気付きだけ
    np.savez(tmp_path / "b.npz", x=np.full_like(wave, 1 + 2j), y=wave)
    found = findings(load_data(tmp_path / "b.npz"))
    assert "入力のチャンネル x は" in found["constant_channels"]["message"]
    assert "constant_phase" not in found

    # 実数の組には出さない
    np.savez(tmp_path / "c.npz", x=wave.real, y=wave.imag)
    found = findings(load_data(tmp_path / "c.npz"))
    assert not {"complex_values", "constant_phase"} & set(found)


def test_not_a_table(tmp_path: Path) -> None:
    """
    2 次元の複素数の配列を, 虚部の消える表ではなく数値の配列として読む
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    wave = waves(channels=1)[:, 0]
    np.savez(tmp_path / "pair.npz", x=wave, y=wave[:, ::-1])
    np.save(tmp_path / "new.npy", wave)
    for name in ("pair.npz", "new.npy"):
        assert detect(tmp_path / name)[0]["loader"] == "array_file"
        with pytest.raises(ValueError, match="は複素数なので、表の列に"):
            load_data(tmp_path / name, "npy")

    # 実数の 2 次元の配列は, 今までどおり表が先
    np.savez(tmp_path / "real.npz", x=wave.real, y=wave.imag)
    assert detect(tmp_path / "real.npz")[0]["loader"] == "npy"


def test_memory_counts_two_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    メモリの見込みが, 複素数の 1 つの値を実数の 2 倍と数えることを確認する
    関数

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
    # 20 件 x 32 個 x (複素数の 8 バイト + 実数の 4 バイト) の 3 倍
    wave = waves(channels=1)[:, 0]
    np.savez(tmp_path / "a.npz", x=wave, y=wave.real)
    needed = 20 * 32 * (8 + 4) * 3
    monkeypatch.setattr(arrays, "total_memory", lambda: needed * 2)
    assert len(load_data(tmp_path / "a.npz").frame) == 20
    monkeypatch.setattr(arrays, "total_memory", lambda: needed * 2 - 1)
    with pytest.raises(ValueError, match="メモリに載りません"):
        load_data(tmp_path / "a.npz")
