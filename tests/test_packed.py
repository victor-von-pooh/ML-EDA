"""
1 つの .npz に 1 件の配列を 3 つ以上入れたデータ (力, 形, 温度, 動いた量を保存した
計算の結果など) のテスト

設定 extra_arrays を選ぶと, 書き出した配列が同じ件の組のままであること, 選ばなけれ
ば今までどおり入力と正解だけを読み, 使っていない配列を伝えることを確かめる
"""
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml_eda import (
    Data, export_dataset, guess_kinds, load_data, load_dataset, preview_items,
    profile
)

# 件の数と, 種類ごとの値の大きさ
COUNT = 20
SIZES = {"force": 0.05, "heat": 1.0, "moved": 0.002, "shape": 0.5}

# 残りの配列も読む設定で, 動いた量を正解にする
CHOSEN = {"extra_arrays": True, "input": "force", "target": "moved"}

# 予測するものを決めない書き出し
SPLIT = {"split": {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0}}


def write_packed(path: Path, count: int = COUNT, **more: Any) -> Path:
    """
    件の番号の分かる, 4 種類の配列を 1 つの .npz に書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    count: int = COUNT
        件の数
    **more: Any
        足す配列 (None なら, その名前の配列を除く). packed が True なら圧縮する

    Returns
    ----------
    path: Path
        書いたファイル. 値は (番号 + 1) x 種類の大きさ
    """
    save = np.savez_compressed if more.pop("packed", False) else np.savez
    steps = np.arange(1, count + 1, dtype=np.float64)[:, None, None]
    held = {kind: steps * size * np.ones((4, 5))
            for kind, size in SIZES.items()} | more
    save(path, **{name: array for name, array in held.items()
                  if array is not None})

    return path


def codes(data: Data) -> dict[str, dict]:
    """
    分析の気付きを, コードで引けるようにする関数

    Parameters
    ----------
    data: Data
        読み込んだデータ

    Returns
    ----------
    found: dict[str, dict]
        コードから気付き
    """
    found = {item["code"]: item for item in profile(data)["findings"]}

    return found


@pytest.mark.parametrize("packed", [False, True])
def test_extra_arrays(tmp_path: Path, packed: bool) -> None:
    """
    残りの配列が組の配列になり, 書き出しても同じ件の組のままであることを確認する関
    数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    packed: bool
        圧縮したファイルか

    Returns
    ----------
    None
    """
    path = write_packed(
        tmp_path / "membrane.npz", packed=packed,
        shape=np.asfortranarray(np.arange(1, COUNT + 1)[:, None, None]
                                * 0.5 * np.ones((4, 6)))
    )
    data = load_data(path, "array_file", **CHOSEN)
    record = data.source["array_kinds"]
    assert record["way"] == "array" and record["items"] == COUNT
    assert (record["main"], record["target"]) == ("force", "moved")
    assert {item["place"]: item["shape"]
            for item in data.source["paired_arrays"]} == {
        "heat": [4, 5], "shape": [4, 6]
    }
    assert data.frame["heat"].iloc[3] == "membrane.npz/heat[3]"

    # 読み方を伝え, 使っていない配列があるとは言わない
    found = codes(data)
    message = found["array_kinds"]["message"]
    assert "ファイルの中の配列の名前" in message and "20 件" in message
    assert "guessed_arrays" not in found

    # 画面での中身の表示
    assert preview_items(data, {}, count=1)

    # 書き出した 4 つの配列の値が, どの件でも同じ番号
    recipe = {**profile(data)["items"]["recommended"], **SPLIT,
              "item_steps": []}
    export_dataset(data, recipe, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    parts, truth = dataset.materials("train"), dataset.arrays("train")[1]
    numbers = parts["x"][:, 0, 0, 0] / SIZES["force"]
    assert {name: value.shape[1:] for name, value in parts.items()} == {
        "x": (1, 4, 5), "heat": (4, 5), "shape": (4, 6)
    }
    for name, value in (("heat", parts["heat"]), ("shape", parts["shape"]),
                        ("moved", truth[:, 0])):
        assert np.ptp(value, axis=(1, 2)).max() == 0
        np.testing.assert_allclose(value[:, 0, 0] / SIZES[name], numbers,
                                   rtol=1e-5)

    # 新しいデータは, 正解が無くても, 学習と同じ設定で読める
    fresh = write_packed(tmp_path / "new.npz", 3, packed=packed, moved=None)
    given = load_data(fresh, "array_file",
                      **dataset.info["source"]["options"])
    assert len(given.frame) == 3 and "target" not in given.frame
    assert [item["place"] for item in given.source["paired_arrays"]] == [
        "heat", "shape"
    ]
    assert given.load_item(1)[0, 0, 0] == pytest.approx(0.1)


def test_default_reading(tmp_path: Path) -> None:
    """
    設定を選ばなければ入力と正解だけを読み, 使っていない配列と, 一緒に使う設定を伝え
    ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = write_packed(tmp_path / "named.npz", x=np.ones((COUNT, 4, 5)),
                        y=np.ones((COUNT, 4, 5)), force=None, moved=None)
    data = load_data(path)
    assert "paired_arrays" not in data.source
    assert "array_kinds" not in data.source
    assert not {"heat", "shape"} & {*data.frame.columns}
    message = codes(data)["guessed_arrays"]["message"]
    assert "使っていない配列 heat、shape もあります" in message
    assert "「残りの配列も読む」を true に" in message

    # 正解の決まらないファイルでも伝える
    path = write_packed(tmp_path / "free.npz")
    message = codes(load_data(path))["guessed_arrays"]["message"]
    assert "使っていない配列 heat、moved、shape もあります" in message

    # 入力と正解だけのファイルでは, どちらの設定でも同じ列
    path = write_packed(tmp_path / "two.npz", heat=None, shape=None)
    plain, more = [load_data(path, "array_file", extra_arrays=extra)
                   for extra in (False, True)]
    assert plain.frame.equals(more.frame)
    assert more.source["paired_arrays"] == []
    assert guess_kinds(path) is None


def test_guess_packed(tmp_path: Path) -> None:
    """
    読み込む前の見分けが, 何も選ばないときの読み方と, 渡した設定での読み方の両方に合
    うことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    paths = [
        write_packed(tmp_path / "free.npz"),
        write_packed(tmp_path / "output.npz", output=np.ones((COUNT, 4, 5))),
        write_packed(tmp_path / "classes.npz", label=np.arange(COUNT) % 2),
    ]
    for path, plain, answer in zip(
        paths, (["force"], ["force", "output"], ["force", "label"]),
        (None, "output", None)
    ):
        guess = guess_kinds(path)
        assert guess["files"] == 1 and guess["clear"] == (len(plain) < 2)
        assert guess["plain"] == {"names": plain, "items": COUNT}, path.name
        (reading,) = guess["readings"]
        assert reading["options"] == {"extra_arrays": True}
        assert (reading["target"], reading["items"]) == (answer, COUNT)
        record = load_data(
            path, "array_file", **reading["options"]
        ).source["array_kinds"]
        assert record["names"] == reading["names"], path.name
        assert record["main"] == reading["main"]

    # 読めないファイルと, .npz でないファイル
    (tmp_path / "broken.npz").write_bytes(b"PK")
    np.save(tmp_path / "one.npy", np.ones((COUNT, 4, 5)))
    for name in ("broken.npz", "one.npy", "none.npz"):
        assert guess_kinds(tmp_path / name) is None, name


def test_left_out(tmp_path: Path) -> None:
    """
    件の数の違う配列と, 検証用に分けた配列は組にせず, 1 件に 1 つの値の配列は列のま
    まであることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = write_packed(
        tmp_path / "mixed.npz", grid=np.ones((7, 4, 5)),
        x_test=np.ones((COUNT, 4, 5)), run=np.arange(COUNT),
        words=np.array(["a"] * COUNT)
    )
    data = load_data(path, "array_file", **CHOSEN)
    assert [item["place"] for item in data.source["paired_arrays"]] == [
        "heat", "shape"
    ]
    assert data.frame["run"].tolist() == [*range(COUNT)]


def test_directions(tmp_path: Path) -> None:
    """
    x, y, z の 3 つがあるときに, y を正解と取り違えないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = write_packed(tmp_path / "wind.npz", **{
        name: np.ones((COUNT, 4, 5)) for name in "xyz"
    }, force=None, heat=None, moved=None, shape=None)
    (reading,) = guess_kinds(path)["readings"]
    assert reading["main"] == "x" and reading["target"] is None
    assert [*reading["names"]] == ["x", "y", "z"]

    # z を求めるときは, y も入力と一緒に使う
    data = load_data(path, "array_file", extra_arrays=True, target="z")
    assert [item["place"] for item in data.source["paired_arrays"]] == ["y"]


def test_bad_values(tmp_path: Path) -> None:
    """
    残りの配列に使えない値があれば, その配列と件を伝えて止めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    heat = np.ones((COUNT, 4, 5))
    heat[2, 0, 0] = np.nan
    path = write_packed(tmp_path / "lost.npz", heat=heat)
    data = load_data(path, "array_file", **CHOSEN)
    recipe = {**profile(data)["items"]["recommended"], **SPLIT,
              "item_steps": []}
    with pytest.raises(ValueError, match="lost.npz/heat の 3 番目"):
        export_dataset(data, recipe, tmp_path / "out")
