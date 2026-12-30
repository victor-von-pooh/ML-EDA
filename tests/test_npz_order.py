"""
1 つの .npz に入れた配列を, 保存した順によらず同じに読むことと, 1 つの配列だけを表とし
て読んだときに, 使っていないほかの配列を伝えることを確認するテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from ml_eda import (
    Data, detect, export_dataset, guess_kinds, load_data, load_dataset,
    profile
)

# 件の数と, 寸法から断面を求める課題の配列 (寸法, 荷重, 断面, 場, 件と関係の無い座標
# の格子)
COUNT = 12
NUMBERS = np.random.default_rng(0)
SIZE, LOAD = NUMBERS.random((COUNT, 3)), NUMBERS.random((COUNT, 2))
FLAT = NUMBERS.random((COUNT, 1, 16, 16))
FIELD, GRID = NUMBERS.random((COUNT, 8, 9)), NUMBERS.random((30, 2))
LABEL = np.arange(COUNT) % 3


def saved(path: Path, **arrays: Any) -> Path:
    """
    配列を, 渡した順に 1 つの .npz に保存する関数

    Parameters
    ----------
    path: Path
        保存する場所
    **arrays: Any
        配列の名前から配列

    Returns
    ----------
    path: Path
        保存した場所
    """
    np.savez(path, **arrays)

    return path


def unread(data: Data) -> Optional[dict]:
    """
    使っていない配列の気付きを返す関数

    Parameters
    ----------
    data: Data
        読んだデータ

    Returns
    ----------
    found: Optional[dict]
        気付き (無ければ None)
    """
    found = next((item for item in profile(data)["findings"]
                  if item["code"] == "unread_arrays"), None)

    return found


def names_of(data: Data) -> tuple[str, Optional[str]]:
    """
    入力と正解にした配列の名前を返す関数

    Parameters
    ----------
    data: Data
        数値の配列のデータ

    Returns
    ----------
    names: tuple[str, Optional[str]]
        入力の名前と, 正解の名前 (無ければ None)
    """
    sides = data.source["arrays"]
    names = (sides["input"]["name"], (sides["target"] or {}).get("name"))

    return names


def test_two_arrays_in_any_order(tmp_path: Path) -> None:
    """
    寸法と断面は, どちらを先に保存しても数値の配列の組になる. 入力と正解を選べば, 同
    じ中身になり, 書き出したデータセットも同じになることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    items = []
    for name, arrays in (("a", {"size": SIZE, "flat": FLAT}),
                         ("b", {"flat": FLAT, "size": SIZE})):
        path = saved(tmp_path / f"{name}.npz", **arrays)
        assert detect(path)[0]["loader"] == "array_file"

        # 選ばなければ, 先に保存した方が入力になる
        assert names_of(load_data(path)) == tuple(arrays)
        data = load_data(path, input="size", target="flat")
        assert np.allclose(data.load_item(2).ravel(), SIZE[2])
        assert np.allclose(data.file_loader("flat[2]"), FLAT[2])
        recipe = profile(data)["items"]["recommended"]
        export_dataset(data, recipe, tmp_path / name)
        items.append(load_dataset(tmp_path / name).arrays("train"))
    for first, second in zip(*items):
        assert len(first) > 0 and np.array_equal(first, second)


@pytest.mark.parametrize("order", [
    ("size", "load", "flat"), ("flat", "load", "size"),
    ("load", "flat", "size"), ("size", "flat", "field"),
    ("grid", "size", "load", "flat"), ("size", "grid", "load", "flat")
])
def test_many_arrays_in_any_order(
    tmp_path: Path, order: tuple[str, ...]
) -> None:
    """
    3 つ以上の配列も, 保存した順によらず, 件の数が同じ配列の組として読む候補になる.
    件の数が違う座標の格子は, 先に保存しても入力にしないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    order: tuple[str, ...]
        配列の名前の, 保存する順

    Returns
    ----------
    None
    """
    held = {"size": SIZE, "load": LOAD, "flat": FLAT, "field": FIELD,
            "grid": GRID}
    path = saved(tmp_path / "a.npz", **{name: held[name] for name in order})
    names = [name for name in order if name != "grid"]
    assert detect(path)[0]["loader"] == "array_file"
    data = load_data(path)
    assert names_of(data) == (names[0], None)
    assert data.source["array_choice"]["unused"] == names[1:]
    [reading] = guess_kinds(path)["readings"]
    assert sorted(reading["names"]) == sorted(names)
    data = load_data(path, **reading["options"], target="flat")
    assert names_of(data)[1] == "flat"
    assert {item["name"] for item in data.source["paired_arrays"]} == (
        {*names} - {"flat", names_of(data)[0]}
    )


@pytest.mark.parametrize("wave", [
    NUMBERS.random((COUNT, 30)) + 1j, NUMBERS.random((COUNT, 3)) + 1j,
    NUMBERS.random(COUNT) + 1j, NUMBERS.random((COUNT, 1, 16, 16)) + 1j
])
def test_complex_responses_in_any_order(
    tmp_path: Path, wave: np.ndarray
) -> None:
    """
    寸法と, 複素数の応答 (周波数ごとの反射や透過) は, 応答が 2 次元以下でも, 1 件の値
    の数が寸法と同じでも, 保存した順によらず組になることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    wave: np.ndarray
        複素数の応答

    Returns
    ----------
    None
    """
    held = {"size": SIZE, "load": LOAD, "wave": wave, "grid": GRID}
    for order in (("size", "wave"), ("wave", "size"),
                  ("grid", "size", "wave")):
        path = saved(tmp_path / "a.npz", **{key: held[key] for key in order})
        assert detect(path)[0]["loader"] == "array_file"
        names = tuple(name for name in order if name != "grid")
        assert names_of(load_data(path)) == names
        data = load_data(path, input="size", target="wave")
        assert np.allclose(data.load_item(2).ravel(), SIZE[2])
        answer = data.file_loader("wave[2]")
        assert np.allclose(answer.ravel(), wave[2].ravel())

    # 3 つ以上なら, 求める配列を選べる
    path = saved(tmp_path / "b.npz", size=SIZE, load=LOAD, wave=wave)
    [reading] = guess_kinds(path)["readings"]
    assert reading["names"] == ["size", "load", "wave"]


def test_first_condition_tells_the_rest(tmp_path: Path) -> None:
    """
    条件の 2 次元の配列を先に保存した 3 つ以上の配列でも, 残りの配列も一緒に使う設定
    を伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = load_data(saved(tmp_path / "a.npz", size=SIZE, load=LOAD,
                           flat=FLAT))
    [found] = [item["message"] for item in profile(data)["findings"]
               if item["code"] == "guessed_arrays"]
    assert "使っていない配列 load、flat もあります" in found
    assert "「残りの配列も読む」を true" in found


def test_split_names_in_any_order(tmp_path: Path) -> None:
    """
    学習用とテスト用に分けた寸法と断面は, どの順でも学習用の組を読むことを確認
    する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    train = {"size_train": SIZE, "flat_train": FLAT}
    test = {"size_test": SIZE[:4], "flat_test": FLAT[:4]}
    for name, arrays in (("a", {**train, **test}), ("b", {**test, **train})):
        data = load_data(saved(tmp_path / f"{name}.npz", **arrays))
        assert names_of(data) == ("size_train", "flat_train")
        assert len(data.frame) == COUNT


@pytest.mark.parametrize(("arrays", "rest", "severity"), [
    ({"X": SIZE, "y": LABEL}, "y (12)", "warning"),
    ({"X_train": SIZE, "X_test": SIZE[:4], "y_train": LABEL,
      "y_test": LABEL[:4]}, "y_train (12)、X_test (4 x 3)、y_test (4)",
     "warning"),
    ({"data": FLAT.reshape(COUNT, -1), "names": np.array(["a", "b"]),
      "target": LABEL, "images": FLAT[:, 0], "note": np.array("手書き")},
     "target (12)、images (12 x 16 x 16)、names (2)、note (1 つの値)",
     "warning"),
    ({"X": SIZE, "names": np.array(["a", "b", "c"])}, "names (3)", "info"),
    ({"grid": GRID, "flat": FLAT}, "flat (12 x 1 x 16 x 16)", "warning"),
    ({"X": SIZE, **{f"note_{index}": np.zeros(2) for index in range(8)}},
     "note_4 (2)、note_5 (2) と、ほかの 2 個の配列", "info"),
])
def test_tables_stay_tables(
    tmp_path: Path, arrays: dict, rest: str, severity: str
) -> None:
    """
    特徴の表と番号, 学習用とテスト用の表, 画像の画素を 1 列に並べた特徴の表, 件の数の
    違う座標の格子は, 今までどおり先頭の配列の表として読み, 使っていない配列の名前と
    形, 使い方を伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    arrays: dict
        配列の名前から配列 (保存する順)
    rest: str
        使っていないと伝える配列の, 並びの終わりの方
    severity: str
        気付きの重さ

    Returns
    ----------
    None
    """
    path = saved(tmp_path / "a.npz", **arrays)
    first = next(iter(arrays))
    data = load_data(path)
    assert data.kind == "table"
    assert np.allclose(data.frame.to_numpy(), arrays[first])
    found = unread(data)
    assert found["severity"] == severity
    assert f"配列 {first} だけを表として読みました" in found["message"]
    assert f"{rest} は使っていません" in found["message"]
    assert "「数値の配列のファイル」を選んで" in found["message"]


def test_labels_only(tmp_path: Path) -> None:
    """
    番号だけの .npz も今までどおり表として読む. 数値の配列として読めないファイルでは,
    その読み方を勧めず, 配列が 1 つだけなら何も伝えないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = load_data(saved(tmp_path / "a.npz", label=LABEL, run=LABEL))
    assert data.kind == "table" and data.frame.shape == (COUNT, 1)
    message = unread(data)["message"]
    assert "run (12) は使っていません" in message
    assert "数値の配列のファイル" not in message and "csv" in message

    # どれを入力にするか決められない, 1 列だけの配列
    data = load_data(saved(tmp_path / "d.npz", a=SIZE[:, :1], b=SIZE[:, 1:2]))
    assert "数値の配列のファイル" not in unread(data)["message"]
    data = load_data(saved(tmp_path / "b.npz", label=LABEL))
    assert unread(data) is None and "unread_arrays" not in data.source
    np.save(tmp_path / "c.npy", SIZE)
    assert unread(load_data(tmp_path / "c.npy")) is None
