"""
1 件に 1 つの値だけの .npy (計算ごとの速さなど) を, 表の列として読むテスト

全ての件を 1 つにまとめた .npz と配列のファイルでは, 1 件に 1 つの値は表の列になる. 1
件 1 ファイルに分けて置いても, 同じ名前の同じ値の列になることを確かめる
"""
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from test_arraykinds import exported, found, write_kinds

from ml_eda import Data, guess_kinds, load_data

# 件の数
COUNT = 12

# 1 件ずつのファイルの場所
PLACES = {"folder": "{kind}/{index:03}", "runs": "run_{index:03}/{kind}",
          "names": "{index:03}_{kind}"}

# 1 件に 1 つの値
SPEED = np.linspace(1.0, 2.0, COUNT).astype(np.float32)
STATES = np.array(["steel", "copper", "tin"] * 4)

# 読み込みが作る列
MADE = {"path", "min", "max", "mean", "target", "target_min", "target_max",
        "target_mean"}


def fields(size: float) -> np.ndarray:
    """
    件の番号が分かる, 小さい場の並びを作る関数

    Parameters
    ----------
    size: float
        値の大きさ

    Returns
    ----------
    held: np.ndarray
        場の並び (件, 4, 5). 値は (番号 + 1) x 大きさ
    """
    held = np.arange(1, COUNT + 1)[:, None, None] * np.full((4, 5), size)

    return held


def write(
    root: Path, way: str, arrays: dict[str, Any]
) -> tuple[Path, str, dict]:
    """
    同じ配列を, 決めた置き方で置く関数

    Parameters
    ----------
    root: Path
        作業のフォルダ
    way: str
        置き方 (npz, stacked か, PLACES の名前)
    arrays: dict[str, Any]
        種類の名前から, 件ごとの配列の並び (None の件は置かない)

    Returns
    ----------
    options: tuple[Path, str, dict]
        場所, 読み込みの名前, 組にして読む設定
    """
    root = root / way
    root.mkdir(parents=True)
    if way == "npz":
        np.savez(root / "all.npz", **arrays)
        return root / "all.npz", "array_file", {"extra_arrays": True}
    for kind, items in arrays.items():
        if way == "stacked":
            np.save(root / f"{kind}.npy", items)
            continue
        for index, item in enumerate(items):
            if item is not None:
                name = PLACES[way].format(kind=kind, index=index)
                place = root / f"{name}.npy"
                place.parent.mkdir(parents=True, exist_ok=True)
                np.save(place, item)
    options = root, "array_folder", {
        "folders": "stacked" if way == "stacked" else "pair"
    }

    return options


def read(root: Path, way: str, arrays: dict, **more: Any) -> Data:
    """
    決めた置き方で置いた配列を, 組にして読む関数

    Parameters
    ----------
    root: Path
        作業のフォルダ
    way: str
        置き方
    arrays: dict
        write に渡す配列
    **more: Any
        読み込みの設定

    Returns
    ----------
    data: Data
        読み込んだデータ
    """
    place, loader, options = write(root, way, arrays)
    data = load_data(place, loader=loader, **options, **more)

    return data


@pytest.mark.parametrize("target", ["moved", "speed", None])
@pytest.mark.parametrize("way", PLACES)
def test_same_columns_as_packed(
    tmp_path: Path, way: str, target: Any
) -> None:
    """
    どの置き方でも, 値の列の名前と型と値, 正解にした列, 組の配列, 選べる配列が, 1 つ
    の .npz とまとめた配列で読んだときと同じになることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    way: str
        置き方
    target: Any
        正解に選ぶ種類 (None なら選ばない)

    Returns
    ----------
    None
    """
    arrays = {"force": fields(0.1), "speed": SPEED, "state": STATES,
              "turns": np.arange(COUNT), "moved": fields(0.01)}
    more = {} if target is None else {"target": target}
    data, *others = [read(tmp_path, name, arrays, **more)
                     for name in (way, "npz", "stacked")]
    for other in others:
        for name in ("speed", "state", "turns"):
            pd.testing.assert_series_equal(data.frame[name], other.frame[name])
        assert data.roles == other.roles
        assert {*data.frame} - MADE == {*other.frame} - MADE
        assert (data.source["array_choice"]["candidates"]
                == other.source["array_choice"]["candidates"])
        assert [
            item["column"] for item in data.source["paired_arrays"]
        ] == [item["column"] for item in other.source["paired_arrays"]]
    assert data.frame["speed"].tolist() == SPEED.tolist()
    values = data.source["array_kinds"]["values"]
    assert [item["column"] for item in values] == ["speed", "state", "turns"]


@pytest.mark.parametrize("shape", [(), (1,), (1, 1), (1, 1, 1), None])
def test_shapes_of_one_value(tmp_path: Path, shape: Any) -> None:
    """
    値が 1 つだけなら, MATLAB から移した (1, 1) などのどの形でも列にし, 正解にも選べて,
    まとめた .npz と同じ値になる. 1 件でも値が 2 つ以上なら, 今までどおり配列の場所の
    列にすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    shape: Any
        値の形 (None なら 2 つを混ぜる)

    Returns
    ----------
    None
    """
    given = [np.full((() if index % 2 else (1,)) if shape is None else shape,
                     value) for index, value in enumerate(SPEED)]
    arrays = {"force": fields(0.1), "speed": given, "moved": fields(0.01)}
    data = read(tmp_path / "even", "runs", arrays, target="moved")
    assert data.frame["speed"].tolist() == SPEED.tolist()
    assert not data.source["paired_arrays"]
    if shape is not None:
        for way in ("runs", "npz"):
            data = read(tmp_path / way, way, {
                "force": fields(0.1), "speed": np.stack(given)
            }, target="speed")
            assert data.roles["target"] == "speed"
            assert data.frame["speed"].tolist() == SPEED.tolist()

    # 1 件だけ, 値が 2 つ
    given[5] = np.ones(2, dtype=np.float32)
    data = read(tmp_path / "odd", "runs", arrays, target="moved")
    assert data.frame["speed"].iloc[0] == "run_000/speed.npy"
    [record] = data.source["paired_arrays"]
    assert record["column"] == "speed" and record["odd"] == 1
    assert not data.source["array_kinds"]["values"]


@pytest.mark.parametrize("held, kind", [
    (np.array([True, False] * 6), "b"), (np.arange(COUNT), "i"),
    (STATES.astype("S"), "U"),
    (np.arange(COUNT).astype("datetime64[D]"), "M"),
    (SPEED + 1j, None),
])
def test_types_of_values(tmp_path: Path, held: Any, kind: Any) -> None:
    """
    真偽, 整数, 文字, 日時の値は列にし, 表の列に書けない複素数と, 数と文字の混ざった値
    は今までどおりに扱うことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    held: Any
        件ごとの値
    kind: Any
        列の型の種類 (None なら列にしない)

    Returns
    ----------
    None
    """
    data = read(tmp_path, "folder", {
        "force": fields(0.1), "extra": [np.array(item) for item in held],
        "moved": fields(0.01)
    }, target="moved")
    values = data.source["array_kinds"]["values"]
    assert [item["place"] for item in values] == ["extra"] * (kind is not None)
    if kind == "U":
        assert data.frame["extra"].tolist() == STATES.tolist()
    elif kind is not None:
        assert data.frame["extra"].to_numpy().dtype.kind == kind

    # 数と文字が混ざれば, 数値の配列でないファイルの名前を伝える
    with pytest.raises(ValueError, match=r"extra/001\.npy は数値の配列では"):
        read(tmp_path / "mixed", "folder", {
            "force": fields(0.1), "moved": fields(0.01),
            "extra": [np.array(item) for item in [1.5, "steel"] * 6]
        }, target="moved")


def test_missing_values(tmp_path: Path) -> None:
    """
    ファイルの無い件と空の文字は欠損になり, 足りない件を気付きで伝えることを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    speed: list = [*SPEED]
    speed[3] = None
    data = read(tmp_path, "folder", {
        "force": fields(0.1), "speed": speed,
        "state": np.where(np.arange(COUNT) == 4, " ", STATES),
        "moved": fields(0.01)
    }, target="moved")
    assert data.frame["speed"].isna().tolist() == [
        index == 3 for index in range(COUNT)
    ]
    assert data.frame["state"].isna().sum() == 1
    codes = found(data)
    assert "force の配列 1 個に、組になる speed がありません (例: force/003" in (
        codes["paired_missing"]["message"]
    )
    assert "speed、state は 1 件に 1 つの値なので、表の列にしました。" in (
        codes["array_kinds"]["message"]
    )


def test_value_as_input(tmp_path: Path) -> None:
    """
    値を入力に選べることと, 正解の配列のほかに値しか無ければ, 選ばなくても入力になる
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pair = {"speed": SPEED, "moved": fields(0.01)}
    wide = {**pair, "angle": SPEED * 3}
    for name, arrays, given in (("both", pair, {"input": "speed"}),
                                ("only", pair, {}),
                                ("wide", wide, {"input": "speed"})):
        data = read(tmp_path / name, "folder", arrays, target="moved", **given)
        assert data.source["arrays"]["input"]["name"] == "speed"
        assert data.source["arrays"]["input"]["shape"] == [1, 1]
        assert data.roles["target"] == "target"
        assert data.load_item(2).ravel().tolist() == [SPEED[2]]
    assert data.frame["angle"].tolist() == (SPEED * 3).tolist()

    # 正解も選ばなければ, 1 つの .npz と同じく, 場を入力, 値を列にする
    data = read(tmp_path / "none", "folder", pair)
    assert data.source["arrays"]["input"]["name"] == "moved"
    assert "target" not in data.roles and "speed" in data.frame


@pytest.mark.parametrize("way", PLACES)
def test_only_values(tmp_path: Path, way: str) -> None:
    """
    1 件に 1 つの値の種類しか無ければ, 表にするように伝え, 組として読むことを勧めない
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    way: str
        置き方

    Returns
    ----------
    None
    """
    place, _, options = write(tmp_path, way, {
        "speed": SPEED, "angle": SPEED * 3
    })
    with pytest.raises(ValueError, match="1 つの値だけのデータは、表"):
        load_data(place, loader="array_folder", **options)
    assert guess_kinds(place) is None
    told = found(load_data(place, "array_folder")).get("pairable_files")
    assert "組として読めます" not in str(told)


@pytest.mark.parametrize("names", [("x", "y"), ("inputs", "targets")])
def test_answer_folder_of_values(tmp_path: Path, names: tuple) -> None:
    """
    入力と正解のフォルダに分けて置いた, 1 件に 1 つの値の正解が, フォルダの名前の列に
    なり, 書き出せることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    names: tuple
        入力と正解のフォルダの名前

    Returns
    ----------
    None
    """
    place, *_ = write(tmp_path, "folder", dict(zip(
        names, (fields(0.1), SPEED)
    )))
    data = load_data(place)
    assert data.roles["target"] == names[1]
    assert data.frame[names[1]].tolist() == SPEED.tolist()
    dataset = exported(data, tmp_path / "out")
    inputs, truth = dataset.arrays("train")
    assert np.allclose(truth.ravel(), 1 + (
        inputs[:, 0, 0, 0] / 0.1 - 1
    ) / (COUNT - 1), atol=1e-5)

    # 書き出した設定で読み直しても, 同じ正解になる
    again = load_data(place, **dataset.info["source"]["options"])
    assert again.roles == data.roles
    assert again.frame[names[1]].tolist() == SPEED.tolist()

    # 正解の名前の付いた値も, 組の中で正解になる
    data = read(tmp_path / "named", "runs", {
        "force": fields(0.1), "heat": fields(3.0), "label": STATES
    })
    assert data.roles["target"] == "label"
    assert data.frame["label"].tolist() == STATES.tolist()


def test_answer_values_of_splits(tmp_path: Path) -> None:
    """
    学習用とテスト用に分けたフォルダの, テスト用に値の正解が無ければ, 欠損にして件の
    数を伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write(tmp_path, "folder", {"train/x": fields(0.1), "train/y": SPEED,
                               "test/x": fields(0.2)[:5]})
    data = load_data(tmp_path / "folder")
    assert data.roles["target"] == "y"
    assert data.frame["y"].isna().sum() == 5 and len(data.frame) == 17
    told = found(data)["missing_targets"]
    assert "残りの 12 件" in told["message"] and told["columns"] == ["y"]


def test_values_of_frames(tmp_path: Path) -> None:
    """
    時刻ごとの件に分けるときは, 計算ごとの値はどの時刻にも同じ値, 時刻ごとの値はその
    時刻の値が入ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    times = np.arange(5.0)
    grid = np.random.default_rng(0).random((COUNT, 5, 4, 5))
    data = read(tmp_path, "runs", {
        "force": grid, "speed": SPEED, "moved": grid * 2,
        "clock": [times + 10 * index for index in range(COUNT)]
    }, input="force", target="moved", split_frames=True)
    assert len(data.frame) == 5 * COUNT
    assert data.frame["speed"].tolist() == np.repeat(SPEED, 5).tolist()
    assert data.frame["clock"].tolist()[:7] == [0, 1, 2, 3, 4, 10, 11]


def test_name_of_made_column(tmp_path: Path) -> None:
    """
    読み込みが作る列と同じ名前の値も, 別の名前の列にして, 正解に選べることと, 書き出
    した設定で読み直しても同じ正解になることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    arrays = {"force": fields(0.1), "heat": fields(3.0), "mean": SPEED}
    data = read(tmp_path, "folder", arrays, target="mean")
    assert data.roles["target"] == "mean_array"
    assert data.frame["mean_array"].tolist() == SPEED.tolist()
    assert "正解は mean です" in found(data)["array_kinds"]["message"]
    dataset = exported(data, tmp_path / "out")
    options = dataset.info["source"]["options"]
    again = load_data(tmp_path / "folder", **options)
    assert again.roles == data.roles
    assert again.source["array_choice"]["absent"] is None

    # 正解の無い新しいデータでは, 選んだ名前がそのまま残る
    place = write(tmp_path / "fresh", "folder", {
        "force": fields(0.1), "heat": fields(3.0)
    })[0]
    fresh = load_data(place, **options)
    assert "target" not in fresh.roles
    assert fresh.source["array_choice"]["absent"] == "mean_array"


def test_guess_of_values(tmp_path: Path) -> None:
    """
    読む前の推定で, 種類の名前に値も入れ, どれが値かを分けて返し, 配列が 2 つだけなら
    残りを正解と推定することを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write_kinds(tmp_path / "data", "run_{item:03}/{kind}")
    for index, folder in enumerate(sorted(root.iterdir())):
        np.save(folder / "angle.npy", np.float32(index))
    [first, *_] = guess_kinds(root)["readings"]
    assert first["names"] == ["angle", "force", "heat", "moved", "shape"]
    assert first["main"] == "force" and first["values"] == ["angle"]
    assert first["target"] is None
    for folder in root.iterdir():
        (folder / "heat.npy").unlink()
        (folder / "shape.npy").unlink()
    [first, *_] = guess_kinds(root)["readings"]
    assert first["target"] == "moved"
