"""
写真や音声の 1 件ごとに組にした数値の配列のテスト

読んで書き出した配列が, 元の件と同じ組のままかを, 置き方を変えて確かめる
"""
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    Data, check_place, export_dataset, load_data, load_dataset, model_inputs,
    prepare, profile
)

Image = pytest.importorskip("PIL.Image")

# 件数と, 1 件ごとの 3 x 4 の配列 (値で件を見分けられる)
COUNT = 20
POSES = np.arange(COUNT * 12, dtype=np.float32).reshape(COUNT, 3, 4)

# 予測するものを決めない書き出し
SPLIT = {"task": "none", "split": {
    "method": "random", "valid": 0.2, "test": 0.2, "seed": 0
}}


def write_items(
    folder: Path, kind: str = "image", names: Optional[list[str]] = None
) -> list[str]:
    """
    写真か音声のファイルを書く関数

    Parameters
    ----------
    folder: Path
        書くフォルダ
    kind: str = "image"
        image か audio
    names: Optional[list[str]] = None
        拡張子を除いた名前 (省くと 0000 から)

    Returns
    ----------
    places: list[str]
        ファイルの名前
    """
    names = names or [f"{index:04}" for index in range(COUNT)]
    folder.mkdir(parents=True, exist_ok=True)
    places = []
    for index, name in enumerate(names):
        if kind == "image":
            places.append(f"{name}.png")
            pixels = np.full((4, 6, 3), index, dtype=np.uint8)
            (folder / places[-1]).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(folder / places[-1])
            continue
        places.append(f"{name}.wav")
        with wave.open(str(folder / places[-1]), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(8000)
            file.writeframes(np.full(80, index, dtype=np.int16).tobytes())

    return places


def write_arrays(folder: Path, names: Optional[list[str]] = None) -> None:
    """
    1 件ごとの配列を, 1 つずつの .npy に書く関数

    Parameters
    ----------
    folder: Path
        書くフォルダ
    names: Optional[list[str]] = None
        拡張子を除いた名前 (省くと 0000 から)

    Returns
    ----------
    None
    """
    names = names or [f"{index:04}" for index in range(COUNT)]
    folder.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(names):
        np.save(folder / f"{name}.npy", POSES[index])


def exported(data: Data, out: Path, **changes: object) -> dict:
    """
    下書きのとおりに書き出し, 読み直した配列を, 元の件の名前で引ける形で返す
    関数

    Parameters
    ----------
    data: Data
        読んだデータ
    out: Path
        書き出す場所
    **changes: object
        レシピの書き換え

    Returns
    ----------
    held: dict
        件の場所から, 足した材料の名前ごとの配列
    """
    drafted = profile(data)["items"]["recommended"]
    info = export_dataset(data, {**SPLIT, **drafted, **changes}, out)
    assert info["format_version"] == 4
    dataset = load_dataset(out)
    held = {}
    for split in info["splits"]:
        arrays = dataset.materials(split)
        for row, place in enumerate(dataset.frames[split]["path"]):
            held[place] = {name: values[row]
                           for name, values in arrays.items() if name != "x"}

    return held


def messages(data: Data) -> dict[str, str]:
    """
    分析の気付きを, コードで引ける形で返す関数

    Parameters
    ----------
    data: Data
        読んだデータ

    Returns
    ----------
    found: dict[str, str]
        コードから文
    """
    found = {item["code"]: item["message"]
             for item in profile(data)["findings"]}

    return found


@pytest.mark.parametrize("kind", ["image", "audio"])
@pytest.mark.parametrize("layout, name", [
    ("beside", "array"), ("folder", "poses"), ("stacked", "poses"),
    ("column", "pose"), ("target", "target_array"),
])
def test_layouts(tmp_path: Path, kind: str, layout: str, name: str) -> None:
    """
    どの置き方でも, 学習のコードに届く配列が元の件と同じ組なことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        image か audio
    layout: str
        配列の置き方
    name: str
        学習のコードに届く名前

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    inner = "" if layout in ("beside", "column", "target") else "items/"
    places = write_items(root / inner, kind)
    if layout == "beside":
        write_arrays(root)
    elif layout == "folder":
        write_arrays(root / "poses")
    elif layout == "stacked":
        np.save(root / "poses.npy", POSES)
    else:
        # 表は件と違う順に並べる
        write_arrays(root / "held")
        table = pd.DataFrame({
            "file_name": places,
            "pose" if layout == "column" else "target": [
                f"held/{index:04}.npy" for index in range(COUNT)
            ],
        })
        table[::-1].to_csv(root / "metadata.csv", index=False)
    data = load_data(root)
    assert data.kind == kind and "label" not in data.frame.columns
    held = exported(data, tmp_path / "out")
    assert sorted(held) == [f"{inner}{place}" for place in places]
    for index, place in enumerate(places):
        got = held[f"{inner}{place}"]
        assert list(got) == [name]
        assert np.array_equal(got[name], POSES[index])

    # 形は, 読んだ記録にも書き出した説明にもある
    record = data.source["paired_arrays"][0]
    assert (record["name"], record["shape"]) == (name, [3, 4])
    entry = model_inputs(tmp_path / "out")["inputs"][1]
    assert (entry["name"], entry["shape"]) == (name, [None, 3, 4])
    assert name in messages(data)["paired_arrays"]
    if layout == "stacked":
        assert "items/0000" in messages(data)["paired_arrays"]


def test_no_arrays(tmp_path: Path) -> None:
    """
    配列の無いフォルダでは, 読んだ結果と書き出しが変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_items(tmp_path / "data")
    data = load_data(tmp_path / "data")
    assert not {"paired_arrays", "array_values", "unpaired_arrays"} & set(
        data.source
    )
    assert "recommended" not in profile(data)["items"]
    info = export_dataset(data, SPLIT, tmp_path / "out")
    assert info["format_version"] == 1 and info["notes"] == []


def test_folder_rules(tmp_path: Path) -> None:
    """
    学習用とテスト用のフォルダを混ぜず, 途中のフォルダが 1 つだけ違う配列を
    組にし, どの写真の分か決まらない配列は使わずに伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習用とテスト用で同じ名前の写真と, 2 種類の配列
    root = tmp_path / "splits"
    names = [f"{index:04}" for index in range(COUNT // 2)]
    for split, shift in (("train", 0), ("test", 100)):
        write_items(root / split / "images", names=names)
        for folder, sign in (("poses", 1), ("深度", -1)):
            (root / split / folder).mkdir()
            for index, name in enumerate(names):
                np.save(root / split / folder / f"{name}.npy",
                        np.full(2, sign * (index + shift)))
    data = load_data(root)
    held = exported(data, tmp_path / "out")
    assert len(held) == COUNT
    for place, got in held.items():
        value = int(Path(place).stem) + 100 * place.startswith("test")
        assert got["poses"].tolist() == [value] * 2
        assert got["array"].tolist() == [-value] * 2

    # 2 つのフォルダに同じ名前の写真があると, どちらの分か決まらない
    root = tmp_path / "classes"
    for folder in ("cat", "dog"):
        write_items(root / folder, names=names)
    write_arrays(root / "poses", names)
    data = load_data(root)
    assert "poses" not in data.frame.columns
    assert f"{len(names)} 個あり、使っていません" in (
        messages(data)["unpaired_arrays"]
    )


def test_partial_arrays(tmp_path: Path) -> None:
    """
    配列の無い件, 件の無い配列, 読めない配列を例を挙げて伝え, 下書きのとおりに
    書き出すと残りが正しい組になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    write_items(root / "images")
    write_arrays(root / "poses")
    (root / "poses" / "0003.npy").rename(root / "poses" / "9999.npy")
    np.save(root / "poses" / "0005.npy", np.array([{}], dtype=object),
            allow_pickle=True)
    np.savez(root / "camera.npz", focal=1.0)
    np.save(root / "lens.npy", np.eye(3))
    data = load_data(root)
    found = messages(data)
    assert "images/0003.png" in found["paired_missing"]
    assert "poses/9999.npy" in found["paired_extra"]
    assert "poses/0005.npy" in found["paired_unreadable"]
    assert "lens.npy (形 3 x 3)" in found["unpaired_arrays"]
    assert "camera.npz" in found["unpaired_arrays"]
    held = exported(data, tmp_path / "out")
    assert len(held) == COUNT - 2
    for place, got in held.items():
        assert np.array_equal(got["poses"], POSES[int(Path(place).stem)])

    # 行を絞らなければ, 直し方を伝えて止まる
    materials = profile(data)["items"]["recommended"]["materials"]
    with pytest.raises(ValueError, match="空の行があります"):
        export_dataset(
            data, {**SPLIT, "materials": materials}, tmp_path / "all"
        )


@pytest.mark.parametrize("wrong, code, message", [
    (np.zeros((2, 4)), "paired_shapes", "同じ形にそろえて"),
    (np.full((3, 4), np.nan), None, "0007.npy の中身を読めません"),
    (np.full((3, 4), 1e300), None, "float32 で表せない"),
])
def test_wrong_values(
    tmp_path: Path, wrong: np.ndarray, code: Optional[str], message: str
) -> None:
    """
    形の違う配列と, 学習に使えない値のある配列で, どの件かを伝えて止まることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    wrong: np.ndarray
        1 件だけに入れる配列
    code: Optional[str]
        読んだときの気付き (無ければ None)
    message: str
        書き出しのエラーの文に入る言葉

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    write_items(root / "images")
    write_arrays(root / "poses")
    np.save(root / "poses" / "0007.npy", wrong)
    data = load_data(root)
    if code is not None:
        assert "poses/0007.npy (形 2 x 4)" in messages(data)[code]
    with pytest.raises(ValueError, match=message):
        exported(data, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_stacked_order(tmp_path: Path) -> None:
    """
    名前の数字の桁がそろわないときに順を伝えることと, ラベルの表で除いた写真が
    あっても, まとめた配列の組がずれないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 0.png, 1.png, 10.png, ... の順
    root = tmp_path / "plain"
    places = write_items(root, names=[str(index) for index in range(COUNT)])
    np.save(root / "poses.npy", POSES)
    np.save(root / "weight.npy", np.arange(COUNT) / 2)
    data = load_data(root)
    assert "1、10、2" in messages(data)["paired_order"]
    order = {place: index for index, place in enumerate(sorted(places))}
    for place, got in exported(data, tmp_path / "out").items():
        assert np.array_equal(got["poses"], POSES[order[place]])

    # 1 件に 1 つの値は, 目的変数にも選べる列になる
    assert data.frame["weight"].tolist() == [
        order[place] / 2 for place in data.frame["path"]
    ]
    kept = prepare(data, {**SPLIT, "task": "regression", "target": "weight"})
    assert any("材料に選んでいない" in note for note in kept.notes)

    # 表に無い写真を除いても, 元の順の配列と組になる
    root = tmp_path / "labels"
    places = write_items(root / "images")
    np.save(root / "poses.npy", POSES)
    pd.DataFrame({"image": places[1::2], "label": ["a", "b"] * 5}).to_csv(
        root / "labels.csv", index=False
    )
    data = load_data(root)
    held = exported(data, tmp_path / "few")
    assert len(held) == COUNT // 2 and data.roles["label"] == "label"
    assert "paired_order" not in messages(data)
    for place, got in held.items():
        assert np.array_equal(got["poses"], POSES[int(Path(place).stem)])


def test_array_as_target(tmp_path: Path) -> None:
    """
    配列の場所の列を目的変数に選ぶと, 1 件ずつのクラスにせず, 選び方を伝えて
    止まることと, ラベルの列はそのまま使えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    places = write_items(root)
    write_arrays(root / "held")
    pd.DataFrame({
        "file_name": places, "target": [
            f"held/{index:04}.npy" for index in range(COUNT)
        ],
    }).to_csv(root / "metadata.csv", index=False)
    assert "ラベル" not in "".join(check_place(root)["notes"])
    data = load_data(root)
    for task in ("classification", "regression"):
        with pytest.raises(ValueError, match="材料に target_array を足して"):
            prepare(data, {**SPLIT, "task": task, "target": "target"})

    # クラスの列があれば, 今までどおりラベルの表
    pd.DataFrame({
        "file_name": places, "target": ["cat", "dog"] * (COUNT // 2)
    }).to_csv(root / "metadata.csv", index=False)
    assert load_data(root).frame["label"].tolist()[:2] == ["cat", "dog"]


def test_new_item(tmp_path: Path) -> None:
    """
    新しい 1 件の配列を学習のときと同じ形で読み, 表の列に書いた配列も材料に
    でき, フォルダの外を指す場所は読まないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_arrays(tmp_path / "held")
    np.save(tmp_path / "waves.npy", POSES * 1j)
    frame = pd.DataFrame({
        "size": np.arange(COUNT, dtype=float),
        "pose": [f"held/{index:04}.npy" for index in range(COUNT)],
        "wave": [f"waves.npy[{index}]" for index in range(COUNT)],
    })
    frame.to_csv(tmp_path / "table.csv", index=False)
    data = load_data(tmp_path / "table.csv")
    export_dataset(data, {
        **SPLIT,
        "steps": [{"op": "drop_columns", "columns": ["pose", "wave"]}],
        "materials": [
            {"name": "pose", "kind": "array", "column": "pose"},
            {"name": "wave", "kind": "array", "column": "wave"},
        ],
    }, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    for split, table in dataset.frames.items():
        arrays = dataset.materials(split)
        rows = table["size"].astype(int).tolist()
        assert np.array_equal(arrays["pose"], POSES[rows])
        assert np.array_equal(arrays["wave"], POSES[rows] * 1j)
    source = {"root": str(tmp_path / "held")}
    array = dataset.transform_material("pose", "0002.npy", source)
    assert array.dtype == np.float32 and np.array_equal(array, POSES[2])
    with pytest.raises(ValueError):
        dataset.transform_material("pose", "../waves.npy[0]", source)
    with pytest.raises(ValueError, match="99 番目の件がありません"):
        dataset.transform_material(
            "pose", "waves.npy[99]", {"root": str(tmp_path)}
        )
