"""
学習用とテスト用に分けたフォルダと, 1 件ずつのフォルダに置いた画像と音声と点群のテスト

分割の名前 (train, test など) をクラスと取り違えずに, 書き出しの分け方に使えるか, 1 件
ずつのフォルダの名前をクラスとみなさないか, 前のバージョンのレシピが同じ分け方になるか
を確かめる
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from test_cloud_fields import write_table
from test_filepairs import SPLIT, found_codes, write_picture, write_sound

from ml_eda import (
    Data, detect, export_dataset, load_data, load_dataset, profile
)
from ml_eda.media import FOLDER_SPLIT

KINDS = ("audio", "pointcloud")

# 学習用とテスト用の件の数
COUNTS = {"train": 8, "test": 4}

# 列に書いた分け方で書き出すレシピ
GIVEN = {"task": "none", "split": {"method": "given", "column": FOLDER_SPLIT}}


def write_items(
    root: Path, kind: str, places: list[str], pressure: bool = False
) -> Path:
    """
    件の番号が中身から分かる画像か音声か点群を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    kind: str
        データの種類
    places: list[str]
        拡張子を除いた場所
    pressure: bool = False
        点群のファイルに, 点ごとの圧力も書くか

    Returns
    ----------
    root: Path
        書いたフォルダ. 番号 n の中身の一番大きい値は (n + 1) / 100
    """
    for number, place in enumerate(places, 1):
        ramp = np.linspace(-number / 100, number / 100, 32)
        file = root / place
        if kind == "image":
            write_picture(file.with_suffix(".png"), np.full((4, 4, 3), number))
        elif kind == "audio":
            write_sound(file.with_suffix(".wav"), ramp)
        else:
            table = {"x": ramp, "y": ramp ** 2, "z": 0 * ramp}
            if pressure:
                table["pressure"] = 2 * ramp
            write_table(file.with_suffix(".ply"), table)

    return root


def split_places(form: str) -> list[str]:
    """
    学習用とテスト用に分けた場所を並べる関数

    Parameters
    ----------
    form: str
        {split}, {kind} (chair か desk), {item} を入れた場所

    Returns
    ----------
    places: list[str]
        学習用の 8 件の後に, テスト用の 4 件
    """
    places = [
        form.format(split=split, kind=("chair", "desk")[item % 2],
                    item=f"{item:03}")
        for split, count in COUNTS.items() for item in range(count)
    ]

    return places


def split_numbers(
    data: Data, folder: Path, recipe: dict
) -> dict[str, list[int]]:
    """
    書き出して, 分割ごとの件の番号を中身から読む関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    folder: Path
        書くフォルダ
    recipe: dict
        レシピ

    Returns
    ----------
    numbers: dict[str, list[int]]
        分割の名前から, 小さい順の番号 (write_items が書いた 1 からの数)
    """
    # (画像の画素は, 255 で割った値で届く)
    scale = 255 if data.kind == "image" else 100
    export_dataset(data, recipe, folder)
    dataset = load_dataset(folder)
    numbers = {}
    for name in dataset.info["splits"]:
        items = np.asarray(dataset.arrays(name)[0])
        tops = items.reshape(len(items), -1).max(axis=1)
        numbers[name] = sorted(
            int(round(top * scale)) for top in tops.tolist()
        )

    return numbers


@pytest.mark.parametrize("kind", ("image", *KINDS))
@pytest.mark.parametrize("form, classes", [
    ("{split}/{item}", None),
    ("{split}/{kind}/{item}", {"chair", "desk"}),
    ("{kind}/{split}/{item}", {"chair", "desk"}),
    ("scans/{split}/{split}{item}/scan", None),
])
def test_split_folders_are_not_classes(
    tmp_path: Path, kind: str, form: str, classes: Optional[set]
) -> None:
    """
    分割の名前を列 folder_split に入れ, クラスは残りの段のフォルダから決めるか. 列に書
    いた分け方で書き出すと, フォルダのとおりに分かれるか
    """
    root = write_items(tmp_path / "data", kind, split_places(form))
    data = load_data(root)
    assert data.kind == kind and data.roles.get("label") == (
        None if classes is None else "label"
    )
    if classes is not None:
        assert {*data.frame["label"]} == classes
    assert data.source["folder_split"] == {
        "column": FOLDER_SPLIT, "counts": {
            name: COUNTS[name] for name in dict.fromkeys(
                data.frame[FOLDER_SPLIT]
            )
        }
    }
    told = found_codes(data)["folder_splits"]
    assert "train が 8 個" in told["message"]
    assert f"列「{FOLDER_SPLIT}」" in told["message"]
    assert "「列に書いた分け方」" in told["message"]
    [draft] = profile(data)["splits"]
    assert (draft["column"], draft["counts"]) == (FOLDER_SPLIT, COUNTS)
    taken = split_numbers(data, tmp_path / "taken", {**GIVEN, **{
        "split": draft["split"]
    }})
    assert taken["test"] == [*range(9, 13)] and len(taken["valid"]) == 2
    assert sorted(taken["train"] + taken["valid"]) == [*range(1, 9)]
    assert split_numbers(data, tmp_path / "out", GIVEN) == {
        "train": [*range(1, 9)], "test": [*range(9, 13)]
    }


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("form", ("{split}/{item}", "{split}/{kind}/{item}"))
def test_older_recipes_split_the_same(
    tmp_path: Path, kind: str, form: str
) -> None:
    """
    分割の名前を列 label に入れていた前のバージョンのレシピも, フォルダのとおりに分け,
    書き出したレシピには今の列の名前を書くか
    """
    root = write_items(tmp_path / "data", kind, split_places(form))
    older = {**GIVEN, "split": {"method": "given", "column": "label"}}
    numbers = split_numbers(load_data(root), tmp_path / "out", older)
    assert numbers == {"train": [*range(1, 9)], "test": [*range(9, 13)]}
    assert older["split"]["column"] == "label"
    written = load_dataset(tmp_path / "out").recipe["split"]
    assert written["column"] == FOLDER_SPLIT


@pytest.mark.parametrize("kind", ("image", *KINDS))
def test_single_item_folders_are_not_classes(
    tmp_path: Path, kind: str
) -> None:
    """
    1 つのフォルダに 1 件ずつなら, 名前は列 label に残してクラスの役割を外し, 2 件ある
    フォルダが 1 つでもあれば, 今までどおりクラスにするか
    """
    rooms = [f"room{number:02}/scan" for number in range(5)]
    data = load_data(write_items(tmp_path / "rooms", kind, rooms))
    assert data.roles == {"path": "path"}
    assert data.frame["label"].tolist() == [
        place.partition("/")[0] for place in rooms
    ]
    shared = write_items(tmp_path / "shared", kind, [*rooms, "room00/again"])
    assert load_data(shared).roles["label"] == "label"


@pytest.mark.parametrize("form", (
    "{split}{item}/scan", "{split}/{item}", "{split}/{split}{item}/scan"
))
def test_values_inside_are_used_without_classes(
    tmp_path: Path, form: str
) -> None:
    """
    クラスが無いと分かった点群では, ファイルの中の値が下書きに入り, 分けたフォルダの下
    がクラスなら, 今までのクラスのフォルダと同じく入らないか
    """
    root = write_items(tmp_path / "data", "pointcloud", split_places(form),
                       pressure=True)
    analysis = found_recipe(load_data(root))
    assert [item["name"] for item in analysis["materials"]] == ["pressure"]
    classed = write_items(tmp_path / "classed", "pointcloud",
                          split_places("{split}/{kind}/{item}"), pressure=True)
    assert found_recipe(load_data(classed)) is None


def found_recipe(data: Data) -> Optional[dict]:
    """
    分析の下書きを返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ

    Returns
    ----------
    recipe: Optional[dict]
        レシピに足す入力データと手順 (無ければ None)
    """
    from ml_eda import profile

    recipe = profile(data)["items"].get("recommended")

    return recipe


def test_values_beside_split_clouds(tmp_path: Path) -> None:
    """
    分けたフォルダの点群と点ごとの値の配列を, 種類が 3 つあっても点群として読み, 正しい
    組で書き出すか
    """
    root = write_items(tmp_path / "data", "pointcloud",
                       split_places("{split}/shape/{item}"))
    for file in root.rglob("*.ply"):
        points = load_data(file).load_item(0)["points"]
        for name, size in (("force", 1), ("heat", 2), ("pressure", 3)):
            place = file.parents[1] / name / f"{file.stem}.npy"
            place.parent.mkdir(exist_ok=True)
            np.save(place, (size * points[:, 0]).astype(np.float32))
    assert detect(root)[0]["loader"] == "pointcloud"
    data = load_data(root)
    export_dataset(data, {**GIVEN, **found_recipe(data)}, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    for split, count in COUNTS.items():
        held = dataset.materials(split)
        assert len(held["x"]) == count
        for name, size in (("force", 1), ("heat", 2), ("pressure", 3)):
            assert held[name][..., 0] == pytest.approx(
                size * held["x"][..., 0], abs=1e-6
            )


def test_deep_cloud_beside_photos_is_not_the_data(tmp_path: Path) -> None:
    """
    写真から作った 1 つの点群を深い所に添えたフォルダは, 今までどおり画像として読むか
    """
    root = write_items(tmp_path / "scene", "image",
                       [f"images/{number:03}" for number in range(3)])
    write_items(root, "pointcloud", ["sparse/0/points3D"])
    for name in ("cameras", "frames", "points3D", "rigs", "database"):
        (root / "sparse" / "0" / f"{name}.bin").write_bytes(b"\0" * 8)
    assert detect(root)[0]["loader"] == "image_folder"


def test_split_column_keeps_the_table(tmp_path: Path) -> None:
    """
    正解の表に同じ名前の列があれば, 表の値を残し, 別の名前の列に入れるか. 長い録音を
    区間に分けても, 区間ごとに分割の名前が残るか
    """
    root = write_items(tmp_path / "data", "audio", split_places(
        "{split}/{item}"
    ))
    data = load_data(root)
    rows = "\n".join(f"{place},mine" for place in data.frame["path"])
    (root / "metadata.csv").write_text(f"file_name,{FOLDER_SPLIT}\n{rows}\n")
    data = load_data(root)
    column = data.source["folder_split"]["column"]
    assert column != FOLDER_SPLIT and {*data.frame[column]} == {*COUNTS}
    assert {*data.frame[FOLDER_SPLIT]} == {"mine"}

    (root / "metadata.csv").unlink()
    parts = load_data(root, split_seconds=0.002)
    assert len(parts.frame) > len(data.frame)
    assert parts.frame[FOLDER_SPLIT].tolist() == [
        place.partition("/")[0] for place in parts.frame["file"]
    ]


def test_random_recipes_keep_the_label_error(tmp_path: Path) -> None:
    """
    分け方の列でない所に書いた label は読み替えずに, 列が無いことを伝えるか
    """
    root = write_items(tmp_path / "data", "audio", split_places(
        "{split}/{item}"
    ))
    with pytest.raises(ValueError, match="label"):
        export_dataset(load_data(root), {
            **SPLIT, "task": "classification", "target": "label"
        }, tmp_path / "out")
