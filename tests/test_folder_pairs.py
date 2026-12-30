"""
1 件ずつのフォルダに, 件と違う同じ名前で置いた数値の配列の組のテスト

room00/scan.ply と room00/pressure.npy のような置き方で, 同じフォルダのものだけを組に
するか, フォルダに件が 2 つあるなど組が決まらないときは使わないかを確かめる
"""
import shutil
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from test_filepairs import write_picture, write_sound

from ml_eda import Data, export_dataset, load_data, load_dataset, profile
from ml_eda.items import write_ply

COUNT = 12

# 件の種類ごとの, ファイルの名前
FILES = {"image": "photo.png", "audio": "voice.wav", "pointcloud": "scan.ply"}


def write_rooms(
    root: Path, kind: str = "image", names: Sequence[str] = ("pose",),
    count: int = COUNT, file: str = ""
) -> Path:
    """
    1 件ずつのフォルダに, 件と配列を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    kind: str = "image"
        件の種類 (FILES のキー)
    names: Sequence[str] = ("pose",)
        配列の名前 ({i} はフォルダの番号). 値は, フォルダの番号と名前の順
    count: int = COUNT
        フォルダの数
    file: str = ""
        件のファイルの名前 (省くと FILES のもの)

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    rng = np.random.default_rng(0)
    for index in range(count):
        room = root / f"room{index:02}"
        room.mkdir(parents=True)
        place = room / (file or FILES[kind])
        if kind == "image":
            write_picture(place, rng.integers(
                0, 255, (6, 8, 3), dtype=np.uint8
            ))
        elif kind == "audio":
            write_sound(place, rng.uniform(-0.5, 0.5, 80))
        else:
            write_ply(place, {"points": rng.normal(size=(20, 3))})
        for order, name in enumerate(names):
            np.save(room / f"{name.format(i=index)}.npy",
                    np.full((3, 4), index + 100.0 * order))

    return root


def notes(data: Data) -> dict[str, str]:
    """
    分析の気付きの, コードから文への辞書を返す関数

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


@pytest.mark.parametrize("kind", FILES)
def test_rooms_are_pairs(tmp_path: Path, kind: str) -> None:
    """
    どの種類の件も, 同じフォルダの配列と組になり, 書き出しても組が崩れない
    """
    root = write_rooms(tmp_path / "data", kind, ("pose", "flow"))
    data = load_data(root)
    assert data.kind == kind
    records = {item["name"]: item for item in data.source["paired_arrays"]}
    assert {name: (item["layout"], item["count"], item["shape"])
            for name, item in records.items()} == {
        "flow": ("inside", COUNT, [3, 4]), "pose": ("inside", COUNT, [3, 4])
    }
    assert "unpaired_arrays" not in data.source
    told = notes(data)["paired_arrays"]
    assert "同じフォルダにある「" in told and "1 件ずつなので" in told
    assert f"room00/{FILES[kind]} と room00/" in told

    drafted = profile(data)["items"]["recommended"]
    export_dataset(data, {"task": "none", **drafted, "split": {
        "method": "random", "valid": 0.2, "test": 0.2, "seed": 0
    }}, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    seen = 0
    for split, frame in dataset.frames.items():
        arrays = dataset.materials(split)
        for row, place in enumerate(frame["path"]):
            room = float(place[4:6])
            assert (arrays["pose"][row] == room).all()
            assert (arrays["flow"][row] == room + 100).all()
            seen += 1
    assert seen == COUNT


@pytest.mark.parametrize("names, expected", [
    # 番号がフォルダごとに違う名前
    (("pose_{i:02}",), {"pose"}), (("{i}",), {"array"}),
    # 番号まで同じ名前と, 番号を除くと同じになる 2 つの名前
    (("layer1",), {"layer1"}), (("heat_2", "heat_3"), {"heat_2", "heat_3"}),
    # 番号を除くと同じ名前が, 1 つのフォルダに 2 つある
    (("a{i}_b0", "a{i}_b1"), set()),
])
def test_numbers_in_names(
    tmp_path: Path, names: tuple[str, ...], expected: set[str]
) -> None:
    """
    番号だけがフォルダごとに違う名前は 1 つの列にし, どのフォルダにもある名前は番号を
    残す
    """
    source = load_data(write_rooms(tmp_path / "data", names=names)).source
    records = source.get("paired_arrays") or []
    assert {item["column"] for item in records} == expected
    assert all(item["count"] == COUNT for item in records)
    assert bool(source.get("unpaired_arrays")) == (not expected)


def test_lost_and_extra_arrays(tmp_path: Path) -> None:
    """
    配列の無いフォルダと件の無いフォルダを伝え, 半分より少ない件にしか無い名前は使わない
    """
    root = write_rooms(tmp_path / "data", names=("pose", "rare"))
    for index in range(COUNT):
        if index >= 3:
            (root / f"room{index:02}" / "rare.npy").unlink()
    (root / "room01" / "pose.npy").unlink()
    (root / "room02" / "photo.png").unlink()
    data = load_data(root)
    [record] = data.source["paired_arrays"]
    assert (record["name"], record["count"]) == ("pose", COUNT - 2)
    assert record["missing_examples"] == ["room01/photo.png"]
    assert record["extra_examples"] == ["room02/pose.npy"]
    assert data.frame["pose"].isna().sum() == 1
    [rest] = data.source["unpaired_arrays"]
    assert rest["count"] == 3 and "rare" in rest["examples"][0]


def test_undecided_rooms_are_not_used(tmp_path: Path) -> None:
    """
    件が 2 つあるフォルダがあれば, どちらの分か決まらないので使わずに伝える
    """
    root = write_rooms(tmp_path / "data")
    shutil.copy(root / "room03" / "photo.png", root / "room03" / "again.png")
    data = load_data(root)
    assert "paired_arrays" not in data.source
    [rest] = data.source["unpaired_arrays"]
    assert rest["count"] == COUNT


def test_small_square_arrays_are_not_stacked(tmp_path: Path) -> None:
    """
    件の数と先頭の数が同じ配列が各フォルダにあっても, 全ての件をまとめた配列とは読まな
    い
    """
    data = load_data(write_rooms(tmp_path / "data", count=3))
    [record] = data.source["paired_arrays"]
    assert (record["layout"], record["shape"]) == ("inside", [3, 4])
    assert data.frame["pose"].tolist() == [
        f"room{index:02}/pose.npy" for index in range(3)
    ]


def test_one_new_room(tmp_path: Path) -> None:
    """
    1 件だけのフォルダも, 学習のときと同じ名前の組として読む
    """
    root = write_rooms(tmp_path / "data", "pointcloud", count=1)
    for place in (root, root / "room00"):
        [record] = load_data(place).source["paired_arrays"]
        assert (record["name"], record["count"]) == ("pose", 1)


@pytest.mark.parametrize("names, expected", [
    # フォルダの番号と同じ番号は, 桁のそろえ方が違っても除く
    (("pose_{i:02}",), {"pose"}), (("pose_{i}",), {"pose"}),
    (("{i:02}",), {"array"}), (("pose_{i:02}", "flow_{i:02}"),
                               {"pose", "flow"}),
    # 違う番号と, 番号を除くと同じになる名前は, 番号を残す
    (("layer1",), {"layer1"}), (("layer4", "layer5"), {"layer4", "layer5"}),
])
def test_numbers_of_one_new_room(
    tmp_path: Path, names: tuple[str, ...], expected: set[str]
) -> None:
    """
    1 件だけを渡しても, 名前の番号がフォルダの番号と同じなら, 学習のときと同じく番号を除
    いた名前にする. フォルダをまとめたディレクトリを渡しても, 1 つのフォルダを渡しても
    同じ
    """
    root = write_rooms(tmp_path / "data", "pointcloud", names, count=6)
    for index in range(5):
        shutil.rmtree(root / f"room{index:02}")
    for place in (root, root / "room05"):
        records = load_data(place).source["paired_arrays"]
        assert {item["column"] for item in records} == expected


def test_number_of_the_item_itself(tmp_path: Path) -> None:
    """
    フォルダに番号が無くても, 件の名前と同じ番号は除く
    """
    root = write_rooms(tmp_path / "data", names=("depth_000",), count=1,
                       file="img_000.png")
    (root / "room00").rename(tmp_path / "shot")
    [record] = load_data(tmp_path / "shot").source["paired_arrays"]
    assert record["column"] == "depth"


def test_gathered_arrays_of_one_item(tmp_path: Path) -> None:
    """
    件ごとに 1 つの値を 1 つにまとめた配列は, 件が 1 つだけだと 1 件の配列と見分けられ
    ないので, 使わずに伝える. 1 件ずつのフォルダに入れたものは使う
    """
    root = write_rooms(tmp_path / "data", "pointcloud", count=1)
    np.save(root / "room00" / "speed.npy", np.ones(1))
    names = [item["name"] for item in load_data(root).source["paired_arrays"]]
    assert names == ["pose", "speed"]
    data = load_data(root / "room00")
    [record] = data.source["paired_arrays"]
    [rest] = data.source["unpaired_arrays"]
    assert record["name"] == "pose" and "speed" not in data.frame
    assert (rest["reason"], rest["count"]) == ("size", 1)
    assert "1 件だけ" in rest["examples"][0]


def test_partners_in_the_same_room(tmp_path: Path) -> None:
    """
    入力と正解の写真を同じフォルダに置いた組にも, 同じフォルダの配列を足せる
    """
    root = write_rooms(tmp_path / "data", file="noisy.png")
    for index in range(COUNT):
        shutil.copy(root / f"room{index:02}" / "noisy.png",
                    root / f"room{index:02}" / "clean.png")
    data = load_data(root, folders="pair")
    assert len(data.frame) == COUNT
    [record] = data.source["paired_arrays"]
    assert (record["layout"], record["count"]) == ("inside", COUNT)
    assert [value[:6] for value in data.frame["pose"]] == [
        value[:6] for value in data.frame["path"]
    ]
