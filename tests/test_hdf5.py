"""
HDF5 (.h5, .hdf5) を, 同じ中身の .npz と同じに読むテスト

1 つのファイルに何回分もの記録を入れたもの, 1 回を 1 つのファイルにして並べたフォルダ,
記録に分かれていない 1 つのファイルを, それぞれ同じ中身の .npz と比べる. 広げかけや使わ
なくなった物を残さないことと, ほかのファイルの中身を読まないことも確かめる
"""
import os
import re
import shutil
import sys
import tempfile
from collections import namedtuple
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from ml_eda import (
    Data, check_place, detect, export_dataset, load_data, load_dataset,
    is_hdf5, open_hdf5, profile, unpack_hdf5
)
from ml_eda import hdf5files
from ml_eda.arrays import NO_TARGET

# 記録の数 (番号の桁が変わる数)
COUNT = 12

# 1 回の記録の時刻の数と, 配列ごとの 1 時刻の形
STEPS = 8
SHAPES = {
    "actions": (2,), "next_obs/object": (3,), "obs/object": (3,),
    "obs/pose": (4,),
}

# HDF5 の先頭の目印
MARK = b"\x89HDF\r\n\x1a\n"


@pytest.fixture(autouse=True)
def own_temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    広げた物を置く一時フォルダを, テストごとに分ける関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        一時フォルダの場所を差し替える

    Returns
    ----------
    home: Path
        広げた物を置くフォルダ
    """
    root = tmp_path / "temp"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    home = root / hdf5files.CACHE_NAME

    return home


def record(index: int, shapes: Optional[dict] = None) -> dict:
    """
    1 回の記録の, 番号の分かる配列を作る関数

    Parameters
    ----------
    index: int
        記録の番号
    shapes: Optional[dict] = None
        配列ごとの 1 時刻の形 (None なら SHAPES)

    Returns
    ----------
    arrays: dict
        名前から配列. 値は, 記録の番号と時刻と配列の順で決まる
    """
    arrays = {
        name: np.full((STEPS, *shape), index, np.float32)
        + np.arange(STEPS, dtype=np.float32).reshape(
            -1, *[1] * len(shape)
        ) / 10 + order * 100
        for order, (name, shape) in enumerate((shapes or SHAPES).items())
    }

    return arrays


def write_hdf5(path: Path, arrays: dict, **options: Any) -> Path:
    """
    配列を HDF5 に書く関数

    Parameters
    ----------
    path: Path
        書く場所
    arrays: dict
        ファイルの中の場所から配列
    **options: Any
        create_dataset の設定 (圧縮など)

    Returns
    ----------
    path: Path
        書いた場所
    """
    h5py = pytest.importorskip("h5py")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        for name, array in arrays.items():
            file.create_dataset(name, data=array, **options)

    return path


def under(group: str, arrays: dict) -> dict:
    """
    配列の名前の前に, グループの名前を足す関数

    Parameters
    ----------
    group: str
        グループの場所
    arrays: dict
        名前から配列

    Returns
    ----------
    moved: dict
        グループの下の名前から配列
    """
    moved = {f"{group}/{name}": array for name, array in arrays.items()}

    return moved


def demos(name: str = "data/demo_{item}", count: int = COUNT) -> dict:
    """
    何回分もの記録を 1 つのファイルに入れる配列を作る関数

    Parameters
    ----------
    name: str = "data/demo_{item}"
        1 回の記録のグループの場所の形
    count: int = COUNT
        記録の数

    Returns
    ----------
    arrays: dict
        ファイルの中の場所から配列
    """
    arrays: dict = {}
    for index in range(count):
        arrays.update(under(name.format(item=index), record(index)))

    return arrays


def packs(root: Path) -> list[str]:
    """
    フォルダの中の .npz の場所を, 名前の順に並べる関数

    Parameters
    ----------
    root: Path
        フォルダ

    Returns
    ----------
    places: list[str]
        フォルダからの場所
    """
    places = sorted(
        file.relative_to(root).as_posix() for file in root.rglob("*.npz")
    )

    return places


def assert_same(
    data: Data, same: Data, folder: Path, chosen: Optional[dict] = None
) -> None:
    """
    2 つのデータの, 表, 気付き, 書き出した配列が同じかを確認する関数

    Parameters
    ----------
    data: Data
        HDF5 から読んだデータ
    same: Data
        .npz から読んだデータ
    folder: Path
        書き出すフォルダ
    chosen: Optional[dict] = None
        推奨のレシピから変える所 (None なら変えない)

    Returns
    ----------
    None
    """
    assert data.kind == same.kind
    assert data.source["loader"] == same.source["loader"]
    assert data.frame.equals(same.frame)
    results = [profile(item) for item in (data, same)]
    told = [item for item in results[0]["findings"]
            if item["code"] != "opened_hdf5"]
    assert told == results[1]["findings"]
    assert "opened_hdf5" == results[0]["findings"][0]["code"]

    # 元の場所と, 広げた場所は書き出さない
    written = []
    for name, held, result in zip("ab", (data, same), results):
        recipe = {**result["items"]["recommended"], "item_steps": [],
                  "split": {"method": "random", "valid": 0.2, "test": 0.2,
                            "seed": 0}, **(chosen or {})}
        export_dataset(held, recipe, folder / name)
        text = (folder / name / "dataset.yaml").read_text(encoding="utf-8")
        assert str(folder) not in text and "opened" not in text
        written.append(load_dataset(folder / name))
    for split in ("train", "valid", "test"):
        first, second = (item.materials(split) for item in written)
        assert [*first] == [*second]
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])
        first, second = (item.arrays(split)[1] for item in written)
        np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("options", [
    {}, {"compression": "gzip", "chunks": True}
])
def test_runs_same_as_npz(tmp_path: Path, options: dict) -> None:
    """
    何回分もの記録を入れた HDF5 を, 1 回を 1 つの .npz にしたフォルダと同じに読むこ
    とを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    options: dict
        HDF5 の書き方

    Returns
    ----------
    None
    """
    path = write_hdf5(tmp_path / "low.hdf5", demos(), **options)
    folder = tmp_path / "npz"
    folder.mkdir()
    for index in range(COUNT):
        arrays = record(index)
        np.savez(folder / f"demo_{index:02}.npz", **{
            name: arrays[name] for name in sorted(
                arrays, key=lambda name: (name.count("/"), name)
            )
        })
    reading = {"folders": "pair", "target": "actions"}
    data = load_data(path, "array_folder", **reading)
    assert_same(data, load_data(folder, "array_folder", **reading),
                tmp_path / "out")

    # 番号の順 (demo_2 が demo_10 より前) で, 元のグループの名前が残る
    assert [place.split(".")[0] for place in data.frame["path"]] == [
        f"demo_{index:02}" for index in range(COUNT)
    ]
    assert data.load_item(2).reshape(-1)[0] % 100 == 2.0

    # 記録には元の場所を残す
    assert data.source["path"] == str(path.resolve())
    assert data.source["size"] == path.stat().st_size


def test_files_same_as_npz(tmp_path: Path) -> None:
    """
    1 回を 1 つの HDF5 にして並べたフォルダを, .npz のフォルダと同じに読むことを確認
    する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    names = {"actions": "action", "obs/object": "observations/qpos",
             "obs/pose": "observations/images/top"}
    for index in range(6):
        arrays = {new: record(index)[old] for old, new in names.items()}
        write_hdf5(tmp_path / "h5" / f"episode_{index}.hdf5", arrays)
        (tmp_path / "npz").mkdir(exist_ok=True)
        np.savez(tmp_path / "npz" / f"episode_{index}.npz", **arrays)
    reading = {"folders": "pair", "target": "action"}
    data = load_data(tmp_path / "h5", "array_folder", **reading)
    assert_same(
        data, load_data(tmp_path / "npz", "array_folder", **reading),
        tmp_path / "out"
    )
    assert data.source["opened"] == [
        "HDF5 のファイル 6 個 (episode_0、episode_1 など) を、1 つずつ 1 件と"
        "して読みます。"
    ]

    # 説明のファイルは数えない. フォルダに 1 つだけなら, そのファイルを選んだのと同じ
    alone = tmp_path / "alone"
    shutil.copytree(tmp_path / "h5", alone, ignore=shutil.ignore_patterns(
        *[f"episode_{index}.hdf5" for index in range(1, 6)]
    ))
    (alone / "README.md").write_text("説明", encoding="utf-8")
    for place in (alone, alone / "episode_0.hdf5"):
        data = load_data(place, "array_folder", **reading)
        assert [place.split("/")[0] for place in data.frame["path"]] == [
            "episode_0.npz"
        ]


def write_tabled(
    root: Path, name: str, table: list[str], packed: bool = False
) -> Path:
    """
    1 件を 1 つのファイルにして並べ, 正解の表を横に置く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    name: str
        ファイルの名前の形 (拡張子は除く)
    table: list[str]
        表の, 件ごとの値の並び (場所の列は除く)
    packed: bool = False
        .npz で書くか (偽なら HDF5)

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    lines = ["file_name,speed,memo"]
    for index, values in enumerate(table):
        place = root / name.format(item=index, group="ab"[index % 2])
        place.parent.mkdir(parents=True, exist_ok=True)
        arrays = {key: value for key, value in record(index).items()
                  if key in ("actions", "obs/object")}
        if packed:
            np.savez(f"{place}.npz", **arrays)
        else:
            write_hdf5(Path(f"{place}.h5"), arrays)
        ending = "npz" if packed else "h5"
        lines.append(
            f"{place.relative_to(root).as_posix()}.{ending},{values}"
        )
    (root / "metadata.csv").write_text("\n".join(lines), encoding="utf-8")

    return root


@pytest.mark.parametrize("name,same_name", [
    ("case_{item:02}", "case_{item:02}"), ("run_{item}", "run_{item:02}"),
    ("{group}/case_{item}", "{group}/case_{item:02}"),
])
def test_table_same_as_npz(
    tmp_path: Path, name: str, same_name: str
) -> None:
    """
    横に置いた正解の表を, .npz の横に置いたときと同じに読むことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        HDF5 の名前の形
    same_name: str
        番号の桁をそろえた名前の形

    Returns
    ----------
    None
    """
    table = [f"{index * 0.5},NA" for index in range(COUNT)]
    root = write_tabled(tmp_path / "h5", name, table)
    npz = write_tabled(tmp_path / "npz", same_name, table, True)
    data, same = (load_data(place, target=NO_TARGET) for place in (root, npz))
    assert_same(data, same, tmp_path / "out", {
        "task": "regression", "target": "speed"
    })

    # 表の行は, 番号の順に並べ直しても同じ件に付く
    assert data.source["metadata"] == same.source["metadata"]
    for index, speed in enumerate(data.frame["speed"]):
        assert int(data.load_item(index).min()) == speed * 2

    # 表だけを書き換えたときは, 前に広げた表を使わない
    table[3] = "77,"
    write_tabled(root, name, table)
    again = load_data(root, target=NO_TARGET).frame
    assert again.loc[again["speed"] == 77, "memo"].isna().tolist() == [True]


def test_table_not_used(tmp_path: Path) -> None:
    """
    使えない表と, 横に置いたほかの種類のファイルを伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 表の行と結び付けられない, 何件も入ったファイル
    root = tmp_path / "runs"
    write_hdf5(root / "all.h5", demos())
    (root / "metadata.csv").write_text("file_name,speed\nall.h5,1", "utf-8")
    place, notes = open_hdf5(root)
    assert notes[-1] == hdf5files.TABLE_MESSAGE
    assert not (place / "metadata.csv").exists()

    # 場所の列の無い表は, .npz と同じ文で止まる
    table = ["1,x"] * 3
    root = write_tabled(tmp_path / "h5", "case_{item}", table)
    same = write_tabled(tmp_path / "npz", "case_{item}", table, True)
    texts = []
    for folder in (root, same):
        (folder / "metadata.csv").write_text("name,speed\na,1", "utf-8")
        with pytest.raises(ValueError) as caught:
            load_data(folder)
        texts.append(str(caught.value))
    assert texts[0] == texts[1] and "file_name" in texts[0]

    # ほかの種類のファイル. 説明のファイルは伝えない
    (root / "metadata.csv").unlink()
    (root / "photo.png").write_bytes(b"png")
    (root / "spare").mkdir()
    np.savez(root / "spare/old.npz", x=np.zeros(3))
    (root / "README.md").write_text("説明", encoding="utf-8")
    assert open_hdf5(root)[1][-1] == (
        "使わないものは、ほかの種類のファイル 2 個 (photo.png、old.npz)です。"
    )


def test_whole_same_as_npz(tmp_path: Path) -> None:
    """
    記録に分かれていない HDF5 を, 1 つの .npz と同じに読むことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    values = np.random.default_rng(0).normal(size=(40, 5, 6))
    arrays = {"force": values, "stress": values * 2,
              "infos/temp": values[:, 0, 0]}
    path = write_hdf5(tmp_path / "plate.h5", arrays)
    np.savez(tmp_path / "plate.npz", **arrays)
    data = load_data(path)
    assert_same(data, load_data(tmp_path / "plate.npz"), tmp_path / "out")
    assert "全ての配列を 1 つのファイルにまとめた" in data.source["opened"][0]


def test_single_group(tmp_path: Path) -> None:
    """
    グループが 1 つだけの HDF5 を, 1 回の記録として読むことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 何回分もの記録で学習した後の, 新しい 1 回. 配列の名前は学習のときと同じ
    path = write_hdf5(tmp_path / "new.hdf5", demos(count=1))
    place, notes = open_hdf5(path)
    assert place.name == "demo_0.npz"
    assert notes == [
        "HDF5 の中のグループは demo_0 の 1 つだけなので、その中の配列を 1 回の記"
        "録として読みます。"
    ]
    with np.load(place) as held:
        assert held.files == ["actions", "next_obs/object", "obs/object",
                              "obs/pose"]
        np.testing.assert_array_equal(held["actions"], record(0)["actions"])
    data = load_data(path, "array_folder", folders="pair",
                     input="obs/object", target="actions")
    assert data.frame["path"].tolist() == ["demo_0.npz/obs/object"]

    # 何個のファイルでも, 記録が 1 つずつならファイルの名前だけで分かる
    for index in range(3):
        write_hdf5(tmp_path / "many" / f"run_{index}.h5", demos(count=1))
    place, notes = open_hdf5(tmp_path / "many")
    assert packs(place) == ["run_0.npz", "run_1.npz", "run_2.npz"]
    assert "ファイル 3 個" in notes[0]


@pytest.mark.parametrize("name,count,expected", [
    # 上のグループ, 学習用とテスト用, 種類, 記録の中の時刻
    ("{item}", 3, ["0.npz", "1.npz", "2.npz"]),
    ("train/run_{item}", 2, ["train/run_0.npz", "train/run_1.npz"]),
    ("demo_0/step_{item}", 3,
     ["demo_0/step_0.npz", "demo_0/step_1.npz", "demo_0/step_2.npz"]),
])
def test_places(
    tmp_path: Path, name: str, count: int, expected: list[str]
) -> None:
    """
    記録のグループの上に分け方のグループがあれば, 名前に残すことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        記録のグループの場所の形
    count: int
        記録の数
    expected: list[str]
        広げた後の場所

    Returns
    ----------
    None
    """
    arrays = demos(name, count)
    if name.startswith("train"):
        arrays.update(demos(name.replace("train", "test"), count))
        expected = [place.replace("train", "test")
                    for place in expected] + expected
    place, _ = open_hdf5(write_hdf5(tmp_path / "all.h5", arrays))
    assert packs(place) == expected


def test_not_runs(tmp_path: Path) -> None:
    """
    並んだグループでも, 1 つが 1 回の記録ではない置き方を取り違えないことを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    field = {"x": np.zeros((9, 4, 4)), "y": np.zeros((9, 4, 4))}
    cases = {
        # 量ごとのグループ, カメラごとのグループ, 今と次の観測
        "fields": {**under("velocity", field), **under("vorticity", field)},
        "cameras": {**under("cam_0", field), **under("cam_1", field),
                    "action": np.zeros((9, 2))},
        "next": {**under("obs", field), **under("next_obs", field)},
        # 多いカメラと動作. 番号があっても中身の違うグループ
        "views": {
            **{f"cam_{index}/depth": np.zeros((9, 4, 4))
               for index in range(5)}, "action": np.zeros((9, 2)),
        },
        "stages": {"stage_1/force": np.zeros(9), "stage_2/heat": np.zeros(9)},
    }
    for name, arrays in cases.items():
        place, notes = open_hdf5(write_hdf5(tmp_path / f"{name}.h5", arrays))
        assert place.name == f"{name}.npz"
        with np.load(place) as held:
            assert {*held.files} == {*arrays}
        assert "グループの並びが無い" in notes[0]

    # 学習用とテスト用の名前だけなら, train.npz と test.npz に分けたのと同じ
    data = load_data(write_hdf5(tmp_path / "split.h5", {
        **under("train", field), **under("test", field)
    }))
    assert sorted(set(data.frame["folder_split"])) == ["test", "train"]
    assert "学習用とテスト用などに分けたデータ" in data.source["opened"][0]

    # 物の中の部品に番号があっても, 1 回の記録は外側のグループ
    arrays = {}
    for index in range(2):
        for part in range(5):
            arrays[f"demo_{index}/object_{part}/pose"] = np.zeros((9, 7))
        arrays[f"demo_{index}/actions"] = np.zeros((9, 2))
    place, _ = open_hdf5(write_hdf5(tmp_path / "objects.h5", arrays))
    assert packs(place) == ["demo_0.npz", "demo_1.npz"]


def test_told(tmp_path: Path) -> None:
    """
    使わなかった配列と, 一部の記録に無い配列を伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    arrays = {**demos(), "mask/train": np.array([b"demo_0"]),
              "grid": np.zeros(9)}
    del arrays["data/demo_3/obs/pose"]
    photos = np.zeros((STEPS, 40), np.uint8)
    photos[:, :3] = [0xff, 0xd8, 0xff]
    for index in range(COUNT):
        arrays[f"data/demo_{index}/obs/front"] = photos
    place, notes = open_hdf5(write_hdf5(tmp_path / "all.h5", arrays))
    assert notes[1:] == [
        "番号の順に並ぶように、名前の番号の桁をそろえます (demo_0 は demo_00)。",
        "一部の件に無い配列があります (obs/pose は 1 件に無い)。",
        "使わないものは、JPEG に圧縮したままの写真 12 個 (front)、文字の配列 "
        "1 個 (train)、記録のグループの外にある配列 1 個 (grid)です。",
    ]
    with np.load(place / "demo_00.npz") as held:
        assert "obs/front" not in held.files


def test_refused(tmp_path: Path) -> None:
    """
    読めない HDF5 を, 理由と直し方を書いた文で断ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    h5py = pytest.importorskip("h5py")
    words = write_hdf5(tmp_path / "words.h5", {"names": np.array([b"a"])})
    with pytest.raises(ValueError, match="読める数値の配列がありません。中にあ"):
        load_data(words)

    # 動作の前と後の観測を全て入れた記録
    arrays = demos("traj_{item}", 3)
    for name in [*arrays]:
        if name.endswith("obs/object"):
            arrays[name] = np.zeros((STEPS + 1, 3))
    longer = write_hdf5(tmp_path / "longer.h5", arrays)
    text = "object が 9 時刻、actions が 8 時刻で、観測が動作より 1 つ長く"
    with pytest.raises(ValueError, match=text):
        load_data(longer)

    # 関係の無い HDF5 の集まり, pandas の表, HDF5 でない中身
    for index in range(3):
        write_hdf5(tmp_path / "mixed" / f"{index}.h5",
                   {f"name{index}": np.zeros(9)})
        if index:
            with pytest.raises(ValueError, match="名前がそろっていない"):
                load_data(tmp_path / "mixed")
    table = write_hdf5(tmp_path / "table.h5", {"df/values": np.zeros(3)})
    with h5py.File(table, "a") as file:
        file["df"].attrs["pandas_type"] = "frame"
    with pytest.raises(ValueError, match="pandas の表"):
        load_data(table)
    (tmp_path / "text.h5").write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="HDF5 の形式ではない"):
        load_data(tmp_path / "text.h5")


def test_unknown_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    この PC で開けない圧縮の配列を, 開く前に伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        使える圧縮を無いことにする

    Returns
    ----------
    None
    """
    h5py = pytest.importorskip("h5py")
    path = write_hdf5(tmp_path / "all.h5", {"x": np.zeros((9, 3))},
                      compression="gzip")
    monkeypatch.setattr(h5py.h5z, "filter_avail", lambda code: False)
    with pytest.raises(ValueError, match="この PC では開けない圧縮"):
        load_data(path)


def test_other_files(tmp_path: Path) -> None:
    """
    ほかのファイルや場所を指す名前をたどらないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    h5py = pytest.importorskip("h5py")
    secret = write_hdf5(tmp_path / "secret.h5", {"key": np.ones((9, 3))})
    raw = tmp_path / "raw.bin"
    raw.write_bytes(b"\x01" * 108)
    path = write_hdf5(tmp_path / "all.h5", {"x": np.zeros((9, 3))})
    with h5py.File(path, "a") as file:
        file["outside"] = h5py.ExternalLink("secret.h5", "/key")
        file["lost"] = h5py.ExternalLink("nothing.h5", "/key")
        file["same"] = h5py.SoftLink("/x")
        file["loop/again"] = file["/"]
        file.create_dataset("raw", (9, 3), "f4", external=[(str(raw), 0, 108)])
        layout = h5py.VirtualLayout((9, 3), "f8")
        layout[:] = h5py.VirtualSource(str(secret), "key", (9, 3))
        file.create_virtual_dataset("virtual", layout)
    place, notes = open_hdf5(path)
    with np.load(place) as held:
        assert held.files == ["x"]
    assert "ほかのファイルの中身を指す配列 2 個 (raw、virtual)" in notes[-1]
    assert "ほかの場所を指す名前 3 個 (lost、outside、same)" in notes[-1]


def test_names(tmp_path: Path) -> None:
    """
    フォルダの外を指す名前のグループを中に置き, 重なる名前のグループを断ることを確認
    する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    arrays: dict = {}
    for name in ("a:1", "A_2", ".3", "b\\4", "..5"):
        arrays.update(under(name, {**record(0), "../out": np.zeros(5)}))
    place, notes = open_hdf5(write_hdf5(tmp_path / "all.h5", arrays))
    assert {*packs(place)} == {"a_1.npz", "A_2.npz", "_.3.npz", "b_4.npz",
                               "_..5.npz"}
    assert "使えない文字を置き換えます" in notes[1]
    with np.load(place / packs(place)[0]) as held:
        assert "_/out" in held.files

    # 大文字と小文字を区別しない OS では, 片方の中身が消える
    same = {**under("a:1", record(0)), **under("A_1", record(1))}
    with pytest.raises(ValueError, match="ファイルの名前にすると同じになる"):
        open_hdf5(write_hdf5(tmp_path / "same.h5", same))


def test_no_room(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    空きが足りなければ, 要る大きさと空きを伝えて, 広げ始めないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ディスクの空きを差し替える

    Returns
    ----------
    None
    """
    # 圧縮すると小さいが, 広げると 40 MB になる
    path = write_hdf5(tmp_path / "zeros.h5", {
        "x": np.zeros((50, 100_000), np.float64)
    }, compression="gzip")
    assert path.stat().st_size < 1e6
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda place: usage(
        10 ** 10, 0, 10 ** 9
    ))
    monkeypatch.setattr(hdf5files, "write_pack", None)
    text = "広げると 40 MB になりますが、空きは 1.0 GB です。1.1 GB 以上の空き"
    with pytest.raises(ValueError, match=re.escape(text)):
        unpack_hdf5(path, tmp_path / "out")
    assert not [*(tmp_path / "out").iterdir()]


def test_broken_inside(tmp_path: Path, own_temp: Path) -> None:
    """
    途中で読めなくなったときに, 広げかけも前の写しも壊さないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    own_temp: Path
        広げた物を置くフォルダ

    Returns
    ----------
    None
    """
    h5py = pytest.importorskip("h5py")
    path = write_hdf5(tmp_path / "all.h5", demos(count=3),
                      compression="gzip")
    place, _ = unpack_hdf5(path, tmp_path / "out")
    kept = {name: (place / name).read_bytes() for name in packs(place)}

    # 最後の記録の, 圧縮した中身だけを壊す
    with h5py.File(path, "r") as file:
        spot = file["data/demo_2/obs/pose"].id.get_chunk_info(0)
    with path.open("r+b") as stream:
        stream.seek(spot.byte_offset)
        stream.write(b"\x00" * spot.size)
    text = "/data/demo_2/obs/pose を読めません"
    with pytest.raises(ValueError, match=text):
        unpack_hdf5(path, tmp_path / "out")
    assert [item.name for item in (tmp_path / "out").iterdir()] == ["all"]
    assert kept == {
        name: (place / name).read_bytes() for name in packs(place)
    }
    with pytest.raises(ValueError, match=text):
        load_data(path)
    assert not [*own_temp.iterdir()]


@pytest.mark.parametrize("linked", ["case_1.h5", "metadata.csv"])
def test_links(tmp_path: Path, linked: str) -> None:
    """
    選んだフォルダの外を指すリンクを, .npz と同じに, 設定で選んだときだけ読むことを確
    認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    linked: str
        リンクにするファイル

    Returns
    ----------
    None
    """
    root = write_tabled(tmp_path / "h5", "case_{item}", ["1,x"] * 3)
    outside = tmp_path / linked
    (root / linked).replace(outside)
    (root / linked).symlink_to(outside)
    text = f"{linked} は読み込んだディレクトリの外を指すリンクなので読みません"
    for read in (load_data, open_hdf5,
                 lambda place: unpack_hdf5(place, tmp_path / "copy")):
        with pytest.raises(ValueError, match=re.escape(text)):
            read(root)
    assert not (tmp_path / "copy").exists()
    data = load_data(root, follow_links=True)
    assert len(data.frame) == 3 and "speed" in data.frame

    # 選んだもの自体はリンクでもよい. 広げた物が消えても読める
    link = tmp_path / "link.h5"
    link.symlink_to(write_hdf5(tmp_path / "blob", demos()))
    data = load_data(link)
    shutil.rmtree(open_hdf5(link)[0].parent)
    assert data.load_item(3).shape[-1] == STEPS


def test_reused(tmp_path: Path, own_temp: Path) -> None:
    """
    広げた物を使い回し, 使わなくなった物を消すことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    own_temp: Path
        広げた物を置くフォルダ

    Returns
    ----------
    None
    """
    path = write_hdf5(tmp_path / "all.h5", demos(count=3))
    place, notes = open_hdf5(path)
    stamp = (place / "demo_0.npz").stat().st_mtime_ns
    assert open_hdf5(path) == (place, notes)
    assert (place / "demo_0.npz").stat().st_mtime_ns == stamp
    if hasattr(os, "getuid"):
        assert own_temp.stat().st_mode & 0o077 == 0

    # OS が一部を片付けていれば, 広げ直す
    (place / "demo_1.npz").unlink()
    assert open_hdf5(path)[0] == place
    assert len(packs(place)) == 3

    # 元のファイルが変われば, 前の物を消して広げ直す
    write_hdf5(path, demos(count=4))
    newer = open_hdf5(path)[0]
    assert len(packs(newer)) == 4 and not place.exists()

    # ほかのファイルを読むときに, 1 日使っていない物を消す. このプロセスで使った物は
    # 残す
    other = write_hdf5(tmp_path / "other.h5", demos(count=2))
    os.utime(newer.parent, (0, 0))
    open_hdf5(other)
    assert newer.exists()
    hdf5files.USED.clear()
    os.utime(newer.parent, (0, 0))
    open_hdf5(other)
    assert not newer.exists()
    assert len([*own_temp.iterdir()]) == 1


def test_restored(tmp_path: Path, own_temp: Path) -> None:
    """
    読み込んだ後に広げた物が消えても, 元が同じなら広げ直し, 元も変わっていれば読み込
    み直すように伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    own_temp: Path
        広げた物を置くフォルダ

    Returns
    ----------
    None
    """
    path = write_hdf5(tmp_path / "all.h5", demos())
    data = load_data(path, folders="pair", target="actions")
    recipe = {
        **profile(data)["items"]["recommended"], "item_steps": [],
        "split": {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0}
    }
    assert recipe["materials"] and data.frame["target"].notna().all()
    export_dataset(data, recipe, tmp_path / "before")
    shutil.rmtree(own_temp)
    export_dataset(data, recipe, tmp_path / "after")
    written = [
        load_dataset(tmp_path / name) for name in ("before", "after")
    ]
    first, second = (item.materials("train") for item in written)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])

    # 一部だけが消えたとき
    packed = open_hdf5(path)[0] / "demo_05.npz"
    packed.unlink()
    assert data.load_item(5).min() == record(5)["obs/object"].min()
    assert data.file_loader("demo_05.npz/actions").min() == 5

    # 元も変わったときは, 件を除く案内を付けない
    write_hdf5(path, demos(count=3))
    shutil.rmtree(own_temp)
    for read in (lambda: data.load_item(0),
                 lambda: data.file_loader("demo_05.npz/actions"),
                 lambda: export_dataset(data, recipe, tmp_path / "lost")):
        with pytest.raises(ValueError) as caught:
            read()
        assert hdf5files.GONE_MESSAGE.rstrip("。") in str(caught.value)
        assert "除いて" not in str(caught.value)
    path.unlink()
    with pytest.raises(ValueError, match="読み込み直してください"):
        data.load_item(0)


def test_in_pieces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    大きい配列を分けて読んでも, 値と型が変わらないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        1 度に読む大きさを小さくする

    Returns
    ----------
    None
    """
    h5py = pytest.importorskip("h5py")
    monkeypatch.setattr(hdf5files, "BLOCK_BYTES", 100)
    rng = np.random.default_rng(0)
    arrays = {
        "big": rng.normal(size=(23, 3, 5)).astype(">f4"),
        "flags": rng.random(23) > 0.5, "count": rng.integers(0, 9, (23, 2)),
        "wave": rng.normal(size=(23, 2)) + 1j, "rate": np.array(30.0),
        "empty": np.zeros((0, 3)),
    }
    path = write_hdf5(tmp_path / "all.h5", {
        name: array for name, array in arrays.items() if array.ndim == 0
    })
    with h5py.File(path, "a") as file:
        for name, array in arrays.items():
            if array.ndim:
                file.create_dataset(name, data=array, maxshape=(
                    None, *array.shape[1:]
                ), chunks=(4, *array.shape[1:]))
        steps = [len(block) for block in hdf5files.read_blocks(file["big"])]
        assert steps == [4] * 5 + [3]
    with np.load(open_hdf5(path)[0]) as held:
        assert {*held.files} == {*arrays}
        for name, array in arrays.items():
            np.testing.assert_array_equal(held[name], array)
            assert held[name].dtype == array.dtype.newbyteorder("=")

    # 同じ中身なら, 広げたファイルも同じ
    first, second = (
        unpack_hdf5(path, tmp_path / name)[0].read_bytes() for name in "ab"
    )
    assert first == second


@pytest.mark.parametrize("name", ["runs", "files", "whole", "single"])
def test_looked_at_first(
    tmp_path: Path, own_temp: Path, name: str,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    中身を広げずに, 同じ中身の .npz と同じ読み込みを選ぶことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    own_temp: Path
        広げた物を置くフォルダ
    name: str
        置き方
    monkeypatch: pytest.MonkeyPatch
        中身を読めなくする

    Returns
    ----------
    None
    """
    values = np.random.default_rng(0).normal(size=(40, 5, 6))
    path = tmp_path / "data"
    if name == "files":
        for index in range(3):
            write_hdf5(path / f"run_{index}.h5", record(index))
    else:
        path = write_hdf5(tmp_path / "data.h5", {
            "runs": demos(), "single": demos(count=1),
            "whole": {"force": values, "stress": values},
        }[name])
    place, told = unpack_hdf5(path, tmp_path / "npz")
    monkeypatch.setattr(hdf5files, "read_blocks", None)
    assert is_hdf5(path) and not is_hdf5(place)
    assert detect(path) == detect(place) != []
    result = check_place(path)
    assert result["readable"] and result["reason"] is None
    assert result["loader"] == check_place(place)["loader"]
    assert result["notes"] == told

    # 大きさは元のファイルのもの. 見ただけでは何も残さない
    files = [path] if path.is_file() else [*path.iterdir()]
    assert result["bytes"] == sum(file.stat().st_size for file in files)
    assert result["files"] == len(files)
    assert not own_temp.exists() and not [*own_temp.parent.iterdir()]


def test_told_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    読めない理由と, 広げるのに要る空きを, 読む前に伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        大きいとみなす大きさを小さくする

    Returns
    ----------
    None
    """
    words = write_hdf5(tmp_path / "words.h5", {"names": np.array([b"a"])})
    result = check_place(words)
    assert not result["readable"] and result["loader"] is None
    assert "読める数値の配列がありません" in result["reason"]
    assert detect(words) == []
    with pytest.raises(ValueError, match=re.escape(result["reason"])):
        load_data(words)
    big = write_hdf5(tmp_path / "big.h5", {"x": np.zeros((500, 500))})
    assert len(check_place(big)["notes"]) == 1
    monkeypatch.setattr(hdf5files, "SPARE_BYTES", 10 ** 6)
    assert check_place(big)["notes"][1] == (
        "中身を広げてから読むので、ディスクに 2 MB の空きが要ります。"
    )

    # 書き直したファイルでは, 前に見た結果を使わない
    write_hdf5(big, {"x": np.zeros((3, 4)), "names": np.array([b"a"])})
    os.utime(big, (1, 1))
    assert "使わないもの" in check_place(big)["notes"][1]


def test_other_name(tmp_path: Path) -> None:
    """
    中身が HDF5 でも名前の終わりが違うファイルと, ほかのファイルと混ざった HDF5 の直
    し方を伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    (tmp_path / "run.data").write_bytes(MARK)
    assert check_place(tmp_path / "run.data")["reason"] == (
        "run.data は HDF5 の形式ですが、名前の終わりが違うので読めません。名前の"
        "終わりを .h5 に変えてから、選び直してください。"
    )
    folder = tmp_path / "mixed"
    folder.mkdir()
    for name in ("a.h5", "b.h5", "c.zip", "d.pdf"):
        (folder / name).write_bytes(MARK)
    reason = check_place(folder)["reason"]
    assert "ほかの種類のファイルと一緒には読めません" in reason
    with pytest.raises(ValueError, match="ほかの種類のファイルと一緒には"):
        load_data(folder)


def test_without_h5py(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    h5py が無ければ, 入れ方を伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        h5py を読み込めなくする

    Returns
    ----------
    None
    """
    monkeypatch.setitem(sys.modules, "h5py", None)
    path = tmp_path / "data" / "all.hdf5"
    path.parent.mkdir()
    path.write_bytes(MARK)
    text = "HDF5 を読むには h5py が必要です (pip install h5py)。"
    for place in (path, path.parent):
        with pytest.raises(ValueError, match=re.escape(text)):
            load_data(place)
        result = check_place(place)
        assert result["reason"] == text and not result["readable"]
        assert detect(place) == []


def test_untouched(tmp_path: Path, own_temp: Path) -> None:
    """
    前から読めていた置き方と, 前から断っていたほかの形式を変えないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    own_temp: Path
        広げた物を置くフォルダ

    Returns
    ----------
    None
    """
    # 横に HDF5 を置いた .npz のフォルダと, MATLAB の新しい形式
    folder = tmp_path / "npz"
    folder.mkdir()
    for index in range(3):
        np.savez(folder / f"run_{index}.npz", **record(index))
    (folder / "all.h5").write_bytes(MARK)
    assert not is_hdf5(folder) and open_hdf5(folder) == (folder, [])
    assert "opened" not in load_data(folder).source
    flow = tmp_path / "flow.mat"
    flow.write_bytes(MARK)
    with pytest.raises(ValueError, match="MATLAB の形式"):
        load_data(flow)
    assert not own_temp.exists()
