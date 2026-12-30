"""
左右の写真と 3D の形のように, 同じ種類の組に, 種類の違う相手も足す読み方のテスト

どの置き方でも, 書き出した配列が同じ件の組のままかを確かめる. 選んでいないときの読み
方が変わらないことと, 読んでいない種類があると伝えることも確かめる
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_filepairs import (
    COUNT, draft, found_codes, write_picture, write_sound, written
)
from test_media import write_ply

from ml_eda import EVERY_WAY, FOLDER_WAYS, Data, guess_every, load_data

pytest.importorskip("PIL.Image")

# 種類ごとの拡張子と, 番号から値への倍率 (画像は 255, 音は 100 で割られる)
SUFFIXES = {"image": "png", "audio": "wav", "pointcloud": "ply"}
SCALES = {"image": 255, "audio": 100, "pointcloud": 1}

# 左右の写真と, 3D の形
STEREO = {"left": "image", "right": "image", "cloud": "pointcloud"}

# 置き方ごとの, ファイルの場所の形
LAYOUTS = {
    "folders": "{name}/{index:03}", "names": "{index:03}_{name}",
    "inside": "{index:03}/{name}", "numbered": "{name}/{name}_{index:03}",
    "table": "{name}/{index:03}",
}


def write_kinds(
    root: Path, sides: dict[str, str], form: str, table: bool = False
) -> Path:
    """
    番号の分かるファイルを, 種類ごとに書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    sides: dict[str, str]
        ファイルの名前から種類. 先頭が件になる側
    form: str
        場所の形 (name と index を入れる)
    table: bool = False
        場所を正解の表にも書くか

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    rows = []
    for index in range(COUNT):
        row = {}
        for name, kind in sides.items():
            place = f"{form.format(name=name, index=index)}.{SUFFIXES[kind]}"
            row[name] = place
            (root / place).parent.mkdir(parents=True, exist_ok=True)
            if kind == "image":
                write_picture(root / place, np.full((8, 8, 3), index))
            elif kind == "audio":
                write_sound(root / place, np.full(400, index / 100))
            else:
                write_ply(root / place, np.full((16, 3), index, "f4"), True)
        rows.append(row)
    if table:
        first = next(iter(sides))
        pd.DataFrame(rows).rename(columns={first: "file_name"}).to_csv(
            root / "metadata.csv", index=False
        )

    return root


def partners(data: Data) -> dict[str, str]:
    """
    件に足した相手を並べる関数

    Parameters
    ----------
    data: Data
        読み込んだデータ

    Returns
    ----------
    found: dict[str, str]
        相手の材料の名前から種類
    """
    found = {item["name"]: item["kind"]
             for item in data.source.get("paired_files") or []}

    return found


@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_kind_stays_together(tmp_path: Path, layout: str) -> None:
    """
    どの置き方でも, 左の写真の 1 件に右の写真と 3D の形が付き, 書き出しても同じ番号の
    ままか. 読む前の推定も同じ相手を返すか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        LAYOUTS のキー

    Returns
    ----------
    None
    """
    root = write_kinds(
        tmp_path / "data", STEREO, LAYOUTS[layout], layout == "table"
    )
    data = load_data(root, loader="image_folder", folders=EVERY_WAY)
    assert data.kind == "image" and len(data.frame) == COUNT
    assert "label" not in data.frame.columns
    kinds = partners(data)
    assert kinds == {"right": "image", "cloud": "pointcloud"}
    guess = guess_every(root, "image")
    assert guess is not None and guess["count"] == COUNT
    assert dict(zip(guess["names"], guess["kinds"])) == kinds
    assert not {"pairable_files", "unread_partners"} & {*found_codes(data)}

    arrays = written(data, tmp_path / "out", draft(data))
    numbers = [np.round(
        arrays[name].reshape(len(arrays[name]), -1)[:, 0] * SCALES[kind]
    ).astype(int).tolist() for name, kind in {"x": "image", **kinds}.items()]
    assert numbers[0] == numbers[1] == numbers[2]
    assert len({*numbers[0]}) == len(numbers[0]) > 1


@pytest.mark.parametrize("form, name", [
    ("{index:03}{name}", "pointcloud"), ("{name}{index:03}", "scan"),
])
def test_cloud_without_side_name(
    tmp_path: Path, form: str, name: str
) -> None:
    """
    3D の形のファイルに種類の名前が無くても, 番号が同じなら相手になるか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    form: str
        場所の形
    name: str
        相手の材料の名前

    Returns
    ----------
    None
    """
    sides = {"_left": "image", "_right": "image", "": "pointcloud"} if (
        name == "pointcloud"
    ) else {"left/a_": "image", "right/b_": "image", "scan/": "pointcloud"}
    root = write_kinds(tmp_path, sides, form)
    data = load_data(root, loader="image_folder", folders=EVERY_WAY)
    assert partners(data) == {"right": "image", name: "pointcloud"}
    column = data.source["paired_files"][-1]["column"]
    assert [
        "".join(filter(str.isdigit, place)) for place in data.frame["path"]
    ] == ["".join(filter(str.isdigit, place)) for place in data.frame[column]]


@pytest.mark.parametrize("sides, loader, more", [
    (STEREO, "image_folder", "cloud"),
    ({"left": "image", "right": "image", "sound": "audio"}, "image_folder",
     "sound"),
    ({"mix": "audio", "voice": "audio", "photo": "image"}, "audio_folder",
     "photo"),
])
@pytest.mark.parametrize("table", [False, True])
def test_unread_kind_is_told(
    tmp_path: Path, sides: dict[str, str], loader: str, more: str,
    table: bool
) -> None:
    """
    「組」では今までどおり同じ種類の組だけを読み, 読んでいない種類があることと, 足す読
    み方を伝えるか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    sides: dict[str, str]
        ファイルの名前から種類
    loader: str
        読み込みの名前
    more: str
        「組」では読まない相手
    table: bool
        場所を正解の表に書くか

    Returns
    ----------
    None
    """
    root = write_kinds(tmp_path, sides, "{name}/{index:03}", table)
    _, second, _ = sides
    data = load_data(root, loader=loader, folders="pair")
    assert partners(data) == {second: sides[second]}
    told = found_codes(data)["unread_partners"]
    assert told["severity"] == "warning"
    assert f"も {COUNT} 件分ありますが、読んでいません" in told["message"]
    if not table:
        # 選んでいないときは, クラスのフォルダのままで, 選び方だけを伝える
        plain = load_data(root, loader=loader)
        assert len(plain.frame) == COUNT * 2
        assert found_codes(plain)["unread_partners"]["severity"] == "info"
    every = load_data(root, loader=loader, folders=EVERY_WAY)
    assert partners(every) == {second: sides[second], more: sides[more]}
    kept = every.frame[data.frame.columns.tolist()].astype(object)
    assert kept.equals(data.frame.astype(object))


@pytest.mark.parametrize("sides", [
    {"left": "image", "right": "image"},
    {"photo": "image", "sound": "audio", "cloud": "pointcloud"},
])
def test_same_as_pair_without_more(
    tmp_path: Path, sides: dict[str, str]
) -> None:
    """
    「組」で全ての相手を読めるデータでは, 「組」と同じに読み, 何も伝えないか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    sides: dict[str, str]
        ファイルの名前から種類

    Returns
    ----------
    None
    """
    root = write_kinds(tmp_path, sides, "{name}/{index:03}")
    pair, every = (load_data(root, loader="image_folder", folders=way)
                   for way in ("pair", EVERY_WAY))
    assert pair.frame.equals(every.frame)
    assert pair.source["paired_files"] == every.source["paired_files"]
    assert guess_every(root, "image") is None
    assert "unread_partners" not in found_codes(pair)


def test_lone_photos_are_refused(tmp_path: Path) -> None:
    """
    組にできるファイルが 1 つも無ければ, 「組」と同じ文で止まるか. 新しい読み方は,
    前の版の画面が並べる一覧には入らない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_kinds(tmp_path, {"photo": "image"}, "{name}/{index:03}")
    messages = []
    for way in ("pair", EVERY_WAY):
        with pytest.raises(ValueError) as caught:
            load_data(tmp_path, loader="image_folder", folders=way)
        messages.append(str(caught.value))
    assert messages[0] == messages[1]
    assert EVERY_WAY not in FOLDER_WAYS
