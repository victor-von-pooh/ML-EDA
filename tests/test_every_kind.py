"""
左右の写真と 3D の形のように, 同じ種類の組に, 種類の違う相手も足す読み方のテスト

どの置き方でも, 書き出した配列が同じ件の組のままかを確かめる. 選んでいないときの読み
方が変わらないことと, 読んでいない種類があると伝えることも確かめる
"""
from pathlib import Path
from typing import Optional, Sequence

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


@pytest.mark.parametrize("names", [
    {"cloud": "pointcloud"}, {"cloud": "pointcloud", "scan": "pointcloud"}, {}
])
def test_no_main_files_is_none(tmp_path: Path, names: dict[str, str]) -> None:
    """
    画像も音声も無いフォルダを調べると, 止まらずに, 足せるものが無いと返すか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    names: dict[str, str]
        ファイルの名前から種類

    Returns
    ----------
    None
    """
    write_kinds(tmp_path, names, "{name}/{index:03}")
    assert [guess_every(tmp_path, kind) for kind in ("image", "audio")] == [
        None, None
    ]


def write_places(
    root: Path, places: list[str], rows: Sequence[Sequence[str]] = ()
) -> Path:
    """
    決まった場所にファイルを書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    places: list[str]
        ファイルの場所
    rows: Sequence[Sequence[str]] = ()
        正解の表の行 (先頭の列が file_name. 空なら表を書かない)

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    for place in places:
        (root / place).parent.mkdir(parents=True, exist_ok=True)
        if place.endswith("png"):
            write_picture(root / place, np.zeros((8, 8, 3)))
        elif place.endswith("wav"):
            write_sound(root / place, np.zeros(400))
        else:
            write_ply(root / place, np.zeros((16, 3), "f4"), True)
    if rows:
        names = ["file_name", *(f"c{i}" for i in range(1, len(rows[0])))]
        pd.DataFrame(rows, columns=names).to_csv(
            root / "metadata.csv", index=False
        )

    return root


@pytest.mark.parametrize("kind, places", [
    # 左の写真だけがそろわず, 右の写真の番号どうしが組に見える
    ("image", ["left/000.png", "a/right/000.png", "a/right/001.png",
               "a/right/002.png", "a/cloud/000.ply"]),
    # 件ごとのフォルダが少なく, フォルダどうしの組に見える
    ("image", ["s000/c1.ply", "s000/i3.png", "s000/left4.png", "s001/c1.ply",
               "s001/left4.png", "s002/left4.png"]),
    ("audio", ["s000/a0.wav", "s000/a3.wav", "s000/i1.png", "s001/a3.wav"]),
    ("audio", ["a1/000.wav", "a1/001.wav", "a1/002.wav", "a2/000.wav",
               "i0/000.png"]),
])
def test_few_items_are_read_like_pairs(
    tmp_path: Path, kind: str, places: list[str]
) -> None:
    """
    件が少なく, 種類の違う相手を件の全てに当てられない置き方でも, 止まらずに「組」と
    同じ相手を読み, 足せるとは言わないか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        件の種類
    places: list[str]
        ファイルの場所

    Returns
    ----------
    None
    """
    root = write_places(tmp_path / "data", places)
    every, pair = (
        load_data(root, loader=f"{kind}_folder", folders=way)
        for way in (EVERY_WAY, "pair")
    )
    assert every.frame["path"].tolist() == pair.frame["path"].tolist()
    assert partners(every) == partners(pair)
    assert guess_every(root, kind) is None


def test_table_that_points_to_itself(tmp_path: Path) -> None:
    """
    正解の表の列が, その行の写真そのものを指すとき, 読み込みと同じくその列を相手に数
    えないか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    photos, clouds = ([f"{index:03}.{tail}" for index in range(5)]
                      for tail in ("png", "ply"))
    rows = [(photos[0], clouds[0], ""), (photos[1], "", photos[1]),
            (photos[2], clouds[2], photos[2]), ("", clouds[3], photos[3]),
            ("", "", photos[4])]
    root = write_places(tmp_path / "data", [
        *photos, clouds[0], *clouds[2:4]
    ], rows)
    data = load_data(root, loader="image_folder", folders=EVERY_WAY)
    guess = guess_every(root, "image")
    assert guess["names"] == [*partners(data)] == ["c1"]
    assert guess["count"] == data.frame["c1"].notna().sum() == 2


def test_only_answer_sounds_is_none(tmp_path: Path) -> None:
    """
    音声の全てが正解の音声として表に書いてあり, 読み込みが理由を伝えて止まるとき, 足せ
    るとは言わないか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    rows = [tuple(f"{name}/{index:03}.{tail}" for name, tail in (
        ("photo", "png"), ("voice", "wav"), ("noise", "wav")
    )) for index in range(4)]
    root = write_places(tmp_path / "data", [*sum(rows, ())], rows)
    with pytest.raises(ValueError, match="正解の音声として指して"):
        load_data(root, loader="audio_folder", folders=EVERY_WAY)
    assert guess_every(root, "audio") is None


@pytest.mark.parametrize("way", ["pair", EVERY_WAY])
def test_photo_shared_by_clouds_is_told(tmp_path: Path, way: str) -> None:
    """
    1 枚の写真を何件もの点群の相手にした表では, 止まる代わりに用意の仕方を伝え, その
    とおりに写真をコピーすると組として読めるか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    way: str
        読み込みの設定 folders の値

    Returns
    ----------
    None
    """
    rows = [(f"cloud/{index:03}.ply", f"photo/{index // 2:03}.png")
            for index in range(6)]
    root = write_places(tmp_path / "data", [*sum(rows, ())], rows)
    assert guess_every(root, "image") is None
    with pytest.raises(ValueError, match="点群ごとに、画像を別の名前でコピー"):
        load_data(root, loader="image_folder", folders=way)
    rows = [(cloud, f"photo/{index:03}.png")
            for index, (cloud, _) in enumerate(rows)]
    root = write_places(tmp_path / "copied", [*sum(rows, ())], rows)
    data = load_data(root, loader="image_folder", folders=way)
    assert len(data.frame) == 6
    assert partners(data) == {"pointcloud": "pointcloud"}


@pytest.mark.parametrize("extra, kind, names", [
    ("label", "image", ["cloud", "right_array"]),
    ("width", "image", ["cloud", "right_array"]),
    ("text", "image", ["right", "cloud"]),
    ("sample_rate", "audio", None),
])
def test_guess_reads_table_like_loading(
    tmp_path: Path, extra: str, kind: str, names: Optional[list[str]]
) -> None:
    """
    正解の表にラベルや, 読み込みが作る列と同じ名前の列もあるとき, 読む前の推定が, 読
    み込みと同じ相手と件の数を返し, 読み込めない表では足せると言わないか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    extra: str
        表に足す列
    kind: str
        件の種類
    names: Optional[list[str]]
        相手の材料の名前 (読み込めないなら None)

    Returns
    ----------
    None
    """
    sides = STEREO if kind == "image" else {
        "voice": "audio", "clean": "audio", "photo": "image"
    }
    root = write_kinds(tmp_path / "data", sides, LAYOUTS["folders"], True)
    table = pd.read_csv(root / "metadata.csv")
    table[extra] = [f"{index % 2}" for index in range(COUNT)]
    table.to_csv(root / "metadata.csv", index=False)
    guess = guess_every(root, kind)
    if names is None:
        with pytest.raises(ValueError, match=extra):
            load_data(root, loader=f"{kind}_folder", folders=EVERY_WAY)
        assert guess is None
        return
    data = load_data(root, loader=f"{kind}_folder", folders=EVERY_WAY)
    assert guess["names"] == [*partners(data)] == names
    assert guess["count"] == len(data.frame) == COUNT


def test_guess_counts_labeled_photos(tmp_path: Path) -> None:
    """
    ラベルの表が写真の一部だけを挙げるとき, 読む前の推定が, 読み込みに残る件だけを数
    え, どの写真とも合わない表では足せると言わないか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write_kinds(tmp_path / "data", STEREO, LAYOUTS["names"])
    table = root / "labels.csv"
    pd.DataFrame({
        "file_name": [f"{index:03}_left.png" for index in range(7)],
        "label": [*"abababa"]
    }).to_csv(table, index=False)
    data = load_data(root, loader="image_folder", folders=EVERY_WAY)
    assert guess_every(root, "image")["count"] == len(data.frame) == 7
    pd.DataFrame({
        "file_name": ["x.png", "y.png"], "label": ["a", "b"]
    }).to_csv(table, index=False)
    with pytest.raises(ValueError, match="どの列も"):
        load_data(root, loader="image_folder", folders=EVERY_WAY)
    assert guess_every(root, "image") is None
