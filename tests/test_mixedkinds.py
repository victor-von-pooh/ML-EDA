"""
画像と音声のように, 種類の違うファイルの組のテスト

どの置き方でも, 画像の側からも音声の側からも, 書き出した配列が同じ件の組のままかを
確かめる. 組を選んでいないときの読み方が変わらないことと, 同じ種類のファイルどうし
の組と見分けることも確かめる
"""
import json
import re
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pytest
from test_filepairs import (
    COUNT, SPLIT, draft, found_codes, write_frames, write_picture,
    write_sound, written
)

from ml_eda import (
    Data, export_dataset, guess_pairs, load_data, load_dataset, model_inputs,
    prepare
)
from ml_eda.filepairs import FOLDER_WAYS

Image = pytest.importorskip("PIL.Image")

# 件の種類ごとの, 読み込みの名前
LOADERS = {"image": "image_folder", "audio": "audio_folder"}

# 置き方ごとの, 写真と音の場所の形と, 記録に残る置き方
LAYOUTS = {
    "folders": ("photo/{i:03}", "audio/{i:03}", "folder"),
    "numbered": ("photo/img_{i:03}", "audio/rec_{i:03}", "folder"),
    "names": ("{i:03}_photo", "{i:03}_audio", "name"),
    "inside": ("{i:03}/photo", "{i:03}/audio", "inside"),
    "beside": ("{i:03}", "{i:03}", "beside"),
    "table": ("walk/{i:03}", "takes/{j:03}", "table"),
}


def write_mixed(
    root: Path, layout: str = "folders", silent: tuple = (),
    unseen: tuple = ()
) -> Path:
    """
    番号の分かる写真と音の組を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    layout: str = "folders"
        LAYOUTS のキー
    silent: tuple = ()
        音を書かない番号
    unseen: tuple = ()
        写真を書かない番号

    Returns
    ----------
    root: Path
        書いたフォルダ. 写真の値は番号, 音の値は番号を 100 で割ったもの. 表の置き方で
        は, 音のファイルの番号は写真と逆の順
    """
    photo, sound, _ = LAYOUTS[layout]
    rows = []
    for index in range(COUNT):
        places = [
            f"{form.format(i=index, j=COUNT - 1 - index)}.{suffix}"
            for form, suffix in ((photo, "png"), (sound, "wav"))
        ]
        if index not in unseen:
            write_picture(root / places[0], np.full((8, 8, 3), index))
        if index not in silent:
            write_sound(root / places[1], np.full(400, index / 100))
        rows.append(places)
    if layout == "table":
        pd.DataFrame(rows, columns=["file_name", "voice"]).to_csv(
            root / "metadata.csv", index=False
        )

    return root


def numbers_of(arrays: dict[str, np.ndarray], data: Data) -> dict:
    """
    書き出した入力データの値から, 写真と音の番号を求める関数

    Parameters
    ----------
    arrays: dict[str, np.ndarray]
        入力データの名前から配列
    data: Data
        書き出したデータ

    Returns
    ----------
    numbers: dict[str, list[int]]
        image と audio から, 件ごとの番号
    """
    [record] = data.source["paired_files"]
    kinds = {"x": data.kind, record["name"]: record["kind"]}
    scales = {"image": 255, "audio": 100}
    numbers = {
        kind: np.round(
            arrays[name].reshape(len(arrays[name]), -1)[:, 0] * scales[kind]
        ).astype(int).tolist() for name, kind in kinds.items()
    }

    return numbers


def scene_photos(look: str, count: int = 12) -> list[np.ndarray]:
    """
    同じ場面を 2 回ずつ撮った, 似ているか迷いやすい写真を作る関数

    Parameters
    ----------
    look: str
        2 枚目の違い. exposure (露出), next (続きの 1 枚), stereo (右の目)
    count: int = 12
        場面の数

    Returns
    ----------
    photos: list[np.ndarray]
        1 枚目と 2 枚目の, (場面の数, 32, 32, 3) の値
    """
    rng = np.random.default_rng(1)
    coarse = rng.uniform(0, 255, (count, 6, 6)).astype(np.uint8)
    wide = np.stack([
        np.asarray(Image.fromarray(item).resize((48, 32), Image.BICUBIC))
        for item in coarse
    ]).astype(float)
    shift = {"exposure": 0, "next": 1, "stereo": 3}[look]
    first, second = wide[:, :, 8:40], wide[:, :, 8 + shift:40 + shift]
    if look == "exposure":
        second = second * 0.3 + 5
    second = second + rng.normal(0, 3, second.shape)
    photos = [np.repeat(item.clip(0, 255)[..., None], 3, axis=-1)
              for item in (first, second)]

    return photos


def write_scenes(
    root: Path, names: tuple[str, str], photos: list[np.ndarray],
    shared: bool = False
) -> Path:
    """
    2 つのフォルダの同じ番号の写真と, その音を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    names: tuple[str, str]
        2 つのフォルダの名前
    photos: list[np.ndarray]
        フォルダごとの写真
    shared: bool = False
        2 枚で 1 つの音にするか (しなければ, 全ての写真に 1 つずつ)

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    for name, items in zip(names, photos):
        for index, item in enumerate(items):
            write_picture(root / f"photo/{name}/{index:03}.png", item)
            write_sound(
                root / (f"audio/{index:03}.wav" if shared
                        else f"audio/{name}/{index:03}.wav"),
                np.full(400, index / 100)
            )

    return root


@pytest.mark.parametrize("kind", LOADERS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_mixed_pairs_stay_together(
    tmp_path: Path, layout: str, kind: str
) -> None:
    """
    どの置き方でも, 選んだ種類の側が件になり, 書き出しても同じ番号の組のままか
    """
    root = write_mixed(tmp_path / "data", layout)
    data = load_data(root, loader=LOADERS[kind], folders="pair")
    assert data.kind == kind and len(data.frame) == COUNT
    assert "label" not in data.frame.columns
    [record] = data.source["paired_files"]
    other, = {*LOADERS} - {kind}
    assert (record["kind"], record["main_kind"]) == (other, kind)
    assert record["layout"] == LAYOUTS[layout][2]
    assert record["count"] == COUNT and "rival" not in record
    codes = found_codes(data)
    assert "pairable_files" not in codes
    assert f"{COUNT} 件" in codes["paired_files"]["message"]

    # 画面で 1 件を開くときは, 相手の種類の読み方で読む
    partner = data.file_loader(data.frame[record["column"]].iloc[3])
    assert isinstance(partner, dict) == (other == "audio")

    # 大きさや長さは種類ごとに違うので, 先頭の入力データとはそろえない
    recipe = draft(data)
    assert [item.get("align") for item in recipe["materials"]] == [None]
    numbers = numbers_of(written(data, tmp_path / "out", recipe), data)
    assert len(numbers["image"]) == 12
    assert numbers["image"] == numbers["audio"]
    inputs = model_inputs(tmp_path / "out")["inputs"]
    assert [item["name"] for item in inputs] == ["x", record["name"]]


def test_unchosen_files_are_read_as_before(tmp_path: Path) -> None:
    """
    組を選んでいなければ, 片方だけのフォルダと同じに読み, 組にできることを伝えるか
    """
    for layout in LAYOUTS:
        root = write_mixed(tmp_path / layout, layout)
        for kind, loader in LOADERS.items():
            if (layout, kind) == ("table", "audio"):
                continue
            data = load_data(root, loader=loader)
            assert "paired_files" not in data.source
            assert len(data.frame) == COUNT
            notice = found_codes(data)["pairable_files"]
            assert notice["severity"] == "warning"
            assert f"「{FOLDER_WAYS['pair']}」" in notice["message"]
            assert ("voice" in notice["columns"]) == (layout == "table")

    # 写真の場所を書いた表を音声として読むときは, 選び方を伝えて止める
    with pytest.raises(ValueError, match="音声ではないファイルの場所"):
        load_data(tmp_path / "table", loader="audio_folder")

    # 音の無いフォルダと同じ行
    plain = write_mixed(tmp_path / "plain", silent=tuple(range(COUNT)))
    pd.testing.assert_frame_equal(
        load_data(plain).frame,
        load_data(tmp_path / "folders", loader="image_folder").frame
    )
    assert "pairable_files" not in found_codes(load_data(plain))


def test_table_of_sounds_and_photos(tmp_path: Path) -> None:
    """
    音を file_name に, 写真を別の列に書いた表も, 件が少なくても, どちらの側からも表の
    とおりの組になるか
    """
    places = [(f"audio/{index:03}.wav", f"photo/{5 - index:03}.png")
              for index in range(6)]
    for index, (sound, photo) in enumerate(places):
        write_sound(tmp_path / sound, np.full(400, index / 100))
        write_picture(tmp_path / photo, np.full((8, 8, 3), index))
    pd.DataFrame(places, columns=["file_name", "scene"]).assign(
        town="川辺"
    ).to_csv(tmp_path / "metadata.csv", index=False)
    for kind, loader in LOADERS.items():
        notice = found_codes(load_data(tmp_path, loader=loader))[
            "pairable_files"
        ]
        assert "metadata.csv には" in notice["message"]
        assert notice["columns"] == ([] if kind == "image" else ["scene"])
        data = load_data(tmp_path, loader=loader, folders="pair")
        [record] = data.source["paired_files"]
        assert record["layout"] == "table" and "rival" not in record
        assert record["count"] == 6 and set(data.frame["town"]) == {"川辺"}
        sides = {(owner, partner) if kind == "audio" else (partner, owner)
                 for owner, partner in zip(data.frame["path"],
                                           data.frame[record["column"]])}
        assert sides == {*places}


def shared_table(root: Path, kinds: tuple[str, str]) -> Path:
    """
    1 つの相手を 4 件ずつで使う表と, そのファイルを書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    kinds: tuple[str, str]
        件と相手の種類

    Returns
    ----------
    root: Path
        書いたフォルダ. 件は walk に 24 個, 相手は takes に 6 個
    """
    rng = np.random.default_rng(0)
    suffixes = {"image": "png", "audio": "wav"}
    for kind, folder, count in zip(kinds, ("walk", "takes"), (24, 6)):
        for index in range(count):
            place = root / f"{folder}/{index:03}.{suffixes[kind]}"
            if kind == "image":
                write_picture(place, rng.integers(0, 256, (8, 8, 3)))
            else:
                write_sound(place, rng.uniform(-0.5, 0.5, 400))
    first, second = (suffixes[kind] for kind in kinds)
    pd.DataFrame({
        "file_name": [f"walk/{index:03}.{first}" for index in range(24)],
        "scene": [f"takes/{index // 4:03}.{second}" for index in range(24)],
    }).to_csv(root / "metadata.csv", index=False)

    return root


@pytest.mark.parametrize("kinds", (
    ("image", "audio"), ("audio", "image"), ("image", "image"),
    ("audio", "audio")
))
def test_partners_shared_by_splits(
    tmp_path: Path, kinds: tuple[str, str]
) -> None:
    """
    同じ相手が学習用と検証用に分かれると, 相手の列でまとめて分けるように伝えるか.
    まとめて分けたときと, 入力データに足していない相手では伝えないか
    """
    data = load_data(shared_table(tmp_path, kinds),
                     loader=LOADERS[kinds[0]], folders="pair")
    materials = [{"name": "scene", "kind": kinds[1], "column": "scene"}]
    grouped = {"method": "group", "column": "scene", "valid": 0.2,
               "test": 0.2, "seed": 0}
    found = {}
    for name, recipe in (
        ("random", {**SPLIT, "materials": materials}),
        ("grouped", {"task": "none", "split": grouped,
                     "materials": materials}),
        ("unused", SPLIT),
    ):
        found[name] = [
            item for item in prepare(data, recipe, read_items=False).findings
            if item["code"] == "partner_overlap"
        ]
    [notice] = found["random"]
    assert notice["columns"] == ["scene"]
    noun = {"image": "画像", "audio": "音声"}[kinds[1]]
    count, rows = map(int, re.search(
        f"組の相手の{noun} scene のうち (\\d) 個 \\(計 (\\d+) 件\\)",
        notice["message"]
    ).groups())
    assert count > 1 and rows == 4 * count
    assert "takes/000." in notice["message"]
    assert "分割を group (column: scene) に" in notice["message"]
    assert found["grouped"] == [] and found["unused"] == []


def test_partners_that_may_be_shared(tmp_path: Path) -> None:
    """
    全ての件で同じ相手と, カメラごとに 1 枚のマスクは, 分かれても伝えないか
    """
    root = shared_table(tmp_path / "one", ("image", "audio"))
    table = pd.read_csv(root / "metadata.csv").assign(
        scene="takes/000.wav"
    )
    table.to_csv(root / "metadata.csv", index=False)
    one = load_data(root, loader="image_folder", folders="pair")
    frames = write_frames(tmp_path / "masks", 12, mask_path="masks/{i}.png")
    for index, frame in enumerate(frames):
        frame["mask_path"] = f"masks/{index % 3}.png"
    (tmp_path / "masks/transforms.json").write_text(
        json.dumps({"fl_x": 9.0, "frames": frames}), encoding="utf-8"
    )
    masks = load_data(tmp_path / "masks", loader="image_folder")
    for data, column in ((one, "scene"), (masks, "mask")):
        [record] = data.source["paired_files"]
        assert record["column"] == column
        assert data.frame[column].duplicated().any()
        prepared = prepare(data, {**SPLIT, "materials": [{
            "name": column, "kind": record["kind"], "column": column
        }]}, read_items=False)
        assert "partner_overlap" not in [
            item["code"] for item in prepared.findings
        ]


@pytest.mark.parametrize("kinds", (("image", "audio"), ("audio", "image")))
def test_shared_partner_is_not_an_item(
    tmp_path: Path, kinds: tuple[str, str]
) -> None:
    """
    1 つのファイルを何件もの相手にした表を, そのファイルの側から読むと, 名前の番号で
    違う組にせずに, 組になる読み方を伝えて止めるか
    """
    root = shared_table(tmp_path, kinds)
    owner, noun = ({"image": "画像", "audio": "音声"}[kind]
                   for kind in kinds[::-1])
    with pytest.raises(ValueError) as caught:
        load_data(root, loader=LOADERS[kinds[1]], folders="pair")
    message = str(caught.value)
    assert f"同じ{owner}を何件もの{noun}の相手にしています" in message
    assert "takes/000." in message
    assert f"「{noun}のフォルダ」として読み込み" in message
    assert guess_pairs(root, kinds[1], mixed=True) is None
    data = load_data(root, loader=LOADERS[kinds[0]], folders="pair")
    assert data.source["paired_files"][0]["count"] == 24


def test_few_runs_are_pairs(tmp_path: Path) -> None:
    """
    件ごとのフォルダが少なく, 音の無い件があっても, 全ての写真を 1 件にまとめずに, 写真
    と音の組にするか
    """
    for index in range(5):
        write_picture(tmp_path / f"run{index}/photo.png",
                      np.full((8, 8, 3), index))
        if index != 2:
            write_sound(tmp_path / f"run{index}/audio.wav",
                        np.full(400, index / 100))
    data = load_data(tmp_path, loader="image_folder", folders="pair")
    [record] = data.source["paired_files"]
    assert len(data.frame) == 5 and record["kind"] == "audio"
    assert (record["count"], record["missing"]) == (4, 1)


def test_captions_beside_photos_stay(tmp_path: Path) -> None:
    """
    写真の横に同じ名前の説明の文と音を置いても, 文の読み方が変わらず, 組にするのは音
    だけか
    """
    root = write_mixed(tmp_path / "data", "beside")
    for index in range(COUNT):
        (root / f"{index:03}.txt").write_text(f"{index} 番目の道の写真\n",
                                              encoding="utf-8")
    texts = load_data(root, loader="text_lines")
    assert len(texts.frame) == COUNT and texts.kind == "text"
    data = load_data(root, loader="image_folder", folders="pair")
    assert [item["column"] for item in data.source["paired_files"]] == [
        "audio"
    ]


def test_missing_mixed_partners(tmp_path: Path) -> None:
    """
    相手の無い件と, 使わない相手の数と名前を伝え, 除いて書き出せるか
    """
    root = write_mixed(tmp_path / "data", silent=(4, 7), unseen=(9,))
    data = load_data(root, loader="image_folder", folders="pair")
    codes = found_codes(data)
    missing = codes["paired_missing"]["message"]
    assert "画像 2 件に、組になる音声 audio" in missing
    assert "photo/004.png" in missing and "photo/007.png" in missing
    extra = codes["paired_extra"]["message"]
    assert "音声 audio のうち 1 個" in extra and "audio/009.wav" in extra
    with pytest.raises(ValueError, match="audio"):
        prepare(data, draft(data, steps=[]))
    numbers = numbers_of(written(data, tmp_path / "out"), data)
    assert numbers["image"] == numbers["audio"]
    assert not {4, 7, 9} & {*numbers["image"]}


def test_partners_without_a_way(tmp_path: Path) -> None:
    """
    名前のつながりが無い写真と音では, 止める文に, 組にする置き方があるか
    """
    for index, name in enumerate(("river", "tower", "bridge")):
        write_picture(tmp_path / f"{name}.png", np.full((8, 8, 3), index))
    for name in ("morning", "noon", "evening"):
        write_sound(tmp_path / f"{name}.wav", np.zeros(400))
    for loader, order in (("image_folder", "画像と音声"),
                          ("audio_folder", "音声と画像")):
        with pytest.raises(ValueError, match=f"{order}を組にするなら"):
            load_data(tmp_path, loader=loader, folders="pair")
        codes = found_codes(load_data(tmp_path, loader=loader))
        assert "pairable_files" not in codes


def test_numbers_restart_in_each_scene(tmp_path: Path) -> None:
    """
    場面ごとに番号が 1 から始まる写真と音は, 「組」で写真と音の組になり, 写真どうし
    の組も選べるか
    """
    rng = np.random.default_rng(0)
    photos = [rng.integers(0, 256, (12, 32, 32, 3)) for _ in range(2)]
    root = write_scenes(tmp_path / "data", ("video1", "video2"), photos)
    for kind, loader in LOADERS.items():
        data = load_data(root, loader=loader, folders="pair")
        [record] = data.source["paired_files"]
        assert len(data.frame) == 24 == record["count"]
        assert record["main_kind"] == kind and record["layout"] == "folder"
        owners = data.frame["path"].str.extract(r"(video\d/\d+)")[0]
        partners = data.frame[record["column"]].str.extract(
            r"(video\d/\d+)"
        )[0]
        assert (owners == partners).all()
        message = found_codes(data)["paired_files"]["message"]
        assert "「photo」" in message and "「audio」" in message
        assert "「video1」「video2」の所だけが違う" in message
        assert f"「{FOLDER_WAYS['pair_folder']}」" in message

    # フォルダごとの組を選べば, 今までどおり写真どうし
    data = load_data(root, loader="image_folder", folders="pair_folder")
    [record] = data.source["paired_files"]
    assert len(data.frame) == 12 and "main_kind" not in record
    assert (record["main"], record["place"]) == ("video1", "video2")

    # 選ぶ前の気付きと推定も, 組を選んだときの読み方と同じ
    data = load_data(root, loader="image_folder")
    assert "音声が 24 件" in found_codes(data)["pairable_files"]["message"]
    guess = guess_pairs(root, "image", mixed=True)
    assert (guess["kinds"], guess["count"]) == (["audio"], 24)
    assert guess_pairs(root, "image")["others"] == ["video2"]


def test_partner_kind_of_few_items(tmp_path: Path) -> None:
    """
    組が少なくて中身から決められない新しいデータも, 推論が相手の種類を渡せば, 学習の
    ときと同じ組になるか
    """
    photos = [items[:3] for items in scene_photos("next")]
    root = write_scenes(tmp_path / "data", ("t0", "t1"), photos)
    kinds = {}
    for chosen in (None, "image", "audio"):
        data = load_data(root, loader="image_folder", folders="pair",
                         partner_kind=chosen)
        [record] = data.source["paired_files"]
        kinds[chosen] = (record["kind"], len(data.frame))
    assert kinds == {None: ("audio", 6), "image": ("image", 3),
                     "audio": ("audio", 6)}

    # 決まった種類の相手が無ければ, 写真どうしの組として読まずに止める
    for index in range(3):
        for name in ("t0", "t1"):
            (root / f"audio/{name}/{index:03}.wav").unlink()
    with pytest.raises(ValueError, match="画像と組になる音声が見つかりません"):
        load_data(root, loader="image_folder", folders="pair",
                  partner_kind="audio")


@pytest.mark.parametrize("shared", (False, True))
@pytest.mark.parametrize("look, names", (
    ("exposure", ("ev1", "ev2")), ("next", ("t0", "t1")),
    ("stereo", ("cam0", "cam1")), ("depth", ("color", "depth")),
))
def test_photo_pairs_with_sounds_stay(
    tmp_path: Path, look: str, names: tuple[str, str], shared: bool
) -> None:
    """
    露出だけが違う写真, 続きの 2 枚, 左右の写真, 写真と深度は, 音が付いても写真どうし
    の組のままか
    """
    photos = scene_photos("exposure" if look == "depth" else look)
    if look == "depth":
        # 深度は, 写真の明るさとは関係の無い値
        photos[1] = scene_photos("next")[0][::-1]
    root = write_scenes(tmp_path / "data", names, photos, shared)
    data = load_data(root, loader="image_folder", folders="pair")
    [record] = data.source["paired_files"]
    assert len(data.frame) == 12 == record["count"]
    assert record["kind"] == "image" and "main_kind" not in record
    assert {record["main"], record["place"]} == {*names}
    guess = guess_pairs(root, "image", mixed=True)
    assert guess["alike"] and "kinds" not in guess


def test_guess_tells_mixed_pairs(tmp_path: Path) -> None:
    """
    読み込む前の推定は, 頼んだときだけ, 種類の違う組と入力データの名前を返すか
    """
    root = write_mixed(tmp_path / "folders")
    assert guess_pairs(root, "image") is None
    assert guess_pairs(root, "image", mixed=True) == {
        "main": "photo", "others": ["audio"], "names": ["audio"],
        "kinds": ["audio"], "way": "folder", "count": COUNT, "alike": True,
    }
    root = write_mixed(tmp_path / "table", "table")
    for kind, name in (("image", "voice"), ("audio", "image")):
        guess = guess_pairs(root, kind, mixed=True)
        assert (guess["way"], guess["others"]) == ("table", [name])
        [record] = load_data(
            root, loader=LOADERS[kind], folders="pair"
        ).source["paired_files"]
        assert guess["names"] == [record["name"]]


@pytest.mark.parametrize("kind, change, steps", (
    ("image", lambda root: write_sound(
        root / "audio/003.wav", np.full(600, 0.03)
    ), [{"op": "mix_channels", "channels": 1},
        {"op": "fix_length", "seconds": 0.05}]),
    ("audio", lambda root: write_picture(
        root / "photo/003.png", np.full((12, 8, 3), 3)
    ), [{"op": "rgb"}, {"op": "resize", "width": 8, "height": 8}]),
))
def test_uneven_partners_are_matched_alone(
    tmp_path: Path, kind: str, change: Callable, steps: list
) -> None:
    """
    形のそろわない相手は, 相手の入力データだけの手順でそろえる下書きと案内を出し, 下書きのま
    ま書き出せるか
    """
    root = write_mixed(tmp_path / "data")
    change(root)
    data = load_data(root, loader=LOADERS[kind], folders="pair")
    message = found_codes(data)["paired_shapes"]["message"]
    [record] = data.source["paired_files"]
    assert f"入力データ {record['name']} の 1 件ごとの前処理に" in message
    assert draft(data)["materials"][0]["item_steps"] == steps
    numbers = numbers_of(written(data, tmp_path / "out"), data)
    assert numbers["image"] == numbers["audio"]


def test_other_rates_are_noted(tmp_path: Path) -> None:
    """
    音の相手のサンプリング周波数が混ざっていれば, 音の入力データでそろえるように伝えるか
    """
    root = write_mixed(tmp_path / "data")
    write_sound(root / "audio/003.wav", np.full(800, 0.03), 16000)
    data = load_data(root, loader="image_folder", folders="pair")
    message = found_codes(data)["paired_rates"]["message"]
    assert "音声 audio のうち 1 件" in message and "8,000 Hz" in message


def test_depth_partner_of_sounds(tmp_path: Path) -> None:
    """
    音に合う深度の画像 (16 ビット) は, 元の数のまま入力データになるか
    """
    for index in range(COUNT):
        write_sound(tmp_path / f"data/echo/{index:03}.wav",
                    np.full(400, index / 100))
        place = tmp_path / f"data/depth/{index:03}.png"
        place.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(
            np.full((8, 8), 1000 + index, dtype=np.uint16)
        ).save(place)
    data = load_data(tmp_path / "data", loader="audio_folder",
                     folders="pair")
    arrays = written(data, tmp_path / "out")
    heights = arrays["depth"][:, 0, 0, 0]
    assert np.allclose(heights, 1000 + arrays["x"][:, 0, 0] * 100, atol=0.1)


def test_long_sounds_share_a_photo(tmp_path: Path) -> None:
    """
    録音を区間に分けると, どの区間の相手も, その録音の写真になるか
    """
    root = write_mixed(tmp_path / "data")
    data = load_data(root, loader="audio_folder", folders="pair",
                     split_seconds=0.025)
    assert len(data.frame) == 2 * COUNT
    assert set(data.frame["photo"].value_counts()) == {2}
    numbers = numbers_of(written(data, tmp_path / "out"), data)
    assert numbers["image"] == numbers["audio"]


@pytest.mark.parametrize("kind", LOADERS)
def test_new_mixed_item(tmp_path: Path, kind: str) -> None:
    """
    書き出したデータセットを読み直し, 新しい相手の 1 件を学習と同じ形にできるか
    """
    root = write_mixed(tmp_path / "data")
    data = load_data(root, loader=LOADERS[kind], folders="pair")
    export_dataset(data, {**SPLIT, "materials": draft(data)["materials"]},
                   tmp_path / "out")
    [record] = data.source["paired_files"]
    dataset = load_dataset(tmp_path / "out")
    place = data.frame[record["column"]].iloc[5]
    array = dataset.transform_material(record["name"], place,
                                       {"root": str(root)})
    assert array.shape == tuple(record["shape"])
    scale = {"image": 100, "audio": 255}[kind]
    assert round(float(array.reshape(-1)[0]) * scale) == 5
