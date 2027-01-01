"""
画像どうし, 音声どうしのファイルの組のテスト

書き出した配列が, 同じ件の組のままかを, 置き方を変えて確かめる. クラスごとの
フォルダを今までどおり読むことと, 組にも見えるときの気付きも確かめる
"""
import json
import wave
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    Data, detect, export_dataset, guess_pairs, load_data, load_dataset,
    model_inputs, prepare, profile
)
from ml_eda.itemprep import (
    apply_steps, check_item_steps, fill_lost, measured_mean, nearest
)
from ml_eda.materials import align_materials
from ml_eda.media import read_image

Image = pytest.importorskip("PIL.Image")

# 組の数
COUNT = 20

# 予測するものを決めない書き出し
SPLIT = {"task": "none", "split": {
    "method": "random", "valid": 0.2, "test": 0.2, "seed": 0
}}

# 画像の大きさをそろえる手順
SMALL = {"op": "resize", "width": 4, "height": 4}

# 置き方ごとの, 件と相手の場所の形
LAYOUTS = {
    "folders": ("blur/{i:03}", "sharp/{i:03}"),
    "numbered": ("blur/blur_{i:03}", "sharp/sharp_{i:03}"),
    "names": ("{i:03}_blur", "{i:03}_sharp"),
    "inside": ("{i:03}/blur", "{i:03}/sharp"),
    "splits": ("train/blur/{i:03}", "train/sharp/{i:03}"),
}


def write_picture(place: Path, pixels: np.ndarray) -> None:
    """
    画像を PNG に書く関数

    Parameters
    ----------
    place: Path
        書くファイル
    pixels: np.ndarray
        (高さ, 幅) か (高さ, 幅, 3) の値

    Returns
    ----------
    None
    """
    place.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels.astype(np.uint8)).save(place)


def write_sound(place: Path, samples: np.ndarray, rate: int = 8000) -> None:
    """
    16 bit の PCM の音を書く関数

    Parameters
    ----------
    place: Path
        書くファイル
    samples: np.ndarray
        (サンプルの数,) か (サンプルの数, チャンネル) の -1 から 1 の値
    rate: int = 8000
        サンプリング周波数

    Returns
    ----------
    None
    """
    place.parent.mkdir(parents=True, exist_ok=True)
    values = samples.reshape(len(samples), -1)
    with wave.open(str(place), "wb") as stream:
        stream.setnchannels(values.shape[1])
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes((values * 32767).astype("<i2").tobytes())


def write_pairs(
    root: Path, layout: str = "folders", skipped: tuple = (),
    side: int = 8
) -> Path:
    """
    ぼけた画像ときれいな画像の代わりに, 番号の分かる画像の組を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    layout: str = "folders"
        LAYOUTS のキー
    skipped: tuple = ()
        相手を書かない番号
    side: int = 8
        相手の縦と横

    Returns
    ----------
    root: Path
        書いたフォルダ. 件の値は番号, 相手の値は番号に 100 を足したもの
    """
    first, second = LAYOUTS[layout]
    for index in range(COUNT):
        write_picture(root / f"{first.format(i=index)}.png",
                      np.full((8, 8, 3), index))
        if index not in skipped:
            write_picture(root / f"{second.format(i=index)}.png",
                          np.full((side, side, 3), index + 100))

    return root


def write_sounds(root: Path, rate: int = 8000) -> Path:
    """
    混ざった音と, 元の 2 つの音の組を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    rate: int = 8000
        元の音のサンプリング周波数 (混ざった音は 8000 のまま)

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    rng = np.random.default_rng(0)
    for index in range(COUNT):
        parts = rng.uniform(-0.4, 0.4, (2, 400))
        step = rate // 8000
        write_sound(root / f"mix/{index:03}.wav", parts.sum(axis=0))
        write_sound(root / f"low/{index:03}.wav",
                    np.repeat(parts[0], step), rate)
        write_sound(root / f"high/{index:03}.wav",
                    np.repeat(parts[1], step), rate)

    return root


def found_codes(data: Data) -> dict[str, dict]:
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


def draft(data: Data, **more: object) -> dict:
    """
    分析の下書きの入力データで書き出すレシピを作る関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    **more: object
        レシピに足す項目

    Returns
    ----------
    recipe: dict
        レシピ
    """
    recipe = {**SPLIT, **profile(data)["items"]["recommended"], **more}

    return recipe


def written(
    data: Data, folder: Path, recipe: Optional[dict] = None
) -> dict[str, np.ndarray]:
    """
    書き出して, 学習用の入力データを読む関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    folder: Path
        書くフォルダ
    recipe: Optional[dict] = None
        レシピ (None なら分析の下書き)

    Returns
    ----------
    arrays: dict[str, np.ndarray]
        入力データの名前から学習用の配列
    """
    export_dataset(data, recipe or draft(data), folder)
    arrays = load_dataset(folder).materials("train")

    return arrays


@pytest.mark.parametrize("layout", LAYOUTS)
def test_pairs_stay_together(tmp_path: Path, layout: str) -> None:
    """
    どの置き方でも, 片方だけが件になり, 書き出しても同じ番号の組のままか
    """
    root = write_pairs(tmp_path / "data", layout)
    data = load_data(root, folders="pair")
    assert data.kind == "image" and len(data.frame) == COUNT
    assert "label" not in data.frame.columns
    assert "pairable_files" not in found_codes(data)
    assert "sharp" in found_codes(data)["paired_files"]["message"]
    partner = data.file_loader(data.frame["sharp"].iloc[3])
    assert partner.max() == data.load_item(3).max() + 100
    arrays = written(data, tmp_path / "out")
    first, second = (np.round(arrays[name][:, 0, 0, 0] * 255)
                     for name in ("x", "sharp"))
    assert len(first) == 12 and (second == first + 100).all()
    assert [item["name"] for item in model_inputs(tmp_path / "out")[
        "inputs"
    ]] == ["x", "sharp"]


def test_class_above_pairs_is_kept(tmp_path: Path) -> None:
    """
    組のフォルダの上のフォルダの名前は, クラスとして残るか
    """
    for name in ("river", "tower"):
        write_pairs(tmp_path / name)
    data = load_data(tmp_path, folders="pair")
    assert len(data.frame) == 2 * COUNT
    assert set(data.frame["label"]) == {"river", "tower"}
    assert data.frame["sharp"].str.contains("/sharp/").all()


def test_folders_are_classes_unless_chosen(tmp_path: Path) -> None:
    """
    選ばなければ今までどおりクラスとして読み, 組にも見えることを伝えるか
    """
    rng = np.random.default_rng(0)
    for index in range(COUNT):
        pixels = rng.integers(0, 256, (8, 8, 3))
        write_picture(tmp_path / f"a/sharp/{index}.png", pixels)
        write_picture(tmp_path / f"a/blur/{index}.png", pixels // 2 + 40)
        # 番号が同じだけの, 関係の無い画像
        for name in ("river", "tower"):
            write_picture(tmp_path / f"b/{name}/{index}.png",
                          rng.integers(0, 256, (8, 8, 3)))
    alike, apart = load_data(tmp_path / "a"), load_data(tmp_path / "b")
    for data, names in ((alike, {"blur", "sharp"}),
                        (apart, {"river", "tower"})):
        assert len(data.frame) == 2 * COUNT
        assert set(data.frame["label"]) == names
        assert "paired_files" not in data.source
    notice = found_codes(alike)["pairable_files"]
    assert notice["severity"] == "warning"
    assert "クラスとして読みました" in notice["message"]
    assert "「フォルダの分け方」を「組」" in notice["message"]
    assert found_codes(apart)["pairable_files"]["severity"] == "info"

    # クラスと決めた後は, もう聞かない
    chosen = load_data(tmp_path / "a", folders="class")
    assert set(chosen.frame["label"]) == {"blur", "sharp"}
    assert "pairable_files" not in found_codes(chosen)

    # 読み込む前にも, 同じ見分け方ができる
    assert guess_pairs(tmp_path / "a", "image") == {
        "main": "blur", "others": ["sharp"], "names": ["sharp"],
        "way": "folder", "count": COUNT, "alike": True,
    }
    assert guess_pairs(tmp_path / "b", "image")["alike"] is False


def test_guess_tells_material_names(tmp_path: Path) -> None:
    """
    読み込む前に, 入力データに使えないフォルダの名前を付け替えた後の名前も分かるか
    """
    for index in range(3):
        for number, name in enumerate(("input", "target")):
            write_picture(tmp_path / f"{name}/{index}.png",
                          np.full((8, 8, 3), index * 40 + number))
    names = guess_pairs(tmp_path, "image")["names"]
    data = load_data(tmp_path, folders="pair")
    assert names == ["target_picture"]
    assert names == [item["name"] for item in data.source["paired_files"]]


def test_notice_with_missing_partners(tmp_path: Path) -> None:
    """
    相手の欠けた件があっても, 中身が似ていれば伝え, 似ていなければ伝えないか
    """
    rng = np.random.default_rng(0)
    for index in range(COUNT):
        pixels = rng.integers(0, 200, (8, 8, 3))
        write_picture(tmp_path / f"a/blur/{index}.png", pixels)
        write_picture(tmp_path / f"b/river/{index}.png", pixels)
        if index > 2:
            write_picture(tmp_path / f"a/sharp/{index}.png", pixels + 50)
            write_picture(tmp_path / f"b/tower/{index}.png",
                          rng.integers(0, 256, (8, 8, 3)))
    notice = found_codes(load_data(tmp_path / "a"))["pairable_files"]
    assert "17 組" in notice["message"] and notice["severity"] == "warning"
    assert guess_pairs(str(tmp_path / "a"), "image")["count"] == COUNT - 3
    assert "pairable_files" not in found_codes(load_data(tmp_path / "b"))


@pytest.mark.parametrize("photo, depth, lacking", [
    ("rgb/{}.png", "depth/{}.png", 0), ("color/{}.jpg", "depth/{}.png", 3),
    ("shots/{}_scene.png", "shots/{}_depth.png", 0),
    ("写真/{}.png", "深度/{}.png", 0),
])
def test_photo_and_depth_are_pairs(
    tmp_path: Path, photo: str, depth: str, lacking: int
) -> None:
    """
    中身が似ていなくても, 片方だけが深度の名前なら組とみなして伝え, 組として読むと
    写真が件に, 深度が相手になるか
    """
    rng = np.random.default_rng(0)
    for index in range(COUNT):
        write_picture(tmp_path / photo.format(index),
                      rng.integers(0, 256, (8, 8, 3)))
        if index >= lacking:
            place = tmp_path / depth.format(index)
            place.parent.mkdir(exist_ok=True)
            Image.fromarray(
                rng.integers(500, 4000, (8, 8)).astype(np.uint16)
            ).save(place)
    notice = found_codes(load_data(tmp_path))["pairable_files"]
    guess = guess_pairs(tmp_path, "image")
    assert notice["severity"] == "warning" and guess["alike"] is True
    assert guess["count"] == COUNT - lacking
    assert (f"「{guess['others'][0]}」は深度の画像によくある名前です。写真と深"
            "度の組なら、読み込みの設定「フォルダの分け方」を「組」に") in notice[
                "message"
            ]
    data = load_data(tmp_path, folders="pair")
    assert len(data.frame) == COUNT
    assert set(data.frame["path"]) == {
        photo.format(index) for index in range(COUNT)
    }
    found = data.source["paired_files"][0]
    assert found["numbers"]["least"] >= 500


def test_only_depth_names_may_be_classes(tmp_path: Path) -> None:
    """
    どのフォルダも深度の名前なら, 名前では組と決めず, 中身が似ているかで見分けるか
    """
    rng = np.random.default_rng(0)
    for index in range(COUNT):
        for name in ("depth_near", "depth_far"):
            write_picture(tmp_path / f"{name}/{index}.png",
                          rng.integers(0, 256, (8, 8, 3)))
    notice = found_codes(load_data(tmp_path))["pairable_files"]
    assert notice["severity"] == "info"
    assert "深度の画像によくある名前" not in notice["message"]


def test_plain_folders_have_no_notice(tmp_path: Path) -> None:
    """
    同じ名前のファイルがそろわないフォルダと, 分割のフォルダと, 1 枚の画像では,
    組の気付きが出ないか
    """
    for index in range(COUNT):
        name = "river" if index < 12 else "tower"
        write_picture(tmp_path / f"a/{name}/{index}.png",
                      np.full((8, 8, 3), index))
        for split in ("train", "test"):
            write_picture(tmp_path / f"b/{split}/{index}.png",
                          np.full((8, 8, 3), index))
    for place in ("a", "b", "a/river/0.png"):
        data = load_data(tmp_path / place)
        assert "pairable_files" not in found_codes(data)
        assert guess_pairs(tmp_path / place, "image") is None


def test_no_pairs_to_make(tmp_path: Path) -> None:
    """
    組を選んだのに組にできる画像が無いときと, 知らない値では, 直し方を伝えて
    止まるか
    """
    for index in range(3):
        write_picture(tmp_path / f"{index}.png", np.full((8, 8, 3), index))
    with pytest.raises(ValueError, match="組にできる画像が見つかりません"):
        load_data(tmp_path, folders="pair")
    with pytest.raises(ValueError, match="フォルダの分け方"):
        load_data(tmp_path, folders="other")


def test_missing_partner_is_dropped(tmp_path: Path) -> None:
    """
    相手の無い件と, 組にならないファイルを伝え, 下書きが相手の無い件を除くか
    """
    root = write_pairs(tmp_path / "data", skipped=(3, 4))
    write_picture(root / "sharp" / "900.png", np.zeros((8, 8, 3)))
    write_picture(root / "cover.png", np.zeros((8, 8, 3)))
    data = load_data(root, folders="pair")
    assert len(data.frame) == COUNT and data.frame["sharp"].isna().sum() == 2
    codes = found_codes(data)
    assert "2 件に、組になる画像 sharp がありません" in (
        codes["paired_missing"]["message"]
    )
    assert "1 個" in codes["paired_extra"]["message"]
    assert "cover.png" in codes["unpaired_files"]["message"]
    export_dataset(data, draft(data), tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    assert sum(len(frame) for frame in dataset.frames.values()) == COUNT - 2


def test_sizes_are_matched_together(tmp_path: Path) -> None:
    """
    件の大きさをそろえる手順が相手にもかかり, 書き出したレシピをもう一度使っても
    重ならないか. align を外せば, 相手は元の大きさのままか
    """
    root = write_pairs(tmp_path / "data", side=16)
    data = load_data(root, folders="pair")
    assert {name: value.shape[1:] for name, value in written(
        data, tmp_path / "plain"
    ).items()} == {"x": (3, 8, 8), "sharp": (3, 16, 16)}

    resize = {"op": "resize", "width": 4, "height": 4}
    recipe = draft(data, item_steps=[resize, {"op": "grayscale"}])
    arrays = written(data, tmp_path / "small", recipe)
    assert arrays["x"].shape[1:] == (1, 4, 4)
    assert arrays["sharp"].shape[1:] == (3, 4, 4)
    again = load_dataset(tmp_path / "small").recipe
    assert again["materials"][0]["item_steps"] == [resize]
    assert prepare(data, again).recipe["materials"] == again["materials"]

    recipe["materials"][0]["align"] = False
    arrays = written(data, tmp_path / "large", recipe)
    assert arrays["sharp"].shape[1:] == (3, 16, 16)
    recipe["materials"][0]["align"] = "yes"
    with pytest.raises(ValueError, match="align"):
        prepare(data, recipe)


def test_mixed_colors_are_matched(tmp_path: Path) -> None:
    """
    相手に白黒とカラーが混ざっていれば, 下書きが色の数をそろえるか
    """
    root = write_pairs(tmp_path / "data")
    write_picture(root / "sharp" / "000.png", np.full((8, 8), 100))
    arrays = written(load_data(root, folders="pair"), tmp_path / "out")
    assert arrays["sharp"].shape[1:] == (3, 8, 8)


def test_folder_named_target(tmp_path: Path) -> None:
    """
    フォルダの名前が input と target でも, 使える名前の入力データになるか
    """
    for index in range(COUNT):
        for name, more in (("input", 0), ("target", 100)):
            write_picture(tmp_path / f"data/{name}/{index:03}.png",
                          np.full((8, 8, 3), index + more))
    data = load_data(tmp_path / "data", folders="pair")
    arrays = written(data, tmp_path / "out")
    first, second = (np.round(array[:, 0, 0, 0] * 255)
                     for array in arrays.values())
    assert (second == first + 100).all()


def test_partner_is_not_an_answer_column(tmp_path: Path) -> None:
    """
    相手の画像の列を目的変数に選ぶと止まり, 入力データに選ばないと伝えるか
    """
    data = load_data(write_pairs(tmp_path), folders="pair")
    with pytest.raises(ValueError, match="目的変数に選べません"):
        prepare(data, {**SPLIT, "task": "classification", "target": "sharp"})
    notes = prepare(data, SPLIT).notes
    assert any("sharp は、入力データに選んでいない" in note for note in notes)


@pytest.mark.parametrize("column", ["sharp", "target", "label"])
def test_table_points_to_pictures(tmp_path: Path, column: str) -> None:
    """
    正解の表の列が指す画像を件から外し, 相手にするか. ラベルによく使う列の
    名前でも, クラスにしないか
    """
    root = write_pairs(tmp_path / "data")
    pd.DataFrame({
        "file_name": [f"blur/{index:03}.png" for index in range(COUNT)],
        column: [f"sharp/{(index + 1) % COUNT:03}.png"
                 for index in range(COUNT)],
    }).to_csv(root / "metadata.csv", index=False)
    data = load_data(root)
    assert len(data.frame) == COUNT and "label" not in data.roles
    arrays = written(data, tmp_path / "out")
    first, second = (np.round(array[:, 0, 0, 0] * 255)
                     for array in arrays.values())
    assert (second == (first + 1) % COUNT + 100).all()


def test_table_points_to_the_next_picture(tmp_path: Path) -> None:
    """
    自分の行もある画像を, 別の行が続きの画像として指しても, 件に残るか
    """
    for index in range(COUNT):
        write_picture(tmp_path / f"{index:03}.png", np.full((8, 8, 3), index))
    pd.DataFrame({
        "file_name": [f"{index:03}.png" for index in range(COUNT - 1)],
        "next": [f"{index + 1:03}.png" for index in range(COUNT - 1)],
    }).to_csv(tmp_path / "metadata.csv", index=False)
    data = load_data(tmp_path)
    assert len(data.frame) == COUNT - 1
    assert data.frame["next"].tolist() == [
        f"{index + 1:03}.png" for index in range(COUNT - 1)
    ]


def test_sounds_become_pairs(tmp_path: Path) -> None:
    """
    混ざった音を件にし, 元の 2 つの音を相手として, 値のまま書き出すか
    """
    root = write_sounds(tmp_path / "data")
    data = load_data(root, folders="pair")
    assert data.kind == "audio" and len(data.frame) == COUNT
    arrays = written(data, tmp_path / "out")
    assert list(arrays) == ["x", "high", "low"]
    assert np.allclose(arrays["x"], arrays["high"] + arrays["low"], atol=1e-3)

    # 新しい 1 件の音も, 学習のときと同じ形になる
    dataset = load_dataset(tmp_path / "out")
    single = dataset.transform_material(
        "low", "low/000.wav", data.source
    )
    assert single.shape == arrays["low"].shape[1:]


def test_sounds_are_matched_together(tmp_path: Path) -> None:
    """
    周波数の違う相手を伝え, 件の手順でそろえるか. そろえなければ, 長さの違いが
    形に残るか
    """
    root = write_sounds(tmp_path / "data", 16000)
    data = load_data(root, folders="pair")
    assert found_codes(data)["paired_rates"]["severity"] == "warning"
    steps = [
        {"op": "resample", "rate": 8000},
        {"op": "mix_channels", "channels": 1},
        {"op": "fix_length", "seconds": 0.04},
    ]
    arrays = written(data, tmp_path / "out", draft(data, item_steps=steps))
    assert {value.shape[1:] for value in arrays.values()} == {(1, 320)}
    assert written(data, tmp_path / "raw")["low"].shape[1:] == (1, 800)


def test_uneven_sounds_are_noted(tmp_path: Path) -> None:
    """
    相手の音の長さがそろわないことを, 書き出す前に伝えるか
    """
    root = write_sounds(tmp_path / "data")
    write_sound(root / "low" / "000.wav", np.zeros(200))
    data = load_data(root, folders="pair")
    assert "paired_shapes" in found_codes(data)
    notes = prepare(data, draft(data), read_items=False).notes
    assert any("入力データ low" in note and "長さ" in note for note in notes)


def test_deep_sounds_are_found(tmp_path: Path) -> None:
    """
    3 段下にだけ音声のあるフォルダも読めるか
    """
    for name in ("train", "test"):
        write_sounds(tmp_path / "data" / name)
    data = load_data(tmp_path / "data", folders="pair")
    assert len(data.frame) == 2 * COUNT
    assert detect(tmp_path / "data")[0]["loader"] == "audio_folder"
    write_sounds(tmp_path / "deep" / "a" / "b")
    assert len(load_data(tmp_path / "deep").frame) == 3 * COUNT


def test_dataset_without_partner_is_unchanged(tmp_path: Path) -> None:
    """
    入力データを足さなければ, データセットの形のバージョンは今までと同じか
    """
    data = load_data(write_pairs(tmp_path / "data"), folders="pair")
    info = export_dataset(data, SPLIT, tmp_path / "out")
    assert load_dataset(tmp_path / "out").info["format_version"] == 1
    assert info is not None


def write_depth(
    root: Path, count: int = 12, mode: str = "I;16", main: str = "RGB"
) -> np.ndarray:
    """
    写真と, 同じ名前の深度の画像を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    count: int = 12
        枚数
    mode: str = "I;16"
        深度の画像の形式 (I;16 か F)
    main: str = "RGB"
        写真の形式

    Returns
    ----------
    depths: np.ndarray
        深度 (枚数, 高さ, 幅). 左上の画素は 0
    """
    rng = np.random.default_rng(0)
    depths = rng.integers(500, 4000, (count, 6, 8)).astype(np.float32)
    depths[:, 0, 0] = 0
    if mode == "F":
        depths = depths / 1000
    for folder in ("images", "depth"):
        (root / folder).mkdir(parents=True)
    tail = "tif" if mode == "F" else "png"
    for index, depth in enumerate(depths):
        pixels = depth.astype(np.uint16 if mode == "I;16" else np.float32)
        Image.fromarray(pixels).save(root / "depth" / f"{index:03}.{tail}")
        photo = rng.integers(0, 255, (6, 8, 3)).astype(np.uint8)
        Image.fromarray(photo if main == "RGB" else pixels).save(
            root / "images" / f"{index:03}.png"
        )

    return depths


def exported_depth(data: Data, out: Path, **changed: Any) -> tuple:
    """
    下書きのとおりに書き出し, 写真と深度と, 元の並びでの位置を返す関数

    Parameters
    ----------
    data: Data
        組として読んだデータ
    out: Path
        書き出す場所
    **changed: Any
        レシピに足すもの

    Returns
    ----------
    held: tuple
        データセット, 写真, 深度, 元の並びでの位置
    """
    drafted = profile(data)["items"]["recommended"]
    export_dataset(data, {
        "task": "none", "split": {"method": "none"}, **drafted, **changed
    }, out)
    dataset = load_dataset(out)
    arrays = dataset.materials("train")
    spots = [int(Path(place).stem)
             for place in dataset.frames["train"]["path"]]

    return dataset, arrays["x"], arrays["depth"], spots


@pytest.mark.parametrize("mode", ["I;16", "F"])
def test_numbers_in_pictures(tmp_path: Path, mode: str) -> None:
    """
    組の相手の 16 ビットと浮動小数の画像を, 縮めずに元の数で書き出し, 新しい 1
    枚にも同じようにかけることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    mode: str
        深度の画像の形式

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    depths = write_depth(root, mode=mode)
    data = load_data(root, loader="image_folder", folders="pair")
    dataset, photos, depth, spots = exported_depth(data, tmp_path / "out")
    assert depth.dtype == np.float32
    assert np.array_equal(depth, depths[spots][:, None])
    assert photos.max() <= 1

    # 単位は分からないので, 数の大きさと, 0 の画素のあることだけを伝える
    found = {item["code"]: item["message"]
             for item in profile(data)["findings"]}
    assert "単位はファイルから分からない" in found["paired_numbers"]
    assert "約 2.1 % は 0" in found["paired_zeros"]
    place = data.frame["depth"].iloc[3]
    array = dataset.transform_material("depth", place, data.source)
    assert np.array_equal(array, depths[3][None])

    # 8 ビットの深度の画像は, 同じ単位の数ではないので断る
    Image.new("L", (8, 6)).save(root / "depth" / "flat.png")
    with pytest.raises(ValueError, match="1 色の 16 ビットか浮動小数"):
        dataset.transform_material("depth", "depth/flat.png", data.source)


def test_numbers_keep_when_resized(tmp_path: Path) -> None:
    """
    写真と一緒に大きさを変えても, 深度の数を混ぜず, 掛ける数は最後の値だけに効く
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    depths = write_depth(root)
    data = load_data(root, loader="image_folder", folders="pair")
    for order in (1, -1):
        material = {
            "name": "depth", "kind": "image", "column": "depth",
            "item_steps": [{"op": "resize", "width": 4, "height": 3},
                           {"op": "raw_values", "scale": 0.001}][::order]
        }
        _, photos, depth, spots = exported_depth(
            data, tmp_path / f"out{order}", materials=[material],
            item_steps=[{"op": "resize", "width": 4, "height": 3}]
        )
        assert photos.shape[2:] == depth.shape[2:] == (3, 4)
        for index, spot in enumerate(spots):
            assert np.isin(
                depth[index], (depths[spot] * 0.001).astype(np.float32)
            ).all()


def test_numbers_unit(tmp_path: Path) -> None:
    """
    深度の単位が transforms.json から分かれば, メートルにすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pose = np.eye(4).tolist()
    for index, (shared, scale, above) in enumerate((
        ({}, 0.001, "./"),
        ({"depth_unit_scale_factor": 0.0002}, 0.0002, "/home/data/scene/"),
        ({"depth": {"depth_format": "png16_centimeter"}}, 0.01, "")
    )):
        root = tmp_path / str(index)
        depths = write_depth(root)
        (root / "transforms.json").write_text(json.dumps({
            **shared, "fl_x": 9.0, "frames": [{
                "file_path": f"images/{spot:03}.png",
                "depth_file_path": f"{above}depth/{spot:03}.png",
                "transform_matrix": pose
            } for spot in range(12)]
        }), encoding="utf-8")
        data = load_data(root, loader="image_folder", folders="pair")
        _, _, depth, spots = exported_depth(data, tmp_path / f"out{index}")
        assert np.allclose(depth[:, 0], depths[spots] * scale)
        found = {item["code"]: item["message"]
                 for item in profile(data)["findings"]}
        assert f"{scale:g} を掛け、メートルに" in found["paired_numbers"]
        assert "depth_files" not in data.source
        assert "camera_rest" not in found

    # 小数で書いた深度は, 単位が書いてあるときだけ変える
    root = tmp_path / "float"
    depths = write_depth(root, mode="F")
    (root / "transforms.json").write_text(json.dumps({"frames": [{
        "file_path": f"images/{spot:03}.png",
        "depth_file_path": f"depth/{spot:03}.tif", "transform_matrix": pose
    } for spot in range(12)]}), encoding="utf-8")
    data = load_data(root, loader="image_folder", folders="pair")
    _, _, depth, spots = exported_depth(data, tmp_path / "out_float")
    assert np.array_equal(depth[:, 0], depths[spots])


@pytest.mark.parametrize("folders", [None, "pair"])
@pytest.mark.parametrize("shared, photo, place, scale", [
    # NeRFCapture (SplaTAM の nerfcapture2dataset.py) の書き方
    ({"integer_depth_scale": 10 / 65535, "w": 8, "h": 6}, "rgb/{}.png",
     "depth/{}.png", 10 / 65535),
    # instant-ngp の書き方. 写真の拡張子は省ける
    ({"camera_angle_x": 0.8, "integer_depth_scale": 0.0005}, "./rgb/{}",
     "./depth/{}.png", 0.0005),
    # 倍率を書いていなければ, 単位は分からない
    ({"fl_x": 9.0}, "rgb/{}.png", "depth/{}.png", None)
])
def test_depth_path_scale(
    tmp_path: Path, folders: Optional[str], shared: dict, photo: str,
    place: str, scale: Optional[float]
) -> None:
    """
    深度の場所を depth_path に書く形の transforms.json でも, 書いてある倍率でメー
    トルにすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    folders: Optional[str]
        フォルダの読み方 (None なら, 項目で組にする)
    shared: dict
        全体に書く項目
    photo: str
        写真の場所の形
    place: str
        深度の場所の形
    scale: Optional[float]
        メートルにする倍率 (分からなければ None)

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    depths = write_depth(root)
    (root / "images").rename(root / "rgb")
    (root / "transforms.json").write_text(json.dumps({**shared, "frames": [{
        "transform_matrix": np.eye(4).tolist(),
        "file_path": photo.format(f"{spot:03}"),
        "depth_path": place.format(f"{spot:03}")
    } for spot in range(12)]}), encoding="utf-8")
    data = load_data(root, loader="image_folder",
                     **({"folders": folders} if folders else {}))
    assert len(data.frame) == 12
    _, _, depth, spots = exported_depth(data, tmp_path / "out")
    assert np.allclose(depth[:, 0], depths[spots] * (scale or 1))
    found = {item["code"]: item["message"]
             for item in profile(data)["findings"]}
    assert ("単位はファイルから分からない" if scale is None else
            f"{scale:g} を掛け、メートルに") in found["paired_numbers"]
    assert "camera_rest" not in found


def mark_images(root: Path, spots: Iterable[int], folder: str) -> None:
    """
    write_depth が書いた画像の 2 行目の左の 2 つの画素を, 65,535 に変える関数

    Parameters
    ----------
    root: Path
        write_depth に渡したフォルダ
    spots: Iterable[int]
        変える画像の番号
    folder: str
        深度の画像のフォルダの新しい名前

    Returns
    ----------
    None
    """
    for spot in spots:
        place = root / "depth" / f"{spot:03}.png"
        numbers = np.array(Image.open(place))
        numbers[1, :2] = 65535
        Image.fromarray(numbers).save(place)
    (root / "depth").rename(root / folder)


@pytest.mark.parametrize("spots", [[0], [1], range(36)],
                         ids=["one", "unseen", "all"])
@pytest.mark.parametrize("way", ["name", "frames", "both", "table"])
def test_depth_marks(
    tmp_path: Path, spots: Iterable[int], way: str
) -> None:
    """
    深度と分かる画像の 65,535 を, 何枚にあっても, 調べなかった画像にだけあっても,
    0 に直すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    spots: Iterable[int]
        65,535 の画素を入れる画像の番号 (1 は, 調べる 12 枚に入らない)
    way: str
        深度と分かる理由 (フォルダの名前, transforms.json の項目 (組にする読み方
        が 2 つ), 正解の表の列の名前)

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    folder = "depth_mm" if way == "name" else "d"
    depths = write_depth(root, count=36)
    mark_images(root, spots, folder)
    if way in ("frames", "both"):
        (root / "transforms.json").write_text(json.dumps({"frames": [{
            "file_path": f"images/{spot:03}.png",
            "depth_file_path": f"d/{spot:03}.png",
            "transform_matrix": np.eye(4).tolist()
        } for spot in range(36)]}), encoding="utf-8")
    if way == "table":
        pd.DataFrame({
            "file_name": [f"images/{spot:03}.png" for spot in range(36)],
            "深度": [f"d/{spot:03}.png" for spot in range(36)]
        }).to_csv(root / "metadata.csv", index=False)
    data = load_data(root, loader="image_folder",
                     **({"folders": "pair"} if way in ("name", "both")
                        else {}))
    [item] = data.source["paired_files"]
    assert item["steps"] == [{
        "op": "raw_values", "missing": 65535,
        **({"scale": 0.001} if way in ("frames", "both") else {})
    }]
    assert item["numbers"]["most"] < 4000

    drafted = profile(data)["items"]["recommended"]
    export_dataset(data, {
        "task": "none", "split": {"method": "none"}, **drafted
    }, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    held = dataset.materials("train")[item["name"]][:, 0]
    order = [int(Path(place).stem)
             for place in dataset.frames["train"]["path"]]
    wanted = depths * item["steps"][0].get("scale", 1)
    wanted[[*spots], 1, :2] = 0
    assert np.allclose(held, wanted[order])

    # 新しい写真の深度にも, 同じようにかける
    place = data.frame[item["column"]].iloc[1]
    numbers = np.array(Image.open(root / place))
    numbers[5, 7] = 65535
    Image.fromarray(numbers).save(root / place)
    fresh = dataset.transform_material(item["name"], place, data.source)
    assert fresh[0, 5, 7] == 0 and np.isclose(fresh[0, 5, 6], wanted[1, 5, 6])

    found = {item["code"]: item["message"]
             for item in profile(data)["findings"]}
    seen = 1 not in [*spots] or len([*spots]) > 1
    assert ("0 か 65,535 です" in found["paired_zeros"]) == seen
    assert ("65,535 の画素があれば" in found["paired_numbers"]) != seen
    assert "paired_marks" not in found and "e+0" not in str(found)


@pytest.mark.parametrize("folder", ["height", "depth_conf"])
def test_marks_without_depth(tmp_path: Path, folder: str) -> None:
    """
    深度と分からない画像の 65,535 は, 伝えるだけで変えず, 印の数を書けば 0 に直す
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    folder: str
        画像のフォルダの名前

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    write_depth(root)
    mark_images(root, range(12), folder)
    data = load_data(root, loader="image_folder", folders="pair")
    [item] = data.source["paired_files"]
    assert item["steps"] == [{"op": "raw_values"}]
    found = {item["code"]: item["message"]
             for item in profile(data)["findings"]}
    assert "約 4.2 % は 65,535 です" in found["paired_marks"]
    assert "約 2.1 % は 0 です" in found["paired_zeros"]
    for missing, least, most in ((None, 65535, 65535), (65535, 500, 4000)):
        drafted = profile(data)["items"]["recommended"]
        if missing:
            drafted["materials"][0]["item_steps"][0]["missing"] = missing
        out = tmp_path / str(missing)
        export_dataset(data, {
            "task": "none", "split": {"method": "none"}, **drafted
        }, out)
        held = load_dataset(out).materials("train")[item["name"]]
        assert least <= held.max() <= most


def test_depth_without_marks(tmp_path: Path) -> None:
    """
    0 から 65,535 まで続く深度と, 0 と 65,535 だけの画像では, 65,535 を印とみなさな
    いことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for kind in ("stretched", "flat", "float"):
        root = tmp_path / kind
        depths = write_depth(root, mode="F" if kind == "float" else "I;16")
        for index, depth in enumerate(depths):
            place = root / "depth" / f"{index:03}.png"
            if kind == "stretched":
                pixels = (depth / depth.max() * 65535).astype(np.uint16)
            elif kind == "flat":
                pixels = np.where(depth > 2000, 65535, 0).astype(np.uint16)
            else:
                pixels = depth / depth.max() * np.float32(65535)
                place = place.with_suffix(".tif")
            Image.fromarray(pixels).save(place)
        data = load_data(root, loader="image_folder", folders="pair")
        [item] = data.source["paired_files"]
        assert item["steps"] == [{
            "op": "raw_values", **({"missing": -1} if kind == "float" else {})
        }]
        assert item["numbers"]["most"] == 65535
        codes = [found["code"] for found in profile(data)["findings"]]
        assert ("paired_marks" in codes) == (kind != "float")
        _, _, held, _ = exported_depth(data, tmp_path / f"out_{kind}")
        assert held.max() == 65535


def float_pairs(
    root: Path, changes: dict[int, list[float]], folder: str = "depth"
) -> tuple[Data, np.ndarray]:
    """
    write_depth の浮動小数の深度の 2 行目の左の画素を変えて, 組として読む関数

    Parameters
    ----------
    root: Path
        置くフォルダ
    changes: dict[int, list[float]]
        画像の番号から, 左から順に書く値
    folder: str = "depth"
        深度の画像のフォルダの新しい名前

    Returns
    ----------
    pairs: tuple[Data, np.ndarray]
        読んだデータと, 変える前の深度
    """
    depths = write_depth(root, mode="F")
    for index, values in changes.items():
        pixels = depths[index].copy()
        pixels[1, :len(values)] = values
        Image.fromarray(pixels).save(root / "depth" / f"{index:03}.tif")
    (root / "depth").rename(root / folder)
    data = load_data(root, loader="image_folder", folders="pair")

    return data, depths


@pytest.mark.parametrize("mark, reason", [
    (1e10, "10,000,000,000 はほかの値の 10 倍より大きい同じ数なので"),
    (65504.0, "65,504 はほかの値の 10 倍より大きい同じ数なので"),
    (65535.0, "65,535 は 16 ビットの最大の値で"),
    (-1.0, "深度は 0 より小さくならないので、-1 は測れなかった所の印"),
    (-9999.0, "深度は 0 より小さくならないので、-9,999 は測れなかった")
])
def test_float_depth_marks(
    tmp_path: Path, mark: float, reason: str
) -> None:
    """
    浮動小数の深度の, 測れなかった所の印を 0 に直し, 数と理由を伝えることを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    mark: float
        印の数
    reason: str
        気付きに入る理由

    Returns
    ----------
    None
    """
    data, depths = float_pairs(tmp_path / "data", {
        index: [mark, mark] for index in range(12)
    })
    [item] = data.source["paired_files"]
    assert item["steps"] == [{"op": "raw_values", "missing": int(mark)}]
    assert 0 < item["numbers"]["least"] < item["numbers"]["most"] < 4
    _, _, held, order = exported_depth(data, tmp_path / "out")
    wanted = depths[order]
    wanted[:, 1, :2] = 0
    assert np.array_equal(held[:, 0], wanted)
    found = {item["code"]: item["message"]
             for item in profile(data)["findings"]}
    assert reason in found["paired_zeros"] and "paired_marks" not in found
    assert ("も測った値なら" in found["paired_zeros"]) == (mark > 0)


def test_float_depth_marks_in_new_files(tmp_path: Path) -> None:
    """
    調べた画像に印が無い浮動小数の深度でも, 新しい写真の -1 は 0 に直すことを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data, depths = float_pairs(tmp_path / "data", {})
    [item] = data.source["paired_files"]
    assert item["steps"] == [{"op": "raw_values", "missing": -1}]
    message = next(found["message"] for found in profile(data)["findings"]
                   if found["code"] == "paired_numbers")
    assert "-1 の画素があれば、測れなかった所の印とみなして" in message
    dataset, *_ = exported_depth(data, tmp_path / "out")
    place = data.frame["depth"].iloc[0]
    pixels = depths[0].copy()
    pixels[5, 7] = -1
    Image.fromarray(pixels).save(tmp_path / "data" / place)
    fresh = dataset.transform_material("depth", place, data.source)
    assert fresh[0, 5, 7] == 0 and fresh[0, 5, 6] == pixels[5, 6]


@pytest.mark.parametrize("changes, steps", [
    ({3: [1e10]}, {"missing": -1}), ({3: [-1, -2]}, {})
])
def test_float_values_kept(
    tmp_path: Path, changes: dict, steps: dict
) -> None:
    """
    1 つの画素だけ飛び抜けた値と, 何通りもある負の値は, 印とみなさないことを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    changes: dict
        書き換える画素
    steps: dict
        決まる手順の引数

    Returns
    ----------
    None
    """
    data, _ = float_pairs(tmp_path / "data", changes)
    [item] = data.source["paired_files"]
    assert item["steps"] == [{"op": "raw_values", **steps}]
    _, _, held, _ = exported_depth(data, tmp_path / "out")
    assert max(changes[3]) in held or min(changes[3]) in held


def test_float_marks_without_depth(tmp_path: Path) -> None:
    """
    深度と分からない浮動小数の画像では, 飛び抜けて大きい同じ数を伝えるだけで変え
    ず, 負の値は印とみなさないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name, values in (("far", [1e10, 1e10]), ("low", [-1, -1])):
        data, _ = float_pairs(tmp_path / name, {
            index: values for index in range(12)
        }, "height")
        [item] = data.source["paired_files"]
        assert item["steps"] == [{"op": "raw_values"}]
        found = {item["code"]: item["message"]
                 for item in profile(data)["findings"]}
        assert ("paired_marks" in found) == (name == "far")
        if name == "far":
            assert "に 10000000000 と書いてください" in found["paired_marks"]


def test_marks_are_not_mixed_when_resized(tmp_path: Path) -> None:
    """
    大きさを変える手順の前でも後でも, 印の数を 0 に直せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    write_depth(root)
    mark_images(root, range(12), "depth")
    data = load_data(root, loader="image_folder", folders="pair")
    for order in (1, -1):
        material = {
            "name": "depth", "kind": "image", "column": "depth",
            "item_steps": [{"op": "resize", "width": 4, "height": 6},
                           {"op": "raw_values", "missing": 65535}][::order]
        }
        _, _, depth, _ = exported_depth(
            data, tmp_path / f"out{order}", materials=[material],
            item_steps=[{"op": "resize", "width": 4, "height": 6}]
        )
        assert (depth[:, 0, 1, 0] == 0).all() and 500 <= depth.max() < 4000


@pytest.mark.parametrize("mark, mode", [
    (0, "I;16"), (65535, "I;16"), (-1, "F"), (1e10, "F"),
    (float("nan"), "F"), (float("inf"), "F")
])
def test_measured_pixels_only(
    tmp_path: Path, mark: float, mode: str
) -> None:
    """
    測れなかった所の印がどの数でも, 縮めるときに混ざらず, 埋めるときは周りの測れ
    た値になることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    mark: float
        測れなかった所の印
    mode: str
        画像の形式

    Returns
    ----------
    None
    """
    # 縦横 2 つずつの升. 左上は 3 つ, 右上は 1 つ, 左下は全てが測れなかった画素
    pixels = np.array([[mark, mark, 900, mark], [mark, 500, 1100, 1000],
                       [mark, mark, 700, 800], [mark, mark, 900, 1000]])
    place = tmp_path / f"depth.{'png' if mode == 'I;16' else 'tif'}"
    Image.fromarray(pixels.astype(
        np.uint16 if mode == "I;16" else np.float32
    )).save(place)
    raw = {"op": "raw_values", "scale": 0.01}
    raw |= {"missing": mark} if mark and np.isfinite(mark) else {}
    small = {"op": "resize", "width": 2, "height": 2}
    made = []
    for fill, method in ((None, None), ("zero", "nearest"), ("zero", "mean"),
                         ("near", "mean")):
        steps = [{**raw, "fill": fill}, {**small, "method": method}]
        check_item_steps(steps, "image")
        made.append(apply_steps(read_image(place), steps).tolist())

    # 何も選ばなければ, 今までと同じ最も近い 1 画素
    plain, chosen, mean, filled = made
    assert plain == chosen == [[5, 10], [0, 10]]
    assert mean == [[5, 10], [0, 8.5]]
    assert filled[0] == [5, 10] and filled[1][1] == 8.5
    assert 5 <= filled[1][0] <= 10


def test_fill_lost_shapes() -> None:
    """
    縦横が奇数の画像も埋められ, 測れた値は変わらず, 測れた画素が無ければ 0 のまま
    であることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    for shape in ((1, 1), (1, 7), (5, 3), (17, 33)):
        depth = rng.uniform(1, 2, shape).astype(np.float32)
        lost = rng.random(shape) < 0.7
        lost.flat[0] = False
        filled = fill_lost(np.where(lost, 0, depth))
        assert filled.shape == shape and filled.dtype == np.float32
        assert np.array_equal(filled[~lost], depth[~lost])
        assert depth[~lost].min() <= filled.min()
        assert filled.max() <= depth[~lost].max()
    assert not fill_lost(np.zeros((5, 3), dtype=np.float32)).any()

    # 大きくする向きと, 縮め方が割り切れない大きさ
    depth = rng.uniform(1, 2, (6, 8)).astype(np.float32)
    depth[0, 0] = 0
    assert np.array_equal(measured_mean(depth, 16, 12),
                          nearest(depth, 16, 12))
    small = measured_mean(depth, 5, 4)
    assert small.shape == (4, 5) and 1 <= small.min() <= small.max() <= 2


def test_shrink_way_stays_with_depth(tmp_path: Path) -> None:
    """
    組にした深度の下書きの縮め方と埋め方が今までと同じで, 選んだ縮め方が大きさを
    そろえる相手に移らないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 深度を点に戻す課題と, 深度を正解にする課題があるので, 下書きには入れない
    root = tmp_path / "data"
    write_depth(root)
    data = load_data(root, loader="image_folder", folders="pair")
    drafts = draft(data)
    steps = [*(drafts.get("item_steps") or []), *[
        step for item in drafts["materials"] for step in item["item_steps"]
    ]]
    assert any(step["op"] == "raw_values" for step in steps)
    assert not any({"method", "fill"} & {*step} for step in steps)

    # 先頭が深度で, 相手が写真の組
    recipe = {
        "item_steps": [{"op": "raw_values"}, {
            "op": "resize", "width": 4, "height": 3, "method": "mean"
        }],
        "materials": [{"name": "photo", "kind": "image", "align": True,
                       "item_steps": [{"op": "rgb"}]}],
    }
    align_materials("image", recipe)
    assert recipe["materials"][0]["item_steps"] == [
        {"op": "resize", "width": 4, "height": 3}, {"op": "rgb"}
    ]
    assert recipe["item_steps"][1]["method"] == "mean"


def write_frames(
    root: Path, count: int = 12, photo: str = "images/{i:03}.png",
    bare: bool = False, **others: str
) -> list[dict]:
    """
    写真と, ほかの画像と, その場所を書いた transforms.json を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    count: int = 12
        枚数
    photo: str = "images/{i:03}.png"
        写真の場所の形
    bare: bool = False
        写真の場所を, フォルダを除いた名前だけで書くか
    **others: str
        1 枚の項目の名前から, 画像の場所の形 (画像は写真と同じ色つき)

    Returns
    ----------
    frames: list[dict]
        書いた 1 枚ごとの項目
    """
    frames = []
    for index in range(count):
        pose = np.eye(4)
        pose[0, 3] = index
        entry = {"file_path": photo, **others}
        for step, (key, shape) in enumerate(entry.items()):
            entry[key] = shape.format(i=index)
            write_picture(root / entry[key],
                          np.full((6, 8, 3), index * 10 + step))
        if bare:
            entry["file_path"] = Path(entry["file_path"]).name
        frames.append({**entry, "transform_matrix": pose.tolist()})
    (root / "transforms.json").write_text(
        json.dumps({"fl_x": 9.0, "frames": frames}), encoding="utf-8"
    )

    return frames


@pytest.mark.parametrize("photo, key, place, name", [
    ("images/{i:03}.png", "depth_file_path", "depth/{i:03}.png", "depth"),
    ("rgb/{i:03}.png", "raw_depth_file_path", "depth/{i:03}.png",
     "raw_depth"),
    ("{i:03}.png", "depth_file_path", "{i:03}_depth.png", "depth"),
    ("images/{i:03}.png", "mask_path", "masks/m{i}.png", "mask"),
])
def test_frames_point_to_pictures(
    tmp_path: Path, photo: str, key: str, place: str, name: str
) -> None:
    """
    transforms.json が写真のほかに指す画像を, 件に数えず, 写真の組の相手にする
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    photo: str
        写真の場所の形
    key: str
        場所を書いた項目
    place: str
        指す画像の場所の形
    name: str
        学習のコードでの名前

    Returns
    ----------
    None
    """
    # 写真の場所を名前だけで書いても, 同じ名前の深度を写真と取り違えない
    for bare in (False, True):
        root = tmp_path / f"data{bare:d}"
        write_frames(root, photo=photo, bare=bare, **{key: place})
        data = load_data(root, loader="image_folder")
        assert data.frame["path"].tolist() == [
            photo.format(i=index) for index in range(12)
        ]
        assert "label" not in data.frame
        found = {item["code"]: item["message"]
                 for item in profile(data)["findings"]}
        assert f"項目 {key} に場所を書いた画像 12 件" in found["paired_files"]
        assert not {"camera_missing", "camera_rest", "pairable_files"} & {
            *found
        }
        assert guess_pairs(root, "image") is None

        out = tmp_path / f"out{bare:d}"
        export_dataset(data, {
            "task": "none", "split": {"method": "none"},
            **profile(data)["items"]["recommended"]
        }, out)
        arrays = load_dataset(out).materials("train")
        assert len(arrays["x"]) == 12
        assert np.allclose(arrays[name] - arrays["x"], 1 / 255)


def test_frames_of_scenes(tmp_path: Path) -> None:
    """
    場面のフォルダが並んでいても, 場面ごとの深度を組にし, 単位も場面ごとの倍率で
    そろえることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    depths = {}
    for scene in ("a", "b"):
        depths[scene] = write_depth(root / scene, count=6)
        (root / scene / "transforms.json").write_text(json.dumps({
            "depth_unit_scale_factor": 0.0002, "frames": [{
                "file_path": f"images/{spot:03}.png",
                "depth_file_path": f"./depth/{spot:03}.png",
                "transform_matrix": np.eye(4).tolist()
            } for spot in range(6)]
        }), encoding="utf-8")
    data = load_data(root, loader="image_folder")
    assert data.frame["scene"].tolist() == ["a"] * 6 + ["b"] * 6
    _, _, depth, spots = exported_depth(data, tmp_path / "out")
    assert len(depth) == 12
    assert np.allclose(depth[:, 0], depths["a"][spots] * 0.0002)


def test_frames_with_gaps(tmp_path: Path) -> None:
    """
    深度の無い写真, 写真の無い深度, transforms.json に無い深度と写真, 次の写真を
    指す項目を読み分けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    frames = write_frames(root, depth_file_path="depth/{i:03}.png")
    write_picture(root / "images" / "more.png", np.zeros((6, 8, 3)))
    del frames[2]["depth_file_path"], frames[11]["depth_file_path"]
    frames[3]["transform_matrix"] = "無し"
    for index, entry in enumerate(frames[:-1]):
        entry["next_file_path"] = frames[index + 1]["file_path"]
    frames[4]["name_path"] = "これは場所ではない"
    (root / "images" / "005.png").unlink()
    (root / "transforms.json").write_text(
        json.dumps({"frames": frames}), encoding="utf-8"
    )
    data = load_data(root, loader="image_folder")

    # 誰の深度でもない画像も, 深度のフォルダにあれば件に数えない
    table = data.frame.set_index("path")
    assert table.index.tolist() == [
        f"images/{name}.png" for name in (
            *(f"{index:03}" for index in range(12) if index != 5), "more"
        )
    ]
    assert table["next"]["images/000.png"] == "images/001.png"
    assert table["next"]["images/011.png"] is None
    assert table["depth"]["images/003.png"] == "depth/003.png"
    assert table["depth"][["images/002.png", "images/more.png"]].isna().all()
    [depth] = [item for item in data.source["paired_files"]
               if item["name"] == "depth"]
    assert depth["extra_examples"] == [
        "depth/005.png", "depth/002.png", "depth/011.png"
    ]
    assert depth["missing"] == 3
    messages = [item["message"] for item in profile(data)["findings"]
                if item["code"] == "paired_extra"]
    assert any("組になる画像が書いていないので" in text for text in messages)


@pytest.mark.parametrize("content, count", [
    ("{", 24), ('{"frames": []}', 24), ("no pose", 12), ("other", 24)
])
def test_unusable_frames(tmp_path: Path, content: str, count: int) -> None:
    """
    カメラの位置を読めなくても, 画像は読めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    content: str
        transforms.json の中身 (no pose は位置だけが無いもの, other は別の撮影の
        もの)
    count: int
        件数. 写真と深度の組が分かるときだけ, 深度を件に数えない

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    frames = write_frames(root, depth_file_path="depth/{i:03}.png")
    if content == "no pose":
        content = json.dumps({"frames": [
            {**entry, "transform_matrix": None} for entry in frames
        ]})
    elif content == "other":
        content = json.dumps({"frames": [
            {**entry, "file_path": f"photos/x{index}.png"}
            for index, entry in enumerate(frames)
        ]})
    (root / "transforms.json").write_text(content, encoding="utf-8")
    data = load_data(root, loader="image_folder")
    assert len(data.frame) == count
    codes = {item["code"] for item in profile(data)["findings"]}
    assert "camera_unused" in codes
    assert ("paired_files" in codes) == (count == 12)


def test_plain_pictures_stay(tmp_path: Path) -> None:
    """
    8 ビットの画像と, 件の側も 16 ビットの組と, 組でない 16 ビットの画像の読み方
    は変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_depth(tmp_path / "both", main="I;16")
    data = load_data(tmp_path / "both", loader="image_folder", folders="pair")
    [item] = data.source["paired_files"]
    assert item["steps"] == [] and "numbers" not in item
    _, photos, depth, _ = exported_depth(data, tmp_path / "out")
    assert max(photos.max(), depth.max()) < 0.1

    # 手順を選べば, 件の側も元の数で使える
    raw = {"op": "raw_values"}
    data = load_data(tmp_path / "both" / "depth", loader="image_folder")
    export_dataset(data, {
        "task": "none", "split": {"method": "none"}, "item_steps": [raw]
    }, tmp_path / "raw")
    dataset = load_dataset(tmp_path / "raw")
    assert dataset.materials("train")["x"].max() > 3000
    place = tmp_path / "both" / "depth" / "000.png"
    assert dataset.transform_item(place).shape == (1, 6, 8)

    # 写真を 8 ビットで読んだ値は, 元の数を持つ画像でも同じ
    picture = read_image(place)
    assert picture.dtype == np.uint8 and picture.max() <= 16
    assert (picture + 0).numbers is None
    Image.new("L", (8, 6), 7).save(tmp_path / "gray.png")
    assert type(read_image(tmp_path / "gray.png")) is np.ndarray


@pytest.mark.parametrize("steps, message", [
    ([{"op": "raw_values"}, {"op": "rgb"}], "一緒に使わないで"),
    ([{"op": "raw_values"}, {"op": "raw_values"}], "1 つだけ置き"),
    ([{"op": "raw_values", "scale": 0}], "0 より大きい数"),
    ([{"op": "raw_values", "scale": "mm"}], "0 より大きい数"),
    ([{"op": "raw_values", "missing": "mm"}], "測れなかった所の印」は、数"),
    ([{"op": "raw_values", "missing": True}], "測れなかった所の印」は、数"),
    ([{"op": "raw_values", "missing": float("nan")}],
     "測れなかった所の印」は、数"),
    ([{"op": "raw_values", "fill": "mean"}],
     "測れなかった所の扱い」は、zero か near"),
    ([{**SMALL, "method": "area"}], "元の数の縮め方」は、nearest か mean"),
    ([{**SMALL, "method": "mean"}], "前に「元の数のまま使う」を置いて"),
    ([{**SMALL, "method": "mean"}, {"op": "raw_values"}],
     "前に「元の数のまま使う」を置いて")
])
def test_raw_value_mistakes(steps: list, message: str) -> None:
    """
    元の数のまま使う手順の, できない使い方を断ることを確かめる関数

    Parameters
    ----------
    steps: list
        1 件ごとの前処理
    message: str
        エラーに入る文

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match=message):
        check_item_steps(steps, "image")


def test_chosen_way(tmp_path: Path) -> None:
    """
    名前の違う所を設定で選ぶと, その所だけで組にし, 無ければ選び直し方を伝えること
    を確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # フォルダでもファイルの名前でも組になる置き方
    root = tmp_path / "both"
    for index, scene in enumerate(("day", "night", "rain")):
        for number, view in enumerate(("front", "side")):
            write_picture(root / f"{scene}/{view}.png",
                          np.full((8, 8, 3), index * 10 + number))
    ways = {}
    for way in ("pair", "pair_folder", "pair_file"):
        data = load_data(root, folders=way)
        [record, *_] = data.source["paired_files"]
        ways[way] = (len(data.frame), record["layout"], record["main"])
    assert ways["pair_folder"] == (2, "folder", "day")
    assert ways["pair_file"] == (3, "inside", "front")
    assert ways["pair"] in (ways["pair_folder"], ways["pair_file"])

    write_pairs(tmp_path / "folders", "folders")
    write_sounds(tmp_path / "sounds")
    assert len(load_data(tmp_path / "folders",
                         folders="pair_folder").frame) == COUNT
    assert len(load_data(tmp_path / "sounds",
                         folders="pair_folder").frame) == COUNT
    for name in ("folders", "sounds"):
        with pytest.raises(ValueError, match="ファイル名ごとに種類が違う"):
            load_data(tmp_path / name, folders="pair_file")
