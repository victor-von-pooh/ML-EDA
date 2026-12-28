"""
画像どうし, 音声どうしのファイルの組のテスト

書き出した配列が, 同じ件の組のままかを, 置き方を変えて確かめる. クラスごとの
フォルダを今までどおり読むことと, 組にも見えるときの気付きも確かめる
"""
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    Data, detect, export_dataset, guess_pairs, load_data, load_dataset,
    model_inputs, prepare, profile
)

Image = pytest.importorskip("PIL.Image")

# 組の数
COUNT = 20

# 予測するものを決めない書き出し
SPLIT = {"task": "none", "split": {
    "method": "random", "valid": 0.2, "test": 0.2, "seed": 0
}}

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
    分析の下書きの材料で書き出すレシピを作る関数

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
    書き出して, 学習用の材料を読む関数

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
        材料の名前から学習用の配列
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
    読み込む前に, 材料に使えないフォルダの名前を付け替えた後の名前も分かるか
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
    フォルダの名前が input と target でも, 使える名前の材料になるか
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
    相手の画像の列を目的変数に選ぶと止まり, 材料に選ばないと伝えるか
    """
    data = load_data(write_pairs(tmp_path), folders="pair")
    with pytest.raises(ValueError, match="目的変数に選べません"):
        prepare(data, {**SPLIT, "task": "classification", "target": "sharp"})
    notes = prepare(data, SPLIT).notes
    assert any("sharp は、材料に選んでいない" in note for note in notes)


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
    assert any("材料 low" in note and "長さ" in note for note in notes)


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
    材料を足さなければ, データセットの形のバージョンは今までと同じか
    """
    data = load_data(write_pairs(tmp_path / "data"), folders="pair")
    info = export_dataset(data, SPLIT, tmp_path / "out")
    assert load_dataset(tmp_path / "out").info["format_version"] == 1
    assert info is not None
