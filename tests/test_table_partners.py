"""
正解の表に相手の画像の場所を書き, ラベルの列なども並べたデータのテスト

相手の番号は, 表と名前で違う組になるように, 件の番号と逆の順に付ける. 組を選んだとき
に表のとおりの相手になることと, 選んでいないときに読み方が変わらず, 組にできることが
伝わることを確かめる
"""
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import pytest
from test_filepairs import (
    COUNT, found_codes, write_picture, write_sound
)

from ml_eda import EVERY_WAY, Data, guess_every, load_data
from ml_eda.names import OPTION_NAMES

pytest.importorskip("PIL.Image")

# 相手の場所と並べる列. 読み込みが作る列と同じ名前か, ラベルに使う名前
EXTRAS = {
    "文字のラベル": ("label", lambda index: "ab"[index % 2]),
    "数のラベル": ("target", lambda index: index * 1.5),
    "同じ名前の列": ("width", lambda index: index),
}

# 件と相手の, ファイルの場所の形
FOLDERS = ("left/{:03}.png", "right/{:03}.png")
NAMES = ("{:03}_left.png", "{:03}_right.png")


def write_table(
    root: Path, extra: str, count: int = COUNT,
    forms: tuple[str, str] = FOLDERS,
    place: Optional[Callable[[int], str]] = None, files: Optional[int] = None
) -> Path:
    """
    左の写真と右の写真と, 右の写真の場所を書いた正解の表を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    extra: str
        EXTRAS のキー
    count: int = COUNT
        件の数
    forms: tuple[str, str] = FOLDERS
        左と右の写真の場所の形
    place: Optional[Callable[[int], str]] = None
        件の番号から, 表に書く右の写真の場所 (None なら partner_place)
    files: Optional[int] = None
        右の写真のファイルを, 表の先頭から何件分書くか (None なら全て)

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    name, value = EXTRAS[extra]
    rows = []
    for index in range(count):
        partner = forms[1].format(count - 1 - index)
        rows.append({
            "file_name": forms[0].format(index), name: value(index),
            "right": partner if place is None else place(index)
        })
        pixels = np.full((8, 8, 3), index)
        write_picture(root / rows[-1]["file_name"], pixels)
        if files is None or index < files:
            write_picture(root / partner, pixels + 100)
    pd.DataFrame(rows).to_csv(root / "metadata.csv", index=False)

    return root


def partner_places(data: Data) -> dict[str, list]:
    """
    件の場所の順に, 相手の場所を並べる関数

    Parameters
    ----------
    data: Data
        読み込んだデータ

    Returns
    ----------
    places: dict[str, list]
        相手の列の名前から, 件ごとの場所 (相手が無ければ None)
    """
    frame = data.frame.sort_values("path")
    places = {
        item["column"]: [None if pd.isna(place) else place
                         for place in frame[item["column"]]]
        for item in data.source.get("paired_files") or []
    }

    return places


@pytest.mark.parametrize("extra", EXTRAS)
@pytest.mark.parametrize("way", ["pair", "pair_folder", EVERY_WAY])
@pytest.mark.parametrize("count", [4, COUNT])
def test_chosen_pairs_follow_the_table(
    tmp_path: Path, extra: str, way: str, count: int
) -> None:
    """
    組を選ぶと, ラベルの列などがある表でも, 番号でなく表に書いた相手と組になるか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    extra: str
        EXTRAS のキー
    way: str
        読み込みの設定 folders の値
    count: int
        件の数 (少ないと, 左の写真どうしも 1 件にまとめられる名前に見える)

    Returns
    ----------
    None
    """
    root = write_table(tmp_path / "data", extra, count)
    data = load_data(root, loader="image_folder", folders=way)
    assert partner_places(data) == {
        "right": [f"right/{count - 1 - index:03}.png"
                  for index in range(count)]
    }
    assert "pairable_files" not in found_codes(data)


@pytest.mark.parametrize("extra", EXTRAS)
def test_unchosen_reading_stays_and_tells(tmp_path: Path, extra: str) -> None:
    """
    何も選んでいなければ, 右の写真も 1 件ずつ読んだまま, 表に相手の場所があると伝える
    か. クラスを選んだ後は伝えないか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    extra: str
        EXTRAS のキー

    Returns
    ----------
    None
    """
    root = write_table(tmp_path / "data", extra)
    data = load_data(root, loader="image_folder")
    assert len(data.frame) == 2 * COUNT and not partner_places(data)
    assert set(data.frame["label"]) == {"left", "right"}
    found = found_codes(data)["pairable_files"]
    assert found["severity"] == "warning" and found["columns"] == ["right"]
    assert f"画像 {COUNT} 件のうち、「right」は {COUNT} 件" in found["message"]
    assert f"「{OPTION_NAMES['folders']}」を「組」に" in found["message"]
    assert "欠けたまま" not in found["message"]
    chosen = load_data(root, loader="image_folder", folders="class")
    assert len(chosen.frame) == 2 * COUNT
    assert "pairable_files" not in found_codes(chosen)


@pytest.mark.parametrize("blank", [True, False])
def test_missing_partners_are_told(tmp_path: Path, blank: bool) -> None:
    """
    相手の場所か, その場所の画像が一部の件にしか無ければ, その件の数と, 残りの件の相
    手が欠けることを伝えるか. 組を選ぶと, そのとおりに欠けるか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    blank: bool
        表の場所を空にするか (False なら, 場所の画像を書かない)

    Returns
    ----------
    None
    """
    half = COUNT // 2
    listed = [f"right/{COUNT - 1 - index:03}.png" for index in range(COUNT)]
    root = write_table(
        tmp_path / "data", "文字のラベル",
        place=lambda index: "" if blank and index >= half else listed[index],
        files=None if blank else half
    )
    found = found_codes(load_data(root, loader="image_folder"))
    told = found["pairable_files"]
    assert told["severity"] == "info"
    assert f"画像 {COUNT} 件のうち、「right」は {half} 件" in told["message"]
    assert "相手が欠けたまま" in told["message"]
    places = partner_places(
        load_data(root, loader="image_folder", folders="pair")
    )
    assert places["right"] == listed[:half] + [None] * (COUNT - half)


def test_wrong_places_are_not_told_as_pairs(tmp_path: Path) -> None:
    """
    表の場所に画像が 1 つも無ければ, 表に書いた相手と組にできるとは伝えないか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write_table(
        tmp_path / "data", "文字のラベル",
        place=lambda index: f"other/{index:03}.png"
    )
    found = found_codes(load_data(root, loader="image_folder"))
    assert "表に書いた相手" not in found["pairable_files"]["message"]


def test_labels_from_the_table_stay_in_pairs(tmp_path: Path) -> None:
    """
    フォルダに分けずに表でラベルを付けたデータでも, 相手の場所があると伝え, 組を選ぶと
    ラベルを残したまま表の相手と組になるか. 読む前の推定も同じ件の数を返すか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write_table(tmp_path / "data", "文字のラベル", forms=NAMES)
    data = load_data(root, loader="image_folder")
    assert "label_table" in data.source and len(data.frame) == COUNT
    message = found_codes(data)["pairable_files"]["message"]
    assert f"「right」は {COUNT} 件" in message
    paired = load_data(root, loader="image_folder", folders="pair")
    assert paired.frame["label"].tolist() == data.frame["label"].tolist()
    assert partner_places(paired)["right"] == [
        f"{COUNT - 1 - index:03}_right.png" for index in range(COUNT)
    ]
    assert guess_every(root, "image") is None


def test_tables_of_sounds_read_as_before(tmp_path: Path) -> None:
    """
    音声を件にして写真を相手に書いた表は, 写真の側から組にしても, 音声との組のままか.
    写真を, ほかの写真の相手とみなさないか

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    rows = []
    for index in range(4):
        write_picture(tmp_path / f"{index:03}.png", np.full((8, 8, 3), index))
        write_sound(tmp_path / f"{index:03}.wav", np.full(400, index / 100))
        rows.append({
            "file_name": f"{index:03}.wav", "label": index % 2,
            "photo": f"{index:03}.png" if index else ""
        })
    pd.DataFrame(rows).to_csv(tmp_path / "metadata.csv", index=False)
    data = load_data(tmp_path, loader="image_folder", folders="pair")
    assert data.source["paired_files"][0]["kind"] == "audio"
    assert len(data.frame) == 3
