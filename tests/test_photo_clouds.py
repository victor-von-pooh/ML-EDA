"""
写真と点群のファイルの組のテスト

写真から 3D の形を作る課題のように, 写真を件, 点群を相手として読むときの, 置き方と,
点の数をそろえる手順の下書きと, 書き出した配列が同じ件の組のままかを確かめる
"""
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pytest
from test_filepairs import (
    COUNT, SPLIT, draft, found_codes, write_picture, write_sound, written
)

from ml_eda import (
    export_dataset, guess_pairs, load_data, load_dataset, prepare
)
from ml_eda.items import write_ply
from ml_eda.materials import material_notes
from ml_eda.partnersteps import LARGE_CLOUD, MOST_POINTS

pytest.importorskip("PIL.Image")

# 置き方ごとの, 写真と点群の場所の形と, 記録に残る置き方
LAYOUTS = {
    "folders": ("photo/{i:03}", "cloud/{i:03}", "folder"),
    "names": ("{i:03}_photo", "{i:03}_cloud", "name"),
    "inside": ("{i:03}/photo", "{i:03}/cloud", "inside"),
    "beside": ("{i:03}", "{i:03}", "beside"),
    "table": ("walk/{i:03}", "shapes/{j:03}", "table"),
}


def write_shapes(
    root: Path, layout: str = "folders", counts: Sequence[int] = (50,),
    lost: Sequence[int] = (), suffix: str = "ply"
) -> Path:
    """
    番号の分かる写真と点群の組を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    layout: str = "folders"
        LAYOUTS のキー
    counts: Sequence[int] = (50,)
        点の数 (件ごとに順に使う)
    lost: Sequence[int] = ()
        位置が数でない点を 1 つ入れる番号
    suffix: str = "ply"
        点群の拡張子 (ply か xyz)

    Returns
    ----------
    root: Path
        書いたフォルダ. 写真の値と, 全ての点の位置が番号. 表の置き方では, 点群のファ
        イルの番号は写真と逆の順
    """
    photo, cloud, _ = LAYOUTS[layout]
    rows = []
    for index in range(COUNT):
        places = [
            f"{form.format(i=index, j=COUNT - 1 - index)}.{end}"
            for form, end in ((photo, "png"), (cloud, suffix))
        ]
        write_picture(root / places[0], np.full((8, 8, 3), index))
        points = np.full((counts[index % len(counts)], 3), float(index))
        if index in lost:
            points[0] = np.nan
        place = root / places[1]
        place.parent.mkdir(parents=True, exist_ok=True)
        if suffix == "ply":
            write_ply(place, {"points": points})
        else:
            np.savetxt(place, points)
        rows.append(places)
    if layout == "table":
        pd.DataFrame(rows, columns=["file_name", "body"]).to_csv(
            root / "metadata.csv", index=False
        )

    return root


def check_numbers(arrays: dict[str, np.ndarray], name: str) -> None:
    """
    書き出した写真と点群が, 同じ番号の組のままかを確かめる関数

    Parameters
    ----------
    arrays: dict[str, np.ndarray]
        入力データの名前から配列
    name: str
        点群の入力データの名前

    Returns
    ----------
    None
    """
    numbers = np.round(arrays["x"][:, 0, 0, 0] * 255)
    assert len({*numbers.tolist()}) == len(numbers) == 12
    assert np.array_equal(
        arrays[name], np.broadcast_to(numbers[:, None, None],
                                      arrays[name].shape)
    )


@pytest.mark.parametrize("suffix", ("ply", "xyz"))
@pytest.mark.parametrize("layout", LAYOUTS)
def test_photos_and_clouds_stay_together(
    tmp_path: Path, layout: str, suffix: str
) -> None:
    """
    どの置き方でも, 写真が件, 点群が相手になり, 書き出しても同じ番号の組のままか. 点の
    数がそろっていれば, 手順は入れない
    """
    root = write_shapes(tmp_path / "data", layout, suffix=suffix)
    guess = guess_pairs(root, "image", mixed=True)
    assert guess["kinds"] == ["pointcloud"] and guess["alike"]
    data = load_data(root, loader="image_folder", folders="pair")
    assert data.kind == "image" and len(data.frame) == COUNT
    [record] = data.source["paired_files"]
    assert guess["names"] == [record["name"]]
    assert (record["kind"], record["main_kind"]) == ("pointcloud", "image")
    assert (record["layout"], record["count"]) == (LAYOUTS[layout][2], COUNT)
    assert record["shape"] == [50, 3]
    codes = found_codes(data)
    assert f"点群 {COUNT} 件" in codes["paired_files"]["message"]
    assert not {"pairable_files", "paired_shapes", "paired_large"} & {*codes}

    # 画面で 1 件を開くときは, 点群の読み方で読む
    partner = data.file_loader(data.frame[record["column"]].iloc[3])
    assert partner["points"].shape == (50, 3)
    recipe = draft(data)
    assert recipe["materials"] == [{
        "name": record["name"], "kind": "pointcloud",
        "column": record["column"], "item_steps": []
    }]
    arrays = written(data, tmp_path / "out", recipe)
    assert arrays[record["name"]].shape == (12, 50, 3)
    check_numbers(arrays, record["name"])


@pytest.mark.parametrize("layout", LAYOUTS)
def test_unchosen_files_are_read_as_before(
    tmp_path: Path, layout: str
) -> None:
    """
    組を選んでいなければ, 写真だけ, 点群だけのフォルダと同じ件を読み, 組にする選び方
    を伝えるか
    """
    root = write_shapes(tmp_path / "data", layout)
    data = load_data(root, loader="image_folder")
    assert len(data.frame) == COUNT and "paired_files" not in data.source
    notice = found_codes(data)["pairable_files"]
    assert "点群" in notice["message"] and "「組」" in notice["message"]
    data = load_data(root, loader="pointcloud")
    assert len(data.frame) == COUNT
    notice = found_codes(data)["pairable_files"]
    assert "「画像のフォルダ」として読み込み" in notice["message"]
    assert "画像を 1 件ずつのデータ、点群をその相手として" in notice["message"]

    # 写真の無い点群だけのフォルダでは, 何も伝えない
    (tmp_path / "plain").mkdir()
    write_ply(tmp_path / "plain/000.ply", {"points": np.zeros((5, 3))})
    alone = load_data(tmp_path / "plain", loader="pointcloud")
    assert "pairable_files" not in found_codes(alone)


@pytest.mark.parametrize("counts, points, texts", (
    ((300, 700, 520), 256, ["300 点から 700 点", "選んだ点だけを使います"]),
    ([600] * 18 + [70, 80], 64, ["「点の数の統一」で 64 点に"]),
    ([600] * 19 + [70], 512, ["点の少ない 1 件は同じ点を重ねて"]),
    ((3000, 3100), MOST_POINTS, ["で 1,024 点に"]),
))
def test_uneven_clouds_are_matched(
    tmp_path: Path, counts: Sequence[int], points: int, texts: list
) -> None:
    """
    点の数のそろわない点群は, 9 割の件で点を重ねずに済む数にそろえる手順と, 変わる件
    の数を伝え, 下書きのまま書き出せるか
    """
    root = write_shapes(tmp_path / "data", counts=counts)
    data = load_data(root, loader="image_folder", folders="pair")
    message = found_codes(data)["paired_shapes"]["message"]
    assert "入力データ cloud の 1 件ごとの前処理に" in message
    assert [text for text in texts if text not in message] == []
    recipe = draft(data)
    assert recipe["materials"][0]["item_steps"] == [
        {"op": "sample_points", "points": points}
    ]
    arrays = written(data, tmp_path / "out", recipe)
    assert arrays["cloud"].shape == (12, points, 3)
    check_numbers(arrays, "cloud")


@pytest.mark.parametrize("counts, lost, points, text", (
    ((LARGE_CLOUD + 1,), (), MOST_POINTS, "2,049 点の点群です"),
    ((300,), (2, 5), 256, "のうち 2 件には、位置が数でない点があります"),
    ((LARGE_CLOUD,), (), None, None),
))
def test_even_clouds_are_thinned(
    tmp_path: Path, counts: tuple, lost: tuple, points: int, text: str
) -> None:
    """
    点の数がそろっていても, 点の多すぎる点群と, 位置が数でない点のある点群には, 点の
    数の手順を入れて理由を伝えるか. 書き出した点は, 全て数になるか
    """
    root = write_shapes(tmp_path / "data", counts=counts, lost=lost)
    data = load_data(root, loader="image_folder", folders="pair")
    codes = found_codes(data)
    recipe = draft(data)
    if text is None:
        assert not {"paired_large", "paired_shapes"} & {*codes}
        assert recipe["materials"][0]["item_steps"] == []
        return
    assert text in codes["paired_large"]["message"]
    assert recipe["materials"][0]["item_steps"] == [
        {"op": "sample_points", "points": points}
    ]
    arrays = written(data, tmp_path / "out", recipe)
    assert np.isfinite(arrays["cloud"]).all()
    check_numbers(arrays, "cloud")


def test_missing_and_broken_clouds(tmp_path: Path) -> None:
    """
    点群の無い写真と, 写真の無い点群と, 読めない点群を伝え, 除いて書き出せるか
    """
    root = write_shapes(tmp_path / "data")
    (root / "cloud/004.ply").unlink()
    (root / "photo/009.png").unlink()
    (root / "cloud/006.ply").write_text("壊れたファイル", encoding="utf-8")
    write_ply(root / "cloud/007.ply", {"points": np.full((5, 3), np.nan)})
    data = load_data(root, loader="image_folder", folders="pair")
    codes = found_codes(data)
    assert "photo/004.png" in codes["paired_missing"]["message"]
    assert "cloud/009.ply" in codes["paired_extra"]["message"]
    unread = "".join(item["message"] for item in codes.values())
    assert "cloud/006.ply" in unread and "cloud/007.ply" in unread
    numbers = np.round(
        written(data, tmp_path / "out")["x"][:, 0, 0, 0] * 255
    )
    assert not {4, 6, 7, 9} & {*numbers.tolist()}


def test_photo_pairs_with_clouds_stay(tmp_path: Path) -> None:
    """
    写真と深度の組のフォルダに点群が増えても, 写真と深度の組のままか. 写真と音声と点
    群なら, 写真に 2 つの相手が付くか
    """
    root = write_shapes(tmp_path / "depths")
    for index in range(COUNT):
        write_picture(root / f"depth/{index:03}.png",
                      np.full((8, 8), 200 - index))
    data = load_data(root, loader="image_folder", folders="pair")
    [record] = data.source["paired_files"]
    assert (record["name"], record["kind"]) == ("depth", "image")

    root = write_shapes(tmp_path / "sounds", counts=(300, 200))
    for index in range(COUNT):
        write_sound(root / f"voice/{index:03}.wav",
                    np.full(400, index / 100))
    data = load_data(root, loader="image_folder", folders="pair")
    assert {item["name"]: item["kind"]
            for item in data.source["paired_files"]} == {
        "cloud": "pointcloud", "voice": "audio"
    }
    arrays = written(data, tmp_path / "out")
    check_numbers(arrays, "cloud")
    assert np.allclose(arrays["voice"][:, 0, 0] * 100,
                       arrays["x"][:, 0, 0, 0] * 255, atol=0.1)


def test_new_clouds_are_matched(tmp_path: Path) -> None:
    """
    書き出したデータセットを読み直し, 点の数の違う新しい点群を, 学習と同じ形にできる
    か
    """
    root = write_shapes(tmp_path / "data", counts=(300, 200))
    data = load_data(root, loader="image_folder", folders="pair")
    recipe = {**SPLIT, "materials": draft(data)["materials"]}
    export_dataset(data, recipe, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    write_ply(tmp_path / "new.ply", {"points": np.full((900, 3), 7.0)})
    array = dataset.transform_material("cloud", "new.ply",
                                       {"root": str(tmp_path)})
    assert array.shape == (128, 3) and (array == 7).all()


@pytest.mark.parametrize("counts, lost, text", (
    ((30, 40), (), "点の数がそろっていません"),
    ((30,), (3,), "位置が数でない点があります"), ((30,), (), None)
))
def test_uneven_clouds_are_noted(
    tmp_path: Path, counts: tuple, lost: tuple, text: str
) -> None:
    """
    手順の無い点群の入力データで, 書き出しが失敗するか, 数でない値が残るときに, 足す手順を
    伝えるか
    """
    root = write_shapes(tmp_path / "data", counts=counts, lost=lost)
    data = load_data(root, loader="image_folder", folders="pair")
    material = {"name": "cloud", "kind": "pointcloud", "column": "cloud",
                "item_steps": []}
    recipe = {**SPLIT, "materials": [material]}
    notes = material_notes(data, recipe, [*range(COUNT)])
    assert [text in note for note in notes] == ([True] if text else [])
    if len(counts) > 1:
        with pytest.raises(ValueError, match="点の数の統一"):
            prepare(data, recipe)
    recipe["materials"][0]["item_steps"] = [
        {"op": "sample_points", "points": 32}
    ]
    assert material_notes(data, recipe, [*range(COUNT)]) == []
