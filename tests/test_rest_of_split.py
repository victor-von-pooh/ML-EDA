"""
train と test のように分けたデータを書いてある分け方で書き出したレシピを, train だけに
なったデータに使うテスト

評価に使う件を取り分けると, 残りは train だけになることが多い. 同じレシピで学習し直せる
ことと, 初めて入れた train だけのデータの読み方が変わらないことを確かめる
"""
from pathlib import Path

import numpy as np
import pytest
from test_filepairs import write_sound

from ml_eda import (
    Data, export_dataset, load_data, load_dataset, prepare, profile
)
from ml_eda.media import FOLDER_SPLIT

# 1 件ずつのファイルの種類と, 1 件ごとの前処理
STEPS = {
    "image": [{"op": "normalize"}],
    "audio": [{"op": "fix_length", "seconds": 0.01}],
    "pointcloud": [{"op": "sample_points", "points": 8}],
    "array": [], "stacked": []
}

# クラスごとか, まとめた配列の, 学習用とテスト用の件の数
TRAIN, TEST = 10, 3


def write_part(root: Path, kind: str, part: str, count: int) -> Path:
    """
    1 つの分割の件を, 種類ごとの形で書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    kind: str
        STEPS の名前 (stacked は, X_train.npy のようにまとめた配列)
    part: str
        分割のフォルダの名前
    count: int
        件の数

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    random = np.random.default_rng(len(part))
    root.mkdir(parents=True, exist_ok=True)
    if kind == "stacked":
        for name in ("X", "y"):
            np.save(root / f"{name}_{part}.npy", random.normal(
                size=(count, 6, 6)
            ))
        return root
    for index in range(2 * count):
        name = "ab"[index % 2]
        place = root / part / name / f"{name}{index:02}"
        place.parent.mkdir(parents=True, exist_ok=True)
        if kind == "image":
            image = pytest.importorskip("PIL.Image")
            image.fromarray(random.integers(
                0, 255, (6, 6, 3), dtype=np.uint8
            )).save(place.with_suffix(".png"))
        elif kind == "audio":
            write_sound(place.with_suffix(".wav"),
                        random.uniform(-0.5, 0.5, 800))
        elif kind == "pointcloud":
            np.savetxt(place.with_suffix(".xyz"), random.normal(size=(16, 3)))
        else:
            np.save(place.with_suffix(".npy"), random.normal(size=(6, 6)))

    return root


def written_recipe(data: Data, kind: str) -> dict:
    """
    分析の下書きから, 書いてある分け方で分けるレシピを作る関数

    Parameters
    ----------
    data: Data
        学習用とテスト用に分けたデータ
    kind: str
        STEPS の名前

    Returns
    ----------
    recipe: dict
        レシピ
    """
    found = profile(data)
    [draft] = [item for item in found["splits"]
               if item["column"].startswith(FOLDER_SPLIT)]
    recipe = {
        **({"task": "none", **found["items"]["recommended"]}
           if kind == "stacked" else {
               "task": "classification", "target": "label"
           }), "item_steps": STEPS[kind], "split": draft["split"]
    }

    return recipe


@pytest.mark.parametrize("kind", STEPS)
def test_rest_is_written_with_the_same_recipe(
    tmp_path: Path, kind: str
) -> None:
    """
    train だけのデータも同じレシピで書き出せ, 検証用は学習用の一部から取り, テスト用が
    無いことを伝える. 読み込みと分析は, 分け方の列の無い今までのまま

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        STEPS の名前

    Returns
    ----------
    None
    """
    root = write_part(tmp_path / "whole", kind, "train", TRAIN)
    recipe = written_recipe(
        load_data(write_part(root, kind, "test", TEST)), kind
    )
    rest = load_data(write_part(tmp_path / "rest", kind, "train", TRAIN))
    export_dataset(rest, recipe, tmp_path / "out")
    assert FOLDER_SPLIT not in rest.frame and profile(rest)["splits"] == []
    assert "folder_split" not in rest.source

    info = load_dataset(tmp_path / "out").info
    total = TRAIN if kind == "stacked" else 2 * TRAIN
    assert {name: part["rows"] for name, part in info["splits"].items()} == {
        "train": total * 4 // 5, "valid": total // 5
    }
    assert "データが train の件だけなので、テスト用はありません。" in info["notes"]

    # 学習用が無ければ, 分け方を選び直すように伝えて止まる
    tests = load_data(write_part(tmp_path / "tests", kind, "test", TRAIN))
    with pytest.raises(ValueError, match="test の件だけで、学習用が"):
        prepare(tests, recipe)


def test_columns_of_the_table_are_not_made(tmp_path: Path) -> None:
    """
    フォルダの名前の列でない分け方の列が無いときと, 分割のフォルダに置いていないとき
    は, 選び直すように伝えて止まる. 表に元からある同じ名前の列は, その値のまま使う

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    rest = load_data(write_part(tmp_path / "rest", "array", "train", TRAIN))
    plain = load_data(write_part(tmp_path / "plain", "array", "測定", TRAIN))
    for data, column in ((rest, "part"), (plain, FOLDER_SPLIT)):
        with pytest.raises(ValueError, match=f"{column}。今のデータにある列か"):
            prepare(data, {"task": "none", "split": {
                "method": "given", "column": column
            }})

    # 表の folder_split 列と, フォルダの名前の列の両方があるデータ
    root = tmp_path / "both"
    for part, count in (("train", TRAIN), ("test", TEST)):
        write_part(root, "array", part, count)
    files = sorted(root.rglob("*.npy"))
    sides = ("train", "valid", "valid", "valid")
    lines = [f"{file.relative_to(root).as_posix()},{sides[index % 4]}"
             for index, file in enumerate(files)]
    (root / "metadata.csv").write_text(
        "\n".join([f"file_name,{FOLDER_SPLIT}", *lines]), encoding="utf-8"
    )
    whole = load_data(root)
    made = whole.source["folder_split"]["column"]
    assert made != FOLDER_SPLIT
    for file in files[:2 * TEST]:
        assert "test" in file.parts
        file.unlink()
    (root / "metadata.csv").write_text("\n".join([
        f"file_name,{FOLDER_SPLIT}", *lines[2 * TEST:]
    ]), encoding="utf-8")
    left = load_data(root)
    for column, sizes in ((FOLDER_SPLIT, {"train": 5, "valid": 15}),
                          (made, {"train": 20})):
        frames = prepare(left, {"task": "none", "split": {
            "method": "given", "column": column
        }}, read_items=False).frames
        assert {name: len(part) for name, part in frames.items()} == sizes
