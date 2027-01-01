"""
学習用とテスト用のフォルダに分けた数値の配列 (train/force/0001.npy など) のテスト

画像のフォルダと同じ決まりで, 分けたフォルダの配列をまとめて読む. 同じ番号の名前が
学習用とテスト用の両方にあっても取り違えないことと, テスト用に正解が無くても読める
ことと, 元の分け方のまま書き出せることを確かめる
"""
from pathlib import Path

import numpy as np
import pytest

from ml_eda import (
    Data, detect, export_dataset, guess_kinds, load_data, load_dataset, profile
)
from ml_eda.media import FOLDER_SPLIT

# 分けたフォルダごとの件の数と, 値に足す数 (どちらのフォルダの件かが分かるように)
SPLITS = {"train": (12, 0), "test": (5, 100)}

# 種類ごとの値の大きさ
SIZES = {"force": 1.0, "heat": 300.0, "moved": 0.01}


def write_splits(
    root: Path, place: str, kinds: dict, lacking: tuple = ()
) -> Path:
    """
    件の分かる値の配列を, 学習用とテスト用のフォルダに分けて書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    place: str
        {split}, {kind}, {item} を入れた場所 (拡張子は除く)
    kinds: dict
        種類の名前から値の大きさ
    lacking: tuple = ()
        テスト用に置かない種類

    Returns
    ----------
    root: Path
        書いたフォルダ. 値は (番号 + 1 + 足す数) x 大きさ
    """
    for split, (count, start) in SPLITS.items():
        for item in range(count):
            for kind, size in kinds.items():
                if split == "test" and kind in lacking:
                    continue
                file = root / f"{place}.npy".format(
                    split=split, kind=kind, item=f"{item:03}"
                )
                file.parent.mkdir(parents=True, exist_ok=True)
                np.save(file, np.full((4, 5), (item + 1 + start) * size))

    return root


def told(data: Data) -> dict[str, str]:
    """
    分析の気付きの文を, コードで引けるようにする関数

    Parameters
    ----------
    data: Data
        読み込んだデータ

    Returns
    ----------
    texts: dict[str, str]
        コードから文
    """
    texts = {item["code"]: item["message"]
             for item in profile(data)["findings"]}

    return texts


def exported(data: Data, folder: Path) -> dict[str, np.ndarray]:
    """
    書き出したデータセットの, 全ての分割の配列をつないで返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    folder: Path
        書き出すフォルダ

    Returns
    ----------
    held: dict[str, np.ndarray]
        モデルの入力 (x), 正解 (y), 残りの入力データの配列の, 1 件ごとの先頭の値
    """
    export_dataset(data, {
        **profile(data)["items"]["recommended"], "item_steps": [],
        "split": {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0}
    }, folder)
    dataset, parts = load_dataset(folder), {}
    for split in ("train", "valid", "test"):
        found = {**dataset.materials(split), "y": dataset.arrays(split)[1]}
        for name, value in found.items():
            parts.setdefault(name, []).append(
                value.reshape(len(value), -1)[:, 0]
            )
    held = {name: np.concatenate(values) for name, values in parts.items()}

    return held


@pytest.mark.parametrize("place", [
    "{split}/{kind}/{item}", "{split}/run_{item}/{kind}",
    "{split}/{item}_{kind}"
])
@pytest.mark.parametrize("lacking", [(), ("moved",)])
def test_split_kinds(tmp_path: Path, place: str, lacking: tuple) -> None:
    """
    1 件に 2 種類以上の配列を使うフォルダを分けて置いても, 同じ側の同じ件の配列だけ
    が組になることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    place: str
        場所の形
    lacking: tuple
        テスト用に置かない種類

    Returns
    ----------
    None
    """
    root = write_splits(tmp_path / "data", place, SIZES, lacking)
    assert detect(root)[0]["loader"] == "array_folder"
    guess = guess_kinds(root)
    assert guess["clear"] and guess["readings"][0]["names"] == [*SIZES]
    data = load_data(root, folders="pair", input="force", target="moved")
    assert len(data.frame) == 17 and "label" not in data.frame
    assert data.frame["target"].isna().sum() == 5 * len(lacking)
    assert "test、train のフォルダの配列をまとめて読みました" in told(data)[
        "merged_splits"
    ]

    # 正解の無い件は書き出さない
    held = exported(data, tmp_path / "out")
    assert len(held["x"]) == 17 - 5 * len(lacking)
    assert held["x"].max() == (12 if lacking else 105)
    for name, value in (("heat", held["heat"]), ("moved", held["y"])):
        np.testing.assert_allclose(value / SIZES[name], held["x"], rtol=1e-5)

    # テスト用のフォルダだけを, 学習と同じ設定で読む
    fresh = load_data(root / "test", folders="pair", input="force",
                      target="moved")
    assert len(fresh.frame) == 5 and fresh.load_item(0)[0, 0, 0] == 101


@pytest.mark.parametrize("place, options", [
    ("{split}/{item}", {}), ("{split}/{kind}/{item}", {}),
    ("{split}/{item}_{kind}",
     {"folders": "pair", "input": "inputs", "target": "targets"}),
    ("{kind}/{split}/{item}", {"folders": "pair"}),
])
@pytest.mark.parametrize("lacking", [(), ("targets",)])
def test_written_as_divided(
    tmp_path: Path, place: str, options: dict, lacking: tuple
) -> None:
    """
    分けたフォルダの名前を列に入れ, その列を選ぶと, フォルダのとおりに書き出せること
    を確認する関数. 名前の列は, 目的変数にもグループにも勧めない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    place: str
        場所の形
    options: dict
        読み込みの設定
    lacking: tuple
        テスト用に置かない種類

    Returns
    ----------
    None
    """
    kinds = {"inputs": 1.0, "targets": 0.01} if "{kind}" in place else {
        "": 1.0
    }
    root = write_splits(tmp_path / "data", place, kinds, lacking)
    data = load_data(root, "array_folder", **options)
    record = {"column": FOLDER_SPLIT, "counts": {"test": 5, "train": 12}}
    assert data.source["folder_split"] == record
    found = profile(data)
    assert FOLDER_SPLIT not in [
        *found["items"]["value_columns"], *found["items"]["groups"]
    ]
    text = told(data)["merged_splits"]
    assert "test が 5 件、train が 12 件" in text
    assert f"列「{FOLDER_SPLIT}」" in text and "「列に書いた分け方」" in text

    # 正解の無い件は書き出さないので, テスト用が無くなる
    [draft] = found["splits"]
    recipe = {"task": "none", **found["items"]["recommended"],
              "item_steps": [], "split": {**draft["split"],
                                          "from_train": {"valid": 0.25}}}
    export_dataset(data, recipe, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    sizes = {name: part["rows"]
             for name, part in dataset.info["splits"].items()}
    empty = bool(lacking) and "{kind}" in place
    assert sizes == {"train": 9, "valid": 3, **({} if empty else {"test": 5})}
    if not empty:
        tested = np.asarray(dataset.arrays("test")[0])
        assert tested.min() == 101 and tested.max() == 105


@pytest.mark.parametrize("names", [("inputs", "targets"), ("x", "y")])
@pytest.mark.parametrize("alone", [False, True])
def test_split_sides(tmp_path: Path, names: tuple, alone: bool) -> None:
    """
    入力と正解のフォルダを分けた置き方を, 何も選ばずに組として読むことと, テスト用に
    正解のフォルダが無ければそのことを伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    names: tuple
        入力と正解のフォルダの名前
    alone: bool
        テスト用に正解を置かないか

    Returns
    ----------
    None
    """
    root = write_splits(tmp_path / "data", "{split}/{kind}/{item}",
                        dict(zip(names, (1.0, 0.01))),
                        names[1:] if alone else ())
    assert guess_kinds(root) is None
    assert detect(root)[0]["score"] == pytest.approx(0.85)
    data = load_data(root)
    assert len(data.frame) == 17 and "label" not in data.frame
    text = told(data).get("missing_targets", "")
    assert ("test のフォルダの 5 件" in text and "残りの 12 件" in text) == (
        alone
    )
    held = exported(data, tmp_path / "out")
    assert len(held["x"]) == (12 if alone else 17)
    np.testing.assert_allclose(held["y"] * 100, held["x"], rtol=1e-5)

    # 正解のある側に足りない件があれば, 分けないときと同じく名前を挙げて止める
    (root / f"train/{names[1]}/003.npy").unlink()
    with pytest.raises(ValueError, match="train/003.npy"):
        load_data(root, "array_folder")


def test_split_spare_folder(tmp_path: Path) -> None:
    """
    分けたフォルダの入力と正解の横に 3 つ目の種類があるときに, 読み方を変えずに伝え
    ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write_splits(tmp_path, "{split}/{kind}/{item}",
                        {"inputs": 1.0, "targets": 0.01, "mask": 2.0})
    data = load_data(root)
    assert len(data.frame) == 17 and "mask" not in data.frame
    assert "フォルダ mask の配列は使っていません" in told(data)[
        "pairable_files"
    ]
    guess = guess_kinds(root)
    assert guess["plain"] == {"names": ["inputs", "targets"], "items": 17}
    assert guess["readings"][0]["items"] == 17


def test_split_classes(tmp_path: Path) -> None:
    """
    クラスごとのフォルダを分けて置くと, 分けたフォルダの名前でなく, その下のフォルダ
    の名前がクラスになることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write_splits(tmp_path, "{split}/{kind}/{item}",
                        {"cube": 1.0, "ball": 1.0})
    data = load_data(root)
    assert data.frame["label"].value_counts().to_dict() == {
        "cube": 17, "ball": 17
    }
    text = told(data)["pairable_files"]
    assert "17 組" in text and "フォルダ「ball」「cube」" in text


def test_shallow_files_first(tmp_path: Path) -> None:
    """
    浅い所に配列のあるフォルダでは, 深い所の配列を読まないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_splits(tmp_path, "{split}/deep/{item}", {"a": 1.0})
    for index in range(3):
        np.save(tmp_path / f"{index}.npy", np.ones((4, 5)))
    data = load_data(tmp_path, "array_folder")
    assert data.frame["path"].tolist() == ["0.npy", "1.npy", "2.npy"]
    assert "merged_splits" not in told(data)
