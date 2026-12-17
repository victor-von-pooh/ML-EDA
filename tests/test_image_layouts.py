"""
画像の置き方 (直下のラベルの表と, 深いフォルダ) の読み込みのテスト
"""
from pathlib import Path

import numpy as np
import pytest

from ml_eda import (
    check_place, export_dataset, load_data, load_dataset, profile
)
from ml_eda.media import folder_classes

PIL = pytest.importorskip("PIL.Image")


def write_image(path: Path, value: int = 0) -> None:
    """
    8x8 の画像を 1 枚保存する関数

    Parameters
    ----------
    path: Path
        保存先 (フォルダが無ければ作る)
    value: int = 0
        画素の値 (中身を画像ごとに変えるため)

    Returns
    ----------
    None
    """
    # 同じ中身の気付きが出ないように, 値を変える
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.full((8, 8, 3), value % 256, dtype=np.uint8)
    PIL.fromarray(pixels).save(path)


def write_tabled(root: Path, table: str) -> None:
    """
    images/ に 6 枚の画像を置き, 直下にラベルの表を置く関数

    Parameters
    ----------
    root: Path
        選ぶフォルダ
    table: str
        labels.csv の中身

    Returns
    ----------
    None
    """
    # 0000.png から 0005.png
    for index in range(6):
        write_image(root / "images" / f"{index:04d}.png", index * 20)
    (root / "labels.csv").write_text(table, encoding="utf-8")


def test_label_table(tmp_path: Path) -> None:
    """
    直下のラベルの表で, 拡張子の無い名前からもラベルを付け, 表に無い
    画像と画像の無い行を気付きに出すことを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 0004 は空のラベル, 0005 は表に無い, 9999 は画像が無い, 0000 は 2 行
    root = tmp_path / "pets"
    write_tabled(root, "id,label\n0000,cat\n0001,dog\n0002,cat\n0003,dog\n"
                       "0004,\n9999,cat\n0000,dog\n")
    result = check_place(root)
    assert result["readable"] is True
    assert result["notes"] == [(
        "画像のラベルは、表 labels.csv の列 label から付けます。表に無い"
        "画像と、ラベルが空の画像は読みません。"
    )]
    data = load_data(root)
    assert data.frame["path"].tolist() == [
        f"images/{index:04d}.png" for index in range(4)
    ]
    assert data.frame["label"].tolist() == ["cat", "dog", "cat", "dog"]
    assert data.roles["label"] == "label"
    assert data.source["label_table"] == {
        "table": "labels.csv", "file_column": "id", "label_column": "label",
        "unlisted": 2, "missing": 1, "missing_examples": ["9999"],
    }
    findings = {item["code"]: item["message"]
                for item in profile(data, target="label")["findings"]}
    assert findings["unlisted_images"] == (
        "ラベルの表 labels.csv に無いか、ラベルが空の画像が 2 枚あり、読んで"
        "いません。使うなら、表にその画像の行とラベルを足してから、選び直して"
        "ください。"
    )
    assert findings["missing_images"] == (
        "ラベルの表 labels.csv に、画像の見つからない行が 1 行あります "
        "(例: 9999)。列 id のファイルの名前と、画像が選んだフォルダの中に"
        "あるかを確認してください。"
    )

    # 推論の入力 (1 枚のファイル) には表を使わない
    single = load_data(root / "images" / "0005.png", loader="image_folder",
                       **data.source["options"])
    assert "label" not in single.frame.columns


def test_label_table_columns(tmp_path: Path) -> None:
    """
    ファイルの列は画像に最も多く当たる列にし, 場所, 名前, 区切りの違う
    値も当て, ラベルの表をクラスのフォルダより先に使うことを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 当たらない列 note, 場所の書き方が混ざった列 file, 名前の大小は問う
    root = tmp_path / "pets"
    write_image(root / "a" / "x.png", 1)
    write_image(root / "b" / "y.png", 2)
    write_image(root / "b" / "z.png", 3)
    (root / "train.tsv").write_text(
        "note\tfile\tClass\nfoo\t./a/x.png\tcat\nbar\tb\\y.png\tdog\n"
        "baz\tz.png\tdog\n", encoding="utf-8"
    )
    data = load_data(root)
    assert data.frame["label"].tolist() == ["cat", "dog", "dog"]
    assert data.source["label_table"]["file_column"] == "file"
    assert data.source["label_table"]["label_column"] == "Class"

    # 別のフォルダに同じ名前の画像があれば, 名前では当てない
    write_image(root / "a" / "z.png", 4)
    data = load_data(root)
    assert data.frame["path"].tolist() == ["a/x.png", "b/y.png"]
    assert data.source["label_table"]["missing_examples"] == ["z.png"]


def test_label_table_errors(tmp_path: Path) -> None:
    """
    画像に当たる列が無い表と, ラベルが全て空の表はエラーで止め, ラベルの
    表が 2 つあればクラスのフォルダで読むことを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # どの列も当たらない
    root = tmp_path / "pets"
    write_tabled(root, "name,label\ncat_1.png,cat\n")
    with pytest.raises(ValueError, match="どの列も、画像のファイルの名前と"):
        load_data(root)

    # ラベルが全て空
    (root / "labels.csv").write_text("file,label\n0000.png,\n",
                                     encoding="utf-8")
    with pytest.raises(ValueError, match="列 label が、画像に当たる行で"):
        load_data(root)

    # ラベルの表が 2 つ. クラスのフォルダが無いのでラベルは無い
    (root / "labels.csv").write_text("file,label\n0000.png,cat\n",
                                     encoding="utf-8")
    (root / "more.csv").write_text("file,class\n0001.png,dog\n",
                                   encoding="utf-8")
    data = load_data(root)
    assert len(data.frame) == 6 and "label" not in data.frame.columns
    assert check_place(root)["notes"] == [(
        "表のファイル 2 個 (labels.csv、more.csv) は使っていません。ラベルの"
        "表は、選んだフォルダの直下に 1 つだけ置いてから、選び直して"
        "ください。"
    )]

    # 書き出したデータセットのフォルダでは表を使わない
    (root / "more.csv").unlink()
    (root / "dataset.yaml").write_text("format_version: 1\n",
                                       encoding="utf-8")
    data = load_data(root, loader="image_folder")
    assert "label" not in data.frame.columns


@pytest.mark.parametrize("places, classes", [
    (["cat/x.png", "dog/y.png"], ["cat", "dog"]),
    (["images/cat/x.png", "images/dog/y.png"], ["cat", "dog"]),
    (["train/cat/x.png", "val/dog/y.png"], ["cat", "dog"]),
    (["cat/2024-01/x.png", "dog/2024-02/y.png"], ["cat", "dog"]),
    (["x.png", "cat/y.png"], None),
    (["train/x.png", "test/y.png"], None),
])
def test_folder_classes(
    tmp_path: Path, places: list[str], classes: list[str]
) -> None:
    """
    クラスの段は, 共通の上のフォルダと分割の段を除いた最初の段に
    なることを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    places: list[str]
        画像の場所
    classes: list[str]
        ファイルごとのクラス (付かなければ None)

    Returns
    ----------
    None
    """
    # 画像の読み込みと同じ分割の飛ばし方
    files = [tmp_path / place for place in places]
    labels, _ = folder_classes(tmp_path, files, splits=True)
    assert labels == classes


def test_deep_folders(tmp_path: Path) -> None:
    """
    2 つ以上下のフォルダの画像を読み, 分割のフォルダをまとめて読むことを
    通知し, 6 段より深い画像だけなら止めることを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # ds/<分割>/<クラス>/<日>/<画像>
    root = tmp_path / "photos"
    for index, (split, label) in enumerate(
        [("train", "cat"), ("train", "dog"), ("val", "cat"), ("val", "dog")]
    ):
        write_image(root / "ds" / split / label / "day1" / f"{index}.png",
                    index * 30)
    result = check_place(root)
    assert result["readable"] is True and result["loader"] == "image_folder"
    assert result["notes"] == [(
        "train、val のフォルダの画像をまとめて読み、その下のフォルダの名前を"
        "クラスにします。学習用と検証用には、前処理で分け直します。"
    )]
    data = load_data(root)
    assert data.frame["label"].tolist() == ["cat", "dog", "cat", "dog"]
    assert data.frame["path"].iloc[0] == "ds/train/cat/day1/0.png"
    assert data.load_item(0).shape == (8, 8, 3)

    # 7 段目の画像だけ
    deep = tmp_path / "deep"
    write_image(deep / "a" / "b" / "c" / "d" / "e" / "f" / "x.png")
    result = check_place(deep)
    assert result["readable"] is False
    assert result["reason"] == (
        "deep の画像は、選んだフォルダから 6 段より深いフォルダにあるので"
        "読めません。画像に近い下のフォルダを選び直してください。"
    )


def test_tabled_export(tmp_path: Path) -> None:
    """
    ラベルの表を置いた画像のフォルダを, そのまま学習用に書き出せることを
    確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 クラス 3 枚ずつ
    root = tmp_path / "pets"
    write_tabled(root, "file,label\n" + "".join(
        f"images/{index:04d}.png,{'cat' if index % 2 else 'dog'}\n"
        for index in range(6)
    ))
    data = load_data(root)
    recipe = {
        "target": "label", "task": "classification",
        "split": {"method": "stratified", "valid": 0.34},
        "item_steps": [{"op": "normalize"}],
    }
    info = export_dataset(data, recipe, tmp_path / "ds")
    assert info["source"]["label_table"]["table"] == "labels.csv"
    x, y = load_dataset(tmp_path / "ds").arrays("train")
    assert x.shape[1:] == (3, 8, 8) and set(y) == {0, 1}
