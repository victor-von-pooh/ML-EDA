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
        "ラベルの表 labels.csv に行が無い画像と、ラベルが空の画像が合わせて "
        "2 枚あり、読んでいません。使うなら、表にその画像の行とラベルを足して"
        "から、選び直してください。"
    )
    assert findings["missing_images"] == (
        "ラベルの表 labels.csv に、画像の見つからない行が 1 行あります "
        "(例: 9999)。列 id の値が画像のファイルの名前と合っているか、画像が"
        "選んだフォルダの中にあるかを確認してください。同じ名前の画像が 2 つ"
        "以上あるときは、選んだフォルダからの場所 (a/0001.png など) を書いて"
        "ください。"
    )

    # 推論の入力 (1 枚のファイル) には表を使わない
    single = load_data(root / "images" / "0005.png", loader="image_folder",
                       **data.source["options"])
    assert "label" not in single.frame.columns


def test_label_table_columns(tmp_path: Path) -> None:
    """
    ファイルの列は画像に最も多く当たる列にし, 場所, 名前, 区切りの違う
    値も当て, 外を指す値は当てないことを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # クラスの決まらない置き方 (img の直下と, その下の b). 当たらない列
    # note, 場所の書き方が混ざった列 file, 外を指す値
    root = tmp_path / "pets"
    write_image(root / "img" / "x.png", 1)
    write_image(root / "img" / "b" / "y.png", 2)
    write_image(root / "img" / "b" / "z.png", 3)
    write_image(tmp_path / "outside.png", 5)
    (root / "train.tsv").write_text(
        "note\tfile\tClass\nfoo\t./img/x.png\tcat\n"
        "bar\timg\\b\\y.png\tdog\nbaz\tz.png\tdog\n"
        "qux\t../outside.png\tcat\n", encoding="utf-8"
    )
    data = load_data(root)
    assert data.frame["label"].tolist() == ["dog", "dog", "cat"]
    assert data.source["label_table"]["file_column"] == "file"
    assert data.source["label_table"]["label_column"] == "Class"
    assert data.source["label_table"]["missing_examples"] == [
        "../outside.png"
    ]

    # 別のフォルダに同じ名前の画像があれば, 名前では当てない
    write_image(root / "img" / "c" / "z.png", 4)
    data = load_data(root)
    assert data.frame["path"].tolist() == ["img/b/y.png", "img/x.png"]
    assert data.source["label_table"]["missing_examples"] == [
        "z.png", "../outside.png"
    ]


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

    # ラベルの表が 2 つ. クラスのフォルダも無いのでラベルは無い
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
        "クラスにします。前処理では、フォルダの分け方をそのまま使うことも、"
        "分け直すこともできます。"
    )]
    data = load_data(root)
    assert data.frame["folder_split"].tolist() == ["train"] * 2 + ["val"] * 2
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
        "読めません。画像のある下のフォルダを選び直してください。"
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


def test_folders_before_table(tmp_path: Path) -> None:
    """
    クラスのフォルダでラベルが決まれば, 直下のラベルの表を使わず, その
    ことを通知することを確認する (今まで読めたラベルを変えない)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # cat と dog のフォルダに, 撮った場所の表 (画像に当たる)
    root = tmp_path / "pets"
    for label in ("cat", "dog"):
        for index in range(3):
            write_image(root / label / f"{label}{index}.png",
                        index * 40 + (label == "dog") * 5)
    (root / "meta.csv").write_text(
        "file,label\ncat0.png,indoor\ncat1.png,outdoor\ndog0.png,indoor\n",
        encoding="utf-8"
    )
    data = load_data(root)
    assert len(data.frame) == 6 and "label_table" not in data.source
    assert data.frame["label"].tolist() == ["cat"] * 3 + ["dog"] * 3
    assert check_place(root)["notes"] == [(
        "表 meta.csv にはラベルの列がありますが、使っていません。ラベルは、"
        "クラスごとのフォルダ (cat、dog) の名前で付けます。表のラベルを"
        "使うなら、画像をクラスごとのフォルダに分けずに置いてから、選び"
        "直してください。"
    )]

    # 画像に当たらない表でも止まらない
    (root / "meta.csv").write_text("id,label\n1,a\n2,b\n",
                                   encoding="utf-8")
    data = load_data(root)
    assert data.frame["label"].tolist() == ["cat"] * 3 + ["dog"] * 3


def test_link_loop(tmp_path: Path) -> None:
    """
    親を指すリンクの輪があっても, 同じ画像を二度読まないことを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # cat/up は選んだフォルダを指す
    root = tmp_path / "pets"
    for label in ("cat", "dog"):
        for index in range(2):
            write_image(root / label / f"{index}.png",
                        index * 50 + (label == "dog") * 7)
    (root / "cat" / "up").symlink_to(root, target_is_directory=True)
    data = load_data(root, follow_links=True)
    assert data.frame["path"].tolist() == [
        "cat/0.png", "cat/1.png", "dog/0.png", "dog/1.png"
    ]


def test_flat_split(tmp_path: Path) -> None:
    """
    train/<クラス> と, クラスに分けていない test が並ぶ置き方で, 通知が
    train を選ぶよう案内することを確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 配られたデータセットでよくある, test にラベルの無い形
    root = tmp_path / "ds"
    for index, label in enumerate(("cat", "dog")):
        write_image(root / "train" / label / "0.png", index * 60)
    write_image(root / "test" / "t0.png", 200)
    assert check_place(root)["notes"] == [(
        "test のフォルダには、クラスごとのフォルダに分けていない画像がある"
        "ので、ラベルを付けられません。train のフォルダを選び直すと、その下"
        "のフォルダの名前をクラスにします。"
    )]
    assert "label" not in load_data(root).frame.columns
    data = load_data(root / "train")
    assert data.frame["label"].tolist() == ["cat", "dog"]


def test_inference_folder(tmp_path: Path) -> None:
    """
    内側の引数 label_table=False で, 直下の表を使わずに全ての画像を読む
    ことを確認する (ディレクトリを渡す推論)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 画像に当たらない提出の見本
    root = tmp_path / "new"
    write_tabled(root, "id,label\n1,0\n2,0\n")
    with pytest.raises(ValueError):
        load_data(root, loader="image_folder")
    data = load_data(root, loader="image_folder", label_table=False)
    assert len(data.frame) == 6 and "label" not in data.frame.columns


def test_flat_splits_notes(tmp_path: Path) -> None:
    """
    クラスのある分割が 2 つのときと, クラスにできるフォルダが無いときの
    通知の文を確認する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # train と val にクラス, test は平ら
    root = tmp_path / "ds"
    for index, split in enumerate(("train", "val")):
        for offset, label in enumerate(("cat", "dog")):
            write_image(root / split / label / "0.png", index * 60 + offset)
    write_image(root / "test" / "t0.png", 200)
    assert check_place(root)["notes"] == [(
        "test のフォルダには、クラスごとのフォルダに分けていない画像がある"
        "ので、ラベルを付けられません。train、val のどれか 1 つのフォルダを"
        "選び直すと、その下のフォルダの名前をクラスにします。ほかのフォルダの"
        "画像は読みません。"
    )]

    # どの分割も平ら
    flat = tmp_path / "flat"
    write_image(flat / "train" / "a.png", 1)
    write_image(flat / "test" / "b.png", 2)
    assert check_place(flat)["notes"] == [(
        "test、train のフォルダの画像をまとめて読みます。クラスにできる"
        "フォルダが無いので、ラベルは付きません。"
    )]
