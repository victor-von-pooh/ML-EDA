import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    detect, export_dataset, load_data, load_dataset, prepare, preview_items,
    profile
)
from ml_eda.recipe import apply_normalize_text

PIL = pytest.importorskip("PIL.Image")


def write_images(root: Path) -> None:
    """
    2 クラスの画像を, 大きさを混ぜて保存する関数

    Parameters
    ----------
    root: Path
        保存先のディレクトリ (<クラス>/<画像> の形)

    Returns
    ----------
    None
    """
    # 明るい画像 (cat) と暗い画像 (dog), 1 枚だけ大きさが違う
    rng = np.random.default_rng(0)
    for label, base in (("cat", 200), ("dog", 50)):
        (root / label).mkdir(parents=True)
        for index in range(6):
            size = (12, 10) if index == 0 and label == "cat" else (8, 8)
            pixels = np.clip(
                base + rng.normal(0, 10, (*size[::-1], 3)), 0, 255
            ).astype(np.uint8)
            PIL.fromarray(pixels).save(root / label / f"{index}.png")


def test_images(tmp_path: Path) -> None:
    """
    画像のディレクトリを読み, 分析し, 大きさをそろえて書き出せることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # クラスのフォルダからラベル付きで読む
    write_images(tmp_path / "pets")
    assert detect(tmp_path / "pets")[0]["loader"] == "image_folder"
    data = load_data(tmp_path / "pets")
    assert data.kind == "image" and len(data.frame) == 12
    assert set(data.frame["label"]) == {"cat", "dog"}
    assert data.load_item(0).shape == (10, 12, 3)

    # 大きさのばらつきの気付き
    result = profile(data, target="label")
    json.dumps(result)
    codes = {item["code"] for item in result["findings"]}
    assert "mixed_sizes" in codes and "id_like" not in codes
    assert result["items"]["sizes"][0] == {
        "width": 8, "height": 8, "count": 11
    }

    # 大きさをそろえず書き出すと理由付きのエラー
    recipe = {
        "target": "label", "task": "classification",
        "split": {"method": "stratified", "valid": 0.34},
    }
    with pytest.raises(ValueError, match="画像のリサイズ"):
        export_dataset(data, recipe, tmp_path / "bad")

    # そろえて正規化すると (件数, 3, 8, 8) の配列になる
    recipe["item_steps"] = [
        {"op": "resize", "width": 8, "height": 8}, {"op": "normalize"}
    ]
    info = export_dataset(data, recipe, tmp_path / "ds")
    assert info["splits"]["train"]["shape"] == [8, 3, 8, 8]
    dataset = load_dataset(tmp_path / "ds")
    x, y = dataset.arrays("valid")
    assert x.shape == (4, 3, 8, 8) and set(y) == {0, 1}
    assert dataset.transform_item(data.load_item(0)).shape == (3, 8, 8)


def test_text(tmp_path: Path) -> None:
    """
    1 行 1 文のファイルとクラスのフォルダの文を読み, 語彙で番号の並びに
    できることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 行 1 文
    (tmp_path / "lines.txt").write_text(
        "the cat sat\nthe dog ran fast\n\nbirds fly\n", encoding="utf-8"
    )
    data = load_data(tmp_path / "lines.txt")
    assert data.kind == "text" and len(data.frame) == 3

    # クラスのフォルダ
    for label, words in (("pos", "good great"), ("neg", "bad awful")):
        (tmp_path / "reviews" / label).mkdir(parents=True)
        for index in range(5):
            (tmp_path / "reviews" / label / f"{index}.txt").write_text(
                f"this is {words} {index}", encoding="utf-8"
            )
    data = load_data(tmp_path / "reviews")
    assert data.kind == "text" and set(data.frame["label"]) == {"neg", "pos"}
    assert profile(data, target="label")["columns"]["text"]["type"] in (
        "text", "categorical", "id"
    )

    # 学習用で語彙を作り, 長さ 6 の番号の並びにする
    recipe = {
        "target": "label", "task": "classification",
        "item_steps": [{"op": "vocabulary", "length": 6}],
        "split": {"method": "stratified", "valid": 0.2},
    }
    export_dataset(data, recipe, tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    x, _ = dataset.arrays("train")
    assert x.shape == (8, 6) and x.dtype == np.int64
    assert dataset.transform_item("totally unknown words").tolist()[:3] == [
        1, 1, 1
    ]


def write_ply(path: Path, points: np.ndarray, binary: bool) -> None:
    """
    色付きの点群を PLY で保存する関数

    Parameters
    ----------
    path: Path
        保存先
    points: np.ndarray
        (N, 3) の座標
    binary: bool
        バイナリで書くか (False なら ASCII)

    Returns
    ----------
    None
    """
    # 座標と色の頂点
    form = "binary_little_endian" if binary else "ascii"
    header = (
        f"ply\nformat {form} 1.0\nelement vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    colors = np.full((len(points), 3), 128, dtype=np.uint8)
    if binary:
        dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                          ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        table = np.zeros(len(points), dtype=dtype)
        for k, axis in enumerate("xyz"):
            table[axis] = points[:, k]
        for k, name in enumerate(("red", "green", "blue")):
            table[name] = colors[:, k]
        path.write_bytes(header.encode() + table.tobytes())
    else:
        rows = "\n".join(
            " ".join(map(str, [*p, *c])) for p, c in zip(points, colors)
        )
        path.write_text(header + rows + "\n", encoding="ascii")


def test_pointclouds(tmp_path: Path) -> None:
    """
    PLY (ASCII とバイナリ), PCD, xyz, npy の点群を読み, 点の数をそろえて
    書き出せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 球 (sphere) と立方体 (cube) の点群をクラスのフォルダに
    rng = np.random.default_rng(0)
    for label in ("sphere", "cube"):
        (tmp_path / "shapes" / label).mkdir(parents=True)
        for index in range(4):
            count = 200 + 50 * index
            points = rng.normal(0, 1, (count, 3)) if label == "sphere" else (
                rng.uniform(-1, 1, (count, 3))
            )
            write_ply(
                tmp_path / "shapes" / label / f"{index}.ply",
                points.astype(np.float32), binary=index % 2 == 1
            )
    data = load_data(tmp_path / "shapes")
    assert data.kind == "pointcloud" and len(data.frame) == 8
    cloud = data.load_item(1)
    assert cloud["points"].shape == (250, 3) and cloud["colors"] is not None
    result = profile(data, target="label")
    codes = {item["code"] for item in result["findings"]}
    assert "mixed_points" in codes and "high_correlation" not in codes

    # 1 つのファイルの形式 (PCD, xyz, npy)
    (tmp_path / "a.pcd").write_text(
        "VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        "WIDTH 3\nHEIGHT 1\nPOINTS 3\nDATA ascii\n0 0 0\n1 0 0\n0 1 0\n",
        encoding="ascii"
    )
    (tmp_path / "a.xyz").write_text("0 0 0\n1 1 1\n2 2 2\n", encoding="ascii")
    (tmp_path / "gap").mkdir()
    (tmp_path / "gap" / "a.xyz").write_text(
        "0 0 0\nnan 1 1\n2 2 2\n", encoding="ascii"
    )
    gap = profile(load_data(tmp_path / "gap"))
    assert "invalid_points" in {item["code"] for item in gap["findings"]}
    np.save(tmp_path / "lidar_points.npy", rng.normal(0, 1, (100, 4)))
    for name in ("a.pcd", "a.xyz", "lidar_points.npy"):
        assert load_data(tmp_path / name).kind == "pointcloud", name

    # 点の数を 128 にそろえ, 大きさを正規化して書き出す
    recipe = {
        "target": "label", "task": "classification",
        "item_steps": [
            {"op": "sample_points", "points": 128},
            {"op": "normalize_cloud"},
        ],
        "split": {"method": "stratified", "valid": 0.25},
    }
    export_dataset(data, recipe, tmp_path / "ds")
    x, y = load_dataset(tmp_path / "ds").arrays("train")
    assert x.shape == (6, 128, 3) and len(y) == 6
    assert np.abs(np.linalg.norm(x, axis=2).max() - 1) < 1e-5


def test_review_fixes(tmp_path: Path) -> None:
    """
    16 ビットの画像, 無作為な当てはめの見本, 灰色だけの形, 灰色とカラーの
    混在, 隠しの名前のディレクトリ, 点群と文の読み方を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    from ml_eda.itemprep import FIT_SAMPLE, tokenize
    from ml_eda.media import parse_pcd, parse_xyz, read_image

    # 16 ビットの画像は値の範囲を保って 0 から 255 に縮める
    wide = (np.arange(64, dtype=np.uint16).reshape(8, 8) * 1000)
    PIL.fromarray(wide).save(tmp_path / "w16.png")
    image = read_image(tmp_path / "w16.png")
    assert image.ndim == 2 and len(np.unique(image)) > 30

    # 隠しの名前のディレクトリでも読む. 明るさの違う 2 クラスを多く置き,
    # 正規化の平均は学習用の両方のクラスから求める
    root = tmp_path / ".pets"
    for label, value in (("a", 230), ("b", 20)):
        (root / label).mkdir(parents=True)
        for index in range(FIT_SAMPLE // 2 + 50):
            pixels = np.full((4, 4, 3), value, dtype=np.uint8)
            PIL.fromarray(pixels).save(root / label / f"{index}.png")
    data = load_data(root)
    recipe = {
        "target": "label", "task": "classification",
        "item_steps": [{"op": "normalize"}],
        "split": {"method": "stratified", "valid": 0.2},
    }
    from ml_eda import prepare

    mean = prepare(data, recipe).recipe["item_steps"][0]["state"]["mean"][0]
    assert 0.3 < mean < 0.7

    # 灰色だけでも (件数, 1, 高さ, 幅) で 0 から 1
    recipe["item_steps"] = [{"op": "grayscale"}]
    array = prepare(data, recipe).arrays["train"]
    assert array.shape[1:] == (1, 4, 4) and array.max() <= 1.0

    # 灰色とカラーの混在は rgb でそろう
    PIL.fromarray(np.zeros((4, 4), dtype=np.uint8)).save(
        root / "a" / "gray.png"
    )
    data = load_data(root)
    recipe["item_steps"] = [{"op": "normalize"}]
    with pytest.raises(ValueError):
        prepare(data, recipe)
    recipe["item_steps"] = [{"op": "rgb"}, {"op": "normalize"}]
    assert prepare(data, recipe).arrays["train"].shape[1] == 3

    # PCD の整数の rgb と, .pts の強度の後の色
    (tmp_path / "u.pcd").write_text(
        "FIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\n"
        f"DATA ascii\n0 0 0 {255 << 16 | 128 << 8 | 7}\n",
        encoding="ascii"
    )
    assert parse_pcd(tmp_path / "u.pcd")["colors"].tolist() == [[255, 128, 7]]
    (tmp_path / "a.pts").write_text("1\n0 0 0 0.5 10 20 30\n", "ascii")
    assert parse_xyz(tmp_path / "a.pts")["colors"].tolist() == [[10, 20, 30]]

    # 大文字と記号付きの文字の語は切らない. 日本語は 1 文字ずつ
    assert tokenize("Hello café", {"lowercase": False}) == ["Hello", "café"]
    assert tokenize("猫が好き", {}) == ["猫", "が", "好", "き"]


def test_item_checks(tmp_path: Path) -> None:
    """
    中身を読まずに, 中身の手順のエラーと書き出しで失敗しそうなことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    from ml_eda import prepare

    # 大きさの混ざる画像と, 読めない 1 枚
    write_images(tmp_path / "pets")
    (tmp_path / "pets" / "cat" / "bad.png").write_bytes(b"not an image")
    data = load_data(tmp_path / "pets")
    recipe = {
        "target": "label", "task": "classification",
        "split": {"method": "stratified", "valid": 0.25},
    }

    # 誤った手順は中身を読まずにエラー
    for steps, message in (
        ("resize", "リスト"),
        ([{"op": "sample_points", "points": 8}], "使えない"),
        ([{"op": "resize", "width": 8}], "「高さ」を決めて"),
    ):
        with pytest.raises(ValueError, match=message):
            prepare(data, {**recipe, "item_steps": steps}, read_items=False)

    # 読めない件と大きさのばらつきの注意. 配列は作らない
    prepared = prepare(
        data, {**recipe, "item_steps": [{"op": "normalize"}]},
        read_items=False
    )
    assert prepared.arrays == {}
    assert len(prepared.notes) == 2
    assert "1 件" in prepared.notes[0] and "画像のリサイズ" in prepared.notes[1]

    # 読めない件を除き, 大きさをそろえれば注意は無い
    recipe["steps"] = [
        {"op": "filter_rows", "column": "width", "compare": "notna"}
    ]
    recipe["item_steps"] = [{"op": "resize", "width": 8, "height": 8}]
    assert prepare(data, recipe, read_items=False).notes == []

    # タスクを決めていなければ注意
    recipe["task"] = "none"
    assert "タスク" in prepare(data, recipe, read_items=False).notes[0]


def test_preview_items(tmp_path: Path) -> None:
    """
    中身の手順を少ない見本で当てはめて, 数件の前と後を返すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 画像は前が元の配列, 後が (チャンネル, 高さ, 幅)
    write_images(tmp_path / "pets")
    data = load_data(tmp_path / "pets")
    recipe = {
        "target": "label", "task": "classification",
        "item_steps": [
            {"op": "resize", "width": 6, "height": 6}, {"op": "normalize"}
        ],
        "split": {"method": "stratified", "valid": 0.25},
    }
    result = preview_items(data, recipe, count=3, fit_limit=4)
    assert len(result["items"]) == 3 and result["fit_rows"] == 4
    item = result["items"][0]
    assert item["after"].shape == (3, 6, 6) and item["label"] in ("cat", "dog")
    assert "state" in result["steps"][1]

    # 目的の列を落とす手順はエラー. 表は中身を持たないのでエラー
    dropped = {
        **recipe, "split": {"method": "random", "valid": 0.25},
        "steps": [{"op": "drop_columns", "columns": ["label"]}],
    }
    with pytest.raises(ValueError, match="消えました"):
        preview_items(data, dropped)
    pd.DataFrame({"a": [1, 2]}).to_csv(tmp_path / "t.csv", index=False)
    with pytest.raises(ValueError, match="中身"):
        preview_items(load_data(tmp_path / "t.csv"), {"steps": []})


def test_only_text_column(tmp_path: Path) -> None:
    """
    文の列 1 つだけの表 (推論する文だけを並べた表) を, 文の中の空白や
    記号で列を分けずに読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 語の数がそろわない英語の文, 引用符で囲んだカンマとセミコロンの文,
    # 空白の無い文. BOM の付いたファイルと, 引用符で囲んだ列の名前も
    for number, texts in enumerate([
        ["good morning", "see you", "thank you very much", "yes"],
        ["Hello, world", "one; two; three", "yes", "a | b"],
        ["おはよう", "ありがとう、またね"],
    ]):
        for encoding, quoting in [("utf-8", 0), ("utf-8-sig", 1)]:
            path = tmp_path / f"{number}-{quoting}.csv"
            pd.DataFrame({"source": texts}).to_csv(
                path, index=False, encoding=encoding, quoting=quoting
            )
            data = load_data(path, text_column="source")
            assert data.kind == "text"
            assert [data.load_item(i) for i in range(len(texts))] == texts

    # 名前の前後に空白がある列も, その名前で読む. 行の終わりにタブがある
    # 表は値の無い列を持つので, 文の列だけの表とみなさずに読む
    texts = ["good morning", "thank you very much"]
    for name, title, end in [(" source ", " source ", ""),
                             ("source", "source", "\t")]:
        padded = tmp_path / "padded.csv"
        padded.write_text("".join(f"{line}{end}\n"
                                  for line in [title, *texts]),
                          encoding="utf-8")
        data = load_data(padded, text_column=name)
        assert data.frame[name].tolist() == texts

    # 区切り文字を設定すれば, それで読む (列の名前が文の列だけの表でも)
    tabbed = tmp_path / "tabbed.csv"
    tabbed.write_text("source\nHello, world\nyes\n", encoding="utf-8")
    data = load_data(tabbed, text_column="source", sep="\t")
    assert data.frame["source"].tolist() == ["Hello, world", "yes"]

    # 引用符の無いカンマで列が増える表は, 列の数の違いを伝えて止める
    with pytest.raises(ValueError, match="は 1 列ですが、データの行は 2 列"):
        load_data(tabbed, text_column="source")


def test_text_column(tmp_path: Path) -> None:
    """
    表の文の列を文のデータとして読み, 重複, 空の文, 表記のゆれの気付きと
    手順を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 日時の列があっても, 文の列を指定すれば文のデータ (他の列も残す)
    frame = pd.DataFrame({
        "posted": pd.date_range("2025-01-01", periods=8, freq="h"),
        "product": ["ﾘｭｯｸ", "リュック", "ケトル", "ケトル "] * 2,
        "review": ["とても良い", "良くない", "", "最高", "とても良い",
                   None, "壊れた", "普通"],
        "label": ["良い", "悪い", "悪い", "良い"] * 2,
    })
    frame.loc[3, "label"] = "良い "
    path = tmp_path / "reviews.csv"
    frame.to_csv(path, index=False, encoding="cp932")
    data = load_data(path, text_column="review")
    assert data.kind == "text" and data.load_item(5) == ""
    assert {"posted", "product", "length", "words"} <= set(data.frame)

    # 重複と空の文, 表記のゆれの気付き
    codes = {
        item["code"]: item for item in profile(data, "label")["findings"]
    }
    assert {"duplicate_items", "empty_items", "mixed_forms"} <= set(codes)
    assert codes["mixed_forms"]["columns"] == ["label"]

    # 表として読めば, 他の列の表記のゆれも気付きになる
    table = profile(load_data(path, kind="table"))
    forms = [i for i in table["findings"] if i["code"] == "mixed_forms"]
    assert any("ﾘｭｯｸ" in item["message"] for item in forms)

    # 文の列で重複を落とし, 表記をそろえて書き出す
    recipe = {
        "target": "label", "task": "classification",
        "steps": [
            {"op": "drop_duplicates", "columns": ["review"]},
            {"op": "normalize_text", "columns": ["product", "label"]},
        ],
        "item_steps": [{"op": "vocabulary", "unit": "char", "length": 6}],
        "split": {"method": "none"},
    }
    prepared = prepare(data, recipe)
    train = prepared.frames["train"]
    # 空の文 2 つも同じ文として 1 つになる
    assert len(train) == 6 and set(train["product"]) == {"リュック", "ケトル"}
    assert prepared.classes == ["悪い", "良い"]
    assert prepared.arrays["train"].shape == (6, 6)


def test_text_normalize(tmp_path: Path) -> None:
    """
    文の表記のゆれを中身の手順でそろえ, 表の手順で文の列を変えるとエラーに
    なることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 全角と大文字だけが違う文は, 中身の手順で同じ番号の並びになる
    frame = pd.DataFrame({
        "review": ["ＧＯＯＤ movie", "good movie", "bad"] * 2,
        "label": ["Pos", "pos", "neg"] * 2,
    })
    path = tmp_path / "r.csv"
    frame.to_csv(path, index=False)
    data = load_data(path, text_column="review")
    recipe = {
        "target": "label", "task": "classification",
        "item_steps": [
            {"op": "normalize_text", "lowercase": True},
            {"op": "vocabulary", "length": 3},
        ],
        "split": {"method": "none"},
    }
    arrays = prepare(data, recipe).arrays["train"]
    assert arrays[0].tolist() == arrays[1].tolist()

    # 目的の列の大文字と小文字のゆれは lowercase を勧める
    forms = [
        item for item in profile(data, "label")["findings"]
        if item["code"] == "mixed_forms"
    ]
    assert "lowercase: true" in forms[0]["message"]

    # 表の手順で文の列を変えるのはエラー, 数値の列の表記はそろえない
    recipe["steps"] = [{"op": "normalize_text", "columns": ["review"]}]
    with pytest.raises(ValueError, match="1 件ごとの前処理"):
        prepare(data, recipe)
    numbers = pd.DataFrame({"a": [1.0, 2.0]})
    with pytest.raises(ValueError, match="文字の列"):
        apply_normalize_text(numbers, {"columns": ["a"]}, {})


def test_image_duplicates(tmp_path: Path) -> None:
    """
    同じ画像 (ファイルの中身が同じ) をデータの中と分割をまたぐ重なりの
    気付きにし, drop_duplicates で落とせることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 12 枚と, cat の 1 枚のコピー 6 枚
    write_images(tmp_path / "pets")
    copied = (tmp_path / "pets" / "cat" / "1.png").read_bytes()
    for index in range(6):
        (tmp_path / "pets" / "cat" / f"copy{index}.png").write_bytes(copied)
    data = load_data(tmp_path / "pets")
    assert data.frame["digest"].str.len().eq(64).all()
    assert data.frame["digest"].nunique() == 12

    # データの中の同じ画像
    result = profile(data, target="label")
    found = {item["code"]: item for item in result["findings"]}
    assert found["duplicate_items"]["columns"] == ["digest"]
    assert result["items"]["duplicates"] == 6

    # 分割をまたぐ同じ画像 (中身を読まずに確かめる)
    recipe = {
        "target": "label", "task": "classification",
        "steps": [],
        "split": {"method": "random", "valid": 0.5, "seed": 0},
        "item_steps": [{"op": "normalize"}],
    }
    prepared = prepare(data, recipe, read_items=False)
    codes = [item["code"] for item in prepared.findings]
    assert codes == ["item_overlap"]
    assert prepared.findings[0]["message"] in prepared.notes

    # 分割の前に同じ画像を落とした場合
    recipe["steps"] = [{"op": "drop_duplicates", "columns": ["digest"]}]
    prepared = prepare(data, recipe, read_items=False)
    assert prepared.findings == []
    assert sum(len(frame) for frame in prepared.frames.values()) == 12

    # 中身の hash を省ける (大きなフォルダ)
    quick = load_data(tmp_path / "pets", digest=False)
    assert "digest" not in quick.frame.columns
    quick = load_data(tmp_path / "pets", digest="false")
    assert "digest" not in quick.frame.columns


def test_text_unlabeled(tmp_path: Path) -> None:
    """
    正解の無い文を unlabeled の分割に残し, 語彙は正解の付いた学習用の文
    だけで作ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習用に無い文字だけの, 正解の無い文
    frame = pd.DataFrame({
        "review": ["良い", "悪い", "良い良い", "悪い悪い", "ゾゾ", "ヌヌ"],
        "label": ["good", "bad", "good", "bad", None, None],
    })
    path = tmp_path / "reviews.csv"
    frame.to_csv(path, index=False)
    data = load_data(path, text_column="review")
    recipe = {
        "target": "label", "task": "classification",
        "item_steps": [{"op": "vocabulary", "unit": "char", "length": 4}],
        "split": {"method": "none", "unlabeled": "keep"},
    }

    # 中身を読まない場合の分割の件数
    preview = prepare(data, recipe, read_items=False)
    assert {name: len(f) for name, f in preview.frames.items()} == {
        "train": 4, "unlabeled": 2
    }

    # 語彙に無い文字の 1 と埋め草の 0
    info = export_dataset(data, recipe, tmp_path / "ds")
    assert info["splits"]["unlabeled"]["shape"] == [2, 4]
    dataset = load_dataset(tmp_path / "ds")
    x, y = dataset.arrays("unlabeled")
    assert y is None and x.tolist() == [[1, 1, 0, 0]] * 2
    _, y = dataset.arrays("train")
    assert sorted(y.tolist()) == [0, 0, 1, 1]


def test_sparse_classes(tmp_path: Path) -> None:
    """
    読めた写真が 2 枚未満の種類を, 種類の名前と枚数付きの気付き
    sparse_classes にし, 全ての種類が 2 枚以上なら出さないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 12 枚のクラスごとのフォルダ (どの種類も 2 枚以上) は気付き無し
    write_images(tmp_path / "pets")
    result = profile(load_data(tmp_path / "pets"))
    assert result["items"]["sparse_classes"] == []
    assert "sparse_classes" not in {
        item["code"] for item in result["findings"]
    }

    # 1 枚だけの種類と, 読めない写真だけの種類 (読めた写真は 0 枚)
    copied = (tmp_path / "pets" / "cat" / "1.png").read_bytes()
    (tmp_path / "pets" / "fox").mkdir()
    (tmp_path / "pets" / "fox" / "1.png").write_bytes(copied)
    (tmp_path / "pets" / "owl").mkdir()
    (tmp_path / "pets" / "owl" / "1.png").write_bytes(b"not an image")
    result = profile(load_data(tmp_path / "pets"))
    assert result["items"]["sparse_classes"] == [
        {"label": "fox", "count": 1}
    ]
    found = {item["code"]: item for item in result["findings"]}
    assert found["sparse_classes"]["columns"] == ["label"]
    assert "fox (1 枚)" in found["sparse_classes"]["message"]
