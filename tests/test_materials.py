from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ml_eda import (
    LEARNED_FILE, Dataset, export_dataset, load_data, load_dataset,
    model_inputs, prepare, read_image
)
from ml_eda.itemprep import apply_steps

Image = pytest.importorskip("PIL.Image")

# 件数と, 画像の手順
COUNT = 40
IMAGE = [{"op": "resize", "width": 8, "height": 8}, {"op": "normalize"}]


def write_goods(root: Path) -> Path:
    """
    商品の写真と, 説明文と値段と売れたかの表を持つフォルダを作る関数

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    folder: Path
        画像と metadata.csv のフォルダ
    """
    folder = root / "goods"
    folder.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for index in range(COUNT):
        name = f"item_{index:02d}.png"
        pixels = rng.integers(0, 255, size=(10, 12, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(folder / name)
        rows.append({"file_name": name, "sold": ["no", "yes"][index % 2],
                     "description": f"word{index} item on the shelf",
                     "price": float(rng.uniform(100, 1000))})
    pd.DataFrame(rows).to_csv(folder / "metadata.csv", index=False)

    return folder


def goods_recipe(**changes: object) -> dict:
    """
    画像に表の列と文を足すレシピを作る関数

    Parameters
    ----------
    **changes: object
        書き換える項目

    Returns
    ----------
    recipe: dict
        レシピ
    """
    recipe = {
        "target": "sold", "task": "classification", "item_steps": IMAGE,
        "steps": [{"op": "cast", "columns": ["price"], "to": "float"},
                  {"op": "standardize", "columns": ["price"]}],
        "split": {"method": "stratified", "valid": 0.2, "test": 0.2,
                  "seed": 0},
        "materials": [
            {"name": "columns", "kind": "table", "columns": ["price"]},
            {"name": "text", "kind": "text", "column": "description",
             "item_steps": [{"op": "vocabulary", "length": 6}]},
        ],
    } | changes

    return recipe


def test_materials_exported(tmp_path: Path) -> None:
    """
    画像に表の列と文を足したデータセットの, 形と前処理の値を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = load_data(write_goods(tmp_path), loader="image_folder")
    info = export_dataset(data, goods_recipe(), tmp_path / "set")
    assert info["format_version"] == 4
    assert [item["name"] for item in info["materials"]] == [
        "x", "columns", "text"
    ]
    assert [item["name"] for item in info["features"]] == ["price"]

    # 読み戻した入力データは同じ行の順で, 入力の並びと形が合う
    dataset = load_dataset(tmp_path / "set")
    x, y = dataset.arrays("train")
    inputs = model_inputs(tmp_path / "set")["inputs"]
    assert [item["name"] for item in inputs] == ["x", "columns", "text"]
    for value, item in zip(x, inputs):
        assert len(value) == len(y)
        assert list(value.shape[1:]) == item["shape"][1:]

    # 標準化と語彙は学習用の分割だけで決まる
    train = dataset.frames["train"]["price"]
    assert train.mean() == pytest.approx(0.0, abs=1e-6)
    step = dataset.recipe["materials"][1]["item_steps"][0]
    learned = {word for word in step["state"]["vocabulary"]
               if word.startswith("word")}
    assert len(learned) == len(train) < COUNT


def test_material_tensors(tmp_path: Path) -> None:
    """
    学習に渡すテンソルも入力データの順の組で, 配列と同じ値なことを確かめる関数
    (torch があるときだけ)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("torch")
    data = load_data(write_goods(tmp_path), loader="image_folder")
    export_dataset(data, goods_recipe(), tmp_path / "set")
    dataset = load_dataset(tmp_path / "set")
    tensors, _ = dataset.tensors("train")
    arrays, _ = dataset.arrays("train")
    assert len(tensors) == len(arrays) == 3
    for tensor, array in zip(tensors, arrays):
        assert np.array_equal(tensor.numpy(), array)


def test_single_material_unchanged(tmp_path: Path) -> None:
    """
    入力データを足さないデータセットが, 今までの形のままなことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = load_data(write_goods(tmp_path), loader="image_folder")
    recipe = goods_recipe(steps=[])
    del recipe["materials"]
    export_dataset(data, recipe, tmp_path / "set")
    text = (tmp_path / "set" / "dataset.yaml").read_text(encoding="utf-8")
    info = yaml.safe_load(text)
    assert info["format_version"] == 1
    assert info["features"] == [] and "materials" not in text
    assert "material" not in model_inputs(tmp_path / "set")["inputs"][0]


def test_photo_beside_table(tmp_path: Path) -> None:
    """
    表の行に, 写真の場所の列を足せることと, 外の写真を読まないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = write_goods(tmp_path)
    recipe = goods_recipe(
        item_steps=[], materials=[{"name": "photo", "kind": "image",
                                   "column": "file_name",
                                   "item_steps": IMAGE}],
        steps=[{"op": "drop_columns",
                "columns": ["file_name", "description"]},
               {"op": "standardize", "columns": ["price"]}]
    )
    data = load_data(folder / "metadata.csv")
    export_dataset(data, recipe, tmp_path / "set")
    x, _ = load_dataset(tmp_path / "set").arrays("train")
    assert [value.shape[1:] for value in x] == [(1,), (3, 8, 8)]

    # フォルダの外を指す場所は止まる
    frame = pd.read_csv(folder / "metadata.csv")
    frame["file_name"] = "../" + frame["file_name"]
    frame.to_csv(folder / "metadata.csv", index=False)
    with pytest.raises(ValueError):
        export_dataset(load_data(folder / "metadata.csv"), recipe,
                       tmp_path / "outside")


def test_photo_table_has_no_used_columns(tmp_path: Path) -> None:
    """
    写真を足した表では, 表の列が同じで写真だけが違う行を同じ行と読まないよう
    に, 使う列だけの指紋を書かないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = load_data(write_goods(tmp_path) / "metadata.csv")
    export_dataset(data, photo_recipe(IMAGE), tmp_path / "set")
    with np.load(tmp_path / "set" / LEARNED_FILE,
                 allow_pickle=False) as stored:
        assert "file_name" in stored["columns"]
        assert "used_columns" not in stored.files


def write_modes(folder: Path, modes: list[str]) -> None:
    """
    商品の写真を, 色の形式の違うものに順に置き換える関数

    Parameters
    ----------
    folder: Path
        write_goods のフォルダ
    modes: list[str]
        件ごとに繰り返す色の形式 (RGB, RGBA (半分が透明), L)

    Returns
    ----------
    None
    """
    for index, path in enumerate(sorted(folder.glob("*.png"))):
        mode = modes[index % len(modes)]
        image = Image.open(path).convert(mode)
        if mode == "RGBA":
            image.putalpha(Image.new("L", image.size, 128))
        image.save(path)


def photo_recipe(steps: list) -> dict:
    """
    値段の表に, 写真を足すレシピを作る関数

    Parameters
    ----------
    steps: list
        写真の手順

    Returns
    ----------
    recipe: dict
        レシピ
    """
    recipe = goods_recipe(
        item_steps=[], materials=[{"name": "photo", "kind": "image",
                                   "column": "file_name",
                                   "item_steps": steps}],
        steps=[{"op": "drop_columns",
                "columns": ["file_name", "description"]}]
    )

    return recipe


def test_mixed_photos(tmp_path: Path) -> None:
    """
    足した写真に透明度付きと白黒が混ざるとき, 先頭の写真と同じく, そろえる
    手順が無ければ書き出す前に注意して止まり, 手順を足せば同じ配列になる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = write_goods(tmp_path)
    write_modes(folder, ["RGB", "RGBA", "L"])
    table = load_data(folder / "metadata.csv")
    photos = load_data(folder, loader="image_folder")
    main = goods_recipe(steps=[])
    del main["materials"]

    # そろえる手順が無い: 先頭の写真と同じ注意と, 同じ直し方のエラー
    notes = prepare(photos, main, read_items=False).notes
    mixed = [note for note in notes if note.startswith("灰色とカラー")]
    assert len(mixed) == 1
    assert f"入力データ photo: {mixed[0]}" in prepare(
        table, photo_recipe(IMAGE), read_items=False
    ).notes
    with pytest.raises(ValueError, match="入力データ photo: チャンネル数がそろい"):
        export_dataset(table, photo_recipe(IMAGE), tmp_path / "none")

    # 手順を足す: 注意が消え, 同じ写真を先頭にしたときと同じ配列になる
    steps = [IMAGE[0], {"op": "rgb"}, IMAGE[1]]
    recipe = photo_recipe(steps)
    assert not [note for note in prepare(table, recipe, read_items=False).notes
                if "photo" in note]
    export_dataset(table, recipe, tmp_path / "beside")
    export_dataset(photos, {**main, "item_steps": steps}, tmp_path / "first")
    beside = load_dataset(tmp_path / "beside")
    first = load_dataset(tmp_path / "first")
    for split in ("train", "valid", "test"):
        assert np.array_equal(beside.arrays(split)[0][1],
                              first.arrays(split)[0])


def test_unreadable_photo(tmp_path: Path) -> None:
    """
    足した写真が無いか壊れていれば, 書き出しがどの写真かを日本語で言って
    止まり, 手元の場所を出さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = write_goods(tmp_path)
    recipe = photo_recipe([IMAGE[0], {"op": "rgb"}, IMAGE[1]])
    (folder / "item_03.png").write_bytes(b"not an image")
    for reason in ("壊れているか、読めない形式のファイルです",
                   "ファイルが見つかりません"):
        with pytest.raises(ValueError) as error:
            export_dataset(load_data(folder / "metadata.csv"), recipe,
                           tmp_path / "set")
        assert str(error.value) == (
            "入力データ photo: 列 file_name の値 item_03.png の中身を読めません "
            f"({reason})。ファイルを直すか、「行の絞り込み」でその行を除いて"
            "ください。"
        )
        (folder / "item_03.png").unlink(missing_ok=True)

    # 場所が空の行も, 直し方のとおりに行を除けば書き出せる
    frame = pd.read_csv(folder / "metadata.csv")
    frame.loc[3, "file_name"] = None
    frame.to_csv(folder / "metadata.csv", index=False)
    data = load_data(folder / "metadata.csv")
    with pytest.raises(ValueError, match="列 file_name に空の行があります"):
        export_dataset(data, recipe, tmp_path / "set")
    recipe["steps"].insert(0, {"op": "filter_rows", "column": "file_name",
                               "compare": "notna"})
    info = export_dataset(data, recipe, tmp_path / "set")
    assert sum(item["rows"] for item in info["splits"].values()) == COUNT - 1


def test_new_photo_modes(tmp_path: Path) -> None:
    """
    学習と色の形式の違う新しい写真を, 学習のチャンネル数にそろえて受け取る
    ことを確かめる関数 (透明度は落とし, 白黒は重ね, カラーは灰色にする)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = write_goods(tmp_path)
    color = Image.open(folder / "item_00.png")
    clear = color.copy()
    clear.putalpha(Image.new("L", color.size, 0))
    clear.save(tmp_path / "clear.png")
    color.convert("L").save(tmp_path / "gray.png")
    source = {"root": str(tmp_path)}

    # カラーで学習: 透明度付きはカラーと同じ, 白黒は 3 つとも同じ
    export_dataset(load_data(folder / "metadata.csv"), photo_recipe(IMAGE),
                   tmp_path / "color")
    dataset = load_dataset(tmp_path / "color")
    same = dataset.transform_material("photo", "goods/item_00.png", source)
    assert same.shape == (3, 8, 8)
    assert np.array_equal(
        dataset.transform_material("photo", "clear.png", source), same
    )
    gray = read_image(tmp_path / "gray.png")
    assert np.array_equal(
        dataset.transform_material("photo", "gray.png", source),
        first_photo(dataset, np.stack([gray] * 3, axis=2))
    )

    # 白黒で学習: カラーも透明度付きも灰色にする
    write_modes(folder, ["L"])
    export_dataset(load_data(folder / "metadata.csv"), photo_recipe(IMAGE),
                   tmp_path / "plain")
    dataset = load_dataset(tmp_path / "plain")
    same = dataset.transform_material("photo", "gray.png", source)
    assert same.shape == (1, 8, 8)
    color.save(tmp_path / "color.png")
    for name in ("color.png", "clear.png"):
        assert np.allclose(
            dataset.transform_material("photo", name, source), same, atol=0.02
        )


def first_photo(dataset: Dataset, image: np.ndarray) -> np.ndarray:
    """
    色の形式のそろった写真に, 足した写真の手順をそのままかける関数

    Parameters
    ----------
    dataset: Dataset
        足した写真を持つデータセット
    image: np.ndarray
        (高さ, 幅, 3) の写真

    Returns
    ----------
    array: np.ndarray
        手順をかけた配列
    """
    steps = dataset.recipe["materials"][0]["item_steps"]
    array = apply_steps(image, steps)

    return array


@pytest.mark.parametrize("material, message", [
    ({"name": "x", "kind": "text", "column": "description"}, "重なって"),
    ({"name": "X", "kind": "text", "column": "description"}, "重なって"),
    ({"name": "items", "kind": "text", "column": "description"}, "推論で別"),
    ({"name": "Items", "kind": "text", "column": "description"}, "推論で別"),
    ({"name": "target", "kind": "text", "column": "description"},
     "正解のファイルに使う名前"),
    ({"name": "text", "kind": "text", "column": "sold",
      "item_steps": [{"op": "vocabulary", "length": 6}]},
     "列 sold は正解の列"),
    ({"name": "a b", "kind": "text", "column": "description"}, "英字"),
    ({"name": "roads", "kind": "graph", "column": "description"}, "まだ"),
    ({"name": "cloud", "kind": "pointcloud", "column": "description"},
     "中身を読めません"),
    ({"name": "columns", "kind": "table"}, "columns"),
    ({"name": "text", "kind": "text", "column": "none",
      "item_steps": [{"op": "vocabulary", "length": 6}]}, "ありません"),
])
def test_material_errors(
    tmp_path: Path, material: dict, message: str
) -> None:
    """
    書けない入力データを, 書き出す前に止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    material: dict
        足す入力データ
    message: str
        エラーの文に含まれる言葉

    Returns
    ----------
    None
    """
    data = load_data(write_goods(tmp_path), loader="image_folder")
    with pytest.raises(ValueError, match=message):
        export_dataset(data, goods_recipe(materials=[material]),
                       tmp_path / "set")
    assert not (tmp_path / "set").exists()


def test_same_names(tmp_path: Path) -> None:
    """
    大文字と小文字だけが違う名前の入力データを, 同じファイルに書く前に止める
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = load_data(write_goods(tmp_path), loader="image_folder")
    text = {"kind": "text", "column": "description",
            "item_steps": [{"op": "vocabulary", "length": 6}]}
    recipe = goods_recipe(
        steps=[], materials=[{"name": "Words", **text},
                             {"name": "words", **text}]
    )
    with pytest.raises(ValueError, match="入力データの名前 words が重なって"):
        export_dataset(data, recipe, tmp_path / "set")


def test_answers_as_material(tmp_path: Path) -> None:
    """
    複数の正解の列も, 足す入力データに選べないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = write_goods(tmp_path)
    frame = pd.read_csv(folder / "metadata.csv")
    frame["cost"] = frame["price"] / 2
    frame.to_csv(folder / "metadata.csv", index=False)
    recipe = goods_recipe(
        target=None, targets=["price", "cost"], task="regression",
        item_steps=[], split={"valid": 0.2, "test": 0.2},
        steps=[{"op": "drop_columns", "columns": ["file_name"]}],
        materials=[{"name": "text", "kind": "text", "column": "cost",
                    "item_steps": [{"op": "vocabulary", "length": 6}]}]
    )
    data = load_data(folder / "metadata.csv")
    with pytest.raises(ValueError, match="列 cost は正解の列"):
        prepare(data, recipe, read_items=False)
    recipe["materials"][0]["column"] = "description"
    prepare(data, recipe, read_items=False)


@pytest.mark.parametrize("name, reason", [
    ("prise", "prise はデータにありません。"),
    ("sold", "sold は正解の列です。"),
    ("high", "元の列を選んでください (price)。"),
    ("path", "path は前処理の後に残っていないか"),
])
def test_lost_columns(tmp_path: Path, name: str, reason: str) -> None:
    """
    表の入力データに選んだ列の一部だけが学習に使えないときも, 列の名前を挙げて
    止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        学習に使えない列
    reason: str
        エラーの文に含まれる理由

    Returns
    ----------
    None
    """
    data = load_data(write_goods(tmp_path), loader="image_folder")
    steps = goods_recipe()["steps"] + [
        {"op": "condition", "column": "price", "compare": ">", "value": 0,
         "name": "high"},
        {"op": "drop_columns", "columns": ["path"]},
    ]
    materials = [{"name": "columns", "kind": "table",
                  "columns": ["price", name]}]
    with pytest.raises(ValueError) as error:
        prepare(data, goods_recipe(steps=steps, materials=materials),
                read_items=False)
    assert "表の入力データに使えない列があります" in str(error.value)
    assert reason in str(error.value)
    assert "price は" not in str(error.value)

    # 元の列を選べば, 手順で作った列も入力データに入る
    materials[0]["columns"] = ["price"]
    found = prepare(data, goods_recipe(steps=steps, materials=materials),
                    read_items=False)
    assert found.features == ["price", "high"]


def test_empty_texts(tmp_path: Path) -> None:
    """
    足した文が空の件を注意し, 直し方のとおりに行を除けば注意が消えることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = write_goods(tmp_path)
    frame = pd.read_csv(folder / "metadata.csv")
    frame.loc[[1, 4, 7], "description"] = [None, "  ", None]
    frame.to_csv(folder / "metadata.csv", index=False)
    data = load_data(folder, loader="image_folder")
    notes = prepare(data, goods_recipe(), read_items=False).notes
    assert [note for note in notes if "空の文" in note] == [
        "入力データ text: 空の文が 3 件あります。全てがパディングになるので、"
        "「行の絞り込み」で列 description に文のある行だけを残すことを検討して"
        "ください。"
    ]
    steps = [{"op": "filter_rows", "column": "description",
              "compare": "notna"}] + goods_recipe()["steps"]
    notes = prepare(data, goods_recipe(steps=steps), read_items=False).notes
    assert "空の文" not in "".join(notes)


def test_answer_in_other_words(tmp_path: Path) -> None:
    """
    写真に足した表の列が正解の言い換えのとき, 表のデータの分析と同じ気付き
    を出し, 選ばない列は調べないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = write_goods(tmp_path)
    frame = pd.read_csv(folder / "metadata.csv")
    frame["state"] = frame["sold"].map({"no": "shelf", "yes": "gone"})
    frame.to_csv(folder / "metadata.csv", index=False)
    data = load_data(folder, loader="image_folder")
    steps = goods_recipe()["steps"] + [
        {"op": "one_hot", "columns": ["state"]}
    ]
    found = {}
    for columns in (["price"], ["price", "state"]):
        materials = [{"name": "columns", "kind": "table",
                      "columns": columns}]
        prepared = prepare(
            data, goods_recipe(steps=steps, materials=materials),
            read_items=False
        )
        found[len(columns)] = [
            item for item in prepared.findings
            if item["code"] == "target_leak"
        ]
    assert not found[1] and len(found[2]) == 1
    assert found[2][0]["columns"] == ["state", "sold"]
    assert found[2][0]["message"] in prepared.notes
