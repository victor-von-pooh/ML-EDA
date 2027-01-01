"""
写真や音声の 1 件ごとに組にした数値の配列のテスト

読んで書き出した配列が, 元の件と同じ組のままかを, 置き方を変えて確かめる
"""
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    Data, check_place, export_dataset, load_data, load_dataset, model_inputs,
    prepare, profile
)

Image = pytest.importorskip("PIL.Image")

# 件数と, 1 件ごとの 3 x 4 の配列 (値で件を見分けられる)
COUNT = 20
POSES = np.arange(COUNT * 12, dtype=np.float32).reshape(COUNT, 3, 4)

# 予測するものを決めない書き出し
SPLIT = {"task": "none", "split": {
    "method": "random", "valid": 0.2, "test": 0.2, "seed": 0
}}


def write_items(
    folder: Path, kind: str = "image", names: Optional[list[str]] = None
) -> list[str]:
    """
    写真か音声のファイルを書く関数

    Parameters
    ----------
    folder: Path
        書くフォルダ
    kind: str = "image"
        image か audio
    names: Optional[list[str]] = None
        拡張子を除いた名前 (省くと 0000 から)

    Returns
    ----------
    places: list[str]
        ファイルの名前
    """
    names = names or [f"{index:04}" for index in range(COUNT)]
    folder.mkdir(parents=True, exist_ok=True)
    places = []
    for index, name in enumerate(names):
        if kind == "image":
            places.append(f"{name}.png")
            pixels = np.full((4, 6, 3), index, dtype=np.uint8)
            (folder / places[-1]).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(folder / places[-1])
            continue
        places.append(f"{name}.wav")
        with wave.open(str(folder / places[-1]), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(8000)
            file.writeframes(np.full(80, index, dtype=np.int16).tobytes())

    return places


def write_arrays(folder: Path, names: Optional[list[str]] = None) -> None:
    """
    1 件ごとの配列を, 1 つずつの .npy に書く関数

    Parameters
    ----------
    folder: Path
        書くフォルダ
    names: Optional[list[str]] = None
        拡張子を除いた名前 (省くと 0000 から)

    Returns
    ----------
    None
    """
    names = names or [f"{index:04}" for index in range(COUNT)]
    folder.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(names):
        np.save(folder / f"{name}.npy", POSES[index])


def exported(data: Data, out: Path, **changes: object) -> dict:
    """
    下書きのとおりに書き出し, 読み直した配列を, 元の件の名前で引ける形で返す
    関数

    Parameters
    ----------
    data: Data
        読んだデータ
    out: Path
        書き出す場所
    **changes: object
        レシピの書き換え

    Returns
    ----------
    held: dict
        件の場所から, 足した入力データの名前ごとの配列
    """
    drafted = profile(data)["items"]["recommended"]
    info = export_dataset(data, {**SPLIT, **drafted, **changes}, out)
    assert info["format_version"] == 4
    dataset = load_dataset(out)
    held = {}
    for split in info["splits"]:
        arrays = dataset.materials(split)
        for row, place in enumerate(dataset.frames[split]["path"]):
            held[place] = {name: values[row]
                           for name, values in arrays.items() if name != "x"}

    return held


def messages(data: Data) -> dict[str, str]:
    """
    分析の気付きを, コードで引ける形で返す関数

    Parameters
    ----------
    data: Data
        読んだデータ

    Returns
    ----------
    found: dict[str, str]
        コードから文
    """
    found = {item["code"]: item["message"]
             for item in profile(data)["findings"]}

    return found


@pytest.mark.parametrize("kind", ["image", "audio"])
@pytest.mark.parametrize("layout, name", [
    ("beside", "array"), ("folder", "poses"), ("stacked", "poses"),
    ("column", "pose"), ("target", "target_array"),
])
def test_layouts(tmp_path: Path, kind: str, layout: str, name: str) -> None:
    """
    どの置き方でも, 学習のコードに届く配列が元の件と同じ組なことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        image か audio
    layout: str
        配列の置き方
    name: str
        学習のコードに届く名前

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    inner = "" if layout in ("beside", "column", "target") else "items/"
    places = write_items(root / inner, kind)
    if layout == "beside":
        write_arrays(root)
    elif layout == "folder":
        write_arrays(root / "poses")
    elif layout == "stacked":
        np.save(root / "poses.npy", POSES)
    else:
        # 表は件と違う順に並べる
        write_arrays(root / "held")
        table = pd.DataFrame({
            "file_name": places,
            "pose" if layout == "column" else "target": [
                f"held/{index:04}.npy" for index in range(COUNT)
            ],
        })
        table[::-1].to_csv(root / "metadata.csv", index=False)
    data = load_data(root)
    assert data.kind == kind and "label" not in data.frame.columns
    held = exported(data, tmp_path / "out")
    assert sorted(held) == [f"{inner}{place}" for place in places]
    for index, place in enumerate(places):
        got = held[f"{inner}{place}"]
        assert list(got) == [name]
        assert np.array_equal(got[name], POSES[index])

    # 形は, 読んだ記録にも書き出した説明にもある
    record = data.source["paired_arrays"][0]
    assert (record["name"], record["shape"]) == (name, [3, 4])
    entry = model_inputs(tmp_path / "out")["inputs"][1]
    assert (entry["name"], entry["shape"]) == (name, [None, 3, 4])
    assert name in messages(data)["paired_arrays"]
    if layout == "stacked":
        assert "items/0000" in messages(data)["paired_arrays"]


def test_no_arrays(tmp_path: Path) -> None:
    """
    配列の無いフォルダでは, 読んだ結果と書き出しが変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_items(tmp_path / "data")
    data = load_data(tmp_path / "data")
    assert not {"paired_arrays", "array_values", "unpaired_arrays"} & set(
        data.source
    )
    assert "recommended" not in profile(data)["items"]
    info = export_dataset(data, SPLIT, tmp_path / "out")
    assert info["format_version"] == 1 and info["notes"] == []


def test_folder_rules(tmp_path: Path) -> None:
    """
    学習用とテスト用のフォルダを混ぜず, 途中のフォルダが 1 つだけ違う配列を
    組にし, どの写真の分か決まらない配列は使わずに伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習用とテスト用で同じ名前の写真と, 2 種類の配列
    root = tmp_path / "splits"
    names = [f"{index:04}" for index in range(COUNT // 2)]
    for split, shift in (("train", 0), ("test", 100)):
        write_items(root / split / "images", names=names)
        for folder, sign in (("poses", 1), ("深度", -1)):
            (root / split / folder).mkdir()
            for index, name in enumerate(names):
                np.save(root / split / folder / f"{name}.npy",
                        np.full(2, sign * (index + shift)))
    data = load_data(root)
    held = exported(data, tmp_path / "out")
    assert len(held) == COUNT
    for place, got in held.items():
        value = int(Path(place).stem) + 100 * place.startswith("test")
        assert got["poses"].tolist() == [value] * 2
        assert got["array"].tolist() == [-value] * 2


@pytest.mark.parametrize("folders, wrong, better", [
    (("cat", "dog"), "poses", "poses/cat"),
    (("test", "train"), "poses", "poses/test"),
    (("test/images", "train/images"), "poses", "test/poses"),
    (("one/left", "one/right"), "poses", "poses/left"),
    (("images/test", "images/train"), "", "arrays/test"),
    (("images/train",), "poses", "poses/train"),
])
def test_undecided_folders(
    tmp_path: Path, folders: tuple, wrong: str, better: str
) -> None:
    """
    どの写真の分か決まらない配列は使わず, 伝えた置き場所に置き直すと組になる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    folders: tuple
        写真のフォルダ
    wrong: str
        初めに配列を置くフォルダ
    better: str
        1 つ目のフォルダの写真の配列を置く場所として伝えるフォルダ

    Returns
    ----------
    None
    """
    # 配列の先頭の大きさを, 写真の枚数と同じにする
    names = [f"{index:04}" for index in range(4)]
    size = len(names) * len(folders)
    for folder in folders:
        write_items(tmp_path / folder, names=names)
    (tmp_path / wrong).mkdir(exist_ok=True)
    for name in names:
        np.save(tmp_path / wrong / f"{name}.npy", np.zeros((size, 5)))
    data = load_data(tmp_path)
    assert "paired_arrays" not in data.source
    message = messages(data)["unpaired_folder"]
    assert f"の分は {better}/0000.npy" in message
    assert ("複数のフォルダ" in message) == (len(folders) > 1)

    # 伝えた置き方で, フォルダごとに分けて置き直す
    for place in tmp_path.glob(f"{wrong}/*.npy" if wrong else "*.npy"):
        place.unlink()
    for shift, folder in enumerate(folders):
        parts = better.split("/")
        first, own = Path(folders[0]).parts, Path(folder).parts
        spot = tmp_path / Path(*[
            own[first.index(part)] if part in first else part
            for part in parts
        ])
        spot.mkdir(parents=True, exist_ok=True)
        for index, name in enumerate(names):
            array = np.full((size, 5), 10 * shift + index)
            np.save(spot / f"{name}.npy", array)
    data = load_data(tmp_path)
    assert "unpaired_arrays" not in data.source
    column = data.source["paired_arrays"][0]["column"]
    for place, held in zip(data.frame["path"], data.frame[column]):
        shift = folders.index(str(Path(place).parent))
        assert np.load(tmp_path / held)[0, 0] == 10 * shift + int(
            Path(place).stem
        )


@pytest.mark.parametrize("photos, arrays, name", [
    ("rgb/img_{:03}", "depth/depth_{:03}", "depth"),
    ("scene1_{:02}_rgb", "scene1_{}_depth", "scene_depth"),
    ("train/rgb/{}", "train/depth/d{:05}", "depth"),
])
def test_same_numbers(
    tmp_path: Path, photos: str, arrays: str, name: str
) -> None:
    """
    番号のほかが違う名前の配列も, 番号が全てそろえば組にし, そろわなければ
    まとめた配列とも取り違えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    photos: str
        写真の名前の形
    arrays: str
        配列の名前の形
    name: str
        学習のコードに届く名前

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    write_items(root, names=[photos.format(index) for index in range(COUNT)])
    places = [root / f"{arrays.format(index)}.npy" for index in range(COUNT)]
    places[0].parent.mkdir(parents=True, exist_ok=True)
    for index, place in enumerate(places):
        np.save(place, np.full((COUNT, 4), index))
    data = load_data(root)
    message = messages(data)["paired_arrays"]
    assert "名前の番号が同じ" in message
    assert ("フォルダ「depth」の .npy" in message) == (name == "depth")
    held = exported(data, tmp_path / "out")
    assert len(held) == COUNT
    for index in range(COUNT):
        got = held[f"{photos.format(index)}.png"]
        assert list(got) == [name]
        assert np.array_equal(got[name], np.full((COUNT, 4), index))

    # 1 つ欠けると, 番号がずれているかもしれないので組にしない
    places[3].unlink()
    data = load_data(root)
    assert "paired_arrays" not in data.source
    message = messages(data)["unpaired_name"]
    assert "番号で組にするには、全ての画像に同じ番号の .npy" in message


def test_two_numbered_kinds(tmp_path: Path) -> None:
    """
    写真の隣に番号の付いた 2 種類の配列があれば別の列にし, 同じ番号の写真が
    2 種類あれば組にしないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_items(tmp_path, names=[f"rgb_{index}" for index in range(COUNT)])
    for index in range(COUNT):
        np.save(tmp_path / f"depth_{index}.npy", np.zeros((COUNT, 2)))
        np.save(tmp_path / f"pose_{index}.npy", POSES[index])
    data = load_data(tmp_path)
    assert [item["name"] for item in data.source["paired_arrays"]] == [
        "depth", "pose"
    ]
    assert "「pose」の .npy を、" in messages(data)["paired_arrays"]
    write_items(tmp_path, names=[f"mask_{index}" for index in range(COUNT)])
    data = load_data(tmp_path)
    assert "paired_arrays" not in data.source
    assert data.source["unpaired_arrays"][0]["count"] == 2 * COUNT


@pytest.mark.parametrize("count, saved, message", [
    (6, {"poses": (5, 3, 4)},
     "形 5 x 3 x 4 で、先頭の数 5 が画像の件数 6 と違います"),
    (4, {"camera": (4, 4)},
     "画像 4 件分を並べた配列か、1 つの行列か分かりません"),
    (6, {"depth": ()}, "depth.npy は 1 つの数だけで、件ごとの値がありません"),
    (8, {"layer1": (8, 3), "layer2": (8, 5)}, "番号だけが違う .npy"),
    (4, {"cat": (4, 2), "dog": (4, 2), "cow": (4, 2), "pig": (4, 2)},
     "画像と同じ数の .npy"),
])
def test_not_stacked(
    tmp_path: Path, count: int, saved: dict, message: str
) -> None:
    """
    まとめた配列か決まらない配列は使わず, 理由を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    count: int
        写真の枚数
    saved: dict
        配列の名前から形
    message: str
        気付きに入る言葉

    Returns
    ----------
    None
    """
    write_items(tmp_path, names=[f"photo{index}" for index in range(count)])
    for name, shape in saved.items():
        np.save(tmp_path / f"{name}.npy", np.zeros(shape))
    data = load_data(tmp_path)
    assert not {"paired_arrays", "array_values"} & set(data.source)
    found = "".join(messages(data).values())
    assert message in found and "photo0.png なら photo0.npy" in found


def test_partial_arrays(tmp_path: Path) -> None:
    """
    配列の無い件, 件の無い配列, 読めない配列を例を挙げて伝え, 下書きのとおりに
    書き出すと残りが正しい組になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    write_items(root / "images")
    write_arrays(root / "poses")
    (root / "poses" / "0003.npy").rename(root / "poses" / "9999.npy")
    np.save(root / "poses" / "0005.npy", np.array([{}], dtype=object),
            allow_pickle=True)
    np.savez(root / "camera.npz", focal=1.0)
    (root / "broken.npy").write_bytes(b"broken")
    np.save(root / "lens.npy", np.eye(3))
    data = load_data(root)
    found = messages(data)
    assert "images/0003.png" in found["paired_missing"]
    assert "poses/9999.npy" in found["paired_extra"]
    assert "poses/0005.npy" in found["paired_unreadable"]
    assert "先頭の数 3 が画像の件数 20 と違います" in found["unpaired_size"]
    assert "broken.npy" in found["unpaired_unreadable"]
    assert "壊れているか" in found["unpaired_unreadable"]
    assert "オブジェクトの配列" in found["paired_unreadable"]
    assert ".npz は組にできません" in found["unpaired_packed"]
    held = exported(data, tmp_path / "out")
    assert len(held) == COUNT - 2
    for place, got in held.items():
        assert np.array_equal(got["poses"], POSES[int(Path(place).stem)])

    # 行を絞らなければ, 直し方を伝えて止まる
    materials = profile(data)["items"]["recommended"]["materials"]
    with pytest.raises(ValueError, match="空の行があります"):
        export_dataset(
            data, {**SPLIT, "materials": materials}, tmp_path / "all"
        )


@pytest.mark.parametrize("wrong, code, message", [
    (np.zeros((2, 4)), "paired_shapes", "同じ形にそろえて"),
    (np.full((3, 4), np.nan), None, r"images/0007.png の配列 \(poses/0007"),
    (np.full((3, 4), 1e300), None, "float32 で表せない"),
])
def test_wrong_values(
    tmp_path: Path, wrong: np.ndarray, code: Optional[str], message: str
) -> None:
    """
    形の違う配列と, 学習に使えない値のある配列で, どの件かを伝えて止まることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    wrong: np.ndarray
        1 件だけに入れる配列
    code: Optional[str]
        読んだときの気付き (無ければ None)
    message: str
        書き出しのエラーの文に入る言葉

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    write_items(root / "images")
    write_arrays(root / "poses")
    np.save(root / "poses" / "0007.npy", wrong)
    data = load_data(root)
    if code is not None:
        assert "poses/0007.npy は 2 x 4" in messages(data)[code]
    with pytest.raises(ValueError, match=message):
        exported(data, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_stacked_order(tmp_path: Path) -> None:
    """
    名前の数字の桁がそろわないときに順を伝えることと, ラベルの表で除いた写真が
    あっても, まとめた配列の組がずれないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 0.png, 1.png, 10.png, ... の順
    root = tmp_path / "plain"
    places = write_items(root, names=[str(index) for index in range(COUNT)])
    np.save(root / "poses.npy", POSES)
    np.save(root / "weight.npy", np.arange(COUNT) / 2)
    data = load_data(root)
    assert "1、10、2" in messages(data)["paired_order"]
    order = {place: index for index, place in enumerate(sorted(places))}
    for place, got in exported(data, tmp_path / "out").items():
        assert np.array_equal(got["poses"], POSES[order[place]])

    # 1 件に 1 つの値は, 目的変数にも選べる列になる
    assert data.frame["weight"].tolist() == [
        order[place] / 2 for place in data.frame["path"]
    ]
    kept = prepare(data, {**SPLIT, "task": "regression", "target": "weight"})
    assert any("入力データに選んでいない" in note for note in kept.notes)

    # 表に無い写真を除いても, 元の順の配列と組になる
    root = tmp_path / "labels"
    places = write_items(root / "images")
    np.save(root / "poses.npy", POSES)
    pd.DataFrame({"image": places[1::2], "label": ["a", "b"] * 5}).to_csv(
        root / "labels.csv", index=False
    )
    data = load_data(root)
    held = exported(data, tmp_path / "few")
    assert len(held) == COUNT // 2 and data.roles["label"] == "label"
    assert "paired_order" not in messages(data)
    for place, got in held.items():
        assert np.array_equal(got["poses"], POSES[int(Path(place).stem)])


def test_array_as_target(tmp_path: Path) -> None:
    """
    配列の場所の列を目的変数に選ぶと, 1 件ずつのクラスにせず, 選び方を伝えて
    止まることと, ラベルの列はそのまま使えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    places = write_items(root)
    write_arrays(root / "held")
    pd.DataFrame({
        "file_name": places, "target": [
            f"held/{index:04}.npy" for index in range(COUNT)
        ],
    }).to_csv(root / "metadata.csv", index=False)
    assert "ラベル" not in "".join(check_place(root)["notes"])
    data = load_data(root)
    for task in ("classification", "regression"):
        with pytest.raises(ValueError, match="入力データに target_array を足して"):
            prepare(data, {**SPLIT, "task": task, "target": "target"})

    # クラスの列があれば, 今までどおりラベルの表
    pd.DataFrame({
        "file_name": places, "target": ["cat", "dog"] * (COUNT // 2)
    }).to_csv(root / "metadata.csv", index=False)
    assert load_data(root).frame["label"].tolist()[:2] == ["cat", "dog"]


def test_new_item(tmp_path: Path) -> None:
    """
    新しい 1 件の配列を学習のときと同じ形で読み, 表の列に書いた配列も入力データに
    でき, フォルダの外を指す場所は読まないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_arrays(tmp_path / "held")
    np.save(tmp_path / "waves.npy", POSES * 1j)
    frame = pd.DataFrame({
        "size": np.arange(COUNT, dtype=float),
        "pose": [f"held/{index:04}.npy" for index in range(COUNT)],
        "wave": [f"waves.npy[{index}]" for index in range(COUNT)],
    })
    frame.to_csv(tmp_path / "table.csv", index=False)
    data = load_data(tmp_path / "table.csv")
    export_dataset(data, {
        **SPLIT,
        "steps": [{"op": "drop_columns", "columns": ["pose", "wave"]}],
        "materials": [
            {"name": "pose", "kind": "array", "column": "pose"},
            {"name": "wave", "kind": "array", "column": "wave"},
        ],
    }, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    for split, table in dataset.frames.items():
        arrays = dataset.materials(split)
        rows = table["size"].astype(int).tolist()
        assert np.array_equal(arrays["pose"], POSES[rows])
        assert np.array_equal(arrays["wave"], POSES[rows] * 1j)
    source = {"root": str(tmp_path / "held")}
    array = dataset.transform_material("pose", "0002.npy", source)
    assert array.dtype == np.float32 and np.array_equal(array, POSES[2])
    with pytest.raises(ValueError):
        dataset.transform_material("pose", "../waves.npy[0]", source)
    with pytest.raises(ValueError, match="100 番目の件がありません"):
        dataset.transform_material(
            "pose", "waves.npy[99]", {"root": str(tmp_path)}
        )
