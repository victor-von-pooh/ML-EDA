"""
1 件を 1 つの .npz に入れて並べたフォルダ (run_000.npz, run_001.npz, …) のテスト

同じ中身の .npy を並べたフォルダと, 件, 列, 書き出した配列が同じになるかを確かめる.
1 つの .npz を 1 件と取り違えてはいけない置き方も確かめる
"""
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from ml_eda import (
    Data, check_place, export_dataset, guess_kinds, load_data, load_dataset,
    profile
)
from ml_eda.npzfiles import array_paths, load_array

# 件の数
COUNT = 20

# 種類ごとの値の大きさと, 1 件の形
SIZES = {"force": 0.05, "heat": 1.0, "moved": 0.002}
SHAPES = {"force": (4, 5), "heat": (4, 5), "moved": (4, 5)}


def write_runs(
    root: Path, layout: str = "run_{item:03}", count: int = COUNT,
    shapes: Optional[dict] = None, skipped: tuple = (), packed: bool = True,
    squeezed: bool = False
) -> Path:
    """
    1 件ごとに, 番号の分かる配列をまとめて書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    layout: str = "run_{item:03}"
        1 件の場所の形
    count: int = COUNT
        件の数
    shapes: Optional[dict] = None
        種類ごとの 1 件の形 (None なら SHAPES)
    skipped: tuple = ()
        書かない (件の番号, 種類)
    packed: bool = True
        1 件を 1 つの .npz にするか (False なら .npy を入れたフォルダ)
    squeezed: bool = False
        .npz を圧縮するか

    Returns
    ----------
    root: Path
        書いたフォルダ. 値は (番号 + 1) x 種類の大きさ
    """
    for index in range(count):
        place = root / layout.format(item=index)
        held = {
            kind: np.full(shape, (index + 1) * SIZES.get(kind, 1.0))
            for kind, shape in (shapes or SHAPES).items()
            if (index, kind) not in skipped
        }
        if packed:
            place.parent.mkdir(parents=True, exist_ok=True)
            save = np.savez_compressed if squeezed else np.savez
            save(f"{place}.npz", **held)
            continue
        place.mkdir(parents=True, exist_ok=True)
        for kind, array in held.items():
            np.save(place / f"{kind}.npy", array)

    return root


def found(data: Data) -> dict[str, dict]:
    """
    分析の気付きを, コードで引けるようにする関数

    Parameters
    ----------
    data: Data
        読み込んだデータ

    Returns
    ----------
    codes: dict[str, dict]
        コードから気付き
    """
    codes = {item["code"]: item for item in profile(data)["findings"]}

    return codes


def exported(data: Data, folder: Path, **more: Any) -> Any:
    """
    分析の下書きで書き出して, 読み直す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    folder: Path
        書き出すフォルダ
    **more: Any
        レシピに足す項目

    Returns
    ----------
    dataset: Any
        書き出したデータセット
    """
    recipe = {**profile(data)["items"]["recommended"], "item_steps": [],
              "split": {"method": "random", "valid": 0.2, "test": 0.2,
                        "seed": 0}, **more}
    export_dataset(data, recipe, folder)
    dataset = load_dataset(folder)

    return dataset


def columns_of(data: Data) -> dict[str, list]:
    """
    読み込んだ表を, .npy の場所と .npz の中の場所の違いを除いて返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ

    Returns
    ----------
    columns: dict[str, list]
        列の名前から値
    """
    columns = {
        name: [
            value.replace(".npz", "").replace(".npy", "")
            if isinstance(value, str) else value for value in values
        ] for name, values in data.frame.astype(object).where(
            data.frame.notna(), None
        ).to_dict("list").items()
    }

    return columns


@pytest.mark.parametrize("layout,squeezed", [
    ("run_{item:03}", False), ("run_{item:03}", True),
    ("run_{item:03}/data", False), ("all/runs/run_{item:03}", False),
])
def test_same_as_folder(tmp_path: Path, layout: str, squeezed: bool) -> None:
    """
    .npy を入れたフォルダと, 件, 列, 書き出した配列が同じになることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        1 件の場所の形
    squeezed: bool
        .npz を圧縮するか

    Returns
    ----------
    None
    """
    skipped = ((3, "heat"),)
    root = write_runs(tmp_path / "npz", layout, skipped=skipped,
                      squeezed=squeezed)
    other = write_runs(tmp_path / "npy", layout, skipped=skipped,
                       packed=False)

    # 何も選ばなくても, 1 つの .npz を 1 件とする
    options = {"folders": "pair", "target": "moved"}
    plain = load_data(root)
    assert len(plain.frame) == COUNT and "label" not in plain.frame
    data = load_data(root, "array_folder", **options)
    same = load_data(other, "array_folder", **options)
    assert columns_of(data) == {
        name: values for name, values in columns_of(same).items()
        if name in data.frame
    }
    assert {*same.frame} - {*data.frame} <= {"label"}
    place = f"{layout.format(item=4)}.npz"
    row = data.frame.iloc[4]
    assert row[["path", "heat", "target"]].tolist() == [
        f"{place}/force", f"{place}/heat", f"{place}/moved"
    ]
    told = found(data)
    message = told["array_kinds"]["message"]
    assert "1 つの .npz を 1 件とし" in message and "20 件として" in message
    assert "heat がありません" in told["paired_missing"]["message"]

    # 足りない件のほかは, 全て同じ値で書き出す
    filters = [{"column": "heat", "op": "notnull"}]
    datasets = [
        exported(held, tmp_path / name, filters=filters)
        for name, held in (("a", data), ("b", same))
    ]
    counts = []
    for split in ("train", "valid", "test"):
        first, second = (item.materials(split) for item in datasets)
        assert [*first] == ["x", "heat"]
        counts.append(len(first["x"]))
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])
        numbers = first["x"][:, 0, 0, 0] / SIZES["force"]
        np.testing.assert_allclose(first["heat"][:, 0, 0], numbers, rtol=1e-5)
        truth = datasets[0].arrays(split)[1]
        np.testing.assert_allclose(
            truth[:, 0, 0, 0] / SIZES["moved"], numbers, rtol=1e-5
        )
    assert sum(counts) == COUNT - 1


def test_new_data(tmp_path: Path) -> None:
    """
    学習のときの設定で, 正解の無い新しい .npz のフォルダと, 1 つの .npz を読めるこ
    とを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = load_data(write_runs(tmp_path / "data"), "array_folder",
                     folders="pair", input="force", target="moved")
    options = exported(data, tmp_path / "out").info["source"]["options"]
    assert options == {"folders": "pair", "input": "force",
                       "target": "moved"}

    # 正解が無いもの, 入力の配列しか残っていないもの, .npy を入れたフォルダ
    for name, shapes, packed in (
        ("no_answer", {"force": (4, 5), "heat": (4, 5)}, True),
        ("alone", {"force": (4, 5)}, True),
        ("folders", {"force": (4, 5), "heat": (4, 5)}, False),
    ):
        fresh = write_runs(tmp_path / name, count=3, shapes=shapes,
                           packed=packed)
        given = load_data(fresh, "array_folder", **options)
        assert len(given.frame) == 3 and "target" not in given.frame
        assert ("heat" in given.frame) == ("heat" in shapes)
        assert given.load_item(1)[0, 0, 0] == pytest.approx(0.1)

    # 1 件だけのフォルダと, 1 つの .npz のファイル
    single = write_runs(tmp_path / "single", count=1)
    for place in (single, single / "run_000.npz"):
        given = load_data(place, "array_folder", **options)
        assert given.frame["path"].tolist() == ["run_000.npz/force"]
        assert given.frame["heat"].tolist() == ["run_000.npz/heat"]
        assert given.load_item(0).shape == (1, 4, 5)

    # 入力の配列が無ければ, ある種類の名前を伝える
    lost = write_runs(tmp_path / "lost", count=3, shapes={"heat": (4, 5)})
    text = "「force」の配列がありません (今ある種類: heat)"
    with pytest.raises(ValueError, match=re.escape(text)):
        load_data(lost, "array_folder", **options)


def test_two_arrays(tmp_path: Path) -> None:
    """
    入力と正解だけの .npz と, 配列が 1 つだけの .npz を並べたフォルダの読み方を確認
    する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # x と y だけなら, 何も選ばなくても入力と正解になる
    root = write_runs(tmp_path / "xy", shapes={"x": (4, 5), "y": (4, 5)})
    data = load_data(root)
    assert data.frame["target"].iloc[2] == "run_002.npz/y"
    assert guess_kinds(root) is None
    truth = exported(data, tmp_path / "xy_out").arrays("train")
    np.testing.assert_array_equal(truth[0][:, 0], truth[1][:, 0])

    # 1 つだけの配列は, .npy 1 つと同じ. フォルダの名前はクラスになる
    for folder in ("ng", "ok"):
        write_runs(tmp_path / "classes" / folder, "{item:03}", 8,
                   {"arr_0": (4, 5)})
    data = load_data(tmp_path / "classes")
    assert data.frame["path"].iloc[0] == "ng/000.npz"
    assert sorted(set(data.frame["label"])) == ["ng", "ok"]
    assert data.load_item(3).shape == (1, 4, 5)

    # 入力と正解のフォルダ
    for folder in ("inputs", "targets"):
        write_runs(tmp_path / "sides" / folder, "{item:03}", 8,
                   {"data": (4, 5)})
    data = load_data(tmp_path / "sides")
    assert data.frame[["path", "target"]].iloc[5].tolist() == [
        "inputs/005.npz", "targets/005.npz"
    ]
    exported(data, tmp_path / "sides_out")

    # 種類ごとのフォルダ
    for kind in SIZES:
        write_runs(tmp_path / "kinds" / kind, "{item:03}", 8,
                   {"arr_0": (4, 5)})
    data = load_data(tmp_path / "kinds", folders="pair", target="moved")
    assert data.frame[["path", "heat", "target"]].iloc[5].tolist() == [
        "force/005.npz", "heat/005.npz", "moved/005.npz"
    ]


def test_not_items(tmp_path: Path) -> None:
    """
    1 つの .npz が 1 件ではない置き方を, 1 件と取り違えないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習用とテスト用に分けた, 全ての件をまとめた .npz
    root = tmp_path / "splits"
    root.mkdir()
    for name, count in (("train", 16), ("test", 4)):
        np.savez(root / f"{name}.npz", x=np.random.rand(count, 6, 6),
                 y=np.random.rand(count, 6, 6))
    data = load_data(root)
    assert len(data.frame) == 20
    assert {*data.frame["path"]} >= {"train.npz/x[15]", "test.npz/x[3]"}
    message = found(data)["array_kinds"]["message"]
    assert "先頭の軸の番号" in message and "1 つの .npz を" not in message

    # .npz が 1 つだけのフォルダは, 今までどおりそのファイルを選んでもらう
    root = write_runs(tmp_path / "one", count=1)
    words = "その .npz を選んでください"
    with pytest.raises(ValueError, match=words):
        load_data(root)
    assert words in check_place(root)["reason"]

    # 中の配列の名前がそろわない .npz の集まり
    root = tmp_path / "mixed"
    root.mkdir()
    for name in ("mean", "power", "weights"):
        np.savez(root / f"{name}.npz", **{name: np.ones((3, 3)),
                                          f"{name}_2": np.ones(3)})
    with pytest.raises(ValueError, match="名前がそろっていない.*mean.npz は"):
        load_data(root)
    assert guess_kinds(root) is None

    # .npy の件の横に置いた .npz (平均など) は, 件にしない
    root = write_runs(tmp_path / "beside", packed=False)
    np.savez(root / "stats.npz", mean=np.ones(3), std=np.ones(3))
    data = load_data(root, folders="pair", target="moved")
    assert len(data.frame) == COUNT
    assert not data.frame["path"].str.contains("npz").any()


def test_places_and_table(tmp_path: Path) -> None:
    """
    学習用とテスト用のフォルダ, 件の値を書いた表, 件の名前を確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    for split, count in (("train", 16), ("test", 4)):
        write_runs(root / split, f"{split}_{{item:03}}", count)
    data = load_data(root, folders="pair", target="moved")
    same = write_runs(tmp_path / "npy/train", "train_{item:03}", 16,
                      packed=False).parent
    write_runs(same / "test", "test_{item:03}", 4, packed=False)
    other = load_data(same, folders="pair", target="moved")
    assert len(data.frame) == len(other.frame) == 20
    assert columns_of(data)["path"] == columns_of(other)["path"]
    codes = {*found(data)}
    assert codes - {"no_label"} == {*found(other)} - {"no_label"}

    # 表の file_name には .npz の名前を書く
    root = write_runs(tmp_path / "table")
    (root / "metadata.csv").write_text("\n".join([
        "file_name,speed", *(
            f"run_{index:03}.npz,{index * 0.5}" for index in range(COUNT)
        )
    ]), "utf-8")
    data = load_data(root)
    assert data.frame["speed"].tolist() == [
        index * 0.5 for index in range(COUNT)
    ]
    assert data.frame["path"].iloc[7] == "run_007.npz/force"


def test_times(tmp_path: Path) -> None:
    """
    件ごとに時刻の数が違う .npz を, 時刻ごとに分けて読めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = tmp_path / "data"
    root.mkdir()
    for index in range(6):
        steps = 3 + index % 3
        held = np.arange(steps)[:, None, None] + np.ones((1, 4, 5)) * index
        np.savez(root / f"run_{index}.npz", force=held, moved=held * 2)
    with pytest.raises(ValueError, match="先頭の軸を時刻として分ける"):
        load_data(root)
    data = load_data(root, target="moved", split_frames=True)
    assert len(data.frame) == 24
    row = data.frame.iloc[5]
    assert row[["path", "target", "file", "frame"]].tolist() == [
        "run_1.npz/force[2]", "run_1.npz/moved[2]", "run_1", 2
    ]
    assert data.load_item(5)[0, 0, 0] == 3
    message = found(data)["array_kinds"]["message"]
    assert "1 つの .npz を 1 回の計算とし" in message
    x, y = exported(data, tmp_path / "out").arrays("train")
    np.testing.assert_array_equal(x * 2, y)


def test_complex_and_real(tmp_path: Path) -> None:
    """
    複素数の波と実数の材質を一緒に入れた .npz も, .npy を入れたフォルダと同じ値で読め
    ることを確認する関数. 同じ種類の中で混ざった件は, .npz の名前で伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    for index in range(COUNT):
        wave = rng.random((4, 5)) + 1j * rng.random((4, 5))
        held = {"wave": wave, "eps": rng.random((4, 5)), "out": wave * 2}
        place = tmp_path / "folders" / f"run_{index:03}"
        place.mkdir(parents=True)
        for kind, array in held.items():
            np.save(place / f"{kind}.npy", array)
        (tmp_path / "packs").mkdir(exist_ok=True)
        np.savez(tmp_path / "packs" / f"run_{index:03}.npz", **held)
    options = {"folders": "pair", "input": "wave", "target": "out"}
    packs, folders = (
        load_data(tmp_path / name, loader="array_folder", **options)
        for name in ("packs", "folders")
    )
    assert columns_of(packs) == columns_of(folders)
    assert np.array_equal(packs.load_item(3), folders.load_item(3))
    assert packs.source["paired_arrays"] == folders.source["paired_arrays"]

    held["wave"] = held["wave"].real
    np.savez(tmp_path / "packs" / "run_000.npz", **held)
    with pytest.raises(ValueError, match=r"run_000\.npz/wave は実数"):
        load_data(tmp_path / "packs", loader="array_folder", **options)


def test_question(tmp_path: Path) -> None:
    """
    求めたい配列を聞くための調べが, .npy を入れたフォルダと同じになることを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    guess = guess_kinds(write_runs(tmp_path / "npz"))
    same = guess_kinds(write_runs(tmp_path / "npy", packed=False))
    assert guess["readings"] == same["readings"] and guess["clear"]

    # 何も選ばなくても, 同じ配列を使う
    assert guess["files"] == COUNT
    assert guess["plain"] == {"names": ["force", "heat", "moved"],
                              "items": COUNT}


def test_broken(tmp_path: Path) -> None:
    """
    読めない .npz を黙って除かず, 名前と理由を伝えて止めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write_runs(tmp_path / "data")
    whole = (root / "run_004.npz").read_bytes()
    (root / "run_004.npz").write_bytes(whole[:200])
    with pytest.raises(ValueError, match="run_004.npz を読めません.*壊れた"):
        load_data(root)

    # 配列の名前が場所として使えないもの
    odd = tmp_path / "odd.npz"
    np.savez(odd, **{"a/b": np.ones(3), "vel.x": np.ones(3),
                     "../c": np.ones(3)})
    assert [path.relative_to(odd).as_posix()
            for path in array_paths(odd, each=True)] == ["a/b", "vel.x"]


def test_only_heads(tmp_path: Path, monkeypatch: Any) -> None:
    """
    1 つの .npz の頭を, 読み方を選ぶ間に何度も読み直さないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        pytest の差し替え

    Returns
    ----------
    None
    """
    from ml_eda import npzfiles

    root = write_runs(tmp_path / "data")
    opened = []
    read = npzfiles.read_header
    monkeypatch.setattr(npzfiles, "read_header",
                        lambda file: opened.append(1) or read(file))
    guess_kinds(root)
    check_place(root)
    assert len(opened) == COUNT * len(SHAPES)


@pytest.mark.parametrize("squeezed", [False, True])
def test_whole_is_read_directly(
    tmp_path: Path, monkeypatch: Any, squeezed: bool
) -> None:
    """
    配列を全て読むときは, どの型と並びでも元の値になり, 1 回ごとに待つ mmap を使わな
    いことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        pytest の差し替え
    squeezed: bool
        .npz を圧縮するか

    Returns
    ----------
    None
    """
    from ml_eda import npzfiles

    field = np.random.default_rng(0).random((3, 4, 5)) * 100
    held = {
        "plain": field.astype(np.float32), "turned": np.asfortranarray(field),
        "swapped": field.astype(">f8"), "wave": field + 1j * field[::-1],
        "mask": field > 50, "names": np.array([["a"], ["鋼"]]),
        "nothing": np.zeros((0, 4)), "single": np.array(2.5)
    }
    save = np.savez_compressed if squeezed else np.savez
    save(tmp_path / "run.npz", **held)

    # 一部だけを使うなら, 残りをメモリに置かない
    part = load_array(tmp_path / "run.npz/turned", "r")
    assert isinstance(part, np.memmap) is not squeezed
    assert np.array_equal(part[1], field[1])

    def refuse(*_: Any, **__: Any) -> None:
        raise AssertionError("全て読むのに mmap を使っています")

    monkeypatch.setattr(npzfiles.np, "memmap", refuse)
    for name, value in held.items():
        array = load_array(tmp_path / "run.npz" / name)
        assert array.dtype == value.dtype and array.shape == value.shape
        assert np.array_equal(array, value)

        # 書き換えても, 次に読む値は変わらない
        if array.size and name != "names":
            array[...] = 0
        assert np.array_equal(load_array(tmp_path / "run.npz" / name), value)


def test_values(tmp_path: Path) -> None:
    """
    1 件に 1 つの値 (計算の速さや入力データの名前) を一緒に入れた .npz では, その値が表の
    列になり, 正解にも使えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root, names = tmp_path / "data", ["steel", "copper"]
    root.mkdir()
    for index in range(COUNT):
        held = {"speed": np.float64(index * 0.5)} if index != 3 else {}
        np.savez(root / f"run_{index:03}.npz", force=np.ones((4, 5)) * index,
                 heat=np.ones((4, 5)), material=names[index % 2], **held)
    data = load_data(root)
    assert data.frame["material"].tolist() == names * (COUNT // 2)
    assert data.frame["speed"].isna().tolist() == [
        index == 3 for index in range(COUNT)
    ]
    message = found(data)["array_kinds"]["message"]
    assert "material、speed は 1 件に 1 つの値" in message
    reading = guess_kinds(root)["readings"][0]
    assert reading["values"] == ["material", "speed"]

    # 値を正解に選ぶ
    data = load_data(root, folders="pair", target="material")
    assert data.roles["target"] == "material"
    dataset = exported(data, tmp_path / "out", target="material",
                       task="classification")
    assert dataset.info["target"] == "material"

    # 名前で正解と分かる値は, 選ばなくても正解になる
    root = tmp_path / "labels"
    root.mkdir()
    for index in range(COUNT):
        np.savez(root / f"{index:03}.npz", x=np.ones((4, 5)) * index,
                 y=index % 3)
    data = load_data(root)
    assert data.roles["target"] == "y" and "target" not in data.frame
    assert data.frame["y"].tolist() == [index % 3 for index in range(COUNT)]
    assert guess_kinds(root) is None
