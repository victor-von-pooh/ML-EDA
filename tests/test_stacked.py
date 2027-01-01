"""
全ての件を 1 つにまとめた .npy を, 配列ごとに分けて置いたフォルダ (X.npy と y.npy,
力の force.npy と動いた量の moved.npy など) のテスト

置き方を変えても, 書き出した配列が同じ件の組のままかを確かめる. 1 つのファイルを 1
件として読めるフォルダの読み方が変わらないことも確かめる
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from ml_eda import (
    Data, export_dataset, guess_kinds, load_data, load_dataset, profile
)
from ml_eda.arrays import folder_pairs

# 種類ごとの値の大きさと, 1 件の形
SIZES = {"x": 1.0, "y": 0.01, "force": 1.0, "heat": 300.0, "moved": 0.01}
SHAPE = (4, 5)

# 学習用とテスト用の件の数と, 値の始まり (同じ値の件が両方に無いように離す)
SIDES = {"train": (12, 0), "test": (5, 50)}


def stack(name: str, count: int = 12, first: int = 0) -> np.ndarray:
    """
    番号の分かる, 全ての件をまとめた配列を作る関数

    Parameters
    ----------
    name: str
        種類の名前 (SIZES のキー)
    count: int = 12
        件の数
    first: int = 0
        先頭の件の番号

    Returns
    ----------
    values: np.ndarray
        形が (件の数, 4, 5) の配列. 値は (番号 + 1) x 種類の大きさ
    """
    numbers = (np.arange(count) + first + 1.0).reshape(-1, 1, 1)
    values = np.broadcast_to(numbers, (count, *SHAPE)) * SIZES[name]

    return values


def write(root: Path, arrays: dict[str, np.ndarray]) -> Path:
    """
    配列を, 名前の場所の .npy に書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    arrays: dict[str, np.ndarray]
        場所 (拡張子を除く) から配列

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    for name, values in arrays.items():
        place = root / f"{name}.npy"
        place.parent.mkdir(parents=True, exist_ok=True)
        np.save(place, values)

    return root


def messages(data: Data) -> dict[str, str]:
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


def exported(data: Data, folder: Path) -> Any:
    """
    分析の下書きで書き出して, 読み直す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    folder: Path
        書き出すフォルダ

    Returns
    ----------
    dataset: Any
        書き出したデータセット
    """
    export_dataset(data, {
        **profile(data)["items"]["recommended"], "item_steps": [],
        "split": {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0}
    }, folder)
    dataset = load_dataset(folder)

    return dataset


@pytest.mark.parametrize("place", [
    None, "{upper}_{side}", "{side}_{name}", "{side}/{upper}",
    "{side}/{side}_{name}"
])
def test_places(tmp_path: Path, place: Optional[str]) -> None:
    """
    入力と正解に分けた配列を, 設定を選ばずに読み, 学習用とテスト用に分けたものは
    つなぐことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    place: Optional[str]
        場所の形 (None なら, 分けていない X.npy と y.npy)

    Returns
    ----------
    None
    """
    arrays = {"X": stack("x"), "y": stack("y")} if place is None else {
        place.format(side=side, name=name,
                     upper="X" if name == "x" else name):
        stack(name, count, first)
        for side, (count, first) in SIDES.items() for name in ("x", "y")
    }
    data = load_data(write(tmp_path / "data", arrays))
    total = 12 if place is None else 17
    assert len(data.frame) == total
    texts = messages(data)
    assert ("merged_splits" in texts) == (place is not None)
    assert data.source.get("folder_split") == (None if place is None else {
        "column": "folder_split", "counts": {"test": 5, "train": 12}
    })
    if place is not None:
        # 元の分け方のとおりに書き出せる
        [draft] = profile(data)["splits"]
        export_dataset(data, {
            **profile(data)["items"]["recommended"], "item_steps": [],
            "split": draft["split"]
        }, tmp_path / "divided")
        tested = load_dataset(tmp_path / "divided").arrays("test")[0]
        assert (tested.min(), tested.max()) == (51, 55)
    assert "先頭の軸の番号が同じものを 1 件にまとめて" in texts["array_kinds"]

    # 同じ件の組のまま届く
    held = exported(data, tmp_path / "out")
    sides = [held.arrays(side) for side in ("train", "valid", "test")]
    assert sum(len(inputs) for inputs, _ in sides) == total
    assert all(np.allclose(truth, inputs * SIZES["y"])
               for inputs, truth in sides)
    options = held.info["source"]["options"]
    assert options["folders"] == "stacked" and options["target"] == "y"


def test_new_folders(tmp_path: Path) -> None:
    """
    学習のときの設定で, 正解の無い新しいフォルダも読めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    options = {"folders": "stacked", "input": "X", "target": "y"}
    alone = load_data(write(tmp_path / "alone", {"X": stack("x", 3)}),
                      "array_folder", **options)
    assert alone.frame["path"].tolist() == [f"X.npy[{i}]" for i in range(3)]
    assert "target" not in alone.frame

    # 正解が一部の側にだけあれば, 無い件は欠損
    partly = load_data(write(tmp_path / "partly", {
        "train/X": stack("x"), "train/y": stack("y"),
        "test/X": stack("x", 5, 50)
    }), "array_folder", **options)
    lost = partly.frame["target"].isna()
    assert lost.sum() == 5
    assert partly.frame.loc[lost, "path"].str.startswith("test/").all()


def test_items_after_stacks(tmp_path: Path) -> None:
    """
    まとめた配列で学習したときの設定のまま, 1 件ずつのファイルに分けた新しいデータ
    も読めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    options = {"folders": "stacked", "input": "force", "target": "moved"}
    for place in ("{name}/{index:03}", "run_{index:03}/{name}",
                  "{index:03}_{name}"):
        root = write(tmp_path / place.replace("/", "-"), {
            place.format(name=name, index=index): stack(name)[index]
            for name in ("force", "heat") for index in range(3)
        })
        frame = load_data(root, "array_folder", **options).frame
        assert len(frame) == 3 and "force" in frame["path"][0]
        assert "heat" in frame["heat"][0] and "target" not in frame

    # 入力だけの, 番号を名前にしたファイル
    alone = write(tmp_path / "alone", {
        f"{index:03}": stack("force")[index] for index in range(3)
    })
    data = load_data(alone, "array_folder", **options)
    assert data.frame["path"].tolist() == ["000.npy", "001.npy", "002.npy"]
    assert data.load_item(0).shape == (1, *SHAPE)

    # 入力の配列が無ければ, 今ある名前を伝えて止まる
    lost = write(tmp_path / "lost", {"moved": stack("moved")})
    with pytest.raises(ValueError, match="「force」の配列がありません"):
        load_data(lost, "array_folder", **options)
    options.pop("input")
    with pytest.raises(ValueError, match="moved のほかに配列がありません"):
        load_data(lost, "array_folder", **options)


def test_three_kinds(tmp_path: Path) -> None:
    """
    3 種類の配列は, 今までどおりに読めるなら設定を選ぶまで読み方を変えず, 選べば残
    りも入力データになることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    names = ("force", "heat", "moved")
    root = write(tmp_path / "data", {name: stack(name) for name in names})
    plain = load_data(root)
    assert len(plain.frame) == 3
    assert "「まとめた配列」" in messages(plain)["pairable_files"]
    guess = guess_kinds(root)
    assert guess["readings"] == [{
        "names": [*names], "main": "force", "target": None, "items": 12,
        "options": {"folders": "stacked"}
    }]

    data = load_data(root, "array_folder", **guess["readings"][0]["options"],
                     target="moved")
    assert len(data.frame) == 12
    held = exported(data, tmp_path / "out")
    parts, truth = held.materials("train"), held.arrays("train")[1]
    assert [*parts] == ["x", "heat"]
    assert np.allclose(parts["heat"], parts["x"][:, 0] * SIZES["heat"])
    assert np.allclose(truth, parts["x"] * SIZES["moved"])
    [record] = held.info["source"]["paired_arrays"]
    assert record["layout"] == "array" and record["count"] == 12


@pytest.mark.parametrize("waves", [False, True])
def test_series_are_asked(tmp_path: Path, waves: bool) -> None:
    """
    件数 x 長さの波形をまとめた配列は, 選ばなければ 1 つのファイルを 1 件として読
    み, まとめた配列としての読み方も伝えることを確認する関数

    値の大きさが違うだけでは, 明るさの違う画像を 1 枚ずつ置いたものと区別できない
    ので, どちらとも決めない. 複素数と実数が混ざれば, 1 件ずつには読めないので決め
    る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    waves: bool
        受けた波だけを複素数にするか

    Returns
    ----------
    None
    """
    arrays = {name: stack(size)[:, 0] for name, size in (
        ("sent", "force"), ("path", "heat"), ("got", "moved")
    )}
    if waves:
        arrays["got"] = arrays["got"] * (1 + 2j)
    root = write(tmp_path / "waves", arrays)
    guess = guess_kinds(root)
    [reading] = guess["readings"]
    assert {*reading["names"]} == {*arrays} and "plain" not in guess
    assert (reading["items"], guess["clear"]) == (12, waves)
    if waves:
        with pytest.raises(ValueError, match="「まとめた配列」にすると、12 件"):
            load_data(root)
    else:
        data = load_data(root)
        assert len(data.frame) == 3
        assert "12 件として読めます" in messages(data)["pairable_files"]
    held = exported(load_data(root, "array_folder", **{
        **reading["options"], "input": "sent", "target": "got"
    }), tmp_path / "out")
    sent, got = held.materials("train")["x"], held.arrays("train")[1]
    assert got.shape[1:] == (1, 5)
    assert np.allclose(got, sent * SIZES["moved"] * (1 + 2j * waves))


def test_single_values_are_not_series(tmp_path: Path) -> None:
    """
    1 件に 1 つの値だけの配列は, 波形をまとめた配列とみなさないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write(tmp_path / "values", {
        name: stack("x")[:, 0, :1] for name in ("speed", "load")
    })
    assert guess_kinds(root) is None


@pytest.mark.parametrize("wide", [False, True])
def test_values(tmp_path: Path, wide: bool) -> None:
    """
    1 件に 1 つの値の配列は表の列になり, 正解にも使えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    wide: bool
        形を (件数, 1) にするか

    Returns
    ----------
    None
    """
    strength = np.arange(12) * 0.5 + 1
    data = load_data(write(tmp_path / "data", {
        "X": stack("x"), "y": strength[:, None] if wide else strength,
        "run": np.arange(12) // 3, "grid": np.zeros((20, 2))
    }))
    assert data.frame["y"].tolist() == strength.tolist()
    assert data.frame["run"].tolist() == [i // 3 for i in range(12)]
    assert "grid.npy" in messages(data)["unpaired_files"]
    held = exported(data, tmp_path / "out")
    inputs, truth = held.arrays("train")
    assert np.allclose(truth, (inputs[:, 0, 0, 0] - 1) * 0.5 + 1)


@pytest.mark.parametrize("options", [{}, {"folders": "stacked"}])
@pytest.mark.parametrize("kind", ["U", "S", "wide"])
def test_words(tmp_path: Path, kind: str, options: dict) -> None:
    """
    1 件に 1 つの文字の配列は, 1 つの .npz に入れたときと同じく表の列になり, 正解に
    も使えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        文字の型 (wide は, 形を (件数, 1) にしたもの)
    options: dict
        読み込みの設定 (選ばなくても読める)

    Returns
    ----------
    None
    """
    states = np.array(["laminar", "turbulent"] * 6)
    given = states.astype("S") if kind == "S" else (
        states[:, None] if kind == "wide" else states
    )
    root = write(tmp_path / "data", {
        "X": stack("x"), "y": given,
        "case": np.array([f"pipe {index // 3}" for index in range(12)])
    })
    data = load_data(root, "array_folder", **options)
    assert data.frame["y"].tolist() == states.tolist()
    assert data.frame["case"].tolist() == [f"pipe {i // 3}" for i in range(12)]
    dataset = exported(data, tmp_path / "out")
    inputs, truth = dataset.arrays("train")
    names = dataset.info["classes"]
    assert [names[index] for index in truth] == [
        states[round(float(value)) - 1] for value in inputs[:, 0, 0, 0]
    ]


def test_unread_arrays(tmp_path: Path) -> None:
    """
    読めない型の配列は, 入力と正解でなければ除いて伝え, 入力か正解なら, 読み方を選
    ばせる前に本当の理由を伝えて止まることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    objects = np.array([{"mesh": index} for index in range(12)], dtype=object)
    pairs = np.array([["steel", "copper"]] * 12)
    data = load_data(write(tmp_path / "beside", {
        "X": stack("x"), "y": stack("y"), "about": objects, "metals": pairs
    }))
    assert len(data.frame) == 12
    assert not {"about", "metals"} & {*data.frame.columns}
    assert "about、metals は、読めない型" in messages(data)["skipped_arrays"]
    kinds = write(tmp_path / "kinds", {
        **{name: stack(name) for name in ("force", "heat", "moved")},
        "about": objects, "metal": pairs[:, 0]
    })
    [guess] = guess_kinds(kinds)["readings"]
    assert guess["names"] == ["force", "heat", "moved"]
    assert load_data(kinds, target="moved").frame["metal"].nunique() == 1
    for name in ("X", "y"):
        root = write(tmp_path / f"no_{name}", {
            "X": stack("x"), "y": stack("y"), name: objects
        })
        with pytest.raises(ValueError, match=f"^{name}.npy は Python のオブ"):
            load_data(root)


@pytest.mark.parametrize("unread", [
    np.array([{"mesh": index} for index in range(12)], dtype=object),
    np.array("mm")
], ids=["objects", "word"])
def test_unread_beside_alike(tmp_path: Path, unread: np.ndarray) -> None:
    """
    同じ形の配列だけのフォルダに, 件の説明や単位を入れた読めない型の配列が混ざって
    も, 残りをまとめた配列として読み, 除いた名前を伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    unread: np.ndarray
        読めない型の配列

    Returns
    ----------
    None
    """
    kinds = {name: stack(name) for name in ("force", "heat", "moved")}
    root = write(tmp_path / "kinds", {**kinds, "about": unread})
    guess = guess_kinds(root)
    assert guess["plain"] == {"names": sorted(kinds), "items": 12}
    assert guess["readings"][0]["options"] == {"folders": "stacked"}
    data = load_data(root, target="moved")
    assert len(data.frame) == 12
    assert data.source["array_kinds"]["names"] == sorted(kinds)
    assert "about は、読めない型" in messages(data)["skipped_arrays"]

    # 1 件ずつの画像か, まとめた配列か決まらなければ, 読めない理由を伝えるまま
    for name, held in (
        ("flat", {"cat": np.ones((6, 7)), "dog": np.ones((6, 7))}),
        ("lone", {"heat": stack("heat")})
    ):
        root = write(tmp_path / name, {**held, "about": unread})
        assert guess_kinds(root) is None
        with pytest.raises(ValueError, match="^about.npy は"):
            load_data(root, "array_folder")


def test_only_inputs(tmp_path: Path) -> None:
    """
    入力だけを学習用とテスト用に分けたデータでは, 選べる配列を空のまま並べず, 正解
    の足し方を伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = load_data(write(tmp_path / "data", {
        f"x_{side}": stack("x", *where) for side, where in SIDES.items()
    }))
    told = messages(data)["no_target_array"]
    assert "入力の配列 x と組になる、同じ件数の正解の配列がありません" in told
    assert "選べる配列" not in told and "入力と同じ置き方で" in told


def test_values_beside_items(tmp_path: Path) -> None:
    """
    番号の付いた 1 件ずつのファイルの横に, 件ごとの値を並べた 1 つのファイルを置い
    たフォルダを, まとめた配列と取り違えないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write(tmp_path / "data", {
        **{f"{index:03}": stack("x")[index] for index in range(12)},
        "labels": np.arange(12) % 3
    })
    with pytest.raises(ValueError, match="件ごとに大きさが違います"):
        load_data(root, "array_folder")


def test_other_folders_are_kept(tmp_path: Path) -> None:
    """
    1 件ずつのファイル, 長さの違う計算, 決めた設定の読み方は変わらないことを確認す
    る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    items = write(tmp_path / "items", {
        f"{index:03}": stack("x") for index in range(5)
    })
    assert load_data(items).frame["path"].tolist() == [
        f"{index:03}.npy" for index in range(5)
    ]
    assert guess_kinds(items) is None

    # 入力と正解を同じ名前で置いた 1 件ずつのファイル
    pairs = write(tmp_path / "pairs", {
        f"{side}/{index}": stack(name)[index]
        for side, name in (("inputs", "x"), ("targets", "y"))
        for index in range(5)
    })
    assert len(load_data(pairs).frame) == 5

    # 時刻の数が違う計算は, 時刻で分ける設定を勧めたまま
    runs = write(tmp_path / "runs", {"wing": stack("x", 12),
                                     "tail": stack("x", 15)})
    with pytest.raises(ValueError, match="先頭の軸を時刻として分ける"):
        load_data(runs)
    assert len(load_data(runs, "array_folder",
                         split_frames=True).frame) == 27

    # クラスのフォルダと決めてあれば, まとめた配列を選ぶように伝える
    both = write(tmp_path / "both", {"X": stack("x"), "y": stack("y")})
    with pytest.raises(ValueError, match="「まとめた配列」にしてください"):
        load_data(both, "array_folder", folders="class")


def spread(names: str, first: int = 20, step: int = 3) -> dict:
    """
    先頭の軸の長さが同じで, 残りの長さが名前ごとに違う配列を作る関数

    Parameters
    ----------
    names: str
        空白で区切った名前
    first: int = 20
        先頭の軸の長さ
    step: int = 3
        長さの違い

    Returns
    ----------
    arrays: dict
        名前から配列
    """
    arrays = {
        name: np.arange(first * (30 + step * index), dtype="float32").reshape(
            first, -1
        ) for index, name in enumerate(names.split())
    }

    return arrays


@pytest.mark.parametrize("arrays", [
    spread("train/apple train/cloud test/ember test/lemon"),
    spread("walk run jump turn", 3)
], ids=["sides", "short"])
def test_few_uneven_items_are_not_guessed(
    tmp_path: Path, arrays: dict
) -> None:
    """
    長さの違う配列が少しだけで, まとめた配列かもしれないときは, 黙って読まずに, 1 件
    ずつの読み方の選び方を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    arrays: dict
        場所から配列

    Returns
    ----------
    None
    """
    root = write(tmp_path / "mels", arrays)
    with pytest.raises(ValueError, match="件ごとに大きさが違います") as error:
        load_data(root)
    assert "「まとめた配列」にすると、20 件" not in str(error.value)
    assert "「クラス」にすると、長さをそろえて読めます" in str(error.value)
    assert guess_kinds(root) is None
    assert len(load_data(root, "array_folder",
                         folders="class").frame) == len(arrays)

    # 長さをそろえてあれば, 設定を選ばなくても 1 件ずつ読む
    even = write(tmp_path / "even", {
        name: values[:, :30] for name, values in arrays.items()
    })
    assert len(load_data(even).frame) == len(arrays)


def test_uneven_items_are_read_one_by_one(tmp_path: Path) -> None:
    """
    長さの違うスペクトログラム (周波数 x 時刻) の先頭の軸を件とみなさず, 1 件ずつ読
    み, まとめた配列の読み方も伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write(tmp_path / "mels", spread(
        "apple cloud ember lemon maple ocean piano river stone"
    ))
    data = load_data(root)
    assert len(data.frame) == 9
    assert data.source["arrays"]["input"]["shape"] == [1, 20, 54]
    assert "「まとめた配列」にすると、20 件" in messages(data)["pairable_files"]
    guess = guess_kinds(root)
    assert guess is not None and "plain" not in guess
    assert (guess["clear"], guess["unsure"]) == (False, True)

    # まとめた配列なら, 設定で選んで読める
    assert len(load_data(root, "array_folder", folders="stacked").frame) == 20


@pytest.mark.parametrize(("names", "severity"), [
    ("apple cloud ember", "info"), ("apple cloud ember lemon", "warning")
])
def test_unsure_stacks_are_told(
    tmp_path: Path, names: str, severity: str
) -> None:
    """
    まとめた配列とも 1 件ずつのファイルとも読める, 種類の少ないフォルダでは, 読み方
    を変えずに, どちらで読んだかと選び直し方を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    names: str
        空白で区切った名前
    severity: str
        気付きの強さ

    Returns
    ----------
    None
    """
    root = write(tmp_path / "few", spread(names))
    data = load_data(root)
    assert len(data.frame) == 20
    found = next(item for item in profile(data)["findings"]
                 if item["code"] == "stacked_unsure")
    count = len(names.split())
    assert found["severity"] == severity
    assert "20 件としました" in found["message"]
    assert f"1 つのファイルが 1 件 (全部で {count} 件)" in found["message"]
    assert "「フォルダの分け方」を「クラス」に" in found["message"]
    guess = guess_kinds(root)
    assert guess is not None and guess["unsure"] and guess["clear"]

    # 設定で選んでいれば伝えない
    chosen = load_data(root, "array_folder", folders="stacked")
    assert "stacked_unsure" not in messages(chosen)

    # 伝えたとおりに選ぶか, そろえる長さを書けば, 1 件ずつ読む
    for options in ({"folders": "class"}, {"item_length": 30}):
        single = load_data(root, "array_folder", **options)
        assert len(single.frame) == count


@pytest.mark.parametrize("arrays", [
    {name: np.ones((12, 30 + 10 * (index % 3)))
     for index, name in enumerate("abcdefghij")},
    {"X": stack("x")[:, 0], **spread("b c d e f g h i j", 12)},
    {"force": stack("x"), "moved": np.stack([stack("y")] * 2, -1)},
    {f"{side}/{name}": values[:count]
     for side, count in (("train", 12), ("test", 5))
     for name, values in spread("apple cloud").items()}
], ids=["alike", "named", "axes", "sides"])
def test_sure_stacks_are_kept(tmp_path: Path, arrays: dict) -> None:
    """
    幅のそろった種類が多いもの, 入力の名前があるもの, 軸の数が違うもの, 学習用とテス
    ト用に同じ名前があるものは, 注意を出さずにまとめた配列として読むことを確かめる関
    数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    arrays: dict
        場所から配列

    Returns
    ----------
    None
    """
    root = write(tmp_path / "stacks", arrays)
    data = load_data(root)
    assert len(data.frame) == (17 if "train/apple" in arrays else 12)
    assert "stacked_unsure" not in messages(data)
    guess = guess_kinds(root)
    assert guess is not None and "unsure" not in guess


@pytest.mark.parametrize("options", [{}, {"folders": "stacked"}])
def test_not_times(tmp_path: Path, options: dict) -> None:
    """
    1 つのファイルを 1 件とする組を聞かれたら, まとめた配列だと伝えて止まることを
    確認する関数

    学習用とテスト用の件の数の違いを, 時刻の数の違う計算と取り違えないため

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    options: dict
        読み込みの設定

    Returns
    ----------
    None
    """
    root = write(tmp_path, {
        f"{side}/{name}": stack(name, count, first)
        for side, (count, first) in SIDES.items() for name in ("x", "y")
    })
    with pytest.raises(ValueError, match="まとめた配列を置いたフォルダ"):
        folder_pairs(root, None, options)


def test_faults(tmp_path: Path) -> None:
    """
    件の数が違う入力と正解, 件の無い配列, 置き方の合わないフォルダは, 直し方を伝え
    て止まることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    uneven = write(tmp_path / "uneven", {"X": stack("x"),
                                         "y": stack("y", 11)})
    with pytest.raises(ValueError, match="12 件、正解の配列 y.npy は 11 件"):
        load_data(uneven)
    empty = write(tmp_path / "empty", {"X": stack("x", 0),
                                       "y": stack("y", 0)})
    with pytest.raises(ValueError, match="件がありません"):
        load_data(empty)
    with pytest.raises(ValueError, match="pair_file、stacked のどれか"):
        load_data(uneven, "array_folder", folders="stack")
    deep = write(tmp_path / "deep", {"a/force": stack("force"),
                                     "a/moved": stack("moved")})
    with pytest.raises(ValueError, match="置き方に合いません"):
        load_data(deep, "array_folder", folders="stacked")
