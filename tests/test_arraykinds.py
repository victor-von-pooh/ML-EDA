"""
1 件に 2 種類以上の配列を使うフォルダ (力, 温度, 形から, 動いた量を求める計算など)
のテスト

置き方を変えても, 書き出した配列が同じ件の組のままかを確かめる. 種類と件を取り違え
たときに気付きで分かり, 設定 1 つで直せることと, 選ばなければ今までどおり読むことも
確かめる
"""
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from ml_eda import (
    Data, export_dataset, guess_kinds, load_data, load_dataset, preview_items,
    profile
)
from ml_eda.arraykinds import is_series

# 件の数
COUNT = 20

# 種類ごとの値の大きさと, 1 件の形
SIZES = {"force": 0.05, "heat": 1.0, "moved": 0.002, "shape": 0.5}
SHAPES = {"force": (4, 5), "heat": (4, 5), "moved": (4, 5), "shape": (4, 5)}

# 置き方ごとの場所の形
LAYOUTS = {
    "kinds": "{kind}/{item:03}", "items": "run_{item:03}/{kind}",
    "names": "{item:03}_{kind}", "inner": "all/{kind}/{item:03}",
    "numbers": "{kind}/{kind}_{item:03}",
}

# 予測するものを決めない書き出し
SPLIT = {"split": {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0}}


def write_kinds(
    root: Path, layout: str, items: Any = COUNT, skipped: tuple = (),
    shapes: Optional[dict] = None
) -> Path:
    """
    種類ごとに大きさの違う, 番号の分かる配列を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    layout: str
        場所の形
    items: Any = COUNT
        件の数か, 件の名前の並び
    skipped: tuple = ()
        書かない (件の番号, 種類)
    shapes: Optional[dict] = None
        種類ごとの 1 件の形 (None なら SHAPES)

    Returns
    ----------
    root: Path
        書いたフォルダ. 値は (番号 + 1) x 種類の大きさ
    """
    names = range(items) if isinstance(items, int) else items
    for index, item in enumerate(names):
        for kind, shape in (shapes or SHAPES).items():
            if (index, kind) in skipped:
                continue
            place = root / f"{layout.format(kind=kind, item=item)}.npy"
            place.parent.mkdir(parents=True, exist_ok=True)
            np.save(place, np.full(shape, (index + 1) * SIZES[kind],
                                   dtype=np.float64))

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
    recipe = {**profile(data)["items"]["recommended"], **SPLIT,
              "item_steps": [], **more}
    export_dataset(data, recipe, folder)
    dataset = load_dataset(folder)

    return dataset


@pytest.mark.parametrize("layout", LAYOUTS)
def test_layouts(tmp_path: Path, layout: str) -> None:
    """
    3 つの置き方のどれでも, 同じ件の配列がそろい, 正解に選んだ種類が正解の配列にな
    ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        LAYOUTS のキー

    Returns
    ----------
    None
    """
    root = write_kinds(tmp_path / "data", LAYOUTS[layout])
    data = load_data(root, "array_folder", folders="pair", target="moved")
    assert len(data.frame) == COUNT and "label" not in data.frame
    assert data.source["arrays"]["input"]["name"] == "force"
    assert [item["name"] for item in data.source["paired_arrays"]] == [
        "heat", "shape"
    ]
    told = found(data)
    assert "20 件として" in told["array_kinds"]["message"]
    assert "正解は moved です" in told["array_kinds"]["message"]
    assert not {"array_kinds_swapped", "no_target_array",
                "pairable_files"} & {*told}

    # どの入力データも同じ件の値で, 正解も同じ件のもの
    dataset = exported(data, tmp_path / "out")
    parts = dataset.materials("train")
    truth = dataset.arrays("train")[1]
    assert {name: value.shape[1:] for name, value in parts.items()} == {
        "x": (1, 4, 5), "heat": (4, 5), "shape": (4, 5)
    }
    numbers = parts["x"][:, 0, 0, 0] / SIZES["force"]
    for name, value in (("heat", parts["heat"]), ("shape", parts["shape"]),
                        ("moved", truth[:, 0])):
        np.testing.assert_allclose(value[:, 0, 0] / SIZES[name], numbers,
                                   rtol=1e-5)

    # 新しいデータは, 正解が無くても, 違う置き方でも, 同じ種類を入力にする
    options = dataset.info["source"]["options"]
    assert options == {"folders": "pair", "input": "force",
                       "target": "moved"}
    for other in LAYOUTS.values():
        fresh = write_kinds(tmp_path / other.replace("/", "-"), other, 3, (
            *((index, "moved") for index in range(3)),
        ))
        given = load_data(fresh, "array_folder", **options)
        assert len(given.frame) == 3 and "target" not in given.frame
        assert given.load_item(1)[0, 0, 0] == pytest.approx(0.1)
        assert "force" in given.frame["path"].iloc[0]
        assert given.source["array_choice"]["absent"] == "moved"


def test_without_choice(tmp_path: Path) -> None:
    """
    組を選ばなければ, 今までどおり 1 つずつ別の件として読み, 組の選び方を伝えること
    を確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for layout in ("kinds", "items", "names"):
        root = write_kinds(tmp_path / layout, LAYOUTS[layout])
        data = load_data(root)
        plain = load_data(root, folders="class")
        assert data.frame.equals(plain.frame) and data.roles == plain.roles
        assert len(data.frame) == COUNT * len(SIZES)
        assert ("label" in data.frame) == (layout != "names")
        assert not {"array_kinds", "paired_arrays"} & {*data.source}
        told = found(data)["pairable_files"]
        assert told["severity"] == "info"
        assert "「force」「heat」「moved」「shape」" in told["message"]
        assert "20 組" in told["message"] and "「組」" in told["message"]
        assert "pairable_files" not in found(plain)

    # 計算ごとのフォルダに時刻が並ぶだけのデータには, 組を勧めない
    root = write_kinds(tmp_path / "runs", "{kind}/{item:03}", 4)
    for index, kind in enumerate(SIZES):
        (root / kind).rename(root / f"run{index}")
    assert "pairable_files" not in found(load_data(root))

    # クラスの名前らしいフォルダが 3 つまでなら, 名前の変え方と一緒に伝える
    root = write_kinds(tmp_path / "two", "{kind}/{item:03}", 4, shapes={
        "heat": (4, 5), "shape": (4, 5)
    })
    data = load_data(root)
    assert sorted(set(data.frame["label"])) == ["heat", "shape"]
    message = found(data)["pairable_files"]["message"]
    assert "inputs" in message and "「組」" in message


def test_choose_kinds(tmp_path: Path) -> None:
    """
    入力と正解の種類の決め方と, 選べない組み合わせを止めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 正解を選ばなければ, 入力のほかは全て組の配列で, 正解にも使える
    root = write_kinds(tmp_path / "four", LAYOUTS["kinds"])
    data = load_data(root, "array_folder", folders="pair")
    assert "target" not in data.frame and "target" not in data.roles
    told = found(data)["no_target_array"]
    assert told["severity"] == "info" and "heat、moved、shape" in (
        told["message"]
    )
    dataset = exported(data, tmp_path / "out", task="none")
    assert [*dataset.materials("train")] == ["x", "heat", "moved", "shape"]
    assert dataset.info["source"]["options"] == {"folders": "pair",
                                                 "input": "force"}
    names = profile(data)["items"]
    assert names["candidates"] == ["force", "heat", "moved", "shape"]
    assert names["value_columns"] == [] and names["groups"] == []

    # 組の列は, 1 つの値の目的変数にできない
    with pytest.raises(ValueError, match="「正解の配列」で選んで"):
        exported(data, tmp_path / "bad", task="classification", target="moved")

    # 名前で分かる入力と正解
    named = write_kinds(tmp_path / "named", LAYOUTS["items"])
    for index in range(COUNT):
        (named / f"run_{index:03}/heat.npy").rename(
            named / f"run_{index:03}/input.npy"
        )
        (named / f"run_{index:03}/force.npy").rename(
            named / f"run_{index:03}/output.npy"
        )
    arrays = load_data(named, "array_folder", folders="pair").source["arrays"]
    assert (arrays["input"]["name"], arrays["target"]["name"]) == (
        "input", "output"
    )

    # 残りが 1 つだけなら正解とみなす. 設定にある正解が無ければ, みなさない
    two = write_kinds(tmp_path / "two", LAYOUTS["names"], shapes={
        "force": (4, 5), "heat": (3,)
    })
    data = load_data(two, "array_folder", folders="pair")
    assert data.source["arrays"]["target"]["name"] == "heat"
    data = load_data(two, "array_folder", folders="pair", target="moved")
    assert data.source["arrays"]["target"] is None
    assert [item["name"] for item in data.source["paired_arrays"]] == ["heat"]

    for options, words in (
        ({"input": "moved", "target": "moved"}, "同じ配列 moved"),
        ({"input": "speed"}, "「speed」の配列がありません"),
        ({"folders": "group"}, "class、pair、pair_folder、pair_file"),
    ):
        with pytest.raises(ValueError, match=words):
            load_data(root, "array_folder", **{"folders": "pair", **options})
    with pytest.raises(ValueError, match="フォルダごとに種類が違う"):
        load_data(two, "array_folder", folders="pair_folder")
    with pytest.raises(ValueError, match="どの force とも組になりません"):
        load_data(write_kinds(tmp_path / "apart", LAYOUTS["kinds"], skipped=(
            *((index, "moved") for index in range(COUNT - 1)),
            (COUNT - 1, "force")
        )), "array_folder", folders="pair", target="moved")


@pytest.mark.parametrize("layout,wrong,right", [
    ("{kind}/{item}", "pair_file", "pair_folder"),
    ("{item}/{kind}", "pair_folder", "pair_file")
])
def test_swapped(
    tmp_path: Path, layout: str, wrong: str, right: str
) -> None:
    """
    種類と件を取り違えて読んだときに気付きで分かり, 伝えた設定 1 つで直せることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        場所の形
    wrong: str
        取り違える読み方の設定
    right: str
        正しく読む設定

    Returns
    ----------
    None
    """
    # 計算の名前が言葉でも, 種類どうしで値の大きさが違えば見分ける. 入れ替えても
    # 読めることは伝える
    runs = ("alpha", "beta", "gamma")
    root = write_kinds(tmp_path / "sizes", layout, runs)
    data = load_data(root, "array_folder", folders="pair")
    assert data.source["array_kinds"]["names"] == [*sorted(SIZES)]
    assert len(data.frame) == 3
    assert found(data)["array_kinds_swapped"]["severity"] == "info"

    # 値からも決まらなければ, 件の多い読み方にする. この例では取り違え
    flat = tmp_path / "flat"
    for name in SIZES:
        for run in runs:
            place = flat / f"{layout.format(kind=name, item=run)}.npy"
            place.parent.mkdir(parents=True, exist_ok=True)
            np.save(place, np.random.default_rng(0).normal(size=(4, 5)))
    data = load_data(flat, "array_folder", folders="pair")
    assert data.source["array_kinds"]["names"] == [*runs]
    told = found(data)
    assert "4 件として" in told["array_kinds"]["message"]
    assert "alpha、beta、gamma" in told["array_kinds"]["message"]
    swapped = told["array_kinds_swapped"]
    assert swapped["severity"] == "warning"
    assert "取り違えて" in swapped["message"] and "3 件として" in (
        swapped["message"]
    )
    shown = {"pair_file": "組 (ファイル名ごとに種類が違う)",
             "pair_folder": "組 (フォルダごとに種類が違う)"}
    assert f"「{shown[right]}」" in swapped["message"]

    # 伝えたとおりに直すと, 正しく読めて, もう聞かない
    data = load_data(flat, "array_folder", folders=right)
    assert data.source["array_kinds"]["names"] == [*sorted(SIZES)]
    assert len(data.frame) == 3 and "array_kinds_swapped" not in found(data)
    data = load_data(flat, "array_folder", folders=wrong)
    assert len(data.frame) == 4 and "array_kinds_swapped" not in found(data)

    # 入力の種類の名前を選んでも直る. 推論は, この名前で新しいデータを読む
    data = load_data(flat, "array_folder", folders="pair", input="heat")
    assert data.source["array_kinds"]["main"] == "heat"
    assert len(data.frame) == 3 and "array_kinds_swapped" not in found(data)


def test_conditions(tmp_path: Path) -> None:
    """
    条件のフォルダの下に種類のフォルダがあるときに, 条件を列 label に入れ, 取り違え
    を入力の種類の名前で直せることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for order in ("{top}/{{kind}}/{{item}}", "{{kind}}/{top}/{{item}}"):
        root = tmp_path / order[:3].strip("{}")
        for top in ("cold", "hot", "mild"):
            write_kinds(root, order.format(top=top), 4)
        data = load_data(root, "array_folder", folders="pair",
                         target="moved")
        assert len(data.frame) == 12
        assert data.source["array_kinds"]["names"] == [*sorted(SIZES)]
        assert sorted(set(data.frame["label"])) == ["cold", "hot", "mild"]
        assert profile(data)["items"]["groups"] == ["label"]

    # 種類の名前と値から決まらなければ, 入力の種類の名前で選び直す
    root = tmp_path / "same"
    for top in ("cold", "hot", "mild", "warm"):
        for kind in ("u", "v"):
            (root / top / kind).mkdir(parents=True)
            for index in range(3):
                np.save(root / f"{top}/{kind}/{index}.npy", np.ones((4, 5)))
    data = load_data(root, "array_folder", folders="pair")
    told = found(data)
    assert len(data.frame) == 12 or "「入力の配列」を「u」" in (
        told["array_kinds_swapped"]["message"]
    )
    data = load_data(root, "array_folder", folders="pair", input="u")
    assert len(data.frame) == 12
    assert "array_kinds_swapped" not in found(data)


def test_missing(tmp_path: Path) -> None:
    """
    配列の足りない件を, 画像と音の組と同じように伝え, 行を除けば残りを書き出せるこ
    とを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write_kinds(tmp_path / "data", LAYOUTS["kinds"], skipped=(
        (1, "heat"), (0, "moved"), (4, "moved"), (5, "force")
    ))
    (root / "memo").mkdir()
    np.save(root / "memo/last_note.npy", np.zeros(3))
    data = load_data(root, "array_folder", folders="pair", target="moved")
    assert len(data.frame) == COUNT - 1
    assert data.frame["target"].isna().sum() == 2
    assert data.frame["target_mean"].isna().sum() == 2
    messages = [item["message"] for item in profile(data)["findings"]
                if item["severity"] == "warning"]
    for words in (
        "force の配列 1 件に、組になる配列 heat がありません (例: "
        "force/001.npy)",
        "force の配列 2 件に、正解にした配列 moved がありません (例: "
        "force/000.npy、force/004.npy)",
        "配列 heat のうち 1 個は、組になる force の配列が無い",
        "正解にした配列 moved のうち 1 個は",
        "配列 1 個は、組の置き方に合わない"
    ):
        assert any(words in text for text in messages), words

    # 下書きは, 足りない行を除く. 除かなければ, 除き方を伝えて止める
    dataset = exported(data, tmp_path / "out")
    assert sum(len(dataset.frames[name]) for name in dataset.frames) == 16
    with pytest.raises(ValueError, match="列 heat に空の行があります"):
        exported(data, tmp_path / "bad", steps=[])

    # 正解だけが足りない件は, 前と後の様子でも使わない
    recipe = profile(data)["items"]["recommended"]
    shown = preview_items(data, {**recipe, **SPLIT}, 3)["items"]
    assert len(shown) == 3 and all(item["label"] for item in shown)

    # 正解にした種類は, 正解を使わない書き出しには入らない
    made = tmp_path / "none"
    notes = export_dataset(data, {
        **SPLIT, "task": "none", "steps": recipe["steps"],
        "materials": recipe["materials"]
    }, made)["notes"]
    assert any("正解にした配列 moved は書き出しません" in note
               for note in notes)


def test_times(tmp_path: Path) -> None:
    """
    時刻を並べた計算を時刻ごとに分けるときに, 相手の配列も同じ時刻で分け, 時刻で変わ
    らない配列は全ての時刻で同じものを使い, 時刻ごとに 1 つの値は表の列にすることを確
    認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 形 (shape) は 1 つの時刻と同じ形で, 縦の長さが時刻の数と同じ
    shapes = {"force": (4, 4, 5), "heat": (4,), "moved": (4, 4, 5),
              "shape": (4, 5)}
    root = write_kinds(tmp_path / "data", LAYOUTS["items"], 5, (
        (1, "moved"),
    ), shapes)
    for index in range(5):
        for kind in ("force", "heat", "moved"):
            place = root / f"run_{index:03}/{kind}.npy"
            if place.is_file():
                steps = np.arange(4).reshape(-1, *[1] * (
                    len(shapes[kind]) - 1
                ))
                np.save(place, np.load(place) + steps)
    data = load_data(root, "array_folder", folders="pair", target="moved",
                     split_frames=True)
    row = data.frame.iloc[6]
    assert len(data.frame) == 20
    assert row[["path", "shape", "file", "frame"]].tolist() == [
        "run_001/force.npy[2]", "run_001/shape.npy", "run_001", 2
    ]
    assert data.frame["target"].isna().tolist() == [
        4 <= index < 8 for index in range(20)
    ]
    dataset = exported(data, tmp_path / "out", split=SPLIT["split"])
    parts, truth = dataset.materials("train"), dataset.arrays("train")[1]
    assert parts["shape"].shape[1:] == (4, 5)
    steps = parts["x"][:, 0, 0, 0] - parts["shape"][:, 0, 0] / 10
    np.testing.assert_allclose(steps, np.round(steps), atol=1e-5)
    assert {*np.round(steps)} <= {0, 1, 2, 3}
    heat = [np.load(root / f"run_{index:03}/heat.npy") for index in range(5)]
    assert data.frame["heat"].tolist() == np.concatenate(heat).tolist()
    np.testing.assert_allclose(
        truth[:, 0, 0, 0] - parts["shape"][:, 0, 0] * 0.004, steps, atol=1e-5
    )
    assert dataset.info["source"]["options"]["split_frames"] is True


def test_one_item(tmp_path: Path) -> None:
    """
    1 件分の配列だけを入れたフォルダを, 推論で 1 件として読めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    options = {"folders": "pair", "input": "heat", "target": "moved"}
    for name in ("{kind}", "{item:03}_{kind}", "{kind}/{item:03}"):
        root = write_kinds(tmp_path / name.replace("/", "-"), name, 1)
        data = load_data(root, "array_folder", **options)
        assert len(data.frame) == 1
        assert data.source["array_kinds"]["main"] == "heat"
        assert data.load_item(0)[0, 0, 0] == 1


def test_names_and_table(tmp_path: Path) -> None:
    """
    日本語の種類の名前, 表の列と重なる種類の名前, 形の違う種類, 計算ごとの値を書いた
    表を扱えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write_kinds(tmp_path / "data", LAYOUTS["kinds"], shapes={
        "force": (3, 4, 5), "heat": (6,), "moved": (2, 4, 5), "shape": ()
    })
    (root / "heat").rename(root / "温度")
    (root / "metadata.csv").write_text("\n".join([
        "file_name,shape,run", *(
            f"force/{index:03}.npy,{index},{index // 2}"
            for index in range(COUNT)
        )
    ]), "utf-8")
    data = load_data(root, "array_folder", folders="pair", target="moved")
    [paired] = data.source["paired_arrays"]
    assert paired["place"] == "温度" and paired["name"] == "other"
    assert paired["shape"] == [6]
    [value] = data.source["array_kinds"]["values"]
    assert value["place"] == "shape" and value["column"] == "shape_array"
    message = found(data)["array_kinds"]["message"]
    assert "温度 (6。コードでの名前は other)" in message
    assert profile(data)["items"]["value_columns"] == [
        "shape", "run", "shape_array"
    ]
    dataset = exported(data, tmp_path / "out", split={
        "method": "group", "column": "run", "valid": 0.2, "test": 0.2,
        "seed": 0
    })
    np.testing.assert_allclose(
        dataset.materials("train")["other"][:, 0],
        dataset.frames["train"]["shape_array"] * 2, rtol=1e-5
    )

    # 表の値を正解に選ぶ
    data = load_data(root, "array_folder", folders="pair", target="run")
    assert data.roles["target"] == "run"
    assert data.source["array_choice"]["absent"] is None

    # 形のそろわない相手は, そろえるまで書き出せない
    np.save(root / "温度/003.npy", np.zeros(5))
    data = load_data(root, "array_folder", folders="pair", target="moved")
    assert "形か型がほかと違います" in found(data)["paired_shapes"]["message"]


def test_series() -> None:
    """
    番号だけが違う名前の並びを見分けることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert is_series(["run_1", "run_02", "run_10"]) and is_series(["0", "1"])
    assert not is_series(["u1", "v1"]) and not is_series(["force", "heat"])


def test_guess_kinds(tmp_path: Path) -> None:
    """
    読み込む前の見分けが, 読み込みと同じ種類と件の数になり, 渡した設定でそのとおり
    に読めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for layout, place in LAYOUTS.items():
        guess = guess_kinds(write_kinds(tmp_path / layout, place))
        (reading,) = guess["readings"]
        assert guess["clear"] and guess["files"] == 4 * COUNT, layout
        assert reading["names"] == [*sorted(SIZES)]
        assert reading["items"] == COUNT and reading["target"] is None
        assert reading["options"] == {"folders": "pair"}

    # 種類と件を入れ替えても読めるときは, どちらの設定も, 伝えた件の数で読める
    runs = ("alpha", "beta", "gamma")
    for number, layout in enumerate(
        ("{kind}/{item}", "{item}/{kind}", "{kind}_{item}")
    ):
        root = write_kinds(tmp_path / f"both{number}", layout, runs)
        guess = guess_kinds(root)
        assert guess["clear"] and len(guess["readings"]) == 2
        for reading, names in zip(guess["readings"], (sorted(SIZES), runs)):
            data = load_data(root, "array_folder", **reading["options"])
            assert reading["names"] == [*names]
            assert data.source["array_kinds"]["names"] == [*names]
            assert data.source["array_kinds"]["main"] == reading["main"]
            assert len(data.frame) == reading["items"]

    # 種類の名前とも, クラスの名前とも決まらない
    for name in ("cube", "ball"):
        (tmp_path / "classes" / name).mkdir(parents=True)
        for index in range(4):
            np.save(tmp_path / "classes" / name / f"{index}.npy",
                    np.random.default_rng(index).normal(size=(4, 5)))
    guess = guess_kinds(tmp_path / "classes")
    assert not guess["clear"] and guess["readings"][0]["items"] == 4
    (tmp_path / "classes/cube/3.npy").unlink()
    assert guess_kinds(tmp_path / "classes") is None

    # 種類の足りない件があっても, 種類と分かる名前なら組
    root = write_kinds(tmp_path / "lost", LAYOUTS["items"],
                       skipped=((3, "heat"),))
    assert guess_kinds(root)["readings"][0]["items"] == COUNT - 1

    # 番号だけの違い, 置き方で入力と正解が決まるもの, 配列の無いフォルダ
    for index in range(3):
        for kind in ("u", "v"):
            (tmp_path / "series" / f"run{index}").mkdir(
                parents=True, exist_ok=True
            )
            np.save(tmp_path / f"series/run{index}/{index}{kind}7.npy",
                    np.ones((4, 5)))
    (tmp_path / "empty").mkdir()
    for side in ("inputs", "targets"):
        (tmp_path / "sides" / side).mkdir(parents=True)
        for index in range(4):
            np.save(tmp_path / "sides" / side / f"{index}.npy", np.eye(4))
    root = write_kinds(tmp_path / "table", LAYOUTS["kinds"])
    (root / "metadata.csv").write_text("file_name,moved\n" + "".join(
        f"force/{index:03}.npy,moved/{index:03}.npy\n"
        for index in range(COUNT)
    ))
    for name in ("empty", "sides", "table", "none"):
        assert guess_kinds(tmp_path / name) is None, name


def write_waves(root: Path, layout: str) -> dict[str, np.ndarray]:
    """
    複素数の波と実数の厚みから, 複素数の波が出てくる計算の配列を書く関数

    名前からも値の大きさからも, 種類とは分からない配列にする

    Parameters
    ----------
    root: Path
        書くフォルダ
    layout: str
        場所の形 ({item} が無ければ, 全ての件を 1 つにまとめる)

    Returns
    ----------
    kinds: dict[str, np.ndarray]
        種類の名前から, (件数, 6, 7) の配列
    """
    rng = np.random.default_rng(0)
    turned = [np.exp(1j * rng.uniform(0, 6, (COUNT, 6, 7))) for _ in range(2)]
    kinds = {
        "moved": turned[0].astype(np.complex64),
        "thick": rng.uniform(0.8, 1.2, (COUNT, 6, 7)).astype(np.float32),
        "wave": turned[1].astype(np.complex64)
    }
    for kind, values in kinds.items():
        packed = "{item" not in layout
        for item, held in enumerate([values] if packed else values):
            place = root / f"{layout.format(kind=kind, item=item)}.npy"
            place.parent.mkdir(parents=True, exist_ok=True)
            np.save(place, held)

    return kinds


@pytest.mark.parametrize("layout", [
    LAYOUTS["kinds"], LAYOUTS["items"], LAYOUTS["names"], "{kind}"
])
def test_complex_beside_real(tmp_path: Path, layout: str) -> None:
    """
    複素数の種類と実数の種類がある計算の結果は, 名前から分からなくても種類と見分け,
    それぞれの型のまま書き出すことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        場所の形

    Returns
    ----------
    None
    """
    kinds = write_waves(tmp_path / "set", layout)
    guess = guess_kinds(tmp_path / "set")
    (reading,) = guess["readings"]
    assert guess["clear"] and reading["names"] == [*sorted(kinds)]
    assert reading["items"] == COUNT

    # 選ばずに読むと 1 つのファイルが 1 件になるので, 選べる読み方を伝えて止める
    way = {"pair": "組", "stacked": "まとめた配列"}[
        reading["options"]["folders"]
    ]
    with pytest.raises(ValueError, match=(
        f"moved、thick、wave を 1 件に一緒に使うなら、.*「{way}」にすると、"
        f"{COUNT} 件として読めます"
    )):
        load_data(tmp_path / "set", "array_folder")

    data = load_data(tmp_path / "set", "array_folder", target="moved",
                     **reading["options"])
    main = data.source["array_kinds"]["main"]
    (beside,) = {"thick", "wave"} - {main}
    dataset = exported(data, tmp_path / "out")
    parts, targets = dataset.materials("train"), dataset.arrays("train")[1]
    chosen = [int(re.search(r"\d+", place).group())
              for place in dataset.frames["train"]["path"]]
    for held, name in ((parts["x"][:, 0], main), (parts[beside], beside),
                       (targets[:, 0], "moved")):
        assert held.dtype == kinds[name].dtype, name
        np.testing.assert_array_equal(held, kinds[name][chosen])


def test_one_mistaken_item(tmp_path: Path) -> None:
    """
    1 件だけ間違えて複素数で保存したクラスのフォルダは, 種類とみなさず, 組にする読
    み方も勧めないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in ("cube", "ball"):
        (tmp_path / name).mkdir()
        for index in range(4):
            np.save(tmp_path / name / f"{index}.npy", np.ones((4, 5)))
    for index in (0, 3):
        np.save(tmp_path / f"ball/{index}.npy", np.ones((4, 5)) * 1j)
        assert not guess_kinds(tmp_path)["clear"]
        with pytest.raises(ValueError, match="混ざっています") as caught:
            load_data(tmp_path, "array_folder")
        assert "1 件に一緒に使うなら" not in str(caught.value)
        np.save(tmp_path / f"ball/{index}.npy", np.ones((4, 5)))


@pytest.mark.parametrize("layout", ["{item}_{kind}", "{kind}-{item}",
                                    "part/{item}_01_{kind}"])
def test_word_items(tmp_path: Path, layout: str) -> None:
    """
    件の名前が番号でなく言葉のファイルも, 端の言葉を種類として読めて, 1 件だけの新し
    いデータも同じ種類で読めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        場所の形

    Returns
    ----------
    None
    """
    items = ("wing", "tail", "big_wing")
    root = write_kinds(tmp_path / "old", layout, items)
    data = load_data(root, "array_folder", folders="pair", target="moved")
    assert data.source["array_kinds"]["names"] == [*sorted(SIZES)]
    assert len(data.frame) == len(items) and data.frame["target"].notna().all()
    assert guess_kinds(root)["readings"][0]["items"] == len(items)

    # 学習と同じ設定で, 1 件だけの新しいデータ
    fresh = write_kinds(tmp_path / "new", layout, ("nose",),
                        skipped=((0, "moved"),))
    data = load_data(fresh, "array_folder", folders="pair", input="force")
    assert data.source["array_kinds"]["main"] == "force"
    assert [item["place"] for item in data.source["paired_arrays"]] == [
        "heat", "shape"
    ]


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("items", [1, 5])
def test_input_alone(tmp_path: Path, layout: str, items: int) -> None:
    """
    入力の種類しか残っていない新しいデータも, 学習と同じ設定で読めることを確認する
    関数

    正解の配列は, 新しいデータには無い. 番号の側を種類と取り違えると, 選んだ入力が
    無いと伝えて止まる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        置き方 (LAYOUTS のキー)
    items: int
        件の数

    Returns
    ----------
    None
    """
    root = write_kinds(tmp_path, LAYOUTS[layout], items,
                       shapes={"force": SHAPES["force"]})
    data = load_data(root, "array_folder", folders="pair", input="force",
                     target="moved")
    record = data.source["array_kinds"]
    assert len(data.frame) == items and "target" not in data.frame
    assert record["main"] == "force" and record["target"] is None
    assert data.source["paired_arrays"] == []

    # 別の種類しか無ければ, ある種類の名前を伝えて止める
    other = write_kinds(tmp_path / "other", LAYOUTS[layout], 3,
                        shapes={"heat": SHAPES["heat"], "shape": (4, 5)})
    with pytest.raises(ValueError, match="「force」の配列がありません.*heat"):
        load_data(other, "array_folder", folders="pair", input="force")


def test_few_partners(tmp_path: Path) -> None:
    """
    相手の配列がある件の方が少なくても, 選んだ入力の種類の件が全て読めることを確認
    する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write_kinds(tmp_path, LAYOUTS["kinds"], 8, skipped=tuple(
        (index, "heat") for index in range(2, 8)
    ), shapes={"force": (4, 5), "heat": (4, 5)})
    data = load_data(root, "array_folder", folders="pair", input="force",
                     target="moved")
    assert len(data.frame) == 8 and data.frame["heat"].notna().sum() == 2


@pytest.mark.parametrize("layout", LAYOUTS)
def test_target_alone(tmp_path: Path, layout: str) -> None:
    """
    新しいデータに正解の配列だけを渡したときに, 番号でなく正解の種類の名前を伝えて
    止めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        置き方 (LAYOUTS のキー)

    Returns
    ----------
    None
    """
    root = write_kinds(tmp_path, LAYOUTS[layout], 3,
                       shapes={"moved": SHAPES["moved"]})
    text = "「force」の配列がありません (今ある種類: moved)"
    with pytest.raises(ValueError, match=re.escape(text)):
        load_data(root, "array_folder", folders="pair", input="force",
                  target="moved")


@pytest.mark.parametrize("layout", [
    *LAYOUTS.values(), "{kind}_{item:03}"
])
def test_kinds_of_one_item(tmp_path: Path, layout: str) -> None:
    """
    新しいデータの 1 件にしか無い種類も, 無かったことにせずに読むことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        場所の形

    Returns
    ----------
    None
    """
    held = {"heat": 2, "shape": 3}
    root = write_kinds(tmp_path, layout, 6, skipped=tuple(
        (index, kind) for kind, only in held.items()
        for index in range(6) if index != only
    ), shapes={name: SHAPES[name] for name in ("force", *held)})
    data = load_data(root, "array_folder", folders="pair", input="force",
                     target="moved")
    assert len(data.frame) == 6
    for kind, only in held.items():
        found = data.frame.loc[data.frame[kind].notna(), "path"].tolist()
        assert len(found) == 1 and f"{only:03}" in found[0]


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("stray", [
    None, "grid", "other/grid", "grid_1", "other/deep/grid_003"
])
def test_stray_array(
    tmp_path: Path, layout: str, stray: Optional[str]
) -> None:
    """
    関係の無い配列が 1 つ混ざっても, 学習に使う件が減らないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    layout: str
        場所の形
    stray: Optional[str]
        混ざったファイル (None なら, 1 件だけにある, 種類の置き方の配列)

    Returns
    ----------
    None
    """
    root = write_kinds(tmp_path / "data", LAYOUTS[layout])
    name = stray or LAYOUTS[layout].format(kind="mask", item=3)
    place = root / f"{name}.npy"
    place.parent.mkdir(parents=True, exist_ok=True)
    np.save(place, np.ones(SHAPES["force"]))
    [guess] = guess_kinds(root)["readings"]
    assert guess["items"] == COUNT
    data = load_data(root, "array_folder", folders="pair", input="force",
                     target="moved")
    codes = found(data)
    [note] = [codes[code] for code in ("paired_missing", "unpaired_files")
              if code in codes]
    held = exported(data, tmp_path / "out")
    assert sum(len(held.materials(side)["x"]) for side in (
        "train", "valid", "test"
    )) == COUNT
    assert [*held.materials("train")] == ["x", "heat", "shape"]
    if stray is None:
        assert "mask を使えるのは 20 件のうち 1 件なので" in note["message"]


@pytest.mark.parametrize("lost", [COUNT // 2, COUNT // 2 + 1])
def test_few_items_have_kind(tmp_path: Path, lost: int) -> None:
    """
    半分より少ない件にしか無い種類は, 選ぶまで入力データに入れず, 選んで行を絞れば書き
    出せることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    lost: int
        温度の無い件の数 (半分までなら, 初めから入力データに入れて, 無い件を除く)

    Returns
    ----------
    None
    """
    root = write_kinds(tmp_path / "data", LAYOUTS["kinds"], skipped=tuple(
        (index, "heat") for index in range(lost)
    ))
    data = load_data(root, "array_folder", folders="pair", input="force",
                     target="moved")
    recipe = profile(data)["items"]["recommended"]
    names = [item["name"] for item in recipe["materials"]]
    sparse = lost > COUNT // 2
    [guess] = guess_kinds(root)["readings"]
    assert guess["items"] == (COUNT if sparse else COUNT - lost)
    assert names == (["shape"] if sparse else ["heat", "shape"])
    assert ("steps" in recipe) != sparse
    if sparse:
        message = found(data)["paired_missing"]["message"]
        assert "書き出しの入力データには、選ぶまで入れません" in message
        held = exported(data, tmp_path / "all")
        assert len(held.materials("train")["x"]) == COUNT * 6 // 10
    chosen = exported(data, tmp_path / "chosen", materials=[
        {"name": name, "kind": "array", "column": name}
        for name in ("heat", "shape")
    ], steps=[{"op": "filter_rows", "column": "heat", "compare": "notna"}])
    parts = chosen.materials("train")
    assert len(parts["heat"]) == (COUNT - lost) * 6 // 10
    assert np.allclose(parts["heat"][:, 0, 0] / SIZES["heat"],
                       parts["x"][:, 0, 0, 0] / SIZES["force"])


@pytest.mark.parametrize("layout", ["kinds", "items"])
@pytest.mark.parametrize("name", ["aux", "grid", "zeta"])
@pytest.mark.parametrize("held", [1, COUNT * 5 // 12, COUNT * 7 // 12])
def test_stray_name_order(
    tmp_path: Path, held: int, name: str, layout: str
) -> None:
    """
    足りない件の多い種類は, 名前の順で先頭に来ても入力にせず, どの名前でも同じ件を
    使うことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    held: int
        混ざった種類がある件の数
    name: str
        混ざった種類の名前 (名前の順で先頭, 途中, 末尾)
    layout: str
        場所の形

    Returns
    ----------
    None
    """
    kinds = {kind: SHAPES[kind] for kind in ("force", "heat", "moved")}
    root = write_kinds(tmp_path / "data", LAYOUTS[layout], shapes=kinds)
    for index in range(held):
        place = LAYOUTS[layout].format(kind=name, item=index)
        (root / place).parent.mkdir(exist_ok=True)
        np.save(root / f"{place}.npy", np.full((8, 8), index + 1.0))
    [guess] = guess_kinds(root)["readings"]
    few = 2 * held < COUNT
    assert guess["main"] == "force"
    assert guess["items"] == (COUNT if few else held)
    data = load_data(root, "array_folder", folders="pair", target="moved")
    assert len(data.frame) == COUNT
    held_parts = exported(data, tmp_path / "out")
    assert (name in held_parts.materials("train")) != few
    assert sum(len(held_parts.materials(side)["x"]) for side in (
        "train", "valid", "test"
    )) == guess["items"]


def test_beside_sides(tmp_path: Path) -> None:
    """
    inputs と targets のフォルダの横に 3 つ目の種類のフォルダがあるときに, 読み方を
    変えずに, 使っていないことと, 一緒に使う設定を伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for kind in ("inputs", "targets", "mask"):
        (tmp_path / kind).mkdir()
        for index in range(12):
            np.save(tmp_path / kind / f"{index:03}.npy",
                    np.full((4, 5), index + len(kind) / 10))
    plain = load_data(tmp_path, "array_folder")
    assert "paired_arrays" not in plain.source and len(plain.frame) == 12
    message = found(plain)["pairable_files"]["message"]
    assert "フォルダ mask の配列は使っていません" in message

    # 何も選ばないときの読み方と, 組にしたときの読み方
    guess = guess_kinds(tmp_path)
    (reading,) = guess["readings"]
    assert not guess["clear"]
    assert guess["plain"] == {"names": ["inputs", "targets"], "items": 12}
    assert (reading["main"], reading["target"]) == ("inputs", "targets")
    data = load_data(tmp_path, "array_folder", **reading["options"])
    assert data.source["array_kinds"]["names"] == reading["names"]
    assert [item["place"] for item in data.source["paired_arrays"]] == ["mask"]
    assert data.frame[["path", "target"]].equals(plain.frame[
        ["path", "target"]
    ])
    assert "pairable_files" not in found(data)

    # 同じ番号の配列が無いフォルダと, 分けて置いた検証用のフォルダは伝えない
    for index in range(12):
        (tmp_path / f"mask/{index:03}.npy").rename(
            tmp_path / f"mask/{index + 50:03}.npy"
        )
    (tmp_path / "test").mkdir()
    np.save(tmp_path / "test/000.npy", np.ones((4, 5)))
    assert guess_kinds(tmp_path) is None
    assert "pairable_files" not in found(load_data(tmp_path, "array_folder"))
