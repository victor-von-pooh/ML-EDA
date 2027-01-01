"""
件ごとに長さの違う配列を, 長さをそろえて 1 件ずつ読むことを確かめるテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import yaml

from ml_eda import (
    align_target_array, export_dataset, guess_kinds, load_data, load_dataset,
    profile
)
from ml_eda.arrayprep import array_item, fit_length
from ml_eda.arrays import value_columns
from ml_eda.lengths import Side, plan_lengths

# 件ごとの長さ
TIMES = [40, 55, 30, 62, 48, 35, 51, 44, 58, 33, 47, 60]

# ほとんどの件が同じ長さで, 一部だけ短い件 (1 秒に切った音など)
CUT = [60, 60, 41, 60, 60, 52, 60, 60, 60, 38, 60, 60]


def write(root: Path, arrays: dict) -> Path:
    """
    名前から配列の辞書を, .npy のフォルダに書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    arrays: dict
        場所 (拡張子は除く) から配列

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    for name, array in arrays.items():
        path = root / f"{name}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array)

    return root


def waves(
    folder: str, rows: Optional[int], times: list[int], last: bool = True
) -> dict:
    """
    長さの違う配列を作る関数

    Parameters
    ----------
    folder: str
        置くフォルダ (空なら直下)
    rows: Optional[int]
        時刻でない軸の長さ (None なら時刻の軸だけ)
    times: list[int]
        件ごとの長さ
    last: bool = True
        時刻の軸を最後に置くか (False なら先頭)

    Returns
    ----------
    arrays: dict
        場所から配列 (値は 0 より大きい小数. 埋めた 0 と区別するため)
    """
    arrays = {}
    for index, time in enumerate(times):
        shape = (time,) if rows is None else (
            (rows, time) if last else (time, rows)
        )
        arrays[f"{folder}/w{index:03d}" if folder else f"w{index:03d}"] = (
            np.arange(1, np.prod(shape) + 1, dtype="float32").reshape(shape)
            / 100 + index
        )

    return arrays


def told(data: Any) -> dict[str, dict]:
    """
    気付きを, コードから引けるようにする関数

    Parameters
    ----------
    data: Any
        読み込んだデータ

    Returns
    ----------
    found: dict[str, dict]
        コードから気付き
    """
    found = {item["code"]: item for item in profile(data)["findings"]}

    return found


@pytest.mark.parametrize(("rows", "last", "shape", "axis"), [
    (20, True, [1, 20, 62], 1), (7, False, [7, 62], 0),
    (None, True, [1, 62], 0)
], ids=["mel", "motion", "wave"])
def test_uneven_items_are_fitted(
    tmp_path: Path, rows: Optional[int], last: bool, shape: list, axis: int
) -> None:
    """
    何も選ばなければ, 一番長い件に合わせて後ろをその件の平均で埋め, 元の長さを列に入
    れて, そろえ方と変え方を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    rows: Optional[int]
        時刻でない軸の長さ
    last: bool
        時刻の軸が最後か
    shape: list
        そろえた後の (チャンネル, 空間...) の形
    axis: int
        そろえる軸

    Returns
    ----------
    None
    """
    arrays = waves("", rows, TIMES, last)
    data = load_data(write(tmp_path / "data", arrays))
    side = data.source["arrays"]["input"]
    assert side["shape"] == shape
    assert (side["fitted"]["axis"], side["fitted"]["length"]) == (axis, 62)
    assert data.frame["length"].tolist() == TIMES

    # 後ろだけを埋め, 残りの値は変えない
    item, raw = data.load_item(2), arrays["w002"]
    item = np.moveaxis(item[0] if rows != 7 else item, -1, 0)
    raw = np.moveaxis(raw, axis, 0)
    np.testing.assert_allclose(item[:30], raw)
    for value in item[30:]:
        np.testing.assert_allclose(value, raw.mean(axis=0), rtol=1e-6)

    # 長さだけで正解が当たるデータに気付けるように, 自動では正解にも入力データにもしない
    assert "length" not in value_columns(data)
    found = told(data)["fitted_lengths"]
    assert found["severity"] == "info"
    assert "30 から 62" in found["message"] and "列 length" in found["message"]
    assert "「そろえる長さ」に数を" in found["message"]
    assert "後ろをその件の平均で埋めました" in found["message"]
    assert "zero と書くと、0 で埋めます" in found["message"]
    assert ("時刻ごとに 1 件にするなら" in found["message"]) == (not last)


def test_input_and_target_share_a_length(tmp_path: Path) -> None:
    """
    元の長さがどの件でも同じ入力と正解は, 片方の長さだけを書いても, 同じ長さに同じ所
    で切り, 時刻をずらさないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write(tmp_path / "data", {
        **waves("inputs", 20, TIMES), **waves("targets", 6, TIMES)
    })
    data = load_data(root)
    assert data.source["arrays"]["target"]["shape"] == [6, 62]
    assert "target_length" not in data.frame

    data = load_data(root, "array_folder", item_length="40",
                     length_cut="center", length_fill="edge")
    sides = data.source["arrays"]
    assert [sides[key]["shape"] for key in ("input", "target")] == [
        [20, 40], [6, 40]
    ]
    raw = waves("", 6, TIMES)
    first = (62 - 40) // 2
    np.testing.assert_allclose(data.file_loader(data.frame["target"][3]),
                               raw["w003"][:, first:first + 40])
    short = data.file_loader(data.frame["target"][2])
    np.testing.assert_allclose(short[:, 30:],
                               np.repeat(raw["w002"][:, -1:], 10, axis=1))
    found = told(data)["fitted_lengths"]
    assert found["severity"] == "warning"
    assert "入力と正解は" in found["message"]
    assert "真ん中の 40 だけ" in found["message"]
    assert "正解の埋めた所も、学習の誤差に数えます" in found["message"]

    # 違う長さを書くと, 時刻がずれる
    with pytest.raises(ValueError, match="同じ長さを書いてください"):
        load_data(root, "array_folder", item_length="input=40, target=50")


def test_kinds_are_fitted_apart(tmp_path: Path) -> None:
    """
    長さの違う種類はそれぞれにそろえ, 残した時間が違うときだけ, 時刻の対応が崩れるこ
    とと, 同じ時間になる長さを伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write(tmp_path / "data", {
        **waves("mel", 20, TIMES), **waves("mouth", 6, TIMES),
        **waves("wave", None, [16 * time for time in TIMES])
    })
    chosen = {"folders": "pair", "input": "mel"}
    data = load_data(root, "array_folder", **chosen)
    pairs = {item["place"]: item for item in data.source["paired_arrays"]}
    assert pairs["mouth"]["shape"] == [6, 62]
    assert pairs["wave"]["shape"] == [992]
    assert (pairs["mouth"]["odd"], pairs["wave"]["odd"]) == (0, 0)
    assert data.frame["wave_length"].tolist() == [16 * time for time in TIMES]
    assert "mouth_length" not in data.frame
    assert not {"length", "wave_length"} & {*value_columns(data)}
    assert "cut_times" not in told(data)

    data = load_data(root, "array_folder", **chosen,
                     item_length="mel=40, wave=640")
    assert "cut_times" not in told(data)
    data = load_data(root, "array_folder", **chosen, item_length="mel=40")
    found = told(data)
    assert "mel と mouth は" in found["fitted_lengths"]["message"] or (
        "wave は" in found["fitted_lengths"]["message"]
    )
    assert "mel=40, wave=640 と書いて" in found["cut_times"]["message"]


@pytest.mark.parametrize("last", [0, 19])
def test_odd_kinds_are_left(tmp_path: Path, last: int) -> None:
    """
    入力と正解のほかの種類で, 1 件だけ長さが違うか空のときは, 今までどおり読んで, 形
    の違う件として伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    last: int
        最後の件の長さ

    Returns
    ----------
    None
    """
    data = load_data(write(tmp_path / "data", {
        **waves("mel", 20, [50] * 12), **waves("tone", 20, [50] * 12),
        **waves("mouth", 6, [30] * 11 + [last])
    }), "array_folder", folders="pair", input="mel", target="tone")
    item = data.source["paired_arrays"][0]
    assert "fitted" not in item and item["shape"] == [6, 30]
    assert item["odd"] + item["unreadable"] == 1
    assert "length" not in data.frame


def test_length_column_is_kept(tmp_path: Path) -> None:
    """
    表に元からある列 length は変えずに, 元の長さを別の名前の列に入れることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write(tmp_path / "data", waves("", 20, TIMES))
    given = np.arange(12) / 7
    pd.DataFrame({
        "file_name": [f"w{index:03d}.npy" for index in range(12)],
        "length": given
    }).to_csv(root / "metadata.csv", index=False)
    data = load_data(root)
    np.testing.assert_allclose(data.frame["length"].astype(float), given)
    assert data.frame["array_length"].tolist() == TIMES
    assert value_columns(data) == ["length"]


def test_odd_files_are_named(tmp_path: Path) -> None:
    """
    ほとんどが同じ長さで 1 件だけ違うときは, 書き間違いか壊れたファイルかもしれない
    ので, 黙ってそろえずに, そのファイルの名前を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    times = [50] * 11 + [43]
    root = write(tmp_path / "single", waves("", 20, times))
    with pytest.raises(ValueError, match="w011.npy は 43") as error:
        load_data(root)
    assert "に 50 と書いてください" in str(error.value)
    assert len(load_data(root, "array_folder", item_length=50).frame) == 12

    # 入力と正解の片方だけが違うとき
    root = write(tmp_path / "both", {
        **waves("inputs", 20, TIMES),
        **waves("targets", 6, [*TIMES[:-1], TIMES[-1] - 1])
    })
    with pytest.raises(ValueError, match="targets/w011.npy は 59"):
        load_data(root)
    data = load_data(root, "array_folder", item_length=62)
    assert "targets/w011.npy" in told(data)["apart_lengths"]["message"]

    # 長さが 0 のファイル
    root = write(tmp_path / "blank", waves("", 20, [*TIMES[:-1], 0]))
    with pytest.raises(ValueError, match="w011.npy"):
        load_data(root)


def test_long_items_are_weighed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    1 件だけとても長いデータでは短い長さを勧め, そろえるとメモリに載らないなら, 中身
    を読む前に, 載る長さを伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        搭載メモリの置き換え

    Returns
    ----------
    None
    """
    root = write(tmp_path / "data", waves("", 20, [*TIMES[:-1], 3000]))
    found = told(load_data(root))["fitted_lengths"]
    assert found["severity"] == "warning"
    assert "に 95 と書くと" in found["message"]

    # 12 件 x 20 x 3000 x 4 バイトの 3 倍は 8.6 MB
    for place in ("ml_eda.lengths", "ml_eda.arrays"):
        monkeypatch.setattr(f"{place}.total_memory", lambda: 4 * 2 ** 20)
    with pytest.raises(ValueError, match="メモリに載りません") as error:
        load_data(root)
    assert "入力を 3,000 にそろえると" in str(error.value)
    assert "に 95 と書くと" in str(error.value)
    assert load_data(root, "array_folder", item_length=95).source[
        "arrays"]["input"]["shape"] == [1, 20, 95]


def test_deep_arrays_are_fitted_when_asked(tmp_path: Path) -> None:
    """
    軸が 3 つ以上の配列は, 時刻ごとの場のこともあるので, 長さを書いたときだけそろえ
    ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write(tmp_path / "data", {
        name: np.stack([array, array])
        for name, array in waves("", 20, TIMES).items()
    })
    with pytest.raises(ValueError, match="「そろえる長さ」に 62 と書いて"):
        load_data(root)
    data = load_data(root, "array_folder", item_length="62")
    assert data.source["arrays"]["input"]["shape"] == [2, 20, 62]


@pytest.mark.parametrize(("options", "message"), [
    ({"item_length": "30.5"}, "1 以上の整数"), ({"item_length": 0}, "1 以上"),
    ({"item_length": "mel=30"}, "「mel」の配列がありません"),
    ({"length_fill": "median"}, "その件の平均"), ({"length_cut": "end"}, "center"),
    ({"item_length": 30, "split_frames": True}, "時刻として分ける"),
    ({"item_length": 30, "folders": "stacked"}, "まとめた配列では使えません")
])
def test_wrong_lengths_are_explained(
    tmp_path: Path, options: dict, message: str
) -> None:
    """
    使えない設定を, 直し方と一緒に伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    options: dict
        読み込みの設定
    message: str
        エラーの文に入る言葉

    Returns
    ----------
    None
    """
    times = [20 + index for index in range(12)]
    root = write(tmp_path / "data", waves("", 20, times))
    with pytest.raises(ValueError, match=message):
        load_data(root, "array_folder", **options)


def test_pairs_are_not_read_as_items(tmp_path: Path) -> None:
    """
    1 件に 2 種類の配列を使うデータに見えるときは, 1 つのファイルを 1 件としてそろえ
    ずに, 組の読み方を先に伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 同じ名前のファイルの長さがどれも同じフォルダ
    root = write(tmp_path / "pairs", {
        **waves("mel", 20, TIMES), **waves("clean", 20, TIMES)
    })
    with pytest.raises(ValueError, match="フォルダ「clean」「mel」") as error:
        load_data(root)
    assert "「クラス」にすると" in str(error.value)
    data = load_data(root, "array_folder", folders="class")
    assert len(data.frame) == 24 and {*data.frame["label"]} == {"mel", "clean"}


@pytest.mark.parametrize(("rows", "times", "clear"), [
    # 1 件に一緒に使う組: どの件もそろう, 1 件だけ違う, 比が決まっている, ほとんど
    # の件が同じ長さ
    ((8, 8), (TIMES, TIMES), True),
    ((8, 8), (TIMES, [*TIMES[:-1], 20]), True),
    ((8, 8), (TIMES, [-(-time // 4) for time in TIMES]), True),
    ((8, 8), (CUT, CUT), True),
    # 文と, それを読む声のように, 比が 4 から 6 の間で揺れる組
    ((8, 8), (TIMES, [
        time * (4 + index % 3) for index, time in enumerate(TIMES)
    ]), True),
    # 3 つのうち 2 つだけがそろう組と, 残りの形が違う組
    ((8, 8, 8), (TIMES, TIMES[::-1], TIMES), True),
    ((8, 6), (TIMES, TIMES[::-1]), True),
    # 別々に録ったクラス: 長さが関係しない, ほとんどの件が同じ長さ
    ((8, 8), (TIMES, TIMES[::-1]), False),
    ((8, 8), (CUT, CUT[::-1]), False),
    ((8, 8, 8), (TIMES, TIMES[::-1], TIMES[5:] + TIMES[:5]), False)
])
def test_lengths_tell_kinds_from_classes(
    tmp_path: Path, rows: tuple[int, ...], times: tuple[list[int], ...],
    clear: bool
) -> None:
    """
    同じ名前のファイルの長さが対応するフォルダは 1 件に一緒に使う組とみなし, 対応しな
    いフォルダはクラスとみなして 1 つのファイルを 1 件として読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    rows: tuple[int, ...]
        フォルダごとの, 時刻でない軸の長さ
    times: tuple[list[int], ...]
        フォルダごとの, 件ごとの長さ
    clear: bool
        組とみなすか

    Returns
    ----------
    None
    """
    names = ("rain", "wind", "bell")[:len(rows)]
    root = write(tmp_path / "data", {
        place: array for name, row, held in zip(names, rows, times)
        for place, array in waves(name, row, held).items()
    })
    guess = guess_kinds(root)
    assert guess["clear"] == clear and guess["readings"][0]["items"] == 12
    if clear:
        with pytest.raises(ValueError, match="件ごとに大きさが違います"):
            load_data(root)
    else:
        data = load_data(root)
        assert len(data.frame) == 12 * len(rows)
        assert {*data.frame["label"]} == {*names}


@pytest.mark.parametrize(("form", "times"), [
    ("s{index:03d}/{kind}", TIMES), ("s{index:03d}/{kind}", TIMES[::-1]),
    ("{kind}_{index:03d}", [time + 1 for time in TIMES[::-1]])
])
def test_named_files_are_not_classes(
    tmp_path: Path, form: str, times: list[int]
) -> None:
    """
    1 件ごとのフォルダか, 1 つのフォルダに, 種類の名前の配列を置いたときは, 長さが対
    応しなくても, 1 件のフォルダをクラスとみなさずに読み方を聞くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    form: str
        ファイルの置き方
    times: list[int]
        2 つ目の種類の, 件ごとの長さ

    Returns
    ----------
    None
    """
    root = write(tmp_path / "data", {
        form.format(kind=kind, index=index): np.zeros((8, time))
        for kind, held in (("mel", TIMES), ("mouth", times))
        for index, time in enumerate(held)
    })
    guess = guess_kinds(root)
    assert guess["clear"] and guess["readings"][0]["items"] == 12
    with pytest.raises(ValueError, match="「組」にすると、12 件として読めます"):
        load_data(root)


def test_new_items_get_the_same_length(tmp_path: Path) -> None:
    """
    書き出した設定で読んだ新しい 1 件も, 場所や配列で渡した 1 件も, 学習と同じ長さに
    なることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write(tmp_path / "data", {
        **waves("mel", 20, TIMES), **waves("mouth", 6, TIMES),
        **waves("wave", None, [16 * time for time in TIMES])
    })
    data = load_data(root, "array_folder", folders="pair", input="mel",
                     target="mouth", item_length="mel=40, wave=640")
    export_dataset(data, {
        **profile(data)["items"]["recommended"],
        "split": {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0}
    }, tmp_path / "out")
    info = yaml.safe_load((tmp_path / "out/dataset.yaml").read_text())
    options = info["source"]["options"]
    assert options["item_length"] == {
        "input": {"axis": 1, "length": 40, "fill": "mean"},
        "target": {"axis": 1, "length": 40, "fill": "mean"},
        "paired": {"wave": {"axis": 0, "length": 640, "fill": "mean"}}
    }
    dataset = load_dataset(tmp_path / "out")
    sides = info["arrays"]
    rng = np.random.default_rng(0)
    for time in (25, 40, 90):
        mel, wave = rng.normal(size=(20, time)), rng.normal(size=16 * time)
        held = min(time, 40)
        item = array_item(mel, sides["input"])
        assert list(item.shape) == sides["input"]["shape"]
        np.testing.assert_allclose(item.reshape(20, 40)[:, :held],
                                   mel[:, :held], rtol=1e-6)
        np.save(tmp_path / "new.npy", wave)
        added = dataset.transform_material("wave", "new.npy",
                                           {"root": str(tmp_path)})
        assert added.shape[-1] == 640
        np.testing.assert_allclose(added.reshape(-1)[:16 * held],
                                   wave[:16 * held], rtol=1e-5)
        truth = align_target_array(rng.normal(size=(6, time)),
                                   sides["target"])
        assert list(truth.shape) == sides["target"]["shape"]

    # 1 件だけの新しいデータでは, どの軸の長さが違うかが分からない
    fresh = write(tmp_path / "fresh", {
        "mel/a": rng.normal(size=(20, 71)),
        "mouth/a": rng.normal(size=(6, 71)),
        "wave/a": rng.normal(size=16 * 71)
    })
    again = load_data(fresh, "array_folder", **options)
    assert again.load_item(0).shape == tuple(sides["input"]["shape"])
    assert again.source["paired_arrays"][0]["shape"] == [640]


def test_single_kind_is_read_again(tmp_path: Path) -> None:
    """
    入力だけのデータの設定を, 1 つのファイルにも, 名前からはまとめた配列に見える少し
    の件にも使えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = load_data(write(tmp_path / "data", waves("", 20, TIMES)))
    export_dataset(data, {
        "task": "none", "split": {"method": "random", "seed": 0}
    }, tmp_path / "out")
    info = yaml.safe_load((tmp_path / "out/dataset.yaml").read_text())
    options = info["source"]["options"]
    fresh = write(tmp_path / "fresh", {
        name: np.ones((20, time), dtype="float32")
        for name, time in (("apple", 90), ("cloud", 41), ("ember", 62))
    })
    for place, count in ((fresh, 3), (fresh / "apple.npy", 1)):
        again = load_data(place, "array_folder", **options)
        assert len(again.frame) == count
        assert again.load_item(0).shape == (1, 20, 62)


@pytest.mark.parametrize("options", [{}, {"length_fill": "zero"}])
def test_whole_numbers_are_filled_with_zero(
    tmp_path: Path, options: dict
) -> None:
    """
    0 と 1 の印のように値が全て整数の配列は, 小数の型でも 0 で埋めることと, 新しい 1
    件の値がたまたま全て整数でも, 学習と同じ埋め方になることを確かめる関数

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
    rng = np.random.default_rng(0)
    marks = {
        name: (rng.random(array.shape) < 0.3).astype("float32")
        for name, array in waves("targets", 6, TIMES).items()
    }
    data = load_data(write(tmp_path / "data", {
        **waves("inputs", 20, TIMES), **marks
    }), "array_folder", **options)
    sides, fill = data.source["arrays"], options.get("length_fill", "mean")
    assert [sides[key]["fitted"]["fill"] for key in ("input", "target")] == [
        fill, "zero"
    ]
    truth = data.file_loader("targets/w002.npy")
    np.testing.assert_array_equal(truth[:, :30], marks["targets/w002"])
    assert not truth[:, 30:].any()
    message = told(data)["fitted_lengths"]["message"]
    assert (
        "後ろを 0 で埋めました" if options else
        "短い件の後ろは、入力をその件の平均、正解を 0 で埋めました"
    ) in message
    assert ("zero と書くと" in message) == (not options)
    assert "edge" not in message

    export_dataset(data, {
        **profile(data)["items"]["recommended"],
        "split": {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0}
    }, tmp_path / "out")
    info = yaml.safe_load((tmp_path / "out/dataset.yaml").read_text())
    whole = np.arange(80, dtype="float32").reshape(20, 4)
    again = load_data(write(tmp_path / "fresh", {
        "inputs/a": whole, "targets/a": np.full((6, 4), 0.5)
    }), "array_folder", **info["source"]["options"])
    mean = 0 if options else whole.mean(axis=1)
    for item in (
        again.load_item(0),
        array_item(whole.astype("int16"), info["arrays"]["input"])
    ):
        np.testing.assert_array_equal(item[:, 30], mean)
    assert not again.file_loader("targets/a.npy")[:, 4:].any()


@pytest.mark.parametrize(("options", "fill"), [
    ({}, "zero"), ({"length_fill": "edge"}, "edge")
])
def test_whole_measurements_are_told(
    tmp_path: Path, options: dict, fill: str
) -> None:
    """
    センサーの記録のように整数で保存した測った値は, 0 で埋めたことと, 端の値で埋める
    直し方を伝え, そう書けばその値で埋めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    options: dict
        読み込みの設定
    fill: str
        入力の埋め方

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    counts = {
        name: rng.normal(2048, 30, array.shape).astype("int16")
        for name, array in waves("inputs", 20, TIMES).items()
    }
    data = load_data(write(tmp_path / "data", {
        **counts, **waves("targets", 6, TIMES)
    }), "array_folder", **options)
    assert data.source["arrays"]["input"]["fitted"]["fill"] == fill
    raw = counts["inputs/w002"]
    np.testing.assert_array_equal(
        data.load_item(2)[:, 30:].T,
        [raw[:, -1] if options else np.zeros(20)] * 32
    )
    message = told(data)["fitted_lengths"]["message"]
    assert ("入力は値が全て整数なので 0 で埋めました" in message) == (
        not options
    )
    assert (
        "短い件は、後ろを端の値で埋めました" if options else
        "短い件の後ろは、入力を 0、正解をその件の平均で埋めました"
    ) in message


def test_mean_is_taken_from_finite_values() -> None:
    """
    件の平均での埋め方が, 行ごとの平均になり, NaN と無限大を数えず, 複素数では実部と
    虚部の両方の平均になることを確かめる関数

    Returns
    ----------
    None
    """
    fitted = {"axis": 1, "length": 4, "fill": "mean", "cut": "start"}
    array = np.array([
        [1, 2, 6], [np.nan, 4, 8], [np.inf, 1, 1], [np.nan] * 3
    ])
    fixed = fit_length(array, fitted)
    np.testing.assert_array_equal(fixed[:, :3], array)
    assert fixed[:, 3].tolist() == [3, 6, 1, 0]
    waves = np.array([[1 + 1j, 3 - 5j]], dtype="complex64")
    fixed = fit_length(waves, fitted)
    assert fixed.dtype == "complex64"
    assert fixed.tolist() == [[1 + 1j, 3 - 5j, 2 - 2j, 2 - 2j]]
    empty = np.empty((2, 0))
    assert fit_length(empty, fitted) is empty


@pytest.mark.parametrize(("count", "expected"), [
    (3, [1, 2, 3, 0, 0]), (5, [1, 2, 3, 4, 5]), (8, [1, 2, 3, 4, 5])
])
def test_fit_length(count: int, expected: list) -> None:
    """
    短ければ後ろを埋め, 長ければ後ろを切ることを確かめる関数

    Parameters
    ----------
    count: int
        元の長さ
    expected: list
        そろえた後の値

    Returns
    ----------
    None
    """
    fitted = {"axis": 0, "length": 5, "fill": "zero", "cut": "start"}
    array = np.arange(1, count + 1)
    assert fit_length(array, fitted).tolist() == expected
    assert fit_length(array, None) is array


def test_equal_lengths_are_not_touched() -> None:
    """
    長さのそろった配列は, 長さを書かなければ何も変えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    side = Side("input", "input", "入力", ["a", "b"], [(3, 9), (3, 9)])
    assert plan_lengths([side], {}) == [None]
    found: Any = plan_lengths([side], {"item_length": 4})[0]
    assert (found["axis"], found["length"], found["long_items"]) == (1, 4, 2)
