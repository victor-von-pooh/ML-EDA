"""
列に書いた分け方に検証用が無いとき, 学習用の一部を検証用にすることのテスト

テスト用の行が学習用と検証用に入らないか, 同じまとまりの行が学習用と検証用に分かれな
いか, 取れないときに理由を伝えて止まるか, 取ったことが説明に残るかを確かめる
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
from test_edge_cases import table
from test_filepairs import write_sound

from ml_eda import (
    export_dataset, load_data, load_dataset, load_recipe, prepare, profile,
    written_splits
)

# 学習用とテスト用の行の数
TRAIN, TEST = 40, 12


def parted(people: int = 8, train: int = TRAIN) -> pd.DataFrame:
    """
    学習用とテスト用だけを書いた表を作る関数

    Parameters
    ----------
    people: int = 8
        学習用の人の数 (テスト用にも同じ人がいる)
    train: int = TRAIN
        学習用の行の数

    Returns
    ----------
    frame: pd.DataFrame
        行の番号 x, 分け方 part, 人 person の表. テスト用の行は飛び飛びに混ざる
    """
    count = train + TEST
    tests = {*np.linspace(0, count - 1, TEST).round().astype(int).tolist()}
    frame = pd.DataFrame({
        "x": np.arange(float(count)),
        "part": ["test" if row in tests else "train" for row in range(count)],
        "person": [f"P {row % people}" for row in range(count)],
    })

    return frame


def split_rows(
    frame: pd.DataFrame, part: Optional[dict], steps: Optional[list] = None
) -> dict[str, list[int]]:
    """
    列に書いた分け方で分けて, 分割ごとの行の番号を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        parted の表
    part: Optional[dict]
        学習用から検証用に取る取り方 (None なら書かない)
    steps: Optional[list] = None
        表にかける手順

    Returns
    ----------
    rows: dict[str, list[int]]
        分割の名前から行の番号
    """
    split = {"method": "given", "column": "part",
             **({} if part is None else {"from_train": part})}
    prepared = prepare(table(frame), {"split": split, "steps": steps or []})
    rows = {name: found["x"].astype(int).tolist()
            for name, found in prepared.frames.items()}

    return rows


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("part", [
    {"valid": 0.3}, {"method": "random"}, {"method": "time", "time": "x"},
    {"method": "group", "column": "person", "valid": 0.25},
])
def test_test_rows_never_move(part: dict, seed: int) -> None:
    """
    テスト用の行は 1 行も学習用と検証用に入らず, 学習用の行は, 学習用か検証用のどちらか
    だけに入る
    """
    frame = parted()
    written = {name: frame.index[frame["part"] == name].tolist()
               for name in ("train", "test")}
    rows = split_rows(frame, {**part, "seed": seed})
    assert rows["test"] == written["test"]
    assert sorted(rows["train"] + rows["valid"]) == written["train"]
    wanted = TRAIN * part.get("valid", 0.2)
    assert abs(len(rows["valid"]) - wanted) <= (
        wanted / 2 if part.get("method") == "group" else 0
    )
    if part.get("method") == "time":
        assert min(rows["valid"]) > max(rows["train"])
    if part.get("method") == "group":
        people = {name: {*frame["person"][rows[name]]} for name in rows}
        assert not people["train"] & people["valid"]


def test_nothing_is_taken_unless_written() -> None:
    """
    取り方を書いていないレシピと, 割合が 0 のレシピと, 検証用が書いてある表では, 書いて
    あるとおりに分ける
    """
    frame = parted()
    for part in (None, {"valid": 0}):
        assert [*split_rows(frame, part)] == ["train", "test"]
    wrote = frame.assign(part=["valid", *frame["part"][1:]])
    prepared = prepare(table(wrote), {"split": {
        "method": "given", "column": "part", "from_train": {"valid": 0.5}
    }})
    assert prepared.frames["valid"]["x"].tolist() == [0]
    assert prepared.valid_part is None
    assert not [note for note in prepared.notes if "検証用" in note]


@pytest.mark.parametrize("steps", [
    [{"op": "drop_columns", "columns": ["person", "part"]}],
    [{"op": "label_encode", "columns": ["person"]}],
    [{"op": "filter_rows", "column": "x", "compare": ">", "value": 9}],
])
def test_groups_are_read_before_the_steps(steps: list) -> None:
    """
    まとまりの列を手順で削除しても番号に直しても, 元の値のまとまりで取る
    """
    frame = parted()
    rows = split_rows(frame, {
        "method": "group", "column": "person", "seed": 1
    }, steps)
    people = {name: {*frame["person"][rows[name]]} for name in rows}
    assert rows["valid"] and not people["train"] & people["valid"]


@pytest.mark.parametrize("frame, part, message", [
    (parted(people=1), {"method": "group", "column": "person"},
     "学習用の「person」が 1 種類だけで"),
    (parted(train=1), {"valid": 0.5}, "学習用が 1 件だけです"),
    (parted(), {"method": "group", "column": "team"}, "列「team」が、表に"),
])
def test_reasons_stop_the_export(
    frame: pd.DataFrame, part: dict, message: str
) -> None:
    """
    取れないときは, 同じまとまりを両方に入れずに, 理由を伝えて止める
    """
    with pytest.raises(ValueError, match=message):
        split_rows(frame, part)


@pytest.mark.parametrize("part, message", [
    ("group", "random, group, time"), ({"method": "given"}, "random, group"),
    ({"valid": 1}, "0 以上 1 未満"), ({"valid": "多め"}, "0 以上 1 未満"),
    ({"valid": True}, "0 以上 1 未満"), ({"method": "group"}, "column"),
    ({"method": "time"}, "from_train.time"),
])
def test_wrong_ways_are_refused(part: Any, message: str) -> None:
    """
    取り方の書き方のエラーは, レシピを読むときに伝える
    """
    with pytest.raises(ValueError, match=message):
        load_recipe({"split": {"method": "given", "column": "part",
                               "from_train": part}})


@pytest.mark.parametrize("part, rows, text", [
    ({}, 8, "無作為に選んで"),
    ({"method": "group", "column": "person"}, 5, "同じ「person」の行が両方に"),
])
def test_dataset_tells_what_was_taken(
    tmp_path: Path, part: dict, rows: int, text: str
) -> None:
    """
    書き出したデータセットの説明に, 取った件数と取り方が残る
    """
    folder = tmp_path / "out"
    export_dataset(table(parted()), {"split": {
        "method": "given", "column": "part", "from_train": part
    }}, folder)
    info = load_dataset(folder).info
    assert {name: item["rows"] for name, item in info["splits"].items()} == {
        "train": TRAIN - rows, "valid": rows, "test": TEST
    }
    assert info["splits"]["valid"]["from_train"] == {
        "rows": rows, "of": TRAIN, "method": "random", **part
    }
    assert "from_train" not in info["splits"]["train"]
    notes = [note for note in info["notes"] if "検証用が無いので" in note]
    assert len(notes) == 1 and text in notes[0]
    assert f"学習用の 40 件のうち {rows} 件を" in notes[0]


@pytest.mark.parametrize("tests, count", [("same", 8), ("other", 0)])
def test_groups_shared_with_the_test_are_told(tests: str, count: int) -> None:
    """
    分け方の列の値は重なりと数えず, まとまりの列の同じ値がテスト用にもあるときだけ, そ
    のままにしたことを伝える
    """
    frame = parted()
    if tests == "other":
        frame["person"] = frame["part"] + " " + frame["person"]
    part = {"method": "group", "column": "person"}
    for way, found in ((part, count), ({}, 0), (None, 0)):
        findings = prepare(table(frame), {"split": {
            "method": "given", "column": "part", "from_train": way
        }}).findings
        assert [item["severity"] for item in findings] == ["info"] * (
            1 if found else 0
        )
        if found:
            assert f"person の同じ値が {found} 個、" in findings[0]["message"]


def test_drafts_keep_the_alike_together(tmp_path: Path) -> None:
    """
    分析が返す分割の下書きは, 検証用が無いときだけ学習用から取り, 区間に分けた録音は録
    音ごと, 録音が 1 本なら後ろの区間, 時系列は時刻の後ろから取る. そのまま書き出せる
    """
    frame = parted()
    [draft] = profile(table(frame))["splits"]
    assert draft["split"] == {"method": "given", "column": "part",
                              "from_train": {"method": "random", "valid": 0.2,
                                             "seed": 0}}
    [draft] = written_splits(table(frame.assign(
        part=["valid", *frame["part"][1:]]
    )))
    assert draft["split"] == {"method": "given", "column": "part"}

    day = pd.date_range("2024-01-01", periods=len(frame)).astype(str)
    path = tmp_path / "days.csv"
    frame.assign(day=day).to_csv(path, index=False)
    series = load_data(path, time="day")
    [draft] = profile(series)["splits"]
    assert draft["split"]["from_train"] == {
        "method": "time", "time": "day", "valid": 0.2, "seed": 0
    }

    for count, way in ((5, "group"), (1, "time")):
        root = tmp_path / f"songs{count}"
        for index in range(count + 2):
            side = "train" if index < count else "test"
            write_sound(root / side / f"{index}.wav", np.random.default_rng(
                index
            ).uniform(-0.5, 0.5, 8000))
        data = load_data(root, split_seconds=0.1)
        [draft] = profile(data)["splits"]
        assert draft["split"]["from_train"]["method"] == way
        prepared = prepare(data, {"split": draft["split"]}, read_items=False)
        songs = {name: {*part["file"]}
                 for name, part in prepared.frames.items()}
        assert [*songs] == ["train", "valid", "test"]
        assert not songs["test"] & (songs["train"] | songs["valid"])
        if way == "group":
            assert not songs["train"] & songs["valid"]
