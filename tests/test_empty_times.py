"""
日時が空の行のある表を, 時刻の順に分けることのテスト

空の行は順が決まらないので学習用に置き, 残りの行は, 学習用, 検証用, テスト用の順に新し
くなるかを確かめる
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest
from test_edge_cases import table

from ml_eda import export_dataset, load_data, load_dataset, prepare
from ml_eda.pipeline import assign_splits

# 行の数と, 日時を空にする行の数
COUNT, EMPTY = 60, 20


def dated(seed: int = 0, empty: int = EMPTY) -> pd.DataFrame:
    """
    日時の並びをばらばらにして, 一部を空にした表を作る関数

    Parameters
    ----------
    seed: int = 0
        乱数の種
    empty: int = EMPTY
        日時を空にする行の数

    Returns
    ----------
    frame: pd.DataFrame
        行の番号 x, 日時 day, 店 shop (4 行ずつ, 日時の順) の表
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(COUNT)
    frame = pd.DataFrame({
        "x": np.arange(float(COUNT)),
        "day": pd.Timestamp("2024-01-01") + pd.to_timedelta(order, "D"),
        "shop": [f"店 {value // 4:02}" for value in order],
    })
    frame.loc[rng.permutation(COUNT)[:empty], "day"] = pd.NaT

    return frame


def is_ordered(times: pd.Series, labels: pd.Series) -> bool:
    """
    学習用, 検証用, テスト用の順に新しくなっているかを返す関数

    Parameters
    ----------
    times: pd.Series
        行ごとの日時
    labels: pd.Series
        行ごとの分割の名前

    Returns
    ----------
    ordered: bool
        前の分割の最後の日時が, 後の分割の最初の日時より早ければ True
    """
    sides = [times[labels == name] for name in ("train", "valid", "test")]
    ordered = all(before.max() < after.min()
                  for before, after in zip(sides, sides[1:]))

    return ordered


@pytest.mark.parametrize("zone", [None, "Asia/Tokyo"])
@pytest.mark.parametrize("seed", range(5))
def test_empty_times_stay_in_train(seed: int, zone: Optional[str]) -> None:
    """
    空の行は学習用に入り, 割合は日時のある行の数で決まり, 並びも崩れない
    """
    frame = dated(seed)
    frame["day"] = frame["day"].dt.tz_localize(zone)
    split = {"method": "time", "valid": 0.2, "test": 0.1}
    labels = assign_splits(frame, split, {"time": "day"})
    assert is_ordered(frame["day"], labels)
    assert set(labels[frame["day"].isna()]) == {"train"}
    assert labels.value_counts().to_dict() == {
        "train": COUNT - 12, "valid": 8, "test": 4
    }


def test_empty_groups_stay_in_train() -> None:
    """
    グループと時刻の組では, 日時が全て空のグループだけを学習用に置き, 一部だけが空のグ
    ループは, 残りの日時で並べる
    """
    frame = dated(empty=0)
    lost = frame["shop"].isin([f"店 {index:02}" for index in range(10, 15)])
    frame.loc[lost, "day"] = pd.NaT
    frame.loc[frame.index[frame["shop"] == "店 09"][:2], "day"] = pd.NaT
    split = {"method": "group_time", "column": "shop", "valid": 0.2,
             "test": 0.1}
    labels = assign_splits(frame, split, {"time": "day"})
    held = {name: sorted({*frame["shop"][labels == name]})
            for name in ("train", "valid", "test")}
    assert held["test"] == ["店 09"] and held["valid"] == ["店 07", "店 08"]
    assert is_ordered(frame["day"], labels)

    # 半分より多くが学習用に決まっていても, 割合から外れたとは言わない
    prepared = prepare(table(frame), {"split": {**split, "time": "day"}})
    [note] = [note for note in prepared.notes if "学習用に入れました" in note]
    assert "「day」がどの行も空のグループの 20 行" in note
    assert not [note for note in prepared.notes if "外れました" in note]


def test_too_few_times_are_told() -> None:
    """
    日時のある行が 2 つ以上無ければ, 検証用が空のまま進めずに理由を伝える
    """
    for method in ("time", "group_time"):
        split = {"method": method, "column": "shop", "valid": 0.2}
        for left in (0, 1):
            with pytest.raises(ValueError, match="2 つ以上無いので"):
                assign_splits(dated(empty=COUNT - left), split,
                              {"time": "day"})


def test_dataset_tells_where_the_empty_rows_went(tmp_path: Path) -> None:
    """
    ファイルから読んで書き出しても同じで, 学習用に入れた行の数が説明に残る. 空の無い表
    には何も足さない
    """
    for empty, said in ((EMPTY, 1), (0, 0)):
        root = tmp_path / str(empty)
        root.mkdir()
        frame = dated(empty=empty)
        frame.to_csv(root / "days.csv", index=False)
        for kind, option in (("table", {"kind": "table"}),
                             ("timeseries", {"time": "day"})):
            data = load_data(root / "days.csv", **option)
            assert data.kind == kind
            export_dataset(data, {"split": {
                "method": "time", "time": "day", "valid": 0.2, "test": 0.1
            }}, root / kind)
            dataset = load_dataset(root / kind)
            labels = pd.Series({
                int(x): name for name, part in dataset.frames.items()
                for x in part["x"]
            }).sort_index()
            assert is_ordered(frame["day"], labels)
            assert set(labels[frame["day"].isna()]) <= {"train"}
            notes = [note for note in dataset.info["notes"]
                     if "学習用に入れました" in note]
            assert len(notes) == said
            if said:
                assert "「day」が空の 20 行" in notes[0]
                assert "残りの 40 行で" in notes[0]


def test_part_of_the_train_by_time() -> None:
    """
    書いてある分け方の学習用から, 時刻の後ろを検証用に取るときも, 空の行は学習用に残る
    """
    frame = dated()
    frame["part"] = np.where(frame.index % 5 == 0, "test", "train")
    prepared = prepare(table(frame), {"split": {
        "method": "given", "column": "part",
        "from_train": {"method": "time", "time": "day"}
    }})
    valid, train = (prepared.frames[name]["day"]
                    for name in ("valid", "train"))
    assert valid.notna().all() and train.max() < valid.min()
    # 数えるのは学習用と書いてある行だけ
    empty = int((frame["day"].isna() & (frame["part"] == "train")).sum())
    [note] = [note for note in prepared.notes if "「day」が空の" in note]
    assert 0 < empty < EMPTY
    assert f"空の {empty} 行は" in note and f"残りの {48 - empty} 行で" in note
