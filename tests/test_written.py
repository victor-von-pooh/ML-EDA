"""
書き出しが, 学習したときの値の記録 (dataset.yaml の written) を残すことのテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import yaml

from ml_eda import (
    Data, describe_written, export_dataset, load_data, load_dataset,
    read_written
)
from ml_eda.written import describe_column

# 学習用だけにする分割 (どの行も学習用なので, 値が全て記録に出る)
WHOLE = {"method": "none"}


def record(
    tmp_path: Path, columns: dict, steps: list, target: Optional[str] = "y",
    task: str = "classification", split: Optional[dict] = None,
    kind: str = "table", roles: Optional[dict] = None
) -> dict:
    """
    表を書き出し, ファイルから読み直した説明を返す関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    columns: dict
        列の名前から値の並び
    steps: list
        レシピの手順
    target: Optional[str] = "y"
        目的の列
    task: str = "classification"
        タスク
    split: Optional[dict] = None
        分割 (省略すると全て学習用)
    kind: str = "table"
        データの種類
    roles: Optional[dict] = None
        列の役割

    Returns
    ----------
    info: dict
        dataset.yaml を読んだ辞書
    """
    data = Data(kind=kind, frame=pd.DataFrame(columns), source={},
                roles=roles or {})
    recipe = {"task": task, "steps": steps, "split": split or WHOLE}
    if target:
        recipe["target"] = target
    export_dataset(data, recipe, tmp_path / "ds", overwrite=True)
    text = (tmp_path / "ds" / "dataset.yaml").read_text(encoding="utf-8")
    info = yaml.safe_load(text)

    return info


def condition(value: Any, compare: str = ">=", **made: Any) -> dict:
    """
    目的の列を条件で 2 つに分ける手順を返す関数

    Parameters
    ----------
    value: Any
        比べる値
    compare: str = ">="
        比べ方
    made: Any
        positive と negative

    Returns
    ----------
    step: dict
        レシピの手順
    """
    step = {"op": "condition", "column": "y", "compare": compare,
            "value": value, **made}

    return step


ENCODE = {"op": "label_encode", "columns": ["y"]}


def test_split_target_keeps_the_original_values(tmp_path: Path) -> None:
    # 1 と 2 を条件で 0 と 1 に分けても, 元の 1 と 2 のまま読める
    info = record(tmp_path, {"x": [0.5, 1.5] * 5, "y": [1, 2] * 5},
                  [condition(2)])
    assert info["classes"] == ["0", "1"]
    assert info["written"]["version"] == 1
    assert info["written"]["target"] == {
        "type": "integer", "kinds": 2, "classes": [
            {"values": [1], "unmatched": [0]},
            {"values": [2], "matched": [1]}
        ]
    }

    # 1 はデータの 1 の行のクラス, 条件で付けただけの 0 も読める
    written = read_written(info)
    assert written.names == ["1", "2"]
    assert written.find("1") == (0, "1", "")
    assert written.find("2") == (1, "2", "")
    assert written.find("0") == (0, "0", "")
    assert written.find("3") == (None, None, "absent")


def test_reversed_split_reads_the_written_value(tmp_path: Path) -> None:
    # 0 と 1 を「0 なら 1」と分けたとき, 1 と答えたらデータの 1 の行
    info = record(tmp_path, {"x": [0.5, 1.5] * 5, "y": [0, 1] * 5},
                  [condition(0, "==")])
    written = read_written(info)
    assert written.names == ["1", "0"]
    assert written.find("1") == (0, "1", "")
    assert written.find("0") == (1, "0", "")

    # 0 と 1 の正解の列は, どちらとも読めてクラスが逆になる
    assert written.side([0, 1, None]) == "both"


def test_numbered_text_keeps_the_leading_zero(tmp_path: Path) -> None:
    # 01 と 02 を番号にしても, 01 と 02 のまま読め, 番号の 1 とは読まない
    info = record(tmp_path, {"x": [0.5, 1.5] * 5, "y": ["01", "02"] * 5},
                  [ENCODE])
    assert info["written"]["target"] == {
        "type": "text", "kinds": 2,
        "classes": [{"values": ["01"]}, {"values": ["02"]}]
    }
    written = read_written(info)
    assert written.names == ["01", "02"]
    assert written.find("01") == (0, "01", "")
    assert written.find("1") == (None, None, "absent")
    assert written.side(["01", "02"]) == "written"
    assert written.side([0, 1]) == "made"
    assert written.side(["はい"]) == "none"


def test_many_numbers_are_written_as_a_range(tmp_path: Path) -> None:
    # 0 から 365 日を 30 日以上で分けると, 並べきれないクラスは範囲だけ
    info = record(tmp_path, {"x": np.arange(366.0), "y": np.arange(366)},
                  [condition(30)])
    assert info["written"]["target"] == {
        "type": "integer", "kinds": 366, "classes": [
            {"values": list(range(30)), "unmatched": [0]},
            {"kinds": 336, "min": 30, "max": 365, "matched": [1]}
        ]
    }

    # 種類の多い値を分けたので, 0 と 1 は条件で付けた値
    written = read_written(info)
    assert written.names == ["0", "1"]
    assert written.find("1") == (1, "1", "")
    assert written.find("0") == (0, "0", "")
    assert written.find("20") == (None, None, "merged")
    assert written.find("45") == (None, None, "unlisted")
    assert written.find("400") == (None, None, "absent")

    # 学習に無い日数が混ざっていても, 書いてある値とみる
    assert written.side([3, 45, 400]) == "written"
    assert written.side([0, 1]) == "both"


def test_words_given_by_the_condition_are_the_names(tmp_path: Path) -> None:
    # 条件で付けた言葉は, 番号に変えた後もクラスの名前になる
    info = record(
        tmp_path, {"x": np.arange(40.0), "y": np.arange(40)},
        [condition(30, positive="要る", negative="不要"), ENCODE]
    )
    written = read_written(info)
    assert written.names == [
        "要る" if entry.get("matched") else "不要"
        for entry in info["written"]["target"]["classes"]
    ]
    number, value, _ = written.find("要る")
    assert value == "要る"
    assert info["written"]["target"]["classes"][number]["values"] == list(
        range(30, 40)
    )
    assert written.side(["要る", "不要"]) == "made"


@pytest.mark.parametrize("before", [
    [], [{"op": "normalize_text", "columns": ["y"]}]
])
def test_value_missing_from_training_is_written(
    tmp_path: Path, before: list
) -> None:
    """
    検証用にしか無い評価が -1 のクラスに書かれ, ほかのクラスの名前が元の評価の
    ままになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    before: list
        番号に変える前の手順 (あっても無くても同じ記録になる)

    Returns
    ----------
    None
    """
    # 6 は, 雨量の無い行にしか無いので, どの分割にも残らない
    info = record(
        tmp_path,
        {"when": pd.date_range("2024-01-01", periods=12),
         "rain": [1.0] * 10 + [None, 2.0],
         "y": ["1", "2", "3", "4"] * 2 + ["1", "5", "6", "2"]},
        [*before, ENCODE, {"op": "drop_missing", "columns": ["rain"]},
         {"op": "drop_columns", "columns": ["when"]}],
        split={"method": "time", "valid": 0.3}, roles={"time": "when"}
    )
    assert info["classes"] == ["-1", "0", "1", "2", "3"]
    assert info["written"]["target"] == {
        "type": "text", "kinds": 5,
        "classes": [{"values": [value]} for value in "51234"]
    }

    # 画面に出す名前を答えると, その名前のクラスになる
    written = read_written(info)
    assert written.names == ["-1", "1", "2", "3", "4"]
    assert [written.find(name)[0] for name in written.names] == [
        None, 1, 2, 3, 4
    ]
    assert written.find("5") == (0, "5", "")
    assert written.find("6") == (None, None, "absent")


def test_missing_class_is_named_apart_from_minus_one() -> None:
    # 元の値にも -1 があれば, 学習用の分割に無い値のクラスを -1 とは呼ばない
    record = {"version": 1, "target": {
        "type": "integer", "kinds": 4,
        "classes": [{"values": [5, 6]}, {"values": [-1]}, {"values": [1]}]
    }}
    written = read_written({"classes": ["-1", "0", "1"], "written": record})
    assert written.names == ["学習に無い値", "-1", "1"]
    assert written.find("-1") == (1, "-1", "")


def test_value_missing_from_training_in_a_gathered_table(
    tmp_path: Path
) -> None:
    # 会員ごとの最大の評価を番号にした形. 1 は最大にならないので, どの分割にも
    # 残らない
    days = pd.date_range("2024-01-01", periods=10)
    info = record(
        tmp_path,
        {"member": np.repeat(np.arange(10), 2), "when": days.repeat(2),
         "x": np.arange(20.0),
         "y": [1, 2, 1, 3] * 4 + [1, 2, 1, 5]},
        [{"op": "aggregate_rows", "by": ["member"], "columns": ["y"],
          "how": "max"}, ENCODE,
         {"op": "drop_columns", "columns": ["when", "member"]}],
        split={"method": "time", "valid": 0.2}, roles={"time": "when"}
    )
    assert info["written"]["target"] == {
        "type": "integer", "kinds": 3,
        "classes": [{"values": [5]}, {"values": [2]}, {"values": [3]}]
    }
    assert read_written(info).names == ["-1", "2", "3"]


def test_reversed_flag_keeps_the_written_names(tmp_path: Path) -> None:
    # 「続けているか」が偽なら真と分けても, 真と答えれば続けている人のクラス.
    # 画面の名前も, 付けた値ではなく元の値にする
    info = record(
        tmp_path, {"x": np.arange(10.0), "y": [True, False] * 5},
        [condition(False, "==", positive=True, negative=False)]
    )
    assert info["written"]["target"]["classes"] == [
        {"values": [True], "unmatched": [False]},
        {"values": [False], "matched": [True]}
    ]
    written = read_written(info)
    assert written.names == ["True", "False"]
    assert [written.find(name)[0] for name in written.names] == [0, 1]


def test_spelling_is_written_beside_the_values(tmp_path: Path) -> None:
    # Yes と YES を yes にそろえたとき, どの書き方の答えも同じクラス
    info = record(
        tmp_path, {"x": np.arange(12.0), "y": ["Yes", "YES", "no"] * 4},
        [{"op": "normalize_text", "columns": ["y"], "lowercase": True}]
    )
    assert info["written"]["target"]["classes"] == [
        {"values": ["no"]},
        {"values": ["YES", "Yes"], "spelled": {"values": ["yes"]}}
    ]
    written = read_written(info)
    assert written.names == ["no", "yes"]
    assert written.find("YES") == (1, "YES", "")
    assert written.find("yes") == (1, "yes", "")


def test_many_texts_keep_only_what_decides_the_reading(
    tmp_path: Path
) -> None:
    # 60 の店を 2 つに分けると, 並べきれない店は数だけ. ただし条件で付けた 1 と
    # 同じ数の 01 は残し, 01 と答えたときに条件の 1 と読み違えない
    shops = [f"{number:02d}" for number in range(1, 61)]
    info = record(tmp_path, {"x": np.arange(60.0), "y": shops},
                  [condition(["59", "60"], "in")])
    assert info["written"]["target"]["classes"] == [
        {"kinds": 58, "values": ["01"], "unmatched": [0]},
        {"values": ["59", "60"], "matched": [1]}
    ]
    written = read_written(info)
    assert written.find("1") == (1, "1", "")
    assert written.find("01") == (None, None, "merged")
    assert written.find("30") == (None, None, "unlisted")


def test_truth_not_in_the_list_is_told_apart(tmp_path: Path) -> None:
    # 120 種類の診断コードを 2 つに分けると, どちらのクラスも並べきれない.
    # 学習した列をそのまま渡しても, 並べていない値か無い値かまでしか分からない
    codes = [f"A{number:03d}" for number in range(120)]
    info = record(tmp_path / "code", {"x": np.arange(120.0), "y": codes},
                  [condition(codes[:60], "in")])
    written = read_written(info)
    assert written.side(codes) == "unlisted"
    assert written.side(codes[:5]) == "unlisted"
    assert written.side([0, 1]) == "made"

    # 日時は範囲に入るかまで分かる
    days = pd.date_range("2024-01-01", periods=120)
    info = record(tmp_path / "day", {"x": np.arange(120.0), "y": days},
                  [condition("2024-03-01")])
    written = read_written(info)
    assert written.side(days) == "unlisted"
    assert written.side(["2024-02-10"]) == "unlisted"
    assert written.side(["2030-01-01"]) == "none"
    assert written.side(["はい", "12:30", 5]) == "none"
    assert written.find("2024-02-10") == (None, None, "unlisted")
    assert written.find("2030-01-01") == (None, None, "absent")


def test_truth_read_the_same_either_way_is_written(tmp_path: Path) -> None:
    # 日数を「1 日なら 1」と分けると, 元の 0 と 1 も付けた 0 と 1 も同じクラス.
    # 1 は, ほかのクラスの範囲 (0 から 365) にも入る
    info = record(tmp_path, {"x": np.arange(366.0), "y": np.arange(366)},
                  [condition(1, "==")])
    assert read_written(info).side([0, 1]) == "written"


def test_gathered_target_tells_which_groups_hold_a_value(
    tmp_path: Path
) -> None:
    # 会員ごとに 0 と 1 を合計すると, 1 の行のある会員が 2 つのクラスに分かれる
    info = record(
        tmp_path,
        {"member": ["a", "a", "b", "b", "c", "c", "d"],
         "x": np.arange(7.0), "y": [0, 0, 0, 1, 1, 1, 0]},
        [{"op": "aggregate_rows", "by": ["member"], "columns": ["y"]},
         {"op": "drop_columns", "columns": ["member"]}]
    )
    assert info["classes"] == ["0", "1", "2"]
    assert info["written"]["target"] == {
        "type": "integer", "kinds": 2, "gathered_kinds": 3,
        "classes": [{"values": [0]}, {"values": [1]}, {"values": [1]}]
    }
    written = read_written(info)
    assert written.find("0") == (0, "0", "")
    assert written.find("1") == (None, None, "split")
    # 集計した後の値を, 元の値の名前では呼ばない
    assert written.names == ["0", "1", "2"]


def test_gathered_target_with_many_kinds(tmp_path: Path) -> None:
    # 種類が多いときは, まとまりの全てにある値も残す
    member = np.repeat(np.arange(20), 3)
    values = np.arange(60) % 13 + 1
    values[member < 5] = 99
    info = record(
        tmp_path, {"member": member, "x": np.arange(60.0), "y": values},
        [{"op": "aggregate_rows", "by": ["member"], "columns": ["y"]},
         condition(100)]
    )
    low, high = info["written"]["target"]["classes"]
    assert "common" not in low
    assert high["values"] == [99] and high["common"] == [99]
    assert read_written(info).find("99") == (1, "99", "")


def test_filled_days_count_as_zero(tmp_path: Path) -> None:
    # 記録の無い日を 0 で埋めた行は, データに 0 が無くても 0 の行
    info = record(
        tmp_path,
        {"day": ["2024-01-01", "2024-01-03", "2024-01-04"],
         "x": [1.0, 2.0, 3.0], "y": [1, 2, 1]},
        [{"op": "fill_dates", "time": "day", "columns": ["y"]},
         {"op": "drop_columns", "columns": ["day"]}, condition(1)]
    )
    assert info["written"]["target"]["kinds"] == 3
    assert [entry["values"] for entry in
            info["written"]["target"]["classes"]] == [[0], [1, 2]]


def test_rows_without_any_value_are_marked(tmp_path: Path) -> None:
    # 値が全て欠損した会員は, 数えると 0 になるが, 元の 0 ではない
    info = record(
        tmp_path,
        {"member": ["a", "a", "b", "c"], "x": np.arange(4.0),
         "y": [1.0, 1.0, None, 1.0]},
        [{"op": "aggregate_rows", "by": ["member"], "columns": ["y"],
          "how": "count"}]
    )
    first = info["written"]["target"]["classes"][0]
    assert first == {"values": [], "missing": True}
    assert read_written(info).find("0") == (None, None, "absent")


def test_columns_keep_types_and_values(tmp_path: Path) -> None:
    # 種類が少なければ値の並び, 多ければ数は範囲, 文字は種類の数だけ
    count = 60
    info = record(
        tmp_path,
        {"rank": [1, 2, 3] * 20, "price": np.arange(count) + 0.5,
         "sold": [True, False] * 30, "plan": ["B", "A", None] * 20,
         "memo": ["短い", "長い" * 60] * 30,
         "shop": [f"店{number}" for number in range(count)],
         "gap": [1.0, None] * 30,
         "day": pd.date_range("2024-01-01", periods=count),
         "y": [0, 1] * 30}, []
    )
    assert info["written"]["columns"] == {
        "rank": {"type": "integer", "kinds": 3, "values": [1, 2, 3]},
        "price": {"type": "float", "kinds": 60, "min": 0.5, "max": 59.5},
        "sold": {"type": "boolean", "kinds": 2, "values": [False, True]},
        "plan": {"type": "text", "missing": True, "kinds": 2,
                 "values": ["A", "B"]},
        "memo": {"type": "text", "kinds": 2},
        "shop": {"type": "text", "kinds": 60},
        "gap": {"type": "float", "missing": True, "kinds": 1,
                "values": [1.0]},
        "day": {"type": "datetime", "kinds": 60,
                "min": "2024-01-01 00:00:00", "max": "2024-02-29 00:00:00"}
    }


def test_texts_used_as_numbers_keep_their_range(tmp_path: Path) -> None:
    # 文字で読んだ数の列は, 種類が多ければ, 数に直した後の範囲を書く
    count = 60
    speeds = [f"{number - 30}.50" for number in range(count)]
    info = record(
        tmp_path,
        {"speed": [*speeds[:-1], None], "size": [*map(str, range(count))],
         "few": ["1.0", "2.0"] * 30, "word": [*map(str, range(count))],
         "code": [*map(str, range(count))], "y": [0, 1] * 30}, [
            {"op": "cast", "columns": ["speed", "few"], "to": "float"},
            {"op": "cast", "columns": ["size"], "to": "int"},
            {"op": "label_encode", "columns": ["code"]},
        ]
    )
    text = {"type": "text", "kinds": 60}
    assert info["written"]["columns"] == {
        "speed": {**text, "kinds": 59, "missing": True, "min": -30.5,
                  "max": 28.5},
        "size": {**text, "min": 0, "max": 59},
        "few": {"type": "text", "kinds": 2, "values": ["1.0", "2.0"]},
        "word": text, "code": text
    }

    # 学習に残った行だけで数え, 列そのものを使わなければ書かない
    split = {"method": "random", "valid": 0.5, "test": 0.0, "seed": 0}
    columns = {"speed": [*map(str, range(200))], "born": [
        str(day.date()) for day in pd.date_range("1990-01-01", periods=200)
    ], "y": [0, 1] * 100}
    info = record(tmp_path, columns, [
        {"op": "cast", "columns": ["speed"], "to": "float"},
        {"op": "cast", "columns": ["born"], "to": "datetime"},
        {"op": "datetime_parts", "columns": ["born"], "parts": ["year"]},
    ], split=split)
    train = load_dataset(tmp_path / "ds").frames["train"]["speed"]
    found = info["written"]["columns"]
    assert len(train) == 100 and found["speed"] == {
        "type": "text", "kinds": 100, "min": train.min(), "max": train.max()
    }
    assert found["born"] == {"type": "text", "kinds": 100}


def test_mixed_column_keeps_each_type() -> None:
    # 数の 1 と文字の 1 は別の値. 並びの入った列は型だけ
    mixed = pd.Series([1, "1", "不明", 2.5], dtype=object)
    assert describe_column(mixed, True) == {
        "type": "mixed", "kinds": 4, "values": [1, 2.5, "1", "不明"]
    }
    nested = pd.Series([[1], [2], None], dtype=object)
    assert describe_column(nested, True) == {
        "type": "other", "missing": True
    }


def test_many_categories_are_written_as_a_range(tmp_path: Path) -> None:
    # カテゴリの型の数と日時も, 50 種類を超えたら範囲だけ. カテゴリの順序では
    # なく値の大小で比べる
    ages = pd.Series(np.arange(60))
    days = pd.Series(pd.date_range("2024-01-01", periods=60))
    turned = pd.CategoricalDtype(ages[::-1], ordered=True)
    info = record(
        tmp_path,
        {"age": ages.astype("category"), "turned": ages.astype(turned),
         "day": days.astype("category"), "y": [0, 1] * 30}, []
    )
    assert info["written"]["columns"] == {
        "age": {"type": "integer", "kinds": 60, "min": 0, "max": 59},
        "turned": {"type": "integer", "kinds": 60, "min": 0, "max": 59},
        "day": {"type": "datetime", "kinds": 60,
                "min": "2024-01-01 00:00:00", "max": "2024-02-29 00:00:00"}
    }


def test_columns_come_from_training_rows_only(tmp_path: Path) -> None:
    # 検証用とテスト用にしか無い値は, 学習した値ではないので書かない
    info = record(
        tmp_path,
        {"when": pd.date_range("2024-01-01", periods=10),
         "plan": ["A"] * 6 + ["B"] * 2 + ["C"] * 2,
         "y": [0, 1] * 5},
        [{"op": "drop_columns", "columns": ["when"]}],
        split={"method": "time", "valid": 0.2, "test": 0.2},
        roles={"time": "when"}
    )
    assert info["written"]["columns"] == {
        "plan": {"type": "text", "kinds": 1, "values": ["A"]}
    }


def test_columns_count_only_the_rows_left_for_training(
    tmp_path: Path
) -> None:
    # 正解の無い行, 選ぶ手順で除いた行, 値を学ぶ手順の後で除いた行にしか無い
    # 値は, 学習していないので書かない
    info = record(
        tmp_path,
        {"sky": ["晴", "雨"] * 4 + ["雪", "霧", "雷"],
         "area": ["東", "西"] * 4 + ["東", "南", "東"],
         "wind": [1.0, 2.0] * 4 + [70.0, 80.0, 90.0],
         "rain": [3.0, 4.0] * 4 + [5.0, 6.0, None],
         "y": [0.0, 1.0] * 4 + [None, 1.0, 1.0]},
        [{"op": "filter_rows", "column": "area", "compare": "!=",
          "value": "南"},
         {"op": "label_encode", "columns": ["sky"]},
         {"op": "drop_missing", "columns": ["rain"]},
         {"op": "drop_columns", "columns": ["area"]}]
    )
    assert info["written"]["columns"] == {
        "sky": {"type": "text", "kinds": 2, "values": ["晴", "雨"]},
        "area": {"type": "text", "kinds": 2},
        "wind": {"type": "float", "kinds": 2, "values": [1.0, 2.0]},
        "rain": {"type": "float", "kinds": 2, "values": [3.0, 4.0]}
    }


def test_marks_carry_only_numbers_and_flags(tmp_path: Path) -> None:
    # 条件で印の列を作って元の列を落としたとき, 数と真偽は値を書き, 文字と型の
    # 混ざった列は型と種類の数だけ. 元の列も残せば, 文字も値を書く
    marks = [
        {"op": "condition", "column": name, "compare": "==", "value": value,
         "name": f"is_{name}"}
        for name, value in (("sky", "雪"), ("age", 30), ("paid", True),
                            ("code", "不明"), ("plan", "A"))
    ]
    info = record(
        tmp_path,
        {"sky": ["晴", "雨", "雪"] * 4, "age": [20, 30, 40] * 4,
         "paid": [True, False, False] * 4, "code": [1, "1", "不明"] * 4,
         "plan": ["A", "B", "C"] * 4, "memo": ["甲", "乙", None] * 4,
         "y": [0, 1] * 6},
        [*marks,
         {"op": "condition", "column": "memo", "compare": "notna",
          "name": "noted"},
         {"op": "drop_columns",
          "columns": ["sky", "age", "paid", "code", "memo"]}]
    )
    assert info["written"]["columns"] == {
        "sky": {"type": "text", "kinds": 3},
        "age": {"type": "integer", "kinds": 3, "values": [20, 30, 40]},
        "paid": {"type": "boolean", "kinds": 2, "values": [False, True]},
        "code": {"type": "mixed", "kinds": 3},
        "plan": {"type": "text", "kinds": 3, "values": ["A", "B", "C"]},
        "memo": {"type": "text", "kinds": 2}
    }


@pytest.mark.parametrize("mark", [{"name": "ours"}, {}])
def test_dropped_names_and_birthdays_leave_no_values(
    tmp_path: Path, mark: dict
) -> None:
    """
    印か月だけを残して外した担当者と生年月日が, 記録に残らないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    mark: dict
        印の列の名前 (無ければ, 担当者の列をそのまま印に変える)

    Returns
    ----------
    None
    """
    count = 30
    staff = [f"担当{number:02d}" for number in range(count)]
    born = [f"19{60 + number}-03-0{number % 9 + 1}" for number in range(count)]
    dropped = [{"op": "drop_columns", "columns": ["staff"]}] if mark else []
    info = record(
        tmp_path,
        {"staff": staff, "born": pd.to_datetime(born),
         "joined": [f"{day} 09:00" for day in born], "y": [0, 1] * 15},
        [{"op": "condition", "column": "staff", "compare": "in",
          "value": staff[:2], **mark}, *dropped,
         {"op": "datetime_parts", "columns": ["born", "joined"],
          "parts": ["month"]},
         {"op": "one_hot", "columns": ["born_month"]}]
    )
    assert [item["name"] for item in info["features"]] == [
        mark.get("name", "staff"), "joined_month", "born_month=3"
    ]
    assert info["written"]["columns"] == {
        "staff": {"type": "text", "kinds": count},
        "born": {"type": "datetime", "kinds": count},
        "joined": {"type": "text", "kinds": count}
    }
    text = (tmp_path / "ds" / "dataset.yaml").read_text(encoding="utf-8")
    for value in staff + born:
        assert value not in text


def test_unused_columns_leave_no_values(tmp_path: Path) -> None:
    """
    モデルの入力に使わない列の値が, 記録に残らないことを確かめる関数

    データセットは人に渡すことがあるので, 氏名や会員の番号などを落として
    書き出したら, dataset.yaml のどこにも値が無いことを約束する

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    count = 12
    info = record(
        tmp_path,
        {
            # 途中で落とす列 (落とす前に, 書き方をそろえる手順がかかる)
            "name": ["佐藤", "鈴木", "高橋"] * 4,
            # 行を選ぶためだけに読み, その後に落とす列
            "state": ["在籍", "在籍", "退会"] * 4,
            # 過去の値を会員ごとに分けるためだけの番号
            "member": ["M771", "M772", "M771"] * 4,
            # 重なりを見るためだけに読む列
            "mail": [f"宛先{number}" for number in range(count)],
            # 条件の列を作った後で, 作った列ごと落とす列
            "age": [8801, 8802, 8803] * 4,
            # 分割を分けるためだけの列
            "family": [f"F{number % 4}" for number in range(count)],
            "spend": np.arange(count) + 0.5,
            "y": [0, 1] * 6
        },
        [
            {"op": "normalize_text", "columns": ["name"]},
            {"op": "filter_rows", "column": "state", "compare": "!=",
             "value": "不明"},
            {"op": "drop_duplicates", "columns": ["mail"]},
            {"op": "lag", "columns": ["spend"], "lags": [1],
             "by": ["member"]},
            {"op": "condition", "column": "age", "compare": ">=",
             "value": 8802, "name": "old"},
            {"op": "drop_columns", "columns": [
                "name", "state", "member", "mail", "age", "old", "family"
            ]},
            {"op": "impute", "columns": ["spend_lag1"]}
        ],
        split={"method": "group", "column": "family", "valid": 0.25}
    )
    columns = info["written"]["columns"]

    # 行を選ぶ, 分けるために読む列は型と種類の数だけ. 他の使わない列は名前も
    # 無い
    assert set(columns) == {"state", "member", "mail", "spend"}
    for name in ("state", "member", "mail"):
        assert set(columns[name]) == {"type", "kinds"}
    text = yaml.safe_dump({**info, "created_at": ""}, allow_unicode=True)
    for value in ("佐藤", "鈴木", "高橋", "在籍", "退会", "M771", "M772",
                  "宛先", "8801", "8802", "8803", "F0", "F1", "F2", "F3"):
        assert value not in text


def test_grouping_key_leaves_no_values(tmp_path: Path) -> None:
    # 会員ごとにまとめるためだけの番号は, 型と種類の数だけ. 学習用の元の行も
    # 決まらないので, 入力の列は型だけ
    info = record(
        tmp_path,
        {"member": ["M771", "M772", "M773"] * 4, "spend": np.arange(12.0),
         "town": ["札幌", "札幌", "那覇"] * 4, "y": [0, 1, 0] * 4},
        [{"op": "aggregate_rows", "by": ["member"],
          "columns": ["spend"]},
         {"op": "drop_columns", "columns": ["member"]}]
    )
    assert info["written"]["columns"] == {
        "member": {"type": "text", "kinds": 3},
        "spend": {"type": "float"}, "town": {"type": "text"}
    }
    text = yaml.safe_dump(info, allow_unicode=True)
    for value in ("M771", "M772", "M773", "札幌", "那覇"):
        assert value not in text


def test_made_columns_lead_back_to_the_original(tmp_path: Path) -> None:
    # 前処理で作った列だけが入力に残っても, 元の列の値が分かる. 日時の一部だけを
    # 残した列は, 型と種類の数だけ
    count = 12
    info = record(
        tmp_path,
        {"plan": ["A", "B", "C"] * 4, "age": [20, 30, 40] * 4,
         "day": pd.date_range("2024-01-30", periods=count),
         "stock": [1.0, None, 3.0] * 4, "sold": np.arange(count) % 4,
         "spend": np.arange(count) % 5, "y": [0, 1] * 6},
        [
            {"op": "one_hot", "columns": ["plan"]},
            {"op": "condition", "column": "age", "compare": ">=",
             "value": 30, "name": "adult"},
            {"op": "datetime_parts", "columns": ["day"]},
            {"op": "lag", "columns": ["sold"], "lags": [1]},
            {"op": "lag", "columns": ["spend"], "lags": [], "windows": [2],
             "gap": 2},
            {"op": "impute", "columns": ["stock"], "indicator": True},
            {"op": "drop_columns",
             "columns": ["age", "sold", "spend", "stock"]}
        ]
    )
    names = {item["name"] for item in info["features"]}
    assert {"plan=A", "adult", "day_month", "sold_lag1", "spend_mean2_gap2",
            "stock_missing"} <= names
    assert not names & {"plan", "age", "day", "sold", "spend", "stock"}
    columns = info["written"]["columns"]
    assert list(columns) == ["plan", "age", "day", "stock", "sold", "spend"]
    # 欠損かどうかだけを使う列は, 値が届かないので型と種類の数だけ
    assert columns.pop("stock") == {"type": "float", "kinds": 2}
    assert columns.pop("day") == {"type": "datetime", "kinds": count}
    assert all("values" in entry for entry in columns.values())


def test_past_values_of_the_target_are_an_input(tmp_path: Path) -> None:
    # 目的の列の過去の値で予測するなら, 目的の列も入力. 分類でなければ
    # クラスは書かない
    info = record(
        tmp_path,
        {"t": pd.date_range("2024-01-01", periods=9), "y": np.arange(9.0)},
        [{"op": "lag", "columns": ["y"], "lags": [1]}],
        task="forecasting", kind="timeseries", roles={"time": "t"}
    )
    assert "target" not in info["written"]
    assert info["written"]["columns"]["y"]["kinds"] == 9
    assert read_written(info).find("1") == (None, None, "lost")


def test_items_record_only_the_classes(tmp_path: Path) -> None:
    # 画像などは入力の列が無いので, 分類の正解だけを書く
    frame = pd.DataFrame({"path": ["a", "b"] * 5, "y": [1, 2] * 5})
    data = Data(
        kind="pointcloud", frame=frame, source={},
        item_loader=lambda index: np.zeros((8, 3), dtype=np.float32)
    )
    recipe = {
        "target": "y", "task": "classification", "steps": [condition(2)],
        "split": WHOLE, "item_steps": []
    }
    info = export_dataset(data, recipe, tmp_path / "ds")
    assert set(info["written"]) == {"version", "target"}
    assert read_written(info).names == ["1", "2"]

    # 分類でなければ, 書くことが無いので項目ごと無い
    info = export_dataset(data, {**recipe, "task": "regression"},
                          tmp_path / "other")
    assert "written" not in info


def test_record_is_the_same_whatever_the_row_order(tmp_path: Path) -> None:
    # 同じデータなら, 行の並びが違っても同じ記録
    columns = {"plan": ["B", "A", "C"] * 4, "y": [2, 1, 3] * 4}
    first = record(tmp_path, columns, [condition(2)])["written"]
    turned = {name: values[::-1] for name, values in columns.items()}
    assert record(tmp_path, turned, [condition(2)])["written"] == first


def test_mark_changes_only_once_by_writing_again(tmp_path: Path) -> None:
    """
    前の版で書いたデータセットの目印 (dataset.yaml の中身) が, 書き出し直した
    ときに 1 度だけ変わることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 前の版の説明 (written が無いほかは同じ)
    pd.DataFrame({"x": range(20), "y": [0, 1] * 10}).to_csv(
        tmp_path / "table.csv", index=False
    )
    data = load_data(tmp_path / "table.csv")
    recipe = {"target": "y", "task": "classification",
              "split": {"valid": 0.2, "seed": 0}}
    export_dataset(data, recipe, tmp_path / "ds")
    path = tmp_path / "ds" / "dataset.yaml"
    info = yaml.safe_load(path.read_text(encoding="utf-8"))
    del info["written"]
    old = yaml.safe_dump(info, allow_unicode=True, sort_keys=False)
    path.write_text(old, encoding="utf-8")

    # 読んで使うだけなら, 目印は変わらない
    dataset = load_dataset(tmp_path / "ds")
    dataset.transform(data.frame)
    assert read_written(dataset.info) is None
    assert path.read_text(encoding="utf-8") == old

    # 書き出し直すと 1 度だけ変わり, 2 度目からは変わらない
    export_dataset(data, recipe, tmp_path / "ds", overwrite=True)
    new = path.read_bytes()
    assert new != old.encode("utf-8")
    export_dataset(data, recipe, tmp_path / "ds", overwrite=True)
    assert path.read_bytes() == new


@pytest.mark.parametrize("found", [
    None, "なし", {"target": {}}, {"version": 2, "target": {}}
])
def test_unknown_record_is_ignored(found: Any) -> None:
    # 記録が無いか, 知らないバージョンなら, 前の版のデータセットと同じ扱い
    info = {"classes": ["0", "1"]}
    if found is not None:
        info["written"] = found
    assert read_written(info) is None


def test_record_made_later_from_the_same_table(tmp_path: Path) -> None:
    # 記録の無いデータセットでも, 元の表があれば後から同じ記録を作れる
    columns = {"x": np.arange(10.0), "y": ["01", "02"] * 5}
    info = record(tmp_path, columns, [ENCODE])
    dataset = load_dataset(tmp_path / "ds")
    frame = pd.DataFrame(columns)
    kept = info.pop("written")
    made = describe_written(info, dataset.recipe, frame, list(range(10)))
    assert made == kept

    # 学習用の行が分からなければ, 入力の列は型だけ
    made = describe_written(info, dataset.recipe, frame)
    assert made["columns"] == {"x": {"type": "float"}}

    # 元の表が無くても, 番号を付けた値は当てはめた値に残っている
    made = describe_written(info, dataset.recipe, None)
    assert "columns" not in made
    assert read_written({**info, "written": made}).find("02") == (
        1, "02", ""
    )


def test_table_of_another_time_gives_no_record(tmp_path: Path) -> None:
    # 中身の違う表からは, クラスの対応を作らない
    columns = {"x": np.arange(10.0), "y": [1, 2] * 5}
    info = record(tmp_path, columns, [condition(2)])
    dataset = load_dataset(tmp_path / "ds")
    del info["written"]
    other = pd.DataFrame({**columns, "y": [1] * 10})
    made = describe_written(info, dataset.recipe, other)
    assert "target" not in made
    assert read_written({**info, "written": made}).find("1") == (
        None, None, "lost"
    )
