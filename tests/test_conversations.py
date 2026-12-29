"""
1 つのセルに会話 (発言の並び) を持つ列の読み方のテスト
"""

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    describe_conversations, export_dataset, is_conversation, load_data,
    load_dataset, profile, read_conversation
)
from ml_eda.conversations import CONVERSATION_FAULTS, conversation_start
from ml_eda.pipeline import group_keys


def talk(*texts: str, first: Optional[str] = None) -> list[dict]:
    """
    user から交互に話す会話を作る関数

    Parameters
    ----------
    *texts: str
        発言の文
    first: Optional[str] = None
        先頭に置く system の発言

    Returns
    ----------
    messages: list[dict]
        role と content の辞書の並び
    """
    messages = [] if first is None else [{"role": "system", "content": first}]
    messages += [
        {"role": ("user", "assistant")[place % 2], "content": text}
        for place, text in enumerate(texts)
    ]

    return messages


def shared(messages: list[dict]) -> list[dict]:
    """
    会話を, from と value の書き方に直す関数

    Parameters
    ----------
    messages: list[dict]
        role と content の辞書の並び

    Returns
    ----------
    turned: list[dict]
        from と value の辞書の並び
    """
    names = {"user": "human", "assistant": "gpt", "system": "system"}
    turned = [{"from": names[message["role"]], "value": message["content"]}
              for message in messages]

    return turned


# 往復の数, system の有無, 「"」と改行と日本語の違う会話
TALKS = [
    talk(f"q{place}", "None", "あ", f'"{place}"\n"', first="s")
    if place % 3 else talk(f"q{place}", str(place))
    for place in range(24)
]


@pytest.mark.parametrize("name", [
    "a.jsonl", "a.json", "a.csv", "a.parquet"
])
@pytest.mark.parametrize("style", ["role", "from"])
@pytest.mark.parametrize("alone", [True, False])
def test_files_give_same_conversations(
    tmp_path: Path, name: str, style: str, alone: bool
) -> None:
    """
    どの形式のファイルでも, 書き出したデータセットから, 元と同じ会話が読め
    ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        ファイルの名前
    style: str
        発言のキーの書き方
    alone: bool
        会話のほかに列が無いか

    Returns
    ----------
    None
    """
    column = [shared(item) if style == "from" else item for item in TALKS]
    rows = [{"messages": item, **({} if alone else {"number": place})}
            for place, item in enumerate(column)]
    path = tmp_path / name
    if name.endswith("jsonl"):
        path.write_text("\n".join(
            json.dumps(row, ensure_ascii=False) for row in rows
        ), encoding="utf-8")
    elif name.endswith("json"):
        path.write_text(json.dumps(rows), encoding="utf-8")
    elif name.endswith("csv"):
        # 並びは, Python の書き方 ('role': 'user') の文字になる
        pd.DataFrame(rows).to_csv(path, index=False)
    else:
        pytest.importorskip("pyarrow")
        pd.DataFrame(rows).to_parquet(path)
    data = load_data(path, as_written=["messages"])
    assert data.kind == "table"
    assert all(isinstance(value, str) for value in data.frame["messages"])
    profile(data)
    export_dataset(data, {
        "format_version": 1, "task": "none", "steps": [],
        "split": {"method": "random", "valid": 0.25, "test": 0.25, "seed": 0}
    }, tmp_path / "dataset")
    frames = load_dataset(tmp_path / "dataset").frames
    read = [read_conversation(value) for frame in frames.values()
            for value in frame["messages"]]
    assert len(read) == len(TALKS) and all(
        item.fault is None and not item.cut for item in read
    )
    assert sorted(json.dumps(item.messages) for item in read) == sorted(
        map(json.dumps, TALKS)
    )


def test_numbers_in_conversations_stay(tmp_path: Path) -> None:
    """
    発言と一緒に書いてある数は, 文字に変えずに残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = tmp_path / "a.jsonl"
    written = [{"role": "user", "content": "x", "weight": 0.5},
               {"role": "assistant", "content": "y", "weight": 1}]
    path.write_text("\n".join(
        json.dumps({"messages": written, "code": code})
        for code in ("001", "None")
    ), encoding="utf-8")
    frame = load_data(path, as_written=["messages", "code"]).frame
    assert json.loads(frame["messages"][0]) == written
    assert list(frame["code"]) == ["001", "None"]


@pytest.mark.parametrize("cell", [
    ["a", "b"], [1, 2], [{"name": "x"}], {"answers": ["a"]}
])
def test_other_lists_stop(tmp_path: Path, cell: Any) -> None:
    """
    会話でない並びまで文字にすると, かっこや引用符を文として学ぶので, 止める
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    cell: Any
        セルの値

    Returns
    ----------
    None
    """
    path = tmp_path / "a.jsonl"
    path.write_text("\n".join(
        json.dumps({"q": "x", "a": value}) for value in (cell, cell)
    ), encoding="utf-8")
    name = "a.answers" if isinstance(cell, dict) else "a"
    with pytest.raises(ValueError, match="文字のまま読めません"):
        load_data(path, as_written=[name])


@pytest.mark.parametrize("name", ["a.jsonl", "a.parquet"])
@pytest.mark.parametrize("broken", [
    [], [{"role": None, "content": "x"}, {"role": "assistant", "content": "y"}]
])
def test_broken_rows_do_not_stop_reading(
    tmp_path: Path, name: str, broken: list
) -> None:
    """
    会話の形でない行が混ざっていても列を読み, その行を理由 form に数えること
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        ファイルの名前
    broken: list
        会話の形でない行

    Returns
    ----------
    None
    """
    rows, path = [talk("x", "y"), broken, talk("z", "w")], tmp_path / name
    if name.endswith("jsonl"):
        path.write_text("\n".join(
            json.dumps({"messages": item}) for item in rows
        ), encoding="utf-8")
    else:
        pytest.importorskip("pyarrow")
        pd.DataFrame({"messages": rows}).to_parquet(path)
    column = load_data(path, as_written=["messages"]).frame["messages"]
    assert all(isinstance(value, str) for value in column)
    assert json.loads(column[1]) == broken
    result = describe_conversations(column)
    assert (result["rows"], result["usable"]) == (3, 2)
    assert [(item["fault"], item["rows"], item["example"])
            for item in result["faults"]] == [("form", 1, 1)]


@pytest.mark.parametrize("value, found", [
    (talk("x", "y"), True), (shared(talk("x", "y")), True),
    (np.array(talk("x", "y"), dtype=object), True),
    ('{"id": 1, "messages": [{"role": "user", "content": "x"}]}', True),
    (" [{'value': 'x', 'from': 'human'}]", True),
    ("[1] と {2} を足す", False), ('{"items": [{"name": "x"}]}', False),
    ("[{", False), ("[]", False), ("", False), ("role", False), (3, False),
    (float("nan"), False), (None, False), ({"role": "user"}, False),
])
def test_conversations_are_told_from_texts(value: Any, found: bool) -> None:
    """
    会話と, 文や JSON の答えを見分けることを確かめる関数

    Parameters
    ----------
    value: Any
        セルの値
    found: bool
        会話か

    Returns
    ----------
    None
    """
    assert is_conversation(value) is found


@pytest.mark.parametrize("messages, fault", [
    (talk("x", "y", "z", "w", first="s"), None),
    ([{"role": "User ", "content": 5}, {"role": "bot", "text": "y"}], None),
    ([{"role": None, "from": "human", "content": None, "value": "x"},
      {"role": "assistant", "content": "y", "tool_calls": None}], None),
    ([{"role": "user", "content": [{"type": "text", "text": "x"}]},
      {"role": "assistant", "content": "y"}], None),
    (talk("x"), "answer"), (talk(first="s"), "answer"),
    (talk("x", " "), "empty"), (talk("x", "y")[::-1], "order"),
    ([*talk("x", "y"), *talk(first="s"), *talk("x", "y")], "order"),
    ([*talk("x", "y"), *talk(first=" ")], None), (talk(first=""), "answer"),
    ([*talk("x"), *talk("x", "y")], "order"),
    ([{"role": "customer", "content": "x"}, *talk("x", "y")], "role"),
    ([*talk("x", "y"), {"role": "tool", "content": "1"}], "tool"),
    ([*talk("x"), {"role": "assistant", "content": None,
                   "tool_calls": [{"id": 1}]}], "tool"),
    ([{"role": "user", "content": [{"type": "image_url"}]},
      *talk("x", "y")[1:]], "media"),
    ("ただの文", "form"), ([], "form"),
])
def test_unusable_conversations_have_reasons(
    messages: Any, fault: Optional[str]
) -> None:
    """
    学習に使えない会話に, 理由を付けることを確かめる関数

    Parameters
    ----------
    messages: Any
        セルの値
    fault: Optional[str]
        理由

    Returns
    ----------
    None
    """
    conversation = read_conversation(messages)
    assert conversation.fault == fault
    assert bool(conversation.messages) is (fault is None)
    assert fault is None or fault in CONVERSATION_FAULTS


def test_empty_system_is_left_out() -> None:
    """
    中身が空の system の発言は, 無いものとして扱うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for first in ("", " \n"):
        assert read_conversation(talk("x", "y", first=first)) == (
            talk("x", "y"), None, False
        )


@pytest.mark.parametrize("calls, fault", [
    ([], None), ([{"id": 1}], "tool"), ([{"id": 1}, {"id": 2}], "tool")
])
def test_arrays_of_calls_are_read(calls: list, fault: Optional[str]) -> None:
    """
    parquet を読んだままのセルでは, 道具の呼び出しも配列になるので, その長さ
    で見分けることを確かめる関数

    Parameters
    ----------
    calls: list
        道具の呼び出し
    fault: Optional[str]
        理由

    Returns
    ----------
    None
    """
    messages = np.array([
        {**item, "tool_calls": np.array(calls, dtype=object)}
        for item in talk("x", "y")
    ], dtype=object)
    assert read_conversation(messages).fault == fault


def test_waiting_user_is_cut() -> None:
    """
    最後に残った答えの無い発言だけを除くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    conversation = read_conversation(talk("x", "y", "z"))
    assert conversation.messages == talk("x", "y")
    assert conversation.cut and conversation.fault is None


def test_spaces_around_texts_are_dropped() -> None:
    """
    発言の前後の空白だけを除き, 途中の空白と改行は残すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    conversation = read_conversation(talk("x  1\n2 ", "\ny\n", first=" z "))
    assert conversation.messages == talk("x  1\n2", "y", first="z")


def test_counts_by_reason() -> None:
    """
    欠損を除いた件数と, 理由ごとの件数を, 多い順に返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    column = pd.Series([
        json.dumps(item) for item in (
            talk("x", "y"), talk("x"), talk("x", "y", "z"), talk("x", ""),
            talk("x")
        )
    ] + [None])
    result = describe_conversations(column)
    assert {key: result[key] for key in ("rows", "usable", "cut")} == {
        "rows": 5, "usable": 2, "cut": 1
    }
    assert [(item["fault"], item["rows"], item["example"])
            for item in result["faults"]] == [
        ("answer", 2, 1), ("empty", 1, 3)
    ]
    assert result["faults"][0]["label"] == "assistant の発言が無い"


@pytest.mark.parametrize("written", [True, False])
@pytest.mark.parametrize("method", ["group", "group_time"])
def test_same_beginnings_stay_together(
    tmp_path: Path, written: bool, method: str
) -> None:
    """
    初めの user の発言までが同じ会話は, 書き方や続きが違っても同じ分割に入り,
    system だけが同じ会話は分かれることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    written: bool
        文字のまま読むか
    method: str
        分割のしかた

    Returns
    ----------
    None
    """
    column = []
    for place in range(40):
        asked = f"q{place}"
        column += [talk(asked, "a", first="s"),
                   shared(talk(f" {asked}", "b", "c", "d", first="s"))]
    path = tmp_path / "a.jsonl"
    path.write_text("\n".join(
        json.dumps({"messages": item, "day": f"2024-01-{1 + place // 4:02}"})
        for place, item in enumerate(column)
    ), encoding="utf-8")
    data = load_data(path, time_column="day", kind="table",
                     as_written=["messages"] if written else None)
    export_dataset(data, {
        "format_version": 1, "task": "none", "steps": [], "split": {
            "method": method, "column": "messages", "valid": 0.2,
            "test": 0.2, "seed": 0
        }
    }, tmp_path / "dataset")
    starts = {
        split: [read_conversation(value).messages[1]["content"].strip()
                for value in frame["messages"]]
        for split, frame in load_dataset(tmp_path / "dataset").frames.items()
    }
    assert all(starts[split] for split in ("train", "valid", "test"))
    assert all(names.count(name) == 2 for names in starts.values()
               for name in names)


def test_other_groups_do_not_change() -> None:
    """
    会話でない列のグループの鍵は, 今までと同じ (値の文字. 欠損は None) こと
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for values in (["b", None, "[x]", "{"], [1, None, 2]):
        column = pd.Series(values)
        pd.testing.assert_series_equal(
            group_keys(column), column.astype(str).where(column.notna(), None)
        )
    assert conversation_start("ただの文") is None
    assert conversation_start(talk("x", "y", first="s")) != (
        conversation_start(talk("x", "y", first="t"))
    )


def test_empty_system_does_not_change_beginning() -> None:
    """
    中身が空の system のある会話と, system の無い会話が, 同じ始まりになること
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert conversation_start(talk("x", "y", first="")) == (
        conversation_start(talk("x", "z"))
    )
