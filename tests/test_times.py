from typing import Optional

import pandas as pd
import pytest

from ml_eda import find_time_format
from ml_eda.recipe import apply_cast


def words(*values: Optional[str]) -> pd.Series:
    """
    文字の列を作る関数

    Parameters
    ----------
    *values: Optional[str]
        値

    Returns
    ----------
    column: pd.Series
        表を文字のまま読んだときと同じ型の列
    """
    column = pd.Series(list(values), dtype=object)

    return column


@pytest.mark.parametrize(("values", "form", "read"), [
    (("2026-12-01 10:00:03", "2026-12-01 10:00:03.5", "2026-12-02"),
     "ISO8601", "2026-12-01 10:00:03 | 2026-12-01 10:00:03.500 | 2026-12-02"),
    (("2026/2/1 9:05", None), "ISO8601", "2026-02-01 09:05 | "),
    (("2026:12:01 10:00:03", "2026:12:02 10:00:01"), "%Y:%m:%d %H:%M:%S",
     "2026-12-01 10:00:03 | 2026-12-02 10:00:01"),
    (("2026年12月1日 10時0分3秒",), "%Y年%m月%d日 %H時%M分%S秒",
     "2026-12-01 10:00:03"),
    (("01/02/2026 10:00", "13/02/2026 10:00"), "%d/%m/%Y %H:%M",
     "2026-02-01 10:00 | 2026-02-13 10:00"),
    (("01/02/2026 1:00 PM", "02/13/2026 1:00 AM"), "%m/%d/%Y %I:%M %p",
     "2026-01-02 13:00 | 2026-02-13 01:00"),
    ((" 2026-12-01T10:00:03Z ", "2026-12-01T19:00:04+09:00"), "ISO8601",
     "2026-12-01 10:00:03+00:00 | 2026-12-01 10:00:04+00:00"),
    (("20261130", "20261201"), "%Y%m%d", "2026-11-30 | 2026-12-01"),
    # 欠けた値のある列を表計算などで書き出すと, 小数になる
    (("20261201100059.0", None, "20261201100100.0"), "%Y%m%d%H%M%S",
     "2026-12-01 10:00:59 |  | 2026-12-01 10:01:00")
])
def test_formats_are_found(values: tuple, form: str, read: str) -> None:
    """
    全ての値を読める読み方を見つけ, その読み方の手順で, どの行も正しい日時になるこ
    とを確かめる関数

    Parameters
    ----------
    values: tuple
        文字の日時
    form: str
        正しい読み方
    read: str
        正しい日時 (欠けた値は空)

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({"at": words(*values)})
    found = find_time_format(frame["at"])
    assert found["format"] == form
    assert not {"unread", "either", "offsets"} & set(found)

    step = {"columns": ["at"], "to": "datetime", "format": form}
    result = apply_cast(frame, step, {})
    expected = [pd.Timestamp(value) if value else pd.NaT
                for value in read.split(" | ")]
    assert [time is pd.NaT and wanted is pd.NaT or time == wanted
            for time, wanted in zip(result["at"], expected)] == (
        [True] * len(values)
    )


def test_unsure_formats_are_told() -> None:
    """
    日と月のどちらが先か決まらない値, 読めない値, 時差の付いた値と付かない値の混ざ
    りを, 値の例と一緒に返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    either = find_time_format(words("02/02/2026", "01/02/2026"))["either"]
    assert either == ["01/02/2026", "2026-02-01", "2026-01-02"]

    # 日と月が同じ値だけなら, どちらの順で読んでも変わらない
    assert "either" not in find_time_format(words("01/01/2026", "02/02/2026"))

    unread = find_time_format(words("2026-12-01", "不明", "2026-12-02", "後"))
    assert unread["unread"] == [2, "不明"]
    assert unread["example"] == ["2026-12-01", "2026-12-01"]
    assert find_time_format(words("はじめ", "なか")) is None
    assert find_time_format(words(None)) is None

    offsets = find_time_format(words(
        "2026-12-01 10:00:04", "2026-12-01 10:00:03+09:00"
    ))["offsets"]
    assert offsets == ["2026-12-01 10:00:03+09:00", "2026-12-01 10:00:04"]


@pytest.mark.parametrize("values", [
    ("0001", "0002"), ("1201", "1202"), ("20261201", "20261301"),
    ("20261201", "202612"), ("30001201",), ("202612011000",),
    ("1764547203000",), (None,)
])
def test_plain_numbers_are_not_dates(values: tuple) -> None:
    """
    数字だけの列は, 全てが年月日の 8 桁か, 秒まで続けた 14 桁のときのほかは, 日時と
    みなさないことを確かめる関数

    Parameters
    ----------
    values: tuple
        数字だけの文字

    Returns
    ----------
    None
    """
    assert find_time_format(words(*values)) is None


@pytest.mark.parametrize("values", [
    ("0000-01", "0000-02"), ("0000-00", "0000-13"), ("0000/01", "0000/02"),
    ("0000-01-01", "0000-01-02"), ("-3", "-2.5", "0.5"), (".5", ".25")
])
def test_years_before_one_are_unread(values: tuple) -> None:
    """
    場面とコマの番号や, 負の数のように, 西暦 1 年より前とも読める値は, 止まらずに読め
    ない値に数えることを確かめる関数

    Parameters
    ----------
    values: tuple
        西暦 1 年より前とも読める文字

    Returns
    ----------
    None
    """
    assert find_time_format(words(*values)) is None
    for mixed in ((*values, "2026-12-01"), ("2026-12-01", *values)):
        found = find_time_format(words(*mixed))
        assert found["example"] == ["2026-12-01", "2026-12-01"]
        assert found["unread"] == [len(values), values[0]]


@pytest.mark.parametrize("value, shown", [
    ("0001-01", "0001-01-01"), ("0099-01-02", "0099-01-02"),
    ("0999-12-03 10:00", "0999-12-03 10:00:00"), ("9999-12", "9999-12-01"),
    ("0001-01-01T00:00:00+09:00", "0001-01-01 00:00:00")
])
def test_first_and_last_years_are_read(value: str, shown: str) -> None:
    """
    西暦 1 年と 9999 年の日時は読めることを確かめる関数. 時差のために, 協定世界時では
    西暦 1 年より前になる値も含む

    Parameters
    ----------
    value: str
        文字の日時
    shown: str
        書き直した日時

    Returns
    ----------
    None
    """
    if pd.isna(pd.to_datetime(value, errors="coerce", format="ISO8601")):
        pytest.skip("西暦 1678 年から 2262 年までしか読めない版の pandas")
    found = find_time_format(words(value))
    assert found == {"format": "ISO8601", "example": [value, shown]}


@pytest.mark.parametrize("kind", ["float", "Int64"])
def test_number_columns_are_read(kind: str) -> None:
    """
    数の型の列に入った日時も, 欠けた値を残して読めることを確かめる関数

    Parameters
    ----------
    kind: str
        列の型

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({
        "at": pd.Series([20261201100059, None, 20261201100100], dtype=kind)
    })
    found = find_time_format(frame["at"])
    assert found["example"] == ["20261201100059", "2026-12-01 10:00:59"]
    times = apply_cast(frame, {
        "columns": ["at"], "to": "datetime", "format": found["format"]
    }, {})["at"]
    assert times.isna().tolist() == [False, True, False]
    assert times[2] - times[0] == pd.Timedelta(seconds=1)


@pytest.mark.parametrize(("values", "step", "told"), [
    (("2026-12-01 10:00:03+09:00", "2026-12-01 10:00:04"),
     {"to": "datetime", "format": "ISO8601"},
     "at に、時差の付いた日時 (2026-12-01 10:00:03+09:00 など) と、付かない"),
    (("2026-12-01",), {"to": "datetime", "format": "%Q"},
     "日時の書き方を読めません: %Q"),
    (("2026-12-01",), {"to": "str", "format": "ISO8601"},
     "変換後の型が datetime のときだけ書けます")
])
def test_wrong_formats_are_refused(
    values: tuple, step: dict, told: str
) -> None:
    """
    比べられない時差の混ざりと, 書式でない読み方では止まることを確かめる関数

    Parameters
    ----------
    values: tuple
        文字の日時
    step: dict
        型を変える手順の引数
    told: str
        エラーの文に入る言葉

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({"at": words(*values)})
    with pytest.raises(ValueError) as error:
        apply_cast(frame, {"columns": ["at"], **step}, {})
    assert told in str(error.value)
