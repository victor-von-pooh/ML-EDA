"""
同じ列の表を縦につなぐ読み込み (load_tables) のテスト
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from ml_eda import Data, load_data, load_tables
from ml_eda.pipeline import shared_source


def write_days(path: Path, start: str, days: int, rain: float = 0.0) -> Path:
    """
    1 日 1 行の天気の表を CSV に書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    start: str
        最初の日付
    days: int
        日の数
    rain: float = 0.0
        降水量に足す値 (同じ日で値の違う行を作るため)

    Returns
    ----------
    path: Path
        書いたファイル
    """
    # 日付, 気温, 降水量の列 (値は日付から決め, 同じ日は同じ値)
    dates = pd.date_range(start, periods=days, freq="D")
    frame = pd.DataFrame({
        "日付": dates.strftime("%Y/%m/%d"),
        "気温": [10.0 + day % 7 for day in dates.day_of_year],
        "降水量": [float(day % 3) + rain for day in dates.day_of_year],
    })
    frame.to_csv(path, index=False)

    return path


def test_joins_periods_and_drops_overlap(tmp_path: Path) -> None:
    """
    期間を分けた表をつなぎ, 端の重なる行を外して時刻の順に並べることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 月 1 日から 20 日と, 20 日から 2 月 8 日 (20 日が重なる). 後の
    # 期間を先に渡しても時刻の順になる
    first = write_days(tmp_path / "1月.csv", "2024-01-01", 20)
    second = write_days(tmp_path / "2月.csv", "2024-01-20", 20)
    data = load_tables([second, first])

    assert isinstance(data, Data)
    assert data.kind == "timeseries"
    assert data.roles["time"] == "日付"
    assert len(data.frame) == 39
    assert data.frame["日付"].is_monotonic_increasing
    assert not data.frame["日付"].duplicated().any()
    parts = data.source["parts"]
    assert [Path(part["path"]).name for part in parts] == [
        "2月.csv", "1月.csv"
    ]
    assert [part["rows"] for part in parts] == [20, 20]
    assert [part["dropped"] for part in parts] == [0, 1]
    json.dumps(data.source)
    assert data.source["path"] == str(second.resolve())
    assert data.source["size"] == second.stat().st_size
    assert data.source["loader"] == "csv"
    assert data.source["options"] == {}
    assert data.source["encoding"]


def test_options_are_kept_for_one_file(tmp_path: Path) -> None:
    """
    記録する設定につないだファイルが入らず, 同じ設定で 1 つのファイルを
    読み直せることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 日時の列を指定してつなぎ, 記録した読み込みと設定で 1 つを読む
    first = write_days(tmp_path / "a.csv", "2024-01-01", 5)
    second = write_days(tmp_path / "b.csv", "2024-01-06", 5)
    data = load_tables([first, second], time_column="日付")
    again = load_data(
        second, loader=data.source["loader"], **data.source["options"]
    )

    assert data.source["options"] == {"time_column": "日付"}
    assert data.kind == "timeseries"
    assert len(data.frame) == 10
    assert again.kind == "timeseries"
    assert len(again.frame) == 5
    assert "parts" not in again.source


def test_time_is_found_after_joining(tmp_path: Path) -> None:
    """
    1 つでは短すぎて時系列と推定されない表も, つないだ後に推定することを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 行の表だけでは日時の列と推定しない
    short = write_days(tmp_path / "short.csv", "2024-01-01", 2)
    long = write_days(tmp_path / "long.csv", "2024-01-03", 5)

    assert load_data(short).kind == "table"
    data = load_tables([short, long])
    assert data.kind == "timeseries"
    assert len(data.frame) == 7


def test_keeps_rows_that_differ_or_repeat_in_one_file(
    tmp_path: Path
) -> None:
    """
    時刻が同じで値の違う行と, 1 つのファイルの中で並ぶ同じ行を残すことを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 つ目の中に同じ行が 2 つある
    first = pd.DataFrame({"店": ["A", "A"], "数": [1, 2]})
    second = pd.DataFrame({"店": ["A", "B", "B"], "数": [3, 5, 5]})
    first.to_csv(tmp_path / "a.csv", index=False)
    second.to_csv(tmp_path / "b.csv", index=False)
    data = load_tables([tmp_path / "a.csv", tmp_path / "b.csv"])

    assert data.kind == "table"
    assert data.frame["数"].tolist() == [1, 2, 3, 5, 5]
    assert [part["dropped"] for part in data.source["parts"]] == [0, 0]

    # 同じ日で値の違う行は時系列でも残す
    days = write_days(tmp_path / "c.csv", "2024-01-01", 5)
    other = write_days(tmp_path / "d.csv", "2024-01-05", 5, rain=0.5)
    joined = load_tables([days, other])
    assert len(joined.frame) == 10


def test_aligns_column_order(tmp_path: Path) -> None:
    """
    列の名前が同じで並びだけが違う表を, 先頭の表の並びにそろえてつなぐ
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 つ目は列の並びが逆
    pd.DataFrame({"x": [1, 2], "y": ["a", "b"]}).to_csv(
        tmp_path / "a.csv", index=False
    )
    pd.DataFrame({"y": ["c"], "x": [3]}).to_csv(
        tmp_path / "b.csv", index=False
    )
    data = load_tables([tmp_path / "a.csv", tmp_path / "b.csv"])

    assert list(data.frame.columns) == ["x", "y"]
    assert data.frame["x"].tolist() == [1, 2, 3]
    assert data.frame["y"].tolist() == ["a", "b", "c"]


def test_different_columns_stop(tmp_path: Path) -> None:
    """
    列の名前が違う表を渡すと, 足りない列と余分な列を挙げて止まることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 つ目は降水量の代わりに日照時間
    first = write_days(tmp_path / "1月.csv", "2024-01-01", 5)
    frame = pd.read_csv(first).rename(columns={"降水量": "日照時間"})
    frame.to_csv(tmp_path / "2月.csv", index=False)

    with pytest.raises(ValueError) as error:
        load_tables([first, tmp_path / "2月.csv"])
    message = str(error.value)
    assert message.startswith("2月.csv の列が 1月.csv と違います。")
    assert message.endswith(
        "1月.csv と 2月.csv のどちらが目的の列になっているかを確認し、"
        "同じ項目を選んで落とし直した表に差し替えてください。"
    )
    assert "2月.csv に無い列は「降水量」です。" in message
    assert "2月.csv にだけある列は「日照時間」です。" in message


def test_different_types_stop(tmp_path: Path) -> None:
    """
    同じ列の型が違う表を渡すと, 列と両方の型を挙げて止まることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 つ目は気温に記号が混ざって文字の列になる
    first = write_days(tmp_path / "1月.csv", "2024-01-01", 5)
    frame = pd.read_csv(first)
    frame["気温"] = frame["気温"].astype(object)
    frame.loc[2, "気温"] = "--"
    frame.to_csv(tmp_path / "2月.csv", index=False)

    with pytest.raises(ValueError) as error:
        load_tables([first, tmp_path / "2月.csv"])
    message = str(error.value)
    assert message == (
        "2月.csv の列「気温」は文字ですが、1月.csv では数です。値の種類が"
        "違う列はつなげません。「--」のような記号が混ざっていないかを "
        "2月.csv で確認し、値の書き方を 1月.csv にそろえた表を選び直して"
        "ください。"
    )


def test_empty_column_matches_any_type(tmp_path: Path) -> None:
    """
    全てが欠損の列は, 他のファイルの型とそろうとみなしてつなぐことを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 つ目のメモの列は全て空, 2 つ目は文字
    pd.DataFrame({"x": [1, 2], "メモ": [None, None]}).to_csv(
        tmp_path / "a.csv", index=False
    )
    pd.DataFrame({"x": [3], "メモ": ["雨"]}).to_csv(
        tmp_path / "b.csv", index=False
    )
    data = load_tables([tmp_path / "a.csv", tmp_path / "b.csv"])

    assert len(data.frame) == 3
    assert data.frame["メモ"].iloc[2] == "雨"


def test_text_column_is_applied_once(tmp_path: Path) -> None:
    """
    文の列を指定すると, つないだ表を文のデータにすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 つの文の表
    pd.DataFrame({"本文": ["晴れ", "雨"]}).to_csv(
        tmp_path / "a.csv", index=False
    )
    pd.DataFrame({"本文": ["くもり"]}).to_csv(tmp_path / "b.csv", index=False)
    data = load_tables(
        [tmp_path / "a.csv", tmp_path / "b.csv"], text_column="本文"
    )

    assert data.kind == "text"
    assert len(data.frame) == 3
    assert data.load_item(2) == "くもり"
    assert list(data.frame.columns) == ["本文", "length", "words"]


def test_bad_inputs_stop(tmp_path: Path) -> None:
    """
    空の並び, 同じファイルの 2 回, 表でない読み込みで止まることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # どれも画面の文で止まる
    first = write_days(tmp_path / "a.csv", "2024-01-01", 3)
    with pytest.raises(ValueError, match="1 つ以上選んでください。"):
        load_tables([])
    with pytest.raises(TypeError, match="ファイルの並びで渡してください。"):
        load_tables(first)
    with pytest.raises(ValueError, match="a.csv が 2 回選ばれています。"):
        load_tables([first, tmp_path / "." / "a.csv"])
    with pytest.raises(ValueError, match="表のファイルだけを選んでください。"):
        load_tables([first], loader="text_lines")
    with pytest.raises(FileNotFoundError):
        load_tables([first, tmp_path / "無い.csv"])


def test_one_file_matches_load_data(tmp_path: Path) -> None:
    """
    ファイルが 1 つだけなら, load_data と同じ表に parts を足して返す
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 同じファイルを 2 つの方法で読む
    path = write_days(tmp_path / "a.csv", "2024-01-01", 10)
    single = load_data(path)
    data = load_tables([path])

    assert data.kind == single.kind
    assert data.roles == single.roles
    pd.testing.assert_frame_equal(data.frame, single.frame)
    assert {
        key: value for key, value in data.source.items() if key != "parts"
    } == single.source
    assert len(data.source["parts"]) == 1


def test_shared_source_keeps_only_names(tmp_path: Path) -> None:
    """
    書き出しの source では, つないだファイルの場所を名前だけにすることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 手元の場所が残らない
    first = write_days(tmp_path / "1月.csv", "2024-01-01", 5)
    second = write_days(tmp_path / "2月.csv", "2024-01-06", 5)
    shared = shared_source(load_tables([first, second]))

    assert [part["name"] for part in shared["parts"]] == [
        "1月.csv", "2月.csv"
    ]
    assert all("path" not in part for part in shared["parts"])
    assert str(tmp_path) not in str(shared)


def test_nested_values_are_compared(tmp_path: Path) -> None:
    """
    リストの値を持つ JSON の表も, 重なる行を外してつなぐことを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 つ目の先頭の行は 1 つ目の最後の行と同じ
    (tmp_path / "a.json").write_text(
        '[{"x": 1, "tags": ["a"]}, {"x": 2, "tags": ["b"]}]', encoding="utf-8"
    )
    (tmp_path / "b.json").write_text(
        '[{"x": 2, "tags": ["b"]}, {"x": 3, "tags": []}]', encoding="utf-8"
    )
    data = load_tables([tmp_path / "a.json", tmp_path / "b.json"])

    assert data.frame["x"].tolist() == [1, 2, 3]
    assert [part["dropped"] for part in data.source["parts"]] == [0, 1]


def test_three_files_and_missing_bools(tmp_path: Path) -> None:
    """
    3 つの表で, 隣でない表との重なりと, 欠損のある真偽値の列と, 数の
    int と float の違いを扱えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 3 つ目の先頭は 1 つ目の行と同じ (数は float で書く). 2 つ目の真偽値
    # の列には欠損がある
    (tmp_path / "a.csv").write_text(
        "x,f\n1,True\n2,False\n", encoding="utf-8"
    )
    (tmp_path / "b.csv").write_text(
        "x,f\n3,True\n4,\n", encoding="utf-8"
    )
    (tmp_path / "c.csv").write_text(
        "x,f\n1.0,True\n5.5,False\n", encoding="utf-8"
    )
    data = load_tables(
        [tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "c.csv"]
    )

    assert data.frame["x"].tolist() == [1, 2, 3, 4, 5.5]
    assert [part["dropped"] for part in data.source["parts"]] == [0, 0, 1]


def test_type_error_names_the_file_that_set_the_type(tmp_path: Path) -> None:
    """
    先頭のファイルで全てが欠損の列の型の違いでは, 型を決めたファイルの
    名前を挙げることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # f.csv の k は全て空, g.csv の k は文字, h.csv の k は数
    (tmp_path / "f.csv").write_text("k,v\n,1\n,2\n", encoding="utf-8")
    (tmp_path / "g.csv").write_text("k,v\nx,3\n", encoding="utf-8")
    (tmp_path / "h.csv").write_text("k,v\n5,4\n", encoding="utf-8")

    with pytest.raises(ValueError) as error:
        load_tables(
            [tmp_path / "f.csv", tmp_path / "g.csv", tmp_path / "h.csv"]
        )
    message = str(error.value)
    assert message.startswith(
        "h.csv の列「k」は数ですが、g.csv では文字です。"
    )
    assert "記号が混ざっていないかを g.csv で確認し" in message
    assert "f.csv" not in message


def test_type_error_without_numbers(tmp_path: Path) -> None:
    """
    数の関わらない型の違いでは, 値の書き方をそろえることだけを案内する
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # a.csv の f は真偽値, b.csv の f は文字
    (tmp_path / "a.csv").write_text("f\nTrue\nFalse\n", encoding="utf-8")
    (tmp_path / "b.csv").write_text("f\nはい\n", encoding="utf-8")

    with pytest.raises(ValueError) as error:
        load_tables([tmp_path / "a.csv", tmp_path / "b.csv"])
    assert str(error.value) == (
        "b.csv の列「f」は文字ですが、a.csv では真偽値です。値の種類が違う"
        "列はつなげません。b.csv の「f」の値を a.csv と同じ書き方にそろえた"
        "表を選び直してください。"
    )
