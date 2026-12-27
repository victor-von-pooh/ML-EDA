"""
表の列を文字のまま読む設定 (as_written) のテスト
"""

import datetime as dt
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from ml_eda import export_dataset, load_data, load_dataset, load_tables

# 数や欠損に見える答えと, 空のセル (空だけが欠損になる)
ANSWERS = ["5", "001", "None", "", "NA", "5.0", "TRUE", "1,200"]


def write_answers(path: Path, sep: str = ",", encoding: str = "utf-8",
                  above: str = "") -> Path:
    """
    問いと答えと点の表を, 区切り文字の表に書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    sep: str = ","
        区切り文字
    encoding: str = "utf-8"
        文字コード
    above: str = ""
        列の名前の行の上に書く文字

    Returns
    ----------
    path: Path
        書いたファイル
    """
    frame = pd.DataFrame({
        "問い": [f"問 {place}" for place in range(len(ANSWERS))],
        "答え": ANSWERS, "点": [3, 4, None, 1, 2, 5, 1, 2],
    })
    path.write_text(
        above + frame.to_csv(sep=sep, index=False), encoding=encoding
    )

    return path


def cells(column: pd.Series) -> list:
    """
    比べるために, 列の欠損を None にしたリストを返す関数

    Parameters
    ----------
    column: pd.Series
        列

    Returns
    ----------
    values: list
        値 (欠損は None)
    """
    values = [None if pd.isna(value) else value for value in column]

    return values


@pytest.mark.parametrize("sep, encoding, name", [
    (",", "utf-8", "a.csv"), ("\t", "utf-8", "a.tsv"), (",", "cp932", "a.csv")
])
def test_csv_keeps_characters(
    tmp_path: Path, sep: str, encoding: str, name: str
) -> None:
    """
    渡した列だけを文字のまま読み, 渡さない列と, 渡さない読み込みは今までと
    同じことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    sep: str
        区切り文字
    encoding: str
        文字コード
    name: str
        ファイルの名前

    Returns
    ----------
    None
    """
    path = write_answers(tmp_path / name, sep, encoding)
    data = load_data(path, as_written=["答え"])
    assert data.kind == "table"
    assert cells(data.frame["答え"]) == [
        "5", "001", "None", None, "NA", "5.0", "TRUE", "1,200"
    ]

    # ほかの列は, 設定の無い読み込みと同じ
    plain = load_data(path)
    pd.testing.assert_frame_equal(
        data.frame.drop(columns="答え"), plain.frame.drop(columns="答え")
    )
    assert cells(plain.frame["答え"]) == [
        5.0, 1.0, None, None, None, 5.0, None, 1200.0
    ]
    assert "as_written" not in plain.source["options"]


def test_spaces_between_columns(tmp_path: Path) -> None:
    """
    空白で区切った表でも, 渡した順によらず正しい列を文字のまま読むことを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = tmp_path / "a.txt"
    path.write_text("a b c\n05  6 1\n07 NA 02\n", encoding="utf-8")
    frame = load_data(path, loader="csv", as_written=["c", "a"]).frame
    assert cells(frame["a"]) == ["05", "07"]
    assert cells(frame["b"]) == [6, None]
    assert cells(frame["c"]) == ["1", "02"]


def test_shaped_csv(tmp_path: Path) -> None:
    """
    使う列と名前を選んで読む表でも文字のまま読み, 条件から作る列は数として
    比べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = write_answers(tmp_path / "a.csv", above="アンケート,,\n")
    data = load_data(
        path, header_row=1, columns=[2, 1], names=["score", "answer"],
        as_written=["answer", "score"],
        derive=[{"name": "good", "column": "score", "compare": ">=",
                 "value": "3"}]
    )
    assert list(data.frame.columns) == ["score", "answer", "good"]
    assert cells(data.frame["answer"])[:4] == ["5", "001", "None", None]
    assert cells(data.frame["score"])[:4] == ["3.0", "4.0", None, "1.0"]
    assert cells(data.frame["good"])[:4] == [1.0, 1.0, None, 0.0]


def test_single_column(tmp_path: Path) -> None:
    """
    文字のまま読む 1 列だけの表で, 文の中の空白を区切りと取り違えないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = tmp_path / "a.csv"
    path.write_text("answer\nthis is a pen\n05\nNone\n", encoding="utf-8")
    data = load_data(path, loader="csv", as_written=["answer"])
    assert data.frame["answer"].tolist() == ["this is a pen", "05", "None"]


def test_joined_tables(tmp_path: Path) -> None:
    """
    つないで読む表でも文字のまま読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"
    first.write_text("q,a\nx,5\ny,\n", encoding="utf-8")
    second.write_text("q,a\nz,None\nw,001\nx,5\n", encoding="utf-8")
    data = load_tables([first, second], as_written=["a"])
    assert cells(data.frame["a"]) == ["5", None, "None", "001"]
    assert data.source["options"] == {"as_written": ["a"]}


def test_json(tmp_path: Path) -> None:
    """
    JSON の数と真偽値を, 書いてあるとおりの文字にすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    values = ["5", "5.0", '"001"', "null", "true", "1e3", '""', '"None"']
    rows = [f'{{"q": "x", "a": {value}}}' for value in values]
    kept = ["5", "5.0", "001", None, "true", "1e3", None, "None"]
    lines, nested = tmp_path / "a.jsonl", tmp_path / "b.json"
    lines.write_text("\n".join(rows), encoding="utf-8")
    nested.write_text(
        f'{{"rows": [{", ".join(rows)}]}}', encoding="utf-8"
    )
    for path in (lines, nested):
        assert cells(load_data(path, as_written=["a"]).frame["a"]) == kept


def test_parquet(tmp_path: Path) -> None:
    """
    parquet の文字の列をそのまま残し, 数の列は値を書いた文字にすることを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("pyarrow")
    path = tmp_path / "a.parquet"
    pd.DataFrame({
        "text": ["001", None, "1,200"], "empty": ["", "NA", "x"],
        "whole": [5, None, 1], "part": [1.5, 2.0, None],
        "long": pd.array([2 ** 60 + 1, None, 3], dtype="Int64"),
        "day": pd.to_datetime(["2024-01-01", None, "2024-01-02"]),
    }).to_parquet(path)
    names = ["text", "empty", "whole", "part", "long", "day"]
    data = load_data(path, as_written=names)
    assert data.kind == "table"
    assert {name: cells(data.frame[name]) for name in names} == {
        "text": ["001", None, "1,200"], "empty": [None, "NA", "x"],
        "whole": ["5", None, "1"], "part": ["1.5", "2", None],
        "long": [str(2 ** 60 + 1), None, "3"],
        "day": ["2024-01-01", None, "2024-01-02"],
    }


def test_excel(tmp_path: Path) -> None:
    """
    Excel の文字のセルをそのまま残し, 数のセルは書式でなく値を書いた文字にす
    ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "a.xlsx"
    book = openpyxl.Workbook()
    for row in [
        ("q", "a"), ("x", 5), ("y", "001"), ("z", 7), ("w", 0.12),
        ("v", None), ("u", "None"), ("t", "5.0"), ("s", dt.date(2024, 1, 1))
    ]:
        book.active.append(row)

    # 001 と 12% に見える書式 (値は 7 と 0.12)
    book.active["B4"].number_format = "000"
    book.active["B5"].number_format = "0%"
    book.save(path)
    data = load_data(path, as_written=["a"])
    assert cells(data.frame["a"]) == [
        "5", "001", "7", "0.12", None, "None", "5.0", "2024-01-01"
    ]
    with pytest.raises(ValueError, match="列 b が、表にありません。.*q、a で"):
        load_data(path, as_written=["b"])


def test_dates_stay_text(tmp_path: Path) -> None:
    """
    文字のまま読む列は日時の列にせず, 日時の列にも選ぶと止めることを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = tmp_path / "a.csv"
    path.write_text(
        "day,n\n2024-01-02,1\n2024-01-01,2\n2024-01-03,3\n", encoding="utf-8"
    )
    assert load_data(path).kind == "timeseries"
    data = load_data(path, as_written=["day"])
    assert data.kind == "table"
    assert data.frame["day"].tolist() == [
        "2024-01-02", "2024-01-01", "2024-01-03"
    ]
    with pytest.raises(ValueError, match="列 day が、日時の列と文字のまま"):
        load_data(path, as_written=["day"], time_column="day")


@pytest.mark.parametrize("value", ["a,b", ["a,b"], ("a,b", "a,b")])
def test_names_from_screen(tmp_path: Path, value: Any) -> None:
    """
    画面の欄に書いた文字を, カンマのある列の名前としても, カンマで区切った名
    前としても読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    value: Any
        カンマのある名前の列を指す設定

    Returns
    ----------
    None
    """
    path = tmp_path / "a.csv"
    path.write_text('"a,b",c,d\n05,06,07\n', encoding="utf-8")
    frame = load_data(path, as_written=value).frame
    assert frame.iloc[0].tolist() == ["05", 6, 7]
    frame = load_data(path, as_written="c, d").frame
    assert frame.iloc[0].tolist() == [5, "06", "07"]


def test_wrong_settings(tmp_path: Path) -> None:
    """
    無い列の名前と, 名前でない値は, 使える列を添えて止め, 空の設定は指定な
    しとして読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = write_answers(tmp_path / "a.csv")
    with pytest.raises(ValueError) as error:
        load_data(path, as_written=["答え", "回答"])
    assert str(error.value) == (
        "文字のまま読む列 回答 が、表にありません。使える列は、問い、答え、点"
        " です。"
    )
    with pytest.raises(ValueError, match="列の名前のリストで指定して"):
        load_data(path, as_written=3)
    plain = load_data(path).frame
    for empty in (None, "", " ", []):
        pd.testing.assert_frame_equal(
            load_data(path, as_written=empty).frame, plain
        )

    # 列が多ければ, 先頭の列と全部の数
    wide = tmp_path / "wide.csv"
    wide.write_text(
        ",".join(f"c{place}" for place in range(30)) + "\n"
        + ",".join(["1"] * 30) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="c19 など、全部で 30 列です。$"):
        load_data(wide, as_written=["x"])

    # 1 つのセルに並びが入った列は, 1 つの文にできない
    listed = tmp_path / "a.json"
    listed.write_text('[{"q": "x", "a": [1, 2]}]', encoding="utf-8")
    with pytest.raises(ValueError, match="列 a には、1 つのセルに値の並び"):
        load_data(listed, as_written=["a"])


@pytest.mark.parametrize("parquet", [True, False])
def test_dataset_keeps_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parquet: bool
) -> None:
    """
    設定が dataset.yaml に残り, 書き出した表 (parquet と csv) を読み直しても
    文字が変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        parquet が無いときの書き出しにする
    parquet: bool
        parquet で書くか (False は csv)

    Returns
    ----------
    None
    """
    if parquet:
        pytest.importorskip("pyarrow")
    else:
        def no_parquet(*args: object, **kwargs: object) -> None:
            raise ImportError("pyarrow が無い")

        monkeypatch.setattr(pd.DataFrame, "to_parquet", no_parquet)
    path = write_answers(tmp_path / "a.csv")
    data = load_data(path, as_written=["答え"])
    recipe = {
        "task": "none",
        "steps": [{"op": "drop_missing", "columns": ["答え"]}],
        "split": {"method": "random", "valid": 0.3, "test": 0, "seed": 0},
    }
    export_dataset(data, recipe, tmp_path / "ds")
    written = yaml.safe_load(
        (tmp_path / "ds" / "dataset.yaml").read_text(encoding="utf-8")
    )
    assert written["source"]["options"] == {"as_written": ["答え"]}

    # 空の答えの行だけが除かれる
    frames = load_dataset(tmp_path / "ds").frames
    answers = [value for frame in frames.values() for value in frame["答え"]]
    assert sorted(answers) == sorted(value for value in ANSWERS if value)

    # 残った設定で元の表を読み直しても同じ
    again = load_data(path, **written["source"]["options"])
    pd.testing.assert_frame_equal(again.frame, data.frame)
