import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from ml_eda import describe_loaders, export_dataset, load_data, suggest_shape

# 気象庁の「過去の気象データ」の CSV を小さく写した合成のファイル (cp932.
# 時刻の行, 空行, 地点の行, 項目名の行, 空の行, 補足の行, データの順)
JMA = Path(__file__).parent / "data" / "jma_small.csv"

# 推す設定で使う列 (値の列だけ. 品質情報, 均質番号, 現象なし情報は外す)
NAMES = [
    "年月日", "平均気温(℃)", "降水量の合計(mm)", "天気概況(昼：06時～18時)"
]


def test_suggest_shape_for_jma() -> None:
    """
    気象庁の形の CSV で, 列の名前の行, データの始まる行, 値の列だけを
    使う案を出すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 推す設定
    shape = suggest_shape(JMA)
    assert shape["encoding"] == "cp932"
    assert shape["sep"] == ","
    assert shape["needed"] is True
    assert shape["options"] == {
        "header_row": 3, "data_start": 6, "columns": [0, 1, 4, 8],
        "names": NAMES,
    }

    # 先頭の生の行 (空行は空の並び. 行の位置は設定の数え方と同じ)
    rows = shape["rows"]
    assert len(rows) == 12
    assert rows[0] == ["ダウンロードした時刻：2026/12/08 21:28:31"]
    assert rows[1] == []
    assert rows[3][:2] == ["年月日", "平均気温(℃)"]
    assert rows[6][0] == "2016/1/1"

    # 列ごとの見本 (外した列には補足の行の文字)
    columns = shape["columns"]
    assert len(columns) == 11
    assert columns[1] == {
        "position": 1, "header": "平均気温(℃)", "note": "",
        "values": ["7.5", "7.3", "9.3", "9.2", "10.9"], "used": True,
    }
    assert columns[2]["note"] == "品質情報"
    assert columns[5]["note"] == "現象なし情報"
    assert [column["used"] for column in columns].count(True) == 4


def test_suggest_shape_for_plain_csv(tmp_path: Path) -> None:
    """
    普通の CSV では, 先頭の行を列の名前とし, 設定が要らないとする
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 数の列がある表
    (tmp_path / "plain.csv").write_text("a,b\n1,x\n2,y\n3,z\n")
    shape = suggest_shape(tmp_path / "plain.csv")
    assert shape["needed"] is False
    assert shape["options"] == {
        "header_row": 0, "data_start": 1, "columns": [0, 1],
        "names": ["a", "b"],
    }

    # 全ての列が文字の表も, 先頭の行を列の名前とする
    (tmp_path / "words.csv").write_text("name,city\nab,cd\nef,gh\n")
    shape = suggest_shape(tmp_path / "words.csv")
    assert shape["needed"] is False
    assert shape["options"]["header_row"] == 0
    assert shape["options"]["data_start"] == 1


def test_load_with_shape_and_derive() -> None:
    """
    案の設定と作る列 (derive) で気象庁の形の CSV を読めることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 案の名前を付け替え, 降水量が 1 以上なら 1 の umbrella を作る
    options = {
        **suggest_shape(JMA)["options"],
        "names": ["date", "temp", "rain", "weather"],
        "derive": [{"name": "umbrella", "column": "rain", "compare": ">=",
                    "value": 1}],
    }
    data = load_data(JMA, **options)
    assert data.kind == "timeseries"
    assert data.roles["time"] == "date"
    assert list(data.frame.columns) == [
        "date", "temp", "rain", "weather", "umbrella"
    ]
    assert data.frame["umbrella"].tolist() == [0, 0, 1, 1, 1, 0]
    assert data.frame["temp"].tolist()[:2] == [7.5, 7.3]
    assert data.source["options"] == options

    # 名前を省くと列の名前の行の文字 (重なる名前には番号)
    data = load_data(JMA, header_row=3, data_start=6, columns=[0, 1, 2])
    assert list(data.frame.columns) == [
        "年月日", "平均気温(℃)", "平均気温(℃).1"
    ]

    # 画面からの文字の設定も読む (値の文字は数として比べる)
    data = load_data(
        JMA, header_row="3", data_start="6", columns="0, 4",
        names=["date", "rain"],
        derive={"name": "wet", "column": "rain", "compare": ">",
                "value": "0"}
    )
    assert data.frame["wet"].tolist() == [0, 1, 1, 1, 1, 0]

    # 文字の列は文字で比べる
    data = load_data(
        JMA, header_row=3, data_start=6, columns=[0, 8],
        names=["date", "weather"],
        derive=[{"name": "fine", "column": "weather", "compare": "in",
                 "value": ["快晴", "晴"]}]
    )
    assert data.frame["fine"].tolist() == [1, 0, 0, 0, 0, 1]

    # in の値の文字はカンマで分ける
    data = load_data(
        JMA, header_row=3, data_start=6, columns=[0, 8],
        names=["date", "weather"],
        derive=[{"name": "fine", "column": "weather", "compare": "in",
                 "value": "快晴, 晴"}]
    )
    assert data.frame["fine"].tolist() == [1, 0, 0, 0, 0, 1]


def test_shape_options_kept_for_reading_again(tmp_path: Path) -> None:
    """
    書き出した dataset.yaml の source.options に読み込みの設定が残り,
    その設定で読み直すと同じ表になる (推論で同じ読み方になる) ことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 読み込みの設定ごと書き出す
    options = {
        "header_row": 3, "data_start": 6, "columns": [0, 1, 4],
        "names": ["date", "temp", "rain"],
        "derive": [{"name": "umbrella", "column": "rain", "compare": ">=",
                    "value": 1}],
    }
    data = load_data(JMA, **options)
    recipe = {
        "target": "umbrella", "task": "classification",
        "steps": [{"op": "drop_columns", "columns": ["rain"]}],
        "split": {"method": "time", "valid": 0.2},
    }
    export_dataset(data, recipe, tmp_path / "ds")
    written = yaml.safe_load(
        (tmp_path / "ds" / "dataset.yaml").read_text(encoding="utf-8")
    )
    source = written["source"]
    assert source["loader"] == "csv"
    assert source["options"] == options

    # 残した名前と設定で読み直すと同じ表
    again = load_data(JMA, loader=source["loader"], **source["options"])
    assert again.frame.equals(data.frame)


@pytest.mark.parametrize(("options", "message"), [
    ({"header": 3, "header_row": 3}, "header は、表に整える設定"),
    ({"header_row": 6, "data_start": 3}, "列の名前の行より後に"),
    ({"header_row": 3, "data_start": 6, "columns": [0, 40]},
     "左から 41 列目"),
    ({"header_row": 3, "data_start": 6, "columns": [0, 1],
      "names": ["date"]}, "列の名前は 1 個ですが、使う列は 2 列です"),
    ({"header_row": 3, "data_start": 6, "columns": [0, 0]},
     "同じ列が 2 回"),
    ({"header_row": 3, "data_start": 6, "columns": [0, 1],
      "names": ["a", "a"]}, "列の名前 a が 2 回"),
    ({"header_row": -1}, "0 以上の整数"),
    ({"data_start": 50}, "データの始まる行 (51 行目) より後に行が"),
    ({"header_row": 3, "data_start": 6, "derive": [
        {"name": "x", "column": "雨", "compare": ">=", "value": 1}]},
     "作る列 x の元の列 雨 がありません"),
    ({"header_row": 3, "data_start": 6, "derive": [
        {"name": "x", "column": "年月日", "compare": "~", "value": 1}]},
     "比べ方 ~ には対応していません"),
    ({"header_row": 3, "data_start": 6, "columns": [0, 4],
      "names": ["date", "rain"], "derive": [
        {"name": "x", "column": "rain", "compare": ">=", "value": "多い"}]},
     "比べる値 '多い' が数ではありません"),
    ({"header_row": 3, "data_start": 6, "columns": [0, 4],
      "names": ["date", "rain"], "derive": [
        {"name": "rain", "column": "rain", "compare": ">=", "value": 1}]},
     "作る列の名前 rain は、もうある列と同じです"),
    ({"header_row": 3, "data_start": 6, "derive": [{"column": "年月日"}]},
     "作る列の名前 (name) を入れてください"),
])
def test_shape_option_errors(options: dict[str, Any], message: str) -> None:
    """
    読めない設定を, 直し方の分かる文のエラーにすることを確かめる関数

    Parameters
    ----------
    options: dict[str, Any]
        読み込みの設定
    message: str
        エラーの文に含む文字

    Returns
    ----------
    None
    """
    # 画面に出る文
    with pytest.raises(ValueError, match=re.escape(message)):
        load_data(JMA, **options)


def test_shape_options_listed() -> None:
    """
    読み込みの種類の設定の一覧に, 表に整える設定が出ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # csv だけが持つ
    listed = {item["name"]: item["options"] for item in describe_loaders()}
    for name in ("header_row", "data_start", "columns", "names", "derive"):
        assert name in listed["csv"]
        assert name not in listed["json"]
