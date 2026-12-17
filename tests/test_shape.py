import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from ml_eda import describe_loaders, export_dataset, load_data, suggest_shape

# 気象庁の「過去の気象データ」の CSV を小さく写した合成のファイル (cp932.
# 時刻の行, 空行, 地点の行, 項目名の行, 空の行, 補足の行, データの順)
JMA = Path(__file__).parent / "data" / "jma_small.csv"

# 同じ形の最近の CSV (行の数が違い, 最後の日は降水量と天気概況が欠ける)
RECENT = Path(__file__).parent / "data" / "jma_small_recent.csv"

# おすすめの設定で使う列 (値の列だけ. 品質情報, 均質番号, 現象なし情報は
# 外す)
NAMES = [
    "年月日", "平均気温(℃)", "降水量の合計(mm)", "天気概況(昼：06時～18時)"
]

# 学習のときに決めた読み方 (名前を付け替え, 降水量から umbrella を作る)
OPTIONS = {
    "header_row": 3, "data_start": 6, "columns": [0, 1, 4],
    "names": ["date", "temp", "rain"],
    "headers": ["年月日", "平均気温(℃)", "降水量の合計(mm)"],
    "derive": [{"name": "umbrella", "column": "rain", "compare": ">=",
                "value": 1}],
}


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
    # おすすめの設定
    shape = suggest_shape(JMA)
    assert shape["encoding"] == "cp932"
    assert shape["sep"] == ","
    assert shape["needed"] is True
    assert shape["options"] == {
        "header_row": 3, "data_start": 6, "columns": [0, 1, 4, 8],
        "names": NAMES, "headers": NAMES,
    }

    # 先頭の生の行 (空行は空のリスト. 行の位置は設定の数え方と同じ)
    rows = shape["rows"]
    assert len(rows) == 12
    assert rows[0] == ["ダウンロードした時刻：2026/12/08 21:28:31"]
    assert rows[1] == []
    assert rows[3][:2] == ["年月日", "平均気温(℃)"]
    assert rows[6][0] == "2016/1/1"

    # 列ごとのサンプル (外した列には補足の行の文字列)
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
    普通の CSV では, 先頭の行を列の名前の行とし, 設定が要らないとする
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
        "names": ["a", "b"], "headers": ["a", "b"],
    }

    # 全ての列が文字列の表も, 先頭の行を列の名前の行とする
    (tmp_path / "words.csv").write_text("name,city\nab,cd\nef,gh\n")
    shape = suggest_shape(tmp_path / "words.csv")
    assert shape["needed"] is False
    assert shape["options"]["header_row"] == 0
    assert shape["options"]["data_start"] == 1

    # データの先頭の行に欠損 (NA) があっても, その行から始める
    (tmp_path / "na.csv").write_text(
        "a,b,c\nNA,2,3\n" + "".join(f"{i},{i},{i}\n" for i in range(8))
    )
    shape = suggest_shape(tmp_path / "na.csv")
    assert shape["needed"] is False
    assert shape["options"]["data_start"] == 1

    # データの先頭の行で末尾の欄が欠けていても, その行から始める
    (tmp_path / "short.csv").write_text(
        "a,b,c\n0,0\n" + "".join(f"{i},{i},{i}\n" for i in range(8))
    )
    shape = suggest_shape(tmp_path / "short.csv")
    assert shape["needed"] is False
    assert shape["options"]["data_start"] == 1

    # 列の名前の行の次にある 1 欄だけの注の行は, データとみなさない
    for note in ("単位", "(注),", "2020", "2020/1/1 作成"):
        (tmp_path / "note.csv").write_text(
            f"a,b,c\n{note}\n"
            + "".join(f"{i},{i * 0.5},{i}\n" for i in range(8))
        )
        shape = suggest_shape(tmp_path / "note.csv")
        assert shape["options"]["data_start"] == 2, note

    # 先頭や列の名前の行の後に空行があるだけなら, 設定は要らない
    (tmp_path / "blank.csv").write_text("\na,b\n\n1,x\n2,y\n")
    shape = suggest_shape(tmp_path / "blank.csv")
    assert shape["needed"] is False
    assert shape["options"]["header_row"] == 1
    assert shape["options"]["data_start"] == 3


def test_suggest_shape_keeps_sparse_columns(tmp_path: Path) -> None:
    """
    先頭が空の列とまばらな列を外さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # c は 100 行目から値が入る. 見る範囲の値が全て空でも使う
    body = "".join(
        f"{i},{i * 2},{i if i >= 100 else ''}\n" for i in range(120)
    )
    (tmp_path / "sparse.csv").write_text("a,b,c\n" + body)
    shape = suggest_shape(tmp_path / "sparse.csv")
    assert shape["options"]["columns"] == [0, 1, 2]
    assert shape["columns"][2]["used"] is True
    assert shape["columns"][2]["values"] == []
    assert shape["needed"] is False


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

    # 名前を省くと列の名前の行の文字列 (重なる名前には番号)
    data = load_data(JMA, header_row=3, data_start=6, columns=[0, 1, 2])
    assert list(data.frame.columns) == [
        "年月日", "平均気温(℃)", "平均気温(℃).1"
    ]

    # 画面からの文字列の設定も読む (値の文字列は数として比べる). 見出しの
    # 行の infer は指定なしと同じ
    data = load_data(
        JMA, header="infer", header_row="3", data_start="6",
        columns="0, 4", names=["date", "rain"],
        derive={"name": "wet", "column": "rain", "compare": ">",
                "value": "0"}
    )
    assert data.frame["wet"].tolist() == [0, 1, 1, 1, 1, 0]

    # 文字列の列は文字列で比べる. in の値の文字列はカンマで分ける
    for value in (["快晴", "晴"], "快晴, 晴"):
        data = load_data(
            JMA, header_row=3, data_start=6, columns=[0, 8],
            names=["date", "weather"],
            derive=[{"name": "fine", "column": "weather", "compare": "in",
                     "value": value}]
        )
        assert data.frame["fine"].tolist() == [1, 0, 0, 0, 0, 1]

    # 数の列の in は, 分けた後の各値を数にする (桁区切りと取り違えない)
    data = load_data(
        JMA, header_row=3, data_start=6, columns=[0, 4],
        names=["date", "rain"],
        derive=[{"name": "some", "column": "rain", "compare": "in",
                 "value": "0, 1"}]
    )
    assert data.frame["some"].tolist() == [1, 0, 0, 1, 0, 1]


def test_derive_type_is_same_with_missing() -> None:
    """
    作る列の型が, 元の列の欠損の有無に依らず同じ (学習と推論で同じ) こと
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 欠損の無い学習のデータと, 最後の日が欠けた最近のデータ
    train = load_data(JMA, **OPTIONS).frame
    recent = load_data(RECENT, **OPTIONS).frame
    assert train["umbrella"].dtype == recent["umbrella"].dtype == "float64"
    assert recent["umbrella"].tolist()[:2] == [0.0, 1.0]
    assert pd.isna(recent["umbrella"].iloc[2])

    # 文字列の値はそのまま
    data = load_data(
        JMA, **{**OPTIONS, "derive": [
            {"name": "sky", "column": "rain", "compare": ">=", "value": 1,
             "positive": "雨", "negative": "晴"}
        ]}
    )
    assert data.frame["sky"].tolist()[:3] == ["晴", "晴", "雨"]


def test_shape_options_kept_for_reading_again(tmp_path: Path) -> None:
    """
    書き出した dataset.yaml の source.options に読み込みの設定が残り,
    その設定で最近の CSV を読み直すと, 学習のときと同じ列の表になる
    (推論で同じ読み方になる) ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 読み込みの設定ごと書き出す
    data = load_data(JMA, **OPTIONS)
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
    assert source["options"] == OPTIONS

    # 残した名前と設定で読み直すと同じ表
    again = load_data(JMA, loader=source["loader"], **source["options"])
    assert again.frame.equals(data.frame)

    # 最近の CSV も同じ列と型で読める (行の数は違う)
    recent = load_data(RECENT, loader=source["loader"], **source["options"])
    assert list(recent.frame.columns) == list(data.frame.columns)
    assert list(recent.frame.dtypes) == list(data.frame.dtypes)
    assert len(recent.frame) == 3


def test_headers_changed(tmp_path: Path) -> None:
    """
    列の名前の行が読み方を決めたときと違うファイル (項目が足されて列が
    ずれたもの) を, 黙って別の項目として読まずに止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 平均気温の前に最高気温の 3 列が入った CSV
    lines = JMA.read_bytes().decode("cp932").split("\r\n")
    shifted = []
    for index, line in enumerate(lines):
        cells = line.split(",")
        if len(cells) > 1:
            extra = {3: ["最高気温(℃)"] * 3, 5: ["", "品質情報", "均質番号"]}
            cells[1:1] = extra.get(index, ["", "", ""] if index < 6 else
                                   ["9.9", "8", "1"])
        shifted.append(",".join(cells))
    (tmp_path / "shifted.csv").write_bytes(
        "\r\n".join(shifted).encode("cp932")
    )
    message = (
        "左から 2 列目は「最高気温(℃)」で、読み方を決めたときに保存した"
        "列の名前は「平均気温(℃)」です。ファイルの列が増えたか減ったか、"
        "列の名前が変わった可能性があります。"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        load_data(tmp_path / "shifted.csv", **OPTIONS)


@pytest.mark.parametrize(("options", "message"), [
    ({"header": 3, "header_row": 3},
     "見出しの行の指定と、読み方を決める設定は一緒に使えません。"),
    ({"header_row": 6, "data_start": 3}, "列の名前の行より後に"),
    ({"header_row": 3, "data_start": 6, "columns": [0, 40]},
     "ファイルに無い列 (左から 41 列目) があります。"),
    ({"header_row": 3, "data_start": 6, "columns": [0, 1],
      "names": ["date"]}, "列の名前は 1 個ですが、使う列は 2 列です"),
    ({"header_row": 3, "data_start": 6, "columns": [0, 0]},
     "使う列に同じ列が 2 回あります"),
    ({"header_row": 3, "data_start": 6, "columns": "0,,1"},
     "使う列の位置は、0,1,4 のようにカンマで区切って"),
    ({"header_row": 3, "data_start": 6, "columns": [0, 1],
      "names": ["a", "a"]}, "列の名前 a が 2 回"),
    ({"header_row": -1}, "列の名前の行は 0 以上の整数で指定してください"),
    ({"data_start": 50}, "データの始まる行 (上から 51 行目) より後に行が"),
    ({"header_row": 3, "data_start": 6, "derive": [
        {"name": "x", "column": "雨", "compare": ">=", "value": 1}]},
     "作る列 x の元の列 雨 がありません"),
    ({"header_row": 3, "data_start": 6, "derive": [
        {"name": "x", "column": "年月日", "compare": "~", "value": 1}]},
     "作る列 x の比べ方 ~ には対応していません"),
    ({"header_row": 3, "data_start": 6, "columns": [0, 4],
      "names": ["date", "rain"], "derive": [
        {"name": "x", "column": "rain", "compare": ">=", "value": "多い"}]},
     "作る列 x の比べる値 多い が数ではありません"),
    ({"header_row": 3, "data_start": 6, "columns": [0, 4],
      "names": ["date", "rain"], "derive": [
        {"name": "rain", "column": "rain", "compare": ">=", "value": 1}]},
     "作る列の名前 rain は、もうある列と同じです"),
    ({"header_row": 3, "data_start": 6, "derive": [{"column": "年月日"}]},
     "作る列の名前を入れてください"),
])
def test_shape_option_errors(options: dict[str, Any], message: str) -> None:
    """
    読めない設定を, 直し方の分かる文のエラーにすることを確かめる関数

    Parameters
    ----------
    options: dict[str, Any]
        読み込みの設定
    message: str
        エラーの文に含む文字列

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
    names = ("header_row", "data_start", "columns", "names", "headers",
             "derive")
    for name in names:
        assert name in listed["csv"]
        assert name not in listed["json"]


def test_headers_width_and_empty(tmp_path: Path) -> None:
    """
    列の名前の行の比べ方が全角と半角の違いを許し, 大文字と小文字は区別
    し, 名前の無い列を書き分けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 全角の ｂ と ％ は, 半角の b と % と同じとみる
    path = tmp_path / "width.csv"
    path.write_text("a,ｂ,湿度(％)\n1,2,3\n4,5,6\n", encoding="utf-8")
    shape = {"header_row": 0, "columns": [0, 1, 2]}
    data = load_data(path, **shape, headers=["a", "b", "湿度(%)"])
    assert list(data.frame.columns) == ["a", "ｂ", "湿度(％)"]

    # 大文字と小文字は区別する
    with pytest.raises(ValueError, match="左から 2 列目は「ｂ」で、"):
        load_data(path, **shape, headers=["a", "B", "湿度(%)"])

    # 今のファイルの列の名前が空
    (tmp_path / "empty.csv").write_text("a,,c\n1,2,3\n4,5,6\n")
    message = (
        "列の名前の行の左から 2 列目には列の名前がありません。"
        "読み方を決めたときに保存した列の名前は「b」です。"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        load_data(tmp_path / "empty.csv", **shape, headers=["a", "b", "c"])


def test_suggest_shape_with_given_sep(tmp_path: Path) -> None:
    """
    渡した区切り文字と文字コードで案を出すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 推定では「,」になる CSV を, 「;」で分ける
    (tmp_path / "semi.csv").write_text(
        "a;b,c\n" + "".join(f"{i};{i},{i}\n" for i in range(8))
    )
    guessed = suggest_shape(tmp_path / "semi.csv")
    assert guessed["sep"] == ","
    shape = suggest_shape(tmp_path / "semi.csv", sep=";", encoding="utf-8")
    assert shape["sep"] == ";"
    assert shape["encoding"] == "utf-8"
    assert shape["options"]["names"] == ["a", "b,c"]

    # 使えない文字コードは, 選び直しを促す文で止める
    with pytest.raises(ValueError, match="文字コード"):
        suggest_shape(tmp_path / "semi.csv", encoding="no-such-code")


def test_suggest_shape_given_encoding_edges(tmp_path: Path) -> None:
    """
    BOM 付きのファイルと, 2 文字以上の区切り文字と, 合わない文字コードを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # utf-8 を選んでも, BOM を列の名前に含めない (load_data と同じ)
    body = "a,b\n" + "".join(f"{i},{i}\n" for i in range(8))
    (tmp_path / "bom.csv").write_bytes(body.encode("utf-8-sig"))
    shape = suggest_shape(tmp_path / "bom.csv", encoding="utf-8")
    assert shape["options"]["names"] == ["a", "b"]
    assert list(
        load_data(tmp_path / "bom.csv", encoding="utf-8").frame.columns
    ) == ["a", "b"]

    # 2 文字以上の区切り文字は, 選び直しを促す文で止める
    with pytest.raises(ValueError, match="1 文字"):
        suggest_shape(tmp_path / "bom.csv", sep="::")

    # 選んだ文字コードで読めないときは, load_data も選び直しを促す文で
    # 止める
    (tmp_path / "sjis.csv").write_bytes(
        ("名前,値\n" + "".join(f"東京{i},{i}\n" for i in range(8))).encode(
            "cp932"
        )
    )
    with pytest.raises(ValueError, match="文字コード「utf-8」では読めません"):
        load_data(tmp_path / "sjis.csv", encoding="utf-8")


def test_suggest_shape_with_newline_in_header(tmp_path: Path) -> None:
    """
    列の名前に改行がある CSV で, 設定が要らないとする案を出し, 案の
    とおりに読んでも設定なしと同じ表になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 引用符の中の改行は行の区切りとしない (\n と \r\n の両方)
    for end in ("\n", "\r\n"):
        path = tmp_path / "newline.csv"
        path.write_bytes(
            (
                f'日付,"気温{end}(℃)",湿度{end}'
                + "".join(
                    f"2024/1/{day},{day}.5,{day * 10}{end}"
                    for day in range(1, 9)
                )
            ).encode("utf-8")
        )
        name = f"気温{end}(℃)"
        shape = suggest_shape(path)
        assert shape["needed"] is False
        assert shape["options"] == {
            "header_row": 0, "data_start": 1, "columns": [0, 1, 2],
            "names": ["日付", name, "湿度"],
            "headers": ["日付", name, "湿度"],
        }
        assert shape["rows"][0] == ["日付", name, "湿度"]
        assert shape["rows"][1] == ["2024/1/1", "1.5", "10"]
        assert shape["columns"][1]["values"][:2] == ["1.5", "2.5"]

        # 案のとおりに読んでも止まらず, 設定なしと同じ表になる
        plain = load_data(path).frame
        shaped = load_data(path, **shape["options"]).frame
        assert list(shaped.columns) == list(plain.columns)
        pd.testing.assert_frame_equal(shaped, plain)
        assert len(shaped) == 8


def test_suggest_shape_with_newline_before_header(tmp_path: Path) -> None:
    """
    説明の行の欄に改行がある CSV で, 案の行の位置が読み込みとそろい,
    データの行を落とさずに読めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 説明の行, 空行, 列の名前の行, データの順
    path = tmp_path / "weather.csv"
    path.write_text(
        '観測地点,"東京\n(都心)"\n\n日付,気温\n'
        + "".join(f"2024-01-0{day},{day}.1\n" for day in range(1, 9)),
        encoding="utf-8"
    )
    shape = suggest_shape(path)
    assert shape["needed"] is True
    assert shape["rows"][:3] == [
        ["観測地点", "東京\n(都心)"], [], ["日付", "気温"]
    ]
    assert shape["options"]["header_row"] == 2
    assert shape["options"]["data_start"] == 3
    frame = load_data(path, **shape["options"]).frame
    assert list(frame.columns) == ["日付", "気温"]
    assert len(frame) == 8
    assert frame["気温"].iloc[0] == pytest.approx(1.1)
