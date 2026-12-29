import ast
import importlib
import inspect
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    describe_loaders, describe_steps, detect, export_dataset, load_data,
    load_dataset, load_recipe, prepare, preview, profile,
    readable_as_datetime
)
from ml_eda.loaders import (
    LOADERS, finish_table, option_flag, table_kind, to_datetime, to_numbers
)
from ml_eda.pipeline import assign_splits
from ml_eda.recipe import apply_lag


def make_table(rows: int = 300) -> pd.DataFrame:
    """
    気付きが出る列を持つ表を作る関数

    Parameters
    ----------
    rows: int = 300
        行の数

    Returns
    ----------
    frame: pd.DataFrame
        ID, 欠損の多い数値, 偏った数値, カテゴリ, 定数, 偏ったラベル,
        ラベルから作った列を持つ表
    """
    # 乱数を固定して列を作る
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "id": range(rows),
        "age": rng.normal(40, 10, rows).round(),
        "income": np.exp(rng.normal(10, 1, rows)),
        "city": rng.choice(list("ABCDE"), rows),
        "const": 1,
        "label": rng.choice(["no", "yes"], rows, p=[0.95, 0.05]),
    })
    frame.loc[:100, "age"] = np.nan
    frame["leak"] = (frame["label"] == "yes").astype(int) * 3

    return frame


def test_detect_and_load_formats(tmp_path: Path) -> None:
    """
    csv, tsv, json, jsonl, parquet, Excel, npy を判定して読めることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 同じ表を形式を変えて保存
    frame = make_table(50)
    frame.to_csv(tmp_path / "a.csv", index=False)
    frame.to_csv(tmp_path / "a.tsv", sep="\t", index=False)
    frame.to_csv(tmp_path / "a.txt", sep=";", index=False)
    frame.to_json(tmp_path / "a.json", orient="records")
    frame.to_json(tmp_path / "a.jsonl", orient="records", lines=True)
    np.save(tmp_path / "a.npy", np.arange(12.0).reshape(4, 3))
    names = ["a.csv", "a.tsv", "a.txt", "a.json", "a.jsonl"]

    # 任意の依存 (pyarrow, openpyxl) がある場合は parquet と Excel も
    try:
        frame.to_parquet(tmp_path / "a.parquet")
        names.append("a.parquet")
    except ImportError:
        pass
    try:
        frame.to_excel(tmp_path / "a.xlsx", index=False)
        names.append("a.xlsx")
    except ImportError:
        pass

    # どれも表として読め, 行と列が揃う
    for name in names:
        data = load_data(tmp_path / name)
        assert data.kind == "table", name
        assert data.frame.shape == frame.shape, name
        assert detect(tmp_path / name)[0]["loader"] == data.source["loader"]
    assert load_data(tmp_path / "a.npy").frame.shape == (4, 3)

    # 入れ子の JSON と, shift_jis の csv
    nested = {"meta": 1, "rows": [{"a": {"b": 1}, "c": 2}] * 3}
    (tmp_path / "n.json").write_text(json.dumps(nested), encoding="utf-8")
    assert set(load_data(tmp_path / "n.json").frame.columns) == {"a.b", "c"}
    frame[["city", "age"]].rename(columns={"city": "都市"}).to_csv(
        tmp_path / "sjis.csv", index=False, encoding="cp932"
    )
    assert "都市" in load_data(tmp_path / "sjis.csv").frame.columns
    assert {item["name"] for item in describe_loaders()} >= {
        "csv", "json", "parquet", "excel", "npy"
    }


def test_profile_findings(tmp_path: Path) -> None:
    """
    列の型の推定と, 気付き (ID, 欠損, 定数, 偏り, リーク, 偏った分布) を
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 分析して JSON にできることの確認
    make_table().to_csv(tmp_path / "t.csv", index=False)
    data = load_data(tmp_path / "t.csv")
    result = profile(data, target="label")
    json.dumps(result)

    # 列の型
    types = {name: info["type"] for name, info in result["columns"].items()}
    assert types["id"] == "id"
    assert types["age"] == "numeric"
    assert types["city"] == "categorical"
    assert types["const"] == "constant"
    assert result["target"]["task"] == "classification"

    # 気付きの識別子
    codes = {item["code"] for item in result["findings"]}
    assert {
        "id_like", "high_missing", "constant", "class_imbalance",
        "target_leak", "skewed"
    } <= codes
    assert result["findings"][0]["severity"] == "warning"


@pytest.mark.parametrize(("name", "kind"), [
    ("会員番号", "id"), ("商品コード", "id"), ("顧客ＩＤ", "id"),
    ("受付No.", "id"), ("member_id", "id"),
    # 番号の列らしくない名前は, 全て異なっても値として扱う
    ("番号札の枚数", "numeric"), ("年収", "numeric"), ("piano", "numeric"),
])
def test_shuffled_numbers(tmp_path: Path, name: str, kind: str) -> None:
    """
    行が番号の順に並んでいない表でも, 名前から番号の列と分かれば ID とみなし,
    学習に使わないよう知らせることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    name: str
        列の名前
    kind: str
        求める型

    Returns
    ----------
    None
    """
    numbers = np.random.default_rng(0).permutation(np.arange(1000, 1200))
    frame = pd.DataFrame({name: numbers, "値": np.linspace(0, 1, 200)})
    frame.to_csv(tmp_path / "t.csv", index=False)
    result = profile(load_data(tmp_path / "t.csv"))
    assert result["columns"][name]["type"] == kind
    noticed = [item["columns"] for item in result["findings"]
               if item["code"] == "id_like"]
    assert noticed == ([[name]] if kind == "id" else [])

    # 同じ番号の行が 2 つある列は, 今までどおり値として扱う
    frame.loc[0, name] = frame.loc[1, name]
    frame.to_csv(tmp_path / "twice.csv", index=False)
    twice = profile(load_data(tmp_path / "twice.csv"))
    assert twice["columns"][name]["type"] == "numeric"


def test_timeseries(tmp_path: Path) -> None:
    """
    日時の列から時系列と推定し, 間隔, 抜け, 周期を求めることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 7 日周期の系列から 2 日を抜き, 順番を崩して保存
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=200, freq="D")
        .astype(str),
        "value": np.sin(np.arange(200) * 2 * np.pi / 7)
        + rng.normal(0, 0.1, 200),
    }).drop(index=[50, 51]).sample(frac=1, random_state=0)
    frame.to_csv(tmp_path / "ts.csv", index=False)

    # 時刻の順に並び, 1 日の間隔, 抜け 1 か所, 周期 7
    data = load_data(tmp_path / "ts.csv")
    assert data.kind == "timeseries"
    assert data.frame["date"].is_monotonic_increasing
    series = profile(data)["timeseries"]
    assert series["interval_seconds"] == 86400
    assert series["gaps"] == 1
    assert series["columns"]["value"]["period"] == 7


def test_recipe_export_and_load(tmp_path: Path) -> None:
    """
    レシピで前処理と層化の分割をし, 書き出して読み込み直せることと,
    当てはめが学習用のデータだけで行われることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 前処理のレシピ
    frame = make_table()
    frame.to_csv(tmp_path / "t.csv", index=False)
    data = load_data(tmp_path / "t.csv")
    recipe = {
        "target": "label", "task": "classification",
        "steps": [
            {"op": "drop_columns", "columns": ["id", "leak", "const"]},
            {"op": "impute", "columns": ["age"], "strategy": "median",
             "indicator": True},
            {"op": "log", "columns": ["income"]},
            {"op": "one_hot", "columns": "auto"},
            {"op": "standardize", "columns": ["age", "income"]},
        ],
        "split": {"method": "stratified", "valid": 0.2, "test": 0.1},
    }

    # 1 段ずつの前と後
    view = preview(data, recipe, 4)
    assert "city=A" in view["added"] and "city" in view["removed"]

    # 標準化は学習用のデータだけで当てはめる (学習用の平均は 0)
    prepared = prepare(data, recipe)
    train = prepared.frames["train"]
    assert abs(train["age"].mean()) < 1e-9
    assert abs(prepared.frames["valid"]["age"].mean()) > 1e-6
    assert set(prepared.frames["valid"]["label"]) == {0, 1}

    # 書き出しと読み込み
    info = export_dataset(data, recipe, tmp_path / "ds")
    assert info["classes"] == ["no", "yes"]
    assert sum(item["rows"] for item in info["splits"].values()) == 300
    dataset = load_dataset(tmp_path / "ds")
    x, y = dataset.arrays("train")
    assert x.shape == (info["splits"]["train"]["rows"], len(dataset.features))
    assert y.dtype == np.int64

    # 新しいデータに同じ前処理 (当てはめ直さない)
    new = dataset.transform(frame.head(5))
    assert list(new.columns) == dataset.features
    # 欠損だった age は, 学習用の中央値で埋めてから学習用の平均と幅で変換
    steps = dataset.recipe["steps"]
    median = steps[1]["state"]["values"]["age"]
    center, scale = steps[4]["state"]["values"]["age"]
    assert np.isclose(new["age"].iloc[0], (median - center) / scale)

    # 既にあるディレクトリは置き換えない
    with pytest.raises(FileExistsError):
        export_dataset(data, recipe, tmp_path / "ds")


def test_time_split_and_lag(tmp_path: Path) -> None:
    """
    時系列の時刻の順の分割と, 過去の値の列を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 時刻の順に並べた系列
    frame = pd.DataFrame({
        "time": pd.date_range("2024-01-01", periods=100, freq="h"),
        "y": np.arange(100.0),
    })
    frame.to_csv(tmp_path / "ts.csv", index=False)
    data = load_data(tmp_path / "ts.csv")
    recipe = {
        "target": "y", "task": "forecasting",
        "steps": [
            {"op": "lag", "columns": ["y"], "lags": [1, 2], "windows": [3]},
            {"op": "drop_missing"},
            {"op": "datetime_parts", "columns": ["time"],
             "parts": ["hour", "weekday"]},
        ],
        "split": {"method": "time", "valid": 0.2},
    }

    # 検証用は学習用より後の時刻で, ずらした値は 1 つ前の値
    prepared = prepare(data, recipe)
    train, valid = prepared.frames["train"], prepared.frames["valid"]
    assert train["y"].max() < valid["y"].min()
    assert (train["y_lag1"] == train["y"] - 1).all()
    assert "time_hour" in prepared.features
    assert "y" not in prepared.features

    # lag の auto は目的の列も選ぶ (目的の列そのものは学習に使わない)
    recipe["steps"][0] = {"op": "lag", "columns": "auto", "lags": [1]}
    prepared = prepare(data, recipe)
    assert "y_lag1" in prepared.features and "y" not in prepared.features


def test_recipe_errors() -> None:
    """
    レシピのエラー (新しいバージョン, 知らない手順, 知らない分割) を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # どれも理由付きの ValueError
    with pytest.raises(ValueError, match="format_version"):
        load_recipe({"format_version": 99})
    with pytest.raises(ValueError, match="op"):
        load_recipe({"steps": [{"op": "magic"}]})
    with pytest.raises(ValueError, match="分割"):
        load_recipe({"split": {"method": "magic"}})
    assert {step["op"] for step in describe_steps()} >= {
        "impute", "standardize", "one_hot", "lag"
    }


def test_listed_categories(tmp_path: Path) -> None:
    """
    並びを書いた label_encode は, 学習用に無いカテゴリにも決めた番号を付け, 書き出
    した後の新しい表にも同じ番号を付けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 霧は検証用だけにある
    frame = pd.DataFrame({
        "sky": ["雨", "晴れ"] * 6 + ["霧", "雨"], "x": range(14),
        "part": ["train"] * 12 + ["valid"] * 2
    })
    frame.to_csv(tmp_path / "t.csv", index=False)
    data = load_data(tmp_path / "t.csv")
    numbers = {}
    for name, given in (
        ("learned", {}), ("listed", {"categories": ["晴れ", "雨", "霧"]})
    ):
        export_dataset(data, {
            "format_version": 1, "task": "none",
            "split": {"method": "given", "column": "part"},
            "steps": [{"op": "label_encode", "columns": ["sky"], **given}],
        }, tmp_path / name)
        made = load_dataset(tmp_path / name)
        numbers[name] = [*made.frames["valid"]["sky"]]
    assert numbers == {"learned": [-1, 1], "listed": [2, 1]}
    fresh = made.transform(pd.DataFrame({
        "sky": ["霧", "雪"], "x": [1, 2], "part": "valid"
    }))
    assert [*fresh["sky"]] == [2, -1]


@pytest.mark.parametrize("categories, told", [
    (["晴れ"], "列 sky に、「カテゴリの順」に無い値があります \\(雨\\)。"),
    (["晴れ", "雨", "雨"], "同じ値が 2 回以上あります \\(雨\\)。"),
    ([1, 1.0], "同じ値が 2 回以上あります \\(1\\)。"),
    ("晴れ", "番号を付けるカテゴリを並べて書いてください。"),
    ([], "番号を付けるカテゴリを並べて書いてください。"),
])
def test_wrong_categories_refused(
    tmp_path: Path, categories: Any, told: str
) -> None:
    """
    学習用の値が足りない並びと, 番号の決まらない並びを断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    categories: Any
        カテゴリの並び
    told: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    pd.DataFrame({"sky": ["雨", "晴れ"] * 6, "x": range(12)}).to_csv(
        tmp_path / "t.csv", index=False
    )
    data = load_data(tmp_path / "t.csv")
    with pytest.raises(ValueError, match=told):
        prepare(data, {
            "format_version": 1, "task": "none", "split": {"method": "none"},
            "steps": [{"op": "label_encode", "columns": ["sky"],
                       "categories": categories}],
        })


def test_units_dates_and_series(tmp_path: Path) -> None:
    """
    単位の付いた数, 書き方の混ざった日付, 店ごとの系列 (系列ごとのずらし)
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 店の 30 日分. 売上は円付き, 日付は 3 つの書き方
    rows = []
    for store, base in (("A店", 100), ("B店", 1000)):
        for day in range(30):
            date = pd.Timestamp("2024-01-01") + pd.Timedelta(days=day)
            text = (
                f"{date.year}年{date.month}月{date.day}日" if day % 3 == 0
                else date.strftime("%Y/%m/%d") if day % 3 == 1
                else date.strftime("%Y-%m-%d")
            )
            rows.append({
                "date": text, "store": store,
                "sales": f"{base + day:,}円", "rate": f"{day % 5}%",
            })
    pd.DataFrame(rows).sample(frac=1, random_state=0).to_csv(
        tmp_path / "s.csv", index=False
    )
    data = load_data(tmp_path / "s.csv")
    assert data.kind == "timeseries"
    assert data.roles == {"time": "date", "series": "store"}
    assert data.frame["sales"].dtype == float
    assert data.frame["rate"].max() == 4

    # 店ごとの系列の気付きと, 間隔は 1 つの系列で
    result = profile(data, target="sales")
    codes = {item["code"] for item in result["findings"]}
    assert "panel_series" in codes and "irregular_interval" not in codes
    assert result["timeseries"]["series_by"] == "store"

    # 系列ごとにずらすと, 1 つ前の値は同じ店の前の日
    recipe = {
        "target": "sales", "task": "forecasting",
        "steps": [{"op": "lag", "columns": ["sales"], "lags": [1],
                   "windows": [2], "by": ["store"]}],
        "split": {"method": "none"},
    }
    frame = prepare(data, recipe).frames["train"]
    b = frame[frame["store"] == "B店"]
    assert (b["sales"] - b["sales_lag1"]).dropna().eq(1).all()
    assert b["sales_mean2"].dropna().min() >= 1000


def test_review_fixes_units_panel() -> None:
    """
    単位とマイナスの書き方, 日本語の日時, 注文の表を時系列にしないこと,
    系列の列の欠損を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 単位の違う値が混ざれば数にしない. 0 で始まる値も. マイナスは前でも
    assert to_numbers(pd.Series(["1kg", "500g", "2kg"])) is None
    assert to_numbers(pd.Series(["001件", "002件"])) is None
    assert to_numbers(pd.Series(["-¥100", "¥-200", "¥300"])).tolist() == [
        -100, -200, 300
    ]

    # 日と時の間に空白の無い日時, 時だけ, 年月だけ
    stamps = to_datetime(pd.Series(["2024年1月3日12時30分", "2024年1月4日9時"]))
    assert stamps.dt.hour.tolist() == [12, 9]
    assert to_datetime(pd.Series(["2024年1月", "2024年2月"])).notna().all()

    # 読み込みが日時として読む列かの判定 (変換と同じ決まり). 点で区切った
    # コード, 数, 真偽値は日時にしない
    assert readable_as_datetime(pd.Series(["2024年1月3日 12時30分"] * 3))
    assert readable_as_datetime(pd.Series(["2024-01-05", None, "2024/1/6"]))
    assert readable_as_datetime(pd.Series(pd.date_range("2024-01-01",
                                                        periods=3)))
    assert readable_as_datetime(
        pd.Series(["2024-01-05", "2024-01-06"], dtype="category")
    )
    assert not readable_as_datetime(pd.Series(["1.2.10", "1999.1", "A1"]))
    assert not readable_as_datetime(pd.Series([20240105, 20240106]))
    assert not readable_as_datetime(pd.Series([True, False]))
    assert not readable_as_datetime(
        pd.Series(pd.period_range("2024-01", periods=3, freq="M"))
    )

    # 大きな列は標本で判定する (全ての値で判定するのと同じ答え). 日付の
    # 区切りを含むが日時でない郵便番号の列は, 標本でも日時にしない
    days = pd.Series(pd.date_range("2024-01-01", periods=30_000).strftime(
        "%Y-%m-%d"
    ))
    assert readable_as_datetime(days)
    assert readable_as_datetime(days, sample=None)
    postal = pd.Series([f"{index % 900 + 100}-{index:04d}"
                        for index in range(30_000)])
    assert not readable_as_datetime(postal)

    # 注文の表 (顧客ごとの日がまばら) は時系列にしない
    rng = np.random.default_rng(0)
    orders = pd.DataFrame({
        "date": pd.Timestamp("2024-01-01")
        + pd.to_timedelta(rng.integers(0, 365, 2000), unit="D"),
        "customer": rng.integers(0, 150, 2000).astype(str),
    })
    assert table_kind(orders)[0] == "table"

    # 系列の列の欠損は, 1 つの系列として扱う (ずらした値を欠損にしない)
    frame = pd.DataFrame({
        "y": [1.0, 2.0, 3.0, 4.0], "s": ["a", None, "a", None]
    })
    result = apply_lag(
        frame, {"columns": ["y"], "lags": [1], "by": ["s"]}, {}
    )
    assert result["y_lag1"].tolist()[2:] == [1.0, 2.0]



def test_time_split_keeps_same_time_together() -> None:
    """
    時刻の順の分割で, 同じ時刻の行が学習用と検証用にまたがらないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 3 店の 10 日分 (30 行) を 2 割で分けると, 境目が日の途中になる
    frame = pd.DataFrame({
        "date": np.repeat(pd.date_range("2024-01-01", periods=10), 3),
        "store": ["a", "b", "c"] * 10,
    })
    labels = assign_splits(
        frame, {"method": "time", "valid": 0.25}, {"time": "date"}
    )
    per_day = frame.assign(split=labels).groupby("date")["split"].nunique()
    assert (per_day == 1).all()
    last_train = frame["date"][labels == "train"].max()
    assert last_train < frame["date"][labels == "valid"].min()


def test_panel_needs_shared_times(tmp_path: Path) -> None:
    """
    時刻が行ごとに違う表の 2 値の列を, 系列を分ける列にしないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 投稿の時刻は行ごとに違い, 重複した行だけで時刻が重なるレビュー
    times = pd.date_range("2025-01-01", periods=400, freq="h")
    frame = pd.DataFrame({
        "posted": times.strftime("%Y/%m/%d %H:%M"),
        "stars": [1, 5] * 200,
        "label": ["悪い", "良い"] * 200,
    })
    frame = pd.concat([frame, frame.head(20)])
    path = tmp_path / "reviews.csv"
    frame.to_csv(path, index=False)
    data = load_data(path)
    assert data.kind == "timeseries" and "series" not in data.roles

    # 同じ時刻に 2 つの店が並べば系列
    shops = pd.DataFrame({
        "date": list(times.strftime("%Y-%m-%d %H:%M")) * 2,
        "shop": ["A"] * 400 + ["B"] * 400,
        "sales": range(800),
    })
    shops.to_csv(path, index=False)
    assert load_data(path).roles.get("series") == "shop"

    # 片方の店が後から始まっても (並ぶ時刻が 4 割) 系列
    late = shops[(shops["shop"] == "A") | (shops.index >= 640)]
    late.to_csv(path, index=False)
    assert load_data(path).roles.get("series") == "shop"


def test_excel_sheets(tmp_path: Path) -> None:
    """
    Excel の全てのシートの名前を記録し, 他のシートを気付きにすることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 枚のシート (読み込みの既定は最初のシート)
    pytest.importorskip("openpyxl")
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"a": [1, 2, 3]}).to_excel(
            writer, sheet_name="表紙", index=False
        )
        pd.DataFrame({"b": [4, 5, 6]}).to_excel(
            writer, sheet_name="売上", index=False
        )
    data = load_data(path)
    assert data.source["sheets"] == ["表紙", "売上"]
    assert data.source["sheet"] == "表紙"
    result = profile(data)
    assert result["overview"]["sheets"] == ["表紙", "売上"]
    codes = {item["code"]: item for item in result["findings"]}
    assert "売上" in codes["multiple_sheets"]["message"]

    # 名前で選んだシート
    chosen = load_data(path, sheet="売上")
    assert list(chosen.frame) == ["b"] and chosen.source["sheet"] == "売上"
    assert load_data(path, sheet=1).source["sheet"] == "売上"
    assert load_data(path, sheet=np.int64(-1)).source["sheet"] == "売上"
    with pytest.raises(ValueError, match="シートの番号 5"):
        load_data(path, sheet=5)
    with pytest.raises(ValueError, match="シート 無い"):
        load_data(path, sheet="無い")

    # 1 枚だけなら気付きにしない
    single = tmp_path / "one.xlsx"
    pd.DataFrame({"a": [1, 2]}).to_excel(single, index=False)
    codes = [item["code"] for item in profile(load_data(single))["findings"]]
    assert "multiple_sheets" not in codes


def test_time_lag() -> None:
    """
    時刻でずらす lag (抜けを挟んでも暦でずらす) を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 店 A は 1 月 3 日が休み. 並びは時刻の順でなくてよい
    frame = pd.DataFrame({
        "date": pd.to_datetime([
            "2024-01-05", "2024-01-01", "2024-01-02", "2024-01-04",
            "2024-01-01", "2024-01-02", "2024-01-03",
        ]),
        "shop": ["A", "A", "A", "A", "B", "B", "B"],
        "v": [5.0, 1.0, 2.0, 4.0, 10.0, 20.0, 30.0],
    })
    params = {
        "columns": ["v"], "lags": [1, 2], "windows": [2], "by": ["shop"],
        "time": "date", "freq": "1D",
    }
    result = apply_lag(frame, params, {})
    a = result[result["shop"] == "A"].set_index("date")
    # 休みの翌日の 1 つ前は, 休みより前の最も近い値 (2 日の 2)
    assert a.loc["2024-01-04", "v_lag1"] == 2.0
    assert a.loc["2024-01-05", "v_lag2"] == 2.0
    # 2 日の移動平均は, その日を含めない直前の 2 日にある値だけ
    assert a.loc["2024-01-05", "v_mean2"] == 4.0
    assert np.isnan(a.loc["2024-01-01", "v_lag1"])
    # 系列をまたがない
    b = result[result["shop"] == "B"].set_index("date")
    assert b.loc["2024-01-03", "v_mean2"] == 15.0
    assert list(result.index) == list(frame.index)

    # exact は, その時刻が無ければ欠損
    exact = apply_lag(frame, {**params, "match": "exact"}, {})
    assert np.isnan(exact.loc[3, "v_lag1"])

    # 同じ時刻の行は移動平均に全て入れる (1 と 10 の平均)
    twice = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
        "v": [1.0, 10.0, 3.0],
    })
    doubled = apply_lag(twice, {
        "columns": ["v"], "lags": [1], "windows": [2], "time": "date",
    }, {})
    assert doubled.loc[2, "v_mean2"] == 5.5 and doubled.loc[2, "v_lag1"] == 10

    # 書き方の混ざった文字の日付も読む
    mixed = twice.assign(date=["2024/01/01", "2024-01-01", "2024-01-02 00:00"])
    assert apply_lag(mixed, {
        "columns": ["v"], "lags": [1], "time": "date",
    }, {}).loc[2, "v_lag1"] == 10

    # 読めない間隔, 空の間隔, 数値でない列, 時刻の列が無い場合はエラー
    with pytest.raises(ValueError, match="freq"):
        apply_lag(frame, {**params, "freq": "毎日"}, {})
    with pytest.raises(ValueError, match="freq"):
        apply_lag(frame, {**params, "freq": None}, {})
    with pytest.raises(ValueError, match="数値"):
        apply_lag(frame, {**params, "columns": ["shop", "v"], "by": []}, {})
    with pytest.raises(ValueError, match="時刻の列"):
        apply_lag(frame, {**params, "time": "when"}, {})


def test_transform_with_lag(tmp_path: Path) -> None:
    """
    目的の列の過去の値の列を使うデータセットで, 新しいデータに前処理を
    かけられることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 目的の列も過去の値にする (columns: auto)
    days = pd.date_range("2024-01-01", periods=60, freq="D")
    frame = pd.DataFrame({
        "date": days.strftime("%Y-%m-%d"),
        "sales": np.arange(60, dtype=float) * 2 + 1,
        "temp": np.linspace(0, 10, 60),
    })
    path = tmp_path / "s.csv"
    frame.to_csv(path, index=False)
    data = load_data(path)
    recipe = {
        "target": "sales", "task": "forecasting",
        "steps": [
            {"op": "lag", "columns": "auto", "lags": [1]},
            {"op": "drop_missing"},
            {"op": "standardize", "columns": "auto"},
        ],
        "split": {"method": "time", "valid": 0.2},
    }
    export_dataset(data, recipe, tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    assert "sales_lag1" in dataset.features

    # 過去の値を含めて渡すと, 学習のときと同じ値になる (最初の行は過去が
    # 無いので欠損. 学習用は欠損の行を落とした後の並び)
    out = dataset.transform(data.frame)
    train = dataset.frames["train"]
    assert np.isnan(out["sales_lag1"].iloc[0])
    assert np.allclose(
        out["sales_lag1"].iloc[1:1 + len(train)], train["sales_lag1"]
    )

    # 目的の列が無ければ, 足りない列を挙げたエラー
    with pytest.raises(ValueError, match="sales の過去の値"):
        dataset.transform(data.frame.drop(columns=["sales"]))

    # 学習のときに落とした列は, 新しいデータに無くてよい
    recipe["steps"] = [
        {"op": "drop_columns", "columns": ["temp"]}, *recipe["steps"]
    ]
    export_dataset(data, recipe, tmp_path / "ds2")
    dropped = load_dataset(tmp_path / "ds2")
    assert list(dropped.transform(data.frame.drop(columns=["temp"]))) == [
        "sales_lag1"
    ]


def test_time_lag_internal_names() -> None:
    """
    内部の列の名前 (__time など) と同じ名前の列があっても, 時刻でずらせる
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # __time, __row, __by0 という名前の列をずらす
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-04"]),
        "__by0": ["A", "A", "A"],
        "__time": [1.0, 2.0, 4.0],
        "__row": [10.0, 20.0, 40.0],
    })
    result = apply_lag(frame, {
        "columns": ["__time", "__row"], "lags": [1], "windows": [2],
        "by": ["__by0"], "time": "date",
    }, {})
    assert result["__time_lag1"].tolist()[1:] == [1.0, 2.0]
    assert result["__row_mean2"].tolist()[1:] == [10.0, 20.0]
    assert list(result.columns[:4]) == list(frame.columns)


def test_many_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    200 本を超える系列 (商品ごとの売上など) も系列を分ける列にし, 見本で
    分析しても時刻の間隔が正しいことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        見本の行の数を小さくするため

    Returns
    ----------
    None
    """
    # 600 の商品の 20 日分 (1 万 2000 行)
    days = pd.date_range("2024-01-01", periods=20, freq="D")
    frame = pd.DataFrame({
        "date": np.tile(days.strftime("%Y-%m-%d"), 600),
        "item": np.repeat([f"P{k:04d}" for k in range(600)], 20),
        "sales": np.arange(12000) % 97,
    })
    path = tmp_path / "items.csv"
    frame.to_csv(path, index=False)
    data = load_data(path)
    assert data.roles.get("series") == "item"
    result = profile(data)
    assert result["timeseries"]["series_count"] == 600

    # 見本で分析するほど多くても, 間隔は間引く前の最も長い系列で (1 日)
    monkeypatch.setattr(sys.modules["ml_eda.profile"], "SAMPLE_ROWS", 1000)
    sampled = profile(data)
    assert sampled["overview"]["sampled"]
    assert sampled["timeseries"]["interval_seconds"] == 86400


def test_transform_keeps_features_of_target_steps(tmp_path: Path) -> None:
    """
    目的の列と特徴量を同じ手順で変えたレシピでも, 新しいデータの特徴量に
    学習のときと同じ変換をかけることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 目的の列 y と特徴量 x を同じ手順で対数, 切り詰め, 標準化
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "x": rng.uniform(10, 100, 40), "y": rng.uniform(100, 900, 40)
    })
    path = tmp_path / "r.csv"
    frame.to_csv(path, index=False)
    recipe = {
        "target": "y", "task": "regression",
        "steps": [
            {"op": "log", "columns": ["x", "y"]},
            {"op": "clip", "columns": ["x", "y"]},
            {"op": "standardize", "columns": ["x", "y"]},
        ],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }
    export_dataset(load_data(path), recipe, tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")

    # 目的の列の有る無しに依らず, 当てはめた値で変えた x
    steps = {s["op"]: s for s in dataset.recipe["steps"]}
    low, high = steps["clip"]["state"]["bounds"]["x"]
    center, scale = steps["standardize"]["state"]["values"]["x"]
    expected = (np.log1p(frame["x"]).clip(low, high) - center) / scale
    for given in (frame, frame.drop(columns=["y"])):
        out = dataset.transform(given)
        assert list(out.columns) == ["x"]
        assert np.allclose(out["x"], expected)


def test_transform_target_indicator_and_lag(tmp_path: Path) -> None:
    """
    目的の列の欠損の目印と, 変えた目的の列の過去の値の列を, 推論のときも
    学習のときと同じに作ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # x と y の欠損の目印, y を対数にしてから過去の値
    frame = pd.DataFrame({
        "x": [1.0, None, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "y": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0],
    })
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    recipe = {
        "target": "y", "task": "regression",
        "steps": [
            {"op": "impute", "columns": ["x", "y"], "indicator": True},
            {"op": "log", "columns": ["x", "y"]},
            {"op": "lag", "columns": ["y"], "lags": [1]},
        ],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }
    export_dataset(load_data(path), recipe, tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    assert "y_missing" in dataset.features

    # 目印は 0, 過去の値は対数にした y をずらした値
    out = dataset.transform(frame)
    assert (out["y_missing"] == 0).all()
    assert np.allclose(
        out["y_lag1"].iloc[1:], np.log1p(frame["y"]).iloc[:-1]
    )


def test_transform_row_steps_before_lag(tmp_path: Path) -> None:
    """
    推論のときも行を落とす手順で過去の値の前後関係をそろえ, 行の並びは
    入力のままにすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 重複した行と, 条件で落とす行を含む系列
    frame = pd.DataFrame({
        "kind": ["a", "a", "a", "b", "a", "a", "a", "a"],
        "y": [1.0, 2.0, 2.0, 9.0, 3.0, 4.0, 5.0, 6.0],
    })
    frame.loc[2] = frame.loc[1]
    path = tmp_path / "s.csv"
    frame.to_csv(path, index=False)
    recipe = {
        "target": "y", "task": "regression",
        "steps": [
            {"op": "drop_duplicates"},
            {"op": "filter_rows", "column": "kind", "compare": "==",
             "value": "a"},
            {"op": "lag", "columns": ["y"], "lags": [1]},
            {"op": "drop_missing"},
        ],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }
    export_dataset(load_data(path), recipe, tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")

    # 重複は残した行と同じ値, 落とした行は欠損と手順の名前
    out = dataset.transform(frame)
    assert len(out) == len(frame)
    lag = out["y_lag1"].tolist()
    assert np.isnan(lag[0]) and lag[1] == 1.0 and lag[2] == 1.0
    assert np.isnan(lag[3])
    assert lag[4:] == [2.0, 3.0, 4.0, 5.0]
    assert out.attrs["dropped"] == {0: "drop_missing", 3: "filter_rows"}

    # 目的の列の欠損 (先の予測) は欠損の手順で落とさない
    future = frame.copy()
    future.loc[len(future)] = ["a", np.nan]
    out = dataset.transform(future)
    assert out["y_lag1"].iloc[-1] == 6.0


def test_transform_target_gaps_and_twins(tmp_path: Path) -> None:
    """
    目的の列が途中で欠けた履歴でも過去の値を学習のときとそろえ, 同じ名前
    の列をエラーにすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 3 行目の目的の列が欠けた系列 (学習のときはこの行を除いてずらす)
    frame = pd.DataFrame({"y": [1.0, 2.0, None, 4.0, 5.0, 6.0, 7.0, 8.0]})
    path = tmp_path / "g.csv"
    frame.to_csv(path, index=False)
    recipe = {
        "target": "y", "task": "regression",
        "steps": [{"op": "lag", "columns": ["y"], "lags": [1]}],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }
    export_dataset(load_data(path), recipe, tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")

    # 分かる行は分かる行だけで, 欠けた行は全ての行でずらした値
    out = dataset.transform(frame)
    lag = out["y_lag1"].tolist()
    assert np.isnan(lag[0])
    assert lag[1:] == [1.0, 2.0, 2.0, 4.0, 5.0, 6.0, 7.0]

    # 同じ名前の列
    twins = pd.concat([frame, frame], axis=1)
    with pytest.raises(ValueError, match="同じ名前の列"):
        dataset.transform(twins)


def test_load_dates_with_blank_cells(tmp_path: Path) -> None:
    """
    日付の列に空のセルがある表を読めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 日本語の書き方と空のセルが混ざった日付
    path = tmp_path / "d.csv"
    path.write_text("date,v\n2024-01-01,1\n,2\n2024年1月3日,3\n",
                    encoding="utf-8")
    data = load_data(path)
    assert pd.api.types.is_datetime64_any_dtype(data.frame["date"])
    assert data.frame["date"].isna().sum() == 1


def test_lag_window_gap() -> None:
    """
    移動平均をいくつ前から始めるか (gap) を, 行でずらす場合と時刻でずらす
    場合の両方で確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1, 2, 3, 4, 5 日の値. gap 2 の 2 日の平均は 2 つ前と 3 つ前
    frame = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=5),
        "v": [1.0, 2.0, 3.0, 4.0, 5.0],
    })
    rows = apply_lag(frame, {"columns": ["v"], "lags": [2], "windows": [2],
                             "gap": 2}, {})
    assert list(rows["v_mean2_gap2"].iloc[3:]) == [1.5, 2.5]
    assert np.isnan(rows["v_mean2_gap2"].iloc[2])
    times = apply_lag(frame, {"columns": ["v"], "lags": [2], "windows": [2],
                              "gap": 2, "time": "date"}, {})
    assert list(times["v_mean2_gap2"].iloc[3:]) == [1.5, 2.5]

    # ウィンドウが一部だけ埋まる行と, gap を付けてもずらした値は変わらない
    assert times["v_mean2_gap2"].iloc[2] == 1.0
    assert list(times["v_lag2"].iloc[2:]) == [1.0, 2.0, 3.0]

    # 休みの日 (3 日) を挟んでも, ウィンドウに値があれば平均を出す. 系列ごと
    holiday = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-04",
                                "2024-01-05", "2024-01-01", "2024-01-03"]),
        "shop": ["A", "A", "A", "A", "B", "B"],
        "v": [1.0, 2.0, 4.0, 5.0, 10.0, 30.0],
    })
    gapped = apply_lag(holiday, {
        "columns": ["v"], "lags": [2], "windows": [2], "gap": 2,
        "time": "date", "by": ["shop"],
    }, {})
    assert gapped.loc[2, "v_mean2_gap2"] == 1.5
    assert gapped.loc[3, "v_mean2_gap2"] == 2.0
    # 店 B の 3 日は 1 日と 2 日のウィンドウ (B の 1 日の 10 だけ. A の値は入らない)
    assert gapped.loc[5, "v_mean2_gap2"] == 10.0
    assert np.isnan(gapped.loc[4, "v_mean2_gap2"])

    # 既定 (gap 1) の列の名前は gap の付かない形. 1 以上の整数でなければエラー
    plain = apply_lag(frame, {"columns": ["v"], "windows": [2]}, {})
    assert plain["v_mean2"].iloc[2] == 1.5
    for bad in (0, 1.5, True, "2"):
        with pytest.raises(ValueError, match="gap"):
            apply_lag(frame, {"columns": ["v"], "windows": [2], "gap": bad},
                      {})


def test_public_names_for_screen_and_inference() -> None:
    """
    画面と推論が使う名前が公開され, frame_view の形が約束どおりかを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    import ml_eda
    from ml_eda import (
        DATASET_FORMAT_VERSION, ITEMS_FORMAT_VERSIONS, PLACEMENTS, frame_view,
        read_image, readable_as_datetime
    )
    from ml_eda import items, loaders, media, pipeline

    # 公開の名前と, 元のモジュールの名前が同じもの
    for name in ("frame_view", "DATASET_FORMAT_VERSION",
                 "ITEMS_FORMAT_VERSIONS", "PLACEMENTS", "read_image",
                 "readable_as_datetime"):
        assert name in ml_eda.__all__
    assert frame_view is pipeline.frame_view
    assert read_image is media.read_image
    assert readable_as_datetime is loaders.readable_as_datetime
    assert DATASET_FORMAT_VERSION == pipeline.DATASET_FORMAT_VERSION == 1
    assert ITEMS_FORMAT_VERSIONS == pipeline.ITEMS_FORMAT_VERSIONS == (2, 3)

    # 項目の置き方は名前の組
    assert PLACEMENTS is items.PLACEMENTS
    assert PLACEMENTS == ("file", "directory", "column")

    # 鍵は rows, columns (name, dtype), head の 3 つ
    frame = pd.DataFrame({
        "i": [1, 2, 3],
        "f": [1.5, np.nan, np.inf],
        "b": [True, False, True],
        "nb": pd.array([True, None, False], dtype="boolean"),
        "ni": pd.array([1, None, 3], dtype="Int64"),
        "s": ["a", None, "c"],
        "t": pd.to_datetime(["2024-01-01", None, "2024-01-03"]),
        "l": [[1], [2], [3]],
        "c": pd.Categorical(["x", "y", "x"]),
    })
    view = frame_view(frame, 2)
    assert set(view) == {"rows", "columns", "head"}
    assert view["rows"] == 3 and type(view["rows"]) is int
    assert view["columns"][0] == {"name": "i", "dtype": "int64"}
    assert [c["name"] for c in view["columns"]] == list(frame.columns)
    for column in view["columns"]:
        assert set(column) == {"name", "dtype"}
        assert all(type(value) is str for value in column.values())

    # 値は int, 有限の float, bool, str か None. 欠損と無限大は None
    assert view["head"] == [
        [1, 1.5, True, True, 1, "a", "2024-01-01 00:00:00", "[1]", "x"],
        [2, None, False, None, None, None, None, "[2]", "y"],
    ]
    for row in view["head"]:
        assert len(row) == len(frame.columns)
        for value in row:
            assert value is None or type(value) in (int, float, bool, str)
    assert frame_view(frame.iloc[2:], 5)["head"][0][1] is None
    json.dumps(view, allow_nan=False)


def test_public_read_image(tmp_path: Path) -> None:
    """
    公開の read_image が 1 枚の画像を uint8 の書き込める配列にするかを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    Image = pytest.importorskip("PIL.Image")
    from ml_eda import read_image

    # 色の画像は (高さ, 幅, 3) の uint8
    Image.new("RGB", (4, 3), (10, 20, 30)).save(tmp_path / "rgb.png")
    image = read_image(tmp_path / "rgb.png")
    assert image.shape == (3, 4, 3) and image.dtype == np.uint8
    assert image.flags.writeable and image[0, 0].tolist() == [10, 20, 30]


def read_option_names(function: object, seen: set) -> set:
    """
    関数が読み込みの設定 (options) から読む名前を集める関数

    Parameters
    ----------
    function: object
        調べる関数 (options を渡す先の ml_eda の関数もたどる)
    seen: set
        調べ終えた関数 (同じ関数を二度調べない)

    Returns
    ----------
    names: set
        options.get, options[...], option_flag で読む設定の名前

    Raises
    ----------
    AssertionError
        options を, 引数 options を持つ ml_eda の関数と option_flag の
        他に渡す場合 (読む名前を見逃さないため)
    """
    # 調べ終えた関数は飛ばす
    names = set()
    if function in seen:
        return names
    seen.add(function)
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    # 部品どうしが使い合うときに, 関数の中で読む部品
    known = {**function.__globals__, **{
        item.asname or item.name: getattr(
            importlib.import_module(node.module), item.name
        ) for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
        for item in node.names
    }}
    for node in ast.walk(tree):
        # options["名前"]
        if isinstance(node, ast.Subscript) and isinstance(
            node.value, ast.Name
        ) and node.value.id == "options":
            if isinstance(node.slice, ast.Constant):
                names.add(node.slice.value)
        if not isinstance(node, ast.Call):
            continue

        # options.get("名前")
        call = node.func
        if isinstance(call, ast.Attribute) and isinstance(
            call.value, ast.Name
        ) and call.value.id == "options" and call.attr == "get":
            names.add(node.args[0].value)
            continue

        # options を渡す先の関数 (位置, options=options, **options.
        # option_flag は 2 つ目の引数が名前)
        given = [
            index for index, arg in enumerate(node.args)
            if isinstance(arg, ast.Name) and arg.id == "options"
        ]
        keyword = any(
            isinstance(item.value, ast.Name) and item.value.id == "options"
            for item in node.keywords
        )
        if not given and not keyword:
            continue
        callee = known.get(call.id) if isinstance(call, ast.Name) else None
        if callee is option_flag and given:
            names.add(node.args[given[0] + 1].value)
        elif inspect.isfunction(callee) and (
            callee.__module__.startswith("ml_eda")
        ) and "options" in inspect.signature(callee).parameters:
            names |= read_option_names(callee, seen)
        else:
            # 辿れない先に渡すと, 読む名前を見逃すのでエラー
            raise AssertionError(
                f"{function.__name__} が options を辿れない先に渡して"
                f"います: {ast.unparse(node)}"
            )

    return names


def test_loader_options_listed() -> None:
    """
    読み込みの種類の設定の一覧が, 読み込みが実際に読む設定の名前と
    食い違わないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 一覧の設定と, 読み込みの関数が読む名前が同じ
    listed = {item["name"]: item["options"] for item in describe_loaders()}
    for name, loader in LOADERS.items():
        read = read_option_names(loader.load, set())
        assert read == set(listed[name]), name
        assert set(loader.sniff_options) <= read, name

    # 表の読み込みは文の列を受け取る
    for name in ("csv", "json", "parquet", "excel"):
        assert {"text_column", "as_written"} <= set(listed[name])
    assert "encoding" in listed["json"]


def keyword_reader(path: Path, **options: Any) -> None:
    """
    設定を名前付きの引数で表の仕上げに渡す, 確認用の読み込みの関数

    Parameters
    ----------
    path: Path
        使わない
    **options: Any
        読み込みの設定

    Returns
    ----------
    None
    """
    # 名前付きの引数で渡す
    finish_table(pd.DataFrame(), options=options)


def unknown_reader(path: Path, **options: Any) -> None:
    """
    設定を辿れない先に渡す, 確認用の読み込みの関数

    Parameters
    ----------
    path: Path
        使わない
    **options: Any
        読み込みの設定

    Returns
    ----------
    None
    """
    # ml_eda の外の関数に広げて渡す
    keyword_reader(path, **options)


def test_option_names_follow_keywords() -> None:
    """
    設定の名前を集める関数が, 名前付きの引数で渡す先も辿り, 辿れない先
    に渡すとエラーにすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # options=options で渡す先の表の仕上げが読む名前
    assert read_option_names(keyword_reader, set()) == {
        "text_column", "time_column", "kind", "as_written"
    }

    # **options で ml_eda の外の関数に渡すとエラー
    with pytest.raises(AssertionError, match="辿れない"):
        read_option_names(unknown_reader, set())


def test_text_time_split(tmp_path: Path) -> None:
    """
    文のデータと表を, 書いた日時の列 (split.time) の時刻の順に分けることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 行の順と時刻の順が違う, 論文の題と公開日の表
    order = np.random.default_rng(0).permutation(20)
    frame = pd.DataFrame({
        "published": pd.date_range("2025-01-01", periods=20, freq="D")[order],
        "title": [f"論文 {index}" for index in range(20)],
        "label": ["関係する", "関係しない"] * 10,
    })
    path = tmp_path / "papers.csv"
    frame.to_csv(path, index=False)
    numbered = tmp_path / "numbered.csv"
    frame.assign(number=np.arange(20)).to_csv(numbered, index=False)
    recipe = {
        "target": "label", "task": "classification", "steps": [],
        "item_steps": [{"op": "vocabulary", "unit": "char", "length": 4}],
        "split": {"method": "time", "time": "published", "valid": 0.2,
                  "test": 0.2},
    }

    # 文として読んでも, 検証用とテスト用は学習用より新しい行
    data = load_data(path, text_column="title")
    assert data.kind == "text" and "time" not in data.roles
    frames = prepare(data, recipe).frames
    times = {name: pd.to_datetime(part["published"])
             for name, part in frames.items()}
    assert times["train"].max() < times["valid"].min()
    assert times["valid"].max() < times["test"].min()
    assert [len(frames[name]) for name in ("train", "valid", "test")] == [
        12, 4, 4
    ]

    # 表として読んでも同じ. 時刻の列を手順で削除しても分割には使える
    table = load_data(path, kind="table")
    dropped = {**recipe, "item_steps": [],
               "steps": [{"op": "drop_columns", "columns": ["published"]}]}
    frames = prepare(table, dropped).frames
    assert "published" not in frames["train"]
    assert len(frames["valid"]) == 4

    # 書かなければ, 日時の列が無いと分割の欄で選ぶよう案内して止まる
    plain = {**recipe, "split": {"method": "time", "valid": 0.2}}
    with pytest.raises(ValueError, match="時刻の順に分ける列を選んで"):
        prepare(data, plain)

    # 無い列, 日時として読めない文字の列, 数の列 (エポック秒として黙って
    # 読まない) は止まる
    for name, message in (("posted", "表にありません"),
                          ("title", "日時として読めません"),
                          ("number", "日時として読めません")):
        broken = {**recipe, "split": {**recipe["split"], "time": name}}
        with pytest.raises(ValueError, match=message):
            prepare(load_data(numbered, text_column="title"), broken)

    # 時刻で分けない分割では使わず, 確かめない (選び直した後の古い列)
    stale = {**recipe, "split": {"method": "stratified", "time": "posted",
                                 "valid": 0.2}}
    assert len(prepare(data, stale).frames["valid"]) == 4


def test_time_split_column_with_roles(tmp_path: Path) -> None:
    """
    時系列として読んだデータでは読み方の日時の列と同じ列だけを受け付け,
    グループと時刻を組にした分割でも書いた日時の列を使うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 公開日と更新日のある表 (時系列として読むと公開日が日時の列)
    days = pd.date_range("2025-01-01", periods=24, freq="D")
    frame = pd.DataFrame({
        "published": days,
        "updated": days[::-1],
        "author": [f"a{index // 3}" for index in range(24)],
        "title": [f"論文 {index}" for index in range(24)],
        "value": np.arange(24.0),
        "label": ["関係する", "関係しない"] * 12,
    })
    path = tmp_path / "papers.csv"
    frame.to_csv(path, index=False)
    series = load_data(path)
    assert series.roles.get("time") == "published"
    recipe = {
        "target": "label", "task": "classification",
        "steps": [{"op": "drop_columns", "columns": ["title", "author"]}],
        "split": {"method": "time", "valid": 0.25, "time": "published"},
    }

    # 読み方の日時の列と同じなら分け, 別の列なら止まる (先読みの時刻と
    # 分割の時刻が黙ってずれないように)
    valid = prepare(series, recipe).frames["valid"]
    assert pd.to_datetime(valid["published"]).min() >= days[18]
    other = {**recipe, "split": {**recipe["split"], "time": "updated"}}
    with pytest.raises(ValueError, match="読み方の日時の列「published」"):
        prepare(series, other)

    # 文として読み, 著者ごとにまとめて時刻の順に分ける. 後の分割の著者は,
    # 前の分割の著者より後に現れる
    data = load_data(path, text_column="title")
    grouped = {
        "target": "label", "task": "classification", "steps": [],
        "item_steps": [{"op": "vocabulary", "unit": "char", "length": 4}],
        "split": {"method": "group_time", "column": "author",
                  "time": "published", "valid": 0.25},
    }
    frames = prepare(data, grouped).frames
    train, valid = frames["train"], frames["valid"]
    assert not set(train["author"]) & set(valid["author"])
    assert (pd.to_datetime(train["published"]).max()
            < pd.to_datetime(valid["published"]).min())
