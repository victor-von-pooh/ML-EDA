"""
書き出しが学習用と検証用に入った元の行の指紋を書くことのテスト
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ml_eda import (
    LEARNED_FILE, LEARNED_FORMAT_VERSION, LEARNED_SPLITS, distinguishable,
    export_dataset, load_data, row_digests
)
from ml_eda.fingerprint import cell_text, column_texts
from ml_eda.pipeline import ROW_COLUMN, SPLIT_COLUMN, apply_recipe

# 落とす ID の列, 数の列, 種類の列と, 分類の正解の列の表を分ける手順
RECIPE = {
    "format_version": 1,
    "target": "label",
    "task": "classification",
    "steps": [
        {"op": "drop_columns", "columns": ["id"]},
        {"op": "standardize", "columns": "auto"},
    ],
    "split": {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0},
}


def write_table(path: Path) -> Path:
    """
    同じ値の行を含む分類の表を CSV に書く関数

    Parameters
    ----------
    path: Path
        書くファイル

    Returns
    ----------
    path: Path
        書いたファイル (a と color と label が全て同じで, id だけが違う
        行がある)
    """
    rng = np.random.default_rng(0)
    count = 50
    frame = pd.DataFrame({
        "id": np.arange(count),
        "a": np.round(rng.normal(size=count), 1),
        "color": rng.choice(["赤", "青"], size=count),
        "label": rng.choice(["犬", "猫"], size=count),
    })
    # 前処理の後には区別できない行 (id は前処理で落とす)
    frame.loc[1, ["a", "color", "label"]] = frame.loc[0, ["a", "color",
                                                        "label"]]
    frame.to_csv(path, index=False)

    return path


def test_export_writes_row_digests(tmp_path: Path) -> None:
    """
    表の書き出しが, 学習用と検証用に入った元の行の指紋と比べる列を書き,
    同じ作り方の指紋で元の行の分割が分かることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = write_table(tmp_path / "table.csv")
    data = load_data(source)
    export_dataset(data, RECIPE, tmp_path / "dataset")
    path = tmp_path / "dataset" / LEARNED_FILE
    with np.load(path, allow_pickle=False) as stored:
        assert list(stored["columns"]) == ["id", "a", "color"]
        assert int(stored["format_version"]) == LEARNED_FORMAT_VERSION
        rows, unique = int(stored["rows"]), int(stored["unique"])
        # 固定長のバイト列は末尾の 0 のバイトを落とすので, 16 バイトに戻す
        learned = {name: {bytes(v).ljust(16, b"\x00") for v in stored[name]}
                   for name in LEARNED_SPLITS}

    # 元の行ごとの分割と, 指紋から分かる分割が合う (テスト用は入らない)
    result, _ = apply_recipe(data, RECIPE)
    digests = row_digests(data.frame, ["id", "a", "color"])
    for row, split in zip(result[ROW_COLUMN], result[SPLIT_COLUMN]):
        found = next((name for name in LEARNED_SPLITS
                      if digests[int(row)] in learned[name]), "")
        assert found == (split if split in LEARNED_SPLITS else "")

    # id だけが違う行は別の指紋 (前処理の後の行で比べると同じになる). ID
    # の列があるので, 指紋で行を見分けられる表になる
    assert digests[0] != digests[1]
    picked = result[SPLIT_COLUMN].isin(LEARNED_SPLITS)
    assert rows == int(picked.sum()) and unique == rows
    assert distinguishable(rows, unique)


def test_few_values_not_distinguishable(tmp_path: Path) -> None:
    """
    ID の列が無く値の種類が少ない表では, 学習用と検証用の中で指紋が重なる
    ので, 指紋で行を見分けられない表になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 性別, 等級, 年齢の 3 列 1000 行
    rng = np.random.default_rng(0)
    count = 1000
    pd.DataFrame({
        "sex": rng.choice(["男", "女"], size=count),
        "grade": rng.choice([1, 2, 3], size=count),
        "age": rng.integers(1, 80, size=count),
        "label": rng.choice(["犬", "猫"], size=count),
    }).to_csv(tmp_path / "few.csv", index=False)
    recipe = {**RECIPE, "steps": []}
    export_dataset(load_data(tmp_path / "few.csv"), recipe,
                   tmp_path / "dataset")
    with np.load(tmp_path / "dataset" / LEARNED_FILE,
                 allow_pickle=False) as stored:
        rows, unique = int(stored["rows"]), int(stored["unique"])
    assert unique < rows * 0.9
    assert not distinguishable(rows, unique)

    # 線の前後と, 行の無い表
    assert distinguishable(1000, 990)
    assert not distinguishable(1000, 989)
    assert not distinguishable(0, 0)


def test_lead_range_skips_original_target(tmp_path: Path) -> None:
    """
    時系列の lead の range で目的変数が置き換わっても, 元の目的変数を比べる
    列に入れないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "rain": np.arange(40, dtype=float),
        "temp": np.linspace(0, 10, 40),
    }).to_csv(tmp_path / "weather.csv", index=False)
    recipe = {
        "target": "rain", "task": "forecasting",
        "steps": [{"op": "lead", "horizon": 2, "mode": "range",
                   "time": "date"}],
        "split": {"method": "time", "valid": 0.2},
    }
    export_dataset(load_data(tmp_path / "weather.csv"), recipe,
                   tmp_path / "dataset")
    with np.load(tmp_path / "dataset" / LEARNED_FILE,
                 allow_pickle=False) as stored:
        assert list(stored["columns"]) == ["date", "temp"]


def test_cell_text() -> None:
    """
    指紋に使う値の文字が, 欠損と型の違いをそろえることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert cell_text(3) == cell_text(3.0) == cell_text(np.int64(3)) == "3"
    assert cell_text(1.5) == "1.5"
    # 大きな整数の ID を丸めない
    assert cell_text(9007199254740992) != cell_text(9007199254740993)
    assert cell_text(np.int64(1234567890123456789)) == "1234567890123456789"
    assert cell_text(None) == cell_text(float("nan")) == cell_text(pd.NA)
    assert cell_text(pd.NaT) == cell_text(None)
    assert cell_text(True) == "True" and cell_text(1) == "1"
    assert cell_text(pd.Timestamp("2026-01-02")) == "2026-01-02T00:00:00"
    assert cell_text("赤") == "赤"


def test_column_texts_match_cell_text() -> None:
    """
    小数と整数の列をまとめて直した文字が, 1 つずつ直した文字と同じことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({
        "f": [1.0, 1.5, np.nan, float("inf"), 2.0 ** 60],
        "i": [1, 2, 3, 9007199254740993, 5],
        "b": [True, False, True, True, False],
        "s": ["a", None, "c", "d", "e"],
    })
    for name in frame.columns:
        assert column_texts(frame[name]) == [
            cell_text(value) for value in frame[name].tolist()
        ]
