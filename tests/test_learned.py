"""
書き出しが学習用と検証用に入った元の行の指紋を書くことのテスト
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ml_eda import (
    LEARNED_FILE, LEARNED_SPLITS, export_dataset, load_data, row_digests
)
from ml_eda.fingerprint import cell_text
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

    # id だけが違う行は別の指紋 (前処理の後の行で比べると同じになる)
    assert digests[0] != digests[1]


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
    assert cell_text(3) == cell_text(3.0) == cell_text(np.int64(3))
    assert cell_text(None) == cell_text(float("nan")) == cell_text(pd.NA)
    assert cell_text(pd.NaT) == cell_text(None)
    assert cell_text(True) == "True" and cell_text(1) == "1.0"
    assert cell_text(pd.Timestamp("2026-01-02")) == "2026-01-02T00:00:00"
    assert cell_text("赤") == "赤"
