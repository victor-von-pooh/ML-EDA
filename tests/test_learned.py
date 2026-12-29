"""
書き出しが学習用と検証用に入った元の行の指紋を書くことのテスト
"""
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    LEARNED_FILE, LEARNED_FORMAT_VERSION, LEARNED_SPLITS, STEPS, Step,
    distinguishable, export_dataset, load_data, row_digests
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


def write_visits(path: Path) -> pd.DataFrame:
    """
    モデルが使わない列のある表を CSV に書く関数

    Parameters
    ----------
    path: Path
        書くファイル

    Returns
    ----------
    frame: pd.DataFrame
        書いた表 (a と b は行ごとに違う値. memo は使わない列にする)
    """
    rng = np.random.default_rng(0)
    count = 60
    frame = pd.DataFrame({
        "memo": [f"メモ{row}" for row in range(count)],
        "day": pd.date_range("2024-01-01", periods=count).strftime(
            "%Y-%m-%d"
        ),
        "shop": rng.choice(["東", "西"], size=count),
        "a": np.round(rng.normal(size=count), 6),
        "b": np.round(rng.normal(size=count), 6),
        "label": rng.choice(["犬", "猫"], size=count),
    })
    frame.loc[::7, "b"] = np.nan
    frame.to_csv(path, index=False)

    return frame


def stored_arrays(path: Path) -> dict[str, np.ndarray]:
    """
    書き出した指紋のファイルの, 全ての配列を読む関数

    Parameters
    ----------
    path: Path
        書き出したデータセット

    Returns
    ----------
    arrays: dict[str, np.ndarray]
        名前から配列
    """
    with np.load(path / LEARNED_FILE, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}

    return arrays


def test_used_columns_find_edited_rows(tmp_path: Path) -> None:
    """
    モデルが使わない列の値を全て変えた表でも, 使う列の指紋で, 学習に使った行と
    その分割が分かることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_visits(tmp_path / "visits.csv")
    data = load_data(tmp_path / "visits.csv")
    recipe = {**RECIPE, "steps": [
        {"op": "drop_columns", "columns": ["memo", "day"]},
        {"op": "impute", "columns": ["b"], "strategy": "mean"},
        {"op": "one_hot", "columns": ["shop"]},
    ]}
    export_dataset(data, recipe, tmp_path / "dataset")
    arrays = stored_arrays(tmp_path / "dataset")
    assert list(arrays["columns"]) == ["memo", "day", "shop", "a", "b"]
    assert list(arrays["used_columns"]) == ["shop", "a", "b"]
    assert int(arrays["format_version"]) == 1

    # 使わない列を変えると, 全ての列の指紋は 1 つも合わない
    edited = data.frame.assign(memo="直した", day="2030-01-01")
    whole = row_digests(edited, list(arrays["columns"]))
    digests = row_digests(edited, list(arrays["used_columns"]))
    result, _ = apply_recipe(data, recipe)
    splits = dict(zip(result[ROW_COLUMN], result[SPLIT_COLUMN]))
    known = {name: {bytes(value).ljust(16, b"\x00")
                    for value in arrays[f"used_{name}"]}
             for name in LEARNED_SPLITS}
    for row, split in splits.items():
        assert not any(whole[int(row)] in arrays[name]
                       for name in LEARNED_SPLITS)
        found = [name for name in LEARNED_SPLITS
                 if digests[int(row)] in known[name]]
        assert found == ([split] if split in LEARNED_SPLITS else [])


# 手順と, その手順で値がモデルの入力に届く元の列 (None は, 使う列の指紋を書か
# ない場合). memo と day は, 最後に外す
USED: dict[str, tuple[list[dict], Optional[list[str]]]] = {
    "日時の一部だけが届く列は入れない": (
        [{"op": "datetime_parts", "columns": ["day"], "drop": False}],
        ["shop", "a", "b"]
    ),
    "条件の印だけが届く列は数でも入れない": (
        [{"op": "condition", "column": "b", "compare": ">", "value": 0,
          "name": "高い"},
         {"op": "drop_columns", "columns": ["b"]}],
        ["shop", "a"]
    ),
    "行を選ぶためだけに読む列は入れない": (
        [{"op": "drop_missing", "columns": ["b"]},
         {"op": "drop_columns", "columns": ["b"]}],
        ["shop", "a"]
    ),
    "過去の値は元の列を使う": (
        [{"op": "lag", "columns": ["a"], "lags": [1], "by": ["shop"],
          "time": "day"},
         {"op": "drop_columns", "columns": ["shop", "a"]}],
        ["a", "b"]
    ),
    "目的の列の過去の値は比べる列に無い": (
        [{"op": "lag", "columns": ["label"], "lags": [1]},
         {"op": "one_hot", "columns": ["label_lag1"]}],
        ["shop", "a", "b"]
    ),
    "使う列では行を見分けられない": (
        [{"op": "drop_columns", "columns": ["a", "b"]}], None
    ),
    "前後の行の値は元の列をたどらない": (
        [{"op": "neighbor_rows", "columns": ["a"], "offsets": [-1],
          "edge": "repeat"}], None
    ),
    "前後の行の値から作った列も元の列をたどらない": (
        [{"op": "neighbor_rows", "columns": ["shop"], "offsets": [-1],
          "edge": "repeat"},
         {"op": "one_hot", "columns": ["shop_prev1"]},
         {"op": "drop_columns", "columns": ["shop"]}], None
    ),
    "前後の行の値から上書きした列も元の列をたどらない": (
        [{"op": "neighbor_rows", "columns": ["b"], "offsets": [-1],
          "edge": "repeat"},
         {"op": "condition", "column": "b_prev1", "compare": ">",
          "value": 0, "name": "shop"},
         {"op": "drop_columns", "columns": ["b", "b_prev1"]}], None
    ),
    "外した列と同じ名前の回の番号も元の列をたどらない": (
        [{"op": "drop_columns", "columns": ["shop"]},
         {"op": "neighbor_rows", "columns": ["b"], "offsets": [-1],
          "edge": "repeat", "run": "shop"},
         {"op": "drop_columns", "columns": ["b", "b_prev1"]}], None
    ),
    "自分で足した手順は元の列をたどれない": ([{"op": "mixed"}], None),
    "同じ名前で置き換えた手順もたどれない": (
        [{"op": "log"}], None
    ),
}


@pytest.mark.parametrize("case", USED)
def test_used_columns_follow_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """
    前処理の手順をたどって, 値がモデルの入力に届く元の列だけで指紋を書くことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え
    case: str
        確かめる場合の名前

    Returns
    ----------
    None
    """
    # 列を増やさずに, ほかの列の値を混ぜる手順
    step = Step("mixed", None, lambda frame, params, state: frame.assign(
        a=frame["a"] + frame["b"].fillna(0)
    ), {}, "2 つの列を足す")
    monkeypatch.setitem(STEPS, "mixed", step)
    if case.startswith("同じ名前"):
        monkeypatch.setitem(STEPS, "log", step)
    steps, used = USED[case]
    write_visits(tmp_path / "visits.csv")
    recipe = {**RECIPE, "steps": [
        *steps, {"op": "drop_columns", "columns": ["memo", "day"]}
    ]}
    export_dataset(load_data(tmp_path / "visits.csv"), recipe,
                   tmp_path / "dataset")
    arrays = stored_arrays(tmp_path / "dataset")
    written = arrays.get("used_columns")
    assert (None if written is None else list(written)) == used
    assert {name for name in arrays if name.startswith("used_")} == (
        set() if used is None
        else {"used_columns", "used_train", "used_valid"}
    )


@pytest.mark.parametrize("chosen", [["b"], "b", "auto"])
def test_remade_column_is_not_the_original(
    tmp_path: Path, chosen: Union[str, list[str]]
) -> None:
    """
    外した元の列と同じ名前の列を, 前後の行の値から作り直したときに, 元の列と
    取り違えて指紋を書かないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    chosen: Union[str, list[str]]
        値を並べる列の書き方

    Returns
    ----------
    None
    """
    frame = write_visits(tmp_path / "visits.csv")
    frame.assign(b_prev1=frame["a"] * 2).to_csv(
        tmp_path / "visits.csv", index=False
    )
    recipe = {**RECIPE, "steps": [
        {"op": "drop_columns", "columns": ["memo", "day", "a", "b_prev1"]},
        {"op": "neighbor_rows", "columns": chosen, "offsets": [-1],
         "edge": "repeat"},
        {"op": "drop_columns", "columns": ["b"]},
    ]}
    info = export_dataset(load_data(tmp_path / "visits.csv"), recipe,
                          tmp_path / "dataset")
    assert "b_prev1" in [item["name"] for item in info["features"]]
    assert "used_columns" not in stored_arrays(tmp_path / "dataset")


def test_no_used_columns(tmp_path: Path) -> None:
    """
    読み込みで作る列をモデルが使うときと, 全ての列をモデルが使うときは, 使う列の
    指紋を書かないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_visits(tmp_path / "visits.csv")
    data = load_data(tmp_path / "visits.csv", derive=[
        {"name": "多い", "column": "b", "compare": ">", "value": 0}
    ])
    recipe = {**RECIPE, "steps": [
        {"op": "drop_columns", "columns": ["memo", "day", "b"]}
    ]}
    for steps in ([], [{"op": "condition", "column": "多い", "value": 1,
                        "name": "印"},
                       {"op": "drop_columns", "columns": ["多い"]}]):
        path = tmp_path / f"derived{len(steps)}"
        export_dataset(data, {
            **recipe, "steps": [*steps, *recipe["steps"]]
        }, path)
        assert not any(name.startswith("used_")
                       for name in stored_arrays(path))

    data.frame.drop(columns=["day", "多い"]).to_csv(
        tmp_path / "plain.csv", index=False
    )
    export_dataset(load_data(tmp_path / "plain.csv"),
                   {**RECIPE, "steps": []}, tmp_path / "all")
    arrays = stored_arrays(tmp_path / "all")
    assert not any(name.startswith("used_") for name in arrays)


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
