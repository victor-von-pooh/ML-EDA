import json

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    Data, describe_projection, describe_scatter, place_points, profile,
    reduce_2d, suggest_pair
)
from ml_eda.points import MISSING, OTHERS


def churn(rows: int = 300, seed: int = 0) -> Data:
    """
    解約の表に似た合成のデータを作る関数

    Parameters
    ----------
    rows: int = 300
        行の数
    seed: int = 0
        乱数のシード

    Returns
    ----------
    data: Data
        tenure, charges, calls, noise, plan, churn の列の表 (目的変数は
        churn. tenure と calls が解約と強く関わる. charges の 1 つが欠け)
    """
    # 解約した人は契約の月数が短く, 問い合わせが多い
    rng = np.random.default_rng(seed)
    churned = rng.random(rows) < 0.3
    frame = pd.DataFrame({
        "tenure": np.where(churned, 5, 40) + rng.normal(0, 3, rows),
        "charges": rng.normal(70, 20, rows),
        "calls": np.where(churned, 6, 1) + rng.normal(0, 0.5, rows),
        "noise": rng.normal(0, 1, rows),
        "plan": rng.choice(["basic", "pro"], rows),
        "churn": np.where(churned, "yes", "no"),
    })
    frame.loc[0, "charges"] = np.nan
    data = Data(kind="table", frame=frame, source={})
    data.roles["target"] = "churn"

    return data


def test_scatter_uses_rows_with_both_values() -> None:
    """
    散布図が両方の値のある行だけを使い, 色をクラスで分けるかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    result = describe_scatter(churn(), "tenure", "charges", color="churn")

    assert result["rows"] == 300
    assert result["used"] == 299
    assert result["missing"] == 1
    assert result["shown"] == 299
    assert result["sampled"] is False
    assert result["color"]["kind"] == "category"
    assert {c["value"] for c in result["color"]["classes"]} == {"yes", "no"}
    assert {point[2] for point in result["points"]} == {"yes", "no"}
    json.dumps(result)


def test_scatter_samples_many_rows() -> None:
    """
    行が上限より多い場合に, 上限まで抜き出すかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    data = churn(rows=5000)
    result = describe_scatter(data, "tenure", "calls", limit=2000)
    again = describe_scatter(data, "tenure", "calls", limit=2000)

    assert result["shown"] == 2000
    assert result["sampled"] is True
    assert result["used"] == 5000
    assert result["points"] == again["points"]


def test_scatter_rejects_bad_columns() -> None:
    """
    無い列と数でない列を軸に選ぶとエラーになるかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match="ありません"):
        describe_scatter(churn(), "tenure", "missing")
    with pytest.raises(ValueError, match="数の列ではない"):
        describe_scatter(churn(), "plan", "tenure")
    images = Data(kind="image", frame=pd.DataFrame({"a": [1]}), source={})
    with pytest.raises(ValueError, match="表と時系列"):
        describe_scatter(images, "a", "a")


def test_colors_of_many_classes_and_numbers() -> None:
    """
    値の多いクラスをまとめ, 値の多い数の列を濃さにするかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 12 クラス (1 つは欠損) と, 値の多い数の色
    labels = pd.Series([f"c{i % 12}" for i in range(120)], dtype=object)
    labels[0] = None
    placed = place_points(np.arange(120.0), np.arange(120.0), labels)
    classes = [item["value"] for item in placed["color"]["classes"]]
    numbers = place_points(
        np.arange(50.0), np.arange(50.0), pd.Series(np.arange(50.0))
    )

    assert len(classes) == 8
    assert classes[-1] == OTHERS
    assert sum(c["count"] for c in placed["color"]["classes"]) == 120
    assert {point[2] for point in placed["points"]} <= set(classes)
    assert numbers["color"]["kind"] == "number"
    assert numbers["color"]["min"] == 0.0
    assert numbers["color"]["max"] == 49.0


def test_reduce_2d_finds_the_main_direction() -> None:
    """
    主成分分析が, 散らばりの大きい向きを最初の軸にするかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 つ目と 2 つ目の列が同じ向きに大きく動き, 3 つ目はわずかに動く
    rng = np.random.default_rng(0)
    base = rng.normal(0, 10, 500)
    vectors = np.column_stack([
        base, base + rng.normal(0, 1, 500), rng.normal(0, 1, 500)
    ])
    reduced = reduce_2d(vectors)
    first = reduced["components"][0]

    assert reduced["coords"].shape == (500, 2)
    assert reduced["explained"][0] > 0.9
    assert sum(reduced["explained"]) <= 1.0 + 1e-9
    assert abs(first[0]) > 0.6 and abs(first[1]) > 0.6
    assert first[np.argmax(np.abs(first))] > 0
    with pytest.raises(ValueError, match="2 列以上"):
        reduce_2d(vectors[:, :1])
    with pytest.raises(ValueError, match="欠損か無限大"):
        reduce_2d(np.array([[1.0, np.nan], [2.0, 3.0]]))


def test_reduce_2d_fits_on_chosen_rows() -> None:
    """
    行が上限より多い場合も, 全ての行を軸に写すかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    vectors = np.random.default_rng(0).normal(size=(300, 4))
    reduced = reduce_2d(vectors, fit_rows=50)

    assert reduced["coords"].shape == (300, 2)


def test_projection_separates_classes() -> None:
    """
    2 次元の図が目的変数を除いて縮め, クラスで色分けするかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    result = describe_projection(churn())

    assert result["columns"] == ["tenure", "charges", "calls", "noise"]
    assert result["missing"] == 1
    assert result["used"] == 299
    assert result["color"]["column"] == "churn"
    assert len(result["axes"]) == 2
    assert 0 < result["axes"][0]["explained"] <= 1
    assert len(result["axes"][0]["loadings"]) == 3
    assert any("1 行を除きました" in note for note in result["notes"])
    # 解約した人と続けた人が第 1 主成分で分かれる
    by_class: dict = {"yes": [], "no": []}
    for x, _, label in result["points"]:
        by_class[label].append(x)
    gap = abs(np.mean(by_class["yes"]) - np.mean(by_class["no"]))
    assert gap > 1.5
    json.dumps(result)


def test_projection_drops_sparse_and_flat_columns() -> None:
    """
    欠損の多い列と値が 1 つの列を使わず, 理由を返すかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # sparse は半分が欠け, flat は欠けた行を除くと値が 1 つ
    data = churn()
    data.frame["sparse"] = np.where(
        np.arange(300) % 2 == 0, np.nan, np.arange(300) * 0.1
    )
    data.frame["flat"] = 3.0
    data.frame.loc[0, "flat"] = 9.0
    data.frame.loc[0, "tenure"] = np.nan
    result = describe_projection(data, columns=[
        "tenure", "calls", "sparse", "flat"
    ])

    assert result["columns"] == ["tenure", "calls"]
    assert {"column": "sparse", "reason": "missing"} in result["dropped"]
    assert {"column": "flat", "reason": "constant"} in result["dropped"]
    assert any("欠損が 3 割以上" in note for note in result["notes"])


def test_projection_needs_two_columns() -> None:
    """
    使える数の列が 2 つ未満ならエラーになるかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({"a": np.arange(30.0), "b": ["x", "y"] * 15})
    data = Data(kind="table", frame=frame, source={})

    with pytest.raises(ValueError, match="2 つ以上"):
        describe_projection(data)
    with pytest.raises(ValueError, match="数の列ではない"):
        describe_projection(data, columns=["a", "b"])


def test_suggest_pair_for_classification() -> None:
    """
    分類の目的変数では, 関係の強い 2 つの数の列を選び目的変数で色分け
    するかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    pair = suggest_pair(profile(churn()))

    assert {pair["x"], pair["y"]} == {"tenure", "calls"}
    assert pair["color"] == "churn"
    assert pair["reason"].endswith("。")


def test_suggest_pair_for_regression() -> None:
    """
    回帰の目的変数では, 最も関係の強い列を横軸に, 目的変数を縦軸にする
    かを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "size": rng.normal(50, 10, 200), "noise": rng.normal(0, 1, 200)
    })
    frame["price"] = frame["size"] * 3 + rng.normal(0, 1, 200)
    pair = suggest_pair(profile(
        Data(kind="table", frame=frame, source={}), target="price"
    ))

    assert pair == {
        "x": "size", "y": "price", "color": None, "reason": pair["reason"]
    }


def test_suggest_pair_without_target() -> None:
    """
    目的変数が無い場合は相関の最も強い組を選び, 数の列が足りなければ
    理由を返すかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 100)
    frame = pd.DataFrame({
        "a": rng.normal(0, 1, 100), "b": base, "c": base * 2 + 0.01 * (
            rng.normal(0, 1, 100)
        )
    })
    pair = suggest_pair(profile(Data(kind="table", frame=frame, source={})))
    few = pd.DataFrame({"a": rng.normal(0, 1, 100), "t": ["x", "y"] * 50})
    none = suggest_pair(profile(Data(kind="table", frame=few, source={})))

    assert {pair["x"], pair["y"]} == {"b", "c"}
    assert pair["color"] is None
    assert none["x"] is None and none["y"] is None
    assert "2 つ未満" in none["reason"]


def test_suggest_pair_for_regression_without_relations() -> None:
    """
    回帰の目的変数と関係を求められる列が無い場合は, 相関の最も強い組で
    補い, 色分けしないかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 目的変数の値が 2 つしか無く, どの列とも関係を求められない
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 100)
    frame = pd.DataFrame({
        "a": rng.normal(0, 1, 100), "b": base, "c": base * 2 + 0.01 * (
            rng.normal(0, 1, 100)
        ),
        "price": [1.5, 2.5] + [np.nan] * 98,
    })
    result = profile(Data(kind="table", frame=frame, source={}), "price")
    pair = suggest_pair(result)

    assert result["target"]["task"] == "regression"
    assert result["target"]["associations"] == []
    assert {pair["x"], pair["y"]} == {"b", "c"}
    assert pair["color"] is None
    assert "関係を求められる数の列が無い" in pair["reason"]


def test_place_points_counts_all_rows_and_colors_shown_rows() -> None:
    """
    クラスの行の数を全ての行で数え, 描く点にだけ色の値を付けるかを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 と "1" は同じ文字のクラスにまとめる
    labels = pd.Series(["a"] * 3000 + ["b"] * 1000 + [1, "1", None])
    count = len(labels)
    placed = place_points(
        np.arange(float(count)), np.zeros(count), labels, limit=500
    )
    classes = {
        item["value"]: item["count"] for item in placed["color"]["classes"]
    }

    assert classes == {"a": 3000, "b": 1000, "1": 2, MISSING: 1}
    assert placed["shown"] == 500
    assert len(placed["points"]) == 500
    assert {point[2] for point in placed["points"]} <= set(classes)
    # 点の色の値は, 抜き出した行の元の値と合う
    for x, _, shade in placed["points"]:
        assert shade == (MISSING if labels[int(x)] is None else str(
            labels[int(x)]
        ))
