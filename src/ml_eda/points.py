from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from ml_eda.data import Data
from ml_eda.loaders import unique_names
from ml_eda.profile import infer_type, to_json

# 散布図と 2 次元の図を描けるデータの種類
POINT_KINDS = ("table", "timeseries")

# 描く点の数の既定の上限 (多い場合は無作為に抜き出す)
POINT_LIMIT = 2000

# 主成分の軸を求める行の数の既定の上限 (多い場合は無作為に選んだ行で求める)
FIT_ROWS = 100_000

# 色分けするクラスの数の上限 (超える分は 1 つにまとめる)
COLOR_CLASSES = 8

# 数の色にする, 数の列の異なる値の数の下限 (これより多ければ濃さで表す)
NUMBER_COLOR = 10

# 欠損したクラスの値と, まとめたクラスの値
MISSING = "(欠損)"
OTHERS = "その他"

# 2 次元の図に使わない, 欠損と無限大の割合
MISSING_LIMIT = 0.3

# 軸ごとに返す重みの数
LOADINGS = 3


def table_frame(data: Data) -> pd.DataFrame:
    """
    表と時系列のデータの表を, 列の名前をそろえて返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ

    Returns
    ----------
    frame: pd.DataFrame
        列の名前を重ならない文字にした表 (profile と同じ名前)

    Raises
    ----------
    ValueError
        表と時系列でないデータの場合
    """
    # 種類の確認と, 列の名前のそろえ
    if data.kind not in POINT_KINDS:
        raise ValueError(
            f"散布図と 2 次元の図は、表と時系列のデータだけで描けます: "
            f"{data.kind}"
        )
    frame = data.frame.copy(deep=False)
    frame.columns = unique_names(list(frame.columns))

    return frame


def is_number(column: pd.Series) -> bool:
    """
    真偽値でない数の列かを返す関数

    Parameters
    ----------
    column: pd.Series
        列

    Returns
    ----------
    number: bool
        数の列 (真偽値を除く) か
    """
    number = bool(
        pd.api.types.is_numeric_dtype(column)
        and not pd.api.types.is_bool_dtype(column)
    )

    return number


def finite_values(column: pd.Series) -> np.ndarray:
    """
    数の列を, 欠損と無限大を nan にした浮動小数の配列にする関数

    Parameters
    ----------
    column: pd.Series
        数の列

    Returns
    ----------
    values: np.ndarray
        浮動小数の配列 (欠損と無限大は nan)
    """
    values = pd.to_numeric(column, errors="coerce").to_numpy(
        dtype=float, na_value=np.nan, copy=True
    )
    values[~np.isfinite(values)] = np.nan

    return values


def sample_positions(count: int, limit: int, seed: int) -> np.ndarray:
    """
    描く行の位置を, 上限まで無作為に抜き出す関数

    Parameters
    ----------
    count: int
        行の数
    limit: int
        描く点の上限
    seed: int
        抜き出す乱数のシード

    Returns
    ----------
    positions: np.ndarray
        抜き出した行の位置 (元の順)
    """
    # 上限以下は全ての行, 超える場合は戻さずに引いて元の順に並べる
    if count <= limit:
        return np.arange(count)
    rng = np.random.default_rng(seed)
    positions = np.sort(rng.choice(count, size=limit, replace=False))

    return positions


def color_scheme(values: pd.Series) -> dict:
    """
    色分けの値から, 色の種類とクラスを決める関数

    Parameters
    ----------
    values: pd.Series
        色分けに使う列の, 使う行の値

    Returns
    ----------
    scheme: dict
        column, kind (category か number), category では classes
        ({value, count} の並び), number では min と max
    """
    # 値の多い数の列は濃さ, 他はクラスの色
    name = str(values.name)
    if is_number(values) and values.nunique() > NUMBER_COLOR:
        numbers = finite_values(values)
        present = numbers[~np.isnan(numbers)]
        return {
            "column": name,
            "kind": "number",
            "min": float(present.min()) if present.size else None,
            "max": float(present.max()) if present.size else None,
        }
    counts = class_counts(values)
    kept = counts.iloc[:COLOR_CLASSES - 1] if (
        len(counts) > COLOR_CLASSES
    ) else counts
    classes = [
        {"value": str(value), "count": int(count)}
        for value, count in kept.items()
    ]
    if len(kept) < len(counts):
        classes.append(
            {"value": OTHERS, "count": int(counts.iloc[len(kept):].sum())}
        )
    scheme = {"column": name, "kind": "category", "classes": classes}

    return scheme


def class_counts(values: pd.Series) -> pd.Series:
    """
    クラスの色に使う値ごとの行の数を, 多い順に返す関数

    Parameters
    ----------
    values: pd.Series
        色分けに使う列の, 使う行の値

    Returns
    ----------
    counts: pd.Series
        値の文字 (欠損は (欠損)) ごとの行の数 (多い順. 同じ数は先に出た順)
    """
    # 元の値で数えてから文字にまとめる (全ての行を文字にすると遅いため)
    raw = values.value_counts(dropna=False, sort=False)
    labels = [
        MISSING if pd.isna(value) else str(value) for value in raw.index
    ]
    counts = raw.groupby(labels, sort=False).sum()
    counts = counts.sort_values(ascending=False, kind="stable")

    return counts


def class_values(values: pd.Series) -> pd.Series:
    """
    クラスの色に使う値を文字にする関数

    Parameters
    ----------
    values: pd.Series
        色分けに使う列の値

    Returns
    ----------
    texts: pd.Series
        値の文字 (欠損は (欠損))
    """
    texts = values.astype(object).where(values.notna(), MISSING).astype(str)

    return texts


def place_points(
    x: np.ndarray, y: np.ndarray, color: Optional[pd.Series] = None,
    limit: int = POINT_LIMIT, seed: int = 0
) -> dict:
    """
    横と縦の座標 (と色分けの値) を, 描く点の並びにする関数

    Parameters
    ----------
    x: np.ndarray
        横の座標 (有限の数)
    y: np.ndarray
        縦の座標 (有限の数)
    color: Optional[pd.Series] = None
        色分けの値 (座標と同じ長さ), None の場合は色分けしない
    limit: int = 2000
        描く点の上限
    seed: int = 0
        抜き出す乱数のシード

    Returns
    ----------
    placed: dict
        points ([横, 縦, 色] の並び), color, shown, sampled

    Raises
    ----------
    ValueError
        座標と色分けの値の長さが違う場合, limit が 1 未満の場合
    """
    # 引数の確認
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) != len(y) or (color is not None and len(color) != len(x)):
        raise ValueError("横と縦の座標と色分けの値は、同じ長さにしてください。")
    if limit < 1:
        raise ValueError(f"描く点の上限は 1 以上にしてください (今は {limit})。")

    # 描く行を先に決める
    positions = sample_positions(len(x), limit, seed)

    # 色の決め方 (全ての行で数える) と, 描く行だけの色の値
    scheme = None
    shades: list[Any] = [None] * len(positions)
    if color is not None:
        color = color.reset_index(drop=True)
        scheme = color_scheme(color)
        chosen = color.iloc[positions]
        if scheme["kind"] == "number":
            numbers = finite_values(chosen)
            shades = [None if np.isnan(v) else float(v) for v in numbers]
        else:
            names = {item["value"] for item in scheme["classes"]}
            shades = [
                text if text in names else OTHERS
                for text in class_values(chosen)
            ]

    # 描く点の並び
    placed = {
        "points": [
            [float(x[i]), float(y[i]), shade]
            for i, shade in zip(positions, shades)
        ],
        "color": scheme,
        "shown": int(len(positions)),
        "sampled": bool(len(positions) < len(x)),
    }

    return placed


def describe_scatter(
    data: Data, x: str, y: str, color: Optional[str] = None,
    limit: int = POINT_LIMIT, seed: int = 0
) -> dict:
    """
    2 つの数の列の散布図に描く点を返す関数

    Parameters
    ----------
    data: Data
        読み込んだ表か時系列のデータ
    x: str
        横軸の数の列
    y: str
        縦軸の数の列
    color: Optional[str] = None
        色分けに使う列, None の場合は色分けしない
    limit: int = 2000
        描く点の上限
    seed: int = 0
        抜き出す乱数のシード

    Returns
    ----------
    result: dict
        JSON にできる散布図の点 (x, y, points, color, rows, used, missing,
        shown, sampled)

    Raises
    ----------
    ValueError
        表と時系列でないデータの場合, 列が無いか軸の列が数でない場合
    """
    # 列の確認
    frame = table_frame(data)
    for name in (x, y, color):
        if name is not None and name not in frame.columns:
            raise ValueError(f"列 {name} がありません。")
    for name in (x, y):
        if not is_number(frame[name]):
            raise ValueError(f"列 {name} は数の列ではないので、軸に選べません。")

    # 両方の値がある行だけを使う
    xs = finite_values(frame[x])
    ys = finite_values(frame[y])
    keep = ~(np.isnan(xs) | np.isnan(ys))
    colors = frame[color][keep] if color is not None else None
    placed = place_points(xs[keep], ys[keep], colors, limit, seed)
    result = {
        "x": x,
        "y": y,
        "rows": int(len(frame)),
        "used": int(keep.sum()),
        "missing": int((~keep).sum()),
        **placed,
    }
    result = to_json(result)

    return result


def reduce_2d(
    vectors: np.ndarray, fit_rows: int = FIT_ROWS, seed: int = 0
) -> dict:
    """
    1 行が 1 件の数の行列を, 主成分分析で 2 次元にする関数

    Parameters
    ----------
    vectors: np.ndarray
        1 行が 1 件の数の行列 (列が 2 つ以上. 欠損と無限大は無いこと)
    fit_rows: int = 100000
        軸を求める行の上限 (超える場合は無作為に選んだ行で求める)
    seed: int = 0
        軸を求める行を選ぶ乱数のシード

    Returns
    ----------
    reduced: dict
        coords (行ごとの 2 次元の座標), explained (2 つの軸が説明する
        分散の割合), components (2 つの軸の重み. 行が軸)

    Raises
    ----------
    ValueError
        行列が 2 次元でないか, 列が 2 つ未満か, 行が 2 行未満の場合,
        欠損か無限大がある場合
    """
    # 行列の確認
    matrix = np.asarray(vectors, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] < 2 or matrix.shape[0] < 2:
        raise ValueError(
            "2 次元に縮めるには、2 行以上と 2 列以上の数が要ります。"
        )
    if not np.isfinite(matrix).all():
        raise ValueError("2 次元に縮める数に、欠損か無限大があります。")

    # 平均を引き, 特異値分解で軸を求める (多い行は選んだ行で求める)
    fit = matrix[sample_positions(len(matrix), fit_rows, seed)]
    center = fit.mean(axis=0)
    _, singular, axes = np.linalg.svd(fit - center, full_matrices=False)
    variance = singular ** 2
    total = float(variance.sum())
    explained = [
        float(variance[i] / total) if total > 0 and i < len(variance)
        else 0.0
        for i in range(2)
    ]
    components = axes[:2]

    # 軸の向きを, 重みの絶対値が最も大きい列が正になる向きにそろえる
    for i, axis in enumerate(components):
        if axis[np.argmax(np.abs(axis))] < 0:
            components[i] = -axis
    coords = (matrix - center) @ components.T
    reduced = {
        "coords": coords,
        "explained": explained,
        "components": components,
    }

    return reduced


def projection_columns(
    frame: pd.DataFrame, roles: dict, target: Optional[str],
    columns: Optional[Sequence[str]]
) -> tuple[list[str], list[dict], np.ndarray]:
    """
    2 次元に縮める列と, 使わない列を決める関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    roles: dict
        列の役割
    target: Optional[str]
        目的変数 (縮める列から除く)
    columns: Optional[Sequence[str]]
        縮める列, None の場合は型が numeric の列

    Returns
    ----------
    chosen: tuple[list[str], list[dict], np.ndarray]
        使う列, 使わない列の {column, reason} の並び, 使う列の値の行列
        (欠損と無限大は nan)

    Raises
    ----------
    ValueError
        渡した列が無いか数でない場合, 使える列が 2 つ未満の場合
    """
    # 候補の列 (渡した列か, 型が numeric の列)
    if columns is None:
        names = [
            name for name in frame.columns
            if name != target and infer_type(frame[name], roles) == "numeric"
        ]
    else:
        names = list(dict.fromkeys(str(name) for name in columns))
        for name in names:
            if name not in frame.columns:
                raise ValueError(f"列 {name} がありません。")
            if not is_number(frame[name]):
                raise ValueError(
                    f"列 {name} は数の列ではないので、2 次元に縮められません。"
                )

    # 列ごとの値は 1 回だけ求める. 欠損の多い列を外し, 残りの列で欠けた
    # 行を除いてから値が 1 つの列を外す
    values = {name: finite_values(frame[name]) for name in names}
    dropped = [
        {"column": name, "reason": "missing"} for name in names
        if len(values[name])
        and np.isnan(values[name]).mean() >= MISSING_LIMIT
    ]
    kept = [
        name for name in names
        if name not in {item["column"] for item in dropped}
    ]
    block = np.column_stack([values[name] for name in kept]) if kept else (
        np.empty((len(frame), 0))
    )
    rows = block[~np.isnan(block).any(axis=1)]
    flat = [
        i for i in range(len(kept)) if len(rows) and np.ptp(rows[:, i]) == 0
    ]
    dropped += [{"column": kept[i], "reason": "constant"} for i in flat]
    kept = [name for i, name in enumerate(kept) if i not in flat]
    block = np.delete(block, flat, axis=1)
    if len(kept) < 2:
        raise ValueError(
            "2 次元に縮めるには、使える数の列が 2 つ以上要ります"
            f" (使える列: {len(kept)} 個)。"
        )

    return kept, dropped, block


def standardized(block: np.ndarray) -> np.ndarray:
    """
    列ごとに平均を引き, 母標準偏差で割る関数

    Parameters
    ----------
    block: np.ndarray
        1 行が 1 件の数の行列 (欠損は無いこと)

    Returns
    ----------
    scaled: np.ndarray
        標準化した行列 (散らばりの無い列は 0)
    """
    spread = block.std(axis=0)
    spread[spread == 0] = 1.0
    scaled = (block - block.mean(axis=0)) / spread

    return scaled


def projection_notes(
    rows: int, missing: int, dropped: list[dict], sampled: bool, shown: int
) -> list[str]:
    """
    2 次元の図に添える文を作る関数

    Parameters
    ----------
    rows: int
        全ての行の数
    missing: int
        欠けた値で除いた行の数
    dropped: list[dict]
        使わなかった列
    sampled: bool
        抜き出したか
    shown: int
        描く点の数

    Returns
    ----------
    notes: list[str]
        画面に出す文
    """
    notes = []
    if missing:
        notes.append(
            f"使う列に欠けた値のある {missing:,} 行を除きました。"
        )
    reasons = {"missing": "欠損が 3 割以上", "constant": "値が 1 つだけ"}
    for code, reason in reasons.items():
        names = [item["column"] for item in dropped if item["reason"] == code]
        if names:
            notes.append(
                f"{reason}の列は使っていません: {'、'.join(names)}。"
            )
    if sampled:
        notes.append(
            f"全 {rows - missing:,} 行のうち {shown:,} 行を抜き出して"
            "描いています。"
        )

    return notes


def describe_projection(
    data: Data, target: Optional[str] = None,
    columns: Optional[Sequence[str]] = None, limit: int = POINT_LIMIT,
    seed: int = 0
) -> dict:
    """
    表の 1 行を, 数の列の主成分分析で 2 次元の点にして返す関数

    Parameters
    ----------
    data: Data
        読み込んだ表か時系列のデータ
    target: Optional[str] = None
        色分けに使う目的変数, None の場合は data.roles の target (無ければ
        色分けしない)
    columns: Optional[Sequence[str]] = None
        縮める数の列, None の場合は目的変数を除く型が numeric の列
    limit: int = 2000
        描く点の上限
    seed: int = 0
        抜き出す乱数のシード

    Returns
    ----------
    result: dict
        JSON にできる 2 次元の図の点 (columns, dropped, axes, points,
        color, rows, used, missing, shown, sampled, notes)

    Raises
    ----------
    ValueError
        表と時系列でないデータの場合, 目的変数か列が無い場合,
        使える数の列が 2 つ未満か, 使える行が 3 行未満の場合
    """
    # 表と目的変数の確認
    frame = table_frame(data)
    target = target or data.roles.get("target")
    if target is not None and target not in frame.columns:
        raise ValueError(f"目的変数 {target} がありません。")

    # 1 件を数の並びにする (欠けた値のある行は除き, 列ごとに標準化)
    used, dropped, block = projection_columns(
        frame, data.roles, target, columns
    )
    keep = ~np.isnan(block).any(axis=1)
    if keep.sum() < 3:
        raise ValueError(
            "欠けた値の無い行が 3 行未満なので、2 次元に縮められません。"
        )
    vectors = standardized(block[keep])

    # 2 次元の点にして, 描く形にする
    reduced = reduce_2d(vectors, seed=seed)
    coords = reduced["coords"]
    colors = frame[target][keep] if target is not None else None
    placed = place_points(coords[:, 0], coords[:, 1], colors, limit, seed)
    axes = []
    for share, weights in zip(reduced["explained"], reduced["components"]):
        order = np.argsort(-np.abs(weights), kind="stable")[:LOADINGS]
        axes.append({
            "explained": share,
            "loadings": [
                {"column": used[i], "weight": float(weights[i])}
                for i in order
            ],
        })
    missing = int((~keep).sum())
    result = {
        "columns": used,
        "dropped": dropped,
        "axes": axes,
        "rows": int(len(frame)),
        "used": int(keep.sum()),
        "missing": missing,
        **placed,
        "notes": projection_notes(
            len(frame), missing, dropped, placed["sampled"], placed["shown"]
        ),
    }
    result = to_json(result)

    return result


def numeric_names(result: dict, target: Optional[str]) -> list[str]:
    """
    分析の結果から, 型が numeric の列の名前を返す関数

    Parameters
    ----------
    result: dict
        profile の結果
    target: Optional[str]
        除く目的変数

    Returns
    ----------
    names: list[str]
        型が numeric の列の名前 (目的変数を除く)
    """
    names = [
        name for name, info in result.get("columns", {}).items()
        if info.get("type") == "numeric" and name != target
    ]

    return names


def correlated_pairs(result: dict, names: list[str]) -> list[tuple[str, str]]:
    """
    数の列の組を, Spearman の相関の絶対値の大きい順に並べる関数

    Parameters
    ----------
    result: dict
        profile の結果
    names: list[str]
        組にしてよい列

    Returns
    ----------
    pairs: list[tuple[str, str]]
        列の組 (相関の求められた組だけ. 強い順)
    """
    # 相関の行列の上三角から, 求められた値だけを拾う
    correlations = result.get("correlations") or {}
    columns = correlations.get("columns") or []
    matrix = correlations.get("spearman") or []
    scored = []
    for i, left in enumerate(columns):
        for j in range(i + 1, len(columns)):
            right = columns[j]
            value = matrix[i][j] if i < len(matrix) else None
            if left in names and right in names and value is not None and (
                np.isfinite(value)
            ):
                scored.append((-abs(float(value)), left, right))
    scored.sort(key=lambda item: item[0])
    pairs = [(left, right) for _, left, right in scored]

    return pairs


def suggest_pair(result: dict) -> dict:
    """
    分析の結果から, 最初に開く散布図の列の組を選ぶ関数

    Parameters
    ----------
    result: dict
        profile の結果

    Returns
    ----------
    pair: dict
        x, y, color (列の名前か None), reason (選んだ理由の文)
    """
    # 目的変数と, 目的変数と関係の強い順の数の列
    target = result.get("target") or None
    column = target["column"] if target else None
    names = numeric_names(result, column)
    ranked = [
        item["column"] for item in (target or {}).get("associations", [])
        if item["column"] in names
    ]

    # 回帰は目的変数を縦軸に, 最も関係の強い列を横軸に (関係を求められた
    # 列が無ければ, 下の相関の最も強い組で補う)
    regression = bool(target and target.get("task") == "regression")
    if regression and ranked:
        return {
            "x": ranked[0], "y": column, "color": None,
            "reason": (
                f"目的変数 {column} と最も関係の強い数の列 {ranked[0]} を"
                "横軸に、目的変数を縦軸にしました。"
            ),
        }

    # 分類は関係の強い 2 つの列を目的変数で色分け (足りなければ相関で補う)
    classification = bool(target) and not regression
    if classification:
        if len(ranked) >= 2:
            return {
                "x": ranked[0], "y": ranked[1], "color": column,
                "reason": (
                    f"目的変数 {column} と関係の強い 2 つの数の列を軸にし、"
                    "目的変数で色分けしました。"
                ),
            }
        partner = next(
            (right if left == ranked[0] else left
             for left, right in correlated_pairs(result, names)
             if ranked and ranked[0] in (left, right)),
            None
        )
        if ranked and partner is not None:
            return {
                "x": ranked[0], "y": partner, "color": column,
                "reason": (
                    f"目的変数 {column} と最も関係の強い数の列 {ranked[0]} と、"
                    "その列と相関の最も強い列を軸にし、目的変数で色分け"
                    "しました。"
                ),
            }

    # 目的変数が無いか足りない場合は, 相関の最も強い組 (分類だけ色分け)
    pairs = correlated_pairs(result, names)
    if not pairs:
        return no_pair(
            "相関から散布図の組を選べませんでした。数の列が 2 つ未満か、"
            "相関を求められる組がありません。"
        )
    left, right = pairs[0]
    reason = "相関の最も強い 2 つの数の列を軸にしました。"
    if regression:
        reason = (
            f"目的変数 {column} と関係を求められる数の列が無いので、" + reason
        )
    pair = {
        "x": left, "y": right, "color": column if classification else None,
        "reason": reason + ("目的変数で色分けしました。" if classification else ""),
    }

    return pair


def no_pair(reason: str) -> dict:
    """
    組を選べなかったときの戻り値を作る関数

    Parameters
    ----------
    reason: str
        選べなかった理由

    Returns
    ----------
    pair: dict
        x, y, color が None の組と理由
    """
    pair = {"x": None, "y": None, "color": None, "reason": reason}

    return pair
