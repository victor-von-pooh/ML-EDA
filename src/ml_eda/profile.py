import math
import numbers
import re
import unicodedata
from typing import Any, Optional

import numpy as np
import pandas as pd

from ml_eda.data import Data
from ml_eda.loaders import unique_names
from ml_eda.names import quoted_step
from ml_eda.recipe import as_text

# 分析に使う行の上限 (超える場合は無作為に選んだ見本を使う)
SAMPLE_ROWS = 100_000

# ロボットの実演で, 明るさを見るために読む画像の数
DEMO_SAMPLE = 32

# ヒストグラムの区間の数と, カテゴリの頻度を返す数
BINS = 20
TOP_VALUES = 20

# 相関を計算する列の数の上限
MAX_CORRELATION_COLUMNS = 40

# 時系列のグラフに返す点の数の上限
SERIES_POINTS = 500

# 整数の列をカテゴリとみなす異なる値の数の上限
CATEGORY_LIMIT = 10

# 番号の列によくある名前 (全角の英字は半角に直してから比べる)
ID_NAME = re.compile(r"(^|_)id$|Id$|ID$|番号$|コード$|(^|[^A-Za-z])No\.?$")

# 文とみなす平均の文字数
TEXT_LENGTH = 40

# 異常の検知を分析できるデータの種類
ANOMALY_KINDS = ("table", "timeseries")

# 検証用とテスト用の両方に配るのに要る異常の行の数
MIN_ANOMALIES = 2

# 正解の列の収まらない値の例を返す数
INVALID_EXAMPLES = 5

# 1 つのセルに値の並びを持つ型 (parquet の並びの列は np.ndarray で読まれる)
NESTED_TYPES = (list, dict, np.ndarray)


def profile(
    data: Data, target: Optional[str] = None, seed: int = 0,
    task: Optional[str] = None
) -> dict:
    """
    データを分析し, 概要, 列ごとの結果, 列の間の関係, 気付きを返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    target: Optional[str] = None
        目的の列, None の場合は data.roles の target (無ければ目的無し)
    seed: int = 0
        見本を選ぶ乱数のシード
    task: Optional[str] = None
        anomaly の場合は目的の列を異常の正解として数える (None は数えない)

    Returns
    ----------
    result: dict
        JSON にできる分析の結果. 鍵は次の通り
        - overview: 行数, 列数, 重複した行などの概要
        - columns: 列ごとの型と統計量
        - splits: 学習用とテスト用などの分け方を書いた列の並び
          (written_splits)
        - correlations: 数値の列どうしの相関
        - associations: カテゴリの列どうしの関連
        - target: 目的変数の分布と, 各列との関連の強さの順位 (目的変数が
          無ければ None)
        - timeseries: 時刻の間隔, 欠損, 周期の候補 (時系列でなければ
          None)
        - anomaly: 正解ラベルのある行の数と, 異常な行の数と割合 (task が
          anomaly でなければ None)
        - items: 画像, 文, 点群, 撮影, 音声の中身の分析 (中身を持つ
          データだけ)
        - demonstrations: 実演の数, 行動の並び, レシピの下書きなど
          (ロボットの実演だけ)
        - graphs: グラフの数, 頂点と辺の数, 重複した辺の数など (グラフだけ)
        - findings: 気付きの並び. 1 つの気付きは severity (warning か
          info), code, message, columns (関係する列) の辞書

    Raises
    ----------
    ValueError
        task が None と anomaly のどちらでもない場合,
        異常の検知を表と時系列でないデータに求めた場合
        (目的の列が無い場合はエラーにせず, 正解の無い表として返す)
    """
    # 求めたタスクの確認
    if task not in (None, "anomaly"):
        raise ValueError(f"分析で数えるタスクは anomaly だけです: {task}")
    if task == "anomaly" and data.kind not in ANOMALY_KINDS:
        raise ValueError(
            f"異常の検知 (task: anomaly) は表と時系列だけです: {data.kind}"
        )

    # 列の名前を重ならない文字にそろえる
    frame = data.frame.copy(deep=False)
    if data.kind == "array":
        from ml_eda.arrays import analyzed_frame

        frame = analyzed_frame(data).copy(deep=False)
    frame.columns = unique_names(list(frame.columns))

    # 大きなデータは見本で分析 (時系列は間隔を保つように等間隔に間引く)
    full_time = (
        frame[data.roles["time"]] if data.kind == "timeseries" else None
    )
    sampled = len(frame) > SAMPLE_ROWS
    if sampled and data.kind == "timeseries" and data.roles.get("series"):
        # 複数の系列は, 時刻の値で間引く (全ての系列を同じ時刻で残す)
        times = frame[data.roles["time"]].drop_duplicates()
        keep = times.iloc[::math.ceil(len(frame) / SAMPLE_ROWS)]
        frame = frame[frame[data.roles["time"]].isin(keep)]
    elif sampled and data.kind == "timeseries":
        frame = frame.iloc[::math.ceil(len(frame) / SAMPLE_ROWS)]
    elif sampled:
        frame = frame.sample(SAMPLE_ROWS, random_state=seed)
    target = target or data.roles.get("target")
    if target is not None and target not in frame.columns:
        raise ValueError(f"目的変数 {target} がありません。")

    # 列ごとの型と統計
    columns = {
        str(name): describe_column(frame[name], data.roles)
        for name in frame.columns
    }

    # 列の間の関係と, 目的の列との関係
    correlations = numeric_correlations(frame, columns)
    associations = categorical_associations(frame, columns)
    # (正解の配列の目的の列は件の名前なので調べない. 値の統計は items に)
    named = data.kind == "array" and target == "target" and (
        data.source["arrays"]["target"] is not None
    )
    target_result = (
        describe_target(frame, target, columns)
        if target and not named else None
    )
    # 複数の系列は, 間引く前の最も長い系列で間隔と自己相関を求める (時刻
    # で間引いた見本では, 系列が多いと時刻が少なくなりすぎる)
    timeline = frame
    if data.kind == "timeseries" and data.roles.get("series") and sampled:
        timeline = data.frame.copy(deep=False)
        timeline.columns = unique_names(list(timeline.columns))
    series = (
        describe_timeseries(
            timeline, data.roles["time"], columns, full_time,
            data.roles.get("series"),
            int(data.frame[data.roles["series"]].nunique())
            if data.roles.get("series") in data.frame.columns else 1
        )
        if data.kind == "timeseries" else None
    )

    # 異常の正解の数 (異常の行は少ないので, 見本ではなく全ての行で数える)
    anomaly = None
    if task == "anomaly":
        whole = data.frame.copy(deep=False)
        whole.columns = unique_names(list(whole.columns))
        anomaly = describe_anomaly(whole, target)

    # 概要と気付き
    overview = describe_overview(data, frame, sampled)
    result = {
        "overview": overview,
        "columns": columns,
        "splits": written_splits(data.frame),
        "correlations": correlations,
        "associations": associations,
        "target": target_result,
        "timeseries": series,
        "anomaly": anomaly,
    }
    result["findings"] = find_issues(result, target)
    if data.item_loader is not None:
        from ml_eda.arrays import describe_arrays
        from ml_eda.audio import describe_audio
        from ml_eda.capture import describe_captures
        from ml_eda.media import describe_items

        if data.kind == "capture":
            result["items"] = describe_captures(data)
        elif data.kind == "audio":
            result["items"] = describe_audio(data, seed)
        elif data.kind == "array":
            result["items"] = describe_arrays(data, seed, target)
        elif data.source.get("demonstrations"):
            # 動画は離れたコマを読むのに時間がかかるので, 見本を減らす
            result["items"] = describe_items(data, seed, DEMO_SAMPLE)
        else:
            result["items"] = describe_items(data, seed)
        # 読み込みの表の列 (場所, 幅, 点の範囲など) は学習に使わない (中身を
        # 配列にする) ので, 列の気付きは目的の列についてのものだけを残す
        kept = {"class_imbalance", "target_missing"}
        result["findings"] = result["items"].pop("findings") + [
            item for item in result["findings"]
            if item["code"] in kept or (
                item["code"] == "mixed_forms" and target in item["columns"]
            )
        ]
    if data.source.get("demonstrations"):
        from ml_eda.demonstrations import describe_demonstrations

        # 状態と行動, 隣の歩の行動どうしは, ほとんど同じ値になるのが普通なので,
        # カメラの無い表でも, 外れ値や相関など列ごとの気付きは出さない
        result["demonstrations"] = describe_demonstrations(data, seed)
        shown = result["findings"] if data.item_loader is not None else []
        result["findings"] = shown + (
            result["demonstrations"].pop("findings")
        )
    if data.kind == "graph":
        from ml_eda.graphprofile import describe_graphs
        from ml_eda.graphset import graph_recipe

        # 1 枚を 1 行にした表の列 (頂点と辺の数) の気付きは出さない
        result["graphs"] = describe_graphs(data, seed)
        result["graphs"]["recommended"] = graph_recipe(data, seed)
        result["findings"] = result["graphs"].pop("findings")
    elif data.kind in ("table", "timeseries") and not data.source.get(
        "demonstrations"
    ):
        from ml_eda.arrays import unread_finding
        from ml_eda.graphprofile import table_finding

        # 大きな網は, 見本の行だけでは同じ頂点が 2 度出てこない
        item, unread = table_finding(data.frame), unread_finding(data)
        result["findings"] += [] if item is None else [item]

        # 読んでいない配列があれば, 列の気付きより先に伝える
        result["findings"][:0] = [] if unread is None else [unread]
    result = to_json(result)

    return result


def written_splits(frame: pd.DataFrame) -> list[dict]:
    """
    学習用とテスト用などの分け方を書いた列を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        読み込んだ表 (間引かないもの. 1 行でも分割の名前でない値があると, その列
        では分けられないため)

    Returns
    ----------
    splits: list[dict]
        レシピの分割を given にするときに選べる列の, 名前 column と, 分割の名前
        (train, valid, test) から行の数 counts. 全ての行に分割の名前が書いてあ
        り, 学習用と, ほかの分割の両方がある列だけ
    """
    # 分割の部品は, この部品を使う側なので使うときに読む
    from ml_eda.pipeline import read_splits

    splits = []
    for column in frame.columns:
        # 大きな表の全ての列を読まないように, 先頭の値で見分ける
        values = frame[column]
        if not isinstance(values, pd.Series) or (
            read_splits(values.iloc[:1]).isna().any()
        ):
            continue
        named = read_splits(values)
        counts = {
            name: int((named == name).sum())
            for name in ("train", "valid", "test")
        }
        known = {name: count for name, count in counts.items() if count}
        if named.isna().any() or "train" not in known or len(known) < 2:
            continue
        splits.append({"column": str(column), "counts": known})

    return splits


def describe_overview(
    data: Data, frame: pd.DataFrame, sampled: bool
) -> dict:
    """
    件数, 列数, メモリ, 重複した行などの概要を求める関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    frame: pd.DataFrame
        分析に使う表 (見本の場合あり)
    sampled: bool
        見本を使ったか

    Returns
    ----------
    overview: dict
        概要
    """
    # 重複は値の比べられる列だけで数える (リストなどを含む列は除く)
    hashable = [
        name for name in frame.columns
        if not frame[name].map(lambda v: isinstance(v, NESTED_TYPES)).any()
    ]
    duplicates = int(frame[hashable].duplicated().sum()) if hashable else 0
    overview = {
        "kind": data.kind,
        "rows": int(len(data.frame)),
        "columns": int(data.frame.shape[1]),
        "memory_bytes": int(data.frame.memory_usage(deep=True).sum()),
        "duplicate_rows": duplicates,
        "missing_cells": int(frame.isna().sum().sum()),
        "sampled": sampled,
        "sample_rows": int(len(frame)),
        "roles": dict(data.roles),
    }
    # Excel のシート (全ての名前と, 読んだシート)
    if data.source.get("sheets"):
        overview["sheets"] = list(data.source["sheets"])
        overview["sheet"] = data.source.get("sheet")

    return overview


def infer_type(column: pd.Series, roles: dict) -> str:
    """
    列の分析上の型を推定する関数

    Parameters
    ----------
    column: pd.Series
        列
    roles: dict
        列の役割 (日時の列などの指定)

    Returns
    ----------
    kind: str
        numeric, categorical, boolean, datetime, text, id, constant,
        empty, other のどれか
    """
    # 値の無い列と, 値が 1 つの列
    values = column.dropna()
    name = str(column.name)
    if values.empty:
        return "empty"
    if name == roles.get("text"):
        return "text"
    if name == roles.get("time") or pd.api.types.is_datetime64_any_dtype(
        column
    ):
        return "datetime"
    if pd.api.types.is_bool_dtype(column):
        return "boolean"
    if values.map(lambda v: isinstance(v, NESTED_TYPES)).any():
        return "other"
    unique = values.nunique()
    if unique == 1:
        return "constant"

    # 数値の列 (整数で値の少ないものはカテゴリ. 全て異なり, 順に並ぶか名前が
    # 番号の列らしいものは ID)
    if pd.api.types.is_numeric_dtype(column):
        integer = pd.api.types.is_integer_dtype(column) or bool(
            np.all(np.mod(values.to_numpy(dtype=float), 1) == 0)
        )
        if integer and unique == 2:
            return "boolean"
        if integer and unique <= CATEGORY_LIMIT and len(values) > 2 * unique:
            return "categorical"
        id_name = ID_NAME.search(
            unicodedata.normalize("NFKC", name).strip()
        ) is not None
        if integer and unique == len(values) and len(values) > 20 and (
            values.is_monotonic_increasing or id_name
        ):
            return "id"
        return "numeric"

    # 文字の列 (長いものは文, 全て異なる短いものは ID)
    text = values.astype(str)
    if text.str.len().mean() >= TEXT_LENGTH:
        return "text"
    if unique == 2:
        return "boolean"
    if unique == len(values) and len(values) > 20:
        return "id"
    kind = "categorical"

    return kind


def describe_column(column: pd.Series, roles: dict) -> dict:
    """
    列の型, 欠損, 異なる値の数と, 型ごとの統計を求める関数

    Parameters
    ----------
    column: pd.Series
        列
    roles: dict
        列の役割

    Returns
    ----------
    result: dict
        列の分析の結果
    """
    # 型と欠損と異なる値の数
    kind = infer_type(column, roles)
    missing = int(column.isna().sum())
    try:
        unique = int(column.nunique())
    except TypeError:
        unique = int(as_text(column).nunique())
    result = {
        "type": kind,
        "dtype": str(column.dtype),
        "count": int(len(column)),
        "missing": missing,
        "missing_ratio": missing / len(column) if len(column) else 0.0,
        "unique": unique,
    }

    # 型ごとの統計
    values = column.dropna()
    if kind == "numeric":
        result.update(numeric_stats(values.astype(float)))
    elif kind in ("categorical", "boolean", "id", "constant"):
        result.update(category_stats(values))
    elif kind == "text":
        result.update(text_stats(values.astype(str)))
    elif kind == "datetime":
        result.update(datetime_stats(values))

    return result


def numeric_stats(values: pd.Series) -> dict:
    """
    数値の列の統計とヒストグラムを求める関数

    Parameters
    ----------
    values: pd.Series
        欠損を除いた値

    Returns
    ----------
    stats: dict
        平均, 標準偏差, 分位点, 歪度, 0 の数, 外れ値の数, ヒストグラム
    """
    # 分位点と四分位範囲の外の値 (外れ値)
    finite = values[np.isfinite(values)]
    q1, median, q3 = (float(v) for v in finite.quantile([0.25, 0.5, 0.75]))
    iqr = q3 - q1
    outliers = int(
        ((finite < q1 - 1.5 * iqr) | (finite > q3 + 1.5 * iqr)).sum()
    ) if iqr > 0 else 0

    # ヒストグラム. 値の幅が浮動小数の誤差ほどしかなく, BINS 個の幅を
    # 作れない列 (45 と 45 + 1e-14 など) は, numpy が全て同じ値の列に
    # するのと同じく, 範囲を ±0.5 に広げて数える
    low, high = float(finite.min()), float(finite.max())
    grid = np.linspace(low, high, BINS + 1)
    narrow = len(finite) > 0 and high > low and bool(
        np.any(np.diff(grid) <= 0)
    )
    span = (low - 0.5, high + 0.5) if narrow else None
    counts, edges = np.histogram(finite, bins=BINS, range=span)
    stats = {
        "mean": float(finite.mean()),
        "std": float(finite.std()) if len(finite) > 1 else 0.0,
        "min": float(finite.min()),
        "q1": q1,
        "median": median,
        "q3": q3,
        "max": float(finite.max()),
        "skew": float(finite.skew()) if len(finite) > 2 else 0.0,
        "zeros": int((finite == 0).sum()),
        "negatives": int((finite < 0).sum()),
        "infinite": int(len(values) - len(finite)),
        "outliers": outliers,
        "histogram": {
            "counts": counts.tolist(), "edges": edges.tolist()
        },
    }

    return stats


def category_stats(values: pd.Series) -> dict:
    """
    カテゴリの列の頻度の上位を求める関数

    Parameters
    ----------
    values: pd.Series
        欠損を除いた値

    Returns
    ----------
    stats: dict
        頻度の上位 (値と件数), 最も多い値の割合
    """
    # 頻度の上位と, それ以外の件数
    counts = values.astype(str).value_counts()
    top = [
        {"value": str(value), "count": int(count)}
        for value, count in counts.head(TOP_VALUES).items()
    ]
    stats = {
        "top": top,
        "other_count": int(counts.iloc[TOP_VALUES:].sum()),
        "top_ratio": float(counts.iloc[0] / len(values)) if len(values) else 0,
    }

    # 全角と半角, 大文字と小文字, 前後の空白だけが違う値の組
    groups: dict[str, list[str]] = {}
    for value in counts.index[:1000]:
        groups.setdefault(normal_form(value), []).append(value)
    variants = [names for names in groups.values() if len(names) > 1]
    if variants:
        stats["variants"] = variants[:5]

    return stats


def normal_form(value: str) -> str:
    """
    表記のゆれ (全角と半角, 大文字と小文字, 前後の空白) をそろえた文字を
    返す関数

    Parameters
    ----------
    value: str
        値

    Returns
    ----------
    form: str
        NFKC で正規化し, 小文字にして前後の空白を除いた文字
    """
    form = unicodedata.normalize("NFKC", value).casefold().strip()

    return form


def text_stats(values: pd.Series) -> dict:
    """
    文の列の長さの統計と頻出語を求める関数

    Parameters
    ----------
    values: pd.Series
        欠損を除いた文

    Returns
    ----------
    stats: dict
        文字数と語の数の統計, 長さのヒストグラム, 頻出語
    """
    # 文字数と, 空白で分けた語の数
    lengths = values.str.len()
    words = values.str.split()
    word_counts = words.map(len)
    counts, edges = np.histogram(lengths, bins=BINS)

    # 頻出語 (小文字にし, 記号を除いた語)
    tokens = (
        values.str.lower().str.findall(r"\w+").explode().dropna()
    )
    top_words = [
        {"value": str(word), "count": int(count)}
        for word, count in tokens.value_counts().head(TOP_VALUES).items()
    ]
    stats = {
        "length_mean": float(lengths.mean()),
        "length_min": int(lengths.min()),
        "length_max": int(lengths.max()),
        "words_mean": float(word_counts.mean()),
        "vocabulary": int(tokens.nunique()),
        "length_histogram": {
            "counts": counts.tolist(), "edges": edges.tolist()
        },
        "top_words": top_words,
    }

    return stats


def datetime_stats(values: pd.Series) -> dict:
    """
    日時の列の範囲と間隔を求める関数

    Parameters
    ----------
    values: pd.Series
        欠損を除いた日時

    Returns
    ----------
    stats: dict
        最初と最後の時刻, 最も多い間隔 (秒)
    """
    # 並べた時刻の差で間隔を求める
    ordered = as_datetime(values).sort_values()
    diffs = ordered.diff().dropna().dt.total_seconds()
    positive = diffs[diffs > 0]
    stats = {
        "min": ordered.iloc[0].isoformat(),
        "max": ordered.iloc[-1].isoformat(),
        "interval_seconds": (
            float(positive.mode().iloc[0]) if len(positive) else None
        ),
    }

    return stats


def numeric_correlations(frame: pd.DataFrame, columns: dict) -> dict:
    """
    数値の列の間の相関 (Pearson と Spearman) を求める関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    columns: dict
        列ごとの分析の結果

    Returns
    ----------
    result: dict
        列の名前の並びと, 2 つの相関の行列
    """
    # 数値の列 (多い場合は先頭から上限まで)
    names = [
        name for name, info in columns.items() if info["type"] == "numeric"
    ][:MAX_CORRELATION_COLUMNS]
    if len(names) < 2:
        return {"columns": names, "pearson": [], "spearman": []}
    numeric = frame[names].astype(float)
    result = {
        "columns": names,
        "pearson": numeric.corr(method="pearson").to_numpy().tolist(),
        "spearman": numeric.rank().corr(method="pearson").to_numpy().tolist(),
    }

    return result


def cramers_v(left: pd.Series, right: pd.Series) -> float:
    """
    2 つのカテゴリの列の関連の強さ (Cramér の V) を求める関数

    Parameters
    ----------
    left: pd.Series
        カテゴリの列
    right: pd.Series
        カテゴリの列

    Returns
    ----------
    value: float
        0 (関連なし) から 1 (一方で他方が決まる)
    """
    # 分割表から χ² を求め, 値の種類が多いと大きく出る偏りを補正して
    # 正規化 (Bergsma の補正)
    table = pd.crosstab(left, right).to_numpy(dtype=float)
    total = table.sum()
    if total <= 1 or min(table.shape) < 2:
        return 0.0
    expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True)
    expected = expected / total
    chi2 = float(((table - expected) ** 2 / expected).sum())
    rows, cols = table.shape
    phi2 = max(0.0, chi2 / total - (rows - 1) * (cols - 1) / (total - 1))
    rows_c = rows - (rows - 1) ** 2 / (total - 1)
    cols_c = cols - (cols - 1) ** 2 / (total - 1)
    denominator = min(rows_c - 1, cols_c - 1)
    if denominator <= 0:
        return 0.0
    value = min(math.sqrt(phi2 / denominator), 1.0)

    return value


def as_datetime(values: pd.Series) -> pd.Series:
    """
    日時の列に変換する関数 (時差の違う値が混ざる場合だけ UTC にそろえる)

    Parameters
    ----------
    values: pd.Series
        日時か日時の文字の列

    Returns
    ----------
    converted: pd.Series
        日時の列
    """
    # 時差の無い列はそのまま, 混ざる列は UTC
    try:
        converted = pd.to_datetime(values)
        if pd.api.types.is_datetime64_any_dtype(converted):
            return converted
    except (ValueError, TypeError):
        pass
    converted = pd.to_datetime(values, utc=True)

    return converted


def correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    """
    カテゴリと数値の関連の強さ (相関比) を求める関数

    Parameters
    ----------
    categories: pd.Series
        カテゴリの列
    values: pd.Series
        数値の列

    Returns
    ----------
    eta: float
        0 (関連なし) から 1 (カテゴリで値が決まる)
    """
    # カテゴリごとの平均のばらつきと, 全体のばらつきの比
    frame = pd.DataFrame({"c": as_text(categories), "v": values})
    frame = frame.dropna()
    if frame.empty:
        return 0.0
    total = ((frame["v"] - frame["v"].mean()) ** 2).sum()
    if total == 0:
        return 0.0
    groups = frame.groupby("c")["v"]
    between = (groups.count() * (groups.mean() - frame["v"].mean()) ** 2)
    eta = min(math.sqrt(float(between.sum()) / float(total)), 1.0)

    return eta


def categorical_associations(frame: pd.DataFrame, columns: dict) -> dict:
    """
    カテゴリの列の間の関連 (Cramér の V) を求める関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    columns: dict
        列ごとの分析の結果

    Returns
    ----------
    result: dict
        列の名前の並びと, Cramér の V の行列
    """
    # 値の種類が多すぎない カテゴリの列
    names = [
        name for name, info in columns.items()
        if info["type"] in ("categorical", "boolean") and info["unique"] <= 50
    ][:MAX_CORRELATION_COLUMNS // 2]
    matrix = [
        [
            1.0 if left == right
            else cramers_v(as_text(frame[left]), as_text(frame[right]))
            for right in names
        ]
        for left in names
    ]
    result = {"columns": names, "cramers_v": matrix}

    return result


def guess_task(info: dict) -> str:
    """
    目的の列の型からタスクの種類を推定する関数

    Parameters
    ----------
    info: dict
        目的の列の分析の結果

    Returns
    ----------
    task: str
        classification か regression
    """
    # 数値は回帰, それ以外 (カテゴリ, 2 値, 文, ID など) は分類
    task = "regression" if info["type"] == "numeric" else "classification"

    return task


def association(
    feature: pd.Series, feature_type: str, target: pd.Series, task: str
) -> Optional[float]:
    """
    1 つの列と目的の列の関連の強さを求める関数

    Parameters
    ----------
    feature: pd.Series
        列
    feature_type: str
        列の分析上の型
    target: pd.Series
        目的の列
    task: str
        classification か regression

    Returns
    ----------
    value: Optional[float]
        0 から 1 の強さ, 求められない型の場合は None
    """
    # 型の組み合わせで指標を選ぶ
    numeric = feature_type == "numeric"
    category = feature_type in ("categorical", "boolean")
    pair = pd.DataFrame({"f": feature, "t": target}).dropna()
    if len(pair) < 3:
        return None
    if numeric and task == "regression":
        value = abs(float(pair["f"].astype(float).rank().corr(
            pair["t"].astype(float).rank()
        )))
    elif numeric:
        value = correlation_ratio(pair["t"], pair["f"].astype(float))
    elif category and task == "regression":
        value = correlation_ratio(pair["f"], pair["t"].astype(float))
    elif category:
        value = cramers_v(pair["f"].astype(str), pair["t"].astype(str))
    else:
        return None
    if math.isnan(value):
        return None

    return value


def describe_target(
    frame: pd.DataFrame, target: str, columns: dict
) -> dict:
    """
    目的の列の分布と, 各列との関連の強さの順位を求める関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    target: str
        目的の列
    columns: dict
        列ごとの分析の結果

    Returns
    ----------
    result: dict
        目的の列の名前, タスクの推定, 分布, 関連の強さの順位
    """
    # タスクの推定と目的の列の分布
    info = columns[target]
    task = guess_task(info)
    result: dict = {"column": target, "task": task, "type": info["type"]}
    if task == "classification":
        counts = frame[target].dropna().astype(str).value_counts()
        result["classes"] = [
            {"value": str(value), "count": int(count)}
            for value, count in counts.items()
        ]

    # 各列と目的の列の関連の強さを強い順に並べる (クラスが多すぎる場合は
    # 分割表が大きくなるので求めない)
    ranking = []
    for name, feature in columns.items():
        many = task == "classification" and info["unique"] > 500
        if name == target or many:
            continue
        value = association(frame[name], feature["type"], frame[target], task)
        if value is not None:
            ranking.append({"column": name, "strength": value})
    ranking.sort(key=lambda item: -item["strength"])
    result["associations"] = ranking

    return result


def autocorrelation(values: np.ndarray, max_lag: int) -> list[float]:
    """
    系列の自己相関をずらし幅ごとに求める関数

    Parameters
    ----------
    values: np.ndarray
        欠損を除いた系列
    max_lag: int
        最大のずらし幅

    Returns
    ----------
    acf: list[float]
        ずらし幅 1 から max_lag までの自己相関
    """
    # 平均を引いた系列の内積で求める
    centered = values - values.mean()
    denominator = float((centered ** 2).sum())
    if denominator == 0:
        return [0.0] * max_lag
    acf = [
        float((centered[:-lag] * centered[lag:]).sum() / denominator)
        for lag in range(1, max_lag + 1)
    ]

    return acf


def find_period(acf: list[float]) -> Optional[int]:
    """
    自己相関の最初の山から周期の候補を求める関数

    Parameters
    ----------
    acf: list[float]
        ずらし幅 1 からの自己相関

    Returns
    ----------
    period: Optional[int]
        周期の候補のずらし幅 (はっきりした山が無ければ None)
    """
    # 一度下がってから上がる最初の極大で, 十分に高いもの
    for lag in range(2, len(acf) - 1):
        peak = acf[lag] > acf[lag - 1] and acf[lag] >= acf[lag + 1]
        if peak and acf[lag] > 0.3 and min(acf[:lag]) < acf[lag] - 0.1:
            return lag + 1

    return None


def describe_timeseries(
    frame: pd.DataFrame, time: str, columns: dict,
    full_time: Optional[pd.Series] = None, by: Optional[str] = None,
    count: int = 1
) -> dict:
    """
    時系列の間隔, 抜け, 周期の候補, グラフ用の系列を求める関数

    Parameters
    ----------
    frame: pd.DataFrame
        時刻の順に並んだ表
    time: str
        日時の列
    columns: dict
        列ごとの分析の結果
    full_time: Optional[pd.Series] = None
        間引く前の日時の列 (間隔と抜けは全体で求める)
    by: Optional[str] = None
        系列を分ける列 (読み込みの役割 series. 店ごとの売上など)
    count: int = 1
        系列の数 (間引く前)

    Returns
    ----------
    result: dict
        間隔 (秒), 抜けと重なりの数, 列ごとの周期の候補と自己相関,
        間引いた系列
    """
    # 店ごとの売上のように, 複数の系列が同じ時刻に並ぶ場合は, 間隔と自己
    # 相関を最も長い 1 つの系列で求める
    if by is not None and by in frame.columns:
        largest = frame[by].value_counts().index[0]
        frame = frame[frame[by] == largest]
        full_time = None
    else:
        by = None

    # 間隔と, 抜け (最も多い間隔の 1.5 倍より長い) と重なり
    source = full_time if full_time is not None else frame[time]
    times = as_datetime(source).dropna().sort_values()
    diffs = times.diff().dropna().dt.total_seconds()
    positive = diffs[diffs > 0]
    interval = float(positive.mode().iloc[0]) if len(positive) else None
    gaps = int((diffs > 1.5 * interval).sum()) if interval else 0
    duplicates = int((diffs == 0).sum())

    # 数値の列ごとの自己相関と周期の候補
    names = [n for n, i in columns.items() if i["type"] == "numeric"][:10]
    max_lag = max(1, min(len(frame) // 2, 200))
    per_column = {}
    for name in names:
        values = frame[name].astype(float).dropna().to_numpy()
        if len(values) < 10:
            continue
        acf = autocorrelation(values, min(max_lag, len(values) - 1))
        per_column[name] = {"acf": acf, "period": find_period(acf)}

    # グラフ用に間引いた系列
    step = max(1, len(frame) // SERIES_POINTS)
    thinned = frame.iloc[::step]
    series = {
        "time": [
            t.isoformat() if pd.notna(t) else None
            for t in as_datetime(thinned[time])
        ],
        "values": {
            name: thinned[name].astype(float).tolist() for name in names
        },
    }
    result = {
        "time_column": time,
        "series_by": by,
        "series_count": count if by else 1,
        "interval_seconds": interval,
        "gaps": gaps,
        "duplicates": duplicates,
        "start": times.iloc[0].isoformat() if len(times) else None,
        "end": times.iloc[-1].isoformat() if len(times) else None,
        "columns": per_column,
        "series": series,
    }

    return result


def finding(
    severity: str, code: str, message: str, columns: list[str]
) -> dict:
    """
    気付きを 1 つの辞書にする関数

    Parameters
    ----------
    severity: str
        warning か info
    code: str
        決まった英字の識別子
    message: str
        理由と次にできることの文
    columns: list[str]
        関係する列

    Returns
    ----------
    item: dict
        気付き
    """
    # 決まった形の辞書
    item = {
        "severity": severity, "code": code, "message": message,
        "columns": columns,
    }

    return item


def invalid_anomaly_labels(values: pd.Series) -> pd.Series:
    """
    異常の検知の正解の値のうち, 0 と 1 (か真偽値) に収まらない行を求める
    関数

    Parameters
    ----------
    values: pd.Series
        欠けの無い正解の列の値

    Returns
    ----------
    invalid: pd.Series
        収まらない行が True の目印
    """
    # 真偽値の列と数の列はまとめて, 他は値ごとに (文字の "1" は収まらない)
    if pd.api.types.is_bool_dtype(values):
        invalid = pd.Series(False, index=values.index)
    elif pd.api.types.is_numeric_dtype(values):
        invalid = ~values.isin([0, 1])
    else:
        invalid = ~values.map(
            lambda value: isinstance(value, (bool, np.bool_)) or (
                isinstance(value, numbers.Real) and value in (0, 1)
            )
        ).astype(bool)

    return invalid


def describe_anomaly(frame: pd.DataFrame, target: Optional[str]) -> dict:
    """
    異常の検知の正解の付いた行, 欠けた行, 異常の行の数と割合, 収まらない
    値を数える関数

    Parameters
    ----------
    frame: pd.DataFrame
        全ての行の表
    target: Optional[str]
        異常の正解の列 (None は正解の無い表で, 全ての行を正常と見なす)

    Returns
    ----------
    result: dict
        column, labeled, rows, labeled_rows, missing, presumed, normal,
        anomaly, ratio, presumed_ratio, valid, invalid, invalid_examples
    """
    # 正解の無い表 (全ての行を正常と見なす)
    rows = int(len(frame))
    result: dict = {
        "column": target, "labeled": bool(target), "rows": rows,
        "labeled_rows": 0, "missing": 0, "presumed": rows, "normal": 0,
        "anomaly": 0, "ratio": None, "presumed_ratio": 0.0 if rows else None,
        "valid": True, "invalid": 0, "invalid_examples": [],
    }
    if not target:
        return result

    # 正解の付いた行と, 収まらない値
    values = frame[target].dropna()
    invalid = invalid_anomaly_labels(values)
    good = values[~invalid]
    anomaly = int((good == 1).sum())
    normal = int(len(good)) - anomaly
    examples = [
        str(value) for value in values[invalid].drop_duplicates().tolist()
    ]

    # 割合 (正解が正常か異常の行に対してと, 欠けた行も正常と見なして)
    counted = normal + anomaly
    presumed = rows - int(invalid.sum())
    result.update({
        "labeled_rows": int(len(values)),
        "missing": rows - int(len(values)),
        "presumed": 0,
        "normal": normal,
        "anomaly": anomaly,
        "ratio": anomaly / counted if counted else None,
        "presumed_ratio": anomaly / presumed if presumed else None,
        "valid": not bool(invalid.any()),
        "invalid": int(invalid.sum()),
        "invalid_examples": examples[:INVALID_EXAMPLES],
    })

    return result


def anomaly_issues(anomaly: dict) -> list:
    """
    異常の正解の気付き (異常の行が少なすぎる, 収まらない値) を集める関数

    Parameters
    ----------
    anomaly: dict
        異常の正解の数 (describe_anomaly の値)

    Returns
    ----------
    findings: list
        気付きの並び
    """
    # 正解の無い表は異常の行を数えないので出さない
    findings: list = []
    target = anomaly["column"]
    if not anomaly["labeled"]:
        return findings

    # 0 と 1 (か真偽値) に収まらない値
    if not anomaly["valid"]:
        findings.append(finding(
            "warning", "label_invalid",
            f"異常の正解の列 {target} に、0 と 1 (か真偽値) でない値の行が "
            f"{anomaly['invalid']} 行あります (例: "
            f"{', '.join(anomaly['invalid_examples'])})。このままでは前処理"
            "でエラーになるので、異常を 1 か真、正常を 0 か偽にしてください。",
            [target]
        ))

    # 検証用とテスト用の両方に配れない異常の行の数
    if anomaly["anomaly"] < MIN_ANOMALIES:
        findings.append(finding(
            "warning", "few_anomalies",
            f"異常の正解の行が {anomaly['anomaly']} 行で、検証用とテスト用の"
            f"両方には配れません ({MIN_ANOMALIES} 行以上で両方に 1 行以上)。"
            "異常の行の無い分割では Precision@K と PR-AUC を数えられない"
            "ので、異常の行に正解を足すか、異常スコアの分布で確認することを検討"
            "してください。", [target]
        ))

    return findings


def find_issues(result: dict, target: Optional[str]) -> list[dict]:
    """
    分析の結果から, 学習の前に確かめた方がよいことを集める関数

    Parameters
    ----------
    result: dict
        分析の結果
    target: Optional[str]
        目的の列

    Returns
    ----------
    findings: list[dict]
        気付きの並び (warning を先に)
    """
    # 列ごとの気付き
    findings = []
    for name, info in result["columns"].items():
        findings.extend(column_issues(name, info, target))

    # 他のシートのある Excel
    sheets = result["overview"].get("sheets") or []
    if len(sheets) > 1:
        current = result["overview"]["sheet"]
        others = [name for name in sheets if name != current]
        findings.append(finding(
            "info", "multiple_sheets",
            f"このファイルにはシートが {len(sheets)} 枚あります。読んでいるのは "
            f"「{current}」で、他に "
            f"{'、'.join(f'「{name}」' for name in others[:5])}"
            f"{' など' if len(others) > 5 else ''} があります。他のシートを読む"
            "には、読み込みの設定の sheet に名前を書いてください。", []
        ))

    # 重複した行
    duplicates = result["overview"]["duplicate_rows"]
    if duplicates:
        where = "見本の中に" if result["overview"]["sampled"] else ""
        findings.append(finding(
            "warning", "duplicate_rows",
            f"{where}全く同じ行が {duplicates} 行あります。学習用と検証用に同じ行が"
            "入ると検証の結果が良く見えすぎるので、重複を除く手順を検討して"
            "ください。", []
        ))

    # 強く相関する数値の列の組
    findings.extend(correlation_issues(result["correlations"], target))

    # 目的の列 (異常の検知は偏りと欠けが前提なので, 偏りと欠けの代わりに
    # 異常の正解の気付き)
    anomaly = result.get("anomaly")
    if result["target"]:
        skipped = {"class_imbalance", "target_missing"} if anomaly else set()
        findings.extend(
            item for item in target_issues(result, target)
            if item["code"] not in skipped
        )
    if anomaly:
        findings.extend(anomaly_issues(anomaly))

    # 複数の系列と, 時系列の間隔
    series = result["timeseries"]
    if series and series.get("series_by"):
        by = series["series_by"]
        findings.append(finding(
            "warning", "panel_series",
            f"{by} ごとの {series['series_count']} 本の系列が同じ時刻に"
            f"並んでいます。ラグや移動平均は、{quoted_step('lag')}の「系列を分ける"
            f"列」に {by} を書いて系列ごとに計算してください (書かないと、別の"
            "系列の値をラグとして使います)。間隔と自己相関は最も長い系列で"
            "求めました。",
            [by]
        ))
    if series and (series["gaps"] or series["duplicates"]):
        findings.append(finding(
            "warning", "irregular_interval",
            f"時刻の間隔が一定ではありません (欠損 {series['gaps']} か所、"
            f"同じ時刻 {series['duplicates']} か所)。ラグや移動平均の前に、"
            "一定の間隔に並べ直すか補完することを検討してください。",
            [series["time_column"]]
        ))
    findings.sort(key=lambda item: item["severity"] != "warning")

    return findings


def column_issues(name: str, info: dict, target: Optional[str]) -> list:
    """
    1 つの列の気付きを集める関数

    Parameters
    ----------
    name: str
        列の名前
    info: dict
        列の分析の結果
    target: Optional[str]
        目的の列

    Returns
    ----------
    findings: list
        気付きの並び
    """
    # 表記のゆれは目的の列でも (クラスが分かれる), 他は目的の列の気付きで
    findings: list = []
    if info.get("variants"):
        pair = info["variants"][0][:2]
        # NFKC と空白だけではそろわない組は, 大文字と小文字の違い
        cased = any(
            len({unicodedata.normalize("NFKC", v).strip() for v in group}) > 1
            for group in info["variants"]
        )
        how = (
            f"normalize_text (columns: [{name}], lowercase: true)" if cased
            else f"normalize_text (columns: [{name}])"
        )
        findings.append(finding(
            "warning", "mixed_forms",
            f"{name} に表記だけが違う値があります (例: {' と '.join(pair)}。"
            "全角と半角、大文字と小文字、前後の空白)。別のカテゴリとして"
            f"扱われるので、{how} でそろえてください。", [name]
        ))
    if name == target:
        return findings
    kind = info["type"]
    if info["missing_ratio"] >= 0.3:
        findings.append(finding(
            "warning", "high_missing",
            f"{name} は {info['missing_ratio']:.0%} が欠損しています。"
            "列を削除するか、補完するか (欠損したことを表す列も足す) を"
            "検討してください。", [name]
        ))
    if kind in ("constant", "empty"):
        findings.append(finding(
            "warning", "constant",
            f"{name} は値が 1 つ (か無い) ので、学習に役立ちません。"
            "列の削除を検討してください。", [name]
        ))
    elif kind in ("categorical", "boolean") and (
        info.get("top_ratio", 0) >= 0.95
    ):
        findings.append(finding(
            "info", "near_constant",
            f"{name} は {info['top_ratio']:.0%} が同じ値です。"
            "情報が少ないので、削除の候補です。", [name]
        ))
    if kind == "id":
        findings.append(finding(
            "warning", "id_like",
            f"{name} は全ての値が異なり、ID らしい列です。学習に使うと"
            "覚えるだけになるので、削除の候補です。", [name]
        ))
    if kind == "categorical" and info["unique"] > 50:
        findings.append(finding(
            "info", "high_cardinality",
            f"{name} は異なる値が {info['unique']} 個あります。ワンホットに"
            "すると列が増えすぎるので、頻度の低い値をまとめるかラベルエンコードを"
            "検討してください。", [name]
        ))
    if kind == "numeric" and abs(info.get("skew", 0)) >= 2:
        findings.append(finding(
            "info", "skewed",
            f"{name} は分布が大きく偏っています (歪度 {info['skew']:.1f})。"
            "値が全て 0 以上なら、対数を取る手順の候補です。", [name]
        ))
    if kind == "numeric" and info.get("outliers", 0) > 0.05 * info["count"]:
        findings.append(finding(
            "info", "outliers",
            f"{name} は外れ値 (四分位範囲の 1.5 倍の外) が "
            f"{info['outliers']} 件あります。切り詰める手順の候補です。",
            [name]
        ))

    return findings


def correlation_issues(correlations: dict, target: Optional[str]) -> list:
    """
    とても強く相関する数値の列の組を気付きにする関数

    Parameters
    ----------
    correlations: dict
        数値の列の相関
    target: Optional[str]
        目的の列 (目的の列との相関はリークの気付きで扱う)

    Returns
    ----------
    findings: list
        気付きの並び
    """
    # Pearson の絶対値が 0.95 以上の組
    findings = []
    names = correlations["columns"]
    matrix = correlations["pearson"]
    for i, left in enumerate(names):
        for j in range(i + 1, len(names)):
            right = names[j]
            value = matrix[i][j]
            if target in (left, right) or value is None or math.isnan(value):
                continue
            if abs(value) >= 0.95:
                findings.append(finding(
                    "info", "high_correlation",
                    f"{left} と {right} はとても強く相関しています "
                    f"(相関係数 {value:.2f})。どちらか一方で足りる可能性が"
                    "あります。", [left, right]
                ))

    return findings


def target_issues(result: dict, target: str) -> list:
    """
    目的の列の気付き (欠損, クラスの偏り, リークの疑い) を集める関数

    Parameters
    ----------
    result: dict
        分析の結果
    target: str
        目的の列

    Returns
    ----------
    findings: list
        気付きの並び
    """
    # 目的の列の欠損
    findings = []
    info = result["columns"][target]
    if info["missing"]:
        findings.append(finding(
            "warning", "target_missing",
            f"目的変数 {target} に欠損が {info['missing']} 件あります。"
            "学習の前にその行を除いてください。", [target]
        ))

    # 分類のクラスの偏り (最も少ないクラスが最も多いクラスの 1/10 未満)
    described = result["target"]
    classes = described.get("classes") or []
    if len(classes) >= 2:
        counts = [item["count"] for item in classes]
        if min(counts) < 0.1 * max(counts):
            findings.append(finding(
                "warning", "class_imbalance",
                f"目的変数 {target} のクラスが偏っています (最多 "
                f"{max(counts)} 件、最少 {min(counts)} 件)。層化して分割し、"
                "評価には accuracy ではなく F1 や AUC を使うことを検討して"
                "ください。", [target]
            ))

    # 目的の列とほぼ同じ情報を持つ列 (リークの疑い)
    findings += leak_findings(described["associations"], target)

    return findings


def leak_findings(associations: list[dict], target: str) -> list[dict]:
    """
    目的の列とほぼ同じ情報を持つ列 (リークの疑い) の気付きを返す関数

    Parameters
    ----------
    associations: list[dict]
        列 (column) と目的の列との関連の強さ (strength) の並び
    target: str
        目的の列

    Returns
    ----------
    findings: list[dict]
        関連の強さが 0.98 以上の列ごとの気付き
    """
    findings = [
        finding(
            "warning", "target_leak",
            f"{item['column']} は目的変数 {target} とほぼ同じ情報を"
            f"持っています (関連の強さ {item['strength']:.2f})。予測の"
            "ときに手に入らない情報 (答えから作った列など) なら、"
            "削除してください。", [item["column"], target]
        )
        for item in associations if item["strength"] >= 0.98
    ]

    return findings


def to_json(value: Any) -> Any:
    """
    numpy の値と NaN を, JSON にできる値に変換する関数

    Parameters
    ----------
    value: Any
        変換する値 (辞書とリストは中も変換)

    Returns
    ----------
    converted: Any
        JSON にできる値 (NaN と無限大は None)
    """
    # 入れ物は中を順に変換
    if isinstance(value, dict):
        return {str(k): to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return None if math.isnan(number) or math.isinf(number) else number
    if isinstance(value, np.bool_):
        return bool(value)
    converted = value

    return converted
