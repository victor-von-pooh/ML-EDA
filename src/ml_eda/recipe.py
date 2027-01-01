import copy
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
import pandas as pd
import yaml

from ml_eda.arraytarget import ARRAY_STEP
from ml_eda.audioprep import whole_number
from ml_eda.itemprep import ITEM_STEPS
from ml_eda.names import param_name, quoted_step, unset_params
from ml_eda.neighbors import NEIGHBOR_STEP, apply_neighbor_rows
from ml_eda.segments import segment_step
from ml_eda.targetprep import TARGET_STEPS
from ml_eda.times import read_times
from ml_eda.tidy import (
    AGGREGATE_HOWS, FILL_UNTILS, apply_aggregate_rows, apply_fill_dates,
    check_shape_steps
)

# レシピの形式のバージョン
FORMAT_VERSION = 1

# タスクの種類
TASKS = (
    "classification", "regression", "forecasting", "anomaly", "uplift",
    "price", "demand", "none"
)

# 分割のしかた
SPLIT_METHODS = (
    "random", "stratified", "time", "group", "group_time",
    "stratified_group", "given", "none"
)

# 分け方の列 (split.method が given) に書ける値と, 分割の名前 (小文字で比べる).
# eval, 評価, holdout は, 検証用の意味のデータとテスト用の意味のデータがあり, 間
# 違えるとテスト用の件で学習の時点を選ぶことになるので読まない
GIVEN_SPLITS = {
    "train": "train", "training": "train", "学習": "train", "学習用": "train",
    "訓練": "train", "訓練用": "train",
    "val": "valid", "valid": "valid", "validation": "valid", "dev": "valid",
    "検証": "valid", "検証用": "valid",
    "test": "test", "testing": "test", "テスト": "test", "テスト用": "test",
}

# 分け方の列に検証用が無いときに, 学習用から検証用に取る取り方を書く分割の鍵と, 取り
# 方の種類と, 取る割合の既定
TRAIN_PART = "from_train"
PART_METHODS = ("random", "group", "time")
PART_RATIO = 0.2

# 目的の列の欠けた行の扱い (落とすか, unlabeled の分割に残すか. normal
# は異常の検知で正常と見なす)
UNLABELED_MODES = ("drop", "keep", "normal")

# 異常の検知の分割のしかた (正常の行を無作為に分ける)
ANOMALY_METHODS = ("random",)

# 効果の見積もりの分割の方法 (処置で層を作る)
UPLIFT_METHODS = ("stratified",)

# 効果の見積もりの結果の種類 (買ったかの 0 と 1 か, 買った額)
OUTCOME_KINDS = ("binary", "amount")

# 行の id の列 (レシピの id) を書けるタスク
ID_TASKS = ("anomaly", "uplift", "price", "demand")

# 価格の最適化の分割のしかた (値段の段で層を作る)
PRICE_METHODS = ("stratified",)

# 価格の最適化だけで書ける鍵 (値段と原価の列)
PRICE_KEYS = ("price", "cost")

# 商品の id の列 (レシピの product) を書けるタスク
PRODUCT_TASKS = ("price", "demand")

# 需要の予測の分割のしかた (発注を決める日の時刻の順)
DEMAND_METHODS = ("time",)

# 需要の予測だけで書ける鍵 (日付と在庫の数の列, 先の期間の日数, 発注を
# 決める日の間隔)
DEMAND_KEYS = ("date", "stock", "horizon", "interval")

# 値段の列を変えられる手順 (列ごとに値を変え, 列の名前を変えない手順)
PRICE_STEPS = ("clip", "log", "standardize", "minmax")

# 手順で変えられず, 落とす drop_columns だけを書ける役割の列 (書き出しには
# 元の値)
FIXED_ROLES = {
    "treatment": "処置の列", "cost": "原価の列", "product": "商品の id の列",
    "stock": "在庫の数の列"
}


@dataclass
class Step:
    # 手順の名前 (レシピの op)
    name: str
    # 当てはめ (学習用のデータから値を学ぶ. 学ばない手順は None)
    fit: Optional[Callable[[pd.DataFrame, dict, dict], dict]]
    # 適用 (当てはめた値を使って表を変える)
    apply: Callable[[pd.DataFrame, dict, dict], pd.DataFrame]
    # 引数の説明 (書いた鍵だけを手順の引数として受け付ける)
    params: dict = field(default_factory=dict)
    # 説明
    description: str = ""
    # 行を増やしたり減らしたりするか (目的の列と並べ直す必要)
    changes_rows: bool = False
    # 省けない引数
    required: tuple = ()


# 手順の登録簿
STEPS: dict[str, Step] = {}

# 手順の引数の他に手順が持つ鍵 (手順の名前と, 当てはめた値)
STEP_KEYS = {"op", "state"}

# 分割に使う日時のコピーの列と, 正解を先へずらす手順 (lead) が書く正解の
# 時刻の列 (処理の間だけ使う)
TIME_COPY = "__time__"
LEAD_TIME = "__lead__"

# 処理の間だけ使う列 (分割, 日時のコピー, 元の行の位置, グループのコピー,
# 正解の時刻)
HIDDEN = ("__split__", TIME_COPY, "__row__", "__group__", LEAD_TIME)

# 正解を先へずらす手順 (lead) の正解の作り方 (horizon 期先の 1 つと, 1 から
# horizon 期先の全て)
LEAD_MODES = ("point", "range")

# 行を絞る手順と条件から列を作る手順の比べ方
COMPARES = ("==", "!=", "<", "<=", ">", ">=", "in", "notna", "isna")

# 日時を分ける手順 (datetime_parts) が作る部分の既定
DATE_PARTS = ("year", "month", "day", "weekday", "hour")

# columns が auto のときに選ぶ列の型 (書いていない手順は数値の列)
WANT = {
    "one_hot": "categorical", "label_encode": "categorical",
    "normalize_text": "categorical",
    "datetime_parts": "datetime",
}


def category_key(value: Any) -> str:
    """
    カテゴリの値を, 型に依らない文字の鍵にする関数

    整数の列に欠損が入ると float になり 1 が 1.0 になるので, 整数の値の
    float は整数の文字にそろえる

    Parameters
    ----------
    value: Any
        値 (欠損でないもの)

    Returns
    ----------
    key: str
        鍵
    """
    # 整数の値の float は整数の文字
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    key = str(value)

    return key


def register_step(step: Step) -> None:
    """
    前処理の手順を登録簿に加える関数

    Parameters
    ----------
    step: Step
        加える手順

    Returns
    ----------
    None
    """
    # 名前で登録
    STEPS[step.name] = step


def describe_steps() -> list[dict]:
    """
    登録した前処理の手順の一覧を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    steps: list[dict]
        名前, 引数の説明, 説明, 当てはめるか の辞書の並び
    """
    # JSON にできる形に変換
    steps = [
        {
            "op": step.name, "params": dict(step.params),
            "description": step.description, "fits": step.fit is not None,
        }
        for step in STEPS.values()
    ]

    return steps


def resolve_columns(
    frame: pd.DataFrame, spec: Any, roles: dict, want: str = "numeric"
) -> list[str]:
    """
    手順の columns (列の名前の並びか auto) を列の名前の並びにする関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    spec: Any
        列の名前の並び, 1 つの名前, auto (目的の列などを除く, want の型の列)
    roles: dict
        列の役割
    want: str = "numeric"
        auto で選ぶ列の型 (numeric, categorical, datetime)

    Returns
    ----------
    names: list[str]
        列の名前の並び

    Raises
    ----------
    ValueError
        無い列を指定した場合と, 処置, 原価, 商品の id の列を指定した場合
    """
    # 名前の指定はそのまま (無い列と, 処置, 原価, 商品の id の列はエラー)
    reserved = {
        roles.get(role)
        for role in ("target", "time", "id", "text", "price", *FIXED_ROLES)
    } | set(roles.get("targets") or [])
    if spec not in (None, "auto"):
        names = [spec] if isinstance(spec, str) else list(spec)
        missing = [name for name in names if name not in frame.columns]
        if missing:
            raise ValueError(f"列がありません: {', '.join(missing)}")
        for role, label in FIXED_ROLES.items():
            fixed = roles.get(role)
            if fixed is not None and fixed in names:
                raise ValueError(
                    f"{label} {fixed} は手順で変えられません (書き出しには"
                    f"元の値を置くため。{quoted_step('drop_columns')}は使える)。"
                )
        return names

    # auto は型で選ぶ
    names = []
    for name in frame.columns:
        # 役割のある列と, 処理の間だけ使う列は除く
        if name in reserved or name in HIDDEN:
            continue
        column = frame[name]
        numeric = pd.api.types.is_numeric_dtype(column) and not (
            pd.api.types.is_bool_dtype(column)
        )
        datetime = pd.api.types.is_datetime64_any_dtype(column)
        if want == "numeric" and numeric:
            names.append(name)
        elif want == "categorical" and not numeric and not datetime:
            names.append(name)
        elif want == "datetime" and datetime:
            names.append(name)

    return names


def fit_impute(frame: pd.DataFrame, params: dict, roles: dict) -> dict:
    """
    欠損を埋める値を学習用のデータから求める関数

    Parameters
    ----------
    frame: pd.DataFrame
        学習用の表
    params: dict
        columns, strategy (mean, median, most_frequent, constant), value
    roles: dict
        列の役割

    Returns
    ----------
    state: dict
        列ごとの埋める値
    """
    # 戦略に合わせて列ごとの値を求める
    strategy = params.get("strategy", "median")
    want = "categorical" if strategy == "most_frequent" else "numeric"
    names = resolve_columns(frame, params.get("columns"), roles, want)
    values = {}
    for name in names:
        column = frame[name]
        if strategy == "constant":
            values[name] = params.get("value", 0)
        elif strategy == "mean":
            values[name] = float(column.mean())
        elif strategy == "median":
            values[name] = float(column.median())
        elif strategy == "most_frequent":
            mode = column.mode()
            values[name] = mode.iloc[0] if len(mode) else None
        else:
            raise ValueError(f"対応していない補完の方法です: {strategy}")
    state = {"values": to_plain(values)}

    return state


def apply_impute(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    欠損を当てはめた値で埋める関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        indicator (欠損したことを表す列を足すか)
    state: dict
        列ごとの埋める値

    Returns
    ----------
    result: pd.DataFrame
        埋めた表
    """
    # 欠損の目印の列を足してから埋める
    result = frame.copy()
    for name, value in state["values"].items():
        if params.get("indicator"):
            result[f"{name}_missing"] = result[name].isna().astype(int)
        result[name] = result[name].fillna(value)

    return result


def fit_scale(frame: pd.DataFrame, params: dict, roles: dict) -> dict:
    """
    標準化か最小と最大の正規化の値を学習用のデータから求める関数

    Parameters
    ----------
    frame: pd.DataFrame
        学習用の表
    params: dict
        columns, method (standard か minmax)
    roles: dict
        列の役割

    Returns
    ----------
    state: dict
        列ごとの引く値と割る値 (standard は平均と標準偏差, minmax は最小値と, 最大値との差)
    """
    # 列ごとに引く値と割る値
    names = resolve_columns(frame, params.get("columns"), roles)
    method = params.get("method", "standard")
    values = {}
    for name in names:
        column = frame[name].astype(float)
        if method == "standard":
            center, scale = float(column.mean()), float(column.std())
        else:
            center = float(column.min())
            scale = float(column.max()) - center
        values[name] = [center, scale if scale and scale > 0 else 1.0]
    state = {"values": values}

    return state


def apply_scale(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    当てはめた引く値と割る値で列を変換する関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        使わない
    state: dict
        列ごとの引く値と割る値 (standard は平均と標準偏差, minmax は最小値と, 最大値との差)

    Returns
    ----------
    result: pd.DataFrame
        変換した表
    """
    # 中心を引いて幅で割る
    result = frame.copy()
    for name, (center, scale) in state["values"].items():
        result[name] = (result[name].astype(float) - center) / scale

    return result


def as_text(column: pd.Series) -> pd.Series:
    """
    列の値を文字にする関数 (欠損は欠損のまま)

    pandas 2 の astype(str) は欠損を「nan」や「None」の文字にし, pandas 3 は
    欠損のまま残す. どちらでも同じ結果になるように, 欠損を残す

    Parameters
    ----------
    column: pd.Series
        列

    Returns
    ----------
    text: pd.Series
        文字の列
    """
    text = column.astype(str)
    text = text.where(column.notna())

    return text


def fit_one_hot(frame: pd.DataFrame, params: dict, roles: dict) -> dict:
    """
    ワンホットにするカテゴリを学習用のデータから求める関数

    Parameters
    ----------
    frame: pd.DataFrame
        学習用の表
    params: dict
        columns, max_categories (多い場合は頻度の上位だけ, 残りは other)
    roles: dict
        列の役割

    Returns
    ----------
    state: dict
        列ごとのカテゴリの並び
    """
    # 列ごとに頻度の上位のカテゴリ (欠損はカテゴリにしない). value_counts の
    # 並べ替えは, 件数が同じカテゴリの順が pandas のバージョンで変わるので
    # 使わない
    names = resolve_columns(frame, params.get("columns"), roles, "categorical")
    limit = int(params.get("max_categories", 20))
    categories = {
        name: [
            str(value) for value in frame[name].dropna().map(category_key)
            .value_counts(sort=False).sort_values(
                ascending=False, kind="stable"
            ).index[:limit]
        ]
        for name in names
    }
    state = {"categories": categories}

    return state


def apply_one_hot(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    カテゴリの列を 0 と 1 の列に置き換える関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        使わない
    state: dict
        列ごとのカテゴリの並び

    Returns
    ----------
    result: pd.DataFrame
        置き換えた表 (学習用に無かった値は全て 0)
    """
    # カテゴリごとの列を作り, 元の列を落とす (欠損は全て 0)
    result = frame.copy()
    for name, categories in state["categories"].items():
        values = result[name].map(
            lambda v: category_key(v) if pd.notna(v) else None
        )
        for category in categories:
            result[f"{name}={category}"] = (values == category).astype(int)
        result = result.drop(columns=[name])

    return result


def fit_label_encode(frame: pd.DataFrame, params: dict, roles: dict) -> dict:
    """
    カテゴリに付ける番号を決める関数

    番号を学習用のデータから決めると, 行の少ないカテゴリが検証用だけに入ったとき
    に, 番号が付かず, ほかのカテゴリの番号もずれる. 番号とカテゴリの組を先に決め
    ておくときは, categories に並びを書く

    Parameters
    ----------
    frame: pd.DataFrame
        学習用の表
    params: dict
        columns と, categories (番号を 0 から付けるカテゴリの並び. どの列にも同じ
        並びを使う. 省略すると, 列ごとに学習用のデータの値を文字の順に並べる)
    roles: dict
        列の役割

    Returns
    ----------
    state: dict
        列ごとのカテゴリの並び (並びの位置が番号)

    Raises
    ----------
    ValueError
        categories が並びでない場合, 同じカテゴリが 2 回ある場合, 学習用のデータの
        値が categories に無い場合
    """
    # 値の並びを決める
    names = resolve_columns(frame, params.get("columns"), roles, "categorical")
    categories = {
        name: sorted(frame[name].dropna().map(category_key).unique().tolist())
        for name in names
    }
    if params.get("categories") is not None:
        listed = listed_categories(params["categories"])
        for name, values in categories.items():
            absent = [value for value in values if value not in listed]
            if absent:
                raise ValueError(
                    f"列 {name} に、「{param_name('categories')}」に無い値があ"
                    f"ります ({'、'.join(absent[:3])})。値を足すか、先に"
                    f"{quoted_step('filter_rows')}でその行を除いてください。"
                )
        categories = {name: listed for name in names}
    state = {"categories": categories}

    return state


def listed_categories(values: Any) -> list[str]:
    """
    label_encode の categories を, カテゴリの鍵の並びにする関数

    Parameters
    ----------
    values: Any
        カテゴリの並び

    Returns
    ----------
    listed: list[str]
        category_key の並び

    Raises
    ----------
    ValueError
        1 つ以上の値の並びでない場合と, 同じカテゴリが 2 回ある場合
    """
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(
            f"{quoted_step('label_encode')}の「{param_name('categories')}」には"
            "、番号を付けるカテゴリを並べて書いてください。例: [晴れ, 雨]"
        )
    listed = [category_key(value) for value in values]
    twice = [value for value in dict.fromkeys(listed)
             if listed.count(value) > 1]
    if twice:
        raise ValueError(
            f"{quoted_step('label_encode')}の「{param_name('categories')}」に、"
            f"同じ値が 2 回以上あります ({'、'.join(twice[:3])})。1 つずつにして"
            "ください。"
        )

    return listed


def apply_label_encode(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    カテゴリの列を番号に置き換える関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        使わない
    state: dict
        列ごとのカテゴリの並び

    Returns
    ----------
    result: pd.DataFrame
        置き換えた表 (並びに無い値と欠損は -1)
    """
    # 並びの位置を番号にする
    result = frame.copy()
    for name, categories in state["categories"].items():
        index = {value: number for number, value in enumerate(categories)}
        result[name] = result[name].map(
            lambda v: index.get(category_key(v), -1) if pd.notna(v) else -1
        ).astype(int)

    return result


def fit_clip(frame: pd.DataFrame, params: dict, roles: dict) -> dict:
    """
    外れ値を切り詰める境界を学習用のデータから求める関数

    Parameters
    ----------
    frame: pd.DataFrame
        学習用の表
    params: dict
        columns, factor (四分位範囲の何倍の外を切るか, 既定 1.5)
    roles: dict
        列の役割

    Returns
    ----------
    state: dict
        列ごとの下限と上限
    """
    # 四分位範囲から境界を求める
    names = resolve_columns(frame, params.get("columns"), roles)
    factor = float(params.get("factor", 1.5))
    bounds = {}
    for name in names:
        q1, q3 = frame[name].astype(float).quantile([0.25, 0.75])
        iqr = float(q3 - q1)
        bounds[name] = [float(q1) - factor * iqr, float(q3) + factor * iqr]
    state = {"bounds": bounds}

    return state


def apply_clip(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    当てはめた境界で値を切り詰める関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        使わない
    state: dict
        列ごとの下限と上限

    Returns
    ----------
    result: pd.DataFrame
        切り詰めた表
    """
    # 下限と上限の間に収める
    result = frame.copy()
    for name, (low, high) in state["bounds"].items():
        result[name] = result[name].astype(float).clip(low, high)

    return result


def apply_drop_columns(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    列を落とす関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        columns (削除する列の名前の並び)
    state: dict
        使わない

    Returns
    ----------
    result: pd.DataFrame
        列を落とした表
    """
    # 無い列はエラー
    names = resolve_columns(frame, params.get("columns", []), {})
    result = frame.drop(columns=names)

    return result


def apply_drop_missing(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    欠損のある行を削除する関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        columns (見る列, 省略すると全ての列)
    state: dict
        使わない

    Returns
    ----------
    result: pd.DataFrame
        行を落とした表
    """
    # 指定の列 (省略するとグループのコピーを除く全ての列) に欠損がある行の
    # 削除 (グループのコピーは落とした列の欠損を残すので見ない. 時刻のコピーは
    # 見る)
    columns = params.get("columns")
    subset = [c for c in frame.columns if c != "__group__"] if columns in (
        None, "auto"
    ) else (
        [columns] if isinstance(columns, str) else list(columns)
    )
    result = frame.dropna(subset=subset)

    return result


def apply_drop_duplicates(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    全く同じ行を落とす関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        columns (比べる列の名前の並び. 省略すると全ての列)
    state: dict
        使わない

    Returns
    ----------
    result: pd.DataFrame
        重複を落とした表

    Raises
    ----------
    ValueError
        無い列を指定した場合
    """
    # 処理の間だけ使う列を除いて比べ, 最初の行だけを残す
    columns = params.get("columns")
    if columns in (None, "auto", []):
        subset = [c for c in frame.columns if c not in HIDDEN]
    else:
        subset = [columns] if isinstance(columns, str) else list(columns)
        missing = [c for c in subset if c not in frame.columns]
        if missing:
            raise ValueError(f"列がありません: {', '.join(missing)}")
    result = frame.drop_duplicates(subset=subset)

    return result


def normal_text(value: str, lowercase: bool = False) -> str:
    """
    文字の表記のゆれをそろえる関数

    Parameters
    ----------
    value: str
        文字
    lowercase: bool = False
        小文字にするか

    Returns
    ----------
    text: str
        NFKC で全角の英数字と半角のかなをそろえ, 前後の空白を除いた文字
    """
    text = unicodedata.normalize("NFKC", value).strip()
    if lowercase:
        text = text.lower()

    return text


def apply_normalize_text(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    文字の列の表記のゆれ (全角と半角, 前後の空白, 大文字と小文字) を
    そろえる関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        columns, lowercase (小文字にするか, 既定 False)
    state: dict
        使わない

    Returns
    ----------
    result: pd.DataFrame
        そろえた表 (欠損はそのまま. 文字の型は保つ)

    Raises
    ----------
    ValueError
        数値か日時の列を指定した場合
    """
    # 欠損以外の値の表記をそろえる
    result = frame.copy()
    lower = bool(params.get("lowercase", False))
    for name in params["columns"]:
        column = result[name]
        if pd.api.types.is_numeric_dtype(column) or (
            pd.api.types.is_datetime64_any_dtype(column)
        ):
            raise ValueError(f"{name} は文字の列ではありません。")
        result[name] = column.map(
            lambda v: v if pd.isna(v) else normal_text(str(v), lower)
        ).astype(column.dtype if pd.api.types.is_string_dtype(column)
                 and not pd.api.types.is_object_dtype(column) else object)

    return result


def apply_filter_rows(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    条件に合う行だけを残す関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        column, compare (==, !=, <, <=, >, >=, in, notna, isna), value
    state: dict
        使わない

    Returns
    ----------
    result: pd.DataFrame
        絞った表
    """
    # 任意の式は評価せず, 決まった比較だけを使う
    matched = compare_rows(
        frame[params["column"]], params.get("compare", "=="),
        params.get("value")
    )
    result = frame[matched]

    return result


def compare_rows(column: pd.Series, op: str, value: Any) -> pd.Series:
    """
    列の値を決まった比べ方で比べた, 行ごとの真偽値を返す関数

    Parameters
    ----------
    column: pd.Series
        比べる列
    op: str
        比べ方 (COMPARES のどれか)
    value: Any
        比べる値 (in は値の並び, notna と isna は使わない)

    Returns
    ----------
    matched: pd.Series
        合う行が True (欠損の値は notna と isna の他は False)

    Raises
    ----------
    ValueError
        知らない比べ方の場合
    """
    # 任意の式は評価せず, 決まった比較だけを使う
    comparisons = {
        "==": lambda: column == value, "!=": lambda: column != value,
        "<": lambda: column < value, "<=": lambda: column <= value,
        ">": lambda: column > value, ">=": lambda: column >= value,
        "in": lambda: column.isin(value or []),
        "notna": lambda: column.notna(), "isna": lambda: column.isna(),
    }
    if op not in COMPARES:
        raise ValueError(f"対応していない比較です: {op}")
    matched = comparisons[op]()

    return matched


def apply_condition(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    列の値を比べ, 合う行と合わない行を決まった値にした列を作る関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        column, compare (filter_rows と同じ), value, name (作る列の名前.
        省くと column を書き換える), positive (合う行の値. 既定 1),
        negative (合わない行の値. 既定 0)
    state: dict
        使わない

    Returns
    ----------
    result: pd.DataFrame
        列を作った表 (元の値が欠損の行は欠損. notna と isna を除く)

    Raises
    ----------
    ValueError
        列が無い場合と, 知らない比べ方の場合
    """
    # 比べた結果を 2 つの値にし, 元の値が分からない行は欠損のまま
    name = params["column"]
    if name not in frame.columns:
        raise ValueError(f"列がありません: {name}")
    op = params.get("compare", "==")
    column = frame[name]
    matched = compare_rows(column, op, params.get("value"))
    values = pd.Series(
        np.where(matched.to_numpy(dtype=bool), params.get("positive", 1),
                 params.get("negative", 0)),
        index=frame.index, dtype=object
    )
    if op not in ("notna", "isna"):
        values[column.isna()] = np.nan
    result = frame.copy()
    result[params.get("name") or name] = values.infer_objects()

    return result


def apply_log(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    列の値を log(1 + x) にする関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        columns
    state: dict
        使わない

    Returns
    ----------
    result: pd.DataFrame
        変換した表

    Raises
    ----------
    ValueError
        負の値がある場合
    """
    # 負の値は log1p にできない
    result = frame.copy()
    for name in resolve_columns(frame, params.get("columns"), {}):
        values = result[name].astype(float)
        if (values < 0).any():
            raise ValueError(f"{name} に負の値があるので対数を取れません。")
        result[name] = np.log1p(values)

    return result


def apply_cast(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    列の型を変える関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        columns, to (float, int, str, category, datetime), format (日時の読み方.
        to が datetime のときだけ. 書かなければ, 初めの値から pandas が決める)
    state: dict
        使わない

    Returns
    ----------
    result: pd.DataFrame
        変換した表
    """
    # 決まった型だけに変える
    result = frame.copy()
    to, form = params.get("to", "float"), params.get("format")
    if form and to != "datetime":
        raise ValueError(
            "日時の書き方 (format) は、変換後の型が datetime のときだけ書けます。"
        )
    for name in resolve_columns(frame, params.get("columns"), {}):
        if to == "datetime" and form:
            result[name] = read_times(result[name], str(form), name)
        elif to == "datetime":
            result[name] = pd.to_datetime(result[name], errors="coerce")
        elif to == "int" and result[name].isna().any():
            # 欠損を持てる整数の型
            result[name] = result[name].astype("Int64")
        elif to == "str":
            result[name] = as_text(result[name])
        elif to in ("float", "int", "category"):
            result[name] = result[name].astype(to)
        else:
            raise ValueError(f"対応していない型です: {to}")

    return result


def apply_datetime_parts(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    日時の列を年, 月, 日, 曜日, 時の列に分ける関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        columns, parts (year, month, day, weekday, hour の並び),
        drop (元の列を削除するか, 既定 true)
    state: dict
        使わない

    Returns
    ----------
    result: pd.DataFrame
        列を足した表
    """
    # 日時の列ごとに部分の列を足す
    result = frame.copy()
    parts = params.get("parts", DATE_PARTS)
    names = resolve_columns(frame, params.get("columns"), {}, "datetime")
    for name in names:
        values = pd.to_datetime(result[name])
        for part in parts:
            attribute = "day_of_week" if part == "weekday" else part
            result[f"{name}_{part}"] = getattr(values.dt, attribute)
        if params.get("drop", True):
            result = result.drop(columns=[name])

    return result


def apply_lag(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    時系列の列を過去にずらした列と移動平均の列を足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        時刻の順に並んだ表
    params: dict
        columns, lags (ずらし幅の並び), windows (移動平均の幅の並び),
        gap (移動平均をいくつ前から始めるか. 既定 1),
        by (系列を分ける列の並び. 店ごとの売上のように, 複数の系列が同じ
        時刻に並ぶ場合は, 系列ごとにずらす), time と freq と match (時刻で
        ずらす場合. apply_time_lag)
    state: dict
        使わない

    Returns
    ----------
    result: pd.DataFrame
        列を足した表 (始めの行は欠損になる. 時刻でずらす場合の移動平均は,
        期間にある値だけの平均で, 値が 1 つでもあれば欠損にならない)

    Raises
    ----------
    ValueError
        系列を分ける列が無い場合
    """
    # 未来の値を使わないように, 過去だけを見る (系列ごと)
    result = frame.copy()
    by = params.get("by") or []
    by = [by] if isinstance(by, str) else list(by)
    missing = [name for name in by if name not in frame.columns]
    if missing:
        raise ValueError(f"系列を分ける列がありません: {', '.join(missing)}")
    gap = window_gap(params)
    if params.get("time"):
        return apply_time_lag(result, params, by)
    for name in resolve_columns(frame, params.get("columns"), {}):
        if name in by:
            continue
        column = result[name]
        groups = column.groupby(
            [result[b] for b in by], dropna=False
        ) if by else None
        for lag in params.get("lags", [1]):
            result[f"{name}_lag{lag}"] = (
                groups.shift(int(lag)) if groups is not None
                else column.shift(int(lag))
            )
        for window in params.get("windows", []):
            mean = (
                groups.transform(
                    lambda s, w=int(window), g=gap: s.shift(g).rolling(
                        w
                    ).mean()
                ) if groups is not None
                else column.shift(gap).rolling(int(window)).mean()
            )
            result[mean_name(name, window, gap)] = mean

    return result


def window_gap(params: dict) -> int:
    """
    移動平均をいくつ前から始めるか (gap) を確かめて返す関数

    Parameters
    ----------
    params: dict
        lag の手順の引数

    Returns
    ----------
    gap: int
        1 以上の整数 (既定 1. 1 なら 1 つ前から)

    Raises
    ----------
    ValueError
        1 以上の整数でない場合
    """
    # 1 以上の整数の確認 (真偽値は除く)
    value = params.get("gap", 1)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"gap は 1 以上の整数にしてください: {value}")
    gap = value

    return gap


def mean_name(name: str, window: Any, gap: int) -> str:
    """
    移動平均の列の名前を作る関数

    Parameters
    ----------
    name: str
        元の列の名前
    window: Any
        移動平均の幅
    gap: int
        いくつ前から始めるか

    Returns
    ----------
    column: str
        <列>_mean<幅> (gap が 1 でなければ <列>_mean<幅>_gap<gap>)
    """
    # gap が 1 なら gap の付かない名前
    column = f"{name}_mean{window}" + (f"_gap{gap}" if gap != 1 else "")

    return column


def window_means(
    rows: pd.DataFrame, base: pd.DataFrame, keys: list, time_key: str,
    columns: list, shift: pd.Timedelta, span: pd.Timedelta
) -> dict[str, np.ndarray]:
    """
    行ごとに, [時刻 - shift - span, 時刻 - shift) にある値の平均を求める
    関数

    Parameters
    ----------
    rows: pd.DataFrame
        時刻の順に並べた, 系列の鍵と時刻と値の表
    base: pd.DataFrame
        求める行の系列の鍵と時刻 (元の表の並び)
    keys: list
        系列の鍵の列 (無ければ空)
    time_key: str
        時刻の列
    columns: list
        平均を求める列
    shift: pd.Timedelta
        ウィンドウの終わりを前にずらす長さ
    span: pd.Timedelta
        ウィンドウの長さ

    Returns
    ----------
    means: dict[str, np.ndarray]
        列ごとの, 元の表の並びの平均 (ウィンドウに値が無ければ欠損)
    """
    # 系列ごとの累積和と値の数 (同じ時刻の行は全て入る)
    ordered = rows.reset_index(drop=True)
    totals = ordered[keys + [time_key]].copy()
    grouped = ordered.groupby(keys, dropna=False) if keys else None
    for name in columns:
        filled = ordered[name].fillna(0.0).astype(float)
        counted = ordered[name].notna().astype(float)
        totals[f"{name}__sum"] = (
            filled.groupby([ordered[k] for k in keys]).cumsum()
            if grouped is not None else filled.cumsum()
        )
        totals[f"{name}__count"] = (
            counted.groupby([ordered[k] for k in keys]).cumsum()
            if grouped is not None else counted.cumsum()
        )

    # ウィンドウの両端より前の累積 (端の時刻ちょうどは含めない)
    edges = {}
    for edge, offset in (("hi", shift), ("lo", shift + span)):
        query = base[keys].copy()
        query["__at"] = base[time_key] - offset
        query["__row"] = np.arange(len(base))
        found = pd.merge_asof(
            query.dropna(subset=["__at"]).sort_values("__at"),
            totals, left_on="__at", right_on=time_key, by=keys or None,
            direction="backward", allow_exact_matches=False
        ).set_index("__row")
        edges[edge] = found.reindex(np.arange(len(base)))
    means = {}
    for name in columns:
        total = (edges["hi"][f"{name}__sum"].fillna(0.0)
                 - edges["lo"][f"{name}__sum"].fillna(0.0))
        count = (edges["hi"][f"{name}__count"].fillna(0.0)
                 - edges["lo"][f"{name}__count"].fillna(0.0))
        valid = (count > 0) & base[time_key].notna().to_numpy()
        means[name] = np.where(valid, total / count.where(count > 0), np.nan)

    return means


def time_steps(
    frame: pd.DataFrame, params: dict
) -> tuple[pd.Series, pd.Timedelta]:
    """
    時刻でずらす手順の, 時刻の列の値と 1 つ分の間隔を読む関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    params: dict
        time (時刻の列), freq (1 つ分の間隔. 1D, 1h など. 既定 1D)

    Returns
    ----------
    times: pd.Series
        行ごとの時刻 (読めない値は欠損)
    step: pd.Timedelta
        1 つ分の間隔

    Raises
    ----------
    ValueError
        時刻の列が無い, 日時でない, freq が読めない場合
    """
    # 時刻の列と間隔の確認
    time = str(params["time"])
    if time not in frame.columns:
        raise ValueError(f"時刻の列がありません: {time}")
    column = frame[time]
    times = column if pd.api.types.is_datetime64_any_dtype(column) else (
        pd.to_datetime(column, errors="coerce", format="mixed")
    )
    if times.notna().sum() == 0:
        raise ValueError(f"{time} は日時の列ではありません。")
    try:
        step = pd.to_timedelta(params.get("freq", "1D"))
    except ValueError as error:
        raise ValueError(
            f"freq を間隔として読めません: {params.get('freq')} "
            "(1D, 1h, 30min など。月や年のような長さの変わる間隔は不可)。"
        ) from error
    if pd.isna(step) or step <= pd.Timedelta(0):
        raise ValueError("freq は正の間隔 (1D, 1h など) にしてください。")

    # 日時の細かさ (秒, ミリ秒など) が違う時刻どうしは突き合わせられないので,
    # 間隔を足した後の細かさにそろえる (型だけを見るので, 値は足さない)
    times = times.astype((times.iloc[:0] + step).dtype)

    return times, step


def lead_horizon(params: dict) -> int:
    """
    正解を先へずらす手順 (lead) の horizon を確かめて返す関数

    Parameters
    ----------
    params: dict
        horizon (1 以上の整数)

    Returns
    ----------
    horizon: int
        何期先か

    Raises
    ----------
    ValueError
        horizon が無いか, 1 以上の整数でない場合
    """
    # 真偽値と小数と 0 以下は不可
    horizon = params.get("horizon")
    if not isinstance(horizon, (int, np.integer)) or isinstance(
        horizon, bool
    ) or horizon < 1:
        raise ValueError(
            f"lead の horizon は 1 以上の整数にしてください: {horizon}"
        )

    return int(horizon)


def ahead_values(
    frame: pd.DataFrame, params: dict, by: list, names: list,
    shifts: list
) -> dict:
    """
    列の値を, 同じ系列の何期先の値にずらす関数

    Parameters
    ----------
    frame: pd.DataFrame
        表 (行でずらす場合は時刻の順に並んだ表)
    params: dict
        time と freq (時刻でずらす場合. 省くと行でずらす)
    by: list
        系列を分ける列の並び
    names: list
        ずらす列の名前の並び
    shifts: list
        何期先かの並び

    Returns
    ----------
    values: dict
        何期先かから, ずらした列の表 (行は frame と同じ. 先の値が無ければ
        欠損)
    """
    # 行でずらす場合は系列ごとに行の位置で
    values = {}
    if not params.get("time"):
        groups = frame[names].groupby(
            [frame[b] for b in by], dropna=False
        ) if by else None
        for shift in shifts:
            values[shift] = (
                groups.shift(-shift) if groups is not None
                else frame[names].shift(-shift)
            )
        return values

    # 時刻でずらす場合は, shift × freq 後の時刻の同じ系列の行 (無ければ
    # 欠損. 系列と時刻が重なる行は後の行)
    times, step = time_steps(frame, params)
    keys = [f"__lead_by{k}" for k in range(len(by))]
    base = pd.DataFrame(
        {key: as_text(frame[name]).to_numpy() for key, name in zip(
            keys, by
        )}
    )
    base["__lead_at"] = times.to_numpy()
    known = pd.concat(
        [base, frame[names].reset_index(drop=True)], axis=1
    ).dropna(subset=["__lead_at"]).drop_duplicates(
        keys + ["__lead_at"], keep="last"
    )
    for shift in shifts:
        wanted = base.copy()
        wanted["__lead_at"] = base["__lead_at"] + step * shift
        found = wanted.merge(known, on=keys + ["__lead_at"], how="left")
        values[shift] = found[names].set_axis(frame.index)

    return values


def apply_lead(
    frame: pd.DataFrame, params: dict, state: dict
) -> pd.DataFrame:
    """
    目的の列を, 同じ系列の何期先の値 (正解) にずらす関数

    Parameters
    ----------
    frame: pd.DataFrame
        表 (行でずらす場合は時刻の順に並んだ表)
    params: dict
        column (目的の列. 前処理が目的変数を入れる), horizon (何期先か),
        mode (point は horizon 期先の 1 つで目的の列を置き換え, range は
        1 から horizon 期先を <列>_lead<k> の列にする. 既定 point),
        by (系列を分ける列の並び), time と freq (時刻でずらす場合),
        others (他の正解の列. point で同じくずらす. 前処理が入れる)
    state: dict
        使わない

    Returns
    ----------
    result: pd.DataFrame
        ずらした表 (先の値が無い行は削除. 分割に使う日時のコピーがあれば,
        正解の時刻を LEAD_TIME の列に書く)

    Raises
    ----------
    ValueError
        目的の列か系列を分ける列が無い場合, horizon と mode が違う場合,
        行が残らない場合
    """
    # 引数と列の確認
    name = params.get("column")
    if not name or name not in frame.columns:
        raise ValueError(f"目的変数がありません: {name}")
    horizon = lead_horizon(params)
    mode = params.get("mode", "point")
    if mode not in LEAD_MODES:
        raise ValueError(
            f"lead の mode は point か range にしてください: {mode}"
        )
    by = params.get("by") or []
    by = [by] if isinstance(by, str) else list(by)
    missing = [b for b in by if b not in frame.columns]
    if missing:
        raise ValueError(f"系列を分ける列がありません: {', '.join(missing)}")

    # 先の値 (point は他の正解の列も. 分割に使う日時のコピーがあれば,
    # 正解の時刻も)
    others = list(params.get("others") or []) if mode == "point" else []
    missing = [other for other in others if other not in frame.columns]
    if missing:
        raise ValueError(f"正解の列がありません: {', '.join(missing)}")
    names = [name, *others] + (
        [TIME_COPY] if TIME_COPY in frame.columns else []
    )
    shifts = [horizon] if mode == "point" else list(range(1, horizon + 1))
    ahead = ahead_values(frame, params, by, names, shifts)
    result = frame.copy()
    if mode == "point":
        labels = [name, *others]
        for label in labels:
            result[label] = ahead[horizon][label]
    else:
        labels = [f"{name}_lead{shift}" for shift in shifts]
        for shift, label in zip(shifts, labels):
            result[label] = ahead[shift][name]
    if TIME_COPY in frame.columns:
        result[LEAD_TIME] = ahead[horizon][TIME_COPY]

    # 先の値が無い行 (各系列の最後の行など) は削除
    result = result[result[labels].notna().all(axis=1)]
    if result.empty:
        raise ValueError(
            f"{horizon} 期先の値が分かる行がありません。記録の長さと "
            "horizon を確かめてください。"
        )

    return result


def apply_time_lag(
    frame: pd.DataFrame, params: dict, by: list
) -> pd.DataFrame:
    """
    時系列の列を, 行ではなく時刻でずらした列と移動平均の列を足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        表 (並びは問わない. 返す表は元の並び)
    params: dict
        columns, lags, windows, gap, time (時刻の列), freq (1 つ分の間隔.
        1D, 1h など), match (previous はその時刻が無ければそれより前で
        最も近い値, exact は無ければ欠損. 既定 previous)
    by: list
        系列を分ける列の並び

    Returns
    ----------
    result: pd.DataFrame
        列を足した表

    Raises
    ----------
    ValueError
        時刻の列が無い, 日時でない, freq が読めない場合
    """
    # 時刻の列と間隔の確認
    time = str(params["time"])
    times, step = time_steps(frame, params)
    match = params.get("match", "previous")
    if match not in ("previous", "exact"):
        raise ValueError(f"match は previous か exact にしてください: {match}")

    # 過去の値の表 (系列と時刻ごとに 1 つ. 重なれば後の行) と, 探す側の表
    result = frame.copy()
    # 内部の列の名前 (表の列と重ならない名前)
    taken = {str(name) for name in frame.columns}

    def fresh(name: str) -> str:
        while name in taken:
            name = f"_{name}"
        taken.add(name)
        return name

    time_key, row_key = fresh("__time"), fresh("__row")
    keys = [fresh(f"__by{k}") for k in range(len(by))]
    base = pd.DataFrame(
        {key: as_text(frame[name]).to_numpy() for key, name in zip(
            keys, by
        )}, index=frame.index
    )
    base[time_key] = times
    columns = [
        name for name in resolve_columns(frame, params.get("columns"), {})
        if name not in by and name != time
    ]
    text = [
        name for name in columns
        if not pd.api.types.is_numeric_dtype(frame[name])
    ]
    if text:
        raise ValueError(
            f"時刻でずらす列は数値にしてください: {', '.join(text)}"
        )
    rows = pd.concat([base, frame[columns]], axis=1).dropna(
        subset=[time_key]
    ).sort_values(time_key, kind="stable")
    known = rows.drop_duplicates(keys + [time_key], keep="last")
    for lag in params.get("lags", [1]):
        wanted = base.copy()
        wanted[time_key] = base[time_key] - step * int(lag)
        wanted[row_key] = np.arange(len(base))
        found = pd.merge_asof(
            wanted.dropna(subset=[time_key]).sort_values(time_key),
            known, on=time_key, by=keys or None, direction="backward",
            tolerance=pd.Timedelta(0) if match == "exact" else None
        ).set_index(row_key)
        for name in columns:
            values = np.full(len(base), np.nan)
            values[found.index.to_numpy()] = found[name].to_numpy(
                dtype=float, na_value=np.nan
            )
            result[f"{name}_lag{lag}"] = values

    # 移動平均は w × freq 前からその時刻の前まで (その時刻は含めない. 同じ
    # 時刻の行は全て平均に入れ, 期間にある値だけの平均). gap が g なら, ウィンドウを
    # (g - 1) × freq だけ前にずらし, 累積和でウィンドウの平均を直接求める (ずらした
    # 時刻に行が無い休みの日も, ウィンドウに値があれば平均を出す)
    gap = window_gap(params)
    positions = base.assign(**{row_key: np.arange(len(base))})
    for window in params.get("windows", []):
        span = step * int(window)
        if gap > 1:
            means = window_means(rows, base, keys, time_key, columns,
                                 step * (gap - 1), span)
            for name in columns:
                result[mean_name(name, window, gap)] = means[name]
            continue
        indexed = rows.set_index(time_key)
        rolled = (
            indexed.groupby(keys, dropna=False)[columns] if keys
            else indexed[columns]
        ).rolling(span, closed="left").mean().reset_index()
        rolled = rolled.drop_duplicates(keys + [time_key], keep="last")
        merged = positions.merge(rolled, on=keys + [time_key], how="inner")
        for name in columns:
            values = np.full(len(base), np.nan)
            values[merged[row_key].to_numpy()] = merged[name].to_numpy(
                dtype=float, na_value=np.nan
            )
            result[mean_name(name, window, gap)] = values

    return result


def register_builtin_steps() -> None:
    """
    組み込みの前処理の手順を登録する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 表を整える手順 (手順の先頭にだけ置ける)
    columns = "列の名前の並び (auto で型から選ぶ)"
    register_step(Step(
        "aggregate_rows", None, apply_aggregate_rows,
        {"by": "まとめる列の並び (値が同じ行を 1 行にまとめる)",
         "columns": "集計する列の名前の並び",
         "how": f"{'、'.join(AGGREGATE_HOWS)} のどれか (合計、平均、最大、"
                "最小、欠損でない値の数)。既定 sum",
         "time": "時刻を切り捨てて日ごとにまとめる日時の列 (まとめる列の"
                 "どれか。省略すると値のまま)"},
        "まとめる列の値が同じ行を 1 行にまとめ、集計する列を集計する (同じ"
        "商品の同じ日の行の販売数を足すなど)。手順の先頭に置く",
        changes_rows=True
    ))
    register_step(Step(
        "fill_dates", None, apply_fill_dates,
        {"by": "系列を分ける列の並び (商品ごとなど。省略すると 1 つの系列)",
         "time": "日付の列",
         "columns": "0 で埋める数の列の名前の並び",
         "until": f"{' か '.join(FILL_UNTILS)}。series (既定) は系列ごとの"
                  "最後の日まで、all は全ての系列の最後の日まで埋める"},
        "系列ごとに記録の無い日の行を足し、選んだ列を 0 にする (他の列は"
        "前の日の値)。売れなかった日だと分かるときだけ使う。手順の先頭に"
        "置く", changes_rows=True
    ))

    # 列と行の手順
    register_step(Step(
        "drop_columns", None, apply_drop_columns,
        {"columns": "削除する列の名前の並び"}, "列を削除する",
        required=("columns",)
    ))
    register_step(Step(
        "drop_missing", None, apply_drop_missing,
        {"columns": "見る列 (省略すると全て)"}, "欠損のある行を削除する",
        changes_rows=True
    ))
    register_step(Step(
        "drop_duplicates", None, apply_drop_duplicates,
        {"columns": "比べる列の名前の並び (省略すると全ての列)"},
        "同じ行 (比べる列の値が同じ行) を削除する", changes_rows=True
    ))
    register_step(Step(
        "normalize_text", None, apply_normalize_text,
        {"columns": columns, "lowercase": "小文字にするか (既定 false)"},
        "表記のゆれ (全角と半角、前後の空白) をそろえる (NFKC)"
    ))
    register_step(Step(
        "filter_rows", None, apply_filter_rows,
        {"column": "列",
         "compare": "==, !=, <, <=, >, >=, in, notna, isna",
         "value": "比べる値"}, "条件に合う行だけを残す", changes_rows=True,
        required=("column",)
    ))
    register_step(Step(
        "cast", None, apply_cast,
        {"columns": columns, "to": "float, int, str, category, datetime",
         "format": "ISO8601 (年が先の書き方) か、%d/%m/%Y %H:%M のような書式 "
                   "(変換後の型が datetime のとき。書かなければ、初めの値から決"
                   "める)"},
        "列の型を変える"
    ))

    # 値を変える手順 (学習用のデータで当てはめるもの)
    register_step(Step(
        "impute", fit_impute, apply_impute,
        {"columns": columns,
         "strategy": "mean (平均)、median (中央値)、most_frequent (最頻値)、"
                     "constant (決めた値)",
         "value": "埋める値 (埋め方が constant (決めた値) のとき)",
         "indicator": "欠損を示す列を加えるか"},
        "欠損を埋める"
    ))
    register_step(Step(
        "clip", fit_clip, apply_clip,
        {"columns": columns, "factor": "四分位範囲の何倍の外を切るか"},
        "外れ値を切り詰める"
    ))
    register_step(Step(
        "log", None, apply_log, {"columns": columns},
        "log(1 + x) にする (偏った分布を整える)"
    ))
    register_step(Step(
        "standardize", fit_scale, apply_scale,
        {"columns": columns}, "平均 0、標準偏差 1 にする"
    ))
    register_step(Step(
        "minmax", lambda f, p, r: fit_scale(f, {**p, "method": "minmax"}, r),
        apply_scale, {"columns": columns}, "最小 0、最大 1 にする"
    ))
    register_step(Step(
        "one_hot", fit_one_hot, apply_one_hot,
        {"columns": columns, "max_categories": "列ごとのカテゴリの上限"},
        "カテゴリを 0 と 1 の列にする"
    ))
    register_step(Step(
        "label_encode", fit_label_encode, apply_label_encode,
        {"columns": columns,
         "categories": "番号を 0 から付けるカテゴリの並び (省略すると学習用のデ"
                       "ータから決める)"},
        "カテゴリを番号にする"
    ))
    register_step(Step(
        "datetime_parts", None, apply_datetime_parts,
        {"columns": columns, "parts": "year, month, day, weekday, hour",
         "drop": "元の列を削除するか"}, "日時を年、月、曜日などに分ける"
    ))
    register_step(Step(
        "lag", None, apply_lag,
        {"columns": columns, "lags": "ラグ幅の並び",
         "windows": "移動平均の幅の並び",
         "gap": "移動平均をいくつ前から始めるか (既定 1。決める時点で 1 つ前が"
                "分からないなら 2)",
         "by": "系列を分ける列の並び (店ごとなど。省略すると 1 つの系列)",
         "time": "時刻でずらす場合の時刻の列 (省略すると行でずらす)",
         "freq": "時刻でずらす 1 つ分の間隔 (1D, 1h など。既定 1D)",
         "match": "同じ時刻が無いときの合わせ方。previous (前で最も近い値) か "
                  "exact (同じ時刻だけ)"},
        "時系列のラグと移動平均の列を加える (系列を分ける列ごとに、時刻の列に"
        "沿って求める)"
    ))
    register_step(Step(
        NEIGHBOR_STEP, None, apply_neighbor_rows,
        {"columns": columns,
         "offsets": "行のずれの並び (1 が次の行、-1 が前の行。既定は次の行)",
         "by": "回を分ける列の並び (実験の番号など。省略すると全体で 1 回)",
         "time": "時刻の列。書くと、時刻が戻った所と長く空いた所でも回を"
                 "分ける",
         "run": "回の番号を入れる列の名前 (省略すると作らない)",
         "edge": "並べる行が同じ回に無い所の扱い。missing (欠損にする) か "
                 "repeat (同じ回の最後か最初の行の値を繰り返す)。既定 "
                 "missing。次の状態を当てる課題で repeat にすると、最後は動か"
                 "ないと学ぶ"},
        "続けて記録した表の行に、同じ回の前後の行の値を並べる (無い所は欠損に"
        f"なるので、後に{quoted_step('drop_missing')}を置くか、edge を repeat"
        " にする)"
    ))
    register_step(Step(
        "lead", None, apply_lead,
        {"horizon": "何期先の値を正解にするか (1 以上の整数)",
         "mode": "point (指定した期先の 1 つ) か range (1 期先から指定した"
                 "期先までの全て)。既定 point",
         "by": "系列を分ける列の並び (店ごとなど。省略すると 1 つの系列)",
         "time": "時刻でずらす場合の時刻の列 (省略すると行でずらす)",
         "freq": "時刻でずらす 1 つ分の間隔 (1D、1h など。既定 1D)"},
        "目的変数を指定した期先の値にずらし、先の値を当てる表にする "
        "(先の値が無い行は削除する)", changes_rows=True,
        required=("horizon",)
    ))
    register_step(Step(
        "condition", None, apply_condition,
        {"column": "比べる列",
         "compare": "==、!=、<、<=、>、>=、in、notna、isna",
         "value": "比べる値",
         "name": "作る列の名前 (省略すると比べる列を書き換える)",
         "positive": "合う行の値 (既定 1)",
         "negative": "合わない行の値 (既定 0)"},
        "条件に合うかで 2 つの値の列を作る (しきい値で 2 クラスにするなど)",
        required=("column",)
    ))


def to_plain(value: Any) -> Any:
    """
    numpy の値を YAML にできる Python の値に変換する関数

    Parameters
    ----------
    value: Any
        変換する値 (辞書とリストは中も変換)

    Returns
    ----------
    plain: Any
        Python の値
    """
    # 入れ物は中を順に変換
    if isinstance(value, dict):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    plain = value

    return plain


def check_empty_params(place: str, step: dict) -> None:
    """
    手順の引数に空 (None, YAML の空) が無いかを確かめる関数

    既定を使う場合は引数を省く決まりなので, 空の引数はエラーにする
    (vocabulary の max_tokens の int(None) のように, 当てはめの時に
    分かりにくいエラーになるため)

    Parameters
    ----------
    place: str
        エラーメッセージに添える手順の位置と名前
    step: dict
        手順 (op と引数, 当てはめた値の state)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        空の引数がある場合
    """
    # op と当てはめた値 (state) の他の, 値が None の引数
    empty = sorted(
        str(key) for key, value in step.items()
        if key not in STEP_KEYS and value is None
    )
    if empty:
        raise ValueError(
            f"{place} の引数 {', '.join(empty)} が空です (既定を使う場合は"
            "引数を省いてください)。"
        )


def check_step_params(
    index: int, step: dict, empty: bool = True
) -> None:
    """
    手順の引数が, その手順の知っている引数だけで, 空でないかを確かめる関数

    知らない引数を黙って無視すると, 新しいバージョンの ML-EDA で書いたレシピを
    古いバージョンで読んだときに, 別の列を作って後の手順で分かりにくいエラーに
    なるため, 読んだ時点で止める. 空 (None) の引数も, 当てはめの時に
    分かりにくいエラーになるため, 読んだ時点で止める

    Parameters
    ----------
    index: int
        手順の位置 (0 から)
    step: dict
        手順 (op と引数, 当てはめた値の state)
    empty: bool = True
        空 (None) の引数も確かめるか

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        知らない引数か, empty の場合に空 (None) の引数がある場合
    """
    # op と当てはめた値 (state) の他は, 登録した引数だけ
    known = set(STEPS[step["op"]].params) | STEP_KEYS
    unknown = sorted(str(key) for key in step if key not in known)
    if unknown:
        raise ValueError(
            f"手順 {index + 1} ({step['op']}) に対応していない引数があります: "
            f"{', '.join(unknown)} (このバージョンの ML-EDA が対応する引数は "
            f"{', '.join(sorted(STEPS[step['op']].params)) or '無し'}。"
            "新しいバージョンの ML-EDA で書いたレシピなら、ML-EDA を更新して"
            "ください)。"
        )
    if empty:
        check_empty_params(f"手順 {index + 1} ({step['op']})", step)


def check_item_step_params(
    index: int, step: Any, empty: bool = True
) -> None:
    """
    中身の手順の引数が, その手順の知っている引数だけで, 空でないかを
    確かめる関数

    表の手順 (check_step_params) と同じく, 知らない引数を黙って無視して
    別の配列を作らないよう, また空 (None) の引数で当てはめの時に分かり
    にくいエラーにならないよう, 読んだ時点で止める. 知らない手順と種類に
    合わない手順は, 種類の分かる prepare で確かめる

    Parameters
    ----------
    index: int
        中身の手順の位置 (0 から)
    step: Any
        中身の手順 (op と引数, 当てはめた値の state)
    empty: bool = True
        空 (None) の引数も確かめるか

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        知らない引数か, empty の場合に空 (None) の引数がある場合
    """
    # 登録簿にある手順だけ (op と当てはめた値 state の他は登録した引数)
    if not isinstance(step, dict) or step.get("op") not in ITEM_STEPS:
        return
    params = ITEM_STEPS[step["op"]].params
    unknown = sorted(
        str(key) for key in step if key not in set(params) | STEP_KEYS
    )
    if unknown:
        raise ValueError(
            f"1 件ごとの前処理の手順 {index + 1} ({step['op']}) に対応していない引数があります: "
            f"{', '.join(unknown)} (このバージョンの ML-EDA が対応する引数は "
            f"{', '.join(sorted(params)) or '無し'}。新しいバージョンの ML-EDA で"
            "書いたレシピなら、ML-EDA を更新してください)。"
        )
    if empty:
        check_empty_params(f"1 件ごとの前処理の手順 {index + 1} ({step['op']})", step)


def check_recipe_steps(
    steps: Any, item_steps: Any, empty: bool = True, target_steps: Any = None
) -> None:
    """
    レシピの表の手順, 中身の手順, 正解の手順の, 手順の名前と引数を
    確かめる関数

    Parameters
    ----------
    steps: Any
        表の手順の並び
    item_steps: Any
        中身の手順の並び
    empty: bool = True
        空 (None) の引数も確かめるか
    target_steps: Any = None
        正解の手順の並び (None なら無い)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        表の手順と正解の手順の知らない手順, 3 つの手順の知らない引数,
        empty の場合に空 (None) の引数がある場合と, item_steps か
        target_steps が並びでない場合
    """
    # 表の手順は名前と引数
    for index, step in enumerate(steps):
        if not isinstance(step, dict) or step.get("op") not in STEPS:
            raise ValueError(
                f"手順 {index + 1} の op に対応していません: "
                f"{step.get('op') if isinstance(step, dict) else step}"
            )
        check_step_params(index, step, empty)
    check_shape_steps(steps)

    # 中身の手順は引数 (知らない手順は種類の分かる prepare で)
    if not isinstance(item_steps, list):
        raise ValueError("item_steps は手順の並び (リスト) にしてください。")
    for index, step in enumerate(item_steps):
        check_item_step_params(index, step, empty)
    check_target_step_params(target_steps, empty)


def check_target_step_params(steps: Any, empty: bool = True) -> None:
    """
    正解の手順の, 手順の名前, 数, 引数を確かめる関数

    Parameters
    ----------
    steps: Any
        正解の手順の並び (None なら無い)
    empty: bool = True
        空 (None) の引数と, 省けない引数も確かめるか

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        並びでない, 知らない手順, 2 つ以上の手順, 知らない引数, empty の
        場合に空 (None) の引数か省けない引数の無い場合
    """
    # 書いていなければ何もしない. 書けるのは 1 つ
    if steps is None:
        return
    if not isinstance(steps, list):
        raise ValueError(
            "target_steps は手順の並び (リスト) にしてください。"
        )
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(
                f"正解の手順 {index + 1} は、op と引数の辞書で書いて"
                f"ください: {step}"
            )
        op = step.get("op")
        if not isinstance(op, str) or op not in TARGET_STEPS:
            raise ValueError(
                f"正解の手順 {index + 1} の op に対応していません: {op} "
                f"(使えるもの: {', '.join(TARGET_STEPS)})"
            )
        params = TARGET_STEPS[op].params
        unknown = sorted(
            str(key) for key in step if key not in set(params) | STEP_KEYS
        )
        if unknown:
            raise ValueError(
                f"正解の手順 {index + 1} ({op}) に対応していない引数が"
                f"あります: {', '.join(unknown)} (このバージョンの ML-EDA が"
                f"対応する引数は {', '.join(sorted(params))}。新しいバージョン"
                "の ML-EDA で書いたレシピなら、ML-EDA を更新してください)。"
            )
        if not empty:
            continue
        check_empty_params(f"正解の手順 {index + 1} ({op})", step)
        missing = [
            name for name in TARGET_STEPS[op].required if name not in step
        ]
        if missing:
            raise ValueError(unset_params(op, missing))
        if "length" in step:
            whole_number(op, "length", step["length"])
        if "step" in step:
            segment_step(step["step"])
        for name in ("language", "task"):
            if name in step and not (
                isinstance(step[name], str) and step[name].strip()
            ):
                raise ValueError(
                    f"{op} の {name} は空でない文字にしてください "
                    f"(今は {step[name]})。"
                )
    if len(steps) > 1:
        raise ValueError(
            "target_steps に書ける手順は 1 つだけです (使えるもの: "
            f"{', '.join(TARGET_STEPS)})。"
        )


def check_target_recipe(loaded: dict, task: str) -> None:
    """
    正解の手順を書いたレシピの, 目的変数とタスクを確かめる関数

    Parameters
    ----------
    loaded: dict
        読み込んだレシピ
    task: str
        タスク

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        正解の手順があるのに, 目的変数が無い場合と, タスクが手順に合わない
        場合 (正解の配列をそろえる手順は regression, 他の手順は none)
    """
    # 手順の無いレシピは何もしない
    if not loaded.get("target_steps"):
        return
    if not loaded.get("target"):
        raise ValueError(
            "正解の手順 (target_steps) には目的変数が必要です (正解の文、"
            "区間の並び、正解の音声の場所、正解の配列のどれかの列をレシピの "
            "target に書いてください)。"
        )

    # 正解の配列は, 位置ごとの数を予測する回帰
    if loaded["target_steps"][-1].get("op") == ARRAY_STEP:
        if task != "regression":
            raise ValueError(
                f"{quoted_step(ARRAY_STEP)}は、回帰 (task: regression) の"
                f"レシピだけで使えます (今は {task})。"
            )
        return
    if task != "none":
        raise ValueError(
            "正解の手順 (target_steps) は、タスクを決めない (task: none) "
            f"レシピだけで使えます (今は {task})。"
        )


def check_anomaly_recipe(
    recipe: dict, task: str, method: str, unlabeled: str
) -> None:
    """
    異常の検知だけの書き方 (id, split.unlabeled: normal) と, 異常の検知の
    分割のしかたを確かめる関数

    Parameters
    ----------
    recipe: dict
        読み込んだレシピ
    task: str
        タスク
    method: str
        分割のしかた
    unlabeled: str
        目的の列の欠けた行の扱い

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        異常の検知, 効果を見積もる, 価格の最適化, 需要の予測でないのに
        id を書いた場合, 異常の検知でないのに normal を書いた場合, 異常の
        検知で分割のしかたが random でない場合, id が文字でない場合
    """
    # 異常の検知だけの書き方
    anomaly = task == "anomaly"
    if not anomaly and unlabeled == "normal":
        raise ValueError(
            "split.unlabeled: normal は異常の検知 (task: anomaly) だけで"
            "書けます。"
        )
    if task not in ID_TASKS and "id" in recipe:
        raise ValueError(
            "レシピの id (行の id の列) は異常の検知 (task: anomaly)、効果を"
            "見積もる (task: uplift)、価格の最適化 (task: price) と需要の"
            "予測 (task: demand) だけで書けます。"
        )
    name = recipe.get("id")
    if "id" in recipe and (not isinstance(name, str) or not name):
        raise ValueError(
            f"レシピの id は行の id の列の名前 (文字) にしてください: {name}"
        )
    if not anomaly:
        return

    # 分割のしかたと行の id の列
    if method not in ANOMALY_METHODS:
        raise ValueError(
            "異常の検知の分割の方法は random だけです (正常の行を無作為に"
            f"分け、異常の行を検証用とテスト用に置く): {method}"
        )


def check_uplift_recipe(recipe: dict, task: str, method: str) -> None:
    """
    効果を見積もるだけの書き方 (treatment, outcome) と, 効果の見積もりの
    結果の列, 処置の列, 分割のしかたを確かめる関数

    Parameters
    ----------
    recipe: dict
        読み込んだレシピ
    task: str
        タスク
    method: str
        分割のしかた

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        効果の見積もりでないのに treatment か outcome を書いた場合, 効果の
        見積もりで結果の列か処置の列が無い場合, 2 つが同じ列の場合,
        結果の種類のエラーの場合, 分割のしかたが stratified でない場合
    """
    # 効果を見積もるだけの書き方
    uplift = task == "uplift"
    for key in ("treatment", "outcome"):
        if not uplift and key in recipe:
            raise ValueError(
                f"レシピの {key} は効果を見積もる (task: uplift) だけで"
                "書けます。"
            )
    if not uplift:
        return

    # 結果の列, 処置の列, 結果の種類
    target = recipe.get("target")
    treatment = recipe.get("treatment")
    if not isinstance(target, str) or not target:
        raise ValueError(
            "効果を見積もる (task: uplift) には結果の列 (target) が必要です。"
        )
    if not isinstance(treatment, str) or not treatment:
        raise ValueError(
            "効果を見積もる (task: uplift) には処置の列 (treatment) の名前 "
            f"(文字) が必要です: {treatment}"
        )
    if treatment in (target, recipe.get("id")):
        raise ValueError(
            f"処置の列 {treatment} は、結果の列と行の id の列と違う列に"
            "してください。"
        )
    outcome = recipe.get("outcome")
    if "outcome" in recipe and outcome not in OUTCOME_KINDS:
        raise ValueError(
            "レシピの outcome (結果の種類) は binary か amount にして"
            f"ください: {outcome}"
        )

    # 分割のしかた (全ての分割に処置の群と対照の群を置く)
    if method not in UPLIFT_METHODS:
        raise ValueError(
            "効果の見積もりの分割の方法は stratified だけです (処置で層を"
            f"作り、全ての分割に処置群と対照群を置く): {method}"
        )


def check_price_recipe(recipe: dict, task: str, method: str) -> None:
    """
    価格の最適化だけの書き方 (price, cost, product) と, 価格の最適化
    の売れた数の列, 値段の列, 分割のしかたを確かめる関数

    Parameters
    ----------
    recipe: dict
        読み込んだレシピ
    task: str
        タスク
    method: str
        分割のしかた

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        価格の最適化でないのに price, cost, product を書いた場合, 価格の
        最適化で売れた数の列か値段の列が無い場合, 列の名前が文字でない
        場合, 役割の列が重なる場合, 分割のしかたが stratified でない場合
    """
    # 価格の最適化だけの書き方 (商品の id は需要の予測でも書ける)
    price = task == "price"
    for key in PRICE_KEYS:
        if not price and key in recipe:
            raise ValueError(
                f"レシピの {key} は価格の最適化 (task: price) だけで"
                "書けます。"
            )
    if task not in PRODUCT_TASKS and "product" in recipe:
        raise ValueError(
            "レシピの product は価格の最適化 (task: price) と需要の予測 "
            "(task: demand) だけで書けます。"
        )
    if not price:
        return

    # 売れた数の列, 値段の列, 原価と商品の id の列 (書いた場合)
    target = recipe.get("target")
    if not isinstance(target, str) or not target:
        raise ValueError(
            "価格の最適化 (task: price) には販売数の列 (target) が"
            "必要です。"
        )
    if not isinstance(recipe.get("price"), str) or not recipe["price"]:
        raise ValueError(
            "価格の最適化 (task: price) には値段の列 (price) の名前 "
            f"(文字) が必要です: {recipe.get('price')}"
        )
    for key in ("cost", "product"):
        name = recipe.get(key)
        if key in recipe and (not isinstance(name, str) or not name):
            raise ValueError(
                f"レシピの {key} は列の名前 (文字) にしてください: {name}"
            )
    names = [target] + [
        recipe[key] for key in ("price", "cost", "product", "id")
        if key in recipe
    ]
    if len(set(names)) != len(names):
        raise ValueError(
            "販売数、値段、原価、商品の id、行の id の列は違う列にして"
            f"ください: {', '.join(names)}"
        )

    # 分割のしかた (値段の段で層を作る)
    if method not in PRICE_METHODS:
        raise ValueError(
            "価格の最適化の分割の方法は stratified だけです (値段の区分"
            f"で層を作り、値段が分割ごとに偏らないようにする): {method}"
        )


def column_key(recipe: dict, key: str, label: str) -> str:
    """
    レシピの列の名前の鍵が文字であることを確かめて返す関数

    Parameters
    ----------
    recipe: dict
        読み込んだレシピ
    key: str
        鍵
    label: str
        列の呼び名 (エラーメッセージに使う)

    Returns
    ----------
    name: str
        列の名前

    Raises
    ----------
    ValueError
        列の名前が文字でないか空の場合
    """
    # 空でない文字
    name = recipe.get(key)
    if not isinstance(name, str) or not name:
        raise ValueError(
            f"需要の予測 (task: demand) には{label} ({key}) の名前 (文字) が"
            f"必要です: {name}"
        )

    return name


def check_demand_lags(steps: list, product: str, date: str) -> None:
    """
    需要の予測の lag が, 1 以上の整数のずらし幅で, 商品ごと (by) に日付
    (time) でずらすことを確かめる関数

    Parameters
    ----------
    steps: list
        レシピの手順
    product: str
        商品の id の列
    date: str
        日付の列

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        ずらし幅が 1 以上の整数でない場合, by に商品の id の列が無い場合,
        time が日付の列でない場合
    """
    # ずらし幅が 0 以下だと発注を決める日か先の日の売れた数 (目的の値) を
    # 読み, by と time が無いと別の商品の値か並びの順の値を読むため
    for number, spec in enumerate(steps, 1):
        if not isinstance(spec, dict) or spec.get("op") != "lag":
            continue
        lags = spec.get("lags", [1])
        valid = isinstance(lags, list) and all(
            isinstance(lag, int) and not isinstance(lag, bool) and lag >= 1
            for lag in lags
        )
        if not valid:
            raise ValueError(
                f"手順 {number} (lag): 需要の予測 (task: demand) の lags は 1 "
                f"以上の整数の並びにしてください: {lags} (0 以下は発注を"
                "決める日か先の日の販売数で、目的の値が入るため)。"
            )
        by = spec.get("by")
        by = [by] if isinstance(by, str) else list(by or [])
        if product not in by:
            raise ValueError(
                f"手順 {number} (lag): 需要の予測 (task: demand) の lag には "
                f"by に商品の id の列 {product} を書いてください (別の商品の"
                "販売数を読まないように)。"
            )
        if spec.get("time") != date:
            raise ValueError(
                f"手順 {number} (lag): 需要の予測 (task: demand) の lag には "
                f"time に日付の列 {date} を書いてください (表の並びに依らず"
                "前の日の値を読むように)。"
            )


def check_demand_recipe(recipe: dict, task: str, method: str) -> None:
    """
    需要の予測だけの書き方 (date, stock, horizon, interval) と, 需要の予測
    の売れた数, 商品の id, 日付の列, 期間, 分割のしかたを確かめる関数

    Parameters
    ----------
    recipe: dict
        読み込んだレシピ
    task: str
        タスク
    method: str
        分割のしかた

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        需要の予測でないのに date, stock, horizon, interval を書いた場合,
        需要の予測で売れた数, 商品の id, 日付の列が無い場合, 列の名前が
        文字でない場合, 役割の列が重なる場合, 期間が 1 以上の整数でない
        場合, lag の書き方が決まりに合わない場合, 分割のしかたが time で
        ない場合
    """
    # 需要の予測だけの書き方
    demand = task == "demand"
    for key in DEMAND_KEYS:
        if not demand and key in recipe:
            raise ValueError(
                f"レシピの {key} は需要の予測 (task: demand) だけで書けます。"
            )
    if not demand:
        return

    # 売れた数, 商品の id, 日付の列と, 在庫の数の列 (書いた場合)
    names = [
        column_key(recipe, "target", "日ごとの販売数の列"),
        column_key(recipe, "product", "商品の id の列"),
        column_key(recipe, "date", "日付の列"),
    ]
    if "stock" in recipe:
        names.append(column_key(recipe, "stock", "在庫の数の列"))
    if "id" in recipe:
        names.append(recipe["id"])
    if len(set(names)) != len(names):
        raise ValueError(
            "販売数、商品の id、日付、在庫の数、行の id の列は違う列にして"
            f"ください: {', '.join(map(str, names))}"
        )

    # 先の期間の日数と発注を決める日の間隔 (1 以上の整数)
    for key in ("horizon", "interval"):
        value = recipe.get(key, 1)
        if isinstance(value, bool) or not isinstance(value, int) or (
            value < 1
        ):
            raise ValueError(
                f"レシピの {key} は 1 以上の整数 (日数) にしてください: "
                f"{value}"
            )

    # 過去の売れた数の列 (lag) の書き方
    check_demand_lags(recipe["steps"], recipe["product"], recipe["date"])

    # 分割のしかた (発注を決める日の時刻の順)
    if method not in DEMAND_METHODS:
        raise ValueError(
            "需要の予測の分割の方法は time だけです (発注を決める日の時刻の"
            f"順に分け、予測期間が後の分割に入らないようにする): {method}"
        )


def check_train_part(part: Any) -> None:
    """
    学習用から検証用に取る取り方の, 書き方を確かめる関数

    Parameters
    ----------
    part: Any
        レシピの split.from_train (書いていなければ None)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        知らない取り方か, 割合が 0 以上 1 未満の数でないか, 要る列が無い場合
    """
    if part is None:
        return
    method = part.get("method", "random") if isinstance(part, dict) else None
    if method not in PART_METHODS:
        raise ValueError(
            f"学習用から検証用に取る取り方 (split.{TRAIN_PART}) の method は "
            f"{', '.join(PART_METHODS)} のどれかにしてください。"
        )
    ratio = part.get("valid", PART_RATIO)
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or (
        not 0 <= ratio < 1
    ):
        raise ValueError(
            "学習用から検証用に取る割合は、0 以上 1 未満の数にしてください: "
            f"{ratio}"
        )
    key = {"group": "column", "time": "time"}.get(method)
    if key is not None and not part.get(key):
        raise ValueError(
            f"学習用から検証用に取る取り方が {method} なら、使う列 "
            f"(split.{TRAIN_PART}.{key}) を書いてください。"
        )


def check_targets(loaded: dict, task: str, unlabeled: str) -> None:
    """
    複数の正解の列 (targets と lead の mode: range) の決まりを確かめ,
    targets の最初の列を target にする関数 (1 列だけの targets は, その列を
    target に書いたときと同じ意味)

    Parameters
    ----------
    loaded: dict
        読み込んだレシピ (target を書き足す)
    task: str
        タスク
    unlabeled: str
        split.unlabeled

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        targets の形, タスク, target との食い違い, unlabeled: keep, range
        の lead との組み合わせのエラーの場合
    """
    # 複数の正解の列を使うか (targets か, range の lead)
    targets = loaded.get("targets")
    ranged = any(
        isinstance(spec, dict) and spec.get("op") == "lead"
        and spec.get("mode") == "range" for spec in loaded["steps"]
    )
    if targets is None and not ranged:
        return
    if task not in ("regression", "forecasting"):
        raise ValueError(
            "複数の正解の列 (targets か lead の mode: range) は、回帰と"
            f"時系列の予測だけで使えます (今は {task})。"
        )
    if unlabeled == "keep":
        raise ValueError(
            "複数の正解の列と split.unlabeled: keep は一緒に使えません。"
        )
    if targets is None:
        return
    if ranged:
        raise ValueError(
            "targets と lead の mode: range は一緒に書けません。"
        )
    if not isinstance(targets, list) or not targets or not all(
        isinstance(name, str) and name for name in targets
    ) or len(set(targets)) != len(targets):
        raise ValueError(
            "targets は、違う列の名前を 1 つ以上並べてください。"
        )
    if loaded.get("target") not in (None, targets[0]):
        raise ValueError(
            f"target ({loaded['target']}) は targets の最初の列 "
            f"({targets[0]}) と同じにしてください。"
        )
    loaded["target"] = targets[0]


def load_recipe(recipe: Union[str, Path, dict]) -> dict:
    """
    レシピを読み込み, 形を確かめる関数

    Parameters
    ----------
    recipe: Union[str, Path, dict]
        YAML のファイルか辞書. 鍵は次の通り. 省けない鍵は課題ごとに
        決まっていて, 効果の見積もりは target と treatment, 価格の
        最適化は target と price, 需要の予測は target, product, date を
        必ず書く. target_steps と split.unlabeled: keep にも target が要る
        - format_version: 形式のバージョン (既定 1)
        - task: classification, regression, forecasting, anomaly,
          uplift, price, demand, none のどれか (既定 none)
        - target, targets: 目的変数の列と, 複数の正解の列の並び (targets
          は回帰と時系列の予測だけ. 1 列だけ並べると, その列を target に
          書いたときと同じ)
        - steps: 表にかける手順の並び (describe_steps)
        - item_steps: 画像, 文, 点群, 音声, 数値の配列に 1 件ずつかける
          手順の並び (describe_item_steps)
        - materials: 足す入力データの並び (1 件に入力データが 2 つ以上あるときだけ).
          要素は name (モデルの入力の名前), kind (table, text, image,
          array). table は columns (使う元の列. 前処理は steps), 他は
          column (中身か, 中身のファイルの場所を持つ列) と item_steps
        - target_steps: 正解の手順の並び (describe_target_steps. task が
          none のときだけ. align_array は regression のときだけ)
        - split: 分割のしかた. 省くと分けない. 鍵は次の通り
            - method: random, stratified, time, group, group_time,
              stratified_group, given, none のどれか (省くと random).
              given は column の値 (GIVEN_SPLITS) のとおりに分ける. 回帰と
              時系列の予測では stratified_group を使えない. 異常の検知
              は random, 効果の見積もりと価格の最適化は stratified,
              需要の予測は time だけ
            - valid, test, seed: 検証用とテスト用の割合と乱数の種
              (既定 0.2, 0, 0)
            - column: group, group_time, stratified_group で同じ分割に
              入れる行を決める列. given では分け方を書いた列
            - from_train: given の列に valid の行が無いとき, 学習用から検証
              用に取る取り方. 鍵は method (random, group, time. 省くと
              random), valid (学習用のうちの割合. 省くと 0.2), seed, column
              (group のまとまりの列), time (time の時刻の列). 省くと取らず,
              valid の行があれば使わない
            - time: time と group_time で時刻の順に並べる日時の列
            - unlabeled: 正解の欠けた行の扱い. drop は除き (既定), keep
              は unlabeled の分割に残し, normal は正常と見なす (異常の
              検知だけ)
        - id: 行の id の列 (異常の検知, 効果の見積もり, 価格の最適化,
          需要の予測だけ)
        - treatment, outcome: 処置の列と結果の種類 (効果の見積もりだけ.
          outcome は binary か amount で, 省くと値から決める)
        - price, cost: 値段の列と原価の列 (価格の最適化だけ)
        - product: 商品の id の列 (価格の最適化と需要の予測だけ)
        - date, stock, horizon, interval: 需要の予測だけで書く.
          日付の列, 在庫の数の列, 先の期間の日数 (既定 7), 発注を決める
          日の間隔 (既定は horizon)

    Returns
    ----------
    loaded: dict
        バージョンを確かめたレシピのコピー

    Raises
    ----------
    ValueError
        新しいバージョン, 知らない手順, 手順と中身の手順の知らない引数と空 (None)
        の引数, 形のエラーの場合と, 目的の列の無いレシピで split.unlabeled
        が keep の場合, 異常の検知, 効果を見積もる, 価格の最適化,
        需要の予測, 正解の文の手順の決まりに合わない場合
    """
    # ファイルなら読み込み
    if isinstance(recipe, (str, Path)):
        loaded = yaml.safe_load(Path(recipe).read_text(encoding="utf-8"))
    else:
        loaded = copy.deepcopy(recipe)
    if not isinstance(loaded, dict):
        raise ValueError("レシピは辞書 (YAML のマップ) にしてください。")

    # バージョン (書かなければバージョン 1), 手順, 分割の確認
    version = loaded.setdefault("format_version", 1)
    if loaded.get("steps") is None:
        loaded["steps"] = []
    if loaded.get("split") is None:
        loaded["split"] = {"method": "none"}
    if loaded.get("item_steps") is None:
        loaded["item_steps"] = []
    valid = isinstance(version, int) and not isinstance(version, bool)
    if not valid or not 1 <= version <= FORMAT_VERSION:
        raise ValueError(
            f"format_version {version} のレシピは、このライブラリ (バージョン "
            f"{FORMAT_VERSION} まで) では読めません。"
        )
    loaded.setdefault("steps", [])
    loaded.setdefault("split", {"method": "none"})
    task = loaded.setdefault("task", "none")
    if task not in TASKS:
        raise ValueError(f"対応していないタスクです: {task}")
    check_recipe_steps(
        loaded["steps"], loaded["item_steps"],
        target_steps=loaded.get("target_steps")
    )
    method = loaded["split"].get("method", "random")
    if method not in SPLIT_METHODS:
        raise ValueError(f"対応していない分割の方法です: {method}")
    if method == "given" and not loaded["split"].get("column"):
        raise ValueError(
            "列に書いた分け方 (given) には、train、valid、test のどれかを書いた"
            "列 (split.column) が必要です。"
        )
    if method == "given":
        check_train_part(loaded["split"].get(TRAIN_PART))
    if method == "stratified_group" and task in ("regression", "forecasting"):
        raise ValueError(
            "グループの層化 (stratified_group) は目的の値で層を作るので、"
            f"{task} では使えません (group にしてください)。"
        )
    unlabeled = loaded["split"].get("unlabeled", "drop")
    if unlabeled not in UNLABELED_MODES:
        raise ValueError(
            "split.unlabeled は drop, keep, normal のどれかにしてください: "
            f"{unlabeled}"
        )
    check_anomaly_recipe(loaded, task, method, unlabeled)
    check_uplift_recipe(loaded, task, method)
    check_price_recipe(loaded, task, method)
    check_demand_recipe(loaded, task, method)

    check_targets(loaded, task, unlabeled)
    check_target_recipe(loaded, task)

    # 足す入力データ (書いていなければ何も変えない)
    if loaded.get("materials") is not None:
        from ml_eda.materials import check_materials

        check_materials(loaded)

    # keep は目的の列を書いたレシピだけ (読み込んだ時点で分かるように.
    # 書かないと前と後の様子と書き出しの全てでエラーになるため)
    if unlabeled == "keep" and not loaded.get("target"):
        raise ValueError(
            "split.unlabeled: keep には目的変数が必要です (目的変数に欠損のある行を"
            "残すため、レシピに target を書いてください)。"
        )

    return loaded


register_builtin_steps()

# このライブラリの手順 (後から register_step で足した手順か, 同じ名前で置き換え
# た手順かを見分けるため)
BUILTIN_STEPS = dict(STEPS)
