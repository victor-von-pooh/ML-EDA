import datetime as dt
import os
import re
import shutil
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import pandas as pd
import yaml

from ml_eda.arrayprep import array_item, is_complex
from ml_eda.arrays import (
    FILE_COLUMN, check_array_recipe, named_options, split_files,
    unused_array_notes, with_missing_values, without_answer
)
from ml_eda.cameras import check_camera_frame
from ml_eda.coarsen import (
    EARLY_ITEMS, coarse_sides, settle_coarse, shape_notes
)
from ml_eda.conversations import conversation_start
from ml_eda.data import Data, SourceChanged
from ml_eda.demand import (
    DEMAND, DEMAND_KINDS, PREVIOUS, check_demand_values, demand_periods
)
from ml_eda.demonstrations import (
    EPISODE_COLUMN, FRAME_COLUMN, split_episodes
)
from ml_eda.itemprep import (
    apply_steps, check_item_steps, cut_text_note, fit_item_steps,
    item_notes, run_item_steps, to_array
)
from ml_eda.filepairs import check_files_recipe, unused_files_notes
from ml_eda.fingerprint import (
    compared_columns, model_columns, write_learned
)
from ml_eda.lengths import fit_materials
from ml_eda.loaders import error_reason, within, written_names
from ml_eda.longsounds import divided_text, part_boundary
from ml_eda.materials import (
    MAIN_MATERIAL, MATERIALS_FORMAT_VERSION, align_materials, check_answers,
    chosen_features, cut_material_notes, described_materials, described_well,
    last_pretrained, leaking_columns, material_arrays, material_channels,
    material_notes, material_root, table_material, transform_material
)
from ml_eda.media import METADATA_KINDS
from ml_eda.names import quoted_step, unset_params
from ml_eda.pinned import (
    drop_holder, entry_name, entry_state, make_holder, move_into,
    open_previous, open_under, read_file, same_tree
)
from ml_eda.paired import check_paired_recipe, unused_paired_notes
from ml_eda.pointvalues import mark_point_values
from ml_eda.price import (
    PRICE_KINDS, RAW_PRICE, cost_values, price_layers, price_values,
    product_values, units_values
)
from ml_eda.profile import finding, invalid_anomaly_labels, to_json
from ml_eda.recipe import (
    FIXED_ROLES, GIVEN_SPLITS, HIDDEN, LEAD_TIME, PRICE_STEPS, STEPS,
    TRAIN_PART, WANT, as_text, category_key, check_recipe_steps, load_recipe,
    resolve_columns, to_plain
)
from ml_eda.audiotarget import ALIGN_STEP
from ml_eda.neighbors import check_neighbor_steps, edge_notes, made_runs
from ml_eda.segments import SEGMENT_STEP, frame_count
from ml_eda.targetprep import (
    TARGET_STEPS, check_target_steps, check_target_values, run_target_steps
)
from ml_eda.tidy import SHAPE_STEPS, shape_count, shape_frame
from ml_eda.uplift import (
    UPLIFT_KINDS, choose_outcome_kind, outcome_values, treatment_values
)
from ml_eda.written import describe_written

if TYPE_CHECKING:
    from ml_eda.graphset import GraphDataset

# データセットの説明の形式のバージョン (load_dataset が読む, 1 件 = 1 行の約束.
# ML-Inference がコピーの確認に使うので, バージョン 2 を足しても 1 のまま)
DATASET_FORMAT_VERSION = 1

# 入力と正解がファイルの組の約束のバージョン (items.load_items が読む)
ITEMS_FORMAT_VERSION = 2

# バージョン 2 に項目ごとの中身の手順 (entries.<名前>.steps) を足したバージョン (中身の
# 手順を渡した書き出しだけが書く)
ITEMS_STEPS_FORMAT_VERSION = 3

# load_items が読むバージョンの組
ITEMS_FORMAT_VERSIONS = (ITEMS_FORMAT_VERSION, ITEMS_STEPS_FORMAT_VERSION)

# グラフの約束のバージョン (グラフを含む書き出しだけが書く)
GRAPHS_FORMAT_VERSION = 5

# 分割を表す列と, 分割に使う日時とグループのコピー (処理の間だけ使う)
SPLIT_COLUMN = "__split__"
TIME_COLUMN = "__time__"
ROW_COLUMN = "__row__"
GROUP_COLUMN = "__group__"
HIDDEN_COLUMNS = (SPLIT_COLUMN, TIME_COLUMN, ROW_COLUMN, GROUP_COLUMN,
                  LEAD_TIME)

# 正解を先へずらす手順 (lead) を使えないタスク (正解の作り方が決まった
# タスク)
NO_LEAD_TASKS = ("anomaly", "uplift", "price", "demand")

# 正解を先へずらせないタスクの画面の名前 (エラーメッセージを画面のタスクの
# 名前で書くため). 正は ML-Quest のタスクの名前で, これはその写し. ML-Quest
# のテストが, 写しが正と一致するかを確かめる
NO_LEAD_TASK_NAMES = {
    "anomaly": "異常の検知", "uplift": "効果を見積もる (uplift)",
    "price": "価格の最適化", "demand": "需要の予測と発注",
}

# 重なりの例として挙げる値の数
OVERLAP_EXAMPLES = 3

# グループの層化で, 目的の値の種類がこれより多く, 行の半分より多ければ
# 層を作れない (回帰の値など) とする
STRATA_LIMIT = 20

# グループでまとめる分割のしかた (分割の件数が割合から外れうる)
GROUP_METHODS = ("group", "group_time", "stratified_group")

# 学習用に 2 つ, 検証用とテスト用に 1 つずつのグループを入れられる数
FEW_GROUPS = 4

# 異常の検知, 効果を見積もる, 価格の最適化, 需要の予測で, レシピに
# id が無い場合の行の id の列 (読み込んだ表の行の位置)
ANOMALY_ID = "row_id"

# 行の id の列を置くタスク
ID_TASKS = ("anomaly", "uplift", "price", "demand")

# 異常の検知で書き出せる種類
ANOMALY_KINDS = ("table", "timeseries")

# 異常の検知で, 割合を書いた検証用かテスト用に異常の行が無い場合の注意
NO_ANOMALY_NOTE = (
    "{split} に異常の行がありません ({split} では Precision@K と "
    "PR-AUC を数えられない。異常の行を増やすか、valid と test の割合を"
    "見直す)。"
)

# 目的の列があるのにタスクを決めていない場合の注意
NO_TASK_NOTE = (
    "タスクが決まっていません。目的変数はそのままの値で書き出します。"
)

# 分割の名前
SPLITS = ("train", "valid", "test")

# モデルの入力の名前 (バージョン 1 の入力は tensors の特徴量 1 つ)
MODEL_INPUT = "x"

# 種類ごとの, 学習済みのモデルを読む 1 件ごとの前処理 (最後に置く手順で,
# モデルの入力の名前と使ったモデルを決める)
PRETRAINED_LAST = {
    "text": "pretrained_tokenizer", "audio": "pretrained_feature_extractor",
    "image": "pretrained_image_processor",
}

# ファイルの組の点群のモデルの入力と出す点の数の既定 (点の数がそろわない
# 項目の場合. ML-Quest の骨組みの config の data.input_points と
# data.target_points の既定と同じ. 学習で各件から選ぶ点の数)
ITEM_INPUT_POINTS = 512
ITEM_TARGET_POINTS = 1024

# 目的の列の欠けた行を残す分割の名前 (split.unlabeled: keep の場合)
UNLABELED = "unlabeled"

# 需要の予測で, 先の期間が分割の境目をまたぐため落とす行の, 処理の間
# だけの分割の名前
BOUNDARY = "__boundary__"

# 書き出しの source に添える, 元の場所の書き方
SOURCE_NOTE = (
    "元の場所は名前だけを残す (手元のディレクトリの構成を渡さないため)"
)

# バージョン 1 の書き出しの source から除く, 手元の場所の欄
LOCAL_PLACES = ("path", "root")

# バージョン 1 の書き出しの source から除く, 数値の配列の読み込みの記録
# (説明の arrays と同じものと, 画面で配列を選んだり読み方を伝えたりするためだけのも
# の)
ARRAY_RECORDS = ("arrays", "array_choice", "opened")

# バージョン 1 の書き出しの source に列の名前の並びを残す種類
TABLE_KINDS = ("table", "timeseries")


@dataclass
class Prepared:
    # 分割ごとの前処理した表 (目的の列を含む)
    frames: dict
    # 当てはめた値を含むレシピ
    recipe: dict
    # 学習に使う列 (目的の列を除く)
    features: list
    # 目的の列 (無ければ None)
    target: Optional[str]
    # 分類のクラス (番号の順)
    classes: list = field(default_factory=list)
    # 前処理の後の注意 (数値でない列が残っているなど)
    notes: list = field(default_factory=list)
    # 画像, 文, 点群, 音声の中身の手順をかけた, 分割ごとの配列
    arrays: dict = field(default_factory=dict)
    # 分割の後に分かる気付き (分割をまたぐグループや画像の重なり)
    findings: list = field(default_factory=list)
    # 異常の検知の説明 (行の id の列, 正解の有る無し, 分割ごとの行の数.
    # 異常の検知でなければ None)
    anomaly: Optional[dict] = None
    # 効果の見積もりの説明 (行の id の列, 処置の列, 結果の種類, 分割ごとの
    # 群の行の数と結果の平均. 効果の見積もりでなければ None)
    uplift: Optional[dict] = None
    # 価格の最適化の説明 (役割の列, 値段の手順, 分割ごとの値段の範囲と
    # 売れた数の平均. 価格の最適化でなければ None)
    price: Optional[dict] = None
    # 需要の予測の説明 (役割の列, 期間, 分割ごとの発注を決める日の範囲と
    # 合計の平均. 需要の予測でなければ None)
    demand: Optional[dict] = None
    # 複数の正解の列 (targets か lead の mode: range. 正解の列が 1 つなら
    # 空. 最初の列が target)
    targets: list = field(default_factory=list)
    # 分割の名前から, その分割に入った元の行の位置 (表と時系列の書き出しが
    # 学習に使った行の指紋を作るため. 需要の予測と画像などは空)
    positions: dict = field(default_factory=dict)
    # 正解の文の手順で番号にした, 分割ごとの正解の配列 (手順が無ければ空)
    target_arrays: dict = field(default_factory=dict)
    # 分割に残った行の, 目的の列の元の値の種類 (書き出しが, 学習したときの値の
    # 記録に使うため. 分類でないか, 元の値が分からなければ None)
    target_kinds: Optional[list] = None
    # 足した入力データの名前から, 分割ごとの配列 (入力データが 1 つなら空)
    material_arrays: dict = field(default_factory=dict)
    # 書いてある分け方に検証用が無く, 学習用から取った行の記録 (writtensplit の
    # part_record. 取っていなければ None)
    valid_part: Optional[dict] = None


def split_counts(count: int, valid: float, test: float) -> tuple[int, int]:
    """
    全体の件数から, 検証用とテスト用の件数を求める関数

    Parameters
    ----------
    count: int
        件数
    valid: float
        検証用の割合
    test: float
        テスト用の割合

    Returns
    ----------
    counts: tuple[int, int]
        検証用とテスト用の件数 (割合が 0 でなければ, 学習用を 1 件以上
        残せる限り 1 件以上)
    """
    # 四捨五入し, 割合があるのに 0 件になる場合は 1 件にする
    n_valid = int(round(count * valid))
    n_test = int(round(count * test))
    if valid > 0 and n_valid == 0 and count - n_test >= 2:
        n_valid = 1
    if test > 0 and n_test == 0 and count - n_valid >= 2:
        n_test = 1
    counts = (n_valid, n_test)

    return counts


def allocate(sizes: list[int], total: int) -> list[int]:
    """
    全体の件数を, グループの大きさに比例して配る関数 (最大剰余法)

    Parameters
    ----------
    sizes: list[int]
        グループごとの件数
    total: int
        配る件数

    Returns
    ----------
    shares: list[int]
        グループごとに配った件数 (合計は total, グループの件数を超えない)
    """
    # 比例した値の整数部を配り, 残りを端数の大きい順に配る
    whole = sum(sizes)
    if whole == 0 or total == 0:
        return [0] * len(sizes)
    exact = [size * total / whole for size in sizes]
    shares = [min(int(value), size) for value, size in zip(exact, sizes)]
    order = sorted(
        range(len(sizes)), key=lambda k: exact[k] - int(exact[k]),
        reverse=True
    )
    rest = total - sum(shares)
    for k in order * 2:
        if rest <= 0:
            break
        if shares[k] < sizes[k]:
            shares[k] += 1
            rest -= 1

    return shares


def assign_splits(
    frame: pd.DataFrame, split: dict, roles: dict
) -> pd.Series:
    """
    各行を学習用, 検証用, テスト用に割り当てる関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    split: dict
        method (random, stratified, time, group, group_time,
        stratified_group, given, none), valid, test (割合), seed, column
        (グループの列か, 分け方を書いた列)
    roles: dict
        列の役割 (target と time)

    Returns
    ----------
    assigned: pd.Series
        行ごとの分割の名前

    Raises
    ----------
    ValueError
        分割に要る列が無い場合と, 割合のエラーの場合
    """
    # 割合の確認
    method = split.get("method", "random")
    valid = float(split.get("valid", 0.2))
    test = float(split.get("test", 0.0))
    if method == "none":
        return pd.Series("train", index=frame.index)
    if method == "given":
        assigned = given_splits(frame[group_name(frame, split)])
        return assigned
    if valid < 0 or test < 0 or valid + test >= 1:
        raise ValueError(
            "valid と test の割合は 0 以上にし、合計を 1 未満にしてください。"
        )
    rng = np.random.default_rng(int(split.get("seed", 0)))
    n_valid, n_test = split_counts(len(frame), valid, test)

    # 時刻の順は, 最後の部分を検証用とテスト用にする. 日時が空の行は, 順が決まらないの
    # で学習用に置き, 割合は日時のある行の数で決める
    if method == "time":
        time = roles.get("time")
        if not time:
            raise ValueError(
                "時刻の順の分割には日時の列が必要です。分割の欄で、時刻の順に"
                "分ける列を選んでください。"
            )
        times = pd.to_datetime(frame[time], utc=True)
        known = times.notna().to_numpy()
        check_known_times(known, "行")
        dated = times[known]
        n_valid, n_test = split_counts(len(dated), valid, test)
        order = np.argsort(dated.to_numpy(), kind="stable")
        labels = pd.Series("train", index=frame.index, dtype=object)
        labels[known] = align_to_time(
            label_by_position(dated.index, order, n_valid, n_test), dated
        ).to_numpy()
        return labels

    # グループと時刻の組, グループの層化
    if method == "group_time":
        assigned = group_time_splits(frame, split, roles, valid, test)
        return assigned
    if method == "stratified_group":
        assigned = stratified_group_splits(
            frame, split, roles, n_valid, n_test, rng
        )
        return assigned

    # グループごとに同じ分割にする (行の件数が割合に近くなるまで加える)
    if method == "group":
        keys = group_keys(frame[group_name(frame, split)])
        # value_counts の並べ替えは, 件数が同じグループの順が pandas の
        # バージョンで変わるので使わない
        sizes = keys.value_counts(dropna=False, sort=False).sort_values(
            ascending=False, kind="stable"
        )
        groups = list(sizes.index)
        rng.shuffle(groups)
        labels = share_groups(groups, sizes, n_valid, n_test)
        return keys.map(lambda key: labels.get(key, "train"))

    # 層化は, 全体の件数を目的の列の値ごとに比例して配る
    if method == "stratified":
        target = roles.get("target")
        if not target:
            raise ValueError("層化の分割には目的変数が必要です。")
        groups = [
            group.index
            for _, group in frame.groupby(as_text(frame[target]))
        ]
        sizes = [len(index) for index in groups]
        valid_shares = allocate(sizes, n_valid)
        test_shares = allocate(
            [size - share for size, share in zip(sizes, valid_shares)],
            n_test
        )
        assigned = pd.Series("train", index=frame.index, dtype=object)
        for index, v_count, t_count in zip(groups, valid_shares, test_shares):
            order = rng.permutation(len(index))
            assigned.loc[index] = label_by_position(
                index, order, v_count, t_count
            )
        return assigned
    order = rng.permutation(len(frame))
    assigned = label_by_position(frame.index, order, n_valid, n_test)

    return assigned


def read_splits(values: pd.Series) -> pd.Series:
    """
    列の値を, 分割の名前として読む関数

    Parameters
    ----------
    values: pd.Series
        分け方の列 (train, valid, test など. GIVEN_SPLITS)

    Returns
    ----------
    named: pd.Series
        行ごとの分割の名前 (空の行と, 分割の名前でない値の行は None)
    """
    named = values.map(
        lambda value: GIVEN_SPLITS.get(str(value).strip().lower())
    )

    return named


def given_splits(values: pd.Series) -> pd.Series:
    """
    列に書いてある分け方のとおりに, 行を割り当てる関数

    Parameters
    ----------
    values: pd.Series
        分け方の列 (train, valid, test など. GIVEN_SPLITS)

    Returns
    ----------
    assigned: pd.Series
        行ごとの分割の名前

    Raises
    ----------
    ValueError
        空の行か, 分割の名前でない値がある場合
    """
    assigned = read_splits(values)
    wrong = values[assigned.isna()]
    if len(wrong):
        shown = wrong.iloc[0]
        example = "空の行" if pd.isna(shown) else f"値 {shown}"
        raise ValueError(
            "分け方の列の値が train、valid、test のどれでもない行が "
            f"{len(wrong):,} 行あります (例: {example})。"
            f"{quoted_step('filter_rows')}で除くか、値を直してください。"
        )

    return assigned


def renewed_split(data: Data, split: dict) -> dict:
    """
    分け方の列に, 今は無い列 label を書いたレシピの分割を, 今の列に直す関数

    前のバージョンは, 学習用とテスト用に分けたフォルダの音声と点群で, フォルダの名前
    を列 label に入れていた. 今は列 folder_split (media.attach_splits) に入れ, label
    はその下のクラスのフォルダの名前にする

    Parameters
    ----------
    data: Data
        読み込んだデータ
    split: dict
        レシピの分割

    Returns
    ----------
    renewed: dict
        直した分割 (直す所が無ければ, そのまま)
    """
    record = data.source.get("folder_split")
    if record is None or split.get("method") != "given" or (
        split.get("column") != "label"
    ) or "label" in data.frame and (
        read_splits(data.frame["label"]).notna().all()
    ):
        return split
    renewed = {**split, "column": record["column"]}

    return renewed


def group_name(frame: pd.DataFrame, split: dict) -> str:
    """
    分割に使うグループの列の名前を, 表にあるかを確かめて返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    split: dict
        レシピの分割 (column がグループの列)

    Returns
    ----------
    column: str
        グループの列の名前

    Raises
    ----------
    ValueError
        グループの列を書いていない場合か, 表に無い場合
    """
    # 書いていない場合は書く案内, 表に無い場合は列の名前を挙げたエラー
    column = split.get("column")
    if not column:
        raise ValueError(
            "グループを使う分割には、グループの列 (split.column) を"
            "書いてください。"
        )
    if column not in frame.columns:
        raise ValueError(f"グループの列 (split.column) がありません: {column}")

    return column


def group_keys(values: pd.Series) -> pd.Series:
    """
    グループの列の値を, 同じグループなら同じ文字になる鍵にする関数

    値は型に依らない文字にそろえる. 会話 (発言の並び) の列では, 初めの user の
    発言までを鍵にする. 続きだけが違う会話を別のグループにすると, 学習に使っ
    た会話の始まりが検証用にも入り, 覚えた答えを書けるかを確かめることになる

    Parameters
    ----------
    values: pd.Series
        グループの列

    Returns
    ----------
    keys: pd.Series
        行ごとの鍵 (欠損の行は None)
    """
    keys = values.astype(str).where(values.notna(), None)
    starts = [conversation_start(value) for value in values]
    if any(start is not None for start in starts):
        keys = pd.Series([
            key if start is None else start for key, start in zip(keys, starts)
        ], index=values.index, dtype=object)

    return keys


def group_codes(frame: pd.DataFrame, split: dict) -> np.ndarray:
    """
    グループの列の値を, グループの番号にする関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    split: dict
        レシピの分割 (column がグループの列)

    Returns
    ----------
    codes: np.ndarray
        行ごとのグループの番号 (欠損の行は 1 つのグループ)

    Raises
    ----------
    ValueError
        グループの列が無い場合
    """
    # 欠損も 1 つの番号にする
    keys = group_keys(frame[group_name(frame, split)])
    codes, _ = pd.factorize(keys, use_na_sentinel=False)

    return codes


def fill_groups(
    groups: list, sizes: pd.Series, n_valid: int, n_test: int
) -> dict:
    """
    並べたグループを, 割合の件数に収まる限りテスト用と検証用に入れる
    関数

    Parameters
    ----------
    groups: list
        グループの鍵 (この順に入れる)
    sizes: pd.Series
        グループの鍵ごとの行の数
    n_valid: int
        検証用の行の数
    n_test: int
        テスト用の行の数

    Returns
    ----------
    labels: dict
        グループの鍵から分割の名前 (収まらないグループは学習用)
    """
    # テスト用, 検証用の順に, 合うかを確かめて入れる
    labels: dict = {}
    wanted = {"test": n_test, "valid": n_valid}
    filled = {"test": 0, "valid": 0}
    for group in groups:
        size = int(sizes[group])
        labels[group] = "train"
        for name in ("test", "valid"):
            after = filled[name] + size
            if wanted[name] > 0 and after <= wanted[name]:
                labels[group] = name
                filled[name] = after
                break

    return labels


def share_groups(
    groups: list, sizes: pd.Series, n_valid: int, n_test: int
) -> dict:
    """
    グループが少ないか大きくて割合の件数に収まらないときも, 検証用にグループを入
    れる関数

    同じ大きさの 6 つのグループは, 割合が 0.15 なら 1 つも収まらず, 全てが学習用に
    なる. そのようなときは, 小さいグループを 1 つ移す. テスト用は, 学習用に 2 つ以
    上残るときだけ移す (1 つのグループだけで学習すると, ほかのグループにも通じる
    ことを学べないため)

    Parameters
    ----------
    groups: list
        グループの鍵 (この順に入れる)
    sizes: pd.Series
        グループの鍵ごとの行の数
    n_valid: int
        検証用の行の数
    n_test: int
        テスト用の行の数

    Returns
    ----------
    labels: dict
        グループの鍵から分割の名前 (収まれば fill_groups と同じ)
    """
    # 3 つ以下で検証用が空くなら, テスト用を作らずに, 検証用から入れ直す
    labels = fill_groups(groups, sizes, n_valid, n_test)
    if n_valid and "valid" not in labels.values() and (
        len(groups) < FEW_GROUPS
    ):
        n_test = 0
        labels = fill_groups(groups, sizes, n_valid, n_test)
    for name, count, left in (("valid", n_valid, 1), ("test", n_test, 2)):
        rest = [group for group in groups if labels[group] == "train"]
        if count and name not in labels.values() and len(rest) > left:
            labels[min(rest, key=lambda group: int(sizes[group]))] = name

    return labels


def check_known_times(known: np.ndarray, noun: str) -> None:
    """
    日時が空のものを除いても, 時刻の順に分けられるかを確かめる関数

    Parameters
    ----------
    known: np.ndarray
        日時があるかの目印
    noun: str
        数えるものの呼び方 (行かグループ)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        空のものがあり, 日時のあるものが 1 つ以下の場合
    """
    if not known.all() and known.sum() < 2:
        raise ValueError(
            f"日時のある{noun}が 2 つ以上無いので、時刻の順に分けられません。"
            "日時を埋めるか、分割の欄で別の列か別の分け方を選んでください。"
        )


def group_time_splits(
    frame: pd.DataFrame, split: dict, roles: dict, valid: float, test: float
) -> pd.Series:
    """
    同じグループを 1 つの分割にまとめ, 現れた時刻の遅いグループを検証用
    とテスト用にする関数

    グループを最初の時刻 (同じなら値の文字) の順に並べ, 行を並べた位置で件数
    を切る. 境目をまたぐグループは, 時刻の順の分割の境目の時刻と同じく後ろの
    分割にそろえる. 日時が全て空のグループは学習用に置き, 割合は残りのグループ
    の行の数で決める

    Parameters
    ----------
    frame: pd.DataFrame
        表
    split: dict
        レシピの分割 (column がグループの列)
    roles: dict
        列の役割 (time)
    valid: float
        検証用の割合
    test: float
        テスト用の割合

    Returns
    ----------
    assigned: pd.Series
        行ごとの分割の名前

    Raises
    ----------
    ValueError
        グループの列か日時の列が無い場合と, 日時のあるグループが足りない場合
    """
    # グループの番号と, グループごとの最初の時刻と行の数
    time = roles.get("time")
    if not time or time not in frame.columns:
        raise ValueError(
            "グループと時刻の組の分割 (group_time) には日時の列が必要です。"
            "分割の欄で、時刻の順に分ける列を選んでください。"
        )
    codes = group_codes(frame, split)
    column = frame[split["column"]]
    times = pd.to_datetime(frame[time], utc=True).reset_index(drop=True)
    starts = times.groupby(codes).min()
    sizes = pd.Series(codes).value_counts()
    first = pd.Series(codes).drop_duplicates()
    names = as_text(column.iloc[first.index]).to_numpy()
    order = pd.DataFrame({
        "start": starts.reindex(first.to_numpy()).to_numpy(),
        "name": names, "code": first.to_numpy(),
    }).sort_values(["start", "name"], na_position="first", kind="stable")

    # 並べた位置の最後の行が入る分割 (日時の無いグループは学習用で, 数えない)
    known = order["start"].notna().to_numpy()
    check_known_times(known, "グループ")
    labels: dict = {code: "train" for code in order["code"][~known]}
    count = sum(int(sizes[code]) for code in order["code"][known])
    n_valid, n_test = split_counts(count, valid, test)
    end = 0
    for code in order["code"][known]:
        end += int(sizes[code])
        if end > count - n_test:
            labels[code] = "test"
        elif end > count - n_test - n_valid:
            labels[code] = "valid"
        else:
            labels[code] = "train"
    assigned = pd.Series(
        [labels[code] for code in codes], index=frame.index, dtype=object
    )

    return assigned


def stratified_group_splits(
    frame: pd.DataFrame, split: dict, roles: dict, n_valid: int,
    n_test: int, rng: np.random.Generator
) -> pd.Series:
    """
    同じグループを 1 つの分割にまとめ, 目的の列の値の割合を分割の間で
    近くする関数

    グループの層は, そのグループの行で最も多い目的の値 (同じ数なら文字の
    小さい値). 検証用とテスト用の件数を層の行の数に比例して配り, 層ごと
    に無作為に並べたグループを, 入れると配った件数に近づく限り入れる
    (少し超えてもよい). 層で配り残した件数と超えた件数は次の層に回し,
    全体で足りなければ学習用のグループを足す

    Parameters
    ----------
    frame: pd.DataFrame
        表
    split: dict
        レシピの分割 (column がグループの列)
    roles: dict
        列の役割 (target)
    n_valid: int
        検証用の行の数
    n_test: int
        テスト用の行の数
    rng: np.random.Generator
        グループを並べる乱数

    Returns
    ----------
    assigned: pd.Series
        行ごとの分割の名前

    Raises
    ----------
    ValueError
        グループの列か目的の列が無い場合と, 目的の値がほぼ全て違う場合
    """
    # グループごとの層 (最も多い目的の値)
    target = roles.get("target")
    if not target:
        raise ValueError(
            "グループの層化の分割 (stratified_group) には目的変数が必要です。"
        )
    codes = group_codes(frame, split)
    values = as_text(frame[target])
    distinct = values.nunique(dropna=False)
    if distinct > STRATA_LIMIT and distinct > len(values) * 0.5:
        raise ValueError(
            f"目的変数 {target} の値がほぼ全て違う ({distinct} 種類) ので、"
            "グループの層を作れません (回帰の値なら group にしてください)。"
        )
    table = pd.crosstab(codes, values.to_numpy())
    strata = table.idxmax(axis=1)
    sizes = pd.Series(codes).value_counts()

    # 層の行の数に比例して配り, 層ごとに入れる
    layers = sorted(strata.unique())
    members = [sorted(strata.index[strata == layer]) for layer in layers]
    rows = [int(sizes[group].sum()) for group in members]
    valid_shares = allocate(rows, n_valid)
    test_shares = allocate(
        [size - share for size, share in zip(rows, valid_shares)], n_test
    )
    labels = {group: "train" for group in strata.index}
    carry = {"test": 0, "valid": 0}
    for groups, v_count, t_count in zip(members, valid_shares, test_shares):
        groups = list(groups)
        rng.shuffle(groups)
        wanted = {"test": carry["test"] + t_count,
                  "valid": carry["valid"] + v_count}
        got = {"test": 0, "valid": 0}
        for group in groups:
            size = int(sizes[group])
            for name in ("test", "valid"):
                after = got[name] + size
                if abs(after - wanted[name]) < wanted[name] - got[name]:
                    labels[group] = name
                    got[name] = after
                    break
        carry = {name: wanted[name] - got[name] for name in carry}

    # 全体で足りなければ, 学習用のグループを全体の件数に近い順に足す
    for name, count in (("test", n_test), ("valid", n_valid)):
        top_up(labels, sizes, name, count)
    assigned = pd.Series(
        [labels[code] for code in codes], index=frame.index, dtype=object
    )

    return assigned


def top_up(labels: dict, sizes: pd.Series, name: str, count: int) -> None:
    """
    分割の行の数が全体の件数に届かない場合に, 学習用のグループを足す関数

    入れると件数に近づくグループを近い順に足す. 割合があるのに 0 件の
    場合は, 学習用にグループが残る限り, 件数に最も近いグループを 1 つ
    足す (split_counts の 1 件以上の決まりと同じ)

    Parameters
    ----------
    labels: dict
        グループの鍵から分割の名前 (書き換える)
    sizes: pd.Series
        グループの鍵ごとの行の数
    name: str
        足す分割の名前 (valid か test)
    count: int
        その分割の行の数

    Returns
    ----------
    None
    """
    # 学習用のグループを 1 つずつ, 件数に近づく限り
    while count > 0:
        filled = sum(int(sizes[g]) for g, n in labels.items() if n == name)
        rest = [g for g, n in labels.items() if n == "train"]
        if len(rest) < 2 or filled >= count:
            return
        best = min(rest, key=lambda g: (abs(filled + int(sizes[g]) - count),
                                        str(g)))
        after = filled + int(sizes[best])
        if filled and abs(after - count) >= count - filled:
            return
        labels[best] = name


def align_to_time(labels: pd.Series, times: pd.Series) -> pd.Series:
    """
    同じ時刻の行が分割をまたがないように, 分割の境目を時刻にそろえる関数

    店ごとの売上のように同じ時刻の行が複数ある場合, 件数で切ると境目の
    時刻が学習用と検証用の両方に入る (同じ日の他の店の値を学習に使う).
    境目の時刻の行は, 後ろの分割にそろえる

    Parameters
    ----------
    labels: pd.Series
        件数で決めた行ごとの分割の名前
    times: pd.Series
        行ごとの時刻 (欠損は件数で決めた分割のまま)

    Returns
    ----------
    aligned: pd.Series
        時刻ごとに 1 つの分割にした名前
    """
    # 時刻ごとに, その時刻の行の中で最も後ろの分割にそろえる
    rank = {"train": 0, "valid": 1, "test": 2}
    names = ["train", "valid", "test"]
    known = times.notna()
    level = labels.map(rank)
    latest = level[known].groupby(times[known]).transform("max")
    aligned = labels.copy()
    aligned[known] = latest.map(lambda k: names[int(k)])

    return aligned


def label_by_position(
    index: pd.Index, order: np.ndarray, n_valid: int, n_test: int
) -> pd.Series:
    """
    並べた順の最後の部分を検証用とテスト用にする関数

    Parameters
    ----------
    index: pd.Index
        行の名前
    order: np.ndarray
        行の位置の並べ方
    n_valid: int
        検証用の件数
    n_test: int
        テスト用の件数

    Returns
    ----------
    labels: pd.Series
        行ごとの分割の名前
    """
    # 並べた順の後ろからテスト用, その前を検証用に割り当てる
    count = len(order)
    names = np.array(["train"] * count, dtype=object)
    start = max(count - n_test - n_valid, 0)
    names[order[start:count - n_test]] = "valid"
    if n_test:
        names[order[count - n_test:]] = "test"
    labels = pd.Series(names, index=index)

    return labels


def anomaly_labels(values: pd.Series, target: str) -> pd.Series:
    """
    異常の検知の正解を, 異常は 1, 正常は 0 の整数にする関数

    Parameters
    ----------
    values: pd.Series
        欠けの無い正解の列の値
    target: str
        正解の列の名前 (エラーメッセージに使う)

    Returns
    ----------
    labels: pd.Series
        int64 の 0 と 1

    Raises
    ----------
    ValueError
        真偽値でも, 0 と 1 だけの数でもない場合
    """
    # 0 と 1 (か真偽値) に収まらない値 (分析の気付き label_invalid と同じ
    # 決まり)
    invalid = invalid_anomaly_labels(values)
    if invalid.any():
        examples = [
            str(value) for value in values[invalid].drop_duplicates()[:3]
        ]
        raise ValueError(
            f"異常の検知の正解の列 {target} は、異常を 1 か真、正常を 0 か偽"
            f"にしてください (他の値: {', '.join(examples)})。"
        )
    labels = values.astype("int64")

    return labels


def anomaly_target(
    frame: pd.DataFrame, target: str, unlabeled: str
) -> pd.DataFrame:
    """
    異常の検知の正解を 0 と 1 にし, 欠けた行を落とすか正常と見なす関数

    Parameters
    ----------
    frame: pd.DataFrame
        読み込んだ表
    target: str
        正解の列
    unlabeled: str
        欠けた行の扱い (drop と keep は落とし, normal は正常と見なす)

    Returns
    ----------
    result: pd.DataFrame
        正解を int64 の 0 と 1 にした表

    Raises
    ----------
    ValueError
        正解の値が 0 と 1 (か真偽値) でない場合
    """
    # 欠けの無い値の確認
    labeled = frame[target].notna()
    labels = anomaly_labels(frame.loc[labeled, target], target)

    # 欠けた行の扱い (normal は正常と見なす. 他は落とし, keep の行は後で
    # unlabeled の分割)
    if unlabeled == "normal":
        values = pd.Series(0, index=frame.index, dtype="int64")
        values.loc[labeled] = labels
        result = frame.copy()
    else:
        values = labels
        result = frame[labeled].copy()
    result[target] = values

    return result


def anomaly_counts(count: int, valid: float, test: float) -> tuple[int, int]:
    """
    異常の行の数を, 検証用とテスト用に割合の比で配る関数

    Parameters
    ----------
    count: int
        異常の行の数
    valid: float
        検証用の割合
    test: float
        テスト用の割合

    Returns
    ----------
    counts: tuple[int, int]
        検証用とテスト用の数 (合計は count. 両方の割合があり 2 件以上なら
        どちらも 1 件以上)

    Raises
    ----------
    ValueError
        異常の行があるのに, 検証用とテスト用の割合が共に 0 の場合
    """
    # 割合の比での四捨五入 (0.5 は切り上げ)
    if count and valid + test <= 0:
        raise ValueError(
            "異常の行を置く検証用かテスト用が必要です (valid か test の割合を"
            "0 より大きくする。異常の行は学習用に入れないため)。"
        )
    if not count:
        return 0, 0
    n_valid = int(np.floor(count * valid / (valid + test) + 0.5))
    if valid > 0 and test > 0 and count >= 2:
        n_valid = min(max(n_valid, 1), count - 1)
    counts = (n_valid, count - n_valid)

    return counts


def anomaly_splits(
    frame: pd.DataFrame, split: dict, target: Optional[str]
) -> pd.Series:
    """
    異常の検知の分割 (正常の行は無作為に分け, 異常の行は検証用とテスト用)
    をする関数

    Parameters
    ----------
    frame: pd.DataFrame
        正解を 0 と 1 にした表
    split: dict
        valid, test (割合), seed
    target: Optional[str]
        正解の列 (正解の無い表は None で, 全ての行を正常とする)

    Returns
    ----------
    assigned: pd.Series
        行ごとの分割の名前

    Raises
    ----------
    ValueError
        割合のエラーの場合と, 異常の行を置く分割が無い場合
    """
    # 割合の確認
    valid = float(split.get("valid", 0.2))
    test = float(split.get("test", 0.0))
    if valid < 0 or test < 0 or valid + test >= 1:
        raise ValueError(
            "valid と test の割合は 0 以上にし、合計を 1 未満にしてください。"
        )
    rng = np.random.default_rng(int(split.get("seed", 0)))
    anomalous = (
        (frame[target] == 1).to_numpy() if target
        else np.zeros(len(frame), dtype=bool)
    )

    # 正常の行は random と同じ分け方
    normal = frame.index[~anomalous]
    n_valid, n_test = split_counts(len(normal), valid, test)
    order = rng.permutation(len(normal))
    assigned = pd.Series("train", index=frame.index, dtype=object)
    assigned.loc[normal] = label_by_position(normal, order, n_valid, n_test)

    # 異常の行の検証用とテスト用への配り
    anomaly = frame.index[anomalous]
    a_valid, a_test = anomaly_counts(len(anomaly), valid, test)
    order = rng.permutation(len(anomaly))
    assigned.loc[anomaly] = label_by_position(anomaly, order, a_valid, a_test)

    return assigned


def row_id_name(data: Data, recipe: dict) -> str:
    """
    異常の検知, 効果を見積もる, 価格の最適化の行の id の列を確かめて
    名前を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        読み込んだレシピ

    Returns
    ----------
    name: str
        行の id の列 (レシピに無ければ行の位置の row_id)

    Raises
    ----------
    ValueError
        書いた列が無いか, 欠けか同じ値がある場合と, id を書かずに表に
        row_id の列がある場合
    """
    # レシピに無い場合の行の位置 (同じ名前の列は取り違えるのでエラー)
    columns = [str(name) for name in data.frame.columns]
    name = recipe.get("id")
    if not name:
        if ANOMALY_ID in columns:
            raise ValueError(
                f"表に {ANOMALY_ID} の列があります。行の id の列をレシピの id "
                "に書いてください。"
            )
        return ANOMALY_ID

    # 書いた列の確認 (1 つだけで, 欠けと同じ値が無い)
    if columns.count(name) != 1:
        raise ValueError(f"行の id の列 {name} がありません (か 2 つ以上)。")
    values = data.frame.iloc[:, columns.index(name)]
    if values.isna().any():
        raise ValueError(
            f"行の id の列 {name} に欠損があります ({int(values.isna().sum())}"
            " 行)。"
        )
    if values.duplicated().any():
        repeated = values[values.duplicated()].astype(str).unique()[:3]
        raise ValueError(
            f"行の id の列 {name} に同じ値があります (例: "
            f"{', '.join(repeated)})。"
        )

    return name


def id_values(data: Data, name: str, rows: list[int]) -> np.ndarray:
    """
    行の id の列の, 元の表での値を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    name: str
        行の id の列 (row_id で表に無ければ行の位置)
    rows: list[int]
        元のデータでの行の位置

    Returns
    ----------
    values: np.ndarray
        行ごとの元の値
    """
    # 表の列の元の値か, 行の位置
    columns = [str(column) for column in data.frame.columns]
    if name not in columns:
        values = np.asarray(rows, dtype=np.int64)
        return values
    values = data.frame.iloc[list(rows), columns.index(name)].to_numpy()

    return values


def anomaly_summary(
    data: Data, recipe: dict, target: Optional[str], frames: dict,
    positions: dict
) -> dict:
    """
    異常の検知の説明 (行の id の列, 正解の有る無し, 分割ごとの行の数) を
    作る関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        読み込んだレシピ
    target: Optional[str]
        正解の列 (正解の無い表は None)
    frames: dict
        分割ごとの表
    positions: dict
        分割ごとの, 元のデータでの行の位置

    Returns
    ----------
    summary: dict
        id, labeled, unlabeled, rows (分割ごとの normal, presumed,
        anomaly, unlabeled)
    """
    # 元の表で正解の欠けた行 (正解の無い表は全ての行)
    columns = [str(name) for name in data.frame.columns]
    missing = (
        data.frame.iloc[:, columns.index(target)].isna().to_numpy()
        if target else np.ones(len(data.frame), dtype=bool)
    )

    # 分割ごとの行の数
    rows = {}
    for split, frame in frames.items():
        counts = {"normal": 0, "presumed": 0, "anomaly": 0, "unlabeled": 0}
        if split == UNLABELED:
            counts["unlabeled"] = int(len(frame))
        else:
            presumed = int(missing[positions[split]].sum())
            anomaly = int((frame[target] == 1).sum()) if target else 0
            counts["presumed"] = presumed
            counts["anomaly"] = anomaly
            counts["normal"] = int(len(frame)) - presumed - anomaly
        rows[split] = counts
    summary = {
        "id": str(recipe.get("id") or ANOMALY_ID),
        "labeled": bool(target),
        "unlabeled": str(recipe["split"].get("unlabeled", "drop")),
        "rows": rows,
    }

    return summary


def anomaly_notes(
    split: dict, target: Optional[str], summary: dict
) -> list[str]:
    """
    割合を書いた検証用かテスト用に異常の行が無いことを, 分割ごとに注意に
    する関数

    Parameters
    ----------
    split: dict
        レシピの分割 (valid, test)
    target: Optional[str]
        正解の列 (正解の無い表は None で, 注意を出さない)
    summary: dict
        異常の検知の説明 (anomaly_summary の値)

    Returns
    ----------
    notes: list[str]
        異常の行が無い分割ごとの注意
    """
    # 正解の無い表は異常の行を持たないので出さない
    notes: list[str] = []
    if not target:
        return notes

    # 割合が 0 より大きい分割の異常の行の数 (分割が無い場合は 0)
    ratios = {"valid": float(split.get("valid", 0.2)),
              "test": float(split.get("test", 0.0))}
    for name, ratio in ratios.items():
        found = summary["rows"].get(name, {}).get("anomaly", 0)
        if ratio > 0 and not found:
            notes.append(NO_ANOMALY_NOTE.format(split=name))

    return notes


def treatment_name(data: Data, recipe: dict) -> str:
    """
    効果の見積もりの処置の列が表にあるかを確かめて名前を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        読み込んだレシピ

    Returns
    ----------
    name: str
        処置の列の名前

    Raises
    ----------
    ValueError
        列が無いか 2 つ以上ある場合
    """
    # 1 つだけある列
    name = str(recipe["treatment"])
    columns = [str(column) for column in data.frame.columns]
    if columns.count(name) != 1:
        raise ValueError(f"処置の列 {name} がありません (か 2 つ以上)。")

    return name


def original_treatment(
    data: Data, name: str, rows: list[int]
) -> pd.Series:
    """
    処置の列の, 元の表での値を 0 と 1 の整数にして返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    name: str
        処置の列
    rows: list[int]
        元のデータでの行の位置

    Returns
    ----------
    values: pd.Series
        行ごとの int64 の 0 と 1 (位置の順. 0 から始まる番号)

    Raises
    ----------
    ValueError
        欠けがある場合と, 0 と 1 (か真偽値) でない値がある場合
    """
    # 元の値の確認と 0 と 1
    columns = [str(column) for column in data.frame.columns]
    column = data.frame.iloc[list(rows), columns.index(name)]
    values = treatment_values(column.reset_index(drop=True), name)

    return values


def uplift_kind(data: Data, recipe: dict) -> str:
    """
    効果の見積もりの結果の種類を, レシピか結果の列の値から決める関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        読み込んだレシピ (target, outcome)

    Returns
    ----------
    kind: str
        binary か amount

    Raises
    ----------
    ValueError
        結果の列が無い場合と, 値が結果の種類に合わない場合
    """
    # 読み込んだ表の結果の列の欠けの無い値
    target = str(recipe["target"])
    columns = [str(column) for column in data.frame.columns]
    if columns.count(target) != 1:
        raise ValueError(f"結果の列 {target} がありません (か 2 つ以上)。")
    values = data.frame.iloc[:, columns.index(target)].dropna()
    kind = choose_outcome_kind(values, target, recipe.get("outcome"))

    return kind


def uplift_target(
    frame: pd.DataFrame, target: str, kind: str
) -> pd.DataFrame:
    """
    効果の見積もりの結果の欠けた行を落とし, 結果を書き出す型にする関数

    Parameters
    ----------
    frame: pd.DataFrame
        読み込んだ表
    target: str
        結果の列
    kind: str
        結果の種類 (binary か amount)

    Returns
    ----------
    result: pd.DataFrame
        結果の分かる行の表 (binary は int64 の 0 と 1)
    """
    # 欠けた行の除去 (keep の行は後で unlabeled の分割)
    labeled = frame[target].notna()
    result = frame[labeled].copy()
    result[target] = outcome_values(frame.loc[labeled, target], kind)

    return result


def split_ratios(split: dict) -> tuple[float, float]:
    """
    分割の検証用とテスト用の割合を確かめて返す関数

    Parameters
    ----------
    split: dict
        valid, test (割合)

    Returns
    ----------
    valid: float
        検証用の割合
    test: float
        テスト用の割合

    Raises
    ----------
    ValueError
        割合が負か, 合計が 1 以上の場合
    """
    # 0 以上で, 合計が 1 未満
    valid = float(split.get("valid", 0.2))
    test = float(split.get("test", 0.0))
    if valid < 0 or test < 0 or valid + test >= 1:
        raise ValueError(
            "valid と test の割合は 0 以上にし、合計を 1 未満にしてください。"
        )

    return valid, test


def layer_splits(
    keys: np.ndarray, valid: float, test: float, rng: np.random.Generator
) -> np.ndarray:
    """
    行の数に割合をかけた検証用とテスト用の数を, 層の行の数に比例して配る
    関数 (最大剰余法. 層の中は無作為)

    Parameters
    ----------
    keys: np.ndarray
        行ごとの層の値
    valid: float
        検証用の割合
    test: float
        テスト用の割合
    rng: np.random.Generator
        層の中の順の乱数 (層の値の順に続けて使う)

    Returns
    ----------
    assigned: np.ndarray
        行ごとの分割の名前
    """
    # 層ごとの比例配分 (層化の分割と同じ)
    n_valid, n_test = split_counts(len(keys), valid, test)
    layers = sorted(set(keys))
    members = [np.flatnonzero(keys == layer) for layer in layers]
    sizes = [len(rows) for rows in members]
    valid_shares = allocate(sizes, n_valid)
    test_shares = allocate(
        [size - share for size, share in zip(sizes, valid_shares)], n_test
    )
    assigned = np.array(["train"] * len(keys), dtype=object)
    for rows, v_count, t_count in zip(members, valid_shares, test_shares):
        order = rng.permutation(len(rows))
        labels = label_by_position(
            pd.RangeIndex(len(rows)), order, v_count, t_count
        )
        assigned[rows] = labels.to_numpy()

    return assigned


def move_one(
    assigned: np.ndarray, members: np.ndarray, keys: np.ndarray,
    donor: str, name: str, rng: np.random.Generator
) -> None:
    """
    群の行を 1 つ, 別の分割から群の行の無い分割に移す関数

    移すのは, 移す元の分割の中で群の行の最も多い層の行を 1 つ無作為に
    (同じ数なら層の値の文字の順の先)

    Parameters
    ----------
    assigned: np.ndarray
        行ごとの分割の名前 (書き換える)
    members: np.ndarray
        群の行の位置
    keys: np.ndarray
        行ごとの層の値
    donor: str
        移す元の分割
    name: str
        移す先の分割
    rng: np.random.Generator
        行を選ぶ乱数

    Returns
    ----------
    None
    """
    # 移す元の群の行の, 最も多い層
    pool = members[assigned[members] == donor]
    layers, counts = np.unique(keys[pool], return_counts=True)
    layer = layers[int(np.argmax(counts))]
    candidates = pool[keys[pool] == layer]
    chosen = int(candidates[int(rng.integers(len(candidates)))])
    assigned[chosen] = name


def uplift_splits(
    frame: pd.DataFrame, split: dict, target: str, kind: str,
    treated: np.ndarray
) -> pd.Series:
    """
    効果の見積もりの分割 (処置で層を作り, 全ての分割に処置の群と対照の群
    を置く) をする関数

    Parameters
    ----------
    frame: pd.DataFrame
        結果の分かる行の表
    split: dict
        valid, test (割合), seed
    target: str
        結果の列
    kind: str
        結果の種類 (binary は処置と結果の組で層を作る)
    treated: np.ndarray
        行ごとの処置の群か (真偽)

    Returns
    ----------
    assigned: pd.Series
        行ごとの分割の名前

    Raises
    ----------
    ValueError
        割合のエラーの場合と, 群の行が置く分割の数より少ない場合
    """
    # 割合の確認と層 (binary は処置と結果の組)
    valid, test = split_ratios(split)
    rng = np.random.default_rng(int(split.get("seed", 0)))
    keys = np.where(treated, "1", "0").astype(object)
    if kind == "binary":
        keys = keys + "/" + frame[target].astype(str).to_numpy()

    # 層ごとの比例配分 (層化の分割と同じ)
    assigned = layer_splits(keys, valid, test, rng)

    # 置く分割の全てに, 処置の群と対照の群の行を 1 つ以上
    needed = ["train"] + [
        name for name, ratio in (("valid", valid), ("test", test))
        if ratio > 0
    ]
    for flag, label in ((True, "処置群"), (False, "対照群")):
        group = np.flatnonzero(treated == flag)
        if len(group) < len(needed):
            raise ValueError(
                f"{label}の行が {len(group)} 行で、置く分割 "
                f"({', '.join(needed)}) の数より少ないです (全ての分割に"
                "処置群と対照群が必要なため。記録を足すか、valid と test "
                "の割合を見直す)。"
            )
        for name in needed:
            counts = {n: int((assigned[group] == n).sum()) for n in needed}
            if counts[name]:
                continue
            donor = max(needed, key=lambda n: (counts[n], -needed.index(n)))
            move_one(assigned, group, keys, donor, name, rng)
    result = pd.Series(assigned, index=frame.index, dtype=object)

    return result


def check_uplift_groups(split: dict, treatment: str, frames: dict) -> None:
    """
    手順の後の, 置く分割の全てに処置の群と対照の群があるかを確かめる関数

    分割の後の手順で行を絞ると, 分割の群が欠けうるため

    Parameters
    ----------
    split: dict
        レシピの分割 (valid, test)
    treatment: str
        処置の列
    frames: dict
        分割ごとの表 (処置の列は 0 と 1)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        学習用か, 割合が 0 より大きい分割に, 群の行が無い場合
    """
    # 学習用と割合を書いた分割
    needed = ["train"] + [
        name for name in ("valid", "test")
        if float(split.get(name, 0.2 if name == "valid" else 0.0)) > 0
    ]
    for name in needed:
        values = frames[name][treatment] if name in frames else pd.Series(
            [], dtype="int64"
        )
        for flag, label in ((1, "処置群"), (0, "対照群")):
            if not (values == flag).any():
                raise ValueError(
                    f"手順の後の {name} に{label}の行がありません (分割の後の"
                    "手順で行を絞らないか、分割の前に絞る)。"
                )


def uplift_summary(
    recipe: dict, roles: dict, kind: str, frames: dict
) -> dict:
    """
    効果の見積もりの説明 (行の id の列, 処置の列, 結果の種類, 分割ごとの
    群の行の数と結果の平均) を作る関数

    Parameters
    ----------
    recipe: dict
        読み込んだレシピ
    roles: dict
        列の役割 (target, treatment, id)
    kind: str
        結果の種類
    frames: dict
        分割ごとの表 (処置の列は 0 と 1)

    Returns
    ----------
    summary: dict
        id, treatment, outcome, unlabeled, splits (分割ごとの treated,
        control, treated_mean, control_mean, effect)
    """
    # 分割ごとの群の行の数と結果の平均 (unlabeled は数だけ)
    target = roles["target"]
    treatment = roles["treatment"]
    splits = {}
    for name, frame in frames.items():
        treated = (frame[treatment] == 1).to_numpy()
        entry = {
            "treated": int(treated.sum()),
            "control": int((~treated).sum()),
            "treated_mean": None, "control_mean": None, "effect": None,
        }
        if name != UNLABELED:
            values = frame[target].to_numpy(dtype=float)
            if entry["treated"]:
                entry["treated_mean"] = float(values[treated].mean())
            if entry["control"]:
                entry["control_mean"] = float(values[~treated].mean())
            if entry["treated"] and entry["control"]:
                entry["effect"] = (
                    entry["treated_mean"] - entry["control_mean"]
                )
        splits[name] = entry
    summary = {
        "id": str(roles["id"]),
        "treatment": str(treatment),
        "outcome": kind,
        "unlabeled": str(recipe["split"].get("unlabeled", "drop")),
        "splits": splits,
    }

    return summary


def role_column(data: Data, name: str, label: str) -> pd.Series:
    """
    読み込んだ表に役割の列が 1 つだけあることを確かめて返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    name: str
        列の名前
    label: str
        列の呼び名 (エラーメッセージに使う)

    Returns
    ----------
    column: pd.Series
        その列の全ての行 (元の値)

    Raises
    ----------
    ValueError
        列が無いか 2 つ以上ある場合
    """
    # 1 つだけある列 (同じ名前の列は取り違えるのでエラー)
    columns = [str(column) for column in data.frame.columns]
    if columns.count(name) != 1:
        raise ValueError(f"{label} {name} がありません (か 2 つ以上)。")
    column = data.frame.iloc[:, columns.index(name)]

    return column


def price_roles(data: Data, recipe: dict) -> dict:
    """
    価格の最適化の値段, 原価, 商品の id の列を, 読み込んだ表の全ての
    行で確かめて役割の名前を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        読み込んだレシピ (price, cost, product)

    Returns
    ----------
    roles: dict
        price と, 書いた場合の cost と product の列の名前

    Raises
    ----------
    ValueError
        列が無い場合, 値が決まりに合わない場合, 表に元の値段の列
        (price_raw) と同じ名前の列がある場合
    """
    # 元の値段の列の名前の空き
    columns = [str(column) for column in data.frame.columns]
    if RAW_PRICE in columns:
        raise ValueError(
            f"表に {RAW_PRICE} の列があります。書き出しの元の値段の列と"
            "重なるので、列の名前を変えてください。"
        )

    # 値段, 原価, 商品の id の値 (欠けと値のエラーは全ての行で)
    roles = {"price": str(recipe["price"])}
    price_values(
        role_column(data, roles["price"], "値段の列"), roles["price"]
    )
    if recipe.get("cost"):
        roles["cost"] = str(recipe["cost"])
        cost_values(role_column(data, roles["cost"], "原価の列"), roles["cost"])
    if recipe.get("product"):
        roles["product"] = str(recipe["product"])
        product_values(
            role_column(data, roles["product"], "商品の id の列"),
            roles["product"]
        )

    return roles


def original_values(data: Data, name: str, rows: list[int]) -> np.ndarray:
    """
    役割の列の, 元の表での値を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    name: str
        列の名前 (表にあるもの)
    rows: list[int]
        元のデータでの行の位置

    Returns
    ----------
    values: np.ndarray
        行ごとの元の値
    """
    # 行の位置の元の値
    columns = [str(column) for column in data.frame.columns]
    values = data.frame.iloc[list(rows), columns.index(name)].to_numpy()

    return values


def price_target(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """
    価格の最適化の売れた数の欠けた行を落とし, 値を確かめる関数

    Parameters
    ----------
    frame: pd.DataFrame
        読み込んだ表
    target: str
        売れた数の列

    Returns
    ----------
    result: pd.DataFrame
        売れた数の分かる行の表

    Raises
    ----------
    ValueError
        売れた数が数でない場合と, 負か無限大の値がある場合
    """
    # 欠けた行の除去 (keep の行は後で unlabeled の分割)
    labeled = frame[target].notna()
    units_values(frame.loc[labeled, target], target)
    result = frame[labeled]

    return result


def price_splits(
    frame: pd.DataFrame, split: dict, prices: np.ndarray
) -> pd.Series:
    """
    価格の最適化の分割 (値段の段で層を作る) をする関数

    Parameters
    ----------
    frame: pd.DataFrame
        売れた数の分かる行の表
    split: dict
        valid, test (割合), seed
    prices: np.ndarray
        行ごとの元の値段

    Returns
    ----------
    assigned: pd.Series
        行ごとの分割の名前

    Raises
    ----------
    ValueError
        割合のエラーの場合
    """
    # 値段の段ごとの比例配分
    valid, test = split_ratios(split)
    rng = np.random.default_rng(int(split.get("seed", 0)))
    assigned = layer_splits(price_layers(prices), valid, test, rng)
    result = pd.Series(assigned, index=frame.index, dtype=object)

    return result


def price_summary(recipe: dict, roles: dict, frames: dict) -> dict:
    """
    価格の最適化の説明 (役割の列, 値段の手順, 分割ごとの値段の範囲と
    売れた数の平均) を作る関数

    Parameters
    ----------
    recipe: dict
        当てはめた値を含むレシピ
    roles: dict
        列の役割 (target, price, id と, 書いた場合の cost, product)
    frames: dict
        分割ごとの表 (元の値段の列 price_raw を持つ)

    Returns
    ----------
    summary: dict
        id, price, raw, cost, product, unlabeled, steps, splits (分割ごとの
        rows, products, price_min, price_max, prices, units_mean, cost_mean)
    """
    # 分割ごとの値段の範囲と売れた数の平均 (unlabeled は売れた数を除く)
    cost = roles.get("cost")
    product = roles.get("product")
    splits = {}
    for name, frame in frames.items():
        raw = frame[RAW_PRICE].to_numpy(dtype=float)
        splits[name] = {
            "rows": int(len(frame)),
            "products": int(frame[product].nunique()) if product else None,
            "price_min": float(raw.min()),
            "price_max": float(raw.max()),
            "prices": int(len(np.unique(raw))),
            "units_mean": None if name == UNLABELED else float(
                frame[roles["target"]].to_numpy(dtype=float).mean()
            ),
            "cost_mean": float(
                frame[cost].to_numpy(dtype=float).mean()
            ) if cost else None,
        }

    # 値段の列にかけた値段の手順 (順のとおり)
    steps = [
        spec["op"] for spec in recipe["steps"]
        if spec["op"] in PRICE_STEPS
        and roles["price"] in spec.get("state", {}).get("columns", [])
    ]
    summary = {
        "id": str(roles["id"]),
        "price": roles["price"],
        "raw": RAW_PRICE,
        "cost": cost,
        "product": product,
        "unlabeled": str(recipe["split"].get("unlabeled", "drop")),
        "steps": steps,
        "splits": splits,
    }

    return summary


def price_frame(
    data: Data, roles: dict, frame: pd.DataFrame, rows: list[int]
) -> None:
    """
    表に元の値段, 原価, 商品の id の元の値を置く関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    roles: dict
        列の役割 (price と, 書いた場合の cost, product)
    frame: pd.DataFrame
        置く表 (書き換える)
    rows: list[int]
        表の行の, 元のデータでの位置

    Returns
    ----------
    None
    """
    # 元の値段と原価は float64, 商品の id は元の値
    frame[RAW_PRICE] = original_values(
        data, roles["price"], rows
    ).astype("float64")
    if roles.get("cost"):
        frame[roles["cost"]] = original_values(
            data, roles["cost"], rows
        ).astype("float64")
    if roles.get("product"):
        frame[roles["product"]] = original_values(
            data, roles["product"], rows
        )


def demand_roles(data: Data, recipe: dict) -> tuple[dict, pd.DataFrame]:
    """
    需要の予測の商品の id, 日付, 売れた数, 在庫の数の列を, 読み込んだ表の
    全ての行で確かめ, 役割の名前と行ごとの期間の合計を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        読み込んだレシピ (target, product, date, stock, horizon, interval)

    Returns
    ----------
    roles: dict
        product, time (日付の列) と, 書いた場合の stock の列の名前
    windows: pd.DataFrame
        読み込んだ表の行の位置の順の demand, previous, decision,
        stockout, day

    Raises
    ----------
    ValueError
        列が無い場合, 値が決まりに合わない場合, 表に先の期間と前の期間の
        合計の列と同じ名前の列がある場合
    """
    # 先の期間と前の期間の合計の列の名前の空き
    columns = [str(column) for column in data.frame.columns]
    for name in (DEMAND, PREVIOUS):
        if name in columns:
            raise ValueError(
                f"表に {name} の列があります。書き出しの期間の合計の列と"
                "重なるので、列の名前を変えてください。"
            )

    # 役割の列 (同じ名前の列が 2 つ以上ならエラー) と期間の合計
    roles = {
        "product": str(recipe["product"]), "time": str(recipe["date"])
    }
    if recipe.get("stock"):
        roles["stock"] = str(recipe["stock"])
    frame = data.frame.copy(deep=False)
    frame.columns = columns
    horizon, interval = demand_periods(recipe)
    windows = check_demand_values(
        frame, {**roles, "target": str(recipe["target"]),
                "date": roles["time"]}, horizon, interval
    )

    return roles, windows


def check_demand_steps(steps: list) -> None:
    """
    需要の予測の過去の値の列 (lag) が値を学ぶ最初の手順より前にあることを
    確かめる関数

    Parameters
    ----------
    steps: list
        レシピの手順

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        値を学ぶ手順より後に lag がある場合
    """
    # 分割の前の手順は日ごとの全ての行にかける (後の手順は発注を決める日
    # の行だけ)
    head = first_fit(steps)
    late = [
        number for number, spec in enumerate(steps, 1)
        if spec["op"] == "lag" and number > head
    ]
    if late:
        raise ValueError(
            f"「{NO_LEAD_TASK_NAMES['demand']}」のタスクでは、{quoted_step('lag')}の手順を、"
            "値を学ぶ最初の手順より前に置いてください (手順 "
            f"{', '.join(map(str, late))})。過去の"
            "販売数は日ごとの全ての行でラグを取り、発注を決める日の行に"
            "絞るのはその後のためです。"
        )


def demand_splits(
    days: pd.Series, split: dict, horizon: int
) -> pd.Series:
    """
    需要の予測の分割 (発注を決める日の時刻の順) をし, 先の期間が後の
    分割の最初の日に届く行に境目の目印を付ける関数

    Parameters
    ----------
    days: pd.Series
        発注を決める日の行ごとの日
    split: dict
        valid, test (割合)
    horizon: int
        先の期間の日数

    Returns
    ----------
    assigned: pd.Series
        行ごとの分割の名前 (境目をまたぐ行は BOUNDARY)

    Raises
    ----------
    ValueError
        割合のエラーの場合
    """
    # 時刻の順の分割 (同じ日の行は後ろの分割にそろえる)
    split_ratios(split)
    frame = pd.DataFrame({TIME_COLUMN: days})
    assigned = assign_splits(
        frame, {**split, "method": "time"}, {"time": TIME_COLUMN}
    ).astype(object)

    # 先の期間 (その日から horizon 日) が後の分割の最初の日に届く行
    reach = days + pd.Timedelta(days=horizon - 1)
    for position, name in enumerate(SPLITS[:-1]):
        later = days[assigned.isin(SPLITS[position + 1:])]
        if later.empty:
            continue
        crossing = (assigned == name) & (reach >= later.min())
        assigned[crossing] = BOUNDARY

    return assigned


def demand_frame(
    data: Data, roles: dict, windows: pd.DataFrame, frame: pd.DataFrame,
    rows: list[int]
) -> None:
    """
    表に先の期間と前の期間の合計, 日付, 商品の id, 在庫の数の元の値を
    置き, 日ごとの売れた数の列を落とす関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    roles: dict
        列の役割 (target, product, time と, 書いた場合の stock)
    windows: pd.DataFrame
        行ごとの期間の合計 (demand_roles)
    frame: pd.DataFrame
        置く表 (書き換える)
    rows: list[int]
        表の行の, 元のデータでの位置

    Returns
    ----------
    None
    """
    # 合計は float64, 日付は日ごとの日時, 商品の id は元の値
    picked = windows.iloc[list(rows)]
    if roles["target"] in frame.columns:
        del frame[roles["target"]]
    frame[DEMAND] = picked["demand"].to_numpy(dtype="float64")
    frame[PREVIOUS] = picked["previous"].to_numpy(dtype="float64")
    frame[roles["time"]] = picked["day"].to_numpy()
    frame[roles["product"]] = original_values(data, roles["product"], rows)
    if roles.get("stock"):
        frame[roles["stock"]] = original_values(
            data, roles["stock"], rows
        ).astype("float64")


def demand_pending(windows: pd.DataFrame) -> np.ndarray:
    """
    発注を決める日の行のうち, 先の期間の売れた数が揃わない行 (記録の終わり
    の行など) の目印を返す関数

    Parameters
    ----------
    windows: pd.DataFrame
        行ごとの期間の合計 (demand_roles)

    Returns
    ----------
    pending: np.ndarray
        読み込んだ表の行の位置の順の目印
    """
    # 前の期間は揃い, 先の期間の合計が無い行
    pending = (windows["decision"] & windows["demand"].isna()).to_numpy()

    return pending


def demand_skipped(windows: pd.DataFrame, result: pd.DataFrame) -> dict:
    """
    発注を決める日の行のうち, 前の期間が揃わない行と, 先の期間が分割の
    境目をまたぐ行の数を数える関数

    Parameters
    ----------
    windows: pd.DataFrame
        行ごとの期間の合計 (demand_roles)
    result: pd.DataFrame
        分割の列を持つ, 手順をかけた表

    Returns
    ----------
    skipped: dict
        previous (前の期間が揃わない行), boundary (境目をまたぐ行)
    """
    # 発注を決める日のうち前の期間の無い行と, 境目の目印の行
    lacking = windows["scheduled"] & ~windows["decision"]
    skipped = {
        "previous": int(lacking.sum()),
        "boundary": int((result[SPLIT_COLUMN] == BOUNDARY).sum()),
    }

    return skipped


def demand_summary(
    recipe: dict, roles: dict, windows: pd.DataFrame, frames: dict,
    positions: dict, skipped: dict
) -> dict:
    """
    需要の予測の説明 (役割の列, 期間, 分割ごとの発注を決める日の範囲と
    合計の平均) を作る関数

    Parameters
    ----------
    recipe: dict
        当てはめた値を含むレシピ
    roles: dict
        列の役割 (target, product, time, id と, 書いた場合の stock)
    windows: pd.DataFrame
        行ごとの期間の合計 (demand_roles)
    frames: dict
        分割ごとの表 (先の期間と前の期間の合計の列を持つ)
    positions: dict
        分割ごとの行の, 元のデータでの位置
    skipped: dict
        落とした行の数 (previous, boundary)

    Returns
    ----------
    summary: dict
        id, product, date, units, stock, target, previous, horizon,
        interval, unlabeled, skipped, splits (分割ごとの rows, products,
        date_min, date_max, demand_mean, previous_mean, stockout)
    """
    # 分割ごとの発注を決める日の範囲と合計の平均 (unlabeled は先の期間の
    # 合計を除く)
    horizon, interval = demand_periods(recipe)
    stock = roles.get("stock")
    splits = {}
    for name, frame in frames.items():
        days = pd.to_datetime(frame[roles["time"]])
        picked = windows.iloc[positions[name]]
        splits[name] = {
            "rows": int(len(frame)),
            "products": int(frame[roles["product"]].nunique()),
            "date_min": days.min().strftime("%Y-%m-%d"),
            "date_max": days.max().strftime("%Y-%m-%d"),
            "demand_mean": None if name == UNLABELED else float(
                frame[DEMAND].to_numpy(dtype=float).mean()
            ),
            "previous_mean": float(
                frame[PREVIOUS].to_numpy(dtype=float).mean()
            ),
            "stockout": int(
                (picked["stockout"].to_numpy() > 0).sum()
            ) if stock else None,
        }
    summary = {
        "id": str(roles["id"]),
        "product": roles["product"],
        "date": roles["time"],
        "units": roles["target"],
        "stock": stock,
        "target": DEMAND,
        "previous": PREVIOUS,
        "horizon": horizon,
        "interval": interval,
        "unlabeled": str(recipe["split"].get("unlabeled", "drop")),
        "skipped": skipped,
        "splits": splits,
    }

    return summary


def shape_data(
    data: Data, recipe: dict, upto: Optional[int] = None
) -> tuple[Data, list[str]]:
    """
    レシピの先頭の表を整える手順 (行の集計, 記録の無い日の 0 埋め) を
    読み込んだ表にかけ, 整えた表を読み込んだ表とするデータを返す関数.
    数値の配列では, 1 件に 1 つの値の正解の列の欠損を読み直す. 分割のフォルダが
    1 つだけになったデータでは, レシピの使う分け方の列を足す

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        読み込んだレシピ
    upto: Optional[int] = None
        この数の手順までを見る (None は全て)

    Returns
    ----------
    shaped: Data
        整えた表のデータ (表を整える手順も読み直す列も無ければ data の
        まま)
    notes: list[str]
        分け方の列を足したことの文と, 手順ごとの文 (まとめた行の数, 埋めた日数
        など)

    Raises
    ----------
    ValueError
        表と時系列でない種類に表を整える手順がある場合と, 手順が失敗した
        場合と, 分割のフォルダが学習用でないものだけの場合
    """
    # 書いた分け方の部品は, この部品を使う側なので使うときに読む
    from ml_eda.writtensplit import with_lone_split

    # 表を整える手順の無いレシピは, 読み込んだデータのまま
    data = with_missing_values(data, recipe)
    data, told = with_lone_split(data, recipe["split"])
    steps = recipe["steps"] if upto is None else recipe["steps"][:upto]
    count = shape_count(steps)
    if not count:
        return data, told
    if data.item_loader is not None or data.kind not in (
        "table", "timeseries"
    ):
        names = "と".join(sorted({
            quoted_step(spec["op"]) for spec in steps[:count]
        }))
        raise ValueError(
            f"{names}は、表と時系列のデータだけで使えます。このデータの"
            "種類では、手順から外してください。"
        )
    for spec in steps[:count]:
        spec["state"] = {}
    frame, notes = shape_frame(data.frame, steps[:count])
    shaped = replace(data, frame=frame)

    return shaped, notes


def first_fit(steps: list) -> int:
    """
    値を学ぶ最初の手順の位置を返す関数

    Parameters
    ----------
    steps: list
        レシピの手順

    Returns
    ----------
    position: int
        最初の値を学ぶ手順の位置 (無ければ手順の数)
    """
    # それより前の手順は, 分割の前に全体にかけられる
    position = next(
        (k for k, spec in enumerate(steps) if STEPS[spec["op"]].fit),
        len(steps)
    )

    return position


def split_time_column(
    frame: pd.DataFrame, split: dict, roles: dict,
    counted: Optional[str] = None
) -> Optional[str]:
    """
    レシピの分割に書いた, 時刻の順に分ける日時の列の名前を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        手順をかける前の表 (列の名前は文字)
    split: dict
        レシピの分割 (time が時刻の順に分ける列)
    roles: dict
        列の役割 (時系列として読んだ場合は time が読み方の日時の列)
    counted: Optional[str] = None
        読み込みが作った, 時刻の番号の列 (数でもその順に分けられる)

    Returns
    ----------
    name: Optional[str]
        日時の列の名前 (書いていないか, 時刻の順に分けない分割なら None)

    Raises
    ----------
    ValueError
        時刻の順に分ける分割で, 書いた列が表に無い場合, 日時として読めない
        場合 (数の列を含む) と, 時系列として読んだ日時の列と違う場合
    """
    # 空の文字は書いていないものと同じ扱い. 時刻の順に分けない分割では
    # 使わず, 確かめない (画面で分割の方法だけを選び直した場合など)
    column = split.get("time")
    name = None if column is None or column == "" else str(column)
    if name is None or split.get("method") not in ("time", "group_time"):
        return None
    if name not in frame.columns:
        raise ValueError(
            f"分割に書いた時刻の列「{name}」が、表にありません。列の名前を"
            "確認してください。"
        )

    # 数の列はエポック秒として黙って読まれるので, 日時の型か, 欠損でない
    # 値が全て日時として読める文字の列だけ
    values = frame[name]
    readable = name == counted or (
        pd.api.types.is_datetime64_any_dtype(values)
    )
    if not readable and not pd.api.types.is_numeric_dtype(values):
        present = values.dropna()
        parsed = pd.to_datetime(
            present.astype(str), errors="coerce", format="mixed", utc=True
        )
        readable = bool(parsed.notna().all()) and not present.empty
    if not readable:
        raise ValueError(
            f"時刻の順に分ける列「{name}」を、日時として読めません。日付か"
            "日時の列を選んでください。"
        )

    # 時系列として読んだデータは, 先読みの時刻 (正解の時刻) も読み方の
    # 日時の列で数えるので, 別の列で分けると黙ってずれる
    time = roles.get("time")
    if time and time != name:
        raise ValueError(
            f"時系列として読んだデータは、読み方の日時の列「{time}」の順に"
            f"分けます。分割の時刻の列を「{time}」にするか、空にしてくださ"
            "い。"
        )

    return name


def group_column(frame: pd.DataFrame, recipe: dict) -> Optional[str]:
    """
    レシピの分割に書いたグループの列の名前を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        手順をかける前の表 (列の名前は文字)
    recipe: dict
        レシピ (split.column がグループの列. 前後の行の値を並べる手順が作る,
        回の番号の列でもよい)

    Returns
    ----------
    name: Optional[str]
        グループの列の名前 (書いていなければ None)

    Raises
    ----------
    ValueError
        書いた列が表に無い場合
    """
    # 空の文字は書いていないものと同じ扱い (画面で選び直した場合など)
    split = recipe["split"]
    column = split.get("column")
    name = None if column is None or column == "" else str(column)
    known = [*frame.columns, *made_runs(recipe["steps"])]
    if name is not None and name not in known:
        kind = "分け方" if split.get("method") == "given" else "グループ"
        raise ValueError(
            f"{kind}の列 (split.column) がありません: {name}。今のデータにある列"
            "か、分割の方法を選び直してください。"
        )

    return name


def count_overlap(keys: pd.Series, splits: pd.Series) -> dict:
    """
    同じ値が複数の分割にまたがる様子を数える関数

    Parameters
    ----------
    keys: pd.Series
        行ごとの値 (グループや画像のハッシュ. 欠損は数えない)
    splits: pd.Series
        行ごとの分割の名前 (keys と同じ並び)

    Returns
    ----------
    overlap: dict
        values (またがる値の数), rows (その値を持つ行の数), examples
        (またがる値の例)
    """
    # 値ごとの分割の数が 2 以上のものの集計
    known = keys.notna().to_numpy()
    frame = pd.DataFrame({
        "key": keys[known].astype(str).to_numpy(),
        "split": splits[known].to_numpy(),
    })
    spans = frame.groupby("key", sort=True)["split"].nunique()
    shared = spans[spans > 1].index
    overlap = {
        "values": int(len(shared)),
        "rows": int(frame["key"].isin(shared).sum()),
        "examples": [str(key) for key in shared[:OVERLAP_EXAMPLES]],
    }

    return overlap


def undated_rows(
    data: Data, recipe: dict, result: pd.DataFrame, taken: bool
) -> tuple[str, int, int]:
    """
    時刻の順の分割で, 日時が空なので学習用に置いた行を数える関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        レシピ
    result: pd.DataFrame
        分割の列と元の行の位置の列を持つ, 手順をかけた表
    taken: bool
        列に書いた分け方で, 学習用から検証用に取ったか

    Returns
    ----------
    undated: tuple[str, int, int]
        日時の列の名前 (時刻の順に分けなければ空) と, 学習用に置いた行の数
        (グループと時刻の組では, 日時が全て空のグループの行) と, 割合をかけた
        行の数
    """
    # 需要の予測は, 日付が空の行があると読むときに止まる
    split = recipe["split"]
    method = split.get("method", "random")
    part = split.get(TRAIN_PART) or {} if taken else split
    time = part.get("time") or data.roles.get("time")
    names = [str(name) for name in data.frame.columns]
    if time not in names or recipe["task"] == "demand" or (
        method != "group_time" and part.get("method") != "time"
    ):
        return "", 0, len(result)
    if taken:
        result = result[result[SPLIT_COLUMN] != "test"]
    rows = data.frame.iloc[result[ROW_COLUMN].to_numpy()]
    empty = pd.to_datetime(
        rows.iloc[:, names.index(time)], utc=True
    ).isna().reset_index(drop=True)
    if method == "group_time":
        rows = rows.set_axis(names, axis=1)
        empty = empty.groupby(group_codes(rows, split)).transform("all")
    count = int(empty.sum())
    undated = (str(time), count, len(empty) - count)

    return undated


def undated_text(name: str, count: int, rest: int, grouped: bool) -> str:
    """
    日時が空の行を学習用に入れたことを伝える文を作る関数

    Parameters
    ----------
    name: str
        日時の列の名前
    count: int
        学習用に入れた行の数
    rest: int
        割合をかけた行の数
    grouped: bool
        グループと時刻の組の分割か

    Returns
    ----------
    text: str
        画面に出す文
    """
    what = f"「{name}」がどの行も空のグループの {count:,} 行" if grouped else (
        f"「{name}」が空の {count:,} 行"
    )
    text = (
        f"{what}は、時刻の順が決まらないので学習用に入れました。割合は、残りの "
        f"{rest:,} 行で決めています。使わないなら、"
        f"{quoted_step('filter_rows')}で「{name}」に値のある行だけを残してくだ"
        "さい。"
    )

    return text


def split_notes(
    split: dict, result: pd.DataFrame, count: int
) -> list[str]:
    """
    グループでまとめた分割の件数が, 割合から大きく外れたことを注意にする
    関数

    Parameters
    ----------
    split: dict
        レシピの分割 (method, valid, test)
    result: pd.DataFrame
        分割の列を持つ, 手順をかけた表 (正解の付いた行)
    count: int
        割合をかけた行の数 (日時が空なので学習用に置いた行を除く)

    Returns
    ----------
    notes: list[str]
        0 件になった分割と, 割合の件数の半分より多く外れた分割の注意
    """
    # 割合を書いた分割だけ (割合の件数は split_counts と同じ決まり)
    notes: list[str] = []
    method = split.get("method", "random")
    if method not in GROUP_METHODS:
        return notes
    ratios = {"valid": float(split.get("valid", 0.2)),
              "test": float(split.get("test", 0.0))}
    wanted = dict(zip(
        ("valid", "test"),
        split_counts(count, ratios["valid"], ratios["test"])
    ))
    for name in ("valid", "test"):
        got = int((result[SPLIT_COLUMN] == name).sum())
        if ratios[name] <= 0:
            continue
        if got == 0:
            notes.append(
                f"{name} の割合を {ratios[name]} にしましたが、0 件になりました "
                f"({method} の分割で、グループが大きく割合に収まらないか、"
                "件が少ないため)。グループを細かくするか割合を上げてください。"
            )
        elif abs(got - wanted[name]) > wanted[name] / 2:
            notes.append(
                f"{name} の行は {got} 行で、割合の {wanted[name]} 行から大きく"
                f"外れました ({method} の分割で、大きなグループが境目にある"
                "ため)。グループを細かくするか割合を見直してください。"
            )

    return notes


def overlap_findings(
    data: Data, recipe: dict, result: pd.DataFrame
) -> list[dict]:
    """
    分割をまたぐグループ, 正解の音声, 正解の配列, 画像の重なりを気付きに
    する関数

    確かめるのは元の行の値 (分割の前の手順で変える前). 同じ人や同じ
    画像が学習用と検証用の両方にあると, 新しい人や画像に当てはめる力を
    甘く測るため

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        読み込んだレシピ
    result: pd.DataFrame
        分割の列と元の行の位置の列を持つ, 手順をかけた表

    Returns
    ----------
    findings: list[dict]
        group_overlap, target_overlap, partner_overlap, item_overlap の気付き
    """
    # 元の表の, 残った行の値と分割
    source = data.frame.copy(deep=False)
    source.columns = [str(name) for name in source.columns]
    rows = result[ROW_COLUMN].to_numpy()
    splits = result[SPLIT_COLUMN].reset_index(drop=True)
    method = recipe["split"].get("method", "random")
    findings = []
    if method == "none":
        return findings

    # グループの列の同じ値. 列に書いた分け方では, 分け方の列でなく, 学習用から検証用に
    # 取るときのまとまりの列
    given = method == "given"
    group = (recipe["split"].get(TRAIN_PART) or {}).get("column") if (
        given
    ) else group_column(source, recipe)
    if group in source.columns and not (
        group == EPISODE_COLUMN and data.source.get("demonstrations")
    ):
        keys = source[group].iloc[rows].reset_index(drop=True)
        overlap = count_overlap(keys, splits)
        if overlap["values"] and given:
            findings.append(finding(
                "info", "group_overlap",
                f"{group} の同じ値が {overlap['values']} 個、学習用か検証用と、"
                f"テスト用の両方にあります (例: {', '.join(overlap['examples'])}"
                ")。データに書いてある分け方なので、そのままにしています。新しい "
                f"{group} に当てはめたときの値は、テスト用での値より悪くなるこ"
                "とがあります。", [group]
            ))
        elif overlap["values"]:
            usual = (
                "時刻の順の分割では、同じものが過去と未来にまたがるのは普通"
                "です。" if method == "time" else ""
            )
            advice = {
                "time": "group_time", "stratified": "stratified_group"
            }.get(method, "group")
            findings.append(finding(
                "info" if method == "time" else "warning", "group_overlap",
                f"{group} の同じ値が {overlap['values']} 個 (計 "
                f"{overlap['rows']} 行) 複数の分割にまたがります (例: "
                f"{', '.join(overlap['examples'])})。学習用にいる人や物が"
                "検証用にもいると、新しい人や物に当てはめる力を実際より"
                f"高く測ってしまいます。{usual}新しい {group} に当てはめるなら、分割を "
                f"{advice} (column: {group}) にしてください。",
                [group]
            ))

    # 同じ実演の行 (隣の時刻どうしは, 画像も行動もほとんど同じ)
    divided = split_episodes(data, rows, splits)
    if divided:
        findings.append(finding(
            "warning", "group_overlap",
            f"{divided} 本の実演の行が、学習用と検証用などに分かれています。"
            "同じ実演の隣の時刻はほとんど同じなので、新しい場面での動きを実際"
            "より良く測ってしまいます。分割を group (column: "
            f"{EPISODE_COLUMN}) にしてください。", [EPISODE_COLUMN]
        ))

    # 同じ計算の行 (隣の時刻どうしは, 場がほとんど同じ)
    divided = 0 if method == "time" else split_files(data, rows, splits)
    if divided and group != FILE_COLUMN:
        findings.append(finding(
            "warning", "group_overlap",
            f"{divided} 回の計算の時刻が、学習用と検証用などに分かれています。"
            "同じ計算の隣の時刻はよく似ているので、新しい計算での誤差を実際"
            "より小さく測ってしまいます。分割を group (column: "
            f"{FILE_COLUMN}) にしてください。", [FILE_COLUMN]
        ))

    # 同じ録音の区間 (音がよく似ている)
    message = "" if method == "time" else divided_text(
        data, rows, splits, group
    )
    if message:
        findings.append(finding("warning", "group_overlap", message, ["file"]))

    # 同じ正解の音声 (1 つの正解の音声に違う雑音を足した件など)
    target = recipe.get("target")
    pointed = ((data.source.get("metadata") or {}).get("target_audio")
               or {}).get("columns") or []
    if data.kind == "audio" and target in pointed and target != group:
        keys = source[target].iloc[rows].reset_index(drop=True)
        overlap = count_overlap(keys, splits)
        if overlap["values"]:
            findings.append(finding(
                "warning", "target_overlap",
                f"同じ正解の音声を指す件が {overlap['values']} 種類 (計 "
                f"{overlap['rows']} 件) 複数の分割にまたがります (例: "
                f"{', '.join(overlap['examples'])})。1 つの正解の音声に違う"
                "雑音を足した件が学習用と検証用の両方にあると、新しい音声に"
                "当てはめる力を実際より高く測ってしまいます。分割を group "
                f"(column: {target}) にしてください。",
                [str(target)]
            ))

    # 同じ正解の配列 (1 つの正解に違う観測を組にした件など. 1 件に 1 つの
    # 値の正解は, 違う件でも同じ値になるので数えない)
    if data.kind == "array" and recipe.get("target_steps") and (
        target in source.columns and target != group
    ):
        keys = source[target].iloc[rows].reset_index(drop=True)
        overlap = count_overlap(keys, splits)
        if overlap["values"]:
            findings.append(finding(
                "warning", "target_overlap",
                f"同じ正解の配列を指す件が {overlap['values']} 種類 (計 "
                f"{overlap['rows']} 件) 複数の分割にまたがります (例: "
                f"{', '.join(overlap['examples'])})。同じ正解が学習用と"
                "検証用の両方にあると、新しい対象での RMSE を実際より小さく"
                f"測ってしまいます。分割を group (column: {target}) にして"
                "ください。",
                [str(target)]
            ))

    # 組の相手の同じファイル (動画のコマごとに, その場面の音を組にした件など). 区間に
    # 分けた録音では, 録音がまたがることを上で伝えていれば, 直し方が同じなので重ねない
    if not message:
        findings += partner_overlaps(data, recipe, source, rows, splits)

    # 同じ画像 (ファイルの中身が同じ)
    if data.kind == "image" and "digest" in source.columns:
        keys = source["digest"].iloc[rows].reset_index(drop=True)
        overlap = count_overlap(keys, splits)
        if overlap["values"]:
            findings.append(finding(
                "warning", "item_overlap",
                f"同じ画像 (ファイルの中身が同じ) が {overlap['values']} "
                f"種類 (計 {overlap['rows']} 枚) 複数の分割にまたがります。"
                "検証用に学習用と同じ画像があると accuracy が実際より高く出るので、"
                f"分割の前に{quoted_step('drop_duplicates')}で列 digest が同じ"
                "行を除いてください。",
                ["digest"]
            ))

    return findings


def partner_overlaps(
    data: Data, recipe: dict, source: pd.DataFrame, rows: np.ndarray,
    splits: pd.Series
) -> list[dict]:
    """
    入力データに足した組の相手の画像か音声が, 複数の分割にまたがることを伝える関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        読み込んだレシピ
    source: pd.DataFrame
        元の表 (列の名前は文字)
    rows: np.ndarray
        残った行の, 元の表での位置
    splits: pd.Series
        残った行の分割の名前

    Returns
    ----------
    findings: list[dict]
        partner_overlap の気付き. 正解や分割の列にした相手, 全ての件が同じファイル
        の相手, カメラの位置のファイルが指す相手 (カメラごとに 1 枚のマスクなど) は
        数えない
    """
    pairs = {str(item["column"]): item
             for item in data.source.get("paired_files") or []
             if item["layout"] != "frame"}
    skipped = {recipe.get("target"), group_column(source, recipe)}
    advice = {
        "time": "group_time", "stratified": "stratified_group"
    }.get(recipe["split"].get("method", "random"), "group")
    findings = []
    for column in dict.fromkeys(
        str(item.get("column")) for item in recipe.get("materials") or []
    ):
        if column not in pairs or column in skipped:
            continue
        keys = source[column].iloc[rows].reset_index(drop=True)
        overlap = count_overlap(keys, splits)
        if keys.nunique() < 2 or not overlap["values"]:
            continue
        noun = METADATA_KINDS[pairs[column]["kind"]]["noun"]
        findings.append(finding(
            "warning", "partner_overlap",
            f"組の相手の{noun} {column} のうち {overlap['values']} 個 (計 "
            f"{overlap['rows']} 件) が、複数の分割にまたがります (例: "
            f"{'、'.join(overlap['examples'])})。学習用と同じ{noun}が検証用にも"
            f"あると、新しい{noun}での良さを実際より高く測ってしまいます。分割を "
            f"{advice} (column: {column}) にしてください。", [column]
        ))

    return findings


def lead_labels(steps: list, target: Optional[str]) -> list[str]:
    """
    正解を先へずらす手順 (lead) の mode: range が作る正解の列の名前を返す
    関数

    Parameters
    ----------
    steps: list
        レシピの手順
    target: Optional[str]
        目的の列

    Returns
    ----------
    names: list[str]
        <目的の列>_lead1 から <目的の列>_lead<horizon> (range の lead が
        無ければ空)
    """
    # range の lead だけ (point は目的の列を置き換える)
    names = [
        f"{target}_lead{shift}"
        for spec in steps
        if spec["op"] == "lead" and spec.get("mode") == "range" and target
        and isinstance(spec.get("horizon"), int)
        for shift in range(1, spec["horizon"] + 1)
    ]

    return names


def check_condition(params: dict, target: Optional[str]) -> None:
    """
    条件から列を作る手順 (condition) が, 同じ行の正解を学習に使う列に
    入れないことを確かめる関数

    Parameters
    ----------
    params: dict
        手順の引数 (column と name)
    target: Optional[str]
        目的の列

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        目的の列から別の名前の列を作る場合と, 他の列から目的の列を書き
        換える場合
    """
    # 目的の列は目的の列にだけ書く
    column, name = params.get("column"), params.get("name")
    if not target:
        return
    if column == target and name not in (None, target):
        raise ValueError(
            f"目的変数 {target} から別の列 {name} は作れません (同じ行の"
            "正解を学習に使う列に入れることになるため)。name を省くと"
            "目的変数を書き換えます。"
        )
    if name == target and column != target:
        raise ValueError(
            f"目的変数 {target} を書き換えられるのは、column も目的変数の"
            "ときだけです。"
        )


def check_lead_steps(steps: list, target: Any, task: str) -> None:
    """
    正解を先へずらす手順 (lead) の置き方を確かめる関数

    Parameters
    ----------
    steps: list
        レシピの手順
    target: Any
        目的の列 (正解の列が複数なら並び)
    task: str
        タスク

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        正解の作り方が決まったタスクで使う場合, 2 つ以上ある場合, 値を学ぶ
        最初の手順より後にある場合, 後に目的の列を読む lag がある場合
    """
    # lead の位置 (手順の番号)
    places = [
        number for number, spec in enumerate(steps, 1)
        if spec["op"] == "lead"
    ]
    if not places:
        return
    if task in NO_LEAD_TASKS:
        raise ValueError(
            f"「{NO_LEAD_TASK_NAMES[task]}」のタスクでは"
            f"{quoted_step('lead')}の手順を使えません (正解の作り方が決まって"
            "いるため)。"
        )
    if len(places) > 1:
        raise ValueError(
            f"{quoted_step('lead')}の手順は 1 つのレシピに 1 つだけ書けます"
            f" (手順 {', '.join(map(str, places))})。"
        )
    if places[0] > first_fit(steps):
        raise ValueError(
            f"手順 {places[0]} の{quoted_step('lead')}は、値を学ぶ最初の"
            "手順より前に置いてください。分割の前に全ての行で先の値を読む"
            "ためです。"
        )

    # 先の値の過去の値は, 決める時点ではまだ分からない値を含む
    for number, spec in enumerate(steps[places[0]:], places[0] + 1):
        if spec["op"] != "lag":
            continue
        columns = spec.get("columns", "auto")
        names = [columns] if isinstance(columns, str) else list(columns)
        targets = target if isinstance(target, list) else [target]
        if columns == "auto" or any(name in names for name in targets):
            raise ValueError(
                f"手順 {number} の{quoted_step('lag')}は目的変数を読むので、"
                f"手順 {places[0]} の{quoted_step('lead')}より前に置いて"
                "ください (先の値の過去の値には、決める時点でまだ分からない"
                "値が入るため)。"
            )


def lead_boundary(
    frame: pd.DataFrame, assigned: pd.Series
) -> pd.Series:
    """
    時刻の順の分割で, 正解の時刻が後の分割の最初の時刻に届く行に境目の
    目印を付ける関数

    Parameters
    ----------
    frame: pd.DataFrame
        日時のコピー (TIME_COLUMN) と正解の時刻 (LEAD_TIME) を持つ表
    assigned: pd.Series
        行ごとの分割の名前

    Returns
    ----------
    marked: pd.Series
        境目をまたぐ行を BOUNDARY にした分割の名前
    """
    # 需要の予測の境目と同じ考え方 (学習用の正解に検証用の期間の値を
    # 入れない)
    times = pd.to_datetime(frame[TIME_COLUMN], utc=True)
    reach = pd.to_datetime(frame[LEAD_TIME], utc=True)
    marked = assigned.astype(object).copy()
    for position, name in enumerate(SPLITS[:-1]):
        later = times[assigned.isin(SPLITS[position + 1:])]
        if later.empty:
            continue
        crossing = (assigned == name) & (reach >= later.min())
        marked[crossing] = BOUNDARY

    return marked


def run_step(
    frame: pd.DataFrame, spec: dict, roles: dict, number: int,
    fit_rows: Optional[pd.Series]
) -> pd.DataFrame:
    """
    1 つの手順の列を決め, 当てはめてからかける関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    spec: dict
        手順 (決めた列と当てはめた値を state に書き込む)
    roles: dict
        列の役割 (auto の列から目的の列などを除く)
    number: int
        手順の番号 (エラーメッセージに使う)
    fit_rows: Optional[pd.Series]
        当てはめに使う行 (学習用の行の目印). None は全ての行

    Returns
    ----------
    result: pd.DataFrame
        手順をかけた表

    Raises
    ----------
    ValueError
        手順が失敗した場合 (番号と手順の名前を添える)
    """
    # 表を整える手順は, 先に shape_data で読み込んだ表にかけた
    if spec["op"] in SHAPE_STEPS:
        spec["state"] = {}
        return frame

    # auto の列を役割を除いて 1 度だけ決め, 推論のときも同じ列を使う
    step = STEPS[spec["op"]]
    params = {k: v for k, v in spec.items() if k not in ("op", "state")}
    try:
        missing = [name for name in step.required if params.get(name) is None]
        if missing:
            raise ValueError(unset_params(spec["op"], missing))
        if spec["op"] == "lead":
            # 先へずらすのは正解の列だけ (複数なら全て)
            if not roles.get("target"):
                raise ValueError(
                    "lead には目的変数が必要です (レシピに target を書く)。"
                )
            params["column"] = roles["target"]
            params["others"] = [
                name for name in roles.get("targets") or []
                if name != roles["target"]
            ]
        if spec["op"] == "condition":
            check_condition(params, roles.get("target"))
        if spec["op"] == "drop_columns" and params["columns"] == "auto":
            raise ValueError("削除する列の名前を columns に書いてください。")
        if "columns" in step.params and spec["op"] not in (
            "drop_missing", "drop_duplicates"
        ):
            # 時系列の予測では目的の列の過去の値が最も大事な手がかりなので,
            # lag の auto は目的の列も選ぶ (ずらすので未来の値は使わない)
            # 処置, 原価, 商品の id の列は落とす手順だけで指定可 (書き出し
            # には元の値). 値段の列は値段の手順だけで選択
            dropped = {"target", "targets"} if spec["op"] == "lag" else set()
            if spec["op"] == "drop_columns":
                dropped.update(FIXED_ROLES)
            if spec["op"] in PRICE_STEPS:
                dropped.add("price")
            chosen = {k: v for k, v in roles.items() if k not in dropped}
            params["columns"] = resolve_columns(
                frame, params.get("columns"), chosen,
                WANT.get(spec["op"], "numeric")
            )
            price = roles.get("price")
            if price in params["columns"] and spec["op"] not in PRICE_STEPS:
                raise ValueError(
                    f"値段の列 {price} を変えられるのは値段の手順 "
                    f"({', '.join(PRICE_STEPS)}) だけです (値段の列は学習に"
                    "使う列に残し、候補の値段にも同じ手順をかけ直すため)。"
                )
            # 文の列は中身として読むので, 表の手順で書き換えても配列に
            # 届かない (中身の手順で変える)
            text = roles.get("text")
            if text and text in params["columns"] and not step.changes_rows:
                raise ValueError(
                    f"文の列 {text} は表の手順では変えられません。1 件ごとの"
                    f"前処理 ({quoted_step('normalize_text')}など) を使ってください。"
                )
        state: dict = {}
        if step.fit is not None:
            rows = frame if fit_rows is None else frame[fit_rows]
            if rows.empty:
                raise ValueError("当てはめる学習用の行がありません。")
            state = to_plain(step.fit(rows, params, roles))
        if "columns" in params:
            state["columns"] = params["columns"]
        spec["state"] = state
        result = step.apply(frame, params, state)
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError(
            f"手順 {number} ({spec['op']}) で失敗しました: {error}"
        ) from error

    return result


def apply_recipe(
    data: Data, recipe: dict, upto: Optional[int] = None
) -> tuple[pd.DataFrame, dict]:
    """
    分割と手順を順にかける関数

    値を学ぶ最初の手順より前の手順 (列や行を落とす, 過去の値の列など) は
    分割の前に全体にかける (分割をまたぐ重複も落とせる). それ以降は,
    値を学ぶ手順を学習用の行だけで当てはめる. 表を整える手順はかけない
    (先に shape_data で整えたデータを渡す)

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        読み込んだレシピ (当てはめた値を各手順の state に, 今の列に直した分割
        (renewed_split) を split に書き込む)
    upto: Optional[int] = None
        この数の手順までかける (None は全て)

    Returns
    ----------
    result: pd.DataFrame
        分割の列 (SPLIT_COLUMN) を持つ, 手順をかけた表
    roles: dict
        目的の列を含む列の役割
    """
    # 目的の列の欠損の行を落とす
    recipe["split"] = renewed_split(data, recipe["split"])
    target = recipe.get("target") or data.roles.get("target")
    roles = {**data.roles, "target": target} if target else dict(data.roles)
    frame = data.frame.copy()
    frame.columns = [str(name) for name in frame.columns]
    frame[ROW_COLUMN] = np.arange(len(frame))
    anomaly = recipe["task"] == "anomaly"
    uplift = recipe["task"] == "uplift"
    priced = recipe["task"] == "price"
    demanded = recipe["task"] == "demand"
    if target:
        if target not in frame.columns:
            raise ValueError(f"目的変数 {target} がありません。")
        if anomaly:
            frame = anomaly_target(
                frame, target, recipe["split"].get("unlabeled", "drop")
            )
        elif uplift:
            # 処置の欠けの確認 (結果の欠けた行を落とす前の全ての行)
            original_treatment(
                data, treatment_name(data, recipe), list(range(len(frame)))
            )
            kind = uplift_kind(data, recipe)
            frame = uplift_target(frame, target, kind)
        elif priced:
            # 値段, 原価, 商品の id の確認 (売れた数の欠けた行を落とす前)
            roles.update(price_roles(data, recipe))
            frame = price_target(frame, target)
        elif demanded:
            # 商品の id, 日付, 売れた数, 在庫の数の確認と期間の合計 (売れた
            # 数の欠けた日も, 過去の値の列のために残す)
            check_demand_steps(recipe["steps"])
            found, windows = demand_roles(data, recipe)
            roles.update(found)
        else:
            # 正解の列が複数なら, どれかが欠けた行を落とす
            names = list(recipe.get("targets") or [target])
            missing = [name for name in names if name not in frame.columns]
            if missing:
                raise ValueError(
                    f"正解の列がありません: {', '.join(missing)}"
                )
            frame = frame[frame[names].notna().all(axis=1)]
            if recipe.get("targets"):
                roles["targets"] = names
            elif lead_labels(recipe["steps"], target):
                # range の lead が作る正解の列も, 手順の auto で選ばない
                roles["targets"] = lead_labels(recipe["steps"], target)
    if recipe["task"] in ID_TASKS:
        roles["id"] = row_id_name(data, recipe)
    if uplift:
        roles["treatment"] = treatment_name(data, recipe)
    check_lead_steps(recipe["steps"], recipe.get("targets") or target,
                     recipe["task"])
    steps = recipe["steps"] if upto is None else recipe["steps"][:upto]

    # 分割の前の手順, 分割, 分割の後の手順. 分割に使う日時とグループの
    # 列は, 手順で落としても使えるように別の列へのコピー
    framed = (data.source.get("array_choice") or {}).get("frames") or (
        data.source.get("sound_split")
    )
    time = split_time_column(
        frame, recipe["split"], roles, FRAME_COLUMN if framed else None
    ) or roles.get("time")
    if time and time in frame.columns:
        frame[TIME_COLUMN] = frame[time]
    group = group_column(frame, recipe)
    if group in frame.columns:
        frame[GROUP_COLUMN] = frame[group]
    head = first_fit(steps)
    check_neighbor_steps(steps, target, head)
    for number, spec in enumerate(steps[:head], 1):
        frame = run_step(frame, spec, roles, number, None)
    if demanded:
        # 発注を決める日の, 先の期間の合計が分かる行 (unlabeled は後で)
        picked = windows.iloc[frame[ROW_COLUMN].tolist()]
        labeled = (picked["decision"] & picked["demand"].notna()).to_numpy()
        frame = frame[labeled]
        if frame.empty:
            raise ValueError(
                "発注を決める日の行がありません (直前の期間と予測期間の販売"
                "数が揃う日が無い。記録の短い商品と欠損日を確認する)。"
            )
    if frame.empty:
        raise ValueError("手順の後に行が残りませんでした。")
    split_roles = {**roles, "time": TIME_COLUMN} if time else roles
    split = recipe["split"]
    if group:
        # 手順で値を変えた (表記をそろえたなど) 列が残っていれば, その値
        if group in frame.columns:
            frame[GROUP_COLUMN] = frame[group]
        split = {**split, "column": GROUP_COLUMN}
        if GROUP_COLUMN not in frame.columns:
            # 途中の手順までの様子を見るときは, 回の番号がまだ無い
            if group in made_runs(steps):
                raise ValueError(
                    f"分割に使う列 {group} が、分割の前に無くなっています。"
                    f"{quoted_step('drop_columns')}の列から外してください。"
                )
            split = {"method": "none"}
    if anomaly:
        frame[SPLIT_COLUMN] = anomaly_splits(frame, split, target)
    elif uplift:
        # 処置の元の値 (分割の前の手順で落とした行は除く)
        treated = original_treatment(
            data, roles["treatment"], frame[ROW_COLUMN].tolist()
        ).to_numpy() == 1
        frame[SPLIT_COLUMN] = uplift_splits(
            frame, split, target, kind, treated
        )
    elif priced:
        # 元の値段の段 (分割の前の手順で落とした行は除く)
        prices = original_values(
            data, roles["price"], frame[ROW_COLUMN].tolist()
        ).astype(float)
        frame[SPLIT_COLUMN] = price_splits(frame, split, prices)
    elif demanded:
        # 発注を決める日の時刻の順 (先の期間が境目をまたぐ行に目印)
        days = pd.Series(
            windows["day"].to_numpy()[frame[ROW_COLUMN].to_numpy()],
            index=frame.index
        )
        frame[SPLIT_COLUMN] = demand_splits(
            days, split, demand_periods(recipe)[0]
        )
    else:
        # 書いた分け方の部品は, この部品を使う側なので使うときに読む
        from ml_eda.writtensplit import take_valid

        assigned = take_valid(
            data, frame, split, assign_splits(frame, split, split_roles)
        )
        frame[SPLIT_COLUMN] = part_boundary(
            data, frame[ROW_COLUMN].tolist(), assigned, BOUNDARY
        )
        if LEAD_TIME in frame.columns and split.get("method") == "time":
            frame[SPLIT_COLUMN] = lead_boundary(frame, frame[SPLIT_COLUMN])
    frame = frame.drop(
        columns=[TIME_COLUMN, GROUP_COLUMN, LEAD_TIME], errors="ignore"
    )
    for number, spec in enumerate(steps[head:], head + 1):
        frame = run_step(
            frame, spec, roles, number, frame[SPLIT_COLUMN] == "train"
        )
    result = frame

    return result, roles


def sorted_classes(values: pd.Series) -> list[str]:
    """
    分類のクラスを, 元の値の順 (数なら数の順) に並べる関数

    Parameters
    ----------
    values: pd.Series
        目的の列

    Returns
    ----------
    classes: list[str]
        クラスの文字 (category_key の形)
    """
    # 数として並べられれば数の順, そうでなければ文字の順
    unique = values.dropna().unique().tolist()
    try:
        unique = sorted(unique, key=float)
    except (TypeError, ValueError):
        unique = sorted(unique, key=str)
    classes = list(dict.fromkeys(category_key(value) for value in unique))

    return classes


def left_kinds(
    data: Data, recipe: dict, target: str, rows: list[int]
) -> Optional[list]:
    """
    分割に残った行の, 前処理をかける前の目的の列の値の種類を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ (表を整える手順があれば, かけた後のもの)
    recipe: dict
        レシピ
    target: str
        目的の列
    rows: list[int]
        分割に残った行の, データでの位置

    Returns
    ----------
    kinds: Optional[list]
        値の種類 (正解を先へずらす手順があれば, 行の正解が別の行の値なので
        None)
    """
    if any(spec["op"] == "lead" for spec in recipe["steps"]):
        return None
    place = [str(name) for name in data.frame.columns].index(target)
    values = data.frame.iloc[rows, place]
    kinds = values.dropna().drop_duplicates().tolist()

    return kinds


def unlabeled_split(
    data: Data, recipe: dict, target: str, features: list[str],
    columns: list[str], missing: Optional[np.ndarray] = None
) -> tuple[pd.DataFrame, list[int]]:
    """
    目的の列の欠けた行に, 学習用で当てはめた前処理をかける関数

    推論のとき (Dataset.transform) と同じかけ方で, 当てはめ直さない.
    行を絞る手順で落ちた行は除く

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        当てはめた値を含むレシピ
    target: str
        目的の列
    features: list[str]
        学習に使う列 (画像などは空)
    columns: list[str]
        学習用の分割の表の列 (同じ並びにそろえる)
    missing: Optional[np.ndarray] = None
        目的の値の分からない行の目印 (None は目的の列の欠けた行. 需要の
        予測は先の期間の売れた数が揃わない発注を決める日の行)

    Returns
    ----------
    frame: pd.DataFrame
        学習に使う列は前処理の後の値, 他の列は元の値, 目的の列は欠損の表
    rows: list[int]
        残した行の元のデータでの位置

    Raises
    ----------
    ValueError
        前処理をかけられない場合
    """
    # 目的の列の欠けた行の位置
    source = data.frame.copy(deep=False)
    source.columns = [str(name) for name in source.columns]
    if missing is None:
        missing = source[target].isna().to_numpy()
    if not missing.any():
        frame = pd.DataFrame(columns=columns)
        rows: list[int] = []
        return frame, rows

    # 推論と同じかけ方 (過去の値の列の前後関係も推論と同じ)
    reader = Dataset(
        path=Path("."), recipe=recipe, frames={},
        info={
            "kind": data.kind, "task": recipe["task"], "target": target,
            "features": [{"name": name} for name in features],
        }
    )
    try:
        applied = reader.transform(source, shaped=True)
    except ValueError as error:
        raise ValueError(
            f"目的変数に欠損のある行 ({UNLABELED}) の前処理で失敗しました: "
            f"{error}"
        ) from error
    dropped = set(applied.attrs.get("dropped", {}))
    rows = [
        int(row) for row in np.flatnonzero(missing) if int(row) not in dropped
    ]

    # 学習用の表と同じ列 (前処理の値, 元の値, 欠損の順に選ぶ)
    values = {}
    for name in columns:
        if name == target:
            values[name] = np.full(len(rows), np.nan)
        elif name in applied.columns:
            values[name] = applied[name].iloc[rows].reset_index(drop=True)
        elif name in source.columns:
            values[name] = source[name].iloc[rows].reset_index(drop=True)
        else:
            values[name] = np.full(len(rows), np.nan)
    frame = pd.DataFrame(values, index=range(len(rows)), columns=columns)

    return frame, rows


def feature_notes(
    features: list, result: pd.DataFrame, frames: dict
) -> list[str]:
    """
    学習に使う列のうち, 数値でない列と欠損の残る列の注意を返す関数

    Parameters
    ----------
    features: list
        学習に使う列
    result: pd.DataFrame
        前処理の後の表 (全ての分割)
    frames: dict
        分割ごとの表

    Returns
    ----------
    notes: list[str]
        注意の文
    """
    notes = []
    for name in features:
        if not pd.api.types.is_numeric_dtype(result[name]):
            notes.append(
                f"列 {name} は数値ではありません ({result[name].dtype})。"
                f"学習の前に{quoted_step('one_hot')}か{quoted_step('label_encode')}か"
                f"{quoted_step('datetime_parts')}のどれかを足してください。"
            )
        elif result[name].isna().any():
            notes.append(
                f"列 {name} に欠損が残っています ({quoted_step('impute')}で埋める)。"
            )
        elif UNLABELED in frames and frames[UNLABELED][name].isna().any():
            notes.append(
                f"列 {name} の欠損が {UNLABELED} の分割にだけ残っています "
                f"({quoted_step('impute')}で埋める)。"
            )

    return notes


def material_features(
    data: Data, recipe: dict, names: list[str], features: list[str],
    answers: set
) -> list[str]:
    """
    入力データを足したレシピの, 学習に使う列を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        当てはめた値を含むレシピ
    names: list[str]
        前処理の後の列のうち, 役割 (目的の列など) の無い列
    features: list[str]
        入力データが 1 つのときの学習に使う列
    answers: set
        正解の列の名前

    Returns
    ----------
    features: list[str]
        先頭の入力データが表なら, 足した入力データの中身の列を除いた列. 他は表の入力データに
        選んだ列と, その列から作った列

    Raises
    ----------
    ValueError
        先頭が表なのに表の入力データを足した場合, 文や画像の入力データに正解の列を
        選んだ場合と, 表の入力データに選んだ列が学習に使う列に届かない場合
    """
    added = recipe["materials"]
    check_answers(added, answers)
    columns = table_material(added)
    if data.item_loader is None:
        if columns:
            raise ValueError(
                "表のデータの列は先頭の入力データに入るので、表の入力データは足せません。"
            )
        held = {item["column"] for item in added}
        return [name for name in features if name not in held]
    chosen = chosen_features(
        names, recipe["steps"], columns,
        {str(name) for name in data.frame.columns}, answers
    )

    return chosen


def prepare(
    data: Data, recipe: Union[str, Path, dict],
    item_dir: Optional[Path] = None, read_items: bool = True
) -> Prepared:
    """
    レシピで分割と前処理をして, 学習用の表にする関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: Union[str, Path, dict]
        レシピ
    item_dir: Optional[Path] = None
        画像などの配列を書くディレクトリ (指定しなければメモリに置く)
    read_items: bool = True
        画像などの中身を読んで配列にするか. False なら中身を配列にせずに,
        手順の確認と注意だけをする (画面の前と後の様子に使う. 中身を読むのは,
        格子を粗くする手順の注意を作る数件だけ)

    Returns
    ----------
    prepared: Prepared
        分割ごとの表, 当てはめたレシピ, 学習に使う列, クラス, 分割を
        またぐ重なりの気付き

    Raises
    ----------
    ValueError
        手順の失敗, 目的の列が手順で消えた場合, 学習用の行が無い場合,
        回帰の目的の列が数値でない場合, 数値の配列を予測するレシピで正解が
        無い場合
    """
    # 多視点の撮影は, 今は読み込みと分析だけ
    if data.kind == "capture":
        raise ValueError(
            "多視点の撮影は、今は読み込みと分析だけです (前処理と書き出し"
            "は、多視点の学習の正解の形が決まってから)。"
        )
    if data.kind == "graph":
        raise ValueError(
            "グラフは、1 行を 1 件とする表にできないので、表の前処理は使えません。"
            "書き出しでは、頂点と辺の値を、つながりを保ったまま書きます。"
        )

    # 分割と手順 (異常の検知は表と時系列だけ. 正解の文の手順は中身のある
    # 種類だけ, 区間の正解の手順は音声だけ, 正解の配列の手順は数値の配列
    # だけ)
    recipe = load_recipe(recipe)
    target_steps = recipe.get("target_steps") or []
    check_target_steps(target_steps, data.kind, recipe["item_steps"])
    check_paired_recipe(data, recipe)
    check_files_recipe(data, recipe)
    check_array_recipe(data, recipe)
    align_materials(data.kind, recipe)
    fit_materials(data.source, recipe)
    mark_point_values(data.source, data.kind, recipe)
    data, recipe = without_answer(data, recipe)
    anomaly = recipe["task"] == "anomaly"
    uplift = recipe["task"] == "uplift"
    priced = recipe["task"] == "price"
    demanded = recipe["task"] == "demand"
    if anomaly and data.kind not in ANOMALY_KINDS:
        raise ValueError(
            f"異常の検知 (task: anomaly) は表と時系列だけです: {data.kind}"
        )
    if uplift and data.kind not in UPLIFT_KINDS:
        raise ValueError(
            f"効果を見積もる (task: uplift) は表と時系列だけです: {data.kind}"
        )
    if priced and data.kind not in PRICE_KINDS:
        raise ValueError(
            f"価格の最適化 (task: price) は表と時系列だけです: {data.kind}"
        )
    if demanded and data.kind not in DEMAND_KINDS:
        raise ValueError(
            f"需要の予測 (task: demand) は表と時系列だけです: {data.kind}"
        )
    data, shaped = shape_data(data, recipe)
    result, roles = apply_recipe(data, recipe)
    target = roles.get("target")
    skipped = None
    if demanded:
        # 境目をまたぐ行を落とし, 目的の値を先の期間の合計の列にする
        _, windows = demand_roles(data, recipe)
        skipped = demand_skipped(windows, result)
        result = result[result[SPLIT_COLUMN] != BOUNDARY].copy()
        demand_frame(
            data, roles, windows, result, result[ROW_COLUMN].tolist()
        )
        target = DEMAND
    crossed = int((result[SPLIT_COLUMN] == BOUNDARY).sum())
    if crossed:
        result = result[result[SPLIT_COLUMN] != BOUNDARY].copy()
    if target and target not in result.columns:
        raise ValueError(f"目的変数 {target} が手順で消えました。")

    # 複数の正解の列 (range の lead は目的の列 (今の値) を落とし, 最初の
    # 先の値の列を target にする. 1 列だけの targets は, target に書いた
    # ときと同じ形で書き出す)
    ranged = lead_labels(recipe["steps"], target)
    named = recipe.get("targets") or []
    targets = list(named) if len(named) > 1 else ranged
    if ranged:
        result = result.drop(columns=[target])
        target = ranged[0]
    for name in targets:
        if name not in result.columns:
            raise ValueError(f"正解の列 {name} が手順で消えました。")
        if not pd.api.types.is_numeric_dtype(result[name]):
            raise ValueError(
                f"正解の列 {name} が数値ではありません ({result[name].dtype})。"
            )
    if not (result[SPLIT_COLUMN] == "train").any():
        raise ValueError("学習用の行がありません (割合か絞り込みを見直す)。")
    keep = recipe["split"].get("unlabeled", "drop") == "keep"
    if keep and not target:
        raise ValueError(
            "split.unlabeled: keep には目的変数が必要です (目的変数の欠損した"
            "行を残すため)。"
        )

    # 目的の列の形 (分類は番号, 回帰は数値. 正解が数値の配列なら, 目的の
    # 列は配列を指す件の名前なので確かめない)
    classes: list = []
    kinds = None
    if target and recipe["task"] == "classification":
        classes = sorted_classes(result[target])
        kinds = left_kinds(data, recipe, target, result[ROW_COLUMN].tolist())
        index = {value: number for number, value in enumerate(classes)}
        result[target] = result[target].map(category_key).map(index)
        result[target] = result[target].astype(int)
    elif target and recipe["task"] in ("regression", "forecasting") and not (
        data.kind == "array" and target_steps
    ):
        if not pd.api.types.is_numeric_dtype(result[target]):
            raise ValueError(
                f"回帰の目的変数 {target} が数値ではありません "
                f"({result[target].dtype})。タスクを分類にするか、型を変えてください。"
            )

    # 行の id と処置の列 (手順で落としても変えても元の値)
    if recipe["task"] in ID_TASKS:
        result[roles["id"]] = id_values(
            data, roles["id"], result[ROW_COLUMN].tolist()
        )
    if uplift:
        result[roles["treatment"]] = original_treatment(
            data, roles["treatment"], result[ROW_COLUMN].tolist()
        ).to_numpy()
    if priced:
        if roles["price"] not in result.columns:
            raise ValueError(f"値段の列 {roles['price']} が手順で消えました。")
        price_frame(data, roles, result, result[ROW_COLUMN].tolist())
    names = [n for n in SPLITS if (result[SPLIT_COLUMN] == n).any()]
    positions = {
        n: result.loc[result[SPLIT_COLUMN] == n, ROW_COLUMN].tolist()
        for n in names
    }
    frames = {
        n: result[result[SPLIT_COLUMN] == n].drop(
            columns=[SPLIT_COLUMN, ROW_COLUMN]
        ).reset_index(drop=True)
        for n in names
    }

    # 書いた分け方の部品は, この部品を使う側なので使うときに読む
    from ml_eda.writtensplit import part_record, part_text

    # 分割をまたぐグループと画像の重なり (文は注意にも足す)
    findings = overlap_findings(data, recipe, result)
    overlaps = [item["message"] for item in findings]
    part = part_record(data, recipe["split"], result)
    stamp, undated, counted = undated_rows(
        data, recipe, result, part is not None
    )
    if undated:
        overlaps.append(undated_text(
            stamp, undated, counted, recipe["split"]["method"] == "group_time"
        ))
    overlaps += split_notes(recipe["split"], result, counted)
    if part is not None:
        overlaps.append(part_text(part))
    overlaps += edge_notes(recipe["steps"])

    # 学習に使う列 (画像などは中身の配列を使うので無し. 役割の列を除く)
    # (価格の最適化の値段の列は学習に使う列の最後)
    reserved = {
        target, roles.get("id"), roles.get("time"), roles.get("treatment"),
        roles.get("cost"), roles.get("product"), roles.get("stock"),
        SPLIT_COLUMN
    }
    if priced:
        reserved.add(RAW_PRICE)
    if demanded:
        reserved.add(PREVIOUS)
    reserved.update(targets)
    features = [] if data.item_loader is not None else [
        name for name in result.columns
        if name not in reserved and name not in HIDDEN_COLUMNS
    ]
    if recipe.get("materials"):
        features = material_features(
            data, recipe, [name for name in result.columns
                           if name not in reserved], features,
            {roles.get("target"), target, *targets} - {None}
        )
        # 画像などの分析が調べない, 足した表の列の正解の言い換え
        # (ロボットの実演の状態は, 行動とほぼ同じ値でも, 予測のときに分かる)
        if data.item_loader is not None and not target_steps and not (
            data.source.get("demonstrations")
        ):
            leaks = leaking_columns(
                result, features, recipe["steps"],
                targets or [target], recipe["task"]
            )
            findings += leaks
            overlaps += [item["message"] for item in leaks]
    if priced:
        features = [n for n in features if n != roles["price"]]
        features.append(roles["price"])

    # 目的の列の欠けた行の, 学習用で当てはめた値での unlabeled の分割
    if keep:
        extra, extra_rows = unlabeled_split(
            data, recipe, target, features, list(frames["train"].columns),
            demand_pending(windows) if demanded else None
        )
        if extra_rows and recipe["task"] in ID_TASKS:
            extra[roles["id"]] = id_values(data, roles["id"], extra_rows)
        if extra_rows and uplift:
            extra[roles["treatment"]] = original_treatment(
                data, roles["treatment"], extra_rows
            ).to_numpy()
        if extra_rows and priced:
            price_frame(data, roles, extra, extra_rows)
        if extra_rows and demanded:
            demand_frame(data, roles, windows, extra, extra_rows)
        if extra_rows:
            frames[UNLABELED] = extra
            positions[UNLABELED] = extra_rows

    # 画像, 文, 点群, 音声, 数値の配列は中身の手順で配列にする (表の列は
    # 使わない)
    arrays: dict = {}
    if data.item_loader is not None:
        check_item_steps(recipe["item_steps"], data.kind)
        rows_kept = result[ROW_COLUMN].tolist()
        rows = data.frame.iloc[rows_kept]
        notes = item_notes(rows, recipe["item_steps"], data.kind)
        notes.extend(shape_notes(data, recipe))
        notes.extend(material_notes(data, recipe, rows_kept))
        notes.extend(unused_paired_notes(data, recipe))
        notes.extend(unused_files_notes(data, recipe))
        notes.extend([*shaped, *overlaps])
        notes.extend(unused_array_notes(data, recipe))
        if crossed and data.source.get("sound_split"):
            notes.append(
                f"学習用と検証用などの分け目で、前の区間と同じ音を含む {crossed} 件"
                "を除きました。"
            )
        if target and recipe["task"] == "none" and not target_steps:
            notes.append(NO_TASK_NOTE)
        check_target_values(frames, str(target), target_steps)
        if not read_items:
            # 粗くして消える変化が大きいことは, 書き出す前に手順を直せるように, 数件
            # だけ読んで伝える
            notes.extend(settle_coarse(
                data, recipe, item_reader(data), positions["train"],
                EARLY_ITEMS
            ))
            return Prepared(
                frames=frames, recipe=recipe, features=features,
                target=target, classes=classes, notes=notes,
                findings=findings, targets=targets, valid_part=part
            )
        check_camera_frame(rows, recipe)
        notes.extend(settle_coarse(
            data, recipe, item_reader(data), positions["train"]
        ))

        # 正解の文は学習済みのモデルの tokenizer で番号の並びに, 区間は刻み
        # ごとのクラスに, 正解の音声は入力と同じ形に, 正解の配列は元の単位の
        # まま (正解の無い unlabeled にはかけない. 長さを超える文や知らない
        # 種類で止まるとき, 重い中身の手順の前に止めるため先に)
        target_arrays, found = run_target_steps(
            frames, str(target), target_steps, item_dir,
            recipe["item_steps"], data.file_loader
        )
        findings.extend(found)
        notes.extend(item["message"] for item in found)
        arrays = run_item_steps(
            item_reader(data), positions.get("train", []), positions,
            recipe["item_steps"], data.kind, item_dir,
            int(recipe["split"].get("seed", 0))
        )
        cut = cut_text_note(item_reader(data), recipe["item_steps"],
                            positions, arrays)
        notes += [cut] if cut else []
        added = material_arrays(data, recipe, positions, item_dir)
        notes.extend(cut_material_notes(data, recipe, positions, added))
        notes.extend(feature_notes(features, result, frames))
        prepared = Prepared(
            frames=frames, recipe=recipe, features=features, target=target,
            classes=classes, notes=notes, arrays=arrays, findings=findings,
            target_arrays=target_arrays, target_kinds=kinds, targets=targets,
            # 表の列を足したときだけ, 列の値の記録に元の行の位置を使う
            positions=positions if features else {},
            material_arrays=added, valid_part=part
        )
        return prepared

    # 数値でない列の注意
    notes = feature_notes(features, result, frames)
    notes.extend(material_notes(data, recipe, result[ROW_COLUMN].tolist()))
    notes.extend(shaped)
    notes.extend(overlaps)
    if target and recipe["task"] == "none":
        notes.append(NO_TASK_NOTE)
    if crossed and not demanded:
        notes.append(
            f"正解の時刻が後の分割に届く {crossed} 行を削除しました (学習用"
            "の正解に、検証用やテスト用の期間の値が入らないように)。"
        )

    # 異常の検知の説明と, 割合を書いた検証用かテスト用ごとの, 異常の行が
    # 無い注意
    summary = None
    if anomaly:
        summary = anomaly_summary(data, recipe, target, frames, positions)
        notes.extend(anomaly_notes(recipe["split"], target, summary))

    # 効果の見積もりの説明 (分割ごとの群の行の数と結果の平均)
    effects = None
    if uplift:
        check_uplift_groups(recipe["split"], roles["treatment"], frames)
        effects = uplift_summary(
            recipe, roles, uplift_kind(data, recipe), frames
        )

    # 価格の最適化の説明 (分割ごとの値段の範囲と売れた数の平均)
    prices = price_summary(recipe, roles, frames) if priced else None

    # 需要の予測の説明 (分割ごとの発注を決める日の範囲と合計の平均) と,
    # 境目をまたいで落とした行の注意
    demands = None
    if demanded:
        demands = demand_summary(
            recipe, roles, windows, frames, positions, skipped
        )
        if skipped["boundary"]:
            notes.append(
                f"予測期間が分割の境目をまたぐ {skipped['boundary']} 行を"
                "削除しました (予測期間の販売数が後の分割の日に入らない"
                "ように。interval を horizon 以上にすると落ちません)。"
            )
    added = material_arrays(
        data, recipe, positions, item_dir
    ) if read_items else {}
    if read_items:
        notes.extend(cut_material_notes(data, recipe, positions, added))
    prepared = Prepared(
        frames=frames, recipe=recipe, features=features, target=target,
        classes=classes, notes=notes, findings=findings, anomaly=summary,
        uplift=effects, price=prices, demand=demands, targets=targets,
        target_kinds=kinds,
        # 需要の予測の位置は, 元の行でなく発注を決める日の窓の位置. 表を
        # 整える手順があれば, 元の行と整えた行が 1 対 1 でない
        positions={} if demanded or shape_count(recipe["steps"])
        else positions,
        material_arrays=added, valid_part=part
    )

    return prepared


def preview_items(
    data: Data, recipe: Union[str, Path, dict], count: int = 8,
    fit_limit: int = 100, seed: Optional[int] = None
) -> dict:
    """
    画像, 文, 点群, 音声, 数値の配列の中身の手順を, 学習用の見本で
    当てはめて, 数件にかけた前と後を返す関数 (画面で手順の効き方を見るため)

    Parameters
    ----------
    data: Data
        中身を持つデータ
    recipe: Union[str, Path, dict]
        レシピ
    count: int = 8
        前と後を返す件数 (学習用から無作為に選ぶ)
    fit_limit: int = 100
        当てはめに使う学習用の件数の上限 (書き出しより少なくして速くする)
    seed: Optional[int] = None
        当てはめの見本と件を選ぶ乱数のシード (None なら分割の seed.
        書き出しと同じ見本の選び方)

    Returns
    ----------
    result: dict
        items (index, label (目的の列の値. 数値の配列では正解の件の名前で,
        Data.file_loader に渡すと正解を読める), before (元の中身), after
        (配列)), steps (当てはめた中身の手順), fit_rows (当てはめに使った
        件数)

    Raises
    ----------
    ValueError
        中身を持たない種類, 手順のエラー, 目的の列が手順で消えた場合,
        学習用の件が無い場合, 件数が負か当てはめの件数が 1 未満の場合
    """
    # 引数と手順の確認, 表の手順と分割による学習用の位置の決定
    if data.item_loader is None:
        raise ValueError(
            "中身が無い種類です (画像、文、点群、音声、数値の配列で使う)。"
        )
    if count < 0 or fit_limit < 1:
        raise ValueError("count は 0 以上、fit_limit は 1 以上にしてください。")
    loaded = load_recipe(recipe)
    check_item_steps(loaded["item_steps"], data.kind)
    data, _ = shape_data(data, loaded)
    frame, roles = apply_recipe(data, loaded)
    target = roles.get("target")
    if target and target not in frame.columns:
        raise ValueError(f"目的変数 {target} が手順で消えました。")
    if seed is None:
        seed = int(loaded["split"].get("seed", 0))
    train = frame.loc[
        frame[SPLIT_COLUMN] == "train", ROW_COLUMN
    ].astype(int).tolist()
    if not train:
        raise ValueError("学習用の件がありません (割合か絞り込みを見直す)。")

    # 少ない見本での当てはめと, 無作為に選んだ件への適用
    read = item_reader(data)
    steps = loaded["item_steps"]
    settle_coarse(data, loaded, read, train)
    fit_item_steps(read, train, steps, seed, fit_limit, fit_limit)
    rng = np.random.default_rng(seed)
    chosen = sorted(
        rng.choice(train, min(count, len(train)), replace=False).tolist()
    )
    target = target or roles.get("label")
    items = []
    for index in chosen:
        before = read(index)
        label = data.frame.iloc[index].get(target) if target else None
        items.append({
            "index": int(index),
            "label": None if label is None else str(label),
            "before": before,
            "after": to_array(apply_steps(before, steps), data.kind),
        })
    result = {
        "items": items, "steps": steps,
        "fit_rows": min(len(train), fit_limit),
    }

    return result


def item_reader(data: Data) -> Any:
    """
    中身を読む関数を, 読めない件の場所と直し方を添えたエラーにする関数

    Parameters
    ----------
    data: Data
        中身を持つデータ

    Returns
    ----------
    read: Any
        位置から中身を読む関数
    """
    def read(index: int) -> Any:
        """
        1 件の中身を読む関数

        Parameters
        ----------
        index: int
            元のデータの位置

        Returns
        ----------
        item: Any
            中身
        """
        # 読めない件はファイルの場所を添えて, 除き方を案内
        try:
            item = data.load_item(index)
        except SourceChanged:
            raise
        except Exception as error:
            row = data.frame.iloc[index]
            where = row.get(
                data.roles.get("path", "path"), row.get("file", index)
            )
            raise ValueError(
                f"{where} を読めません "
                f"({error_reason(error).removesuffix('。')})。"
                f"表の手順{quoted_step('filter_rows')}で、"
                "読めない件 (画像は列 width が欠損、点群と音声は列 error が"
                "ある件) を除いてください。"
            ) from error

        return item

    return read


def preview(
    data: Data, recipe: Union[str, Path, dict], upto: int, rows: int = 20
) -> dict:
    """
    手順を 1 つずつかけた前と後の表の様子を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: Union[str, Path, dict]
        レシピ
    upto: int
        この数の手順までかけた後を見る (前は upto - 1 まで)
    rows: int = 20
        返す行の数

    Returns
    ----------
    result: dict
        前と後の行数, 列, 先頭の行, 足した列と消えた列

    Raises
    ----------
    ValueError
        upto が手順の数の範囲の外の場合
    """
    # 手順を upto - 1 と upto までかける
    loaded = load_recipe(recipe)
    if not 0 <= upto <= len(loaded["steps"]):
        raise ValueError(
            f"upto は 0 から {len(loaded['steps'])} の整数にしてください。"
        )
    first = load_recipe(recipe)
    second = load_recipe(recipe)
    early, said = shape_data(data, first, max(upto - 1, 0))
    late, notes = shape_data(data, second, upto)
    if 0 < upto <= shape_count(loaded["steps"]):
        # 表を整える手順の前と後は, 整えた表そのもの (役割の列の確認と
        # 分割は, 整え終えた表にだけかける)
        before = early.frame.copy()
        after = late.frame.copy()
    else:
        before, _ = apply_recipe(early, first, max(upto - 1, 0))
        after, _ = apply_recipe(late, second, upto)
        before = before.drop(columns=[SPLIT_COLUMN, ROW_COLUMN])
        after = after.drop(columns=[SPLIT_COLUMN, ROW_COLUMN])

    # 列の差と先頭の行
    result = {
        "before": frame_view(before, rows),
        "after": frame_view(after, rows),
        "added": [c for c in after.columns if c not in before.columns],
        "removed": [c for c in before.columns if c not in after.columns],
        # 表を整える手順の文 (upto 番目の手順の分だけ)
        "step_notes": notes[len(said):] if upto and (
            loaded["steps"][upto - 1]["op"] in SHAPE_STEPS
        ) else [],
    }
    result = to_json(result)

    return result


def frame_view(frame: pd.DataFrame, rows: int) -> dict:
    """
    表の行数, 列と型, 先頭の行を JSON にできる形にする関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    rows: int
        返す行の数

    Returns
    ----------
    view: dict
        行数 (rows), 列の名前と型 (columns の name と dtype), 先頭の行
        (head. 値は int, 有限の float, bool, str か None)
    """
    # 先頭の行を JSON にできる値にする (入れ物は文字, 欠損と無限大は None)
    head = frame.head(rows)
    records = [
        [
            str(value) if isinstance(value, (list, dict, np.ndarray))
            else None if pd.isna(value) else (
                value if isinstance(
                    value, (int, float, bool, np.number, np.bool_)
                )
                else str(value)
            )
            for value in row
        ]
        for row in head.itertuples(index=False)
    ]
    view = {
        "rows": int(len(frame)),
        "columns": [
            {"name": str(name), "dtype": str(dtype)}
            for name, dtype in frame.dtypes.items()
        ],
        "head": records,
    }
    view = to_json(view)

    return view


def write_frame(frame: pd.DataFrame, path: Path) -> str:
    """
    表を parquet (無ければ csv) で保存する関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    path: Path
        拡張子を除いた保存先

    Returns
    ----------
    name: str
        保存したファイルの名前
    """
    # pyarrow があれば型を保てる parquet
    try:
        target = path.with_suffix(".parquet")
        frame.to_parquet(target, index=False)
    except ImportError:
        target = path.with_suffix(".csv")
        frame.to_csv(target, index=False)
    name = target.name

    return name


def start_writing(
    path: Union[str, Path], overwrite: bool, parent: Optional[int] = None
) -> tuple[Path, Path]:
    """
    データセットを書き出す一時ディレクトリを作る関数

    バージョン 1 とバージョン 2 の書き出しで共通. 一時ディレクトリに書いてから
    finish_writing で入れ替える. parent を渡すと, 一時ディレクトリは
    途中の場所を含まない手元の一時の場所に作り, 既にある場所は開いた親
    に対してリンクをたどらずに確かめる

    Parameters
    ----------
    path: Union[str, Path]
        書き出すディレクトリ (parent を渡すと最後の部分が親の中の名前.
        途中は使わないので, 開いた親と合うことは使う側が確かめる)
    overwrite: bool
        既にあるディレクトリを置き換えるか
    parent: Optional[int] = None
        使う側が開いた, 書き出す場所の親のディレクトリの記述子

    Returns
    ----------
    places: tuple[Path, Path]
        書き出す場所と, 一時ディレクトリ

    Raises
    ----------
    FileExistsError
        ディレクトリが既にあり, overwrite が False の場合と, データセット
        ではない (dataset.yaml の無い) ディレクトリを置き換えようとした場合
    ValueError
        parent を渡し, 最後の部分が親の中の名前にできない場合
    """
    # 開いた親に書く場合 (途中の場所は使わない)
    final = Path(path).expanduser()
    if parent is not None:
        name = entry_name(final)
        state = entry_state(parent, name)
        if state is not None and not overwrite:
            raise FileExistsError(f"{final} は既にあります。")
        if state == "other":
            raise FileExistsError(
                f"{final} はデータセットではないので置き換えません。"
            )
        places = (final, make_holder(name))
        return places

    # 置き換えられるのは, 前に書き出したデータセットだけ
    if final.exists():
        if not overwrite:
            raise FileExistsError(f"{final} は既にあります。")
        if not (final / "dataset.yaml").is_file():
            raise FileExistsError(
                f"{final} はデータセットではないので置き換えません。"
            )

    # 前の失敗で残った一時ディレクトリは消して作り直す
    target = final.with_name(f".{final.name}.writing")
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    places = (final, target)

    return places


def drop_writing(target: Path, parent: Optional[int] = None) -> None:
    """
    書き出しに失敗した一時ディレクトリを消す関数

    Parameters
    ----------
    target: Path
        start_writing が返した一時ディレクトリ
    parent: Optional[int] = None
        start_writing に渡した親の記述子 (渡していれば手元の一時の場所
        ごと消す)

    Returns
    ----------
    None
    """
    # 開いた親に書く場合は手元の一時の場所ごとの消去
    if parent is not None:
        drop_holder(target)
        return
    shutil.rmtree(target, ignore_errors=True)


def finish_writing(
    target: Path, final: Path, info: dict, parent: Optional[int] = None
) -> None:
    """
    説明を書き, 一時ディレクトリを書き出す場所に入れ替える関数

    Parameters
    ----------
    target: Path
        一時ディレクトリ
    final: Path
        書き出す場所
    info: dict
        dataset.yaml の中身
    parent: Optional[int] = None
        start_writing に渡した親の記述子 (渡していれば, 親に対してリンク
        をたどらずに入れ替える)

    Returns
    ----------
    None

    Raises
    ----------
    FileExistsError
        parent を渡し, 書き出す場所がデータセットではないものに替わった
        場合
    """
    # 説明は最後に書き, 前のデータセットと入れ替える. 中身が前と同じなら
    # 時刻も前のままにし, 説明のファイルを変えない
    keep_times(target, final, info, parent)
    (target / "dataset.yaml").write_text(dump_info(info), encoding="utf-8")
    if parent is not None:
        move_into(target, parent, entry_name(final), final)
        return
    if final.exists():
        shutil.rmtree(final)
    target.rename(final)


# 書き出し直しで比べる, 前の dataset.yaml の大きさの上限 (超えれば違う
# とする)
INFO_LIMIT = 16 * 1024 * 1024


def dump_info(info: dict) -> str:
    """
    dataset.yaml に書く文字を返す関数

    Parameters
    ----------
    info: dict
        dataset.yaml の中身

    Returns
    ----------
    text: str
        YAML の文字
    """
    # 項目の順は書いた順のまま
    text = yaml.safe_dump(info, allow_unicode=True, sort_keys=False)

    return text


def keep_times(
    target: Path, final: Path, info: dict, parent: Optional[int] = None
) -> None:
    """
    書き出す場所の前のデータセットと中身が同じなら, 説明の時刻を前の
    時刻に戻す関数

    学習の実験は dataset.yaml のハッシュ値をデータセットの目印に残す.
    中身が同じ書き出し直しで時刻だけが替わると, 学習し直す必要が無いのに
    目印が違ってしまうため. 戻す時刻は作った時刻 (created_at) と, 元の
    ファイルを変えた時刻 (source.modified). 同じとするのは, dataset.yaml
    以外のファイルがバイトまで同じで, dataset.yaml も前の時刻にすれば
    同じ文字になる場合だけ. 前のデータセットが無いか読めなければ何も
    しない

    Parameters
    ----------
    target: Path
        中身を書き終えた一時ディレクトリ (dataset.yaml はまだ無い)
    final: Path
        書き出す場所
    info: dict
        dataset.yaml の中身 (同じなら時刻を前の時刻に替える)
    parent: Optional[int] = None
        start_writing に渡した親の記述子

    Returns
    ----------
    None
    """
    # 前のデータセットの説明 (リンクはたどらない)
    try:
        fd = open_previous(final, parent)
    except OSError:
        return
    try:
        text = read_file(fd, "dataset.yaml", INFO_LIMIT).decode("utf-8")
        candidate = with_times(info, yaml.safe_load(text))

        # 前の時刻にした説明と, 他のファイルの比べ
        same = (
            candidate is not None and dump_info(candidate) == text
            and same_tree(target, fd, frozenset({"dataset.yaml"}))
        )
    except Exception:
        # 前のものが読めない, 壊れている (日付として正しくない値, 深すぎる
        # 入れ子など) 場合は違うとし, 書き出しは止めない
        same = False
    finally:
        os.close(fd)
    if same and candidate is not None:
        info.update(candidate)


def with_times(info: dict, before: Any) -> Optional[dict]:
    """
    説明の時刻を, 前の説明の時刻に替えたコピーを返す関数

    Parameters
    ----------
    info: dict
        今の dataset.yaml の中身
    before: Any
        前の dataset.yaml を読んだ値

    Returns
    ----------
    candidate: Optional[dict]
        created_at と source.modified (両方にある場合) を前の値にした
        コピー. 前の説明に created_at が無ければ None
    """
    # 作った時刻
    if not isinstance(before, dict) or before.get("created_at") is None:
        return None
    candidate = {**info, "created_at": before["created_at"]}

    # 元のファイルを変えた時刻 (同じ中身を書き直しても替わるため)
    source, previous = info.get("source"), before.get("source")
    if (isinstance(source, dict) and isinstance(previous, dict)
            and "modified" in source and "modified" in previous):
        candidate["source"] = {**source, "modified": previous["modified"]}

    return candidate


def source_name(place: Union[str, Path]) -> str:
    """
    説明の source に書く, 元の場所の名前を返す関数

    手元のディレクトリの構成を残さないため, 最後の部分だけにする

    Parameters
    ----------
    place: Union[str, Path]
        元の場所 (ディレクトリかファイル)

    Returns
    ----------
    name: str
        場所の名前 (. や .. は畳んだ先の名前. ~ だけとルートは空)
    """
    # . と .. だけを畳んで最後の部分 (シンボリックリンクはたどらず, 渡した
    # 名前のまま. ~ だけやルートは手元の名前になるので空)
    text = str(place)
    if text.strip().rstrip("/\\") in ("~", ""):
        name = ""
        return name
    name = Path(os.path.abspath(os.path.expanduser(text))).name

    return name


def shared_source(data: Data, value: Optional[str] = None) -> dict:
    """
    バージョン 1 の書き出しの source に書く, 手元の場所を除いたコピーを返す関数

    データセットは人に渡すことがあるので, 読み込んだ場所 (path) と 1 件の
    場所の基 (root) は名前 (name) だけにする. 表と時系列は, 読み込んだ表の
    列の名前の並び (columns) を添える

    Parameters
    ----------
    data: Data
        読み込んだデータ
    value: Optional[str] = None
        数値の配列で, 1 件に 1 つの値を正解にしたときの目的の列

    Returns
    ----------
    shared: dict
        path と root を除き, 場所があれば name, paths (name_only), note を,
        表と時系列なら columns を添えたコピー (つないだ表の parts の
        path も name にする). 数値の配列なら, options に決まった配列の名前を
        足す
    """
    # 場所の名前は読み込んだ場所 (無ければ 1 件の場所の基) の最後の部分
    source = data.source
    shared = {
        key: value for key, value in source.items()
        if key not in (*LOCAL_PLACES, *ARRAY_RECORDS)
    }
    place = next(
        (source[key] for key in LOCAL_PLACES if source.get(key)), None
    )
    if place is not None:
        shared = {
            "name": source_name(place), **shared,
            "paths": "name_only", "note": SOURCE_NOTE,
        }

    # つないだ表のファイルも, 場所を名前だけにする
    parts = source.get("parts")
    if isinstance(parts, list):
        shared["parts"] = [
            {
                **{key: value for key, value in part.items()
                   if key != "path"},
                "name": source_name(part.get("path", "")),
            } if isinstance(part, dict) else part
            for part in parts
        ]

    # 推論で新しいファイルを読むときに, 同じ名前の配列を選ぶための設定
    if data.kind == "array":
        shared["options"] = named_options(source, value)

    # 読む側が元のデータの列を知るための, 列の名前だけ (値は残さない)
    if data.kind in TABLE_KINDS:
        shared["columns"] = [str(name) for name in data.frame.columns]

    return shared


def learned_targets(data: Data, prepared: Prepared) -> list[str]:
    """
    元の行の指紋で比べない目的変数の列を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    prepared: Prepared
        前処理の結果

    Returns
    ----------
    targets: list[str]
        書き出しの目的変数と正解の列に, レシピか読み込みの目的変数を足した
        もの (時系列の lead の range では書き出しの目的変数が y_lead1 に
        置き換わり, 元の y が残るため)
    """
    names = [prepared.target, *prepared.targets,
             prepared.recipe.get("target"), data.roles.get("target")]
    targets = [str(name) for name in names if name]

    return targets


def export_dataset(
    data: Data, recipe: Union[str, Path, dict], path: Union[str, Path],
    name: Optional[str] = None, overwrite: bool = False,
    parent: Optional[int] = None
) -> dict:
    """
    前処理して分割したデータを, 学習用のディレクトリに書き出す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: Union[str, Path, dict]
        レシピ (YAML のファイルか辞書. 鍵は load_recipe)
    path: Union[str, Path]
        書き出すディレクトリ
    name: Optional[str] = None
        データセットの名前 (省略するとディレクトリの名前)
    overwrite: bool = False
        既にあるディレクトリを置き換えるか
    parent: Optional[int] = None
        使う側が開いた, 書き出す場所の親のディレクトリの記述子 (渡すと
        path の最後の部分を親の中の名前とし, 途中の場所をたどらずに書く.
        path の途中は使わないので, 開いた親と合うことは使う側が確かめる.
        閉じるのは使う側)

    Returns
    ----------
    info: dict
        書き出した dataset.yaml の中身

    Raises
    ----------
    FileExistsError
        ディレクトリが既にあり, overwrite が False の場合と, データセット
        ではない (dataset.yaml の無い) ディレクトリを置き換えようとした場合
    ValueError
        parent を渡し, path の最後の部分が親の中の名前にできない場合
    """
    # グラフは 1 行 1 件の表にならないので, 書く形が違う (循環の import を
    # 避けるため, ここで読む)
    if data.kind == "graph":
        from ml_eda.graphset import export_graphs

        info = export_graphs(data, recipe, path, name, overwrite, parent)
        return info

    # 一時ディレクトリで前処理 (中身の配列も 1 件ずつここに書く) を
    # 済ませてから入れ替える. 失敗したら一時ディレクトリを消す
    final, target = start_writing(path, overwrite, parent)
    try:
        prepared = prepare(data, recipe, item_dir=target)
        splits = {}
        for split, frame in prepared.frames.items():
            splits[split] = {
                "file": write_frame(frame, target / split),
                "rows": int(len(frame)),
            }
            if split in prepared.arrays:
                splits[split]["items"] = f"{split}_items.npy"
                splits[split]["shape"] = list(prepared.arrays[split].shape)
            if split in prepared.target_arrays:
                splits[split]["target_items"] = f"{split}_target_items.npy"
                splits[split]["target_shape"] = list(
                    prepared.target_arrays[split].shape
                )
            if prepared.material_arrays:
                splits[split]["materials"] = {
                    key: {"items": f"{split}_{key}_items.npy",
                          "shape": list(arrays[split].shape)}
                    for key, arrays in prepared.material_arrays.items()
                }
        if prepared.valid_part is not None:
            splits["valid"]["from_train"] = to_plain(prepared.valid_part)
        (target / "recipe.yaml").write_text(
            yaml.safe_dump(to_plain(prepared.recipe), allow_unicode=True,
                           sort_keys=False),
            encoding="utf-8"
        )

        # 説明
        first = next(iter(prepared.frames.values()))
        reference = prepared.frames.get("train", first)
        materials = described_materials(data.kind, prepared.recipe)
        info = {
            "format_version": (MATERIALS_FORMAT_VERSION if materials
                               else DATASET_FORMAT_VERSION),
            "name": name or final.name,
            "created_at": dt.datetime.now().astimezone().isoformat(),
            "kind": data.kind,
            "task": prepared.recipe["task"],
            "target": prepared.target,
            **({"targets": list(prepared.targets)} if prepared.targets
               else {}),
            "features": [
                {"name": str(c), "dtype": str(reference[c].dtype)}
                for c in prepared.features
            ],
            **({"materials": materials} if materials else {}),
            "classes": prepared.classes,
            "text_column": (
                data.roles.get("text") if data.kind == "text" else None
            ),
            "splits": splits,
            "source": to_plain(shared_source(
                data, None if prepared.target_arrays else prepared.target
            )),
            "recipe": "recipe.yaml",
            "notes": prepared.notes,
        }
        if data.kind == "array":
            # 正解が 1 件に 1 つの値なら, 正解の配列は使っていない
            info["arrays"] = to_plain({
                **coarse_sides(
                    data.source["arrays"], prepared.recipe["item_steps"]
                ),
                **({} if prepared.target_arrays else {"target": None}),
            })
        if prepared.anomaly is not None:
            info["anomaly"] = to_plain(prepared.anomaly)
        if prepared.uplift is not None:
            info["uplift"] = to_plain(prepared.uplift)
        if prepared.price is not None:
            info["price"] = to_plain(prepared.price)
        if prepared.demand is not None:
            info["demand"] = to_plain(prepared.demand)
        # 学習したときの値 (書き出した後の段階が, 学習と同じ読み方で値を読む
        # ため). 元の値が分かるのは, 元の表のある書き出しのときだけ
        written = describe_written(
            info, prepared.recipe, data.frame,
            prepared.positions.get("train"), prepared.target_kinds
        )
        if written is not None:
            info["written"] = written
        # 表と時系列は, 学習用と検証用に入った元の行の指紋 (推論で学習に
        # 使った行を見分けるため)
        if data.kind in ("table", "timeseries") and prepared.positions:
            targets = learned_targets(data, prepared)
            columns = compared_columns(
                data.frame, targets, data.source.get("options") or {}
            )
            write_learned(
                data.frame, prepared.positions, columns, target,
                model_columns(data.frame, prepared.recipe, prepared.features,
                              columns, targets)
            )
        finish_writing(target, final, info, parent)
    except Exception:
        drop_writing(target, parent)
        raise

    return info


def lag_follows(steps: list[dict], place: int) -> bool:
    """
    手順の後ろに, 過去の値の列を作る手順 (lag) があるかを返す関数

    Parameters
    ----------
    steps: list[dict]
        レシピの手順
    place: int
        手順の位置

    Returns
    ----------
    follows: bool
        後ろに lag があれば True
    """
    follows = any(spec["op"] == "lag" for spec in steps[place + 1:])

    return follows


def named_columns(spec: dict) -> Optional[list[str]]:
    """
    行を落とす手順に書いた列の名前を返す関数

    Parameters
    ----------
    spec: dict
        手順 (drop_missing か drop_duplicates)

    Returns
    ----------
    names: Optional[list[str]]
        列の名前の並び (書いていなければ None. 全ての列を見る)
    """
    columns = spec.get("columns")
    if columns in (None, "auto") or (
        columns == [] and spec["op"] == "drop_duplicates"
    ):
        return None
    names = [columns] if isinstance(columns, str) else list(columns)

    return names


def read_columns(spec: dict) -> set[str]:
    """
    手順が値を読む列の名前を返す関数

    Parameters
    ----------
    spec: dict
        当てはめた手順

    Returns
    ----------
    names: set[str]
        手順に書いた列と, auto で選んだ列 (系列を分ける列と時刻の列も)
    """
    names = set(spec.get("state", {}).get("columns", []))
    for key in ("columns", "column", "by", "time"):
        value = spec.get(key)
        names.update([value] if isinstance(value, str) else value or [])

    return names


def restore_rows(
    frame: pd.DataFrame, count: int, copies: dict[int, int],
    dropped: dict[int, str], changed: set[int]
) -> pd.DataFrame:
    """
    行を落とした表を, 入力の行の並びに戻す関数

    Parameters
    ----------
    frame: pd.DataFrame
        行の名前が入力の行の位置の表
    count: int
        入力の行の数
    copies: dict[int, int]
        重複として落とした行から残した行
    dropped: dict[int, str]
        落とした行から手順の名前
    changed: set[int]
        重複として落とした行のうち, 予測に使う値が残した行と違う行

    Returns
    ----------
    result: pd.DataFrame
        入力と同じ行の数の表 (重複は残した行の値, 落とした行は欠損).
        attrs["dropped"] に落とした行の位置から手順の名前, attrs["copied"]
        に, 自分と値の違う行の値を入れた行の位置から, その行の位置
    """
    # 重複した行は残した行の値 (残した行が後で落ちたら同じく落とす)
    source = np.arange(count)
    lost = dict(dropped)
    copied: dict[int, int] = {}
    for row in sorted(copies):
        kept = copies[row]
        differs = row in changed
        while kept in copies:
            differs |= kept in changed
            kept = copies[kept]
        source[row] = kept
        if kept in lost:
            lost[row] = lost[kept]
        elif differs:
            copied[row] = kept
    result = frame.reindex(source).reset_index(drop=True)
    result.attrs["dropped"] = lost
    result.attrs["copied"] = copied

    return result


def without_column(state: dict, name: str) -> dict:
    """
    当てはめた値から 1 つの列を除く関数

    Parameters
    ----------
    state: dict
        手順の当てはめた値 (columns と, 列ごとの値の辞書)
    name: str
        除く列の名前

    Returns
    ----------
    result: dict
        name を除いたコピー
    """
    # 列の並びと, 列の名前を鍵にした辞書 (values, categories, bounds)
    result = {}
    for key, value in state.items():
        if key == "columns":
            result[key] = [c for c in value if c != name]
        elif isinstance(value, dict):
            result[key] = {k: v for k, v in value.items() if k != name}
        else:
            result[key] = value

    return result


def only_column(state: dict, name: str) -> dict:
    """
    当てはめた値を 1 つの列だけにする関数

    Parameters
    ----------
    state: dict
        手順の当てはめた値 (columns と, 列ごとの値の辞書)
    name: str
        残す列の名前

    Returns
    ----------
    result: dict
        name だけのコピー
    """
    # 列の並びと, 列の名前を鍵にした辞書 (values, bounds)
    result = {}
    for key, value in state.items():
        if key == "columns":
            result[key] = [c for c in value if c == name]
        elif isinstance(value, dict):
            result[key] = {k: v for k, v in value.items() if k == name}
        else:
            result[key] = value

    return result


@dataclass
class Dataset:
    # 書き出したディレクトリ
    path: Path
    # dataset.yaml の中身
    info: dict
    # 分割ごとの表
    frames: dict
    # 当てはめた値を含むレシピ
    recipe: dict

    @property
    def features(self) -> list[str]:
        """
        学習に使う列の名前の並びを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        names: list[str]
            列の名前
        """
        # 説明の features の名前
        names = [item["name"] for item in self.info["features"]]

        return names

    @property
    def target(self) -> Optional[str]:
        """
        目的の列の名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        target: Optional[str]
            目的の列 (無ければ None)
        """
        # 説明の target
        target = self.info.get("target")

        return target

    @property
    def targets(self) -> list[str]:
        """
        正解の列の名前の並びを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        targets: list[str]
            説明の targets (無ければ目的の列 1 つか空)
        """
        # 複数の正解の列は targets, 1 つなら target
        targets = list(self.info.get("targets") or (
            [self.target] if self.target else []
        ))

        return targets

    def truth_names(self) -> set[str]:
        """
        推論するデータでは分からないことがある, 正解の列の名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        names: set[str]
            説明の正解の列と, レシピに書いた正解の列
        """
        # 需要の予測の説明の target は期間の合計で, range の lead の説明の
        # targets は先の値の列なので, レシピに書いた元の列も見る
        names = {
            str(name) for name in (
                *self.targets, self.recipe.get("target"),
                *(self.recipe.get("targets") or [])
            ) if name
        }

        return names

    def materials(self, split: str) -> dict[str, np.ndarray]:
        """
        分割の入力データごとの配列を返す関数

        Parameters
        ----------
        split: str
            train, valid, test, unlabeled のどれか

        Returns
        ----------
        arrays: dict[str, np.ndarray]
            入力データの名前から (件数, ...) の配列 (説明の materials の順. 入力データが
            1 つなら x だけ)
        """
        # 先頭の入力データは, 中身の配列があればその配列, 無ければ学習に使う列.
        # 足した表の入力データは学習に使う列, 他は入力データごとの中身の配列
        described = self.info["splits"][split]
        listed = self.info.get("materials") or [{"name": MAIN_MATERIAL}]
        arrays = {}
        for index, material in enumerate(listed):
            name = material["name"]
            items = (described.get("items") if index == 0
                     else (described.get("materials") or {}).get(
                         name, {}).get("items"))
            arrays[name] = (
                np.load(self.path / items, allow_pickle=False, mmap_mode="r")
                if items else self.frames[split][self.features].to_numpy(
                    dtype=np.float32, copy=True
                )
            )

        return arrays

    def arrays(self, split: str) -> tuple[Any, Optional[np.ndarray]]:
        """
        分割の特徴量と目的の値を numpy の配列で返す関数

        Parameters
        ----------
        split: str
            train, valid, test, unlabeled のどれか

        Returns
        ----------
        x: Any
            入力データが 2 つ以上なら, 入力データの順の配列の組. 1 つなら次の配列 1 つ.
            表は (件数, 列の数) の float32 の配列. 画像, 文, 点群, 音声,
            数値の配列は 1 件ごとの前処理で作った配列で, 形は次の通り. 画像は
            (件数, チャンネル, 高さ, 幅). 文は (件数, 並びの長さ) の番号
            で, 学習済みのモデルの tokenizer では (件数, 2, 並びの長さ). 点群は
            (件数, 点の数, 3). 音声は (件数, チャンネル, サンプル数). 数値の
            配列は (件数, チャンネル, 空間...) の float32 (複素数は complex64).
            pretrained_feature_extractor か pretrained_image_processor
            をかけた場合は, その手順が返す形
        y: Optional[np.ndarray]
            目的の値 (分類, 異常の検知, 結果が binary の効果を見積もるは
            int64, 他は float32. 正解の列が複数なら (件数, 正解の列の数) の
            float32. 正解の手順の正解の配列があればその配列で, 正解の文の
            手順は (件数, 2, 並びの長さ) の int64, 区間の正解の手順は
            (件数, 刻みの数, クラスの数) の uint8, 正解の音声を入力に
            そろえる手順は (件数, チャンネル, サンプル数) の float32, 正解の
            配列をそろえる手順は (件数, チャンネル, 空間...) の float32
            (複素数は complex64. 値は元の単位)). 目的の列が無い場合と, 目的の
            値が全て欠けた分割 (unlabeled) は None
        """
        # 特徴量 (画像などは中身の配列) と目的の値を取り出す. 入力データが 2 つ以上
        # なら, 入力データの順の組
        frame = self.frames[split]
        found = tuple(self.materials(split).values())
        x = found if len(found) > 1 else found[0]
        # 正解の文の手順で番号にした正解は, 書き出した配列 (書き込める
        # 配列にする)
        target_items = self.info["splits"][split].get("target_items")
        if target_items:
            y = np.load(self.path / target_items, allow_pickle=False)
            return x, y
        y = None
        labeled = (
            bool(self.target) and self.target in frame.columns
            and bool(frame[self.target].notna().any())
        )
        if labeled:
            binary = (self.info.get("uplift") or {}).get("outcome") == (
                "binary"
            )
            dtype = (
                np.int64
                if self.info["task"] in ("classification", "anomaly")
                or binary
                else np.float32
            )
            # 書き込める配列にする (PyTorch のテンソルにそのまま渡せるように).
            # 正解の列が複数なら (件数, 正解の列の数)
            names = self.targets
            y = (
                frame[names].to_numpy(dtype=np.float32, copy=True)
                if len(names) > 1
                else frame[self.target].to_numpy(dtype=dtype, copy=True)
            )

        return x, y

    def shape(self, frame: pd.DataFrame) -> pd.DataFrame:
        """
        新しいデータに, レシピの先頭の表を整える手順 (行の集計, 記録の
        無い日の 0 埋め) をかける関数

        Parameters
        ----------
        frame: pd.DataFrame
            元のデータと同じ列を持つ表

        Returns
        ----------
        shaped: pd.DataFrame
            整えた表 (行の名前は 0 からの位置. 表を整える手順が無ければ
            入力の表そのもの). transform の結果の行はこの表の行と合う.
            目的変数の列が表に無ければ, その列は集計も 0 埋めもしない
        """
        # 表を整える手順の無いレシピは, コピーせずにそのまま
        if not shape_count(self.recipe["steps"]):
            return frame

        # 表に無い目的変数は, 集計も 0 埋めもしない (他の手順と同じ)
        shaped, _ = shape_frame(
            frame, self.recipe["steps"], self.truth_names()
        )

        return shaped

    def transform(
        self, frame: pd.DataFrame, shaped: bool = False
    ) -> pd.DataFrame:
        """
        新しいデータ (推論のときなど) に, 当てはめた前処理をかける関数

        Parameters
        ----------
        frame: pd.DataFrame
            元のデータと同じ列を持つ表
        shaped: bool = False
            既に shape で表を整えた表か (True なら表を整える手順を
            かけない)

        Returns
        ----------
        result: pd.DataFrame
            学習に使う列だけの表 (当てはめた値をそのまま使う). 行は入力と
            同じ並び (行の名前は 0 からの位置. 表を整える手順があれば,
            shape で整えた後の表の並び) で, 行を落とす手順で落ちた
            行は欠損. 落ちた行と手順の名前は result.attrs["dropped"] (行の
            位置から手順の名前). 重複を除く手順は, 後ろに過去の値の列を
            作る手順 (lag) があるときだけかけ, 除いた行には残した行の値を
            入れる. そのうち自分の値が残した行と違う行は
            result.attrs["copied"] (行の位置から, 残した行の位置)

        Raises
        ----------
        ValueError
            同じ名前の列がある場合と, 前処理に要る列が無い場合
        """
        # 同じ名前の列は, どちらを使うか決められない
        names = [str(name) for name in frame.columns]
        twins = sorted({name for name in names if names.count(name) > 1})
        if twins:
            raise ValueError(
                f"同じ名前の列があります: {', '.join(twins)}。列の名前を"
                "変えてから渡してください。"
            )
        frame = frame.copy()
        frame.columns = names
        frame = frame.reset_index(drop=True)

        # 表を整える手順 (行の形が変わるので, 結果の行は整えた表の並び)
        if not shaped:
            frame = self.shape(frame)

        # 過去の値の列が目的の列を読む場合と, 正解の列を見て行を除いてから
        # 過去の値の列を作る場合, 学習のときは正解の列が分かる行だけで前後
        # 関係を作った. 分かる行は分かる行だけでかけ, 分からない行 (先の
        # 予測など) は全ての行でかけた値を使う
        names = self.history_truths(frame)
        known = frame[names].notna().all(axis=1).to_numpy()
        if known.all() or not known.any():
            result = self.apply_steps(frame)
            return result
        everything = self.apply_steps(frame)
        part = self.apply_steps(frame[known].reset_index(drop=True))
        rows = np.flatnonzero(known)
        lost = {
            row: op for row, op in everything.attrs["dropped"].items()
            if not known[row]
        }
        lost.update({
            int(rows[row]): op for row, op in part.attrs["dropped"].items()
        })
        copied = {
            row: kept for row, kept in everything.attrs["copied"].items()
            if not known[row]
        }
        copied.update({
            int(rows[row]): int(rows[kept])
            for row, kept in part.attrs["copied"].items()
        })
        # 真偽や文字の列があると, 配列にした値は整数の列に入れられないので,
        # 列の型を保ったまま合わせて, 元の並びに戻す (concat は attrs を比べ,
        # 配列が入っていると止まるので, 外してから合わせる)
        pieces = [everything[~known], part.set_axis(rows)]
        for piece in pieces:
            piece.attrs = {}
        result = pd.concat(pieces).sort_index()
        result.attrs = {**everything.attrs, "dropped": lost, "copied": copied}

        return result

    def history_truths(self, frame: pd.DataFrame) -> list[str]:
        """
        過去の値の列の前後関係を, 学習のときと同じ行で作るために値の有無を
        見る正解の列を返す関数

        Parameters
        ----------
        frame: pd.DataFrame
            推論するデータの表

        Returns
        ----------
        names: list[str]
            表にある正解の列のうち, 過去の値の列 (lag) が読む目的の列と,
            lag より前の欠損か条件で行を落とす手順が見る, 目的の列の他の
            正解の列 (どちらも無ければ空)
        """
        # 目的の列だけが分からない行は, lag が目的の列を読まなければ, 後ろの
        # 行にとっての過去の行に数える
        target = self.target
        others = self.truth_names() - {target}
        steps = self.recipe["steps"]
        names = set()
        for place, spec in enumerate(steps):
            if spec["op"] == "lag" and target in (
                spec.get("state", {}).get("columns", [])
            ):
                names.add(target)
            if not lag_follows(steps, place):
                continue
            if spec["op"] == "drop_missing":
                columns = named_columns(spec)
                names |= others if columns is None else others & set(columns)
            if spec["op"] == "filter_rows":
                names |= others & {spec.get("column")}
        found = [name for name in frame.columns if name in names]

        return found

    def apply_steps(self, frame: pd.DataFrame) -> pd.DataFrame:
        """
        行の名前が 0 からの位置の表に, 当てはめた前処理をかける関数

        Parameters
        ----------
        frame: pd.DataFrame
            元のデータと同じ列を持つ表

        Returns
        ----------
        result: pd.DataFrame
            学習に使う列だけの表 (当てはめた値をそのまま使う). 行は入力と
            同じ並びで, 行を落とす手順で落ちた行は欠損. attrs の dropped
            と copied は transform の結果と同じ
        """
        # 当てはめ直さずに, 保存した値と列での手順の適用. 行を落とす手順は,
        # 過去の値の列の前後関係を学習のときとそろえるためにかけ, 最後に
        # 入力の行の並びに戻す (重複した行は残した行と同じ値, 落とした行は
        # 欠損). 目的の列を書き換える手順は,
        # 過去の値の列 (lag) が目的の列を読み, 目的の列 (過去の値) を
        # 渡された場合は学習のときと同じく目的の列にもかけ (lag が同じ
        # 値を読むように), それ以外は目的の列だけを除いてかける (同じ
        # 手順で変えた特徴量は学習のときと同じ値に)
        result = frame.copy()
        count = len(result)
        copies: dict[int, int] = {}
        changed: set[int] = set()
        dropped: dict[int, str] = {}
        target = self.target
        keep_target = bool(target) and target in result.columns and any(
            spec["op"] == "lag"
            and target in spec.get("state", {}).get("columns", [])
            for spec in self.recipe["steps"]
        )
        for place, spec in enumerate(self.recipe["steps"]):
            step = STEPS[spec["op"]]
            state = spec.get("state", {})
            columns = state.get("columns", [])
            reads_only = spec["op"] == "lag"
            # 表を整える手順は transform の初めにかけた
            if spec["op"] in SHAPE_STEPS:
                continue
            # 正解を先へずらす手順は, 正解が分からない行を予測するので
            # かけない. 目的の列を書き換える condition は, 目的の列の過去
            # の値を読む lag のために目的の列を渡した場合だけかける
            if spec["op"] == "lead":
                continue
            if spec["op"] == "condition" and target and target in (
                spec.get("column"), spec.get("name")
            ) and not (keep_target and target in result.columns):
                continue
            if spec["op"] == "condition" and spec.get("column") not in (
                result.columns
            ):
                raise ValueError(
                    f"condition にかける列がありません: {spec.get('column')}"
                )
            # 重複した行を除くのは, 後ろの lag が読む行を学習のときとそろえる
            # ためだけ. lag が無ければ, どの行も自分の値で予測する
            if spec["op"] == "drop_duplicates":
                if lag_follows(self.recipe["steps"], place):
                    result = self.drop_twins(result, place, copies, changed)
                continue
            if step.changes_rows:
                result = self.drop_rows(result, spec, dropped)
                continue
            dropped_target = False
            if target and target in columns and not (
                reads_only or keep_target
            ):
                state = without_column(state, target)
                columns = state["columns"]
                dropped_target = True
                if not columns:
                    # 目的の列だけの手順も, 欠損の目印の列は学習のときと同じ 0
                    if spec.get("indicator"):
                        result[f"{target}_missing"] = 0
                    continue
            params = {
                k: v for k, v in spec.items() if k not in ("op", "state")
            }
            if "columns" in state:
                params["columns"] = [c for c in columns if c in result]
                # 当てはめた列が無ければ, 途中で落ちる前に分かるエラーに
                # (目的の列の過去の値の列は, 目的の列 (過去の値) が要る)
                # (落とす列は入力に無くてよい)
                absent = [c for c in columns if c not in result]
                if absent and not reads_only and spec["op"] != "drop_columns":
                    lagged = re.compile(
                        rf"{re.escape(str(self.target))}_(lag|mean)\d+"
                    )
                    hint = (
                        f"。目的変数 {self.target} の過去の値から作る列は、"
                        f"{self.target} の過去の値を含めて渡してください。"
                        if self.target and any(
                            lagged.fullmatch(c) for c in absent
                        ) else ""
                    )
                    raise ValueError(
                        f"{spec['op']} にかける列がありません: "
                        f"{', '.join(absent)}{hint or '。'}"
                    )
            result = step.apply(result, params, state)
            # 除いた目的の列の欠損の目印は, 学習のときと同じ 0 (目的の列が
            # 欠損した行は学習に使わない)
            if dropped_target and spec.get("indicator"):
                result[f"{target}_missing"] = 0
        # 学習に使う列が足りない場合は, 黙って落とさずにエラーにする
        missing = [c for c in self.features if c not in result.columns]
        if missing:
            raise ValueError(
                f"前処理の後に、学習に使う列が足りません: {', '.join(missing)}"
                " (元のデータと同じ列を渡してください。カンマ付きの数などは "
                "load_data で読んだ後の形にそろえてください)。"
            )
        result = restore_rows(
            result[self.features], count, copies, dropped, changed
        )

        return result

    def drop_twins(
        self, frame: pd.DataFrame, place: int, copies: dict[int, int],
        changed: set[int]
    ) -> pd.DataFrame:
        """
        推論のときに重複した行を除く手順をかけ, 残した行を記録する関数

        Parameters
        ----------
        frame: pd.DataFrame
            表 (行の名前は入力の行の位置)
        place: int
            重複した行を除く手順の位置
        copies: dict[int, int]
            除いた行から残した行 (書き足す)
        changed: set[int]
            除いた行のうち, 予測に使う値が残した行と違う行 (書き足す)

        Returns
        ----------
        result: pd.DataFrame
            重複した行を除いた表
        """
        # 比べる列が同じ行のうち, 最初の行を残す
        columns = named_columns(self.recipe["steps"][place])
        subset = [
            c for c in frame.columns
            if (c not in HIDDEN if columns is None else c in columns)
        ]
        if not subset:
            return frame
        codes = frame.groupby(subset, dropna=False, sort=False).ngroup()
        first = pd.Series(frame.index, index=frame.index).groupby(
            codes
        ).transform("first")
        twin = frame.duplicated(subset=subset, keep="first")
        lost = frame.index[twin]
        copies.update({int(r): int(first[r]) for r in lost})

        # 後ろの手順と学習に使う列のうち, 正解でない列の値の違い
        used = set(self.features)
        for spec in self.recipe["steps"][place + 1:]:
            if spec["op"] != "drop_columns":
                used |= read_columns(spec)
        names = [
            c for c in frame.columns if c in used - self.truth_names()
        ]
        own = frame.loc[lost, names]
        kept = frame.loc[first[twin], names].set_axis(lost)
        same = ((own == kept) | own.isna()) & (own.isna() == kept.isna())
        changed.update(int(r) for r in lost[~same.all(axis=1)])
        result = frame[~twin]

        return result

    def drop_rows(
        self, frame: pd.DataFrame, spec: dict, dropped: dict[int, str]
    ) -> pd.DataFrame:
        """
        推論のときに, 欠損か条件で行を落とす手順をかけ, 落とした行を記録する
        関数

        Parameters
        ----------
        frame: pd.DataFrame
            表 (行の名前は入力の行の位置)
        spec: dict
            行を落とす手順
        dropped: dict[int, str]
            落とした行から手順の名前 (書き足す)

        Returns
        ----------
        result: pd.DataFrame
            行を落とした表

        Raises
        ----------
        ValueError
            絞る列が入力に無い場合
        """
        # 欠損は正解の列を見ない. 条件は正解の列が分からない行を残す (推論
        # のときは正解の列が分からない行を予測するため)
        op = spec["op"]
        params = {k: v for k, v in spec.items() if k not in ("op", "state")}
        truths = self.truth_names()
        if op == "drop_missing":
            columns = named_columns(spec)
            subset = [
                c for c in frame.columns if c not in truths
                and (c not in HIDDEN if columns is None else c in columns)
            ]
            lost = frame[subset].isna().any(axis=1)
        else:
            column = params.get("column")
            if column not in frame.columns:
                if column in truths:
                    return frame
                raise ValueError(f"{op} にかける列がありません: {column}")
            kept = STEPS[op].apply(frame, params, spec.get("state", {}))
            lost = pd.Series(~frame.index.isin(kept.index), index=frame.index)
            # 正解の列で絞る場合, 正解の列が分からない行は残す
            if column in truths:
                lost &= frame[column].notna()
        dropped.update({int(r): op for r in frame.index[lost]})
        result = frame[~lost]

        return result

    def transform_item(self, item: Any) -> np.ndarray:
        """
        新しい画像, 文, 点群, 音声, 数値の配列に, 当てはめた中身の手順を
        かける関数

        Parameters
        ----------
        item: Any
            中身 (画像は配列, 文は文字, 点群は points を持つ辞書, 音声は
            read_audio の辞書. 画像と音声はファイルの場所も. 数値の配列は
            元の軸の並びの .npy の場所か配列か, (チャンネル, 空間...) に
            そろえた配列)

        Returns
        ----------
        array: np.ndarray
            学習のときと同じ形の配列
        """
        # 画像のファイルの場所は学習のときと同じ読み方で読み, 保存した値で
        # 手順をかけて配列にする
        if isinstance(item, (str, Path)) and self.info["kind"] == "image":
            from ml_eda.media import read_image

            item = read_image(Path(item))
        if isinstance(item, (str, Path)) and self.info["kind"] == "audio":
            from ml_eda.audio import read_audio

            item = read_audio(Path(item))
        if self.info["kind"] == "array":
            item = array_item(item, self.info["arrays"]["input"])
        result = apply_steps(item, self.recipe.get("item_steps", []))
        array = to_array(result, self.info["kind"])

        return array

    def transform_material(
        self, name: str, value: Any, source: Optional[dict] = None,
        cloud: Any = None
    ) -> np.ndarray:
        """
        新しい 1 件の足した入力データの値に, 当てはめた中身の手順をかける関数

        Parameters
        ----------
        name: str
            入力データの名前 (先頭の入力データと表の入力データは transform_item と transform)
        value: Any
            入力データの列の値 (文は中身, 画像はファイルの場所)
        source: Optional[dict] = None
            読み込みの記録 (Data.source. ファイルの場所の起点を決める)
        cloud: Any = None
            点ごとの値の入力データの, 組の点群 (手順をかける前の, points を持つ辞書) か,
            その場所

        Returns
        ----------
        array: np.ndarray
            学習のときと同じ形の配列
        """
        array = transform_material(
            self.recipe, name, value, material_root(source or {}),
            material_channels(self.info, name), cloud
        )

        return array

    def tensors(self, split: str) -> tuple:
        """
        分割の特徴量と目的の値を PyTorch のテンソルで返す関数

        Parameters
        ----------
        split: str
            train, valid, test, unlabeled のどれか

        Returns
        ----------
        tensors: tuple
            (特徴量, 目的の値) のテンソル (目的の値が無ければ特徴量だけ.
            unlabeled の分割も)
        """
        # PyTorch は使うときだけ読み込む
        import torch

        x, y = self.arrays(split)
        # ファイルから読んだ配列は書き込めないので写してから渡す (入力データが
        # 2 つ以上なら, 入力データの順のテンソルの組)
        inputs = (tuple(torch.from_numpy(np.array(part)) for part in x)
                  if isinstance(x, tuple) else torch.from_numpy(np.array(x)))
        tensors = (inputs,) if y is None else (inputs, torch.from_numpy(y))

        return tensors

    def treatment(self, split: str) -> np.ndarray:
        """
        効果の見積もりの分割の処置 (処置の群は 1, 対照の群は 0) を返す関数

        Parameters
        ----------
        split: str
            train, valid, test, unlabeled のどれか

        Returns
        ----------
        values: np.ndarray
            行ごとの int64 の 0 と 1 (arrays の行と同じ順)

        Raises
        ----------
        ValueError
            効果を見積もる (task: uplift) のデータセットでない場合
        """
        # 説明の uplift の処置の列
        effects = self.info.get("uplift")
        if self.info.get("task") != "uplift" or not effects:
            raise ValueError(
                "処置は効果を見積もる (task: uplift) のデータセットだけに"
                "あります。"
            )
        frame = self.frames[split]
        values = frame[effects["treatment"]].to_numpy(
            dtype=np.int64, copy=True
        )

        return values

    def price_info(self) -> dict:
        """
        価格の最適化の説明を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        info: dict
            説明の price

        Raises
        ----------
        ValueError
            価格の最適化 (task: price) のデータセットでない場合
        """
        # 説明の price
        info = self.info.get("price")
        if self.info.get("task") != "price" or not info:
            raise ValueError(
                "値段は価格の最適化 (task: price) のデータセットだけに"
                "あります。"
            )

        return info

    def price(self, split: str) -> np.ndarray:
        """
        分割の元の値段 (手順をかける前) を返す関数

        Parameters
        ----------
        split: str
            train, valid, test, unlabeled のどれか

        Returns
        ----------
        values: np.ndarray
            行ごとの float64 の値段 (arrays の行と同じ順)

        Raises
        ----------
        ValueError
            価格の最適化 (task: price) のデータセットでない場合
        """
        # 元の値段の列
        info = self.price_info()
        values = self.frames[split][info["raw"]].to_numpy(
            dtype=np.float64, copy=True
        )

        return values

    def cost(self, split: str) -> Optional[np.ndarray]:
        """
        分割の原価を返す関数

        Parameters
        ----------
        split: str
            train, valid, test, unlabeled のどれか

        Returns
        ----------
        values: Optional[np.ndarray]
            行ごとの float64 の原価 (arrays の行と同じ順). 原価の列が
            無ければ None

        Raises
        ----------
        ValueError
            価格の最適化 (task: price) のデータセットでない場合
        """
        # 原価の列 (無ければ None)
        info = self.price_info()
        if not info.get("cost"):
            return None
        values = self.frames[split][info["cost"]].to_numpy(
            dtype=np.float64, copy=True
        )

        return values

    def price_inputs(self, split: str, prices: Any) -> np.ndarray:
        """
        分割の入力の値段の列だけを, 候補の値段に値段の手順をかけた値に
        置き換えて返す関数

        Parameters
        ----------
        split: str
            train, valid, test, unlabeled のどれか
        prices: Any
            元の値段の候補 (1 つの数か, 行ごとの値の並び)

        Returns
        ----------
        x: np.ndarray
            (件数, 列の数) の float32 の配列 (arrays の x のコピー)

        Raises
        ----------
        ValueError
            価格の最適化のデータセットでない場合, 候補の数が行の数と
            違う場合, 候補が 0 より大きい有限の数でない場合
        """
        # 候補の値段の確認 (1 つの数は全ての行に)
        info = self.price_info()
        x, _ = self.arrays(split)
        values = np.asarray(prices, dtype=np.float64)
        if values.ndim == 0:
            values = np.full(len(x), float(values))
        if values.shape != (len(x),):
            raise ValueError(
                f"候補の値段は 1 つの数か、{split} の行の数 ({len(x)}) の並び"
                f"にしてください: {values.shape}"
            )
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("候補の値段は 0 より大きい有限の数にしてください。")

        # 当てはめた値のままの値段の手順と, 値段の列の置き換え
        name = info["price"]
        frame = pd.DataFrame({name: values})
        for spec in self.recipe["steps"]:
            state = spec.get("state", {})
            if spec["op"] not in PRICE_STEPS or name not in state.get(
                "columns", []
            ):
                continue
            params = {
                k: v for k, v in spec.items() if k not in ("op", "state")
            }
            params["columns"] = [name]
            frame = STEPS[spec["op"]].apply(
                frame, params, only_column(state, name)
            )
        x[:, self.features.index(name)] = frame[name].to_numpy(
            dtype=np.float32
        )

        return x

    def demand_info(self) -> dict:
        """
        需要の予測の説明を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        info: dict
            説明の demand

        Raises
        ----------
        ValueError
            需要の予測 (task: demand) のデータセットでない場合
        """
        # 説明の demand
        info = self.info.get("demand")
        if self.info.get("task") != "demand" or not info:
            raise ValueError(
                "期間の合計と在庫の数は需要の予測 (task: demand) のデータ"
                "セットだけにあります。"
            )

        return info

    def previous(self, split: str) -> np.ndarray:
        """
        分割の前の期間の売れた数の合計 (比べる相手) を返す関数

        Parameters
        ----------
        split: str
            train, valid, test, unlabeled のどれか

        Returns
        ----------
        values: np.ndarray
            行ごとの float64 の合計 (arrays の行と同じ順)

        Raises
        ----------
        ValueError
            需要の予測 (task: demand) のデータセットでない場合
        """
        # 前の期間の合計の列
        info = self.demand_info()
        values = self.frames[split][info["previous"]].to_numpy(
            dtype=np.float64, copy=True
        )

        return values

    def stock(self, split: str) -> Optional[np.ndarray]:
        """
        分割の発注を決める日の在庫の数を返す関数

        Parameters
        ----------
        split: str
            train, valid, test, unlabeled のどれか

        Returns
        ----------
        values: Optional[np.ndarray]
            行ごとの float64 の在庫の数 (arrays の行と同じ順). 在庫の数の
            列が無ければ None

        Raises
        ----------
        ValueError
            需要の予測 (task: demand) のデータセットでない場合
        """
        # 在庫の数の列 (無ければ None)
        info = self.demand_info()
        if not info.get("stock"):
            return None
        values = self.frames[split][info["stock"]].to_numpy(
            dtype=np.float64, copy=True
        )

        return values


def readable_version(version: Any) -> bool:
    """
    1 件が表の 1 行のデータセットとして読めるバージョンかを返す関数

    Parameters
    ----------
    version: Any
        説明の format_version

    Returns
    ----------
    readable: bool
        バージョン 1 か, 入力データを 2 つ以上持つバージョン 4 か
    """
    readable = isinstance(version, int) and (
        version <= DATASET_FORMAT_VERSION
        or version == MATERIALS_FORMAT_VERSION
    )

    return readable


def material_inputs(place: "DatasetPlace", info: dict) -> list[dict]:
    """
    入力データを 2 つ以上持つデータセットの, モデルの入力の並びを求める関数

    Parameters
    ----------
    place: DatasetPlace
        データセットの場所 (読み方)
    info: dict
        説明 (dataset.yaml)

    Returns
    ----------
    inputs: list[dict]
        入力データの順の {name, shape, dtype, material}. 1 つの入力データが 2 つの
        モデルの入力に
        なるとき (学習済みのモデルの tokenizer) は row も. 文の番号の入力は
        vocabulary か tokenizer も
    """
    recipe = yaml.safe_load(
        place.read(info.get("recipe", "recipe.yaml")).decode("utf-8")
    ) or {}
    steps = {MAIN_MATERIAL: recipe.get("item_steps") or []}
    for item in recipe.get("materials") or []:
        steps[item["name"]] = item.get("item_steps") or []
    inputs = []
    for index, material in enumerate(info["materials"]):
        # 足した入力データの配列も, 先頭の入力データと同じ読み方で形と型を求める
        name = material["name"]
        splits = info["splits"] if index == 0 else {
            split: (item.get("materials") or {}).get(name) or {}
            for split, item in info["splits"].items()
        }
        single = {"name": name, **(item_input(place, splits) or {
            "shape": [None, len(info.get("features") or [])],
            "dtype": "float32",
        })}
        single["name"] = name
        last = last_pretrained(steps[name])
        if last is None:
            found = [single]
            for step in steps[name]:
                words = (step.get("state") or {}).get("vocabulary")
                if step["op"] == "vocabulary" and words:
                    single["vocabulary"] = len(words)
        elif last["op"] == "pretrained_tokenizer":
            found = pretrained_inputs(single, pretrained_source(last))
        elif last["op"] == "pretrained_image_processor":
            found = processor_inputs(single, last)
        else:
            found = extractor_inputs(single, last)
        inputs += [{**item, "material": name} for item in found]

    # 2 つの入力データが同じモデルの入力の名前になれば, 入力データの名前を
    # 前に付けて分ける
    names = [item["name"] for item in inputs]
    for item in inputs:
        if names.count(item["name"]) > 1:
            item["name"] = f"{item['material']}_{item['name']}"

    return inputs


def load_dataset(
    path: Union[str, Path], follow_links: bool = False
) -> Union[Dataset, "GraphDataset"]:
    """
    書き出したデータセットを読み込む関数

    Parameters
    ----------
    path: Union[str, Path]
        export_dataset で書き出したディレクトリ
    follow_links: bool = False
        説明, 分割のデータ, 中身の配列, レシピのうち, リンクをたどった後に
        データセットの外を指すものも読むか (False ではエラー)

    Returns
    ----------
    dataset: Union[Dataset, GraphDataset]
        説明, 分割ごとの表, 当てはめたレシピ. グラフ (バージョン 5) は, 値を
        whole か joined で受け取る GraphDataset

    Raises
    ----------
    ValueError
        バージョン 2 と 3 (ファイルの組. load_items で読む) と, 新しいバージョン
        の場合と, レシピに知らない手順, 手順と中身の手順の知らない引数が
        ある場合, 説明に書かれた場所がデータセットの外 (絶対パスや ..,
        リンクの先) を指す場合
    FileNotFoundError
        説明と, 説明に書かれたファイルが無い場合
    """
    # 説明とバージョンの確認. 読む場所は全てデータセットの中に限る
    root = Path(path).expanduser().absolute()
    place = partial(
        within, root, directory=False, follow_links=follow_links,
        missing=FileNotFoundError
    )
    info = yaml.safe_load(place("dataset.yaml").read_text(encoding="utf-8"))
    version = info.get("format_version") if isinstance(info, dict) else None
    if version in ITEMS_FORMAT_VERSIONS:
        raise ValueError(
            f"format_version {version} のデータセットは入力と正解がファイル"
            "の組のもので、load_dataset (バージョン 1 の表) では読めません。"
            "load_items で読んでください。"
        )
    if version == GRAPHS_FORMAT_VERSION:
        from ml_eda.graphset import load_graph_dataset

        dataset = load_graph_dataset(root, info, place)
        return dataset
    if not readable_version(version):
        raise ValueError(
            f"format_version {version} のデータセットは、このライブラリ (バージョン "
            f"{GRAPHS_FORMAT_VERSION} まで) では読めません。"
        )
    if version == MATERIALS_FORMAT_VERSION and not described_well(info):
        raise ValueError(
            f"format_version {version} のデータセットの説明に入力データ (materials) の"
            "並びが無いので読めません。"
        )

    # 分割ごとの表とレシピ
    frames = {}
    for split, item in info["splits"].items():
        file = place(item["file"])
        frames[split] = (
            pd.read_parquet(file) if file.suffix == ".parquet"
            else read_split_csv(file, info)
        )
        if item.get("items"):
            place(item["items"])
        if item.get("target_items"):
            place(item["target_items"])
        for material in (item.get("materials") or {}).values():
            place(material["items"])
    recipe = yaml.safe_load(
        place(info.get("recipe", "recipe.yaml")).read_text(encoding="utf-8")
    )

    # 当てはめたレシピの手順と引数 (知らない引数を黙って無視しない. 空の
    # 引数は書き出した時の当てはめと同じ読まれ方をするので確かめない)
    if not isinstance(recipe, dict):
        raise ValueError(
            "データセットのレシピが辞書 (YAML のマップ) ではありません。"
        )
    check_recipe_steps(
        recipe.get("steps") or [], recipe.get("item_steps") or [], False,
        recipe.get("target_steps")
    )
    for material in recipe.get("materials") or []:
        check_recipe_steps([], material.get("item_steps") or [], False)
    dataset = Dataset(path=root, info=info, frames=frames, recipe=recipe)

    return dataset


def read_split_csv(file: Path, info: dict) -> pd.DataFrame:
    """
    csv で書き出した分割の表を読む関数

    型の残らない csv では, 文字のまま読んだ列 (読み込みの設定 as_written) も
    数や欠損に戻るので, その列だけを文字で読み直す

    Parameters
    ----------
    file: Path
        分割の表 (csv)
    info: dict
        dataset.yaml の中身

    Returns
    ----------
    frame: pd.DataFrame
        表
    """
    frame = pd.read_csv(file)
    options = (info.get("source") or {}).get("options") or {}

    # 前処理で数に変えた列は, 文字に戻さない
    changed = {
        item["name"] for item in info.get("features") or []
        if item["dtype"] not in ("object", "str", "string")
    }
    names = [
        name for name in written_names(
            options.get("as_written"), list(frame.columns)
        )
        if name in frame.columns and name not in changed
    ]
    if names:
        frame[names] = pd.read_csv(
            file, usecols=names, dtype=str, keep_default_na=False,
            na_values=[""]
        )[names]

    return frame


def item_input(place: "DatasetPlace", splits: dict) -> Optional[dict]:
    """
    画像, 文, 点群, 音声, 数値の配列の中身の配列から, モデルの入力の形と型を
    求める関数

    Parameters
    ----------
    place: DatasetPlace
        データセットの場所 (読み方)
    splits: dict
        説明の splits

    Returns
    ----------
    result: Optional[dict]
        {name, shape, dtype} (中身の配列の無いデータセットは None)

    Raises
    ----------
    ValueError
        配列の場所がデータセットの外を指す場合
    FileNotFoundError
        配列が無い場合
    """
    # 学習用を先に, 無ければ配列を持つ最初の分割. 型はファイルの頭だけ
    names = [name for name in splits if name == "train"] + [
        name for name in splits if name != "train"
    ]
    chosen = [name for name in names if splits[name].get("items")]
    if not chosen:
        result = None
        return result
    item = splits[chosen[0]]
    found, dtype = place.array_header(item["items"])
    shape = list(item.get("shape") or found)
    result = {
        "name": MODEL_INPUT,
        "shape": [None] + [int(size) for size in shape[1:]],
        "dtype": str(dtype),
    }

    return result


def text_vocabulary(place: "DatasetPlace", info: dict) -> Optional[int]:
    """
    文のデータセットの当てはめた語彙から, 語彙の大きさを求める関数

    Parameters
    ----------
    place: DatasetPlace
        データセットの場所 (読み方)
    info: dict
        説明 (dataset.yaml)

    Returns
    ----------
    size: Optional[int]
        語彙の大きさ (語の番号の上限 + 1. <pad> と <unk> を含む). 文でない
        か, 当てはめた vocabulary の手順が無い場合は None

    Raises
    ----------
    ValueError
        レシピの場所がデータセットの外を指す場合
    FileNotFoundError
        レシピが無い場合
    """
    # 当てはめたレシピの中身の手順の最後の vocabulary
    size: Optional[int] = None
    if info.get("kind") != "text":
        return size
    recipe = yaml.safe_load(
        place.read(info.get("recipe", "recipe.yaml")).decode("utf-8")
    ) or {}
    for step in recipe.get("item_steps") or []:
        if not isinstance(step, dict) or step.get("op") != "vocabulary":
            continue
        state = step.get("state") or {}
        if state.get("vocabulary"):
            size = len(state["vocabulary"])

    return size


def pretrained_step(place: "DatasetPlace", info: dict) -> Optional[dict]:
    """
    文, 音声, 画像のデータセットが学習済みのモデルの手順で書き出したものなら,
    その手順を返す関数

    Parameters
    ----------
    place: DatasetPlace
        データセットの場所 (読み方)
    info: dict
        説明 (dataset.yaml)

    Returns
    ----------
    step: Optional[dict]
        書き出したレシピの 1 件ごとの前処理 (item_steps) の最後の手順. 文の
        pretrained_tokenizer, 音声の pretrained_feature_extractor, 画像の
        pretrained_image_processor でなければ None

    Raises
    ----------
    ValueError
        レシピの場所がデータセットの外を指す場合
    FileNotFoundError
        レシピが無い場合
    """
    # 当てはめたレシピの 1 件ごとの前処理の最後の手順
    step: Optional[dict] = None
    last = PRETRAINED_LAST.get(info.get("kind"))
    if last is None:
        return step
    recipe = yaml.safe_load(
        place.read(info.get("recipe", "recipe.yaml")).decode("utf-8")
    ) or {}
    steps = [
        listed for listed in recipe.get("item_steps") or []
        if isinstance(listed, dict)
    ]
    if steps and steps[-1].get("op") == last:
        step = steps[-1]

    return step


def target_step(place: "DatasetPlace", info: dict) -> Optional[dict]:
    """
    正解の配列のあるデータセットなら, 書き出したレシピの正解の手順を
    返す関数

    Parameters
    ----------
    place: DatasetPlace
        データセットの場所 (読み方)
    info: dict
        説明 (dataset.yaml)

    Returns
    ----------
    step: Optional[dict]
        正解の手順の最後の手順 (pretrained_tokenizer, segment_frames,
        align_audio, align_array のどれか. 正解の配列が無いか, 手順が
        無ければ None)

    Raises
    ----------
    ValueError
        レシピの場所がデータセットの外を指す場合
    FileNotFoundError
        レシピが無い場合
    """
    # 正解の配列のある分割が無ければレシピを読まない
    step: Optional[dict] = None
    splits = info.get("splits") or {}
    if not any(
        isinstance(item, dict) and item.get("target_items")
        for item in splits.values()
    ):
        return step
    recipe = yaml.safe_load(
        place.read(info.get("recipe", "recipe.yaml")).decode("utf-8")
    ) or {}
    steps = [
        listed for listed in recipe.get("target_steps") or []
        if isinstance(listed, dict)
    ]
    if steps and steps[-1].get("op") in TARGET_STEPS:
        step = steps[-1]

    return step


def target_sequence(step: dict) -> dict:
    """
    当てはめた正解の文の手順から, 正解の番号の並びの形を返す関数

    Parameters
    ----------
    step: dict
        当てはめた正解の文の手順 (state を持つ)

    Returns
    ----------
    sequence: dict
        length (並びの長さ), prefix (全ての件の先頭の番号), language と
        task (先頭に付けた言語と課題. 付けなければ None). 当てはめて
        いない値は手順の引数か None
    """
    # 当てはめた値を先に (学習のスクリプトが生成の始まりに使う先頭の番号)
    state = step.get("state") or {}
    length = state.get("length", step.get("length"))
    prefix = state.get("prefix")
    sequence = {
        "length": None if length is None else int(length),
        "prefix": None if prefix is None else [int(n) for n in prefix],
        "language": state.get("language", step.get("language")),
        "task": state.get("task", step.get("task")),
    }

    return sequence


def target_segments(step: dict) -> dict:
    """
    当てはめた区間の正解の手順から, 正解の刻みの形を返す関数

    Parameters
    ----------
    step: dict
        当てはめた区間の正解の手順 (state を持つ)

    Returns
    ----------
    segments: dict
        step (刻みの秒), seconds (そろえた秒数), frames (1 件の刻みの数.
        書き出した正解の配列の 2 番目の軸の長さ). 当てはめていない値は
        None
    """
    # 刻みの数は書き出しと同じ数え方で, 分割のデータを読まずに求める
    state = step.get("state") or {}
    interval, seconds = state.get("step"), state.get("seconds")
    segments = {
        "step": None if interval is None else float(interval),
        "seconds": None if seconds is None else float(seconds),
        "frames": None if interval is None or seconds is None
        else frame_count(float(seconds), float(interval)),
    }

    return segments


def pretrained_source(step: dict) -> dict:
    """
    学習済みのモデルの手順から, 当てはめたモデルの名前と revision を返す関数

    Parameters
    ----------
    step: dict
        当てはめた手順 (state を持つ)

    Returns
    ----------
    source: dict
        model と revision (当てはめていなければ手順の引数)
    """
    # 当てはめた値を先に
    state = step.get("state") or {}
    source = {
        "model": state.get("model", step.get("model")),
        "revision": state.get("revision", step.get("revision")),
    }

    return source


def pretrained_inputs(single: dict, tokenizer: dict) -> list[dict]:
    """
    学習済みのモデルの tokenizer で書き出した配列 (1 つの入力) を, input_ids と
    attention_mask の 2 つの入力に分ける関数

    Parameters
    ----------
    single: dict
        書き出した配列の入力 (形は (バッチ, 2, トークン列の長さ))
    tokenizer: dict
        当てはめたモデルの名前と revision

    Returns
    ----------
    inputs: list[dict]
        {name, shape, dtype, row} の 2 つ. row は中身の配列の 2 番目の軸の
        どの行か. input_ids は使った tokenizer も持つ
    """
    # 0 行目が番号, 1 行目が attention_mask (書き出しの決まり)
    length = single["shape"][-1]
    inputs = [
        {"name": "input_ids", "shape": [None, length],
         "dtype": single["dtype"], "row": 0, "tokenizer": dict(tokenizer)},
        {"name": "attention_mask", "shape": [None, length],
         "dtype": single["dtype"], "row": 1},
    ]

    return inputs


def extractor_inputs(single: dict, step: dict) -> list[dict]:
    """
    学習済みのモデルの feature extractor で書き出した配列 (1 つの入力) を,
    モデルの入力の並びにする関数

    Parameters
    ----------
    single: dict
        書き出した配列の入力
    step: dict
        当てはめた pretrained_feature_extractor の手順

    Returns
    ----------
    inputs: list[dict]
        {name, shape, dtype} の並び. 最初の入力は使った feature extractor の
        {model, revision} を feature_extractor に持つ. 注意のマスクを書いた
        場合は input_values と attention_mask の 2 つで, 中身の配列の 2 番目の
        軸のどの行かを row に持つ
    """
    # マスクを書いた波形は 0 行目が input_values, 1 行目が attention_mask
    # (書き出しの決まり). 他は配列のままの 1 つ
    state = step.get("state") or {}
    source = pretrained_source(step)
    if state.get("attention_mask"):
        length = single["shape"][-1]
        inputs = [
            {"name": "input_values", "shape": [None, length],
             "dtype": single["dtype"], "row": 0,
             "feature_extractor": source},
            {"name": "attention_mask", "shape": [None, length],
             "dtype": single["dtype"], "row": 1},
        ]
        return inputs
    inputs = [{
        **single, "name": str(state.get("input", single["name"])),
        "feature_extractor": source,
    }]

    return inputs


def processor_inputs(single: dict, step: dict) -> list[dict]:
    """
    学習済みのモデルの画像の前処理器で書き出した配列を, モデルの入力の並びに
    する関数

    Parameters
    ----------
    single: dict
        書き出した配列の入力
    step: dict
        当てはめた pretrained_image_processor の手順

    Returns
    ----------
    inputs: list[dict]
        {name, shape, dtype} の入力 1 つ. 名前は前処理器の入力の名前
        (pixel_values) で, 使った前処理器の {model, revision} を
        image_processor に持つ
    """
    # 配列のままの 1 つ. 鍵の名前で画像と分かるよう, 音声の
    # feature_extractor とは分ける
    state = step.get("state") or {}
    inputs = [{
        **single, "name": str(state.get("input", single["name"])),
        "image_processor": pretrained_source(step),
    }]

    return inputs


def model_outputs(
    task: Optional[str], classes: list, width: int, targets: int = 1
) -> Optional[int]:
    """
    モデルが 1 件に出す値の数を, タスクから求める関数

    Parameters
    ----------
    task: Optional[str]
        タスク (決めていなければ None)
    classes: list
        分類のクラス
    width: int
        学習に使う列の数
    targets: int = 1
        正解の列の数

    Returns
    ----------
    outputs: Optional[int]
        分類はクラスの数, 回帰と時系列の予測は正解の列の数, 異常の検知は学習に使う
        列の数 (自己符号化器が入力を作り直す), 効果を見積もるは 1 (処置
        したときとしないときの予測のそれぞれ), 価格の最適化は 1 (売れた
        数の予測), 需要の予測は 1 (分位点の水準 1 つあたり). 分からなければ
        None
    """
    # 回帰と時系列の予測は正解の列ごとに 1 つ
    outputs = None
    if task == "classification" and classes:
        outputs = len(classes)
    elif task in ("regression", "forecasting"):
        outputs = targets
    elif task == "anomaly":
        outputs = width
    elif task in ("uplift", "price", "demand"):
        outputs = 1

    return outputs


def mask_class_names(entry: dict) -> list[str]:
    """
    領域の項目の値の名前を, 値の小さい順に返す関数

    Parameters
    ----------
    entry: dict
        説明の領域の項目 (values と classes)

    Returns
    ----------
    names: list[str]
        クラスの名前 (classes が無ければ値の文字. 名前の無い値 0 は
        background)
    """
    # 名前の付いた値 (無ければ値の一覧の全て). ML-Quest の骨組みの数え方
    values = [int(value) for value in entry.get("values") or []]
    listed = entry.get("classes") or [
        {"value": value, "name": str(value)} for value in values
    ]
    named = {int(item["value"]): str(item["name"]) for item in listed}

    # 名前の無い値 0 は背景のクラス (骨組みが背景も 1 つのクラスで学ぶため)
    if 0 in values and 0 not in named:
        named[0] = "background"
    names = [named[value] for value in sorted(named)]

    return names


def image_input(name: str, entry: dict) -> dict:
    """
    画像の項目から, モデルの入力 (バッチ, チャンネル, 高さ, 幅) を作る関数

    Parameters
    ----------
    name: str
        項目の名前
    entry: dict
        説明の画像の項目 (shape は手順の後の (高さ, 幅, チャンネル))

    Returns
    ----------
    single: dict
        {name, shape, dtype} (そろわない大きさは None)
    """
    # 説明の形 (書き出しが手順の後の大きさを書く). 無ければ手順の resize,
    # grayscale, rgb から
    shape = list(entry.get("shape") or [None, None, None])[:3]
    shape += [None] * (3 - len(shape))
    # 手順は名前だけの文字も {op: 名前} と同じ
    for listed in entry.get("steps") or []:
        step = {"op": listed} if isinstance(listed, str) else dict(listed)
        if step.get("op") == "resize":
            shape[0] = shape[0] or step.get("height")
            shape[1] = shape[1] or step.get("width")
        elif step.get("op") in ("grayscale", "rgb"):
            shape[2] = shape[2] or (1 if step["op"] == "grayscale" else 3)
    sizes = [None if size is None else int(size) for size in shape]
    single = {
        "name": name,
        "shape": [None, sizes[2], sizes[0], sizes[1]],
        "dtype": "float32",
    }

    return single


def cloud_count(entry: dict, default: int) -> int:
    """
    点群の項目の点の数を返す関数

    Parameters
    ----------
    entry: dict
        説明の点群の項目 (shape は (点の数, 3))
    default: int
        点の数がそろわない場合の数

    Returns
    ----------
    count: int
        そろった点の数 (sample_points の後など). そろわなければ default
    """
    # 形の最初の次元 (そろわなければ null)
    shape = entry.get("shape") or [None]
    count = int(shape[0]) if shape[0] is not None else default

    return count


def items_model_inputs(info: dict) -> dict:
    """
    バージョン 2 と 3 (ファイルの組) の説明から, モデルの入力と出す値の数を
    求める関数

    Parameters
    ----------
    info: dict
        dataset.yaml の中身

    Returns
    ----------
    result: dict
        inputs, task (None), target (正解の項目の名前), classes (領域の
        クラスの名前), target_kind, target_tokenizer (None), target_sequence
        (None), target_segments (None), outputs, target_shape (None),
        input_scale (None) の辞書

    Raises
    ----------
    ValueError
        入力と正解の種類の組を知らない場合
    """
    # 入力と正解の項目 (説明の順の最初のもの)
    entries = info.get("entries") or {}
    inputs = [key for key, value in entries.items()
              if value.get("role") == "input"]
    targets = [key for key, value in entries.items()
               if value.get("role") == "target"]
    kinds = (
        entries[inputs[0]].get("kind") if inputs else None,
        entries[targets[0]].get("kind") if targets else None,
    )

    # 画像と領域: (バッチ, チャンネル, 高さ, 幅) と, 背景を含むクラスの数
    if kinds == ("image", "mask"):
        names = mask_class_names(entries[targets[0]])
        result = {
            "inputs": [image_input(inputs[0], entries[inputs[0]])],
            "task": None, "target": targets[0], "classes": names,
            "target_kind": "mask", "target_tokenizer": None,
            "target_sequence": None, "target_segments": None,
            "outputs": len(names) or None, "target_shape": None,
            "input_scale": None,
        }
        return result

    # 撮影か点群と点群: (バッチ, 入力の点の数, 3) と, 出す点の数 (撮影は
    # 学習のコードが深度から点に戻して選ぶので既定の数)
    if kinds[0] in ("capture", "point_cloud") and kinds[1] == "point_cloud":
        points = ITEM_INPUT_POINTS if kinds[0] == "capture" else cloud_count(
            entries[inputs[0]], ITEM_INPUT_POINTS
        )
        result = {
            "inputs": [{"name": inputs[0], "shape": [None, points, 3],
                        "dtype": "float32"}],
            "task": None, "target": targets[0], "classes": None,
            "target_kind": "point_cloud", "target_tokenizer": None,
            "target_sequence": None, "target_segments": None,
            "outputs": cloud_count(entries[targets[0]], ITEM_TARGET_POINTS),
            "target_shape": None, "input_scale": None,
        }
        return result

    raise ValueError(
        f"入力 {kinds[0]} と正解 {kinds[1]} の組のデータセットのモデルの"
        "入力はまだ返せません。項目の形は dataset.yaml の entries を"
        "見てください。"
    )


@dataclass(frozen=True)
class DatasetPlace:
    # 書き出したデータセットのディレクトリ
    root: Path
    # リンクをたどった後にデータセットの外を指す場所も読むか
    follow_links: bool = False
    # 親のディレクトリの記述子 (渡すと, root の最後の部分を親の中の名前
    # とし, 親に対する相対でリンクをたどらずに読む)
    parent: Optional[int] = None

    def read(self, name: Any) -> bytes:
        """
        データセットの中のファイルを読む関数

        Parameters
        ----------
        name: Any
            書かれた場所 (データセットからの相対)

        Returns
        ----------
        data: bytes
            ファイルの中身
        """
        # 開いた親に対するか, パスでの読み込み (どちらも中に限る)
        if self.parent is not None:
            with open_under(
                self.parent, entry_name(self.root), name
            ) as file:
                data = file.read()
            return data
        data = within(
            self.root, name, False, self.follow_links, FileNotFoundError
        ).read_bytes()

        return data

    def array_header(self, name: Any) -> tuple[tuple, np.dtype]:
        """
        中身の配列のファイルの頭から, 形と型を読む関数

        Parameters
        ----------
        name: Any
            書かれた場所 (データセットからの相対)

        Returns
        ----------
        header: tuple[tuple, np.dtype]
            配列の形と型
        """
        # パスでは配列の写像, 開いた親ではファイルの頭だけの読み込み
        if self.parent is None:
            array = np.load(
                within(
                    self.root, name, False, self.follow_links,
                    FileNotFoundError
                ),
                allow_pickle=False, mmap_mode="r"
            )
            header = (tuple(array.shape), array.dtype)
            return header
        with open_under(self.parent, entry_name(self.root), name) as file:
            version = np.lib.format.read_magic(file)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(file)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(file)
            else:
                raise ValueError(
                    f"{name} の .npy のバージョン {version} は先頭だけでは読めません。"
                )

        # 物体型の配列の断り (パスで読む場合 (allow_pickle=False) と同じ)
        if dtype.hasobject:
            raise ValueError(
                f"{name} は Python のオブジェクトを含む配列なので読みません "
                "(pickle を使うため)。"
            )
        header = (tuple(shape), dtype)

        return header


def audio_channels(info: dict) -> Optional[int]:
    """
    正解の音声を入力にそろえたデータセットの, 1 件の正解のチャンネルの数を
    返す関数

    Parameters
    ----------
    info: dict
        データセットの説明 (dataset.yaml)

    Returns
    ----------
    channels: Optional[int]
        分割の正解の配列の形 (件数, チャンネル, サンプル数) のチャンネルの数
        (正解の配列の形が無ければ None)
    """
    # どの分割も同じ形なので, 形を書いた最初の分割から読む
    channels = None
    for split in (info.get("splits") or {}).values():
        shape = split.get("target_shape") if isinstance(split, dict) else None
        if isinstance(shape, list) and len(shape) == 3:
            channels = int(shape[1])
            break

    return channels


def input_scale(place: "DatasetPlace", info: dict) -> Optional[dict]:
    """
    書き出したレシピから, 入力の配列を標準化した値を返す関数

    Parameters
    ----------
    place: DatasetPlace
        データセットの場所 (読み方)
    info: dict
        説明 (dataset.yaml)

    Returns
    ----------
    scale: Optional[dict]
        チャンネルごとの center (引いた値) と scale (割った値) (標準化して
        いなければ None)

    Raises
    ----------
    ValueError
        レシピの場所がデータセットの外を指す場合
    FileNotFoundError
        レシピが無い場合
    """
    # 1 件ごとの前処理に置けるのは 1 つだけ
    recipe = yaml.safe_load(
        place.read(info.get("recipe", "recipe.yaml")).decode("utf-8")
    ) or {}
    scale = None
    for step in recipe.get("item_steps") or []:
        if step.get("op") == "standardize_array":
            scale = {
                key: [float(value) for value in step["state"][key]]
                for key in ("center", "scale")
            }

    return scale


def model_inputs(
    path: Union[str, Path], follow_links: bool = False,
    parent: Optional[int] = None
) -> dict:
    """
    書き出したデータセットから, モデルの入力と出す値の数を求める関数

    Parameters
    ----------
    path: Union[str, Path]
        export_dataset か export_image_masks などで書き出したディレクトリ
    follow_links: bool = False
        説明, 中身の配列, レシピのうち, リンクをたどった後にデータセットの
        外を指すものも読むか (False ではエラー. load_dataset と同じ)
    parent: Optional[int] = None
        書き出した場所の親のディレクトリの記述子 (渡すと path の最後の
        部分を親の中の名前とし, 親に対する相対でリンクをたどらずに読む.
        path の途中は使わない. follow_links とは一緒に渡せない)

    Returns
    ----------
    result: dict
        inputs ({name, shape, dtype} の並び. 文の語の番号の入力は語彙の
        大きさ vocabulary も. 学習済みのモデルの tokenizer の文は input_ids と
        attention_mask の 2 つで, 中身の配列の行 row と, input_ids は
        tokenizer も. 学習済みのモデルの特徴の抽出の音声は feature extractor の
        入力の名前で, 最初の入力は feature_extractor も. マスクを書いた音声は
        input_values と attention_mask の 2 つで row も. 学習済みのモデルの画像
        の前処理の画像は pixel_values で, image_processor も), task, target,
        classes (区間の正解の手順で書き出したものは区間のクラス),
        target_kind (正解の文の手順で書き出したものは text, 区間の正解の
        手順で書き出したものは segments, 正解の音声を入力にそろえる手順で
        書き出したものは audio, 正解の配列をそろえる手順で書き出したものは
        array), target_tokenizer (正解の文を番号にした
        tokenizer の model と revision. 無ければ None), target_sequence
        (正解の番号の並びの length, prefix, language, task. 無ければ
        None), target_segments (区間の正解の刻みの step, seconds, frames.
        無ければ None), outputs (1 件に出す値の数. 分類はクラスの数,
        回帰と時系列の予測は正解の列の数, 異常の検知は学習に使う列の数,
        効果の見積もりと価格の最適化は 1, 需要の予測は分位点の水準 1 つ
        あたり 1, task が none なら None (正解の手順で書き出したものを
        除く). 正解の文の手順で
        書き出したものは語彙の数, 区間の正解の手順で書き出したものは
        クラスの数, 正解の音声か正解の配列をそろえる手順で書き出したものは
        チャンネルの数), target_shape (正解の配列の 1 件の形 [チャンネル,
        空間...]. 数値の配列の他は None), target_dtype (正解の配列が複素数の
        ときだけあり, complex64), input_scale (入力の配列を標準化した
        チャンネルごとの center (引いた値) と scale (割った値). 標準化して
        いなければ None) の JSON にできる辞書. ファイルの組 (バージョン
        2 と 3) で入力が画像, 正解が領域なら, inputs の形は
        [None, チャンネル, 高さ, 幅] で, outputs は背景を含む領域の
        クラスの数. 入力が撮影か点群, 正解が点群なら, inputs の形は
        [None, 入力の点の数, 3] で, outputs は出す点の数

    Raises
    ----------
    ValueError
        知らないバージョンのデータセットと, バージョン 2 と 3 (ファイルの組) で入力と
        正解の種類の組を知らない場合, 読む場所がデータセットの外 (絶対
        パスや .., リンクの先) を指す場合
    FileNotFoundError
        dataset.yaml が無い場合と, 中身の配列か, 文, 音声, 画像, 数値の
        配列のデータセットで書き出したレシピが無い場合
    """
    # 説明とバージョンの確認 (分割のデータは読まない. ファイルの組は説明だけ).
    # 読む場所はデータセットの中に限る
    if parent is not None and follow_links:
        raise ValueError(
            "開いた親 (parent) を渡す場合は、リンクをたどれません "
            "(follow_links=True は渡せません)。"
        )
    root = Path(path).expanduser().absolute()
    place = DatasetPlace(root, follow_links, parent)
    info = yaml.safe_load(place.read("dataset.yaml").decode("utf-8"))
    version = info.get("format_version") if isinstance(info, dict) else None
    if version in ITEMS_FORMAT_VERSIONS:
        result = items_model_inputs(info)
        return result
    if version == GRAPHS_FORMAT_VERSION:
        raise ValueError(
            "グラフのデータセットでは、モデルに何を入れるかを学習の式で決める"
            "ので、入力の形をデータだけからは決められません。"
        )
    if not readable_version(version):
        raise ValueError(
            f"format_version {version} のデータセットは、このライブラリ (バージョン "
            f"{GRAPHS_FORMAT_VERSION} まで) では読めません。"
        )

    # 入力 (画像などは中身の配列, 表は学習に使う列を並べた 1 つ)
    single = item_input(place, info.get("splits") or {})
    inputs = None
    if single is not None:
        # 学習済みのモデルの tokenizer の文は input_ids と attention_mask の 2 つ.
        # 学習済みのモデルの特徴の抽出の音声は feature extractor の入力の名前.
        # 学習済みのモデルの画像の前処理の画像は pixel_values.
        # 自前の語彙の文は, 埋め込みに要る語彙の大きさも (書き出したレシピ
        # から)
        step = pretrained_step(place, info)
        if step is not None and step["op"] == "pretrained_tokenizer":
            inputs = pretrained_inputs(single, pretrained_source(step))
        elif step is not None and step["op"] == "pretrained_image_processor":
            inputs = processor_inputs(single, step)
        elif step is not None:
            inputs = extractor_inputs(single, step)
        vocabulary = text_vocabulary(place, info)
        if vocabulary is not None:
            single["vocabulary"] = vocabulary
    if single is None:
        single = {
            "name": MODEL_INPUT,
            "shape": [None, len(info.get("features") or [])],
            "dtype": "float32",
        }

    # タスクと出す値の数 (none は決めていないこと)
    task = info.get("task")
    task = None if task in (None, "none") else str(task)
    classes = list(info.get("classes") or [])
    if info.get("materials"):
        inputs = material_inputs(place, info)
    result = {
        "inputs": inputs or [single],
        "task": task,
        "target": info.get("target"),
        "classes": classes if task == "classification" else None,
        "target_kind": None,
        "target_tokenizer": None,
        "target_sequence": None,
        "target_segments": None,
        "outputs": model_outputs(
            task, classes, len(info.get("features") or []),
            len(info.get("targets") or []) or 1
        ),
        "target_shape": None,
        "input_scale": None,
    }

    # 区間の正解の手順で刻みのクラスにした正解は, 区間の正解, クラス,
    # 刻みの秒と刻みの数
    step = target_step(place, info)
    if step is not None and step.get("op") == SEGMENT_STEP:
        segment_classes = [
            str(name) for name in (step.get("state") or {}).get("classes")
            or []
        ]
        result.update(
            target_kind="segments", classes=segment_classes,
            target_segments=target_segments(step),
            outputs=len(segment_classes) or None
        )
        return result

    # 正解の音声を入力にそろえた正解は, 音声の正解とチャンネルの数 (1 件の
    # 正解 (チャンネル, サンプル数) の最初の軸の長さ)
    if step is not None and step.get("op") == ALIGN_STEP:
        result.update(
            target_kind="audio", outputs=audio_channels(info)
        )
        return result

    # 数値の配列は, 入力の標準化の値 (推論の Notebook が入力を標準化する
    # ため) と, 正解の配列の形と, そのチャンネルの数
    if info.get("kind") == "array":
        side = (info.get("arrays") or {}).get("target")
        result["input_scale"] = input_scale(place, info)
        if side is not None and step is not None:
            shape = [int(size) for size in side["shape"]]
            result.update(
                target_kind="array", outputs=shape[0], target_shape=shape,
                **({"target_dtype": side["dtype"]} if is_complex(side)
                   else {})
            )
        return result

    # 正解の文の手順で番号にした正解は, 文の正解と tokenizer と語彙の数
    if step is not None:
        state = step.get("state") or {}
        vocabulary = state.get("vocabulary")
        result.update(
            target_kind="text", target_tokenizer=pretrained_source(step),
            target_sequence=target_sequence(step),
            outputs=None if vocabulary is None else int(vocabulary)
        )

    return result
