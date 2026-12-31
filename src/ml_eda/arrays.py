"""
数値の配列の読み込みと分析. 1 件が決まった形の数値の配列のデータ (計算の
結果や, 温度や流れの場の観測など) を, 入力と正解の組として読む. 正解は,
入力と組の配列か, 1 件に 1 つの値 (クラスか数) の列

画面 (ML-Fathom) が使う入り口は次の通り.

- 読み込み: load_data(場所, "array_file" か "array_folder"). 設定は input,
  target (入力と正解に使う配列の名前), input_axis, target_axis (チャンネルの
  軸. none, first, last のどれか). 省いた設定は推定する. フォルダで folders に
  pair を選ぶと, 名前の 1 か所だけが違う配列 (力, 形, 温度など) を 1 件にまと
  める. 入力と正解のほかの配列は, 組の配列 (paired_arrays) になる
- 選べる配列と推定の結果: profile(data)["items"]. candidates が設定 input と
  target の選択肢, input と target が読んだ配列の説明 (name, shape,
  channel_axis, channels と, チャンネルごとの stats), groups がグループの
  分割に使える列, value_columns が 1 件に 1 つの値の正解に選べる列,
  recommended が既定の前処理 (レシピにそのまま足せる)
- 1 件の中身: 入力は data.load_item(i), 正解は
  data.file_loader(data.frame["target"].iloc[i]). どちらも (チャンネル,
  空間...) で, 値は元の単位. 型は float32 (元のファイルが float32 で表せない
  桁を持つ型なら float64). 空間の軸の数は len(shape) - 1
- 複素数の配列: 入力と正解の説明に dtype: complex64 が付き, 1 件の中身は
  complex64 か complex128. stats の mean, std, min, max と, 件ごとの列は
  大きさ (絶対値) の値で, stats に位相の phase_mean と phase_alignment
  が加わる. 実数しか描けない画面では, polar_channels で大きさと位相の
  チャンネルに分ける
- 前処理の前と後: preview_items. after は標準化した入力
- 書き出し: 正解が配列なら, 目的変数を列 target, タスクを regression にし,
  正解の手順に align_array を置く. 正解が 1 件に 1 つの値なら, 目的変数を
  その列, タスクを classification か regression にし, 正解の手順は置かない.
  正解を使わない (圧縮, 生成, 式から学ぶ課題など) なら, タスクを none にし,
  目的変数と正解の手順は置かない. 入力の配列だけを書く
"""
import math
import os
import re
import zipfile
import zlib
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import pandas as pd

from ml_eda.arrayprep import (
    COMPLEX_DTYPE, FLOAT32_LIMIT, channel_stats, channels_first,
    dtype_reason, fit_length, is_complex, magnitude, open_array, polar_stats,
    raw_shape, read_array, to_float
)
from ml_eda.arraytarget import ARRAY_STEP, TARGET_COLUMN
from ml_eda.audio import AUDIO_EXTENSIONS, pointed_keys
from ml_eda.data import Data
from ml_eda.demonstrations import (
    FRAME_COLUMN, TEST_RATIO, VALID_RATIO, draft_ratios
)
from ml_eda.filepairs import is_behind
from ml_eda.loaders import (
    FOLLOW_LINKS_HELP, Loader, check_inside, error_reason, option_flag,
    register_loader
)
from ml_eda.media import (
    EXAMPLES, IMAGE_EXTENSIONS, IMAGE_LEVELS, LABEL_COLUMNS, MAX_FILES,
    METADATA_FILE, METADATA_KINDS, METADATA_TABLE, SPLIT_NAMES,
    attach_metadata, attach_splits, count_files, entry_is_dir, labels_of,
    link_base, metadata_findings, metadata_key, read_metadata, scan_dir,
    split_advice
)
from ml_eda.names import (
    LOADER_NAMES, OPTION_NAMES, SPLIT_METHOD_NAMES, quoted_step
)
from ml_eda.npzfiles import (
    LEAST_ITEMS, NPZ_SUFFIX, array_header, array_paths, item_place,
    load_array, npz_groups, npz_headers, packed_array, packs_problem
)
from ml_eda.packed import EXTRA_OPTION, attach_packed, extra_advice
from ml_eda.runcounts import attach_runs, runs_findings
from ml_eda.runs import group_columns

# 1 件 1 ファイルの配列の拡張子
ARRAY_EXTENSIONS = (".npy",)

# フォルダの置き方の, 入力と正解のフォルダの名前
INPUT_FOLDER = "inputs"
TARGET_FOLDER = "targets"

# 組にするフォルダとみなす, ほかの名前 (小文字にして比べる. 先にあるものを
# 使う). low と high, first と second などは, クラスの名前のこともあるので
# 入れない
INPUT_FOLDERS = (INPUT_FOLDER, "input", "x", "source", "src", "before",
                 "images", "image", "noisy", "lr", "入力")
TARGET_FOLDERS = (TARGET_FOLDER, "target", "y", "outputs", "output", "after",
                  "gt", "ground_truth", "truth", "labels", "label", "masks",
                  "mask", "clean", "hr", "正解", "出力")

# 組かもしれないフォルダの数の上限 (これより多ければ, 計算やクラスごとの
# フォルダとみる)
PAIR_LIMIT = 3

# フォルダの名前を入れる列
FOLDER_COLUMN = "label"

# 1 つのファイルを時刻ごとに分ける設定と, 分けたときにファイル (1 回の計算) の
# 名前を入れる列
FRAMES_OPTION = "split_frames"
FILE_COLUMN = "file"

# 入力のフォルダが無いときの入力の名前 (チャンネルの名前にも使う)
INPUT_LABEL = "input"

# 設定 input_axis と target_axis の値から, チャンネルの軸
CHANNEL_AXES = {"none": None, "first": 0, "last": -1}

# チャンネルの軸とみなす長さの上限と, 他の軸がその何倍以上かの下限
# (3x32x32 の 3 はチャンネル, 32x32 と 16x16x16 はどの軸も空間とみなす)
CHANNEL_LIMIT = 8
CHANNEL_RATIO = 2

# 扱う空間の軸の数の上限
SPACE_LIMIT = 3

# 入力と正解の配列とみなす名前 (小文字にして比べる. 先にあるものを使う)
INPUT_NAMES = ("x", "input", "inputs", "x_train", "before")
TARGET_NAMES = ("y", "target", "targets", "output", "outputs", "y_train",
                "after")

# 検証用とテスト用に分けた配列の名前の言葉 (x_test, val_y など)
HELD_WORDS = ("val", "valid", "validation", "dev", "eval", "test")

# 全ての件を 1 つずつのファイルにまとめた置き方かもしれない, .npy の数の
# 上限 (入力と正解, 学習用とテスト用で 4 つ)
STACKED_FILES = 4

# 1 件に 1 つの値 (クラスか数) の正解とみなす配列の名前
SINGLE_NAMES = (*TARGET_NAMES, *LABEL_COLUMNS)

# .npz の 1 つの配列だけを表として読んだときに, 使っていない配列を並べる数
UNREAD_LIMIT = 6

# 1 件に 1 つの値の列を正解にできるタスク
VALUE_TASKS = ("classification", "regression")

# 学習に要るメモリの見込み (float32 での大きさの倍数) と, 使ってよい
# 搭載メモリの割合
MEMORY_FACTOR = 3
MEMORY_SHARE = 0.5

# チャンネルごとの統計を求めるときに読む件の数の上限
STATS_ITEMS = 200

# 位相のそろい方 (phase_alignment) がこれ以上なら, 全ての位置で同じ位相と
# みなす (丸めの分だけ 1 より小さくなるため)
SAME_PHASE = 1 - 1e-9

# .npz の 1 次元の配列のうち, 件ごとの列にする numpy の型の種類 (真偽値,
# 整数, 小数, 文字, 日時)
COLUMN_KINDS = "biufUSM"

# 表の CSV を読むときに pandas が欠損とみなす書き方 (read_csv の na_values の
# 既定). 文字で読んだ列を, 同じ決まりで数にするため
MISSING_TEXTS = (
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
    "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a",
    "nan", "null"
)

# 文字の列をバイト列で持つ配列の文字コード (前から順に試す)
TEXT_CODES = ("utf-8", "cp932")

# 選べる正解の配列があるときの直し方
CHOOSE_TARGET = (
    f"読み込みの設定の「{OPTION_NAMES['target']}」で、正解の配列を選んで"
    "ください。"
)

# 座標を正解に選ばずに書き出したことを, 記録の設定に残すときの値 (同じ名前の配列は無
# いので, 読むときは, 正解の配列が無いデータになる)
NO_TARGET = "(正解なし)"

# 配列を予測する課題の説明 (正解の配列が無いとき)
ARRAY_TASKS = (
    "数値の配列を予測する課題には、入力の配列ごとに正解の配列が要ります。"
)

# 正解を使わない課題での書き出し方 (正解の配列が無いとき)
INPUT_ONLY = (
    "正解を使わない課題 (圧縮、生成、式から学ぶ課題など) なら、タスクを"
    "「決めない」にすると、このまま入力だけを書き出せます。"
)

# 全ての件をまとめた .npy を, 配列ごとに置いたフォルダの読み方の選び方
USE_STACKED = (
    f"読み込みの設定「{OPTION_NAMES['folders']}」を「まとめた配列」にしてくだ"
    "さい。"
)

# 入力と正解のフォルダの分け方
SPLIT_FOLDERS = (
    f"入力を {INPUT_FOLDER}、正解を {TARGET_FOLDER} のフォルダに、同じ"
    "ファイル名で分けて置いて"
)


def file_headers(path: Path) -> dict[str, tuple[tuple, np.dtype]]:
    """
    .npz か .npy の中の配列の形と型を, 中身を読まずに並べる関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    headers: dict[str, tuple[tuple, np.dtype]]
        配列の名前から形と型 (ファイルの中の順. .npy はファイルの名前から
        拡張子を除いたもの 1 つ)
    """
    headers = {path.stem: array_header(path)} if (
        path.suffix.lower() == ".npy"
    ) else npz_headers(path)

    return headers


def array_names(headers: dict) -> list[str]:
    """
    入力か正解に選べる配列の名前を返す関数

    Parameters
    ----------
    headers: dict
        file_headers の結果

    Returns
    ----------
    names: list[str]
        2 次元以上 (先頭の軸が件) で, 1 件が 2 つ以上の値を持つ数値の配列と,
        1 件に 1 つの複素数の配列
    """
    # 1 件に 1 つの値の配列は, 件ごとの列 (グループなど) として読む
    names = [
        name for name, (shape, dtype) in headers.items()
        if shape and not is_column(shape, dtype)
        and dtype_reason(dtype) is None
    ]

    return names


def coordinate_names(shapes: dict[str, tuple]) -> set[str]:
    """
    先頭の軸に件ではなく場所を並べた, 座標の配列 (x と y など) の名前を返す関数

    計算の結果と一緒に置いた座標を, 名前だけで入力や正解とみなさないため

    Parameters
    ----------
    shapes: dict[str, tuple]
        一緒に置いた配列の, 名前から形

    Returns
    ----------
    names: set[str]
        ほかの配列の 1 件の後ろの軸と同じ形か, 1 次元でその軸のどれかと同じ長さの配
        列. 先頭の軸の長さが同じで, もっと軸の多い配列があれば, 件を並べたものとみ
        て入れない
    """
    names = set()
    for name, shape in shapes.items():
        larger = [other for other in shapes.values()
                  if len(other) > len(shape) > 0]
        if any(other[0] == shape[0] for other in larger):
            continue
        if any(other[-len(shape):] == shape or (
            len(shape) == 1 and shape[0] in other[1:]
        ) for other in larger):
            names.add(name)

    return names


def is_single(shape: tuple) -> bool:
    """
    1 件に 1 つの値だけを持つ配列の形かを返す関数

    Parameters
    ----------
    shape: tuple
        先頭の軸が件の配列の形

    Returns
    ----------
    single: bool
        (件,) か (件, 1) などの形なら True
    """
    # 件の軸の無い形 (1 つの数) は配列でも列でもない
    single = len(shape) >= 1 and all(size == 1 for size in shape[1:])

    return single


def is_column(shape: tuple, dtype: np.dtype) -> bool:
    """
    1 件に 1 つの値だけを持ち, 表の列にする配列かを返す関数

    Parameters
    ----------
    shape: tuple
        先頭の軸が件の配列の形
    dtype: np.dtype
        配列の型

    Returns
    ----------
    column: bool
        1 件に 1 つの値なら True (複素数は False)
    """
    # 表のファイル (parquet と csv) の列には複素数を書けないので, 1 件に
    # 1 つの複素数は, 長さ 1 の配列として読む
    column = is_single(shape) and dtype.kind != "c"

    return column


def value_inputs(
    headers: dict, usable: list[str], target: Optional[str]
) -> list[str]:
    """
    1 件に 1 つの値で, 入力にできる配列の名前を返す関数 (条件の数 1 つから
    場を予測する課題のため)

    Parameters
    ----------
    headers: dict
        file_headers の結果
    usable: list[str]
        array_names の結果
    target: Optional[str]
        設定か名前で決まる正解の配列 (無ければ None)

    Returns
    ----------
    names: list[str]
        件数の同じ相手の配列がある, 1 件に 1 つの値の数値の配列 (相手に
        なる配列が 1 つも無いファイルでは全て)
    """
    named = target == pick_named(usable, TARGET_NAMES)
    names = []
    for name, (shape, dtype) in headers.items():
        if not is_column(shape, dtype) or dtype_reason(dtype) is not None:
            continue
        partners = [key for key in usable if headers[key][0][0] == shape[0]]
        # 1 次元の配列は格子の座標 (場の配列の軸の位置) のことが多いので,
        # 正解が決まるときだけ. 正解を設定で選んだときは, 他に入力になる
        # 配列があればそちらを入力にする
        if len(shape) == 1:
            found = target in partners and (named or len(partners) == 1)
        else:
            found = len(partners) > 0
        if found or not usable:
            names.append(name)

    return names


def is_held(name: str) -> bool:
    """
    検証用かテスト用に分けた配列の名前かを返す関数

    Parameters
    ----------
    name: str
        配列の名前

    Returns
    ----------
    held: bool
        x_test や val_y のように, 2 つ以上の言葉のどれかが分割の名前なら
        True
    """
    # val だけの名前は, 値 (value) のことがある
    words = re.split(r"[^a-z0-9]+", name.lower())
    held = len(words) > 1 and any(word in HELD_WORDS for word in words)

    return held


def field_counts(headers: dict, usable: list[str]) -> set[int]:
    """
    場や断面のような 3 次元以上の配列か, 波のような複素数の配列に, 件数の同じ相手
    の配列があるときの件数を返す関数

    Parameters
    ----------
    headers: dict
        file_headers の結果
    usable: list[str]
        array_names の結果

    Returns
    ----------
    counts: set[int]
        件数 (どちらの配列も無いか, 相手が無ければ空). 1 件の値の数が実数の 3 次元
        以上の配列と同じ 2 次元の配列は, 同じ画像の画素を 1 列に並べた特徴の表 (手
        書きの数字のデータなど) とみなし, 相手に数えない
    """
    # 複素数は表の列にできないので, 2 次元以下でも場と同じに扱う
    forms = [headers[name] for name in usable]
    counts = {
        shape[0] for index, (shape, dtype) in enumerate(forms)
        if (len(shape) >= 3 or dtype.kind == "c") and any(
            other[0] == shape[0] and (
                dtype.kind == "c" or other[1:] != (math.prod(shape[1:]),)
            ) for other, _ in forms[:index] + forms[index + 1:]
        )
    }

    return counts


def sniff_array_file(path: Path) -> float:
    """
    数値の配列を集めた 1 つのファイルとして読めるかの確率を返す関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    score: float
        確率
    """
    # 表としての読み込み (0.8) より先にするのは, 入力か, 名前で決まった
    # 正解が 3 次元以上か, 表の列にできない複素数のときと, 寸法や条件の
    # 2 次元の配列を, 件数の同じ場や断面や複素数の波より先に保存したときだけ.
    # 特徴の 2 次元の配列の後に, 同じ画像の 3 次元の配列を持つものは, 表のまま
    # 読む
    if not path.is_file() or path.suffix.lower() not in (".npz", ".npy"):
        return 0.0
    headers = file_headers(path)
    if not array_names(headers) and all(
        len(shape) < 2 for shape, _ in headers.values()
    ):
        return 0.0
    chosen = choose_arrays(headers, {}, path.name)
    picked = [chosen["input"]]
    if chosen["target"] and "target" not in chosen["guessed"]:
        picked.append(chosen["target"])
    if any(len(headers[name][0]) >= 3 or headers[name][1].kind == "c"
           for name in picked) or field_counts(
        headers, array_names(headers)
    ):
        return 0.85

    # 2 次元だけの .npz は, 選び直せるように候補に残す
    score = (
        0.3 if chosen["candidates"] and path.suffix.lower() == ".npz" else 0.0
    )

    return score


def pick_named(names: list[str], known: tuple) -> Optional[str]:
    """
    決めた名前の配列を, 名前の優先の順に 1 つ選ぶ関数

    Parameters
    ----------
    names: list[str]
        配列の名前
    known: tuple
        選ぶ名前 (小文字. 先にあるものを使う)

    Returns
    ----------
    picked: Optional[str]
        選んだ名前 (無ければ None)
    """
    # 大文字と小文字は区別しない
    lowered = {name.lower(): name for name in reversed(names)}
    picked = next((lowered[name] for name in known if name in lowered), None)

    return picked


def answer_names(names: list[str]) -> tuple[str, ...]:
    """
    1 件に何種類もある配列のうち, 正解とみなす名前を返す関数

    Parameters
    ----------
    names: list[str]
        配列の種類の名前

    Returns
    ----------
    answers: tuple[str, ...]
        TARGET_NAMES の並び. z もあれば, y は正解でなく, 向きごとの成分 (x, y, z)
        の 1 つなので除く
    """
    held = {name.lower() for name in names}
    answers = tuple(name for name in TARGET_NAMES
                    if name != "y" or "z" not in held)

    return answers


def choose_arrays(headers: dict, given: dict, name: str) -> dict:
    """
    入力と正解に使う配列を, 設定か, 名前と件数から決める関数

    Parameters
    ----------
    headers: dict
        file_headers の結果
    given: dict
        設定で選んだ名前 (input と target. 無ければ推定) と, 残りの配列も読むか
        (extra)
    name: str
        エラーの文に書くファイルの名前

    Returns
    ----------
    chosen: dict
        input, target (決まらなければ None), candidates (選べる配列. 1 件に
        1 つの値の配列は, 入力に選んだときと, 組になる配列が他に無いときに
        入る), guessed (名前でも設定でもなく, 並びの順と件数で決めたもの.
        input と target の並び), missed (設定にあるがファイルに無い入力の
        名前. 1 つだけの配列を使ったとき), absent (設定にあるがファイルに無い
        正解の名前), others (正解に選べる, 入力と件数の同じ配列), single (設定か
        名前で決めた, 1 件に 1 つの値の正解. 配列でなく表の列になる), left
        (設定で選んでいない入力と正解のどちらより軸の多い, 使っていない配列), unused
        (入力と件数の同じ, 使っていない配列), held (検証用かテスト用に
        分けた, 使っていない配列), values (入力と件数の同じ, 1 件に 1 つの
        値の数値の列). left と unused は held を除き, values は single を除く

    Raises
    ----------
    ValueError
        入力にできる配列が無い場合, 入力の配列を決められない場合, 入力と
        正解が同じ配列の場合
    """
    # 名前で探すときだけ, 読めない型の配列も選ぶ (黙って別の配列を使わずに,
    # 型の直し方を伝えて止めるため)
    usable = array_names(headers)
    candidates = [*usable]
    grids = coordinate_names({key: shape for key, (shape, _) in
                              headers.items()}) - {*given.values()}
    usable = [key for key in usable if key not in grids]
    broken = [
        key for key, (shape, dtype) in headers.items()
        if shape and dtype_reason(dtype) is not None
        and (dtype.hasobject or len(shape) >= 2)
    ]
    source, ordered = choose_input(headers, given, name, usable, broken)
    candidates = [key for key in headers if key in candidates + [source]]
    guessed = ["input"] if ordered else []
    asked = given.get("input") or None
    missed = asked if asked != source else None

    # 正解にできるのは, 入力と件数の同じ残りの配列. 1 件に 1 つの値の正解
    # (クラスなど) は, 別の配列を正解と取り違えないように名前だけを残す
    count = headers[source][0][:1]
    rest = [key for key in usable if key != source]
    others = [key for key in rest if headers[key][0][:1] == count]
    single = pick_named([
        key for key, (shape, dtype) in headers.items()
        if key != source and shape[:1] == count and is_single(shape)
        and dtype.kind in COLUMN_KINDS
    ], SINGLE_NAMES)

    # 正解は設定, 名前, 1 つだけの残りの配列の順
    target = given.get("target") or None
    absent = target if target is not None and target not in headers else None
    if absent is not None:
        # 設定と違う列を, 黙って名前から選ばない
        single, target = None, None
    elif target is not None and target != source and (
        is_single(headers[target][0])
        and headers[target][1].kind in COLUMN_KINDS
        and headers[target][0][:1] == count
    ):
        # 1 件に 1 つの値 (クラスか数) は, 配列でなく表の列の正解
        single, target = target, None
    elif target is None:
        target = pick_named(
            rest + [key for key in broken if key != source],
            answer_names(usable) if given.get("extra") else TARGET_NAMES
        )
        rivals = [key for key in others if not is_held(key)]
        if target is None and single is None and len(rivals) == 1:
            target = rivals[0]
            guessed.append("target")
    if target == source:
        raise ValueError(
            f"入力と正解に同じ配列 {source} を選んでいます。別の配列を"
            "選んでください。"
        )

    # 座標 (x と y) などを名前で選んだときに気付けるように, 使っていない
    # 残りの配列. 軸の多いものは, 件数が違っても取り違えの疑いが強い
    picked = [key for key, option in ((source, "input"), (target, "target"))
              if key is not None and given.get(option) != key]
    axes = max((len(headers[key][0]) for key in (source, target)
                if key is not None), default=0)
    unread = [key for key in rest if key != target]
    kept = [key for key in unread if picked and not is_held(key)]
    values = [
        key for key, (shape, dtype) in headers.items()
        if key not in (source, single) and shape[:1] == count
        and is_column(shape, dtype) and dtype_reason(dtype) is None
    ]
    if target is None and not others:
        # 組になる配列が無ければ, 条件の数を入力に選べるように
        candidates = [key for key in headers if key in candidates + values]
    chosen = {
        "input": source, "target": target, "candidates": candidates,
        "guessed": guessed, "missed": missed, "absent": absent,
        "others": others, "single": single,
        "left": [key for key in kept if len(headers[key][0]) > axes],
        "unused": [key for key in kept if key in others],
        "held": [key for key in unread if is_held(key)],
        "values": values,
        "grids": [key for key in headers if picked and key in grids]
    }

    return chosen


def choose_input(
    headers: dict, given: dict, name: str, usable: list[str],
    broken: list[str]
) -> tuple[str, bool]:
    """
    入力に使う配列を, 設定, 名前, 並びの順に決める関数

    Parameters
    ----------
    headers: dict
        file_headers の結果
    given: dict
        設定で選んだ名前 (input と target. 無ければ推定)
    name: str
        エラーの文に書くファイルの名前
    usable: list[str]
        入力か正解に選べる配列の名前
    broken: list[str]
        読めない型の配列の名前

    Returns
    ----------
    found: tuple[str, bool]
        入力の配列の名前と, 設定でも名前でもなく決めたか

    Raises
    ----------
    ValueError
        入力にできる配列が無い場合と, 決められない場合
    """
    option = OPTION_NAMES["input"]
    source = given.get("input") or None
    wanted = given.get("target") or None
    target = wanted or pick_named(usable, TARGET_NAMES)
    values = value_inputs(headers, usable, target)
    pool = usable or values
    # 求める側に選んだ配列は, 名前が入力のもの (x など) でも入力にしない
    source = source or pick_named([
        key for key in usable + broken + values if key != wanted
    ], INPUT_NAMES)
    if not usable and not broken and (
        not values or source is None and len(values) > 1
    ):
        raise ValueError(
            f"{name} に、入力と正解に使える数値の配列がありません。先頭の軸に"
            "件を並べた 2 次元以上の配列を入れて、保存し直してください。"
        )

    # 設定の名前が無くても, 使える配列が 1 つだけなら取り違えない (推論に
    # 渡すファイルは, 学習のときと違う名前で保存することがある)
    if source is not None and source not in headers:
        if len(pool) != 1:
            raise ValueError(
                f"{name} に配列 {source} がありません。読み込みの設定の"
                f"「{option}」で、ある配列 ({'、'.join(pool or broken)}) から"
                "選び直してください。"
            )
        if pool[0] == wanted:
            raise ValueError(
                f"{name} には、正解の配列 {wanted} だけがあり、入力の配列 "
                f"{source} がありません。入力の配列を入れて保存し直して"
                "ください。"
            )
        found = (pool[0], True)
        return found

    # 名前で決まらなければ, 正解でない最初の配列 (検証用とテスト用に分けた
    # ものと, next_obs や temperature_end のような後の時刻の値は後)
    ordered = source is None
    if source is None:
        others = [key for key in pool if key != target] or pool or broken
        if wanted is not None and wanted not in headers and len(others) > 1:
            # 学習と違う名前のファイルで, 正解を入力と取り違えないため
            raise ValueError(
                f"{name} に、読み込みの設定で選んだ正解の配列 {wanted} が無く、"
                "入力にする配列を決められません。読み込みの設定の"
                f"「{option}」で、ある配列 ({'、'.join(pool)}) から選んで"
                "ください。"
            )
        others = sorted(
            others, key=lambda key: (is_held(key), is_behind(key, others))
        )
        source = others[0]

        # 座標の格子のように件数の違う 2 次元の配列を先に保存していても, 場や
        # 断面や波と件数の同じ配列を入力にする
        counts = field_counts(headers, usable)
        paired = [key for key in others if {*headers[key][0][:1]} & counts]
        if paired and source not in paired and (
            len(headers[source][0]) == 2 and headers[source][1].kind != "c"
        ):
            source = paired[0]
    found = (source, ordered and len(pool) > 1)

    return found


def guess_channel_axis(shape: tuple) -> Optional[int]:
    """
    1 件の配列の形から, チャンネルの軸を推定する関数

    Parameters
    ----------
    shape: tuple
        元の軸の並びの 1 件の形

    Returns
    ----------
    axis: Optional[int]
        チャンネルの軸 (None は無い, 0 は先頭, -1 は最後)
    """
    # 端の軸が短く, 他のどの軸もその 2 倍以上ならチャンネル (先頭を先に).
    # 1 次元の件は, その軸が空間
    axis: Optional[int] = None
    if len(shape) < 2:
        return axis
    for place, rest in ((0, shape[1:]), (-1, shape[:-1])):
        size = shape[place]
        if size == 1 or (
            size <= CHANNEL_LIMIT and min(rest) >= CHANNEL_RATIO * size
        ):
            axis = place
            return axis

    # 空間の軸の上限を超える件は, 短い方の端をチャンネルとみなす
    if len(shape) > SPACE_LIMIT:
        axis = 0 if shape[0] <= shape[-1] else -1

    return axis


def match_channel_axis(shape: tuple, space: tuple) -> Optional[int]:
    """
    組にする配列の空間の形に合わせて, チャンネルの軸を推定する関数

    Parameters
    ----------
    shape: tuple
        元の軸の並びの 1 件の形
    space: tuple
        組にする配列 (入力なら正解, 正解なら入力) の空間の形

    Returns
    ----------
    axis: Optional[int]
        端の軸を除いた形が space と同じになる軸 (無い場合と, 1 軸の space
        で形だけから決まる場合は guess_channel_axis の結果)
    """
    # 12 誘導の心電図 (12, 500) から (500,) の波形を予測する場合など, 数の
    # 多いチャンネルも, 組にする配列と同じ空間を持つことから分かる. ただし
    # 1 軸の相手は, 空間でなく条件の数の並びのこと ((3,) から (3, 64) の場を
    # 予測する場合など) があるので, 形だけで決まる軸を変えない
    guessed = guess_channel_axis(shape)
    if guessed is not None and len(space) < 2:
        return guessed
    spaces = {None: shape, 0: shape[1:], -1: shape[:-1]}
    axis = next(
        (place for place in (guessed, 0, -1) if spaces[place] == space),
        guessed
    )

    return axis


def describe_sides(
    names: list[str], shapes: list[tuple], given: dict
) -> list[dict]:
    """
    入力と正解の配列の説明を, 互いの空間の形に合わせて作る関数

    Parameters
    ----------
    names: list[str]
        入力の配列の名前と, あれば正解の配列の名前
    shapes: list[tuple]
        names の順の, 元の軸の並びの 1 件の形
    given: dict
        読み込みの設定の名前 (input_axis と target_axis) から値

    Returns
    ----------
    sides: list[dict]
        names の順の describe_side の結果

    Raises
    ----------
    ValueError
        describe_side が止める場合
    """
    # 正解だけの空間の形を先に決め, 入力, 正解の順に合わせる
    sides = [
        describe_side(name, shape, given[option], option)
        for name, shape, option in zip(names, shapes, given)
    ]
    if len(sides) < 2:
        return sides
    for place, option in enumerate(given):
        sides[place] = describe_side(
            names[place], shapes[place], given[option], option,
            tuple(sides[1 - place]["shape"][1:])
        )

    return sides


def describe_side(
    name: str, shape: tuple, given: Optional[str], option: str,
    space: Optional[tuple] = None
) -> dict:
    """
    1 件の形とチャンネルの軸から, 入力か正解の配列の説明を作る関数

    Parameters
    ----------
    name: str
        配列の名前
    shape: tuple
        元の軸の並びの 1 件の形
    given: Optional[str]
        チャンネルの軸の設定の値 (none, first, last. 空なら推定)
    option: str
        その設定の名前 (input_axis か target_axis. エラーの文に使う)
    space: Optional[tuple] = None
        組にする配列の空間の形 (推定に使う. None なら 1 件の形だけで推定)

    Returns
    ----------
    side: dict
        dataset.yaml の arrays の input か target. name, shape ((チャンネル,
        空間...) の形), channel_axis (元の並びのチャンネルの軸. None, 0,
        -1 のどれか), channels (チャンネルの名前)

    Raises
    ----------
    ValueError
        設定の値を知らない場合, 空間の軸の数が 1 から 3 でない場合, 長さが
        0 の軸がある場合
    """
    # 設定があればその軸, 無ければ形からの推定
    given = given or None
    if given is not None and given not in CHANNEL_AXES:
        raise ValueError(
            f"設定 {option} は {', '.join(CHANNEL_AXES)} のどれかにして"
            f"ください (今は {given})。"
        )
    if 0 in shape:
        raise ValueError(
            f"配列 {name} の 1 件の形 {shape} に、長さが 0 の軸があります。"
            "値のある配列を保存し直してください。"
        )
    if given is not None:
        axis = CHANNEL_AXES[given]
    elif space is None:
        axis = guess_channel_axis(shape)
    else:
        axis = match_channel_axis(shape, space)
    places = len(shape) - (axis is not None)
    if not 1 <= places <= SPACE_LIMIT:
        raise ValueError(
            f"配列 {name} の 1 件の形 {shape} は、チャンネルの軸を除くと "
            f"{places} 次元です。扱えるのは 1 次元から {SPACE_LIMIT} 次元まで"
            f"です。読み込みの設定の「{OPTION_NAMES[option]}」を選び直すか、"
            "軸をまとめて保存し直してください。"
        )

    # チャンネルが 1 つなら配列の名前, 2 つ以上なら番号を付けた名前
    if axis is None:
        sizes = (1, *shape)
    else:
        sizes = (shape[axis], *(shape[1:] if axis == 0 else shape[:-1]))
    side = {
        "name": name, "shape": [int(size) for size in sizes],
        "channel_axis": axis,
        "channels": [name] if sizes[0] == 1 else [
            f"{name}{index}" for index in range(sizes[0])
        ],
    }

    return side


def mark_complex(sides: list[dict], marks: list[bool]) -> list[dict]:
    """
    複素数の配列の説明に, 書き出す型を足す関数

    Parameters
    ----------
    sides: list[dict]
        入力と, あれば正解の説明 (describe_side)
    marks: list[bool]
        sides の順の, 複素数の配列か

    Returns
    ----------
    marked: list[dict]
        複素数の配列だけに dtype を足した説明 (実数の配列の説明は, 読む側が
        dtype の無いものを実数とみなすので変えない)
    """
    marked = [
        {**side, "dtype": COMPLEX_DTYPE} if mark else side
        for side, mark in zip(sides, marks)
    ]

    return marked


def total_memory() -> Optional[int]:
    """
    搭載メモリのバイト数を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    size: Optional[int]
        バイト数 (調べられない OS では None)
    """
    try:
        size = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None

    return size


def check_memory(count: int, sides: list[dict]) -> None:
    """
    学習でメモリに載らない量の配列を, 中身を読む前に止める関数

    Parameters
    ----------
    count: int
        件数
    sides: list[dict]
        入力と正解の説明 (describe_side)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        学習に要るメモリの見込みが, 搭載メモリの半分を超える場合
    """
    # float32 での大きさ (1 つの値が 4 バイト. complex64 は 8 バイト) の
    # 3 倍を見込む
    size = sum(
        int(np.prod(side["shape"])) * (8 if is_complex(side) else 4)
        for side in sides
    )
    needed = count * size * MEMORY_FACTOR
    limit = total_memory()
    if limit is None or needed <= limit * MEMORY_SHARE:
        return
    raise ValueError(
        f"配列が大きく、学習でメモリに載りません ({count} 件で "
        f"{needed / 2 ** 30:.1f} GB の見込み。使えるのは "
        f"{limit * MEMORY_SHARE / 2 ** 30:.1f} GB まで)。空間を間引くか、"
        "件を減らしてください。"
    )


def named_examples(names: list[str]) -> str:
    """
    件の名前を, 例の数まで並べた文字にする関数

    Parameters
    ----------
    names: list[str]
        件の名前

    Returns
    ----------
    text: str
        「、」で並べた名前 (多ければ末尾に「など」)
    """
    # 全ては並べない
    text = "、".join(names[:EXAMPLES]) + (
        " など" if len(names) > EXAMPLES else ""
    )

    return text


def item_ranges(
    flat: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    件ごとの最小, 最大, 平均を求める関数

    Parameters
    ----------
    flat: np.ndarray
        (件数, 1 件の値の数) の配列

    Returns
    ----------
    ranges: tuple[np.ndarray, np.ndarray, np.ndarray]
        最小, 最大, 平均 (複素数は大きさの値)
    """
    # 複素数は 1 件ずつ (大きさを全ての件で一度に求めると, 元の配列と同じ
    # 量のメモリが要るため). NaN と無限大は, 後の確認で止める
    if np.iscomplexobj(flat):
        sizes = (magnitude(item) for item in flat)
        low, high, mean = np.array([
            (size.min(), size.max(), size.mean()) for size in sizes
        ]).T
        return low, high, mean
    with np.errstate(invalid="ignore"):
        ranges = (flat.min(axis=1), flat.max(axis=1),
                  flat.mean(axis=1, dtype=np.float64))

    return ranges


def check_finite(
    names: list[str], low: np.ndarray, high: np.ndarray
) -> None:
    """
    NaN か無限大のある件と, float32 で表せない件を, 名前を挙げて止める関数

    Parameters
    ----------
    names: list[str]
        件の名前
    low: np.ndarray
        件ごとの最小値 (複素数は大きさの値)
    high: np.ndarray
        件ごとの最大値 (複素数は大きさの値)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        NaN か無限大のある件がある場合と, 値の大きすぎる件がある場合
    """
    # NaN があれば最小値が NaN に, 無限大があれば最小値か最大値が無限大に
    # なるので, 全ての位置の真偽値の配列を作らずに見つけられる
    wrong = np.flatnonzero(~(np.isfinite(low) & np.isfinite(high)))
    if len(wrong):
        raise ValueError(
            f"値の無い位置 (NaN) か無限大のある件が {len(wrong)} 件あります "
            f"(例: {named_examples([names[index] for index in wrong])})。"
            "値を埋めるか、その件を除いて保存し直してください。"
        )

    # 学習に渡す配列は float32
    large = np.flatnonzero(np.maximum(-low, high) > FLOAT32_LIMIT)
    if len(large):
        raise ValueError(
            "値が大きすぎて、学習に使う float32 で表せない件が "
            f"{len(large)} 件あります (例: "
            f"{named_examples([names[index] for index in large])})。絶対値が "
            f"{FLOAT32_LIMIT:.1e} より小さくなるように、単位を変えるか対数に"
            "して、保存し直してください。"
        )


def stats_columns(
    low: np.ndarray, high: np.ndarray, mean: np.ndarray, prefix: str = ""
) -> dict[str, np.ndarray]:
    """
    件ごとの最小, 最大, 平均を, 読み込みの表の列にする関数

    Parameters
    ----------
    low: np.ndarray
        件ごとの最小値
    high: np.ndarray
        件ごとの最大値
    mean: np.ndarray
        件ごとの平均
    prefix: str = ""
        列の名前の前に付ける文字

    Returns
    ----------
    columns: dict[str, np.ndarray]
        列の名前から値
    """
    # 外れた件を画面の分布から見つけられるように, 数の列で持つ
    columns = {
        f"{prefix}min": low.astype(np.float64),
        f"{prefix}max": high.astype(np.float64),
        f"{prefix}mean": mean.astype(np.float64),
    }

    return columns


def column_arrays(
    path: Path, headers: dict, count: int, used: list, single: Optional[str]
) -> tuple[dict[str, np.ndarray], list[str]]:
    """
    .npz の, 1 件に 1 つの値の配列を, 件ごとの列として読む関数

    Parameters
    ----------
    path: Path
        .npz のファイル
    headers: dict
        file_headers の結果
    count: int
        件数
    used: list
        入力と正解に使った配列の名前
    single: Optional[str]
        1 件に 1 つの値の正解の名前 (正解の配列もあり, 読み込みが作る列と
        名前が重なれば, 止めずに列にしない)

    Returns
    ----------
    found: tuple[dict, list[str]]
        列の名前から値と, オブジェクトの型なので読まなかった配列の名前

    Raises
    ----------
    ValueError
        読み込みが作る列と名前が重なる場合と, 文字を読めない場合
    """
    # 件ごとの値だけ. 長さの違うもの (座標の軸など) は読まない
    paired = len(used) > 1
    made = made_columns(paired)
    names = [
        name for name, (shape, dtype) in headers.items()
        if shape[:1] == (count,) and is_single(shape) and name not in used
        and not (paired and name == single and name in made)
    ]
    skipped = [name for name in names if headers[name][1].hasobject]
    names = [name for name in names
             if headers[name][1].kind in COLUMN_KINDS]
    clashes = [name for name in names if name in made]
    if clashes:
        raise ValueError(
            f"{path.name} の配列 {'、'.join(clashes)} は、読み込みが作る列 "
            f"({'、'.join(made)}) と名前が重なります。別の名前で保存し直して"
            "ください。"
        )
    columns = {}
    with np.load(path, allow_pickle=False) as archive:
        for name in names:
            values = archive[name].reshape(count)
            columns[name] = (
                decode_column(values, f"{path.name} の配列 {name}")
                if values.dtype.kind == "S" else values
            )

    # 空か空白だけの文字は, フォルダの正解の表と同じく欠損 (空の名前の
    # クラスを作らない). 正解の配列があれば, 書き出す表を変えないように
    # 元のまま (値の列を正解に選んだら with_missing_values が欠損にする)
    for name, values in columns.items():
        if not paired and values.dtype.kind == "U":
            columns[name] = pd.Series(values)
            columns[name][np.char.strip(values) == ""] = np.nan
    found = (columns, skipped)

    return found


def decode_column(values: np.ndarray, label: str) -> np.ndarray:
    """
    バイト列の配列を文字にする関数

    Parameters
    ----------
    values: np.ndarray
        バイト列の 1 次元の配列
    label: str
        エラーの文に書く配列の呼び方

    Returns
    ----------
    decoded: np.ndarray
        文字の配列

    Raises
    ----------
    ValueError
        知っている文字コードで読めない場合
    """
    # Windows で書いたファイルは cp932 のことがある
    for code in TEXT_CODES:
        try:
            decoded = np.char.decode(values, code)
        except UnicodeDecodeError:
            continue
        return decoded
    raise ValueError(
        f"{label} の文字コードが分かりません ({'、'.join(TEXT_CODES)} では"
        "読めません)。文字の型 (numpy の str) に直して保存し直してください。"
    )


def load_array_file(path: Path, **options: Any) -> Data:
    """
    数値の配列を集めた 1 つのファイルを読む関数

    Parameters
    ----------
    path: Path
        .npz (先頭の軸が件. 入力と正解の配列を持つ) か, 入力だけの .npy
    **options: Any
        input, target (入力と正解の配列の名前. 正解は 1 件に 1 つの値の
        配列でもよい. 配列が 1 つだけの .npy では使わず, .npz に使える
        配列が 1 つだけなら名前が違っても入力にする),
        input_axis, target_axis (チャンネルの軸. none, first, last). 省くと
        推定する. extra_arrays (既定 False. True なら, 入力と件数の同じ残りの配
        列も, 1 件ごとの配列として読む. .npy では使わない)

    Returns
    ----------
    data: Data
        1 行が 1 件の数値の配列のデータ. 列は path (件の名前. x[0] など),
        target (正解の件の名前. 正解があるときだけ), 件ごとの最小, 最大,
        平均と, .npz の 1 件に 1 つの値の配列 (グループなど) と, 残りの配列も読
        んだときの, その 1 件の場所. 入力は load_item, 正解は file_loader に
        target の値を渡して読む. 正解の配列が決まらなければ入力だけを読む (推論
        の入力と, 画面で正解を選ぶ前のため)

    Raises
    ----------
    ValueError
        読めない配列 (オブジェクト, NaN か無限大, 大きすぎる値), 入力と
        正解の件数の違い, 件の無い配列, メモリに載らない量, 設定の
        エラーの場合と, フォルダを渡した場合
    """
    # フォルダは, 開いて失敗する前に断る (推論は学習のときの読み方で試して
    # から判定し直すので, 読めるフォルダでもエラーのログが残るのを防ぐ)
    if path.is_dir():
        raise ValueError(
            f"{path.name} はフォルダです。1 件 1 ファイルのフォルダは、読み方を"
            f"「{LOADER_NAMES['array_folder']}」にして、選び直してください。"
        )

    # 形と型だけを先に読み, 使う配列, 件数, 軸, 量の順の確認. .npy の配列は
    # 1 つだけなので, 設定の名前は見ない (.npz で学習して, 推論に .npy を
    # 渡すと, 学習のときの名前が届くため)
    extra = option_flag(options, "extra_arrays", False)
    given = {"input": options.get("input"), "target": options.get("target"),
             "extra": extra}
    if path.suffix.lower() == ".npy":
        given, extra = {}, False
    try:
        headers = file_headers(path)
    except (zipfile.BadZipFile, ValueError, OSError, EOFError) as error:
        raise ValueError(
            f"{path.name} を読めません "
            f"({error_reason(error).removesuffix('。')})。"
        ) from error
    chosen = choose_arrays(headers, given, path.name)
    names = [name for name in (chosen["input"], chosen["target"]) if name]
    for name in names:
        reason = dtype_reason(headers[name][1])
        if reason is not None:
            raise ValueError(f"{path.name} の配列 {name} は{reason}")
        if not headers[name][0]:
            raise ValueError(
                f"{path.name} の配列 {name} は 1 つの数で、件の軸がありません。"
                "入力と正解には、先頭の軸に件を並べた配列を選んでください。"
            )
    count = headers[names[0]][0][0]
    check_counts(headers, names, chosen["candidates"])
    axes = {"input_axis": options.get("input_axis"),
            "target_axis": options.get("target_axis")}
    # 1 件に 1 つの値の入力は, 長さ 1 の軸を足して (件, 1) と同じに読む
    shapes = [headers[name][0][1:] or (1,) for name in names]
    sides = mark_complex(
        describe_sides(names, shapes, axes),
        [headers[name][1].kind == "c" for name in names]
    )
    check_memory(count, sides)

    # 中身の読み込みと件の確認
    blocks = []
    frame = pd.DataFrame({
        key: [f"{name}[{index}]" for index in range(count)]
        for key, name in zip(("path", TARGET_COLUMN), names)
    })
    for key, name, shape in zip(("path", TARGET_COLUMN), names, shapes):
        block = read_block(path, name).reshape(count, *shape)
        low, high, mean = item_ranges(block.reshape(count, -1))
        check_finite(frame[key].tolist(), low, high)
        columns = stats_columns(
            low, high, mean, "" if key == "path" else f"{TARGET_COLUMN}_"
        )
        frame = frame.assign(**columns)
        blocks.append(block)
    values, skipped = (
        column_arrays(path, headers, count, names, chosen["single"])
        if path.suffix.lower() == ".npz" else ({}, [])
    )
    frame, counted = attach_runs(frame.assign(**values), values, {
        name: shape for name, (shape, _) in headers.items()
        if shape[:1] == (count,)
    }, lambda name: packed_array(path, name))

    # 入力と正解のほかの配列
    added: dict = {}
    if extra:
        frame, added = attach_packed(frame, path, headers, chosen)
        check_memory(count, [*sides, *added["paired_arrays"]])
        chosen = {**chosen, "left": [], "unused": []}

    # 入力は行の位置, 正解は列 target の値 (y[3] など) で読む
    data = Data(
        kind="array", frame=frame,
        roles=array_roles(names, chosen["single"], tuple(frame.columns)),
        item_loader=lambda i: channels_first(
            blocks[0][i], sides[0]["channel_axis"]
        ),
        file_loader=None if len(names) < 2 else (
            lambda place: channels_first(
                blocks[1][place_index(place, count)],
                sides[1]["channel_axis"]
            )
        )
    )
    data.source = {**array_source(sides, {
        **chosen, "skipped": skipped, "form": path.suffix.lower()
    }), **added, **counted}

    return data


def check_counts(
    headers: dict, names: list[str], candidates: list[str]
) -> None:
    """
    入力と正解の件数を, 中身を読まずに確かめる関数

    Parameters
    ----------
    headers: dict
        file_headers の結果
    names: list[str]
        入力の配列の名前と, あれば正解の配列の名前
    candidates: list[str]
        選べる配列の名前 (他にもあれば, 選び直し方を文に足す)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        件が無い場合と, 件数が違う場合
    """
    # 先頭の軸が件
    counts = [headers[name][0][0] for name in names]
    if counts[0] == 0:
        raise ValueError(
            f"配列 {names[0]} には件がありません (形 "
            f"{headers[names[0]][0]})。先頭の軸に件を並べて保存し直して"
            "ください。"
        )
    if len(set(counts)) == 1:
        return
    long, short = (0, 1) if counts[0] > counts[1] else (1, 0)
    choose = "" if set(candidates) <= set(names) else (
        "他の配列を使う場合は、読み込みの設定の"
        f"「{OPTION_NAMES['input']}」と「{OPTION_NAMES['target']}」で選び直して"
        f"ください (選べる配列: {'、'.join(candidates)})。"
    )
    raise ValueError(
        f"入力の配列 {names[0]} は {counts[0]} 件、正解の配列 {names[1]} は "
        f"{counts[1]} 件で、件数が違います ({names[long]}[{counts[short]}] "
        "から後に、組になる件がありません)。先頭の軸に同じ件を同じ順に"
        f"並べて、保存し直してください。{choose}"
    )


def read_block(path: Path, name: str) -> np.ndarray:
    """
    .npz か .npy から, 1 つの配列を元の桁のまま読む関数

    Parameters
    ----------
    path: Path
        ファイル
    name: str
        .npz の中の配列の名前

    Returns
    ----------
    block: np.ndarray
        (件数, 元の軸の並び) の配列 (型は to_float と同じ)

    Raises
    ----------
    ValueError
        中身を読めない場合 (途中で切れたファイルなど)
    """
    # pickle は読まない
    try:
        if path.suffix.lower() == ".npy":
            block = read_array(path)
            return block
        with np.load(path, allow_pickle=False) as archive:
            block = to_float(archive[name])
    except (ValueError, OSError, EOFError, zipfile.BadZipFile,
            zlib.error) as error:
        raise ValueError(
            f"{path.name} の配列 {name} を読めません "
            f"({error_reason(error).removesuffix('。')})。もう一度保存し直して"
            "ください。"
        ) from error

    return block


def place_index(place: str, count: int) -> int:
    """
    件の名前 (y[3] など) から, 先頭の軸の位置を返す関数

    Parameters
    ----------
    place: str
        件の名前
    count: int
        件数

    Returns
    ----------
    index: int
        先頭の軸の位置

    Raises
    ----------
    ValueError
        件の名前でない場合と, 件数の外の場合
    """
    # 名前は読み込みが作った形だけ
    found = re.search(r"\[(\d+)\]$", str(place))
    index = int(found.group(1)) if found else -1
    if not 0 <= index < count:
        raise ValueError(f"正解の件 {place} がありません。")

    return index


def made_columns(paired: bool, framed: bool = False) -> tuple:
    """
    読み込みが作る列の名前を返す関数

    Parameters
    ----------
    paired: bool
        正解の配列があるか
    framed: bool = False
        1 つのファイルを時刻ごとに分けたか

    Returns
    ----------
    made: tuple
        列の名前 (正解の配列が無ければ, 正解の件の名前と統計の列を除く)
    """
    made = tuple(
        name for name in METADATA_KINDS["array"]["made"]
        if paired or not name.startswith(TARGET_COLUMN)
    ) + ((FILE_COLUMN, FRAME_COLUMN) if framed else ())

    return made


def value_columns(data: Data) -> list[str]:
    """
    1 件に 1 つの値の正解に選べる列を返す関数

    Parameters
    ----------
    data: Data
        数値の配列のデータ

    Returns
    ----------
    names: list[str]
        読み込みが作った列 (件の名前, 統計, 元の長さ, 学習用やテスト用のフォルダ
        の名前, 数えた回の番号) と, 配列のファイルの場所を書いた列 (組の配列の列
        も) を除く列
    """
    # 長さの部品は, この部品を使う側なので使うときに読む
    from ml_eda.lengths import length_columns

    # 場所の列は, ファイルの名前をクラスにしてしまわないように除く
    paired = (data.source.get("arrays") or {}).get("target") is not None
    choice = data.source.get("array_choice") or {}
    framed = bool(choice.get("frames"))
    unused = {*made_columns(paired, framed), *(choice.get("places") or []),
              *paired_columns(data.source), *length_columns(data.source),
              (data.source.get("folder_split") or {}).get("column"),
              (data.source.get("counted_runs") or {}).get("column")}
    names = [str(name) for name in data.frame.columns if name not in unused]

    return names


def paired_columns(source: dict) -> list[str]:
    """
    組の配列の場所を入れた列を返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)

    Returns
    ----------
    columns: list[str]
        列の名前 (組として読んでいなければ空)
    """
    columns = [item["column"] for item in source.get("paired_arrays") or []]

    return columns


def array_roles(
    names: list, single: Optional[str] = None, columns: tuple = ()
) -> dict:
    """
    数値の配列の表の, 列の役割を返す関数

    Parameters
    ----------
    names: list
        入力と, あれば正解の配列の名前
    single: Optional[str] = None
        設定か名前で決まった, 1 件に 1 つの値の正解の名前
    columns: tuple = ()
        表の列の名前

    Returns
    ----------
    roles: dict
        path (件の名前の列) と, 正解があれば target
    """
    # 目的変数の列は, 正解の件の名前の列か, 1 件に 1 つの値の列
    roles = {"path": "path"}
    if len(names) > 1:
        roles["target"] = TARGET_COLUMN
    elif single is not None and single in columns:
        roles["target"] = single

    return roles


def array_source(sides: list[dict], chosen: dict) -> dict:
    """
    読み込みの記録のうち, 配列の説明と選び方を作る関数

    Parameters
    ----------
    sides: list[dict]
        入力と, あれば正解の説明 (describe_side)
    chosen: dict
        選び方の記録. candidates (選べる配列), absent (設定にあるが無い
        正解の名前), form (.npz, .npy, folder のどれか) と, フォルダなら
        files (入力のファイルの数), places (正解の表のうち, 配列のファイル
        の場所を書いた列), folders (組にした, 決まった名前でないフォルダ),
        labeled (フォルダの名前を列に入れたか), frames (時刻ごとに分けたとき
        の, ファイルの数と時刻の数の幅. 分けなければ None), 1 つのファイルなら
        choose_arrays の残りの項目. 1 つのファイルとまとめた配列なら, skipped
        (型のため読まなかった配列)

    Returns
    ----------
    source: dict
        arrays (dataset.yaml にそのまま書く input と target. 正解が
        無ければ target は None) と, array_choice (画面の気付きと, 直し方の
        文に使う選び方の記録)
    """
    source = {
        "arrays": {
            "input": sides[0],
            "target": sides[1] if len(sides) > 1 else None,
        },
        "array_choice": {
            key: value for key, value in chosen.items()
            if key not in ("input", "target")
        },
    }

    return source


def named_options(source: dict, value: Optional[str] = None) -> dict:
    """
    書き出しの記録に残す読み込みの設定を, 決まった配列の名前を足して返す
    関数

    推論は, 記録の設定で新しいファイルを読む. 推定した名前を残さないと,
    配列の並びの違うファイルで入力と正解が黙って入れ替わる

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)
    value: Optional[str] = None
        1 件に 1 つの値を正解にして書き出したときの, 目的の列

    Returns
    ----------
    options: dict
        選んだ設定に, input と target (フォルダは target だけ. 組として読んだ
        フォルダは両方) を足したもの. 推定したチャンネルの軸は足さない (チャンネ
        ルの位置が学習と違うファイルも読めるように. 正解の形から決めた軸は, 入力
        だけのファイルからは推定できないので, 推論では arrays の channel_axis で
        そろえる). 長さをそろえて読んだら, その長さと軸も足す
    """
    from ml_eda.lengths import kept_lengths
    from ml_eda.stacked import STACKED_WAY

    # フォルダの入力は, 組として読んだとき (種類の名前) のほかは, 置き方で決まる
    keys = ("target",) if source.get("root") and (
        source.get("array_kinds") is None
    ) else ("input", "target")
    arrays = source.get("arrays") or {}
    choice = source.get("array_choice") or {}
    options = {
        # 全ての件で同じ値の座標を正解に選ばなかったことも残す (値を比べられない, 1
        # 件だけの新しいデータで, 座標を正解と推定しないように)
        **({"target": NO_TARGET} if (
            (source.get("array_kinds") or {}).get("same")
            and not arrays.get("target") and not choice.get("single")
        ) else {}),
        **(source.get("options") or {}),
        **{key: arrays[key]["name"] for key in keys if arrays.get(key)},
        # 値の正解の名前も残す (正解の無い新しいファイルで, 使っていない
        # 配列を正解と推定しないように)
        **({} if value is None else {"target": value}),
        # 時刻ごとに分けて学んだら, 新しいファイルも形によらず分ける
        **({FRAMES_OPTION: True} if choice.get("frames") else {}),
        # 設定を選ばずにまとめた配列と分かったときも, 同じ読み方を残す (正解の無い
        # 新しいデータのファイルは 1 つだけで, 形からは見分けられない)
        **({"folders": STACKED_WAY} if choice.get("stacked") else {}),
        # 新しいデータも同じ長さにそろえる
        **kept_lengths(source),
    }

    return options


def place_columns(table: pd.DataFrame) -> list[str]:
    """
    正解の表のうち, 配列のファイルの場所を書いた列を返す関数

    Parameters
    ----------
    table: pd.DataFrame
        正解の表 (全ての列は文字)

    Returns
    ----------
    columns: list[str]
        file_name の他で, 自分を指さない値が 1 つ以上あり, 空でない値が
        全て .npy で終わる列 (表の列の順)
    """
    # 正解の音声の列と同じ見分け方
    columns = []
    for name in table.columns:
        if name == METADATA_FILE:
            continue
        given = [key for key in map(metadata_key, table[name]) if key]
        if any(pointed_keys(table, name)) and all(
            Path(key).suffix.lower() in (*ARRAY_EXTENSIONS, NPZ_SUFFIX)
            for key in given
        ):
            columns.append(str(name))

    return columns


def folder_files(root: Path, name: str) -> dict[str, Path]:
    """
    入力か正解のフォルダの配列のファイルを, 組にする名前で並べる関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    name: str
        フォルダの名前 (inputs か targets)

    Returns
    ----------
    files: dict[str, Path]
        フォルダからの場所 (拡張子を含む) からファイル (無ければ空)
    """
    # 下のフォルダ (計算の条件ごとなど) も同じ場所どうしを組にする
    folder = root / name
    files = {
        metadata_key(file.relative_to(folder).as_posix()): file
        for file in (
            array_paths(folder) if folder.is_dir() else []
        )
    }

    return files


def array_files(root: Path) -> list[Path]:
    """
    1 件ずつ読む配列のファイルを並べる関数

    Parameters
    ----------
    root: Path
        読むディレクトリ

    Returns
    ----------
    files: list[Path]
        2 階層までの .npy. 無ければ, 学習用とテスト用のフォルダの下をさらに分けた
        もの (train/run_001/force.npy) なども読めるように, 画像と同じ深さまで
    """
    files = array_paths(root) or array_paths(root, IMAGE_LEVELS)

    return files


def split_sides(
    root: Path
) -> Optional[tuple[dict[str, Path], dict[str, Path], tuple[str, str]]]:
    """
    学習用とテスト用のフォルダの下にある, 入力と正解のフォルダの中身を返す関数

    Parameters
    ----------
    root: Path
        読むディレクトリ (train/inputs/0001.npy と train/targets/0001.npy などを
        持つ)

    Returns
    ----------
    sides: Optional[tuple[dict[str, Path], dict[str, Path], tuple[str, str]]]
        入力と正解の, 組にする名前 (学習用やテスト用のフォルダの名前から始まる)
        からファイルへの辞書と, フォルダの名前. 名前の決まりは side_folders と同
        じ. 学習用とテスト用のほかのフォルダに配列があるか, 入力と正解のフォルダ
        が決まらなければ None
    """
    held: dict[str, dict[str, Path]] = {}
    for file in array_paths(root, IMAGE_LEVELS):
        parts = file.relative_to(root).parts
        if len(parts) < 3 or parts[0].lower() not in SPLIT_NAMES:
            return None
        key = metadata_key("/".join((parts[0], *parts[2:])))
        held.setdefault(parts[1], {})[key] = file
    first = pick_named([*held], INPUT_FOLDERS)
    second = pick_named([*held], TARGET_FOLDERS)
    if first is None or second is None or (
        (first, second) != (INPUT_FOLDER, TARGET_FOLDER)
        and ({*held} != {first, second}
             or not held[first].keys() & held[second].keys())
    ):
        return None
    sides = (held[first], held[second], (first, second))

    return sides


def side_folders(root: Path) -> tuple[str, str]:
    """
    入力と正解のフォルダの名前を, 組にできる名前から決める関数

    Parameters
    ----------
    root: Path
        読むディレクトリ

    Returns
    ----------
    names: tuple[str, str]
        入力と正解のフォルダの名前. inputs と targets の他の名前 (input と
        output など) は, 配列がその 2 つのフォルダにだけあり, 同じ名前の
        ファイルが 1 つでもあるときに使う
    """
    usual = (INPUT_FOLDER, TARGET_FOLDER)
    folders = [entry.name for entry in scan_dir(str(root))
               if entry_is_dir(entry)]
    first = pick_named(folders, INPUT_FOLDERS)
    second = pick_named(folders, TARGET_FOLDERS)
    if first is None or second is None or (first, second) == usual:
        return usual

    # 他にも配列のフォルダがあれば, 座標ごと (x, y, z) などかもしれない.
    # folder_files と同じ深さまで探す
    held = {file.relative_to(root).parts[0]
            for file in array_paths(root, 3)}
    if held != {first, second} or not (
        folder_files(root, first).keys() & folder_files(root, second).keys()
    ):
        return usual

    return first, second


def split_names(places: list[str]) -> list[str]:
    """
    直下が学習用とテスト用のフォルダだけなら, その名前を返す関数

    Parameters
    ----------
    places: list[str]
        読むディレクトリからのファイルの場所

    Returns
    ----------
    names: list[str]
        フォルダの名前 (名前の順. ほかのフォルダか, フォルダに入っていないファイル
        があれば空)
    """
    names = sorted({place.partition("/")[0] for place in places})
    names = names if all("/" in place for place in places) and all(
        name.lower() in SPLIT_NAMES for name in names
    ) else []

    return names


def shared_folders(places: list[str]) -> tuple[list[str], int]:
    """
    同じ名前のファイルがどれにもある, 組かもしれないフォルダを返す関数

    Parameters
    ----------
    places: list[str]
        読むディレクトリからのファイルの場所

    Returns
    ----------
    shared: tuple[list[str], int]
        フォルダの名前 (名前の順) と, 同じ名前のファイルの数 (フォルダに
        入っていないファイルがあるか, フォルダが 1 つか多すぎるか, 同じ
        名前のファイルが無ければ空と 0)
    """
    # 直下のフォルダごとの, その下の場所. 学習用とテスト用に分けてあれば, その下の
    # フォルダごと
    held: dict[str, set] = {}
    divided = len(split_names(places)) > 0
    for place in places:
        split, _, rest = place.partition("/") if divided else ("", "", place)
        folder, _, rest = rest.partition("/")
        rest = f"{split}/{rest}" if divided and rest else rest
        held.setdefault(folder if rest else "", set()).add(rest)
    count = len(set.intersection(*held.values())) if held else 0
    if "" in held or not 2 <= len(held) <= PAIR_LIMIT or not count:
        return [], 0

    return sorted(held), count


def pair_advice(folders: list[str]) -> str:
    """
    フォルダを組として読むための, 名前の変え方の文を返す関数

    Parameters
    ----------
    folders: list[str]
        shared_folders のフォルダ

    Returns
    ----------
    advice: str
        直し方
    """
    # どちらが入力かは決められないので, 両方の名前を言う
    named = "".join(f"「{name}」" for name in folders)
    advice = (
        f"フォルダ{named}が入力と正解の組なら、入力のフォルダの名前を "
        f"{INPUT_FOLDER}、正解のフォルダの名前を {TARGET_FOLDER} に変えて"
        "から、選び直してください。"
    )

    return advice


def table_places(table: Path) -> tuple[set[str], set[str]]:
    """
    正解の表に書いた, 件の場所と正解の配列の場所を返す関数

    Parameters
    ----------
    table: Path
        正解の表 (metadata.csv)

    Returns
    ----------
    places: tuple[set[str], set[str]]
        列 file_name の値と, 正解の配列の場所の列の値 (表が無いか, 読め
        なければどちらも空)
    """
    # 読めない表でも判定は続け, 読み込みで理由 (file_name の列が無いなど) を
    # 伝える
    if not table.is_file():
        return set(), set()
    try:
        frame = read_metadata(table, "array")
    except ValueError:
        return set(), set()
    listed = {key for key in map(metadata_key, frame[METADATA_FILE]) if key}
    pointed = {
        key for name in place_columns(frame)
        for key in pointed_keys(frame, name)
    }
    places = (listed, pointed)

    return places


def sniff_array_folder(path: Path) -> float:
    """
    1 件 1 ファイルの配列を集めたディレクトリとして読めるかの確率を返す
    関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    score: float
        確率
    """
    # 決めた置き方 (配列が半分以上の inputs のフォルダか, 正解の配列の場所を
    # 書いた正解の表) なら高く. 他は, 配列が半分以上のフォルダだけを低く
    # (点群や画像の読み込みがあればそちらを使うため)
    if not path.is_dir():
        return 0.0
    folder = side_folders(path)[0]
    inside = folder_files(path, folder)
    files = {
        metadata_key(item_place(file.relative_to(path).as_posix()))
        for file in array_files(path)
    }
    if not inside and not files:
        return 0.0

    # 1 つだけの .npz は, 先頭の軸に件を並べた 1 つのファイルとして読むものなので,
    # フォルダでは読まない. 関係の無い .npz の集まりも, 件の並びではない
    packs = [key for key in files if key.lower().endswith(NPZ_SUFFIX)]
    if packs and (len(packs) < LEAST_ITEMS or packs_problem(path)):
        return 0.0

    # 件の場所が画像か音声だけの表なら, 隣の配列 (深度など) は件ではない
    listed, pointed = table_places(path / METADATA_TABLE)
    media = (*IMAGE_EXTENSIONS, *AUDIO_EXTENSIONS)
    if listed and all(key.lower().endswith(media) for key in listed):
        return 0.0
    if inside and len(inside) > 0.5 * count_files(path / folder):
        return 0.85
    sides = None if inside or listed else split_sides(path)
    if sides is not None and (
        len(sides[0]) + len(sides[1]) > 0.5 * count_files(path)
    ):
        return 0.85

    # 表の列が指す配列は入力にならない
    rows = {key for key in listed if key.lower().endswith(ARRAY_EXTENSIONS)}
    if pointed and rows - pointed and files - pointed:
        return 0.85
    inputs = files - pointed
    others = count_files(path, noted=False) - len(files & pointed)
    score = 0.4 if inputs and len(inputs) >= 0.5 * others else 0.0

    return score


def pair_folders(
    inputs: dict[str, Path], targets: dict[str, Path],
    folders: tuple[str, str], splits: bool = False
) -> list[Optional[Path]]:
    """
    入力のフォルダと正解のフォルダの, 同じ名前のファイルを組にする関数

    Parameters
    ----------
    inputs: dict[str, Path]
        入力の folder_files
    targets: dict[str, Path]
        正解の folder_files
    folders: tuple[str, str]
        入力と正解のフォルダの名前
    splits: bool = False
        学習用とテスト用のフォルダに分けてあるか (split_sides)

    Returns
    ----------
    paired: list[Optional[Path]]
        入力の順の正解のファイル. 分けてあれば, 正解のフォルダの無い側 (答えを配
        らないテスト用など) の件では None

    Raises
    ----------
    ValueError
        片方にしか無いファイルがある場合
    """
    # 片方だけの件は, 除かずに名前を挙げて止める (件数の違いは, 保存の
    # 失敗か名前の付け間違いのことが多いため)
    given = {name.partition("/")[0] for name in targets} if splits else None
    alone = [
        (f"{folders[1]} に組の無い入力",
         [name for name in inputs if name not in targets
          and (given is None or name.partition("/")[0] in given)]),
        (f"{folders[0]} に組の無い正解",
         [name for name in targets if name not in inputs]),
    ]
    found = "、".join(
        f"{label}が {len(names)} 件 (例: {named_examples(names)})"
        for label, names in alone if names
    )
    if found:
        raise ValueError(
            f"入力と正解のファイルが対応しません。{found} あります。同じ件は "
            f"{folders[0]} と {folders[1]} に同じファイル名で置き、組の無い"
            "ファイルは除いてから、選び直してください。"
        )
    paired = [targets.get(name) for name in inputs]

    return paired


def pair_table(
    root: Path, table: pd.DataFrame, column: str, inputs: list[Path],
    places: dict[str, Path]
) -> list[Path]:
    """
    正解の表の列が指すファイルを, 入力と組にする関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    table: pd.DataFrame
        正解の表
    column: str
        正解の配列の場所の列
    inputs: list[Path]
        入力のファイル
    places: dict[str, Path]
        読むディレクトリからの場所から配列のファイル

    Returns
    ----------
    paired: list[Path]
        入力の順の正解のファイル

    Raises
    ----------
    ValueError
        入力の行か正解の場所が表に無いか, 正解のファイルが無い場合
    """
    # 表の行から, 入力の場所ごとの正解の場所を引く
    pointed = dict(zip(
        map(metadata_key, table[METADATA_FILE]), pointed_keys(table, column)
    ))
    keys = [metadata_key(file.relative_to(root).as_posix())
            for file in inputs]
    alone = [key for key in keys if pointed.get(key) not in places]
    if alone:
        raise ValueError(
            f"正解の表 {METADATA_TABLE} の列 {column} から正解の配列が"
            f"見つからない入力が {len(alone)} 件あります (例: "
            f"{named_examples(alone)})。列 {METADATA_FILE} に入力の場所 "
            f"({INPUT_FOLDER}/0001.npy など)、列 {column} に正解の場所 "
            f"({TARGET_FOLDER}/0001.npy など) を、選んだフォルダからの場所で"
            "書いてください。正解の無い入力は、ファイルをフォルダから除いて"
            "ください。"
        )
    paired = [places[pointed[key]] for key in keys]

    return paired


def with_items(root: Path, options: dict) -> dict:
    """
    1 件を 1 つの .npz に入れて並べたフォルダなら, 組として読む設定にして返す関数

    1 つの .npz の配列を別々の件にする読み方は無いので, 選んでいなくても組にする

    Parameters
    ----------
    root: Path
        読むディレクトリ
    options: dict
        読み込みの設定 (folders, input, target)

    Returns
    ----------
    chosen: dict
        読み込みの設定 (.npz の中に 2 つ以上の配列があれば folders を組にしたもの.
        inputs と targets のフォルダに .npy があるか, 組かまとめた配列を選んでいれ
        ば変えない)
    """
    if options.get("folders") not in (None, "", "class"):
        return options
    placed = folder_files(root, side_folders(root)[0]).values()
    if any(file.suffix.lower() in ARRAY_EXTENSIONS for file in placed):
        return options
    paths = array_paths(root, IMAGE_LEVELS, (
        options.get("input"), options.get("target")
    ))
    chosen = {**options, "folders": "pair"} if npz_groups(
        [file.relative_to(root).as_posix() for file in paths]
    ) else options

    return chosen


def kinds_pairs(
    root: Path, table: Optional[pd.DataFrame], options: dict,
    file: Optional[Path] = None
) -> dict:
    """
    ディレクトリの配列のファイルを, 1 件に 2 種類以上の配列がそろう組にする関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    table: Optional[pd.DataFrame]
        正解の表 (無ければ None)
    options: dict
        読み込みの設定 (folders, input, target)
    file: Optional[Path] = None
        1 件だけを読むときの .npz のファイル (None ならディレクトリの全て)

    Returns
    ----------
    pairs: dict
        folder_pairs と同じ項目に, kinds (choose_kinds の結果) を足したもの.
        files の正解は, 無い件では None. candidates は種類の名前. single は, 正解に
        した 1 件に 1 つの値の種類か, 設定で選んだ, 正解の表の 1 件に 1 つの値の列
        か, フォルダの名前の列

    Raises
    ----------
    ValueError
        配列のファイルが無い場合と, choose_kinds が止める場合
    """
    # 種類の部品は, この部品を使う側なので使うときに読む
    from ml_eda.arraykinds import choose_kinds, kind_paths
    from ml_eda.arrayvalues import value_kind
    from ml_eda.filepairs import pair_labels

    chosen = {"folders": options.get("folders"), "input": options.get("input"),
              "target": options.get("target")}
    base = link_base(root, options) if file is None else None
    every = kind_paths(root, chosen, base) if file is None else (
        array_paths(file, each=True)
    )
    if not every:
        raise ValueError(f"{root.name} に配列 (.npy) がありません。")
    places = [path.relative_to(root).as_posix() for path in every]
    if npz_groups(places):
        # 中の配列を 1 つも並べられない .npz は, 件が黙って減らないように止める
        for path, place in zip(every, places):
            if path.suffix.lower() == NPZ_SUFFIX and path.is_file():
                placed_header(path, place, base)
    columns = place_columns(table) if table is not None else []
    values = [] if table is None else [
        str(name) for name in table.columns
        if name != METADATA_FILE and name not in columns
    ]
    given = options.get("target") or None
    if given is not None and given not in values:
        given = value_kind(given, places)
    kinds = choose_kinds(root, places, {**chosen, "target": given}, base)
    inputs = [root / place for place in kinds.parts.places]
    labels = None if (
        table is not None and FOLDER_COLUMN in table.columns
    ) else pair_labels(root, inputs, kinds.parts, splits=True)
    if labels and npz_groups(places) and len({*labels}) == len(labels):
        # run_000/data.npz の run_000 は, クラスではなく件の名前
        labels = None
    single = kinds.single or (given if kinds.target is None and (
        given in values or labels and given == FOLDER_COLUMN
    ) else None)

    # 1 件に 1 つの値は表の列なので, 選べる配列に入れるのは, 入力のほかに配列が無い
    # か, 全ての件で同じ値の座標しか無いときだけ (.npz と同じ. 条件の数を入力に選べ
    # るように)
    usable = [name for name in kinds.names if name not in kinds.values]
    if len({*usable} - {*kinds.same}) < 2:
        usable = kinds.names
    pairs = {
        "files": [inputs], "names": [kinds.parts.main], "column": None,
        "candidates": usable, "single": single, "places": columns,
        "absent": None if given in (single, kinds.target) else (
            options["target"]
        ),
        "capped": len(every) >= MAX_FILES, "folders": None,
        "labels": labels, "inside": None, "kinds": kinds,
    }
    if kinds.target is not None:
        pairs["files"].append([
            None if place is None else root / place for place in kinds.truths
        ])
        pairs["names"].append(kinds.target)

    return pairs


def folder_pairs(
    root: Path, table: Optional[pd.DataFrame], options: dict
) -> dict:
    """
    ディレクトリの配列のファイルを, 入力と正解の組にする関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    table: Optional[pd.DataFrame]
        正解の表 (無ければ None)
    options: dict
        読み込みの設定 (target. folders で組を選んでいれば, kinds_pairs で読む)

    Returns
    ----------
    pairs: dict
        files (入力と, あれば正解のファイルの並び), names (入力と, あれば
        正解の名前), column (正解に使った表の列. 使わなければ None),
        candidates (正解に選べる表の列と, あれば targets のフォルダ),
        absent (設定にあるが選べない名前), single (設定か名前で決めた,
        1 件に 1 つの値の正解の列), places (配列のファイルの場所を書いた
        表の列), capped (読むファイルの数の上限に達したか), folders (組に
        した, inputs と targets の他の名前のフォルダ. 無ければ None),
        labels (入力ごとのフォルダの名前. 計算やクラスごとのフォルダでない
        か, 表に同じ名前の列があれば None), inside (入力のフォルダの名前. 無
        ければ None)

    Raises
    ----------
    ValueError
        入力のファイルが無い場合, 組にできない場合, 全ての件をまとめた配列を置
        いた場合 (x.npy と y.npy など)
    """
    # 組の部品は, この部品を使う側なので使うときに読む
    from ml_eda.filepairs import folder_way
    from ml_eda.stacked import STACKED_WAY, with_stacked

    way = folder_way(options.get("folders"), (STACKED_WAY,))
    options = with_items(root, options)
    way = options.get("folders") or way
    if way == STACKED_WAY or with_stacked(root, options) != options:
        # まとめた配列は stacked_pairs が読む. 1 つのファイルを 1 件とする組にする
        # と, 学習用とテスト用の件の数の違いを, 時刻の数の違う計算と取り違える
        raise ValueError(
            f"{root.name} は、全ての件をまとめた配列を置いたフォルダに見えま"
            f"す。{USE_STACKED}"
        )
    if way != "class":
        return kinds_pairs(root, table, options)

    # 表の列が指すファイルは正解の候補なので, 入力の件にしない
    every = array_files(root)
    places = {metadata_key(file.relative_to(root).as_posix()): file
              for file in every}
    columns = place_columns(table) if table is not None else []
    pointed = {
        key for name in columns for key in pointed_keys(table, name)
    }
    folders = (INPUT_FOLDER, TARGET_FOLDER) if columns else (
        side_folders(root)
    )
    inside = folder_files(root, folders[0])
    targets = folder_files(root, folders[1])
    divided = None if inside or columns else split_sides(root)
    if divided is not None:
        inside, targets, folders = divided
    elif not inside and not columns:
        check_stacked(root, every)
    taken = set(targets.values())
    inputs = {
        key: file for key, file in (inside or places).items()
        if file not in taken
        and metadata_key(file.relative_to(root).as_posix()) not in pointed
    }
    if not inputs:
        raise ValueError(
            f"{root.name} に入力の配列 (.npy) がありません。{SPLIT_FOLDERS}"
            "から、選び直してください。"
        )

    # 正解は設定の列, 名前の合う列, 1 つだけの列, targets のフォルダの順.
    # フォルダは, 設定でその名前を選んだか, 表に正解の列が無いときだけ. 1 件に 1 つ
    # の値の正解では, 書き出したデータセットの設定にフォルダの名前 (y など) が残る
    given = options.get("target") or None
    foldered = bool(inside and targets) and (
        given == TARGET_FOLDER or (given is None and not columns)
        or given == folders[1] and (table is None or given not in table)
    )
    column = given if given in columns else None
    if given is None:
        column = pick_named(columns, TARGET_NAMES) or (
            columns[0] if len(columns) == 1 else None
        )

    # 正解の配列を使わなければ, 値の列から. 名前の決まりは .npz と同じ.
    # 場所の列が 2 つ以上あって決められないときは, 配列を予測する課題かも
    # しれないので, 名前では選ばない
    values = [] if table is None or foldered or column is not None else [
        str(name) for name in table.columns
        if name != METADATA_FILE and name not in columns
    ]
    single = given if given in values else None
    if given is None and not columns:
        single = pick_named(values, SINGLE_NAMES)

    # 計算やクラスごとのフォルダの名前. 表に同じ名前の列があれば, 書いた値を
    # 使う. 正解にするのは, 選んだときと, ほかに選べるものが無いときだけ
    # (1 つのフォルダに 1 件ずつなら, 件の番号とみて選ばない)
    labels = None if (
        table is not None and FOLDER_COLUMN in table.columns
    ) else labels_of(root, list(inputs.values()), splits=True)
    if labels and not foldered and column is None and (
        given == FOLDER_COLUMN
        or (given is None and not columns and not values
            and len(set(labels)) < len(labels))
    ):
        single = FOLDER_COLUMN
    pairs: dict = {
        "files": [list(inputs.values())],
        "names": [INPUT_FOLDER if inside else INPUT_LABEL],
        "column": column,
        "candidates": columns + (
            [TARGET_FOLDER] if inside and targets else []
        ),
        "absent": None if foldered or given in (column, single) else given,
        "single": single, "places": columns,
        "capped": MAX_FILES <= (
            max(len(inside), len(targets)) if inside else len(every)
        ),
        "folders": list(folders) if foldered and tuple(
            name.lower() for name in folders
        ) != (INPUT_FOLDER, TARGET_FOLDER) else None,
        "labels": labels, "inside": folders[0] if inside else None,
    }
    if column is not None:
        pairs["files"].append(pair_table(
            root, table, column, pairs["files"][0], places
        ))
        pairs["names"].append(column)
    elif foldered:
        pairs["files"].append(pair_folders(
            inputs, targets, folders, divided is not None
        ))
        pairs["names"].append(TARGET_FOLDER)

    return pairs


def check_stacked(root: Path, files: list[Path]) -> None:
    """
    全ての件を入れた x.npy と y.npy を置いたフォルダを, 直し方を添えて
    止める関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    files: list[Path]
        中の配列のファイル

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        直下に, 入力の名前と正解の名前のファイルの両方がある場合
    """
    # 1 件 1 ファイルとして読むと, 正解が入力の件に混ざる
    names = [file.stem for file in files if file.parent == root]
    found = [pick_named(names, known) for known in (INPUT_NAMES, TARGET_NAMES)]
    if None in found:
        return
    if len(files) > 2 * len(names):
        # 計算の結果の横に置いた座標. 種類の部品は, この部品を使う側なので使うとき
        # に読む
        from ml_eda.arraykinds import guess_kinds, kinds_advice

        advice = kinds_advice(guess_kinds(root))
        if advice:
            raise ValueError(
                f"{root.name} の {found[0]}.npy と {found[1]}.npy は、ほかの配列"
                f"とは別の、全ての件に共通の配列に見えます。{advice}"
            )
    raise ValueError(
        f"{root.name} の {found[0]}.npy と {found[1]}.npy は、全ての件を"
        f"まとめた入力と正解の配列に見えます。{USE_STACKED}1 件を 1 つの"
        f"ファイルにする場合は、{SPLIT_FOLDERS}ください。"
    )


def placed_header(
    file: Path, place: str, base: Optional[Path]
) -> tuple[tuple, np.dtype]:
    """
    フォルダの中の配列のファイルの形と型を, 中身を読まずに返す関数

    Parameters
    ----------
    file: Path
        .npy のファイル
    place: str
        読むディレクトリからの場所 (エラーの文に書く名前)
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    header: tuple[tuple, np.dtype]
        形と型

    Raises
    ----------
    ValueError
        外を指すリンクか, 読めないファイルの場合
    """
    check_inside(base, file, place)
    try:
        header = array_header(file)
    except (ValueError, OSError, EOFError) as error:
        raise ValueError(
            f"{place} を読めません ({error_reason(error).removesuffix('。')})。"
        ) from error

    return header


def file_forms(
    files: list[Path], places: list[str], base: Optional[Path]
) -> list[tuple[tuple, str]]:
    """
    配列のファイルごとの形と, 複素数かを, 中身を読まずに返す関数

    Parameters
    ----------
    files: list[Path]
        .npy のファイル
    places: list[str]
        読むディレクトリからの場所 (エラーの文に書く件の名前)
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    forms: list[tuple[tuple, str]]
        元の軸の並びの形 (1 つの数だけのファイルは (1,)) と, 複素数か実数

    Raises
    ----------
    ValueError
        外を指すリンク, 読めないファイル, 数値でない配列がある場合
    """
    # 頭だけを読み, 型と形の確認
    forms = []
    for file, place in zip(files, places):
        shape, dtype = placed_header(file, place, base)
        reason = dtype_reason(dtype)
        if reason is not None:
            raise ValueError(f"{place} は{reason}")
        forms.append((shape or (1,),
                      "複素数" if dtype.kind == "c" else "実数"))

    return forms


def frame_counts(
    forms: list[list[tuple]], places: list[list[str]], options: dict
) -> Optional[list[int]]:
    """
    1 つのファイルに時刻の順に並べた配列を, 時刻ごとの件に分けるかを決める関数

    Parameters
    ----------
    forms: list[list[tuple]]
        入力と, あれば正解の file_forms
    places: list[list[str]]
        入力と, あれば正解の, ファイルの場所
    options: dict
        読み込みの設定 (split_frames)

    Returns
    ----------
    counts: Optional[list[int]]
        ファイルごとの時刻の数 (先頭の軸の長さ. 分けなければ None). 設定が
        無ければ, 軸が多くて 1 件としては読めないファイルだけを分ける

    Raises
    ----------
    ValueError
        設定の値が読めない場合, 分けるのに, 入力と正解の時刻の数が違う組か,
        時刻が 1 つも無いファイルがある場合
    """
    # 今まで読めた形は, 設定で選んだときだけ分ける (立体なのか, 時刻ごとの
    # 平面なのかは, 形だけでは決まらない)
    given = options.get("split_frames")
    sides = [[shape for shape, _ in side] for side in forms]
    counts = [[shape[0] for shape in side] for side in sides]
    many = [all(len(shape) > SPACE_LIMIT + 1 for shape in side)
            for side in sides]
    deep = all(many) or (
        any(many) and all(side == counts[0] for side in counts)
    )
    if not (deep if given in (None, "") else
            option_flag(options, "split_frames", False)):
        return None

    # 時刻が対応しないまま組にすると, 違う時刻の正解を学んでしまう
    how = (f"先頭の軸が時刻でなければ、読み込みの設定の"
           f"「{OPTION_NAMES[FRAMES_OPTION]}」を false にしてください。")
    empty = [place for place, count in zip(places[0], counts[0]) if not count]
    if empty:
        raise ValueError(
            f"先頭の軸の長さが 0 の配列が {len(empty)} 件あります (例: "
            f"{named_examples(empty)})。時刻が 1 つ以上ある配列を保存し直して"
            f"ください。{how}"
        )
    odd = [
        f"{first} は {one}、{second} は {other}" for first, second, one, other
        in zip(places[0], places[-1], counts[0], counts[-1]) if one != other
    ]
    if odd:
        raise ValueError(
            f"入力と正解で、時刻の数 (先頭の軸の長さ) の違う組が {len(odd)} "
            f"組あります (例: {odd[0]})。同じ時刻を同じ順に並べて保存し直して"
            f"ください。{how}"
        )

    return counts[0]


def beside_inputs(
    inputs: list[tuple[tuple, str]], forms: list[tuple[tuple, str]],
    places: list[str], kept: list[int]
) -> tuple[list[tuple[tuple, str]], list[str]]:
    """
    正解の無い件を埋めて, 正解の形と場所を入力と同じ並びにする関数

    Parameters
    ----------
    inputs: list[tuple[tuple, str]]
        入力の file_forms
    forms: list[tuple[tuple, str]]
        ある正解だけの file_forms
    places: list[str]
        ある正解だけの場所
    kept: list[int]
        正解のある件の番号

    Returns
    ----------
    side: tuple[list[tuple[tuple, str]], list[str]]
        件ごとの形と場所 (無い件の時刻の数は入力と同じとみなし, 場所は空)
    """
    held = dict(zip(kept, zip(forms, places)))
    rest, kind = forms[0]
    full = [held.get(index, (((shape[0], *rest[1:]), kind), ""))
            for index, (shape, _) in enumerate(inputs)]
    side = ([form for form, _ in full], [place for _, place in full])

    return side


def common_file_form(
    forms: list[tuple[tuple, str]], places: list[str], framed: bool = False,
    root: Optional[Path] = None, name: Optional[str] = None
) -> tuple[tuple, bool]:
    """
    1 件の配列の形と, 複素数かを, 全ての件で同じことを確かめて返す関数

    Parameters
    ----------
    forms: list[tuple[tuple, str]]
        file_forms の結果
    places: list[str]
        読むディレクトリからの場所 (エラーの文に書く件の名前)
    framed: bool = False
        時刻ごとに分けるか (先頭の軸を除いた形を比べる)
    root: Optional[Path] = None
        1 つのファイルを 1 件として読むディレクトリ (エラーの文に, 1 件に 2 種類以
        上の配列を使う読み方を書く. 組として読むときは None)
    name: Optional[str] = None
        長さをそろえる設定に書く配列の名前 (配列が 1 種類だけなら None)

    Returns
    ----------
    form: tuple[tuple, bool]
        元の軸の並びの 1 件の形と, 複素数の配列か

    Raises
    ----------
    ValueError
        形の違う件か, 複素数と実数の混ざった件がある場合
    """
    kinds = [kind for _, kind in forms]
    shapes = [(shape[1:] or (1,)) if framed else shape for shape, _ in forms]

    # 最も多い形と違う件を挙げる (先頭の件だけが違うときも, その件を
    # 挙げるため)
    common = Counter(shapes).most_common(1)[0][0]
    odd = [f"{place} {shape}" for place, shape in zip(places, shapes)
           if shape != common]
    if odd:
        packed = (
            f"全ての件を 1 つのファイルにまとめた配列なら、{USE_STACKED}"
            if len(places) <= STACKED_FILES and not any(
                "/" in place for place in places
            ) else ""
        )
        if not framed and len({shape[1:] for shape in shapes}) == 1 and (
            len(common) > 1
        ):
            # 計算ごとに時刻の数が違うとき
            packed = (
                "先頭の軸の長さだけが違います。先頭の軸が時刻なら、読み込みの"
                f"設定の「{OPTION_NAMES[FRAMES_OPTION]}」を true にして"
                "ください。"
            )
        # 種類と長さの部品は, この部品を使う側なので使うときに読む
        from ml_eda.arraykinds import guess_kinds, kinds_advice
        from ml_eda.lengths import AUTO_AXES, uneven_advice

        shared, _ = shared_folders(places)
        guess = None if root is None or shared else guess_kinds(root)
        paired = pair_advice(shared) if shared else kinds_advice(guess)
        fix = "同じ大きさに切り出すか、そろえて保存し直してください。"
        even = "" if framed else uneven_advice(shapes, name)
        if even and len(common) <= AUTO_AXES:
            advice = f"{paired}{even}"
        elif (guess or {}).get("unsure"):
            advice = f"1 つのファイルが 1 件なら、{fix}{even}{paired}"
        else:
            other = "組でなければ、" if paired else ""
            advice = f"{paired}{other}{fix}{even}"
        raise ValueError(
            f"件ごとに大きさが違います。{'時刻の軸を除いて、' if framed else ''}"
            f"最も多い形 {common} と違う件が "
            f"{len(odd)} 件あります (例: {named_examples(odd)})。{advice}{packed}"
        )

    # 実数の件を複素数とみなすと, 位相が全て 0 の件を黙って作ってしまう
    usual = Counter(kinds).most_common(1)[0][0]
    mixed = [f"{place} は{kind}" for place, kind in zip(places, kinds)
             if kind != usual]
    if mixed:
        # 種類の部品は, この部品を使う側なので使うときに読む
        from ml_eda.arraykinds import mixed_advice

        raise ValueError(
            f"複素数の件と実数の件が混ざっています。{usual}でない件が "
            f"{len(mixed)} 件あります (例: {named_examples(mixed)})。"
            f"{mixed_advice(root, places, kinds)}"
        )
    form = (common, usual == "複素数")

    return form


def file_stats(
    files: list[Path], places: list[str], counts: Optional[list[int]] = None
) -> Iterator[tuple[float, float, float]]:
    """
    件ごとの最小, 最大, 平均を順に返す関数

    Parameters
    ----------
    files: list[Path]
        .npy のファイル
    places: list[str]
        読むディレクトリからの場所
    counts: Optional[list[int]] = None
        時刻ごとに分けるときの, ファイルごとの時刻の数

    Returns
    ----------
    stats: Iterator[tuple[float, float, float]]
        最小, 最大, 平均 (複素数は大きさの値)

    Raises
    ----------
    ValueError
        中身を読めない場合 (途中で切れたファイルなど)
    """
    # 長い計算もメモリに載るように, 時刻ごとに読む
    items = [
        (file, place, index) for number, (file, place) in enumerate(zip(
            files, places
        )) for index in ([None] if counts is None else range(counts[number]))
    ]
    opened, held = None, np.empty(0)
    for file, place, index in items:
        try:
            if index is None:
                array = read_array(file)
            else:
                # 1 つのファイルの件を続けて読む間は, 開き直さない
                held = held if file == opened else open_array(file)
                opened = file
                array = np.atleast_1d(to_float(np.array(held[index])))
        except (ValueError, OSError, EOFError) as error:
            raise ValueError(
                f"{place} を読めません "
                f"({error_reason(error).removesuffix('。')})。"
            ) from error
        if np.iscomplexobj(array):
            array = magnitude(array)
        yield (float(array.min()), float(array.max()),
               float(array.mean(dtype=np.float64)))


def load_array_folder(path: Path, **options: Any) -> Data:
    """
    1 件 1 ファイルの配列 (.npy) を集めたディレクトリを読む関数

    入力と正解の組は, inputs と targets (input と output などの名前でもよい.
    side_folders) のフォルダの同じファイル名か, 直下の正解の表
    (metadata.csv) の file_name と正解の場所の列で決める. 設定 folders で組を選ぶ
    と, 名前の 1 か所だけが違うファイルを 1 件にまとめる (kinds_pairs)

    Parameters
    ----------
    path: Path
        ディレクトリか, 1 件だけの .npy か .npz のファイル (フォルダで学習した
        後の推論の入力)
    **options: Any
        folders (フォルダの分け方. filepairs の FOLDER_WAYS), input (組として読む
        ときの, 入力にする種類の名前), target (正解の場所か値を書いた正解の表の
        列. 組として読むときは, 正解にする種類の名前), input_axis, target_axis
        (チャンネルの軸. none, first, last), split_frames (先頭の軸を時刻として
        分けるか. frame_counts), item_length, length_fill, length_cut (件ごとに
        長さの違う配列のそろえ方. lengths の部品), follow_links (既定 False.
        True なら外を指すリンクの先も読む)

    Returns
    ----------
    data: Data
        1 行が 1 件の数値の配列のデータ. 列は path (入力の場所), target
        (正解の場所. 正解があるときだけ. 表の列の名前によらず target に
        そろえる), label (計算やクラスごとのフォルダの名前. 分けて置いた
        ときだけ), file と frame (時刻ごとに分けたときの, 計算の名前と時刻の
        番号), 件ごとの最小, 最大, 平均と, 正解の表の残りの列
        (グループや, 1 件に 1 つの値の正解など), 組の配列の場所の列. 組として読
        んだときに正解の配列が無い件では, target は欠損. 長さをそろえたときは, 元の
        長さの列 length なども. 中身の読み方は load_array_file と同じ

    Raises
    ----------
    ValueError
        組にできないファイル, 形の違う件, 複素数と実数の混ざった件, 読めない
        配列 (オブジェクト, NaN か無限大, 大きすぎる値), 正解のファイルが
        1 つの実数だけの場合, メモリに載らない量, 設定と正解の表のエラーの場合
    """
    # 種類の部品は, この部品を使う側なので使うときに読む
    from ml_eda.arraykinds import attach_kinds, item_names, time_form
    from ml_eda.arrayvalues import Values, all_values, read_values
    from ml_eda.lengths import (
        add_length_columns, check_unused, fit_folder, fitted_forms,
        folder_sides, spatial_axes
    )
    from ml_eda.paired import free_column
    from ml_eda.stacked import (
        STACKED_WAY, attach_values, split_mark, stacked_pairs,
        with_placed_way, with_stacked
    )

    # 正解の表と組. ルートは絶対パス
    root = path.absolute()
    base, table = None, None
    options = with_placed_way(root, options)
    options = with_stacked(root, options)
    stacked = root.is_dir() and options.get("folders") == STACKED_WAY
    if stacked:
        base = link_base(root, options)
        pairs = stacked_pairs(root, options)
    elif root.is_dir():
        base = link_base(root, options)
        if (root / METADATA_TABLE).is_file():
            check_inside(base, root / METADATA_TABLE, METADATA_TABLE)
            table = read_metadata(root / METADATA_TABLE, "array")
        pairs = folder_pairs(root, table, options)
    elif root.is_file() and root.suffix.lower() == NPZ_SUFFIX:
        # 1 件を 1 つの .npz に入れたもののうちの 1 つ
        root, options = root.parent, {**options, "folders": "pair"}
        pairs = kinds_pairs(root, None, options, path.absolute())
    elif root.is_file() and root.suffix.lower() in ARRAY_EXTENSIONS:
        # 1 件 1 ファイルのうちの 1 つ
        pairs = {
            "files": [[root]], "names": [INPUT_LABEL], "column": None,
            "candidates": [], "absent": options.get("target") or None,
            "single": None, "places": [], "capped": False,
            "folders": None, "labels": None, "inside": None,
        }
        root = root.parent
    else:
        raise ValueError(
            f"{path.name} はフォルダではありません。{INPUT_FOLDER} と "
            f"{TARGET_FOLDER} を入れたフォルダを選んでください。"
        )
    # 正解のフォルダが 1 件に 1 つの値だけなら, .npz と同じく, フォルダの名前の列
    kinds, answer = pairs.get("kinds"), None
    if kinds is None and len(pairs["files"]) > 1 and pairs["column"] is None:
        answer = [None if file is None else file.relative_to(root).as_posix()
                  for file in pairs["files"][1]]
        if all_values(root, answer, base):
            name = (pairs["folders"] or (INPUT_FOLDER, TARGET_FOLDER))[1]
            pairs |= {
                "files": pairs["files"][:1], "names": pairs["names"][:1],
                "candidates": pairs["places"], "single": name
            }
        else:
            answer = None

    # 組として読んだときは, 正解の無い件もある
    kept = [[index for index, file in enumerate(files) if file is not None]
            for files in pairs["files"]]
    sources = [[files[index] for index in chosen]
               for files, chosen in zip(pairs["files"], kept)]
    places = [[file.relative_to(root).as_posix() for file in files]
              for files in sources]

    # 頭だけで形と量を確かめてから, 中身を 1 件ずつ読んで値の確認
    axes = {"input_axis": options.get("input_axis"),
            "target_axis": options.get("target_axis")}
    held = [file_forms(files, listed, base)
            for files, listed in zip(sources, places)]
    beside = [(held[0], places[0]), *(
        beside_inputs(held[0], *side)
        for side in zip(held[1:], places[1:], kept[1:])
    )]
    counts = pairs["counts"] if stacked else (
        frame_counts(*map(list, zip(*beside)), options)
    )
    framed = counts is not None

    # 件ごとに長さの違う配列は, 中身を読む前に, そろえる長さを決める
    read: dict[str, tuple] = {}
    lengths = [] if framed else folder_sides(
        pairs["names"], beside, [
            any(kind == "複素数" for _, kind in side) for side in held
        ], kinds, lambda place: time_form(read, root, place, base)
    )
    if framed:
        check_unused(options, stacked)
    plans = [None] * len(held) if framed else fit_folder(
        lengths, options, root, bool(options.get("folders"))
        or table is not None or len(held) > 1 or kinds is not None
    )
    held = [fitted_forms(*side, plan) for side, plan in zip(beside, plans)]
    forms = [common_file_form(side, listed, framed,
                              root if kinds is None else None,
                              name if len(places) > 1 or kinds is not None
                              else None)
             for name, side, listed in zip(pairs["names"], held, places)]
    shapes = [shape for shape, _ in forms]
    marks = [mark for _, mark in forms]
    if len(shapes) > 1 and not marks[1] and not framed and is_single(
        (len(places[1]), *shapes[1])
    ):
        # 値の正解は配列でなく表の列なので, 件ごとのファイルでは読まない
        # (複素数は表の列にできないので, 長さ 1 の配列として読む)
        raise ValueError(single_value_message(
            pairs["names"][1],
            [name for name in pairs["candidates"]
             if name != pairs["names"][1]]
        ))
    sides = mark_complex(
        spatial_axes(describe_sides(pairs["names"], shapes, axes), shapes,
                     axes, plans), marks
    )
    items = [
        [None if not place else f"{place}[{index}]" if framed else place
         for place, count in zip(listed, counts or [1] * len(listed))
         for index in range(count)] for _, listed in beside
    ]
    check_memory(len(items[0]), sides)

    # 時刻ごとに分けるなら, どのファイルの何番目かの列も足す (まとめた配列の件は,
    # 場所で分かる)
    owners = np.repeat(np.arange(len(places[0])), counts or 1)
    frame = pd.DataFrame(dict(zip(("path", TARGET_COLUMN), items)))
    if pairs["labels"]:
        frame[FOLDER_COLUMN] = np.array(pairs["labels"], dtype=object)[owners]
    if framed and not stacked:
        names = run_names(places[0], pairs["inside"]) if kinds is None else (
            item_names(kinds)
        )
        frame[FILE_COLUMN] = np.array(names, dtype=object)[owners]
        frame[FRAME_COLUMN] = [
            index for count in counts for index in range(count)
        ]
    for prefix, files, listed, chosen, named in zip(
        ("", f"{TARGET_COLUMN}_"), sources, places, kept, items
    ):
        given = np.array([name is not None for name in named])
        found = np.full((3, len(named)), np.nan)
        found[:, given] = np.array(list(file_stats(files, listed, (
            None if counts is None else [counts[index] for index in chosen]
        )))).T
        check_finite([name for name in named if name is not None],
                     *found[:2, given])
        frame = frame.assign(**stats_columns(*found, prefix))

    # 正解の表の残りの列 (グループなど)
    record = None
    if table is not None:
        rest = table.drop(columns=[pairs["column"]] if pairs["column"]
                          else [])
        frame, record = attach_file_columns(
            frame, rest, places, owners,
            made_columns(len(sides) > 1, framed)
        )
        # 正解の配列があれば, 書き出す表の型とグループの分割を変えない
        # ように文字のまま
        if len(sides) < 2:
            frame = numbered(frame, record["columns"])

    # 入力と正解のほかの種類の配列
    added: dict = {}
    if answer is not None:
        pairs["single"] = free_column(pairs["single"], {*frame.columns})
        frame[pairs["single"]] = read_values(root, Values(
            answer, counts or [1] * len(answer), False
        ))
    if kinds is not None:
        frame, added = attach_kinds(frame, root, kinds, counts, shapes[0],
                                    base, read, {
                                        side.word: plan for side, plan
                                        in zip(lengths, plans)
                                    })
        if kinds.single is not None:
            pairs["single"] = next(
                item["column"] for item in added["array_kinds"]["values"]
                if item["place"] == kinds.single
            )
        check_memory(len(items[0]), [*sides, *added["paired_arrays"]])
    stacks = pairs.get("stacks")
    if stacks is not None:
        frame = attach_values(frame, root, stacks, len(sides) > 1)
        if len(stacks.groups) == 1:
            held, = stacks.groups.values()
            frame, counted = attach_runs(frame, {
                name: frame[name] for name in stacks.values
            }, {name: array_header(root / place)[0]
                for name, place in held.items()},
                lambda name: load_array(root / held[name], "r"))
            added |= counted
        added["array_kinds"] |= {
            "outside": len(stacks.outside),
            "outside_examples": stacks.outside[:EXAMPLES],
        }

    # 長さをそろえた配列の, 元の長さの列
    frame, plans = add_length_columns(frame, lengths, plans)
    for index, plan in enumerate(plans):
        if plan is None:
            continue
        if index < len(sides):
            sides[index] = {**sides[index], "fitted": plan}
            continue
        next(item for item in added["paired_arrays"]
             if item["place"] == lengths[index].word)["fitted"] = plan

    # 学習用とテスト用などに分けた, フォルダかファイルの名前
    frame, divided = attach_splits(frame, None if stacks is None else [
        (split_mark(place) or ("", ""))[0] for place in frame["path"]
    ]) if path.is_dir() else (frame, {})

    # 1 件はファイルから毎回読む (全てをメモリに置かない)
    data = Data(
        kind="array", frame=frame,
        roles=array_roles(
            pairs["names"], pairs["single"], tuple(frame.columns)
        ),
        item_loader=lambda i: read_place(
            root, frame["path"].iloc[i], base, sides[0], framed
        ),
        file_loader=None if len(sides) < 2 else (
            lambda place: read_place(root, place, base, sides[1], framed)
        )
    )
    data.source = {
        "root": str(root), "capped": pairs["capped"],
        **array_source(sides, {
            "candidates": pairs["candidates"], "absent": pairs["absent"],
            "others": [name for name in pairs["candidates"]
                       if name not in pairs["names"]],
            "single": pairs["single"], "places": pairs["places"],
            "form": "folder", "files": len(places[0]),
            "folders": pairs["folders"], "labeled": bool(pairs["labels"]),
            "frames": None if stacked or counts is None else {
                "files": len(counts), "least": min(counts),
                "most": max(counts),
            },
            "stacked": None if stacks is None else {
                "splits": [name for name in stacks.groups if name],
            },
            "skipped": [] if stacks is None else stacks.skipped,
        }), **added, **divided,
    }
    if record is not None:
        # 正解の表だけを書き直したときも, 更新時刻が変わるように
        data.source["metadata"] = record
        data.source["modified"] = max(
            root.stat().st_mtime, (root / METADATA_TABLE).stat().st_mtime
        )

    return data


def numbered(frame: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    正解の表の列のうち, 空でない値が全て数の列を, 数の型にする関数

    正解の表は全ての列を文字で読むので, そのままでは値の正解にできない

    Parameters
    ----------
    frame: pd.DataFrame
        読み込みの行
    columns: list
        正解の表から足した列

    Returns
    ----------
    frame: pd.DataFrame
        数の列を数の型にした行 (as_numbers)
    """
    for name in columns:
        values = as_numbers(frame[name])
        if values is not None:
            frame = frame.assign(**{name: values})

    return frame


def analyzed_frame(data: Data) -> pd.DataFrame:
    """
    数値の配列のデータの行を, 分析に使う型にして返す関数

    正解の配列があるデータは, 書き出す表を変えないように, 正解の表の列を文字
    のまま読んでいる. 分析では, 正解の配列が無いデータと同じく数の列を数にし,
    測った値を 1 つずつクラスとして数えないようにする

    Parameters
    ----------
    data: Data
        数値の配列のデータ

    Returns
    ----------
    frame: pd.DataFrame
        数の列を数の型にした行 (data の行は変えない)
    """
    texts = [name for name in value_columns(data)
             if not pd.api.types.is_numeric_dtype(data.frame[name])]
    frame = numbered(data.frame, texts)

    return frame


def as_numbers(column: pd.Series) -> Optional[pd.Series]:
    """
    文字で読んだ列を, 値が全て数なら数の型にして返す関数

    Parameters
    ----------
    column: pd.Series
        列 (欠損を含んでよい)

    Returns
    ----------
    values: Optional[pd.Series]
        数の列. 空の値と, 表の CSV なら欠損として読む書き方 (N/A など) は
        欠損. 数でない値があるか, 数にすると違う番号が同じ値になる列は None
    """
    from ml_eda.profile import CATEGORY_LIMIT

    # 欠損を除いた値が全て数か
    given = column[~missing_texts(column)].dropna().astype(str).str.strip()
    numbers = pd.to_numeric(given, errors="coerce")
    if not len(given) or not np.isfinite(numbers).all():
        return None

    # 001 のように 0 で始まる番号と, 小数の型で区別できない 16 桁以上の番号
    if given.str.match(r"[+-]?(0[0-9]|[0-9]{16})").any():
        return None

    # 1.1 と 1.10 のように, 末尾の 0 だけが違う番号. 測定値の桁の書き方が
    # そろっていない (0.5 と 0.50) だけのこともあり, 書き方からは見分け
    # られないので, 少ない種類の値を繰り返す列だけを番号とみなす. 測定値は
    # 件ごとに違う値になることが多い. 0.50 と 0.25 のように桁のそろった
    # 小数は, 同じ数になる別の書き方が無いので数のまま
    decimals = given[given.str.fullmatch(r"[+-]?[0-9]+[.][0-9]*[1-9]0*")]
    kinds = numbers.nunique()
    if decimals.nunique() > numbers[decimals.index].nunique() and (
        kinds <= CATEGORY_LIMIT and len(numbers) > 2 * kinds
    ):
        return None
    values = numbers.reindex(column.index)

    return values


def missing_texts(
    column: pd.Series, words: tuple = MISSING_TEXTS
) -> pd.Series:
    """
    文字で読んだ列のうち, 値が無いことを表す文字を見分ける関数

    Parameters
    ----------
    column: pd.Series
        列
    words: tuple = MISSING_TEXTS
        値が無いことを表す書き方

    Returns
    ----------
    found: pd.Series
        前後の空白を除いた値が, words のどれかか (文字でない値は False)
    """
    found = column.map(
        lambda value: isinstance(value, str) and value.strip() in words
    ).astype(bool)

    return found


def with_missing_values(data: Data, recipe: dict) -> Data:
    """
    1 件に 1 つの値の正解の列のうち, 値が無いことを表す文字を欠損にする関数

    正解の配列があるデータは, 書き出す表を変えないように, 空の値や N/A も
    文字のまま読んでいる. 値の列を正解に選んだときだけ, 正解の配列が無い
    データと同じ読み方にし, 値の無い件を除けるようにする

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        読み込んだレシピ

    Returns
    ----------
    read: Data
        正解の列を読み直したデータ (数値の配列でないか, 正解も配列なら data
        のまま)
    """
    if data.kind != "array" or recipe.get("target_steps"):
        return data

    # 数の列は N/A なども, 文字の列は空の値だけ (N/A はクラスの名前かも
    # しれないため)
    frame = data.frame
    for name in recipe.get("targets") or [recipe.get("target")]:
        if name not in frame.columns or (
            pd.api.types.is_numeric_dtype(frame[name])
        ):
            continue
        column = frame[name].copy()
        words = ("",) if as_numbers(column) is None else MISSING_TEXTS
        column[missing_texts(column, words)] = np.nan
        frame = frame.assign(**{name: column})
    read = replace(data, frame=frame)

    return read


def run_names(places: list[str], folder: Optional[str]) -> list[str]:
    """
    1 回の計算の名前を, ファイルの場所から作る関数

    Parameters
    ----------
    places: list[str]
        読むディレクトリからの, 入力のファイルの場所
    folder: Optional[str]
        入力のフォルダの名前 (無ければ None)

    Returns
    ----------
    names: list[str]
        入力のフォルダの名前と拡張子を除いた場所
    """
    names = []
    for place in places:
        # 学習用とテスト用のフォルダ (train/inputs/0001.npy) の名前は残す
        parts = list(Path(place).with_suffix("").parts)
        if folder in parts[:2]:
            parts.remove(folder)
        names.append("/".join(parts))

    return names


def attach_file_columns(
    frame: pd.DataFrame, table: pd.DataFrame, places: list[list[str]],
    owners: np.ndarray, made: tuple
) -> tuple[pd.DataFrame, dict]:
    """
    正解の表の列を, ファイルごとに引いて件の行に足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        件の行
    table: pd.DataFrame
        正解の表 (file_name を持つ. 1 行が 1 つのファイル)
    places: list[list[str]]
        入力と, あれば正解の, ファイルの場所
    owners: np.ndarray
        件ごとの, 入力のファイルの位置
    made: tuple
        読み込みが作る列の名前

    Returns
    ----------
    attached: tuple[pd.DataFrame, dict]
        列を足した行と, 表の記録 (attach_metadata の結果)

    Raises
    ----------
    ValueError
        attach_metadata が止める場合
    """
    # 1 つのファイルから分けた件は, 全て同じ値になる. 1 件を 1 つの .npz に入れた
    # フォルダの表には, その .npz の名前を書く
    places = [[item_place(place) for place in listed] for listed in places]
    files = pd.DataFrame({"path": places[0]})
    if FOLDER_COLUMN in frame:
        files[FOLDER_COLUMN] = ""
    joined, record = attach_metadata(
        files, table, "array",
        {metadata_key(place) for listed in places for place in listed}, made
    )
    added = joined[record["columns"]].iloc[owners].reset_index(drop=True)
    attached = (pd.concat([frame, added], axis=1), record)

    return attached


def read_place(
    root: Path, place: str, base: Optional[Path], side: dict,
    framed: bool = False
) -> np.ndarray:
    """
    読むディレクトリからの場所の 1 件を, (チャンネル, 空間...) で読む関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    place: str
        読むディレクトリからの場所
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)
    side: dict
        入力か正解の説明 (describe_side. fitted があれば, その長さにそろえる)
    framed: bool = False
        時刻ごとに分けた件か (場所が「ファイル[時刻の番号]」の形)

    Returns
    ----------
    item: np.ndarray
        (チャンネル, 空間...) の配列 (型は to_float と同じ)
    """
    index = None
    if framed:
        place, _, number = place.removesuffix("]").rpartition("[")
        index = int(number)
    item = channels_first(fit_length(
        read_array(check_inside(base, root / place, place), index),
        side.get("fitted")
    ), side["channel_axis"])

    return item


def single_value_message(name: str, others: list) -> str:
    """
    正解が 1 件に 1 つの値のときの, 起きたことと次にすることの文を返す関数

    Parameters
    ----------
    name: str
        正解の配列の名前
    others: list
        正解に選べる他の配列の名前

    Returns
    ----------
    message: str
        起きたことと直し方
    """
    # 件ごとのファイルでなく, 正解の表の列に書けば読める
    how = (
        f"フォルダの直下の {METADATA_TABLE} に、入力の場所の列 {METADATA_FILE} "
        "と正解の値の列を書いて、読み込み直してください。"
    )
    choose = (
        "他の配列を正解にする場合は、読み込みの設定の"
        f"「{OPTION_NAMES['target']}」で選んでください (選べる配列: "
        f"{'、'.join(others)})。" if others else ""
    )
    message = (
        f"正解 {name} は 1 件に 1 つの値 (クラスか数) です。{how}{choose}"
    )

    return message


def value_input_message(values: list, name: str) -> str:
    """
    条件の数 1 つから場を予測する課題で, 入力の選び方の文を返す関数

    Parameters
    ----------
    values: list
        1 件に 1 つの値の配列の名前
    name: str
        今の入力の配列の名前

    Returns
    ----------
    message: str
        読み込みの設定の選び方
    """
    message = (
        f"1 件に 1 つの値の配列 {' か '.join(values)} から {name} を予測する"
        f"場合は、読み込みの設定の「{OPTION_NAMES['input']}」で、その配列を"
        "選んでください。"
    )

    return message


def missing_target_message(source: dict, columns: list) -> str:
    """
    正解の配列が決まらないことと, 次にすることの文を返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source. array_choice を持つ)
    columns: list
        1 件に 1 つの値の正解に選べる列 (value_columns)

    Returns
    ----------
    message: str
        起きたことと直し方
    """
    # 値の列があれば, その選び方も. 全ての件で同じ値の種類は, 正解にしても学べない
    choice = source.get("array_choice") or {}
    record = source.get("array_kinds")
    same = [] if record is None else record.get("same") or []
    values = [] if record is None else record.get("values") or []
    fixed = {item["column"] for item in values if item["place"] in same}
    columns = [column for column in columns if column not in fixed]
    by_column = (
        "1 件に 1 つの値 (クラスか数) を予測する課題なら、目的変数でその列を"
        f"選んでください (選べる列: {'、'.join(columns)})。"
    ) if columns else ""

    # 組として読んだ配列は, 正解を選ばなくても全て書き出せる
    if record is not None and choice["others"] and not choice.get("absent"):
        others = [name for name in choice["others"] if name not in same]
        varied = [item["place"] for item in values
                  if item["place"] not in same]
        if same and {*others} <= {*varied}:
            by_value = (
                f"1 件に 1 つの値から {record['main']} を予測する課題なら、読み込"
                f"みの設定の「{OPTION_NAMES['input']}」で値 ({'、'.join(varied)}) "
                f"を、「{OPTION_NAMES['target']}」で {record['main']} を選んでく"
                "ださい。"
            ) if varied else ""
            message = (
                f"正解にする配列がありません ({'、'.join(same)} は、調べた全ての件で"
                f"同じ値です)。{by_value}{by_column}"
                f"{record['main']} だけを使う課題 (生成や復元など) と、"
                f"{'、'.join(same)} も式で使う課題なら、タスクを「決めない」にする"
                "と、このまま全ての種類の配列を書き出せます。ほかの配列を予測する課"
                "題なら、その配列を同じ置き方で足してから、読み込み直してください。"
            )
            return message
        message = (
            "正解の配列を選んでいません (選べる配列: "
            f"{'、'.join(others)})。1 つの配列を予測する課題なら、"
            f"{CHOOSE_TARGET}式で組み立てる課題なら、タスクを「決めない」にすると、"
            "このまま全ての種類の配列を書き出せます。"
        )
        return message

    side = source["arrays"]["input"]
    others = choice.get("others") or []
    absent, form = choice.get("absent"), choice.get("form")

    # 選べる配列があれば選び方, 入力だけなら正解の足し方 (置き方ごと)
    listed = f" (選べる配列: {'、'.join(others)})" if others else ""
    if absent:
        head = (f"読み込みの設定で選んだ正解の配列 {absent} がありません"
                f"{listed}。")
    elif others:
        head = f"正解にする配列を決められません{listed}。"
    else:
        head = (f"入力の配列 {side['name']} と組になる、同じ件数の正解の"
                "配列がありません。")
    if others:
        fix = f"予測する課題なら、{CHOOSE_TARGET}"
    elif choice.get("stacked"):
        fix = (f"{ARRAY_TASKS}入力と同じ件数の正解の配列を、入力と同じ置き方で"
               "足してから、読み込み直してください。")
    elif form == "folder" and side["name"] == INPUT_FOLDER:
        fix = (f"{ARRAY_TASKS}正解の配列を、{TARGET_FOLDER} のフォルダに"
               f"入力 ({INPUT_FOLDER}) と同じファイル名で置いてから、読み込み"
               "直してください。")
    elif form == "folder" and 1 < choice.get("files", 0) <= STACKED_FILES:
        # 名前から入力と正解と分からない, 全ての件をまとめた .npy のことも
        fix = (f"{ARRAY_TASKS}全ての件を 1 つのファイルにまとめた配列なら、"
               f"{USE_STACKED}1 件を 1 つのファイルにした配列なら、"
               f"{SPLIT_FOLDERS}から、読み込み直してください。")
    elif form == "folder":
        fix = f"{ARRAY_TASKS}{SPLIT_FOLDERS}から、読み込み直してください。"
    elif form == ".npy":
        fix = (f"{ARRAY_TASKS}入力の .npy と正解の .npy を、x.npy と y.npy の"
               "ように名前を付けて 1 つのフォルダに入れ、そのフォルダを選んで"
               "ください。")
    else:
        fix = (f"{ARRAY_TASKS}入力と同じ件数の正解の配列をファイルに足して"
               "から、読み込み直してください。")
        if choice.get("values"):
            fix += value_input_message(choice["values"], side["name"])

    # 正解の要らない人が保存し直さないように, 入力だけの書き出し方を先に.
    # 選べる正解が値の列だけなら, その選び方を次に
    ordered = (fix, by_column) if others or absent else (by_column, fix)
    message = head + INPUT_ONLY + "".join(ordered)

    return message


def is_input_only(data: Data, recipe: dict) -> bool:
    """
    数値の配列の入力だけを書き出し, 正解を使わないレシピかを返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        読み込んだレシピ

    Returns
    ----------
    alone: bool
        タスクを決めず, 正解の手順も置かないなら True
    """
    alone = data.kind == "array" and recipe.get("task") == "none" and (
        not recipe.get("target_steps")
    )

    return alone


def without_answer(data: Data, recipe: dict) -> tuple[Data, dict]:
    """
    正解を使わないレシピなら, 数値の配列のデータとレシピから目的変数を外す
    関数

    読み込みは, 組の配列や名前から正解を推定して目的変数の役割を付ける.
    そのままだと, 使わない正解が書き出しの目的変数になる

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        読み込んだレシピ

    Returns
    ----------
    used: tuple[Data, dict]
        目的変数の役割を外したデータと, 正解の配列を指す目的変数を外した
        レシピ (正解を使うレシピなら, どちらも渡したもの). 1 件に 1 つの値の
        列をレシピの目的変数に書いたときは, 他の種類と同じく値を残すので
        外さない
    """
    if not is_input_only(data, recipe):
        return data, recipe

    # 正解の配列を指す列の値は件の名前なので, 残しても学習には使えない
    paired = (data.source.get("arrays") or {}).get("target") is not None
    kept = dict(recipe)
    if paired and kept.get("target") == TARGET_COLUMN:
        del kept["target"]
    roles = {key: name for key, name in data.roles.items() if key != "target"}
    used = (replace(data, roles=roles), kept)

    return used


def unused_array_notes(data: Data, recipe: dict) -> list[str]:
    """
    入力だけの書き出しで, 書き出さない配列を伝える注意を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        without_answer で目的変数を外したレシピ

    Returns
    ----------
    notes: list[str]
        注意 (ほかの配列が無いか, 正解を使うレシピか, 1 件に 1 つの値の列を
        目的変数に残すレシピなら空)
    """
    if recipe.get("target") or not is_input_only(data, recipe):
        return []

    # 1 件に 1 つの値の配列は, 列として表に残るので除く. 組の配列は, 材料に選ばな
    # かったものを別の注意 (unused_paired_notes) が伝える
    arrays, choice = data.source["arrays"], data.source["array_choice"]
    kept = {arrays["input"]["name"], *(choice.get("values") or []),
            *(item["place"] for item in data.source.get("paired_arrays")
              or [])}
    unused = [name for name in choice["candidates"] if name not in kept]
    text = "" if not unused else (
        "タスクが「決めない」なので、入力の配列だけを書き出します。ほかの配列 "
        f"({'、'.join(unused)}) は書き出しません。"
    ) if data.source.get("array_kinds") is None else (
        "タスクが「決めない」なので、正解にした配列 "
        f"{'、'.join(unused)} は書き出しません。"
    )
    notes = [text] if text else []

    return notes


def check_kept_target(data: Data, recipe: dict) -> None:
    """
    入力だけのレシピの目的変数が, 外すか, 値を残せる列かを確かめる関数

    文字の列や件の名前を残すと, 書き出しは成功しても, 学習のコードが数として
    読む所で落ちる

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        タスクを決めず, 正解の手順も無いレシピ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        目的変数が, 正解の配列を指す列でも, 1 件に 1 つの数の列でもない場合
    """
    # 無い列は, 前処理が列の名前と一緒に伝える
    target = recipe.get("target")
    paired = (data.source.get("arrays") or {}).get("target") is not None
    if target not in data.frame.columns or (
        paired and target == TARGET_COLUMN
    ):
        return
    columns = value_columns(data)
    numbers = [name for name in columns
               if pd.api.types.is_numeric_dtype(data.frame[name])
               or as_numbers(data.frame[name]) is not None]
    if target in numbers:
        return

    # 直し方は, 外す, 数の列を選ぶ, クラスを予測する, の順
    choose = (
        "値を残す場合は、数の列を選んでください (選べる列: "
        f"{'、'.join(numbers)})。" if numbers else ""
    )
    predict = (
        f"{target} のクラスを予測する場合は、タスクを分類にしてください。"
        if target in columns else ""
    )
    raise ValueError(
        f"タスクが「決めない」のときは、列 {target} を目的変数にできません。"
        "入力の配列だけを書き出す場合は、目的変数を外してください。"
        f"{choose}{predict}"
    )


def check_array_recipe(data: Data, recipe: dict) -> None:
    """
    数値の配列のデータに合うレシピかを, 中身を読まずに確かめる関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        読み込んだレシピ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        予測するタスクで, 正解に選べるものが無い場合と, 正解の配列も 1 件に
        1 つの値の列も目的変数にしていない場合. タスクを決めないレシピで,
        数として読めない列を目的変数にした場合
    """
    # 他の種類には決まりが無い
    if data.kind != "array":
        return
    if is_input_only(data, recipe):
        check_kept_target(data, recipe)
        return

    # 1 件に 1 つの値 (クラスか数) の正解は, 表の列をそのまま書く
    steps = recipe.get("target_steps") or []
    columns = value_columns(data)
    asked = recipe.get("targets") or [recipe.get("target")]
    if not steps and recipe.get("task") in VALUE_TASKS and all(
        name in columns for name in asked
    ):
        return
    if (data.source.get("arrays") or {}).get("target") is None:
        raise ValueError(missing_target_message(data.source, columns))

    # 残りは, 正解も配列の課題
    aligned = bool(steps) and steps[-1].get("op") == ARRAY_STEP
    if not aligned or recipe.get("target") != TARGET_COLUMN:
        by_column = (
            "1 件に 1 つの値 (クラスか数) を予測する場合は、タスクを分類か回帰、"
            f"目的変数をその列 (選べる列: {'、'.join(columns)}) にし、正解の"
            "手順は置かないでください。"
        ) if columns else ""
        raise ValueError(
            f"正解の配列を予測する場合は、目的変数を列 {TARGET_COLUMN} にし、"
            f"正解の手順に{quoted_step(ARRAY_STEP)}を置いてください。"
            f"{by_column}"
        )


def describe_arrays(
    data: Data, seed: int = 0, target: Optional[str] = None
) -> dict:
    """
    数値の配列の種類の分析と気付きを求める関数 (profile の items)

    Parameters
    ----------
    data: Data
        数値の配列のデータ
    seed: int = 0
        統計を求める件を選ぶ乱数のシード
    target: Optional[str] = None
        分析で選んだ目的の列 (None は読み込みで決まった列)

    Returns
    ----------
    result: dict
        kind, count (件数), input と target (名前, 形, チャンネルの軸と
        名前に, stats (side_stats) を足したもの. 正解が無ければ target は
        None), stat_items (統計を求めた件数), candidates (設定 input と
        target で選べる配列), groups (グループの分割に使える列),
        value_columns (1 件に 1 つの値の正解に選べる列), recommended (既定の
        前処理. レシピにそのまま足せる. recommended_recipe), findings
        (気付き)
    """
    from ml_eda.lengths import length_columns

    # 無作為に選んだ件での, チャンネルごとの統計
    count = len(data.frame)
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(
        count, min(STATS_ITEMS, count), replace=False
    ).tolist())
    arrays = data.source["arrays"]
    sides = {"input": side_stats(
        arrays["input"], (data.load_item(index) for index in chosen)
    ), "target": None}
    reader = data.file_loader
    if arrays["target"] is not None and reader is not None:
        places = data.frame[TARGET_COLUMN]
        sides["target"] = side_stats(
            arrays["target"],
            (reader(places.iloc[index]) for index in chosen
             if pd.notna(places.iloc[index]))
        )

    # グループの分割に使える列. 今の目的の列は, 件の元の計算ではないので除く
    choice = data.source.get("array_choice") or {}
    unused = {*made_columns(arrays["target"] is not None),
              *paired_columns(data.source), *length_columns(data.source),
              (data.source.get("folder_split") or {}).get("column"),
              target or data.roles.get("target"),
              *([FRAME_COLUMN] if choice.get("frames") else [])}
    groups = group_columns(data.frame, [
        name for name in map(str, data.frame.columns) if name not in unused
    ], (FILE_COLUMN, FOLDER_COLUMN) if data.source.get("root") else ())
    result = {
        "kind": data.kind, "count": count, **sides,
        "stat_items": len(chosen),
        "candidates": list(choice.get("candidates") or []),
        "groups": groups,
        "value_columns": value_columns(data),
        "recommended": recommended_recipe(data, target),
    }
    result["findings"] = array_findings(data, result)

    return result


def recommended_recipe(data: Data, target: Optional[str] = None) -> dict:
    """
    数値の配列の既定の前処理を返す関数

    Parameters
    ----------
    data: Data
        数値の配列のデータ
    target: Optional[str] = None
        分析で選んだ目的の列 (None は読み込みで決まった列)

    Returns
    ----------
    recipe: dict
        レシピの item_steps と, 目的の列が決まっていれば task と target,
        正解が配列なら target_steps, 正解が文字で読んだ数の列なら steps
        (小数への型の変換), 時刻ごとに分けたデータなら split (frames_split).
        組として読んだデータなら, 組の配列の materials と, 配列の足りない行を除
        く steps
    """
    from ml_eda.paired import paired_recipe
    from ml_eda.profile import guess_task, infer_type

    # 入力の標準化は, 正解の種類によらない. 目的の列が決まるまで, task と
    # target は入れない
    steps = [{"op": "standardize_array"}]
    recipe: dict[str, Any] = {"item_steps": steps}
    columns = value_columns(data)
    named = target or data.roles.get("target")
    if named in columns:
        # 正解の配列があるフォルダでは, 数の列も文字で読んでいる. 種類の
        # 少ない整数 (クラスの番号) は, 数として読んだときと同じく分類
        column = data.frame[named]
        values = None if pd.api.types.is_numeric_dtype(column) else (
            as_numbers(column)
        )
        task = guess_task({"type": infer_type(
            column if values is None else values, data.roles
        )})
        casts = [{"op": "cast", "columns": [named], "to": "float"}]
        recipe = {
            "task": task, "target": named,
            **({"steps": casts}
               if values is not None and task == "regression" else {}),
            "item_steps": steps,
        }
    elif data.source["arrays"]["target"] is not None:
        recipe = {"task": "regression", "target": TARGET_COLUMN,
                  "item_steps": steps, "target_steps": [{"op": ARRAY_STEP}]}
    if (data.source.get("array_choice") or {}).get("frames"):
        recipe["split"] = frames_split(data.frame)
    paired = paired_recipe(data.source) or {}
    steps = [*recipe.pop("steps", []), *paired.pop("steps", [])]
    if recipe.get("target") == TARGET_COLUMN and (
        data.source.get("array_kinds") or {}
    ).get("missing"):
        steps.append({"op": "filter_rows", "column": TARGET_COLUMN,
                      "compare": "notna"})
    recipe = {**recipe, **paired, **({"steps": steps} if steps else {})}

    return recipe


def frames_split(frame: pd.DataFrame) -> dict:
    """
    時刻ごとに分けたデータの, 分割の下書きを返す関数

    隣の時刻どうしはよく似ているので, 件ごとに無作為に分けると, 新しい計算での
    誤差が実際より小さく出る

    Parameters
    ----------
    frame: pd.DataFrame
        ファイルの名前と時刻の番号の列を持つ表

    Returns
    ----------
    split: dict
        ファイル (1 回の計算) ごとの分割. ファイルが 1 つなら, 時刻の後ろを検証用
        とテスト用にする分割
    """
    if frame[FILE_COLUMN].nunique() > 1:
        split = {"method": "group", "column": FILE_COLUMN,
                 **draft_ratios(frame[FILE_COLUMN]), "seed": 0}
    else:
        split = {"method": "time", "time": FRAME_COLUMN,
                 "valid": VALID_RATIO, "test": TEST_RATIO, "seed": 0}

    return split


def split_files(data: Data, rows: Any, splits: pd.Series) -> int:
    """
    時刻が複数の分割に分かれたファイル (1 回の計算) の数を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    rows: Any
        元の行の位置
    splits: pd.Series
        行ごとの分割の名前 (rows と同じ並び)

    Returns
    ----------
    count: int
        ファイルの数 (時刻ごとに分けていないか, ファイルが 1 つなら 0)
    """
    frames = (data.source.get("array_choice") or {}).get("frames") or {}
    if frames.get("files", 0) < 2:
        return 0
    names = data.frame[FILE_COLUMN].iloc[rows].to_numpy()
    count = int((splits.groupby(names).nunique() > 1).sum())

    return count


def value_target(result: dict) -> Optional[str]:
    """
    1 件に 1 つの値の正解に決まった列を返す関数

    Parameters
    ----------
    result: dict
        describe_arrays の集計

    Returns
    ----------
    name: Optional[str]
        列の名前 (正解の配列があるか, 目的の列が決まっていなければ None)
    """
    name = (result["recommended"].get("target")
            if result["target"] is None else None)

    return name


def side_stats(side: dict, items: Iterator[np.ndarray]) -> dict:
    """
    入力か正解の説明に, チャンネルごとの統計を足す関数

    Parameters
    ----------
    side: dict
        入力か正解の説明 (describe_side)
    items: Iterator[np.ndarray]
        (チャンネル, 空間...) の配列

    Returns
    ----------
    described: dict
        stats (チャンネルごとの name, mean, std, min, max) を足した説明.
        複素数の配列では大きさの値で, phase_mean と phase_alignment
        (polar_stats. 値が全て 0 のチャンネルでは None) も足す
    """
    # 値は元の単位のまま
    found = polar_stats(items) if is_complex(side) else channel_stats(items)
    described = {
        **side,
        "stats": [
            {"name": name, **{
                key: None if np.isnan(values[index]) else float(values[index])
                for key, values in found.items()
            }}
            for index, name in enumerate(side["channels"])
        ],
    }

    return described


def array_finding(
    severity: str, code: str, message: str, columns: Optional[list] = None
) -> dict:
    """
    気付きの辞書を作る関数

    Parameters
    ----------
    severity: str
        warning か info
    code: str
        気付きのコード
    message: str
        画面に出す文
    columns: Optional[list] = None
        関係する列

    Returns
    ----------
    found: dict
        severity, code, message, columns の辞書
    """
    found = {
        "severity": severity, "code": code, "message": message,
        "columns": list(columns or []),
    }

    return found


def array_findings(data: Data, result: dict) -> list[dict]:
    """
    数値の配列の気付きを集める関数

    Parameters
    ----------
    data: Data
        数値の配列のデータ
    result: dict
        describe_arrays の集計

    Returns
    ----------
    findings: list[dict]
        no_target_array, too_many_files, constant_channels, constant_phase,
        unlisted_arrays, missing_arrays, paired_folders, pairable_files,
        組として読んだときの気付き (arraykinds の kinds_findings), 長さをそろえ
        たときの気付き (lengths の length_findings),
        item_axis, complex_values, held_arrays, guessed_arrays, named_target,
        skipped_arrays, channel_axis, space_3d, grouped_items, neighbor_axes
        の気付き
        (直した方がよいものを先に)
    """
    # 種類の部品は, この部品を使う側なので使うときに読む
    from ml_eda.arraykinds import kinds_findings
    from ml_eda.lengths import length_findings

    # 正解が決まっていないと, 予測する課題では書き出せない
    source = data.source
    choice = source.get("array_choice") or {}
    findings = []
    if result["target"] is None and value_target(result) is None:
        # 入力だけのデータは, 正解を使わない課題ならそのままでよい. 正解の
        # 配列を選び直すときだけ警告にする
        columns = result["value_columns"]
        unsure = choice.get("absent") or (
            choice.get("others") and source.get("array_kinds") is None
        )
        findings.append(array_finding(
            "warning" if unsure else "info", "no_target_array",
            missing_target_message(source, columns), columns
        ))
    if source.get("capped"):
        findings.append(array_finding(
            "warning", "too_many_files",
            f"ファイルが多いので、名前の順で先頭の {MAX_FILES} 件だけを"
            "読みました。"
        ))

    # 全ての件で同じ値のチャンネルと, 同じ位相のチャンネル
    for key, label in (("input", "入力"), ("target", "正解")):
        side = result[key]
        stats = (side or {}).get("stats", [])
        flat = [item["name"] for item in stats if is_constant(item)]
        same = [item["name"] for item in stats
                if has_one_phase(item) and item["name"] not in flat]
        if flat:
            findings.append(array_finding(
                "warning", "constant_channels",
                f"{label}のチャンネル {'、'.join(flat)} は、調べた "
                f"{result['stat_items']} 件の全ての位置で同じ値です。"
                "保存し間違いでないかを確認し、要らなければ除いてください。"
            ))
        if same:
            # 絶対値を複素数の型で保存したときなど
            findings.append(array_finding(
                "warning", "constant_phase",
                f"{label}のチャンネル {'、'.join(same)} は複素数ですが、調べた "
                f"{result['stat_items']} 件の全ての位置で位相が同じです。"
                "大きさだけを保存していないかを確認してください。"
            ))
    findings.extend(metadata_findings(source.get("metadata"), "array"))
    findings.extend(kinds_findings(source, result["count"]))
    findings.extend(length_findings(source))
    findings.extend(folder_findings(data, choice))
    findings.extend(reading_findings(source, choice, result))

    # 分け方と並びの前提
    findings.extend(runs_findings(source))
    findings.append(group_finding(
        data, result["groups"],
        result["recommended"].get("task") == "classification"
    ))
    findings.append(array_finding(
        "info", "neighbor_axes",
        "隣り合う要素を、隣どうしの位置として扱います。球面や不規則な格子の"
        "値では、端や粗い所の予測が悪くなることがあります。"
    ))

    return findings


def has_one_phase(stat: dict) -> bool:
    """
    全ての位置で同じ位相の, 複素数のチャンネルかを返す関数

    Parameters
    ----------
    stat: dict
        チャンネルの統計 (side_stats)

    Returns
    ----------
    same: bool
        位相が同じなら True (実数と, 全ての値が 0 のチャンネルは False)
    """
    alignment = stat.get("phase_alignment")
    same = alignment is not None and alignment >= SAME_PHASE

    return same


def is_constant(stat: dict) -> bool:
    """
    全ての位置で同じ値のチャンネルかを返す関数

    Parameters
    ----------
    stat: dict
        チャンネルの統計 (side_stats)

    Returns
    ----------
    constant: bool
        最小と最大が同じで, 複素数なら位相も同じなら True
    """
    # 複素数は, 大きさが同じでも位相だけが違うことがある (光の位相だけを
    # 変える板など). 位相の値が無いのは, 実数か, 全ての値が 0 のとき
    constant = stat["min"] == stat["max"] and (
        stat.get("phase_alignment") is None or has_one_phase(stat)
    )

    return constant


def split_findings(data: Data, choice: dict) -> list[dict]:
    """
    学習用とテスト用に分けたフォルダを, まとめて読んだことの気付きを返す関数

    Parameters
    ----------
    data: Data
        数値の配列のデータ
    choice: dict
        配列の選び方の記録

    Returns
    ----------
    findings: list[dict]
        merged_splits (まとめて読んだ) と, missing_targets (正解のフォルダが無い側
        の件がある) の気付き
    """
    if choice.get("form") != "folder" or not len(data.frame):
        return []
    stacked = choice.get("stacked")
    names = split_names(data.frame["path"].tolist()) if stacked is None else (
        stacked["splits"]
    )
    where = "のフォルダの配列" if stacked is None else "に分けた配列"
    findings = []
    record = data.source.get("folder_split")
    if record is not None:
        shown = "、".join(f"{name} が {count:,} 件"
                         for name, count in record["counts"].items())
        findings.append(array_finding(
            "info", "merged_splits",
            f"{'、'.join(record['counts'])} {where}をまとめて読みました ({shown})。"
            f"{split_advice('分けた名前', record['column'])}",
            [record["column"]]
        ))
    # 1 件に 1 つの値の正解は, フォルダの名前の列. 表に書いた列は, 正解のフォルダ
    # が無くても値があるので見ない
    listed = (data.source.get("metadata") or {}).get("columns") or []
    column = TARGET_COLUMN if TARGET_COLUMN in data.frame else (
        choice.get("single")
    )
    lost = [] if data.source.get("array_kinds") is not None or (
        column is None or column in (FOLDER_COLUMN, *listed)
    ) else data.frame["path"][data.frame[column].isna()].tolist()
    if names and lost:
        findings.append(array_finding(
            "info", "missing_targets",
            f"{'、'.join(split_names(lost))} のフォルダの {len(lost):,} 件には、"
            "正解の配列がありません。学習と評価には、残りの "
            f"{len(data.frame) - len(lost):,} 件を使います。", [column]
        ))

    return findings


def folder_findings(data: Data, choice: dict) -> list[dict]:
    """
    フォルダの名前から決めた読み方の気付きを返す関数

    Parameters
    ----------
    data: Data
        数値の配列のデータ
    choice: dict
        配列の選び方の記録

    Returns
    ----------
    findings: list[dict]
        paired_folders (inputs と targets の他の名前のフォルダを組にした),
        split_findings の気付きと, pairable_files (別々の件として読んだフォルダ
        が, 組にも見える) の気付き
    """
    # 組の部品は, この部品を使う側なので使うときに読む
    from ml_eda.arraykinds import (
        pairable_finding, placed_names, spare_finding
    )
    from ml_eda.filepairs import FOLDER_WAYS

    findings: list[dict] = []
    if choice.get("folders"):
        first, second = choice["folders"]
        findings.append(array_finding(
            "info", "paired_folders",
            f"フォルダ「{first}」を入力、「{second}」を正解として、同じ"
            "ファイル名の配列を組にしました。組でない場合は、フォルダの名前を"
            "変えてから、読み込み直してください。"
        ))
    findings += split_findings(data, choice)
    # 組として読んだか, 設定で読み方を選んでいれば, 組にも見えるとは言わない
    options = data.source.get("options") or {}
    if data.source.get("array_kinds") is not None or options.get("folders"):
        return findings
    root = data.source.get("root")
    if choice.get("form") == "folder" and root and placed_names(Path(root)):
        # 入力と正解のフォルダを読んだときは, 横の使っていないフォルダだけ
        found = spare_finding(Path(root))
        return findings + ([] if found is None else [found])
    shared, count = shared_folders(
        data.frame["path"].tolist()
    ) if choice.get("labeled") else ([], 0)
    if shared:
        # 1 件に 1 つの値だけの種類は表の列になるので, 組の入力にする配列が無い
        single = np.prod(data.source["arrays"]["input"]["shape"]) == 1
        paired = "" if single else (
            f"名前を変えずに、読み込みの設定「{OPTION_NAMES['folders']}」を「"
            f"{FOLDER_WAYS['pair']}」にしても、組として読めます。"
        )
        findings.append(array_finding(
            "info", "pairable_files",
            "フォルダごとに分かれた配列を、1 つずつ別の件として読み、フォルダの"
            f"名前を列 {FOLDER_COLUMN} に入れました。どのフォルダにもある、同じ"
            f"名前の配列が {count:,} 組あります。{pair_advice(shared)}{paired}",
            [FOLDER_COLUMN]
        ))
    elif data.source.get("root") and len(data.frame) > 1 and (
        data.source["arrays"]["target"] is None
    ):
        root = Path(data.source["root"])
        found = pairable_finding(
            root, list(dict.fromkeys(
                re.sub(r"\[[0-9]+\]$", "", place)
                for place in data.frame["path"]
            )), link_base(root, options)
        )
        findings += [] if found is None else [found]

    return findings


def reading_findings(
    source: dict, choice: dict, result: dict
) -> list[dict]:
    """
    読み方 (件の軸, 使う配列, チャンネルの軸) の気付きを返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (options は load_data が足す)
    choice: dict
        配列の選び方の記録
    result: dict
        describe_arrays の集計

    Returns
    ----------
    findings: list[dict]
        item_axis, complex_values, held_arrays, guessed_arrays,
        named_target, skipped_arrays, channel_axis, space_3d の気付き
    """
    # 件の軸の取り違えは値からは分からないので, 読んだ形をいつも伝える
    sides = [(key, label, result[key])
             for key, label in (("input", "入力"), ("target", "正解"))
             if result[key] is not None]
    read = "、".join(
        f"{label} {side['name']} を {result['count']} 件の "
        f"{raw_shape(side)} の配列" for _, label, side in sides
    )
    stacked = choice.get("stacked") is not None
    head, fix = (
        ("1 つのファイルを 1 件として",
         "1 つのファイルに複数の件が入っている場合は、件ごとに分けて")
        if choice.get("form") == "folder" and not stacked else
        ("先頭の軸を件として", "件の軸が別の位置にある場合は、先頭に移して")
    )
    frames = choice.get("frames")
    findings = [
        array_finding(
            "info", "item_axis",
            f"{head}、{read}と読みました。{fix}保存し直してください。"
        ) if frames is None else frames_finding(frames, read)
    ]
    turned = [f"{label} {side['name']}" for _, label, side in sides
              if is_complex(side)]
    if turned:
        findings.append(array_finding(
            "info", "complex_values",
            f"{' と'.join(turned)} は複素数の配列として読みました。実部と虚部に"
            "分けず、複素数のまま書き出します。最小、最大、平均、標準偏差は、"
            "大きさ (絶対値) の値です。標準化では大きさだけをそろえ、位相は"
            "変えません。"
        ))
    value = value_target(result)
    named = value if value == choice.get("single") and not (
        source.get("options") or {}
    ).get("target") else None
    findings.extend(choice_findings(choice, sides, value, named))
    others = [name for name in result["value_columns"] if name != named]
    if named is not None and others:
        findings.append(array_finding(
            "info", "named_target",
            f"列の名前から、正解は {named} として読みました。ほかの列 "
            f"({'、'.join(others)}) を予測する場合は、目的変数で選び直して"
            "ください。", [named, *others]
        ))
    if choice.get("skipped"):
        findings.append(array_finding(
            "info", "skipped_arrays",
            f"配列 {'、'.join(choice['skipped'])} は、読めない型 (Python の"
            "オブジェクトか、1 件に 2 つ以上の文字) なので読んでいません。グルー"
            "プの列などに使うなら、1 件に 1 つの文字か数値にして保存し直してく"
            "ださい。"
        ))

    # 設定で決めていないチャンネルの軸. 1 件が 1 軸なら取り違えない
    options = source.get("options") or {}
    for key, label, side in sides:
        axis, space = side["channel_axis"], len(side["shape"]) - 1
        if options.get(f"{key}_axis") or len(raw_shape(side)) == 1:
            continue
        how = f"チャンネルの軸の無い {space} 次元の空間" if axis is None else (
            f"{'先頭' if axis == 0 else '最後'}の軸をチャンネル (数は "
            f"{side['shape'][0]})、残りを {space} 次元の空間"
        )
        # 先頭の長い軸は, 時刻のこともある
        timed = choice.get("form") == "folder" and frames is None and (
            not stacked and len(raw_shape(side)) > 2
            and raw_shape(side)[0] > (CHANNEL_LIMIT if axis == 0 else 1)
        )
        again = (f"先頭の軸が時刻なら、「{OPTION_NAMES[FRAMES_OPTION]}」を "
                 "true にしてください。" if timed else "")
        findings.append(array_finding(
            "info", "channel_axis",
            f"{label}の 1 件の形 {raw_shape(side)} は、{how}として読みました。"
            "違う場合は、読み込みの設定の"
            f"「{OPTION_NAMES[f'{key}_axis']}」で選び直してください。{again}"
        ))
    if any(len(side["shape"]) == 4 for _, _, side in sides):
        findings.append(array_finding(
            "info", "space_3d",
            "空間が 3 次元の配列は、書き出しと推論に使えますが、選べる"
            "モデルの例がありません。モデルの作成の段階で、3 次元の畳み込み"
            "などを組み立ててください。"
        ))

    return findings


def frames_finding(frames: dict, read: str) -> dict:
    """
    1 つのファイルを時刻ごとの件に分けたことを伝える気付きを返す関数

    Parameters
    ----------
    frames: dict
        ファイルの数と時刻の数の幅 (array_choice の frames)
    read: str
        読んだ配列の名前と件数と形の文

    Returns
    ----------
    found: dict
        item_axis の気付き
    """
    least, most = frames["least"], frames["most"]
    counted = f"{least}" if least == most else f"{least} から {most}"
    found = array_finding(
        "info", "item_axis",
        f"1 つのファイルを 1 回の計算とし、先頭の軸を時刻として分けて、{read}と"
        f"読みました。ファイルは {frames['files']:,} 個で、時刻の数は {counted} "
        f"です。計算の名前を列 {FILE_COLUMN}、時刻の番号を列 {FRAME_COLUMN} に"
        "入れました。先頭の軸が時刻でない場合は、読み込みの設定の"
        f"「{OPTION_NAMES[FRAMES_OPTION]}」を false にしてください。",
        [FILE_COLUMN, FRAME_COLUMN]
    )

    return found


def choice_findings(
    choice: dict, sides: list[tuple], value: Optional[str] = None,
    named: Optional[str] = None
) -> list[dict]:
    """
    推定で決めた配列の気付きを返す関数

    Parameters
    ----------
    choice: dict
        配列の選び方の記録
    sides: list[tuple]
        入力と, あれば正解の, 鍵, 画面の呼び方, 説明の組
    value: Optional[str] = None
        1 件に 1 つの値の正解の列 (正解が配列か, 決まっていなければ None)
    named: Optional[str] = None
        value のうち, 設定や分析で選ばずに, 名前から決めた列

    Returns
    ----------
    findings: list[dict]
        guessed_arrays (設定か名前で決まり, 使っていない配列も無ければ
        出さない) と, held_arrays (検証用とテスト用に分けた配列) の気付き
    """
    names = [side["name"] for _, _, side in sides]
    names += [] if value is None else [value]
    read = "、".join(
        [f"{label}は {side['name']}" for _, label, side in sides]
        + ([] if named is None else [f"正解は {named}"])
    )
    left, guessed = choice.get("left"), choice.get("guessed")
    findings: list[dict] = []
    if choice.get("held") and len(names) > 1:
        findings.append(array_finding(
            "info", "held_arrays",
            f"検証用やテスト用に分けた配列 {'、'.join(choice['held'])} は使って"
            f"いません。検証用とテスト用の件は、{names[0]} と "
            f"{names[1]} から分割の設定で取り分けます。分けた配列の"
            "件も使う場合は、先頭の軸でつないで 1 つの配列にし、保存し直して"
            "ください。"
        ))

    unused, grids = choice.get("unused") or [], choice.get("grids") or []
    if not left and not guessed and not unused and not grids:
        return findings
    again = (f"読み込みの設定の「{OPTION_NAMES['input']}」と"
             f"「{OPTION_NAMES['target']}」で選び直してください。")
    if choice.get("missed"):
        message = (
            f"読み込みの設定で選んだ入力の配列 {choice['missed']} が無いので、"
            f"1 つだけある配列 {sides[0][2]['name']} を入力として読みました。"
            f"違う場合は、{again}"
        )
    else:
        head = "配列の名前から決められないので" if guessed else (
            "配列の名前から"
        )
        # 計算の座標 (x と y) などを選んだときに気付けるように
        doubt = f"違う場合は、{again}"
        if left:
            doubt = (f"これより軸の多い配列 {'、'.join(left)} もあります。座標"
                     f"の格子などを選んでいる場合は、{again}")
            if {*left} <= {*unused}:
                doubt += extra_advice(unused)
        elif unused:
            doubt = extra_advice(unused) + (
                f"入力と正解が違う場合は、{again}"
            )
        if grids:
            doubt = f"{'、'.join(grids)} は、座標とみなして使っていません。{doubt}"
        message = f"{head}、{read} として読みました。{doubt}"
    findings.append(array_finding(
        "warning" if left else "info", "guessed_arrays", message
    ))

    return findings


def unread_finding(data: Data) -> Optional[dict]:
    """
    .npz の 1 つの配列だけを表として読んだときに, 使っていないほかの配列を伝える気
    付きを返す関数

    Parameters
    ----------
    data: Data
        表のデータ

    Returns
    ----------
    found: Optional[dict]
        unread_arrays の気付き (使っていない配列が無ければ None). 表の行と件数の同
        じ配列か, 場のような 3 次元以上の配列があれば, 使うつもりのことが多いので
        警告にし, 名前も先に並べる
    """
    record = data.source.get("unread_arrays")
    if not record:
        return None
    rows = len(data.frame)
    wanted = [item for item in record["arrays"]
              if item["shape"][:1] == [rows] or len(item["shape"]) >= 3]
    others = [item for item in record["arrays"] if item not in wanted]
    names = [
        "{} ({})".format(item["name"], " x ".join(
            f"{size:,}" for size in item["shape"]
        ) or "1 つの値") for item in wanted + others
    ]
    more = len(names) - UNREAD_LIMIT
    listed = "、".join(names[:UNREAD_LIMIT]) + (
        f" と、ほかの {more:,} 個の配列" if more > 0 else ""
    )
    how = (
        f"「読み込み」で「{LOADER_NAMES['array_file']}」を選んで、登録し直して"
        "ください。1 行を 1 件とする表で使う場合は、" if record["as_arrays"]
        else ""
    )
    found = array_finding(
        "warning" if wanted else "info", "unread_arrays",
        f"このファイルのうち、配列 {record['read']} だけを表として読みました。"
        f"{listed} は使っていません。一緒に使う場合は、{how}全ての列を 1 つの "
        "csv にまとめて、登録し直してください。"
    )

    return found


def group_finding(
    data: Data, groups: list[str], classified: bool = False
) -> dict:
    """
    同じ計算や対象から取った件を, 同じ分割に入れるかを問う気付きを返す
    関数

    Parameters
    ----------
    data: Data
        数値の配列のデータ
    groups: list[str]
        グループの分割に使える列
    classified: bool = False
        クラスを予測する課題か (例に挙げる指標が変わる)

    Returns
    ----------
    found: dict
        grouped_items の気付き
    """
    # 使える列があればその名前, 無ければ列の足し方
    choice = data.source.get("array_choice") or {}
    method = SPLIT_METHOD_NAMES["group"]
    frames = choice.get("frames")
    if frames is not None and frames["files"] == 1:
        # 新しい計算での当たり方は, 1 回の計算からは測れない
        found = array_finding(
            "warning", "grouped_items",
            "計算が 1 回分だけなので、時刻の順に並べて、後ろの時刻を検証用と"
            "テスト用にする下書きにしました。分かるのは同じ計算の先の時刻での"
            "誤差です。境目の時刻は学習に使った時刻とよく似ているので、別の計算で"
            "は、誤差がこれより大きくなることがあります。計算を 2 回分以上入れると"
            "、計算ごとに分けて確かめられます。", [FRAME_COLUMN]
        )
        return found
    if frames is not None:
        found = array_finding(
            "info", "grouped_items",
            "同じ計算の隣の時刻どうしはよく似ているので、計算ごと (列 "
            f"{FILE_COLUMN}) に分ける下書きにしました。無作為に分けると、よく"
            "似た件が学習用とテスト用の両方に入り、誤差が実際より小さく出ます。",
            [FILE_COLUMN, *(name for name in groups if name != FILE_COLUMN)]
        )
        return found
    if groups:
        how = (f"分割を「{method}」にし、グループの列を選んでください "
               f"(選べる列: {'、'.join(groups)})。")
    elif choice.get("labeled") and choice.get("single") == FOLDER_COLUMN:
        how = (f"フォルダの名前 (列 {FOLDER_COLUMN}) が計算や対象の名前なら、"
               f"分割を「{method}」にし、グループの列に {FOLDER_COLUMN} を"
               "選んでください。")
    elif choice.get("stacked"):
        how = ("件ごとに、どの計算から取ったかの番号を並べた 1 次元の配列の "
               f".npy を足し、分割を「{method}」にしてください。")
    elif data.source.get("root"):
        how = (f"直下の {METADATA_TABLE} に、どの計算や対象の件かを書いた列を"
               f"足し、分割を「{method}」にしてください。")
    else:
        how = ("件ごとに、どの計算から取ったかの番号を並べた 1 次元の配列を "
               f".npz に足し、分割を「{method}」にしてください。")
    metric = "accuracy が実際より高く" if classified else (
        "RMSE が実際より小さく"
    )
    found = array_finding(
        "info", "grouped_items",
        "同じ計算や同じ対象から取った件はありますか。ある場合に無作為に"
        f"分けると、よく似た件が学習用とテスト用の両方に入り、{metric}"
        f"出ます。{how}",
        groups
    )

    return found


def register_arrays() -> None:
    """
    数値の配列の読み込みを登録する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 つのファイルと, 1 件 1 ファイルのフォルダ
    axis = (
        "none (無い)、first (1 件の配列の先頭)、last (最後) のどれか。"
        "省略すると形から推定"
    )
    axes = {"input_axis": f"入力のチャンネルの軸。{axis}",
            "target_axis": f"正解のチャンネルの軸。{axis}"}
    register_loader(Loader(
        "array_file", "array", (".npz", ".npy"), sniff_array_file,
        load_array_file,
        {"input": "入力にする配列の名前 (省略すると x や input などの名前か、"
                  "最初の配列)",
         "target": "正解にする配列の名前 (省略すると y や target などの"
                   "名前か、入力と件数の同じ残りの配列。1 件に 1 つの値の"
                   "配列も選べる)",
         **axes,
         EXTRA_OPTION: "入力と正解のほかの配列も、1 件ごとの配列として読むか "
                       "(true か false。省略すると false)。力、形、温度から動い"
                       "た量を求めるように、1 件に何種類もの配列を使うときに選ぶ"},
        "数値の配列 (先頭の軸に件を並べた配列を、入力と正解の 2 つ入れた "
        ".npz。件数と同じ長さの 1 次元の配列は、グループや、1 件に 1 つの値の"
        "正解などの列として読む)"
    ))
    register_loader(Loader(
        "array_folder", "array", ARRAY_EXTENSIONS, sniff_array_folder,
        load_array_folder,
        {"folders": "フォルダの分け方 (既定 class。class は .npy を 1 つずつ別の"
                    "件とし、フォルダの名前をクラスにする。pair は、"
                    "force/0001.npy と heat/0001.npy のように名前の 1 か所だけが"
                    "違う .npy を 1 件にまとめる。pair_folder はフォルダの名前、"
                    "pair_file はファイルの名前だけを、違う所とみなす。stacked "
                    "は、force.npy と moved.npy のように、全ての件をまとめた "
                    ".npy を配列ごとに置いたもの。省略しても、入力と正解の名前"
                    "が X.npy と y.npy のように分かれば stacked に、配列が 2 つ"
                    "以上入った .npz を並べたフォルダは、1 つの .npz を 1 件と"
                    "する pair にする)",
         "input": "組として読むときの、入力にする配列の種類の名前 (force など。省"
                  "略すると input や x などの名前か、最初の名前)",
         "target": "正解の配列の場所か、正解の値を書いた metadata.csv の列 "
                   "(省略すると y や target などの名前の列か、場所を書いた"
                   "1 つだけの列)。組として読むときは、正解にする配列の種類の"
                   "名前 (moved など)",
         **axes,
         "split_frames": "1 つの .npy に 1 回の計算の全ての時刻が並ぶとき (先頭の"
                        "軸が時刻)、時刻ごとの件に分けるか (true か false。省略"
                        "すると、軸が 5 つ以上ある .npy だけを分ける)",
         "item_length": "件ごとに長さの違う配列を、そろえる長さ (短い件は後ろを"
                        "埋め、長い件は切る。配列の種類ごとに変えるなら、"
                        "mel=300, wave=76800 のように書く。省略すると、軸が 2 "
                        "つまでの配列を、一番長い件に合わせる)",
         "length_fill": "短い件の後ろの埋め方 (mean はその件の平均、zero は 0、"
                        "edge は端の値。省略すると mean。値が全て整数の配列は、"
                        "番号や印のことがあるので、mean でも 0 で埋める)",
         "length_cut": "長い件を切るときに残す所 (start は先頭、center は真ん中。"
                       "省略すると start)",
         "follow_links": FOLLOW_LINKS_HELP},
        f"数値の配列のフォルダ ({INPUT_FOLDER} と {TARGET_FOLDER} に、1 件 "
        "1 ファイルの .npy を同じファイル名で置く。直下の metadata.csv の列 "
        "file_name に入力の場所、別の列に正解の場所か値を書いてもよい。計算や"
        "クラスごとのフォルダに分けて置けば、フォルダの名前を列 "
        f"{FOLDER_COLUMN} に入れる。1 件に使う配列を 1 つの .npz にまとめ、"
        "run_000.npz、run_001.npz のように並べたフォルダも読む)"
    ))


register_arrays()
