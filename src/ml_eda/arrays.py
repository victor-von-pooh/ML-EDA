"""
数値の配列の読み込みと分析. 1 件が決まった形の数値の配列のデータ (計算の
結果や, 温度や流れの場の観測など) を, 入力と正解の組として読む

画面 (ML-Fathom) が使う入り口は次の通り.

- 読み込み: load_data(場所, "array_file" か "array_folder"). 設定は input,
  target (入力と正解に使う配列の名前), input_axis, target_axis (チャンネルの
  軸. none, first, last のどれか). 省いた設定は推定する
- 選べる配列と推定の結果: profile(data)["items"]. candidates が設定 input と
  target の選択肢, input と target が読んだ配列の説明 (name, shape,
  channel_axis, channels と, チャンネルごとの stats), groups がグループの
  分割に使える列, recommended が既定の前処理 (レシピにそのまま足せる)
- 1 件の中身: 入力は data.load_item(i), 正解は
  data.file_loader(data.frame["target"].iloc[i]). どちらも (チャンネル,
  空間...) の float32 で, 値は元の単位. 空間の軸の数は len(shape) - 1
- 前処理の前と後: preview_items. after は標準化した入力
- 書き出し: 目的変数を列 target, タスクを regression にし, 正解の手順に
  align_array を置く
"""
import os
import re
import zipfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import pandas as pd

from ml_eda.arrayprep import (
    channel_stats, channels_first, dtype_reason, raw_shape, read_array,
    read_header, to_float32
)
from ml_eda.arraytarget import ARRAY_STEP, TARGET_COLUMN
from ml_eda.audio import pointed_keys
from ml_eda.data import Data
from ml_eda.loaders import (
    FOLLOW_LINKS_HELP, Loader, check_inside, error_reason, register_loader
)
from ml_eda.media import (
    EXAMPLES, MAX_FILES, METADATA_FILE, METADATA_KINDS, METADATA_TABLE,
    attach_metadata, count_files, link_base, list_files, metadata_findings,
    metadata_key, read_metadata
)
from ml_eda.names import (
    LOADER_NAMES, OPTION_NAMES, SPLIT_METHOD_NAMES, quoted_step
)

# 1 件 1 ファイルの配列の拡張子
ARRAY_EXTENSIONS = (".npy",)

# フォルダの置き方の, 入力と正解のフォルダの名前
INPUT_FOLDER = "inputs"
TARGET_FOLDER = "targets"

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

# 学習に要るメモリの見込み (float32 での大きさの倍数) と, 使ってよい
# 搭載メモリの割合
MEMORY_FACTOR = 3
MEMORY_SHARE = 0.5

# チャンネルごとの統計を求めるときに読む件の数の上限
STATS_ITEMS = 200

# .npz の 1 次元の配列のうち, 件ごとの列にする numpy の型の種類 (真偽値,
# 整数, 小数, 文字, 日時)
COLUMN_KINDS = "biufUSM"

# 選べる正解の配列があるときの直し方
CHOOSE_TARGET = (
    f"読み込みの設定の「{OPTION_NAMES['target']}」で、正解の配列を選んで"
    "ください。"
)

# 書き出せる課題の説明 (正解の配列が無いときと, レシピが合わないとき)
ARRAY_TASKS = (
    "数値の配列のデータで書き出せるのは、正解も数値の配列の課題だけです。"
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
    # .npz は .npy を集めた zip なので, 頭だけを読む
    if path.suffix.lower() == ".npy":
        with path.open("rb") as file:
            headers = {path.stem: read_header(file)}
        return headers
    headers = {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if member.endswith(".npy"):
                with archive.open(member) as file:
                    headers[member.removesuffix(".npy")] = read_header(file)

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
        2 次元以上 (先頭の軸が件) の数値の配列
    """
    # 1 次元の配列は件ごとの列 (グループなど) として読む
    names = [
        name for name, (shape, dtype) in headers.items()
        if len(shape) >= 2 and dtype_reason(dtype) is None
    ]

    return names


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
    # 3 次元以上の配列があるときだけ, 表としての読み込み (0.8) より先に.
    # 2 次元だけの .npz は表として読むのを先にし, 選び直せるようにする
    if not path.is_file() or path.suffix.lower() not in (".npz", ".npy"):
        return 0.0
    headers = file_headers(path)
    shapes = [headers[name][0] for name in array_names(headers)]
    if any(len(shape) >= 3 for shape in shapes):
        return 0.85

    # 先頭の配列がオブジェクトか複素数なら, 表としても読めないので,
    # 直し方を伝えるエラーを出すこの読み込みを先に
    first = next(iter(headers.values()), None)
    if first is not None and (first[1].hasobject or first[1].kind == "c"):
        return 0.85
    score = 0.3 if shapes and path.suffix.lower() == ".npz" else 0.0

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


def choose_arrays(headers: dict, given: dict, name: str) -> dict:
    """
    入力と正解に使う配列を, 設定か, 名前と件数から決める関数

    Parameters
    ----------
    headers: dict
        file_headers の結果
    given: dict
        設定で選んだ名前 (input と target. 無ければ推定)
    name: str
        エラーの文に書くファイルの名前

    Returns
    ----------
    chosen: dict
        input, target (決まらなければ None), candidates (選べる配列),
        guessed (名前でも設定でもなく, 並びの順と件数で決めたもの. input と
        target の並び), absent (設定にあるがファイルに無い正解の名前)

    Raises
    ----------
    ValueError
        入力にできる配列が無い場合と, 設定の入力の配列が無い場合, 入力と
        正解が同じ配列の場合
    """
    # 名前で探すときだけ, 読めない型の配列も選ぶ (黙って別の配列を使わずに,
    # 型の直し方を伝えて止めるため)
    usable = array_names(headers)
    broken = [
        key for key, (shape, dtype) in headers.items()
        if shape and dtype_reason(dtype) is not None
        and (dtype.hasobject or len(shape) >= 2)
    ]
    guessed = []

    # 入力は設定, 名前, 最初の配列の順
    source = given.get("input") or None
    if source is not None and source not in headers:
        raise ValueError(
            f"{name} に配列 {source} がありません。読み込みの設定の"
            f"「{OPTION_NAMES['input']}」で、ある配列 "
            f"({'、'.join(usable) or '無し'}) から選び直してください。"
        )
    if source is None:
        source = pick_named(usable + broken, INPUT_NAMES)
    if source is None:
        wanted = given.get("target") or pick_named(usable, TARGET_NAMES)
        others = [key for key in usable if key != wanted] or usable or broken
        if not others:
            raise ValueError(
                f"{name} に 2 次元以上の数値の配列がありません。先頭の軸に"
                "件を並べた配列を入れて、保存し直してください。"
            )
        source = others[0]
        if len(usable) > 1:
            guessed.append("input")

    # 正解は設定, 名前, 入力と件数の同じ残りが 1 つだけならその配列の順
    target = given.get("target") or None
    absent = target if target is not None and target not in headers else None
    if absent is not None:
        target = None
    elif target is None:
        rest = [key for key in usable if key != source]
        target = pick_named(
            rest + [key for key in broken if key != source], TARGET_NAMES
        )
        same = [key for key in rest
                if headers[key][0][:1] == headers[source][0][:1]]
        if target is None and len(same) == 1:
            target = same[0]
            guessed.append("target")
    if target == source:
        raise ValueError(
            f"入力と正解に同じ配列 {source} を選んでいます。別の配列を"
            "選んでください。"
        )
    chosen = {
        "input": source, "target": target, "candidates": usable,
        "guessed": guessed, "absent": absent,
    }

    return chosen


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


def describe_side(
    name: str, shape: tuple, given: Optional[str], option: str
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
    axis = (
        guess_channel_axis(shape) if given is None else CHANNEL_AXES[given]
    )
    space = len(shape) - (axis is not None)
    if not 1 <= space <= SPACE_LIMIT:
        raise ValueError(
            f"配列 {name} の 1 件の形 {shape} は、チャンネルの軸を除くと "
            f"{space} 次元です。扱えるのは 1 次元から {SPACE_LIMIT} 次元まで"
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
    # float32 での大きさ (1 つの値が 4 バイト) の 3 倍を見込む
    values = count * sum(int(np.prod(side["shape"])) for side in sides)
    needed = values * 4 * MEMORY_FACTOR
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


def check_finite(
    names: list[str], low: np.ndarray, high: np.ndarray
) -> None:
    """
    NaN か無限大のある件を, 名前を挙げて止める関数

    Parameters
    ----------
    names: list[str]
        件の名前
    low: np.ndarray
        件ごとの最小値
    high: np.ndarray
        件ごとの最大値

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        NaN か無限大のある件がある場合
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
    path: Path, headers: dict, count: int, used: list
) -> tuple[dict[str, np.ndarray], list[str]]:
    """
    .npz の, 件と同じ長さの 1 次元の配列を, 件ごとの列として読む関数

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

    Returns
    ----------
    found: tuple[dict[str, np.ndarray], list[str]]
        列の名前から値と, オブジェクトの型なので読まなかった配列の名前

    Raises
    ----------
    ValueError
        読み込みが作る列と名前が重なる場合
    """
    # 件ごとの値だけ. 長さの違うもの (座標の軸など) は読まない
    made = METADATA_KINDS["array"]["made"]
    names = [
        name for name, (shape, dtype) in headers.items()
        if shape == (count,) and name not in used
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
            values = archive[name]
            columns[name] = (
                np.char.decode(values, "utf-8") if values.dtype.kind == "S"
                else values
            )
    found = (columns, skipped)

    return found


def load_array_file(path: Path, **options: Any) -> Data:
    """
    数値の配列を集めた 1 つのファイルを読む関数

    Parameters
    ----------
    path: Path
        .npz (先頭の軸が件. 入力と正解の配列を持つ) か, 入力だけの .npy
    **options: Any
        input, target (入力と正解の配列の名前. 配列が 1 つだけの .npy では
        使わない), input_axis, target_axis (チャンネルの軸. none, first,
        last). 省くと推定する

    Returns
    ----------
    data: Data
        1 行が 1 件の数値の配列のデータ. 列は path (件の名前. x[0] など),
        target (正解の件の名前. 正解があるときだけ), 件ごとの最小, 最大,
        平均と, .npz の件と同じ長さの 1 次元の配列 (グループなど). 入力は
        load_item, 正解は file_loader に target の値を渡して読む. 正解の
        配列が決まらなければ入力だけを読む (推論の入力と, 画面で正解を選ぶ
        前のため)

    Raises
    ----------
    ValueError
        読めない配列 (オブジェクト, 複素数, NaN か無限大), 入力と正解の
        件数の違い, 件の無い配列, メモリに載らない量, 設定のエラーの場合と,
        フォルダを渡した場合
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
    given = {"input": options.get("input"), "target": options.get("target")}
    if path.suffix.lower() == ".npy":
        given = {}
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
        if len(headers[name][0]) < 2:
            raise ValueError(
                f"{path.name} の配列 {name} は {len(headers[name][0])} 次元"
                "です。入力と正解には、先頭の軸に件を並べた 2 次元以上の"
                "配列を選んでください。"
            )
    count = headers[names[0]][0][0]
    check_counts(headers, names)
    axes = {"input_axis": options.get("input_axis"),
            "target_axis": options.get("target_axis")}
    sides = [
        describe_side(name, headers[name][0][1:], axes[option], option)
        for name, option in zip(names, axes)
    ]
    check_memory(count, sides)

    # 中身の読み込み (元の型の配列は float32 にしたら手放す) と件の確認
    blocks = []
    frame = pd.DataFrame({
        key: [f"{name}[{index}]" for index in range(count)]
        for key, name in zip(("path", TARGET_COLUMN), names)
    })
    for key, name in zip(("path", TARGET_COLUMN), names):
        block = read_block(path, name)
        flat = block.reshape(count, -1)
        low, high = flat.min(axis=1), flat.max(axis=1)
        check_finite(frame[key].tolist(), low, high)
        columns = stats_columns(
            low, high, flat.mean(axis=1, dtype=np.float64),
            "" if key == "path" else f"{TARGET_COLUMN}_"
        )
        frame = frame.assign(**columns)
        blocks.append(block)
    extra, skipped = (
        column_arrays(path, headers, count, names)
        if path.suffix.lower() == ".npz" else ({}, [])
    )
    frame = frame.assign(**extra)

    # 入力は行の位置, 正解は列 target の値 (y[3] など) で読む
    data = Data(
        kind="array", frame=frame, roles=array_roles(names),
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
    data.source = array_source(sides, chosen, skipped)

    return data


def check_counts(headers: dict, names: list[str]) -> None:
    """
    入力と正解の件数を, 中身を読まずに確かめる関数

    Parameters
    ----------
    headers: dict
        file_headers の結果
    names: list[str]
        入力の配列の名前と, あれば正解の配列の名前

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
    raise ValueError(
        f"入力の配列 {names[0]} は {counts[0]} 件、正解の配列 {names[1]} は "
        f"{counts[1]} 件で、件数が違います ({names[long]}[{counts[short]}] "
        "から後に、組になる件がありません)。先頭の軸に同じ件を同じ順に"
        "並べて、保存し直してください。"
    )


def read_block(path: Path, name: str) -> np.ndarray:
    """
    .npz か .npy から, 1 つの配列を float32 で読む関数

    Parameters
    ----------
    path: Path
        ファイル
    name: str
        .npz の中の配列の名前

    Returns
    ----------
    block: np.ndarray
        (件数, 元の軸の並び) の float32 の配列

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
            block = to_float32(archive[name])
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


def array_roles(names: list) -> dict:
    """
    数値の配列の表の, 列の役割を返す関数

    Parameters
    ----------
    names: list
        入力と, あれば正解の配列の名前

    Returns
    ----------
    roles: dict
        path (件の名前の列) と, 正解があれば target
    """
    # 目的変数の列は, 正解の件の名前の列
    roles = {"path": "path"}
    if len(names) > 1:
        roles["target"] = TARGET_COLUMN

    return roles


def array_source(sides: list[dict], chosen: dict, skipped: list) -> dict:
    """
    読み込みの記録のうち, 配列の説明と選び方を作る関数

    Parameters
    ----------
    sides: list[dict]
        入力と, あれば正解の説明 (describe_side)
    chosen: dict
        選んだ配列 (candidates, guessed, absent)
    skipped: list
        型のため読まなかった配列の名前

    Returns
    ----------
    source: dict
        arrays (dataset.yaml にそのまま書く input と target. 正解が
        無ければ target は None) と, array_choice (candidates, guessed,
        absent, skipped)
    """
    source = {
        "arrays": {
            "input": sides[0],
            "target": sides[1] if len(sides) > 1 else None,
        },
        "array_choice": {
            "candidates": list(chosen["candidates"]),
            "guessed": list(chosen["guessed"]),
            "absent": chosen["absent"], "skipped": list(skipped),
        },
    }

    return source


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
            Path(key).suffix.lower() in ARRAY_EXTENSIONS for key in given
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
            list_files(folder, ARRAY_EXTENSIONS) if folder.is_dir() else []
        )
    }

    return files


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
    # 決めた置き方 (inputs のフォルダか, 正解の配列の場所を書いた正解の
    # 表) なら高く. 他は, 配列が半分以上のフォルダだけを低く (点群や画像の
    # 読み込みがあればそちらを使うため)
    if not path.is_dir():
        return 0.0
    if folder_files(path, INPUT_FOLDER):
        return 0.85
    files = list_files(path, ARRAY_EXTENSIONS)
    if not files:
        return 0.0
    table = path / METADATA_TABLE
    if table.is_file() and place_columns(read_metadata(table, "array")):
        return 0.85
    score = 0.4 if len(files) >= 0.5 * max(count_files(path), 1) else 0.0

    return score


def pair_folders(
    inputs: dict[str, Path], targets: dict[str, Path]
) -> list[Path]:
    """
    入力のフォルダと正解のフォルダの, 同じ名前のファイルを組にする関数

    Parameters
    ----------
    inputs: dict[str, Path]
        入力の folder_files
    targets: dict[str, Path]
        正解の folder_files

    Returns
    ----------
    paired: list[Path]
        入力の順の正解のファイル

    Raises
    ----------
    ValueError
        片方にしか無いファイルがある場合
    """
    # 片方だけの件は, 除かずに名前を挙げて止める (件数の違いは, 保存の
    # 失敗か名前の付け間違いのことが多いため)
    alone = [
        (f"{TARGET_FOLDER} に組の無い入力",
         [name for name in inputs if name not in targets]),
        (f"{INPUT_FOLDER} に組の無い正解",
         [name for name in targets if name not in inputs]),
    ]
    found = "、".join(
        f"{label}が {len(names)} 件 (例: {named_examples(names)})"
        for label, names in alone if names
    )
    if found:
        raise ValueError(
            f"入力と正解のファイルが対応しません。{found} あります。同じ件は "
            f"{INPUT_FOLDER} と {TARGET_FOLDER} に同じファイル名で置き、組の"
            "無いファイルは除いてから、選び直してください。"
        )
    paired = [targets[name] for name in inputs]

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
            f"{named_examples(alone)})。列 {METADATA_FILE} に入力の場所、列 "
            f"{column} に正解の場所を、選んだフォルダからの場所 "
            "(after/0001.npy など) で書いてください。正解の無い入力は、"
            "ファイルをフォルダから除いてください。"
        )
    paired = [places[pointed[key]] for key in keys]

    return paired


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
        読み込みの設定 (target)

    Returns
    ----------
    pairs: dict
        files (入力と, あれば正解のファイルの並び), names (入力と, あれば
        正解の名前), column (正解に使った表の列. 使わなければ None),
        candidates (正解に選べる表の列と, あれば targets のフォルダ),
        absent (設定にあるが選べない名前), capped (読むファイルの数の
        上限に達したか)

    Raises
    ----------
    ValueError
        入力のファイルが無い場合と, 組にできない場合
    """
    # 表の列が指すファイルは正解の候補なので, 入力の件にしない
    every = list_files(root, ARRAY_EXTENSIONS)
    places = {metadata_key(file.relative_to(root).as_posix()): file
              for file in every}
    columns = place_columns(table) if table is not None else []
    pointed = {
        key for name in columns for key in pointed_keys(table, name)
    }
    inside = folder_files(root, INPUT_FOLDER)
    targets = folder_files(root, TARGET_FOLDER)
    taken = set(targets.values())
    inputs = {
        key: file for key, file in (inside or places).items()
        if file not in taken
        and metadata_key(file.relative_to(root).as_posix()) not in pointed
    }
    if not inputs:
        raise ValueError(
            f"{root.name} に入力の配列 (.npy) がありません。入力を "
            f"{INPUT_FOLDER}、正解を {TARGET_FOLDER} のフォルダに、同じ"
            "ファイル名で置いてから、選び直してください。"
        )

    # 正解は設定の列, 名前の合う列, 1 つだけの列, targets のフォルダの順.
    # フォルダは, 設定でその名前を選んだか, 表に正解の列が無いときだけ
    given = options.get("target") or None
    foldered = bool(inside and targets) and (
        given == TARGET_FOLDER or (given is None and not columns)
    )
    column = given if given in columns else None
    if given is None:
        column = pick_named(columns, TARGET_NAMES) or (
            columns[0] if len(columns) == 1 else None
        )
    pairs: dict = {
        "files": [list(inputs.values())],
        "names": [INPUT_FOLDER if inside else INPUT_LABEL],
        "column": column,
        "candidates": columns + (
            [TARGET_FOLDER] if inside and targets else []
        ),
        "absent": None if foldered or given == column else given,
        "capped": MAX_FILES <= (
            max(len(inside), len(targets)) if inside else len(every)
        ),
    }
    if column is not None:
        pairs["files"].append(pair_table(
            root, table, column, pairs["files"][0], places
        ))
        pairs["names"].append(column)
    elif foldered:
        pairs["files"].append(pair_folders(inputs, targets))
        pairs["names"].append(TARGET_FOLDER)

    return pairs


def common_file_shape(
    files: list[Path], places: list[str], base: Optional[Path]
) -> tuple:
    """
    1 件 1 ファイルの配列の形を, 全ての件で同じことを確かめて返す関数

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
    shape: tuple
        元の軸の並びの 1 件の形

    Raises
    ----------
    ValueError
        外を指すリンク, 読めないファイル, 数値でない配列, 形の違う件が
        ある場合
    """
    # 頭だけを読み, 型と形の確認
    shapes = []
    for file, place in zip(files, places):
        check_inside(base, file, place)
        try:
            with file.open("rb") as stream:
                shape, dtype = read_header(stream)
        except (ValueError, OSError, EOFError) as error:
            raise ValueError(
                f"{place} を読めません "
                f"({error_reason(error).removesuffix('。')})。"
            ) from error
        reason = dtype_reason(dtype)
        if reason is not None:
            raise ValueError(f"{place} は{reason}")
        shapes.append(shape)

    # 最も多い形と違う件を挙げる (先頭の件だけが違うときも, その件を
    # 挙げるため)
    common = Counter(shapes).most_common(1)[0][0]
    odd = [f"{place} {shape}" for place, shape in zip(places, shapes)
           if shape != common]
    if odd:
        raise ValueError(
            f"件ごとに大きさが違います。最も多い形 {common} と違う件が "
            f"{len(odd)} 件あります (例: {named_examples(odd)})。同じ大きさに"
            "切り出すか、そろえて保存し直してください。"
        )

    return common


def file_stats(
    files: list[Path], places: list[str]
) -> Iterator[tuple[float, float, float]]:
    """
    ファイルごとの最小, 最大, 平均を順に返す関数

    Parameters
    ----------
    files: list[Path]
        .npy のファイル
    places: list[str]
        読むディレクトリからの場所

    Returns
    ----------
    stats: Iterator[tuple[float, float, float]]
        最小, 最大, 平均

    Raises
    ----------
    ValueError
        中身を読めない場合 (途中で切れたファイルなど)
    """
    for file, place in zip(files, places):
        try:
            array = read_array(file)
        except (ValueError, OSError, EOFError) as error:
            raise ValueError(
                f"{place} を読めません "
                f"({error_reason(error).removesuffix('。')})。"
            ) from error
        yield (float(array.min()), float(array.max()),
               float(array.mean(dtype=np.float64)))


def load_array_folder(path: Path, **options: Any) -> Data:
    """
    1 件 1 ファイルの配列 (.npy) を集めたディレクトリを読む関数

    入力と正解の組は, inputs と targets のフォルダの同じファイル名か, 直下の
    正解の表 (metadata.csv) の file_name と正解の場所の列で決める

    Parameters
    ----------
    path: Path
        ディレクトリ
    **options: Any
        target (正解の場所を書いた正解の表の列), input_axis, target_axis
        (チャンネルの軸. none, first, last), follow_links (既定 False.
        True なら外を指すリンクの先も読む)

    Returns
    ----------
    data: Data
        1 行が 1 件の数値の配列のデータ. 列は path (入力の場所), target
        (正解の場所. 正解があるときだけ. 表の列の名前によらず target に
        そろえる), 件ごとの最小, 最大, 平均と, 正解の表の残りの列
        (グループなど). 中身の読み方は load_array_file と同じ

    Raises
    ----------
    ValueError
        組にできないファイル, 形の違う件, 読めない配列 (オブジェクト,
        複素数, NaN か無限大), メモリに載らない量, 設定と正解の表のエラーの
        場合
    """
    # 正解の表と組. ルートは絶対パス
    root = path.absolute()
    if not root.is_dir():
        raise ValueError(
            f"{path.name} はフォルダではありません。{INPUT_FOLDER} と "
            f"{TARGET_FOLDER} を入れたフォルダを選んでください。"
        )
    base = link_base(root, options)
    table = None
    if (root / METADATA_TABLE).is_file():
        check_inside(base, root / METADATA_TABLE, METADATA_TABLE)
        table = read_metadata(root / METADATA_TABLE, "array")
    pairs = folder_pairs(root, table, options)
    places = [
        [file.relative_to(root).as_posix() for file in files]
        for files in pairs["files"]
    ]

    # 頭だけで形と量を確かめてから, 中身を 1 件ずつ読んで値の確認
    axes = {"input_axis": options.get("input_axis"),
            "target_axis": options.get("target_axis")}
    sides = [
        describe_side(
            name, common_file_shape(files, listed, base), axes[option],
            option
        )
        for name, files, listed, option in zip(
            pairs["names"], pairs["files"], places, axes
        )
    ]
    check_memory(len(places[0]), sides)
    frame = pd.DataFrame(dict(zip(("path", TARGET_COLUMN), places)))
    for prefix, files, listed in zip(
        ("", f"{TARGET_COLUMN}_"), pairs["files"], places
    ):
        low, high, mean = np.array(list(file_stats(files, listed))).T
        check_finite(listed, low, high)
        frame = frame.assign(**stats_columns(low, high, mean, prefix))

    # 正解の表の残りの列 (グループなど)
    record = None
    if table is not None:
        rest = table.drop(columns=[pairs["column"]] if pairs["column"]
                          else [])
        frame, record = attach_metadata(
            frame, rest, "array",
            {metadata_key(place) for listed in places for place in listed}
        )

    # 1 件はファイルから毎回読む (全てをメモリに置かない)
    data = Data(
        kind="array", frame=frame, roles=array_roles(pairs["names"]),
        item_loader=lambda i: read_place(
            root, frame["path"].iloc[i], base, sides[0]
        ),
        file_loader=None if len(sides) < 2 else (
            lambda place: read_place(root, place, base, sides[1])
        )
    )
    data.source = {
        "root": str(root), "capped": pairs["capped"],
        **array_source(sides, {**pairs, "guessed": []}, []),
    }
    if record is not None:
        # 正解の表だけを書き直したときも, 更新時刻が変わるように
        data.source["metadata"] = record
        data.source["modified"] = max(
            root.stat().st_mtime, (root / METADATA_TABLE).stat().st_mtime
        )

    return data


def read_place(
    root: Path, place: str, base: Optional[Path], side: dict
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
        入力か正解の説明 (describe_side)

    Returns
    ----------
    item: np.ndarray
        (チャンネル, 空間...) の float32 の配列
    """
    item = channels_first(
        read_array(check_inside(base, root / place, place)),
        side["channel_axis"]
    )

    return item


def missing_target_message(source: dict) -> str:
    """
    正解の配列が決まらないことと, 次にすることの文を返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source. array_choice を持つ)

    Returns
    ----------
    message: str
        起きたことと直し方
    """
    # 選べる配列があれば選び方, 入力だけなら正解の足し方 (フォルダは
    # ファイルの置き方)
    choice = source.get("array_choice") or {}
    used = source["arrays"]["input"]["name"]
    others = [name for name in choice.get("candidates") or []
              if name != used]
    absent = choice.get("absent")
    listed = f" (選べる配列: {'、'.join(others)})" if others else ""
    if absent:
        head = (f"読み込みの設定で選んだ正解の配列 {absent} がありません"
                f"{listed}。")
    elif others:
        head = f"正解にする配列を決められません{listed}。"
    else:
        head = f"入力の配列 {used} だけがあり、正解の配列がありません。"
    if others:
        fix = CHOOSE_TARGET
    elif source.get("root"):
        fix = (f"{ARRAY_TASKS}正解の配列を、{TARGET_FOLDER} のフォルダに"
               f"入力 ({INPUT_FOLDER}) と同じファイル名で置いてから、読み込み"
               "直してください。")
    else:
        fix = (f"{ARRAY_TASKS}入力と同じ件数の正解の配列をファイルに足して"
               "から、読み込み直してください。")
    message = head + fix

    return message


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
        正解の配列が無い場合と, 正解の配列を出すレシピでない場合
    """
    # 他の種類には決まりが無い
    if data.kind != "array":
        return
    if (data.source.get("arrays") or {}).get("target") is None:
        raise ValueError(missing_target_message(data.source))

    # 後の段階が読めるのは, 正解も配列のデータセットだけ (クラスや 1 つの
    # 数を出す課題は, 読む側の形が決まっていない)
    steps = recipe.get("target_steps") or []
    aligned = bool(steps) and steps[-1].get("op") == ARRAY_STEP
    if not aligned or recipe.get("target") != TARGET_COLUMN:
        raise ValueError(
            f"{ARRAY_TASKS}目的変数を列 {TARGET_COLUMN} にし、正解の手順に"
            f"{quoted_step(ARRAY_STEP)}を置いてください。"
        )


def describe_arrays(data: Data, seed: int = 0) -> dict:
    """
    数値の配列の種類の分析と気付きを求める関数 (profile の items)

    Parameters
    ----------
    data: Data
        数値の配列のデータ
    seed: int = 0
        統計を求める件を選ぶ乱数のシード

    Returns
    ----------
    result: dict
        kind, count (件数), input と target (名前, 形, チャンネルの軸と
        名前に, stats (チャンネルごとの name, mean, std, min, max) を
        足したもの. 正解が無ければ target は None), stat_items (統計を
        求めた件数), candidates (設定 input と target で選べる配列),
        groups (グループの分割に使える列), recommended (既定の前処理.
        レシピの task, target, item_steps, target_steps. 正解が無ければ
        None), findings (気付き)
    """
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
            (reader(places.iloc[index]) for index in chosen)
        )

    # グループの分割に使える列 (同じ値を持つ件があり, 値が 1 種類でない)
    made = METADATA_KINDS["array"]["made"]
    groups = [
        str(name) for name in data.frame.columns
        if name not in made
        and 1 < data.frame[name].nunique() < data.frame[name].count()
    ]
    choice = data.source.get("array_choice") or {}
    result = {
        "kind": data.kind, "count": count, **sides,
        "stat_items": len(chosen),
        "candidates": list(choice.get("candidates") or []),
        "groups": groups,
        "recommended": None if arrays["target"] is None else {
            "task": "regression", "target": TARGET_COLUMN,
            "item_steps": [{"op": "standardize_array"}],
            "target_steps": [{"op": ARRAY_STEP}],
        },
    }
    result["findings"] = array_findings(data, result)

    return result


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
        stats (チャンネルごとの name, mean, std, min, max) を足した説明
    """
    # 値は元の単位のまま
    found = channel_stats(items)
    described = {
        **side,
        "stats": [
            {"name": name, **{key: float(values[index])
                              for key, values in found.items()}}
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
        no_target_array, constant_channels, too_many_files,
        unlisted_arrays, missing_arrays, guessed_arrays, skipped_arrays,
        channel_axis, space_3d, grouped_items, neighbor_axes の気付き
        (直した方がよいものを先に)
    """
    # 正解が決まらないと書き出せない
    source = data.source
    choice = source.get("array_choice") or {}
    findings = []
    if result["target"] is None:
        findings.append(array_finding(
            "warning", "no_target_array", missing_target_message(source)
        ))
    if source.get("capped"):
        findings.append(array_finding(
            "warning", "too_many_files",
            f"ファイルが多いので、名前の順で先頭の {MAX_FILES} 件だけを"
            "読みました。"
        ))

    # 全ての件で同じ値のチャンネル
    for key, label in (("input", "入力"), ("target", "正解")):
        side = result[key]
        flat = [item["name"] for item in (side or {}).get("stats", [])
                if item["min"] == item["max"]]
        if flat:
            findings.append(array_finding(
                "warning", "constant_channels",
                f"{label}のチャンネル {'、'.join(flat)} は、調べた "
                f"{result['stat_items']} 件の全ての位置で同じ値です。"
                "保存し間違いでないかを確認し、要らなければ除いてください。"
            ))
    findings.extend(metadata_findings(source.get("metadata"), "array"))
    findings.extend(reading_findings(source, choice, result))

    # 分け方と並びの前提
    findings.append(group_finding(data, result["groups"]))
    findings.append(array_finding(
        "info", "neighbor_axes",
        "隣り合う要素を、隣どうしの位置として扱います。球面や不規則な格子の"
        "値では、端や粗い所の予測が悪くなることがあります。"
    ))

    return findings


def reading_findings(
    source: dict, choice: dict, result: dict
) -> list[dict]:
    """
    推定で決めた読み方 (使う配列とチャンネルの軸) の気付きを返す関数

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
        guessed_arrays, skipped_arrays, channel_axis, space_3d の気付き
    """
    # 名前で決められず, 並びの順と件数で選んだ配列
    findings = []
    sides = [(key, label, result[key])
             for key, label in (("input", "入力"), ("target", "正解"))
             if result[key] is not None]
    if choice.get("guessed"):
        read = "、".join(f"{label}は {side['name']}"
                         for _, label, side in sides)
        findings.append(array_finding(
            "info", "guessed_arrays",
            f"配列の名前から決められないので、{read} として読みました。違う"
            f"場合は、読み込みの設定の「{OPTION_NAMES['input']}」と"
            f"「{OPTION_NAMES['target']}」で選び直してください。"
        ))
    if choice.get("skipped"):
        findings.append(array_finding(
            "info", "skipped_arrays",
            f"配列 {'、'.join(choice['skipped'])} は Python のオブジェクトの"
            "型なので読んでいません。グループの列などに使うなら、文字か"
            "数値の型に直して保存し直してください。"
        ))

    # 設定で決めていないチャンネルの軸. チャンネルの軸の無い 1 次元と
    # 2 次元は, 取り違えにくいので伝えない
    options = source.get("options") or {}
    for key, label, side in sides:
        axis, space = side["channel_axis"], len(side["shape"]) - 1
        if options.get(f"{key}_axis") or (axis is None and space < 3):
            continue
        how = "チャンネルの軸の無い" if axis is None else (
            f"{'先頭' if axis == 0 else '最後'}の軸をチャンネル "
            f"({side['shape'][0]} つ) とした"
        )
        findings.append(array_finding(
            "info", "channel_axis",
            f"{label}の 1 件の形 {raw_shape(side)} を、{how} {space} 次元の"
            "配列として読みました。違う場合は、読み込みの設定の"
            f"「{OPTION_NAMES[f'{key}_axis']}」で選び直してください。"
        ))
    if any(len(side["shape"]) == 4 for _, _, side in sides):
        findings.append(array_finding(
            "info", "space_3d",
            "空間が 3 次元の配列は、書き出しと推論に使えますが、選べる"
            "モデルの例がありません。モデルの作成の段階で、3 次元の畳み込み"
            "などを組み立ててください。"
        ))

    return findings


def group_finding(data: Data, groups: list[str]) -> dict:
    """
    同じ計算や対象から取った件を, 同じ分割に入れるかを問う気付きを返す
    関数

    Parameters
    ----------
    data: Data
        数値の配列のデータ
    groups: list[str]
        グループの分割に使える列

    Returns
    ----------
    found: dict
        grouped_items の気付き
    """
    # 使える列があればその名前, 無ければ列の足し方
    method = SPLIT_METHOD_NAMES["group"]
    if groups:
        how = (f"分割を「{method}」にし、グループの列を選んでください "
               f"(選べる列: {'、'.join(groups)})。")
    elif data.source.get("root"):
        how = (f"直下の {METADATA_TABLE} に、どの計算や対象の件かを書いた列を"
               f"足し、分割を「{method}」にしてください。")
    else:
        how = ("どの計算や対象の件かを並べた、件数と同じ長さの 1 次元の配列を"
               f"ファイルに足し、分割を「{method}」にしてください。")
    found = array_finding(
        "info", "grouped_items",
        "同じ計算や同じ対象から取った件はありますか。ある場合に無作為に"
        "分けると、よく似た件が学習用とテスト用の両方に入り、RMSE が実際より"
        f"小さく出ます。{how}",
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
                   "名前か、入力と件数の同じ残りの配列)",
         **axes},
        "数値の配列 (先頭の軸に件を並べた配列を、入力と正解の 2 つ入れた "
        ".npz。件数と同じ長さの 1 次元の配列は、グループなどの列として読む)"
    ))
    register_loader(Loader(
        "array_folder", "array", ARRAY_EXTENSIONS, sniff_array_folder,
        load_array_folder,
        {"target": "正解の配列の場所を書いた metadata.csv の列 (省略すると "
                   "y や target などの名前の列か、1 つだけの列)",
         **axes, "follow_links": FOLLOW_LINKS_HELP},
        f"数値の配列のフォルダ ({INPUT_FOLDER} と {TARGET_FOLDER} に、1 件 "
        "1 ファイルの .npy を同じファイル名で置く。直下の metadata.csv の列 "
        "file_name に入力、別の列に正解の場所を書いてもよい)"
    ))


register_arrays()
