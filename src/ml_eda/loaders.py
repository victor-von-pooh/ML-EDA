import csv
import datetime as dt
import io
import json
import logging
import os
import re
import unicodedata
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
import pandas as pd

from ml_eda.arrayprep import dtype_reason
from ml_eda.conversations import conversation_text, is_conversation
from ml_eda.data import Data
from ml_eda.names import LOADER_NAMES
from ml_eda.recipe import COMPARES, apply_condition, as_text

# 開発者向けのログ (読めなかった元の例外を残す)
LOGGER = logging.getLogger(__name__)

# 日本語の文か (仮名か漢字を含むか)
JAPANESE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")

# 中身の推定に読む先頭のバイト数
SNIFF_BYTES = 64 * 1024

# 表の上の題や空の行を探す, Excel のシートの先頭の行の数
TITLE_ROWS = 20

# 数の前に付けてよい通貨の記号と, 後に付けてよい単位 (これ以外の文字が
# 付いた値は, 型番や ID かもしれないので数にしない)
CURRENCIES = "¥$€£"
UNITS = (
    "万円", "千円", "円", "ドル", "%", "個", "件", "人", "本", "回", "点", "歳",
    "冊", "台", "枚", "杯", "時間", "分", "秒", "日", "kg", "mg", "g", "km",
    "cm", "mm", "m", "mL", "ml", "L"
)

# 設定 follow_links の説明 (画像, 文, 点群, 撮影, 音声の読み込み)
FOLLOW_LINKS_HELP = (
    "読み込んだディレクトリの外を指すシンボリックリンクの先を読むか (既定 "
    "false。false では読めない件として理由を残す。読み込んだディレクトリ"
    "自体がリンクの場合は、その先の中を読む)"
)

# 真偽の設定で受け付ける文字 (小文字にして比べる)
TRUE_WORDS = ("true", "1", "yes", "on")
FALSE_WORDS = ("false", "0", "no", "off", "")

# 外を指すリンクを読む案内 (読み込みの設定と, 関数の引数)
OPTION_HINT = "読み込みの設定「外を指すリンクの先も読む」を true"
ARGUMENT_HINT = "引数 follow_links=True"

# 試す文字コード (日本語の csv によくあるものを含む)
ENCODINGS = ("utf-8-sig", "utf-8", "cp932", "euc-jp", "latin-1")


@dataclass
class Loader:
    # 読み込みの名前
    name: str
    # 主に返す種類
    kind: str
    # 扱う拡張子 (小文字, 点付き)
    extensions: tuple
    # 読めるかの確率 (0 から 1) を返す関数
    sniff: Callable[..., float]
    # Data を返す関数
    load: Callable[..., Data]
    # 読み込みの設定の説明 (設定の名前から説明)
    options: dict = field(default_factory=dict)
    # 説明
    description: str = ""
    # 確率を返す関数にも渡す読み込みの設定の名前
    sniff_options: tuple = ()


# 読み込みの登録簿
LOADERS: dict[str, Loader] = {}


def register_loader(loader: Loader) -> None:
    """
    読み込みを登録簿に加える関数

    Parameters
    ----------
    loader: Loader
        加える読み込み (同じ名前があれば置き換え)

    Returns
    ----------
    None
    """
    # 名前で登録
    LOADERS[loader.name] = loader


def describe_loaders() -> list[dict]:
    """
    登録した読み込みの一覧を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    loaders: list[dict]
        名前, 種類, 拡張子, 設定, 説明の辞書の並び
    """
    # JSON にできる形に変換
    loaders = [
        {
            "name": loader.name, "kind": loader.kind,
            "extensions": list(loader.extensions),
            "options": dict(loader.options),
            "description": loader.description,
        }
        for loader in LOADERS.values()
    ]

    return loaders


def option_flag(options: dict, name: str, default: bool) -> bool:
    """
    読み込みの真偽の設定を読む関数 (画面からの文字も読む)

    Parameters
    ----------
    options: dict
        読み込みの設定
    name: str
        設定の名前
    default: bool
        無い場合の値

    Returns
    ----------
    flag: bool
        設定の値 (文字の true, 1, yes, on は True, false, 0, no, off と
        空は False. 大文字と小文字と前後の空白は区別しない)

    Raises
    ----------
    ValueError
        知らない文字の場合
    """
    # 画面からの設定は文字で来る. 知らない文字は取り違えないようエラー
    flag = options.get(name, default)
    if isinstance(flag, str):
        word = flag.strip().lower()
        if word not in TRUE_WORDS + FALSE_WORDS:
            raise ValueError(
                f"設定 {name} の値 {flag!r} は読めません (true, 1, yes, on "
                "か false, 0, no, off, 空)。"
            )
        flag = word in TRUE_WORDS
    flag = bool(flag)

    return flag


def points_outside(base: Path, path: Path) -> bool:
    """
    リンクをたどった後の場所が, 読み込んだディレクトリの外かを返す関数

    Parameters
    ----------
    base: Path
        読み込んだディレクトリ (それ自体のリンクもたどって比べる)
    path: Path
        確かめる場所

    Returns
    ----------
    outside: bool
        たどった後の path が, たどった後の base の下に無いか (リンクが
        輪になってたどれない場合も True)
    """
    # 両方のリンクをたどってから比べる
    try:
        outside = not path.resolve().is_relative_to(base.resolve())
    except (OSError, RuntimeError):
        outside = True

    return outside


def outside_message(name: str, hint: str = OPTION_HINT) -> str:
    """
    外を指すリンクを読まない理由の文を返す関数

    Parameters
    ----------
    name: str
        件の場所 (読み込んだディレクトリからの相対)
    hint: str = OPTION_HINT
        読む場合の案内 (読み込みの設定か, 関数の引数)

    Returns
    ----------
    message: str
        理由と, 読む場合の設定の案内
    """
    # follow_links で読めることを添える
    message = (
        f"{name} は読み込んだディレクトリの外を指すリンクなので読みません "
        f"(読むには{hint} にしてください)。"
    )

    return message


def place_name(target: Path) -> str:
    """
    エラーの文に書く, 場所の名前を返す関数

    手元のディレクトリの構成を出さないため, 最後の部分だけにする

    Parameters
    ----------
    target: Path
        場所 (ファイルかディレクトリ)

    Returns
    ----------
    name: str
        場所の名前 (. と .. は畳んだ先の名前. ルートなど名前の無い場所は
        「選んだ場所」)
    """
    # . と .. だけを畳み, シンボリックリンクはたどらない
    name = Path(os.path.abspath(target)).name or "選んだ場所"

    return name


def raised_here(error: Exception) -> bool:
    """
    例外をこのライブラリのコードが投げたかを返す関数

    Parameters
    ----------
    error: Exception
        起きた例外

    Returns
    ----------
    here: bool
        一番深いフレームが ml_eda のモジュールか (文の中身では決めない.
        外部のライブラリの文も, 場所や中身の日本語を含むことがあるため)
    """
    # 投げた所まで traceback をたどる
    trace = error.__traceback__
    if trace is None:
        here = False
        return here
    while trace.tb_next is not None:
        trace = trace.tb_next
    module = str(trace.tb_frame.f_globals.get("__name__", ""))
    here = module == "ml_eda" or module.startswith("ml_eda.")

    return here


def error_reason(error: Exception) -> str:
    """
    1 件を読めない理由を, 画面に出せる日本語の文で返す関数

    このライブラリが書いた文はそのまま返す. OS と外部のライブラリが英語で
    出す文 (手元の場所を含むことがある) はログに残し, 日本語の文に替える

    Parameters
    ----------
    error: Exception
        読むときに起きた例外

    Returns
    ----------
    reason: str
        読めない理由
    """
    # このライブラリが投げた日本語の文だけを残す. OS の例外は errno を持つ
    # (このライブラリが投げる FileNotFoundError は持たない)
    from_os = isinstance(error, OSError) and error.errno is not None
    reason = str(error)
    if not from_os and raised_here(error) and JAPANESE.search(reason):
        return reason
    LOGGER.warning("1 件を読めません: %s: %s", type(error).__name__, error)
    if isinstance(error, FileNotFoundError) and from_os:
        reason = "ファイルが見つかりません。"
    elif isinstance(error, PermissionError):
        reason = "ファイルを開けません。読む権限があるかを見てください。"
    elif isinstance(error, IsADirectoryError):
        reason = "ファイルでなくフォルダなので読めません。"
    elif from_os:
        reason = "ファイルを開けません。"
    else:
        reason = "壊れているか、読めない形式のファイルです。"

    return reason


def check_inside(
    base: Optional[Path], path: Path, name: str, hint: str = OPTION_HINT
) -> Path:
    """
    読み込んだディレクトリの外を指すリンクをエラーにする関数

    Parameters
    ----------
    base: Optional[Path]
        読み込んだディレクトリ (None ならリンクの先をたどって読む)
    path: Path
        読む場所
    name: str
        エラーに書く件の場所
    hint: str = OPTION_HINT
        読む場合の案内

    Returns
    ----------
    path: Path
        中にあれば渡した場所

    Raises
    ----------
    ValueError
        リンクをたどった後に外を指す場合
    """
    # たどる設定でなければ, たどった後の場所で比べる
    if base is not None and points_outside(base, path):
        raise ValueError(outside_message(name, hint))

    return path


def detect(path: Union[str, Path], **options: Any) -> list[dict]:
    """
    場所を読めそうな読み込みを, 確からしい順に返す関数

    Parameters
    ----------
    path: Union[str, Path]
        ファイルかディレクトリ
    **options: Any
        読み込みの設定 (各読み込みの sniff_options にある名前だけを渡す.
        撮影の follow_links など)

    Returns
    ----------
    candidates: list[dict]
        読み込みの名前, 種類, 確率の辞書の並び (0 のものは除く)

    Raises
    ----------
    FileNotFoundError
        場所が無い場合
    """
    # 循環の import を避けるため, ここで読む
    from ml_eda.hdf5files import hdf5_files, hdf5_heads

    # HDF5 は, 形と型だけを書いた .npz に置き換えて聞く (読めなければ候補は無い)
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"{place_name(target)} がありません。")
    if hdf5_files(target):
        try:
            with hdf5_heads(target) as place:
                candidates = detect(place, **options)
        except ValueError:
            candidates = []
        return candidates

    # 全ての読み込みに確率を聞く
    candidates = []
    for loader in LOADERS.values():
        try:
            given = {key: options[key] for key in loader.sniff_options
                     if key in options}
            score = float(loader.sniff(target, **given))
        except Exception:
            score = 0.0
        if score > 0:
            candidates.append(
                {"loader": loader.name, "kind": loader.kind, "score": score}
            )
    candidates.sort(key=lambda item: -item["score"])

    return candidates


def load_data(
    path: Union[str, Path], loader: Optional[str] = None, **options: Any
) -> Data:
    """
    ファイルかディレクトリを読み込む関数

    Parameters
    ----------
    path: Union[str, Path]
        ファイルかディレクトリ
    loader: Optional[str] = None
        読み込みの名前, None の場合は最も確からしいものを選ぶ
    **options: Any
        読み込みの設定 (区切り文字, 日時の列など. 読み方ごとの設定の一覧は
        describe_loaders)

    Returns
    ----------
    data: Data
        読み込んだデータ

    Raises
    ----------
    ValueError
        読める読み込みが無い場合と, 知らない読み込みの名前の場合
    """
    # 循環の import を避けるため, ここで読む
    from ml_eda.hdf5files import open_hdf5, read_restored

    # 読み込みの選択. HDF5 は, 同じ中身の .npz に広げた場所を読む
    target = Path(path).expanduser()
    place, notes = open_hdf5(
        target, option_flag(options, "follow_links", False)
    )
    if loader is None:
        candidates = detect(place, **options)
        if not candidates:
            # 循環の import を避けるため, ここで読む
            from ml_eda.place import unreadable_reason
            raise ValueError(unreadable_reason(target))
        loader = candidates[0]["loader"]
    if loader not in LOADERS:
        raise ValueError(f"対応していない読み込みです: {loader}")

    # 読み込みと, 場所と設定の記録
    data = LOADERS[loader].load(place, **options)
    stat = target.stat()
    data.source = {
        "path": str(target.resolve()),
        "loader": loader,
        "options": {key: value for key, value in options.items()},
        "size": stat.st_size,
        "modified": stat.st_mtime,
        **({"opened": notes} if notes else {}),
        **data.source,
    }
    if notes:
        for name in ("item_loader", "file_loader"):
            loader = getattr(data, name)
            setattr(data, name, None if loader is None else partial(
                read_restored, loader, target, place
            ))

    return data


# 表をつなぐときに, ファイルごとの読み込みから外す設定 (つないだ後の表で
# 1 回だけ推定するため)
WHOLE_OPTIONS = ("time_column", "text_column")

# 無い列を指定したときに, 使える列として並べる名前の数
LISTED_COLUMNS = 20

# 小数点を付けずに書く, 小数で保存された整数の大きさの上限 (これより大きい
# と, 小数では 1 の位まで正しく表せない)
WHOLE_LIMIT = 2 ** 53

# 表をつなぐときに, 列の型を比べる区分と画面に出す名前
TYPE_LABELS = {
    "number": "数", "bool": "真偽値", "datetime": "日時", "text": "文字"
}

# source の欄のうち, load_data が入れるもの (つないだ表では先頭の
# ファイルの値を入れ直す)
LOADED_KEYS = ("path", "loader", "options", "size", "modified")


def column_type(column: pd.Series) -> Optional[str]:
    """
    表をつなぐときに比べる, 列の型の区分を返す関数

    Parameters
    ----------
    column: pd.Series
        列

    Returns
    ----------
    kind: Optional[str]
        number, bool, datetime, text のどれか (全てが欠損なら None)
    """
    # 全てが欠損の列の扱い (どの型ともそろう)
    if column.isna().all():
        return None
    if pd.api.types.is_bool_dtype(column):
        return "bool"
    # 欠損のある真偽値の列 (pandas が object の型にする)
    values = column.dropna()
    if pd.api.types.is_object_dtype(column) and values.map(
        lambda value: isinstance(value, (bool, np.bool_))
    ).all():
        return "bool"
    if pd.api.types.is_numeric_dtype(column):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(column):
        return "datetime"

    return "text"


def columns_message(name: str, first: str, missing: list[str],
                    extra: list[str]) -> str:
    """
    先頭のファイルと列の名前が違うときのエラーの文を作る関数

    Parameters
    ----------
    name: str
        列の違うファイルの名前
    first: str
        先頭のファイルの名前
    missing: list[str]
        先頭のファイルにあって, 違うファイルに無い列
    extra: list[str]
        違うファイルにだけある列

    Returns
    ----------
    message: str
        画面に出す文
    """
    # 足りない列と余分な列を挙げ, 選び直すことを案内
    sentences = [f"{name} の列が {first} と違います。"]
    if missing:
        listed = "、".join(f"「{column}」" for column in missing)
        sentences.append(f"{name} に無い列は{listed}です。")
    if extra:
        listed = "、".join(f"「{column}」" for column in extra)
        sentences.append(f"{name} にだけある列は{listed}です。")
    sentences.append(
        "つなげるのは同じ列を持つ表だけです。"
        f"{first} と {name} のどちらが目的の列になっているかを確認し、"
        "同じ項目を選んで落とし直した表に差し替えてください。"
    )
    message = "".join(sentences)

    return message


def type_message(name: str, owner: str, column: str, kind: str,
                 owner_kind: str) -> str:
    """
    列の型が前のファイルと違うときのエラーの文を作る関数

    Parameters
    ----------
    name: str
        型の違うファイルの名前
    owner: str
        その列の型を決めたファイルの名前 (先頭のファイルで全てが欠損の
        列は, 値のある最初のファイル)
    column: str
        型の違う列
    kind: str
        違うファイルでの型の区分
    owner_kind: str
        型を決めたファイルでの型の区分

    Returns
    ----------
    message: str
        画面に出す文
    """
    # 両方の型を挙げ, 数と文字の組なら文字の側での記号の確認を先に案内
    message = (
        f"{name} の列「{column}」は{TYPE_LABELS[kind]}ですが、{owner} では"
        f"{TYPE_LABELS[owner_kind]}です。値の種類が違う列はつなげません。"
    )
    if {kind, owner_kind} == {"number", "text"}:
        text, other = (name, owner) if kind == "text" else (owner, name)
        message += (
            f"「--」のような記号が混ざっていないかを {text} で確認し、"
            f"値の書き方を {other} にそろえた表を選び直してください。"
        )
    else:
        message += (
            f"{name} の「{column}」の値を {owner} と同じ書き方にそろえた"
            "表を選び直してください。"
        )

    return message


def check_same_columns(frames: list[pd.DataFrame], names: list[str]) -> None:
    """
    つなぐ表の列の名前と型が, 先頭の表とそろっているかを確認する関数

    Parameters
    ----------
    frames: list[pd.DataFrame]
        ファイルごとの表 (列は先頭の表の並びにそろえる前)
    names: list[str]
        ファイルの名前 (frames と同じ順)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        列の名前の集まりが先頭の表と違う場合と, 列の型の区分が前の表と
        違う場合
    """
    # 名前の集まりの比較と, 列ごとの型の区分の比較 (型を決めたファイルの
    # 名前も列ごとに記録)
    first = frames[0]
    order = [str(column) for column in first.columns]
    kinds: dict[str, Optional[str]] = {
        column: column_type(first[column]) for column in order
    }
    owners = {column: names[0] for column in order}
    for frame, name in zip(frames[1:], names[1:]):
        columns = [str(column) for column in frame.columns]
        missing = [column for column in order if column not in columns]
        extra = [column for column in columns if column not in order]
        if missing or extra:
            raise ValueError(columns_message(name, names[0], missing, extra))
        for column in order:
            kind = column_type(frame[column])
            known = kinds[column]
            if kind is None:
                continue
            if known is None:
                kinds[column] = kind
                owners[column] = name
            elif kind != known:
                raise ValueError(
                    type_message(name, owners[column], column, kind, known)
                )


def drop_overlaps(frames: list[pd.DataFrame]) -> tuple[pd.DataFrame,
                                                       list[int]]:
    """
    表を縦につなぎ, 先に読んだ表と全ての列が同じ行を後の表から外す関数

    Parameters
    ----------
    frames: list[pd.DataFrame]
        列の名前と並びをそろえた表

    Returns
    ----------
    joined: pd.DataFrame
        つないだ表 (1 つの表の中で同じ行が並ぶ場合は残す)
    dropped: list[int]
        表ごとの, 外した行の数
    """
    # つないで型をそろえた値での行のハッシュと, ハッシュが先に出た表より
    # 後の表の行の除外 (int と float の違いで同じ行を見逃さないため)
    joined = pd.concat(frames, ignore_index=True)
    parts = np.repeat(np.arange(len(frames)), [len(f) for f in frames])
    try:
        hashed = pd.util.hash_pandas_object(joined, index=False)
    except TypeError:
        # リストなどハッシュを作れない値の列 (JSON の入れ子) の, 文字に
        # しての比較
        hashed = pd.util.hash_pandas_object(
            joined.apply(as_text), index=False
        )
    keys = hashed.to_numpy()
    first = pd.Series(parts).groupby(keys).transform("min").to_numpy()
    overlap = parts > first
    dropped = np.bincount(parts[overlap], minlength=len(frames)).tolist()
    joined = joined[~overlap].reset_index(drop=True)

    return joined, dropped


def load_tables(
    paths: list[Union[str, Path]], loader: Optional[str] = None,
    **options: Any
) -> Data:
    """
    同じ列を持つ表のファイルを読み, 縦につないで 1 つのデータにする関数

    Parameters
    ----------
    paths: list[Union[str, Path]]
        表のファイルの並び (期間を分けて落とした CSV など. つなぐ順)
    loader: Optional[str] = None
        読み込みの名前, None の場合は先頭のファイルで推定し全てに使う
    **options: Any
        読み込みの設定 (全てのファイルに同じものを使う)

    Returns
    ----------
    data: Data
        つないだ表か時系列か文のデータ. 先に読んだファイルと全ての列が同じ行
        (期間の端の重なり) は後のファイルから除く. source の parts は
        つないだファイルごとの path, size, modified, rows (読んだ行の数),
        dropped (除いた行の数) の並び

    Raises
    ----------
    ValueError
        並びが空の場合, 同じファイルを 2 回渡した場合, 表の読み込みで
        ない場合, 列の名前か型が先頭のファイルと違う場合
    TypeError
        並びでなく 1 つの場所を渡した場合
    FileNotFoundError
        無いファイルを渡した場合
    """
    # 場所の確認と, 全てに使う読み込みの決定
    if isinstance(paths, (str, Path)):
        raise TypeError(
            "つなげる表のファイルは、ファイルの並びで渡してください。"
        )
    targets = [Path(path).expanduser() for path in paths]
    if not targets:
        raise ValueError("つなげる表のファイルを 1 つ以上選んでください。")
    seen: set[Path] = set()
    for target in targets:
        if not target.exists():
            raise FileNotFoundError(f"{place_name(target)} がありません。")
        resolved = target.resolve()
        if resolved in seen:
            raise ValueError(
                f"{target.name} が 2 回選ばれています。同じファイルは 1 回"
                "だけ選んでください。"
            )
        seen.add(resolved)
    if loader is None:
        candidates = detect(targets[0], **options)
        if not candidates:
            # 循環の import を避けるための, ここでの読み込み
            from ml_eda.place import unreadable_reason
            raise ValueError(unreadable_reason(targets[0]))
        loader = str(candidates[0]["loader"])
    if loader not in LOADERS:
        raise ValueError(f"対応していない読み込みです: {loader}")
    if LOADERS[loader].kind != "table":
        raise ValueError(
            f"{targets[0].name} は表のファイルとして読めないので、つなげ"
            "ません。CSV や Excel など、表のファイルだけを選んでください。"
        )

    # ファイルごとの表の読み込み (推定はつないだ後に 1 回) と, 列のそろえ
    given = {
        key: value for key, value in options.items()
        if key not in WHOLE_OPTIONS
    }
    loaded = [
        load_data(target, loader=loader, **{**given, "kind": "table"})
        for target in targets
    ]
    names = [target.name for target in targets]
    frames = [data.frame for data in loaded]
    check_same_columns(frames, names)
    order = list(frames[0].columns)
    frames = [frame[order] for frame in frames]
    joined, dropped = drop_overlaps(frames)

    # つないだ表で種類と役割を推定し, 先頭のファイルの値と全てのファイル
    # を記録
    data = finish_table(joined, dict(options))
    head = loaded[0].source
    extras = {
        key: value for key, value in head.items() if key not in LOADED_KEYS
    }
    parts = [
        {
            "path": part.source["path"], "size": part.source["size"],
            "modified": part.source["modified"],
            "rows": len(part.frame), "dropped": count,
        }
        for part, count in zip(loaded, dropped)
    ]
    data.source = {
        "path": head["path"], "loader": loader,
        "options": dict(options), "size": head["size"],
        "modified": head["modified"], **extras, "parts": parts,
    }

    return data


def read_head(path: Path, size: int = SNIFF_BYTES) -> bytes:
    """
    ファイルの先頭を読む関数

    Parameters
    ----------
    path: Path
        ファイル
    size: int = SNIFF_BYTES
        読むバイト数

    Returns
    ----------
    head: bytes
        先頭のバイト列
    """
    # 先頭だけを読み込み
    with open(path, "rb") as file:
        head = file.read(size)

    return head


def within(
    root: Path, name: Any, directory: bool, follow_links: bool = False,
    missing: type = ValueError
) -> Path:
    """
    説明と表に書かれた場所を, データセットのディレクトリの中に限って返す
    関数

    Parameters
    ----------
    root: Path
        データセットのディレクトリ
    name: Any
        書かれた場所 (root からの相対)
    directory: bool
        ディレクトリを指すか (False ならファイル)
    follow_links: bool = False
        リンクをたどった後に root の外を指す場所も読むか
    missing: type = ValueError
        無い場合のエラーの型 (load_dataset は FileNotFoundError)

    Returns
    ----------
    path: Path
        絶対パス

    Raises
    ----------
    ValueError
        文字でない, 外を指す (絶対パスや .., follow_links が False で
        リンクの先が外) 場合と, 無い場合 (missing の型)
    """
    # 書かれた場所の文字の上で中にあり, リンクをたどった後も中にあるもの
    # だけ (root 自体のリンクはたどって比べる)
    text = name if isinstance(name, str) else ""
    normal = os.path.normpath(text) if text else ""
    outside = not text or os.path.isabs(text) or normal == ".." or (
        normal.startswith(".." + os.sep)
    )
    if outside:
        raise ValueError(f"データセットの外か空の場所です: {name}")
    path = (root / normal).absolute()
    found = path.is_dir() if directory else path.is_file()
    if not found:
        raise missing(f"データセットに {text} がありません。")
    if not follow_links and points_outside(root, path):
        raise ValueError(outside_message(text, ARGUMENT_HINT))

    return path


def decodes(head: bytes, encoding: str) -> Optional[str]:
    """
    先頭のバイト列を文字コードで読めるか試す関数

    Parameters
    ----------
    head: bytes
        ファイルの先頭
    encoding: str
        文字コード

    Returns
    ----------
    text: Optional[str]
        読めた文字 (末尾で文字が途中で切れていても読む), 読めなければ None
    """
    # 末尾の最大 3 バイトを除いて試す
    for cut in range(0, 4):
        try:
            return (head[:len(head) - cut] if cut else head).decode(encoding)
        except UnicodeDecodeError:
            continue

    return None


def guess_encoding(head: bytes) -> str:
    """
    先頭のバイト列から文字コードを推定する関数

    Parameters
    ----------
    head: bytes
        ファイルの先頭

    Returns
    ----------
    encoding: str
        推定した文字コード
    """
    # UTF-8 で読めればそれ. 日本語の 2 つ (cp932 と euc-jp) は両方で
    # 読める場合があるので, 半角カナ (文字化けの目印) の少ない方を選ぶ
    for encoding in ("utf-8-sig", "utf-8"):
        if decodes(head, encoding) is not None:
            return encoding
    readable = {
        encoding: text for encoding in ("cp932", "euc-jp")
        if (text := decodes(head, encoding)) is not None
    }
    if readable:
        return min(
            readable,
            key=lambda e: sum("\uff61" <= c <= "\uff9f" for c in readable[e])
        )
    encoding = "latin-1"

    return encoding


def encoding_of(raw: bytes) -> str:
    """
    ファイルの中身の全体から文字コードを推定する関数

    英数字だけの所はどの文字コードでも同じなので, 先頭だけでは決められないこと
    がある. 英数字でない字が初めて出る所から推定する. 壊れた字が少し混ざった
    UTF-8 は, 違う文字コードと取り違えずに UTF-8 とする

    Parameters
    ----------
    raw: bytes
        ファイルの中身

    Returns
    ----------
    encoding: str
        推定した文字コード
    """
    # 英数字でない字の場所は, 読めなかった位置から求める (正規表現で探すより速い)
    start = 0
    try:
        raw.decode("ascii")
    except UnicodeDecodeError as error:
        start = error.start
    head = raw[start:start + SNIFF_BYTES]

    # UTF-8 で 3 バイト以上の字 (日本語など) は, ほかの文字コードの文を UTF-8 で
    # 読んでもほとんど出ない. 読めない字より多ければ, 壊れた字の混ざった UTF-8
    text = head.decode("utf-8", errors="replace")
    broken = text.count("\ufffd")
    kept = sum(letter >= "\u0800" for letter in text) - broken
    if kept > broken:
        return "utf-8-sig"

    # guess_encoding は, 途中で切れた字に備えて末尾の 3 バイトまでを除いて試す. ファ
    # イルの終わりまで入っていれば切れていないので, 終わりにだけある字も見せる
    encoding = guess_encoding(head)
    if encoding == "utf-8-sig" and broken and head == raw[start:]:
        encoding = guess_encoding(head + b"\n" * 3)

    return encoding


def guess_delimiter(text: str) -> str:
    """
    表の文字から区切り文字を推定する関数

    Parameters
    ----------
    text: str
        ファイルの先頭の文字

    Returns
    ----------
    delimiter: str
        区切り文字 (カンマ, タブ, セミコロン, 縦棒, 空白のどれか)
    """
    # csv.Sniffer で推定し, 失敗した場合は行ごとの数が揃う区切りを選ぶ
    lines = [line for line in text.splitlines()[:50] if line.strip()]
    sample = "\n".join(lines)
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",\t;|").delimiter
        return delimiter
    except csv.Error:
        pass
    best, best_score = ",", -1.0
    for candidate in (",", "\t", ";", "|", " "):
        counts = [line.count(candidate) for line in lines]
        if not counts or max(counts) == 0:
            continue
        # 行ごとの数が同じほど, 多いほど良い区切り
        score = max(counts) * (counts.count(counts[0]) / len(counts))
        if score > best_score:
            best, best_score = candidate, score
    delimiter = best

    return delimiter


# 系列を分ける列の値の種類の上限 (店や商品, センサーごとなど)
MAX_SERIES = 10000


def panel_of(frame: pd.DataFrame, time: str) -> Optional[str]:
    """
    日時の列と組にすると行が重ならない, 系列を分ける列を探す関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    time: str
        日時の列

    Returns
    ----------
    name: Optional[str]
        文字の列で, 値が 2 から 10000 種類, 1 つの値あたり平均 10 行以上,
        日時の列との組の重なりが 5 % 未満, 1 割以上の時刻に 2 つ以上の値が
        並ぶ最初の列. 無ければ None
    """
    # 系列ごとに十分な長さがあり, 同じ系列の中で時刻が重ならず, 時刻と系列
    # の組の半分以上が埋まっている列 (注文の表の顧客は, ほとんどの日に注文
    # が無いので系列にしない). 整数の店の番号なども候補
    times = frame[time].nunique()
    if times < 10:
        return None
    for name in frame.columns:
        column = frame[name]
        if name == time or pd.api.types.is_float_dtype(column) or (
            pd.api.types.is_datetime64_any_dtype(column)
            or pd.api.types.is_bool_dtype(column)
        ):
            continue
        count = column.nunique()
        if not (2 <= count <= MAX_SERIES and len(frame) / count >= 10):
            continue
        pairs = frame[[time, name]].drop_duplicates().shape[0]
        if frame.duplicated([time, name]).mean() >= 0.05 or (
            pairs < 0.5 * times * count
        ):
            continue
        # 系列は同じ時刻に並ぶもの (時刻が行ごとに違うレビューのラベルは,
        # 2 つの値で埋まり方が 5 割になっても系列にしない). 開始日のずれや
        # 週末だけの営業も系列にするよう, 並ぶ時刻は 1 割以上
        shared = (frame.groupby(time)[name].nunique() >= 2).mean()
        if shared >= 0.1:
            return str(name)

    return None


def table_kind(
    frame: pd.DataFrame, kept: frozenset[str] = frozenset()
) -> tuple[str, dict]:
    """
    表が時系列かを推定し, 日時の列を時刻の順に並べる関数

    Parameters
    ----------
    frame: pd.DataFrame
        読み込んだ表 (日時の列は変換を試みて書き換える)
    kept: frozenset[str] = frozenset()
        日時に変えない列 (文字のまま読む列)

    Returns
    ----------
    kind: str
        table か timeseries
    roles: dict
        推定した役割 (時系列なら time. 複数の系列なら系列を分ける列 series)
    """
    # 日時に変換できる列を探す (数値の列は除く)
    roles: dict = {}
    for name in frame.columns:
        if name in kept:
            continue
        column = frame[name]
        form = date_form(column)
        if form == "datetime":
            converted = column
        elif form == "text":
            converted = to_datetime(column)
            if converted is None:
                continue
            frame[name] = converted
        else:
            continue
        # 異なる時刻が多い最初の列を日時の列とする (他の日時の列も変換).
        # 店ごとの売上のように, 系列を分ける列と組にすると時刻が重ならない
        # 場合も日時の列とする
        valid = converted.dropna()
        if "time" not in roles and len(valid) >= 3:
            # 時刻が重なる場合は, まず系列を分ける列を探す
            series = (
                panel_of(frame, str(name))
                if valid.nunique() < len(valid) else None
            )
            if series is not None:
                roles["time"], roles["series"] = str(name), series
            elif valid.nunique() >= 0.5 * len(valid):
                roles["time"] = str(name)
    kind = "timeseries" if "time" in roles else "table"

    return kind, roles


def japanese_date(value: str) -> str:
    """
    日本語の日時の書き方 (2024年1月3日12時30分15秒, 2024年1月) を,
    pandas で読める書き方 (2024-1-3 12:30:15) に直す関数

    Parameters
    ----------
    value: str
        値

    Returns
    ----------
    text: str
        直した値 (日本語の日時でなければそのまま)
    """
    # 文字でない値 (欠損) はそのまま
    if not isinstance(value, str):
        return value

    # 年月日, 年月, 時分秒 (欠けた分と秒は 0)
    text = re.sub(r"(\d{4})年(\d{1,2})月(\d{1,2})日?\s*", r"\1-\2-\3 ", value)
    text = re.sub(r"(\d{4})年(\d{1,2})月(?!\d)", r"\1-\2", text)
    text = re.sub(
        r"(\d{1,2})時(?:(\d{1,2})分)?(?:(\d{1,2})秒)?",
        lambda m: f"{m[1]}:{m[2] or 0}:{m[3] or 0}", text
    )
    text = text.strip()

    return text


def to_datetime(column: pd.Series) -> Optional[pd.Series]:
    """
    文字の列を日時に変換できれば変換する関数

    Parameters
    ----------
    column: pd.Series
        文字の列

    Returns
    ----------
    converted: Optional[pd.Series]
        8 割以上が日時として読めた場合は変換した列, そうでなければ None
    """
    # 日付の区切り (- / : 年) を含まない値 (数やカンマ付きの数) は日時に
    # しない. 時差の違う値が混ざる場合は UTC にそろえる
    values = column.dropna().astype(str)
    if values.empty:
        return None
    dated = values.str.contains(r"\d[-/:年]\d|\d年|\d{4}-\d", regex=True)
    if dated.mean() < 0.8:
        return None
    # 2024年1月3日 (と 12時30分) の書き方は, - と : の書き方に直してから読む
    column = column.where(column.isna(), column.astype(str).map(japanese_date))
    try:
        converted = pd.to_datetime(column, errors="coerce", format="mixed")
        if not pd.api.types.is_datetime64_any_dtype(converted):
            converted = pd.to_datetime(
                column, errors="coerce", format="mixed", utc=True
            )
    except (ValueError, TypeError):
        try:
            converted = pd.to_datetime(
                column, errors="coerce", format="mixed", utc=True
            )
        except (ValueError, TypeError):
            return None
    years = converted.dropna().dt.year
    plausible = years.between(1800, 2200).mean() if len(years) else 0
    if converted.notna().sum() < 0.8 * column.notna().sum() or (
        plausible < 0.8
    ):
        return None

    return converted


def date_form(column: pd.Series) -> Optional[str]:
    """
    読み込みが日時にするかを調べるときの, 列の型の分け方を返す関数

    Parameters
    ----------
    column: pd.Series
        列

    Returns
    ----------
    form: Optional[str]
        日時の型なら datetime, object か文字の型なら text (to_datetime を
        試す). それ以外 (数, 真偽値, period など) は None (日時にしない)
    """
    if pd.api.types.is_datetime64_any_dtype(column):
        return "datetime"
    if pd.api.types.is_object_dtype(column) or (
        pd.api.types.is_string_dtype(column)
    ):
        return "text"

    return None


def readable_as_datetime(
    column: pd.Series, sample: Optional[int] = 10_000
) -> bool:
    """
    読み込みがその列を日時にするかを返す関数

    読み込みが文字の列を日時に変えるとき (to_datetime) と同じ決まりで
    判定する. 設定 (time_column, kind) を渡さずに読み込んだときに日時に
    するかを返す. 大きな列は, 欠損でない値から無作為に選んだ sample 個で
    判定する (区切りを含むのに日時でない値の多い列は, 全ての値を読むと
    遅いため). 割合が 8 割の境目に近い列では, 全ての値で判定したときと
    答えが変わりうる

    Parameters
    ----------
    column: pd.Series
        列
    sample: Optional[int] = 10_000
        判定に使う値の数の上限 (None なら全ての値)

    Returns
    ----------
    readable: bool
        日時の型の列か, object か文字の型の列で to_datetime が日時に
        変えるなら True. 他の型の列 (数, 真偽値, period など) は False
    """
    # 列の型の分け方は読み込みと同じ
    form = date_form(column)
    if form != "text":
        return form == "datetime"

    # 大きな列は欠損でない値から選ぶ
    values = column.dropna()
    if sample is not None and len(values) > sample:
        values = values.sample(n=sample, random_state=0)
    readable = to_datetime(values) is not None

    return readable


def to_numbers(column: pd.Series) -> Optional[pd.Series]:
    """
    桁区切りのカンマ付きの数の列を数に変換する関数

    Parameters
    ----------
    column: pd.Series
        文字の列

    Returns
    ----------
    converted: Optional[pd.Series]
        8 割以上が 1,234 の形の数なら変換した列, そうでなければ None
    """
    # 1,234 や -12,345.6 の形と, 前後に同じ単位の付いた形 (¥1,200, 1,200円,
    # 12%, 3.5kg) を数にする. 全角の数字は半角に
    values = column.dropna().astype(str).map(
        lambda v: unicodedata.normalize("NFKC", v).strip()
    )
    if values.empty:
        return None
    number = r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[+-]?\d+(?:\.\d+)?"
    units = "|".join(re.escape(unit) for unit in UNITS)
    parts = values.str.extract(
        rf"^(?P<sign>[+-]?)\s*(?P<pre>[{re.escape(CURRENCIES)}]?)\s*"
        rf"(?P<num>{number})\s*(?P<suf>(?:{units})?)$"
    )
    matched = parts["num"].notna()
    affix = (parts["pre"].fillna("") + "|" + parts["suf"].fillna(""))[matched]
    if matched.mean() < 0.8 or affix.empty:
        return None
    common = affix.value_counts()
    unit = common.index[0]
    if common.iloc[0] < 0.8 * len(values):
        return None
    if unit == "|" and not values.str.contains(",").any():
        return None
    # 単位の付いた形は, 読めた値が全て同じ単位の場合だけ (1kg と 500g の
    # ように単位の違う値を欠損にしない). 0 で始まる値 (001件) は ID とみて
    # 数にしない
    if unit != "|" and (
        len(common) > 1
        or parts["num"][matched].str.match(r"[+-]?0\d").any()
    ):
        return None
    keep = matched & (
        parts["pre"].fillna("") + "|" + parts["suf"].fillna("") == unit
    )
    numbers = pd.to_numeric(
        parts["num"].where(keep).str.replace(",", "", regex=False),
        errors="coerce"
    )
    numbers = numbers.where(parts["sign"] != "-", -numbers)
    converted = pd.Series(np.nan, index=column.index, dtype=float)
    converted[numbers.index] = numbers

    return converted


def unique_names(names: list) -> list[str]:
    """
    列の名前を文字にし, 重なる名前に番号を付ける関数

    Parameters
    ----------
    names: list
        列の名前

    Returns
    ----------
    unique: list[str]
        重ならない文字の名前 (2 つ目からは name.1 のように付ける)
    """
    # 出てきた回数を数えて番号を付ける
    seen: dict[str, int] = {}
    unique = []
    for name in names:
        text = str(name)
        count = seen.get(text, 0)
        seen[text] = count + 1
        unique.append(text if count == 0 else f"{text}.{count}")

    return unique


def finish_table(frame: pd.DataFrame, options: dict) -> Data:
    """
    読み込んだ表から, 種類と役割を決めて Data にする関数

    Parameters
    ----------
    frame: pd.DataFrame
        読み込んだ表
    options: dict
        読み込みの設定 (time_column で日時の列, text_column で文の列,
        kind: table で表として読むこと, as_written で文字のまま読む列を指定
        できる)

    Returns
    ----------
    data: Data
        表, 時系列, 文のデータ
    """
    # 列の名前を重ならない文字にし, カンマ付きの数を数にする (文字のまま読む
    # 列は, 数にも日時にもしない)
    kept = frozenset(
        written_places(list(frame.columns), options).values()
    )
    frame.columns = unique_names(list(frame.columns))
    for name in frame.columns:
        column = frame[name]
        if name in kept:
            continue
        if pd.api.types.is_object_dtype(column) or (
            pd.api.types.is_string_dtype(column)
        ):
            numbers = to_numbers(column)
            if numbers is not None:
                frame[name] = numbers

    # 文の列の指定があれば文のデータ (1 行が 1 つの文. 他の列も残す)
    text_column = options.get("text_column")
    if text_column:
        return text_table(frame, text_column)

    # 日時の列の指定があればそれを, 無ければ推定
    time_column = options.get("time_column")
    if time_column:
        if time_column not in frame.columns:
            raise ValueError(f"日時の列 {time_column} がありません。")
        if time_column in kept:
            raise ValueError(
                f"列 {time_column} が、日時の列と文字のまま読む列の両方に選ば"
                "れています。どちらかから外してください。"
            )
        frame[time_column] = pd.to_datetime(
            frame[time_column], errors="coerce", format="mixed", utc=True
        ) if to_datetime(frame[time_column]) is None else to_datetime(
            frame[time_column]
        )
        kind, roles = "timeseries", {"time": time_column}
    elif options.get("kind") == "table":
        kind, roles = "table", {}
    else:
        kind, roles = table_kind(frame, kept)

    # 時系列は時刻の順に並べる
    if kind == "timeseries":
        frame = frame.sort_values(roles["time"], kind="stable")
        frame = frame.reset_index(drop=True)
    data = Data(kind=kind, frame=frame, roles=roles)

    return data


def written_names(value: Any, names: list[str]) -> list[str]:
    """
    文字のまま読む列の設定 (as_written) を, 列の名前の並びにする関数

    Parameters
    ----------
    value: Any
        設定の値 (名前のリスト. 画面の欄に書いた文字は, 1 つの列の名前か,
        カンマで区切った名前として読む. None と空は指定なし)
    names: list[str]
        表の列の名前

    Returns
    ----------
    written: list[str]
        列の名前 (表に無い名前も残す)

    Raises
    ----------
    ValueError
        文字列のリストでも文字列でもない場合
    """
    if value is None:
        return []
    if isinstance(value, str):
        written = [value] if value in names else [
            part.strip() for part in value.split(",") if part.strip()
        ]
    elif isinstance(value, (list, tuple)) and all(
        isinstance(item, str) for item in value
    ):
        written = list(dict.fromkeys(value))
    else:
        raise ValueError(
            "文字のまま読む列は、列の名前のリストで指定してください。"
        )

    return written


def written_places(columns: list, options: dict) -> dict[int, str]:
    """
    文字のまま読む列 (as_written) の, 表の中の位置を返す関数

    Parameters
    ----------
    columns: list
        表の列の名前 (重なる名前に番号を付ける前でもよい)
    options: dict
        読み込みの設定

    Returns
    ----------
    places: dict[int, str]
        列の位置から, 列の名前 (表の列の順. 指定が無ければ空)

    Raises
    ----------
    ValueError
        表に無い列を指定した場合
    """
    # 書き間違えた列を黙って飛ばすと, 数に変わった値で学習するので止める
    names = unique_names(columns)
    written = written_names(options.get("as_written"), names)
    missing = [name for name in written if name not in names]
    if missing:
        more = (
            f"など、全部で {len(names)} 列" if len(names) > LISTED_COLUMNS
            else ""
        )
        raise ValueError(
            f"文字のまま読む列 {'、'.join(missing)} が、表にありません。使える"
            f"列は、{'、'.join(names[:LISTED_COLUMNS])} {more}です。"
        )
    places = {
        place: name for place, name in enumerate(names) if name in written
    }

    return places


def cell_text(
    value: Any, words: tuple[str, str] = ("False", "True")
) -> Union[str, float]:
    """
    文字でない形で保存されたセルの値を, 文字にする関数

    数で保存されたセルに元の文字は無いので, 値を書く. 欠損のある整数の列は小
    数として保存されることがあるため, 整数の値に小数点は付けない

    Parameters
    ----------
    value: Any
        セルの値
    words: tuple[str, str] = ("False", "True")
        真偽値の偽と真の書き方 (ファイルの形式ごとに違う)

    Returns
    ----------
    text: Union[str, float]
        文字 (空のセルなら, 普通に読んだ表と同じ欠損の値 NaN)
    """
    if value is None or pd.isna(value) or value == "":
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        text = words[int(value)]
    elif (
        isinstance(value, (float, np.floating)) and abs(value) < WHOLE_LIMIT
        and float(value).is_integer()
    ):
        text = str(int(value))
    elif isinstance(value, dt.datetime) and value.time() == dt.time():
        # 日付だけのセルも, 読むと 0 時の日時になる
        text = str(value.date())
    else:
        text = str(value)

    return text


def put_texts(
    frame: pd.DataFrame, places: list[int], cells: pd.DataFrame,
    words: tuple[str, str] = ("False", "True")
) -> None:
    """
    文字のまま読む列を, セルの値から作った文字に入れ替える関数

    Parameters
    ----------
    frame: pd.DataFrame
        読み込んだ表 (書き換える)
    places: list[int]
        入れ替える列の, 表の中の位置
    cells: pd.DataFrame
        型を変えずに読み直した列 (places と同じ順)
    words: tuple[str, str] = ("False", "True")
        真偽値の偽と真の書き方

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        値の並びか辞書が入っている列に, 会話が 1 つも無い場合
    """
    nested = (list, tuple, dict, np.ndarray)
    for order, place in enumerate(places):
        column = cells.iloc[:, order]
        if any(isinstance(value, nested) for value in column):
            # 会話の中の数は, 型を変えて読み直す前の値を使う. 会話でない並び
            # の列まで文字にすると, かっこや引用符を文として学んでしまう. 会
            # 話の列に混ざった読めない行は, read_conversation が理由を返す
            column = frame.iloc[:, place]
            if not any(is_conversation(value) for value in column
                       if isinstance(value, nested)):
                raise ValueError(
                    f"列 {frame.columns[place]} には、1 つのセルに値の並びが入"
                    "っているので、文字のまま読めません。文字のまま読む列から"
                    "外してください。"
                )
            column = [conversation_text(value) if isinstance(value, nested)
                      else value for value in column]
        texts = [cell_text(value, words) for value in column]
        # pandas 3 は文字の型に, pandas 2 は object のままにする
        frame.isetitem(place, pd.Series(
            texts, index=frame.index, dtype=object
        ).infer_objects())


def csv_cells(path: Path, places: list[int], settings: dict) -> pd.DataFrame:
    """
    区切り文字の表の列を, 書いてある文字のまま読み直す関数

    Parameters
    ----------
    path: Path
        ファイル
    places: list[int]
        ファイルの中の列の位置
    settings: dict
        表を読んだときと同じ, pandas の read_csv の引数

    Returns
    ----------
    cells: pd.DataFrame
        文字の列 (places の順. 空のセルだけが欠損)
    """
    # None や NA と書いた答えを残すため, 欠損とみなす文字を空だけにする.
    # pandas は usecols の順でなくファイルの順に返すので, 並べ直す
    order = sorted(places)
    cells = pd.read_csv(
        path, usecols=order, dtype=str, keep_default_na=False,
        na_values=[""], **settings
    ).iloc[:, [order.index(place) for place in places]]

    return cells


def text_table(frame: pd.DataFrame, text_column: str) -> Data:
    """
    表の 1 つの列を文にした, 文のデータを作る関数

    Parameters
    ----------
    frame: pd.DataFrame
        読み込んだ表
    text_column: str
        文の列

    Returns
    ----------
    data: Data
        文のデータ (元の列と, 文の長さ length と語の数 words を持つ.
        欠損の文は空の文)

    Raises
    ----------
    ValueError
        文の列が無い場合
    """
    # 欠損は空の文にし, 分析と手順の数の決め方に使う長さと語の数を足す
    if text_column not in frame.columns:
        raise ValueError(f"文の列 {text_column} がありません。")
    frame[text_column] = frame[text_column].fillna("").astype(str)
    names = unique_names([*frame.columns, "length", "words"])
    length, words = names[-2], names[-1]
    frame[length] = frame[text_column].str.len()
    frame[words] = frame[text_column].str.split().map(len)
    roles = {"text": text_column, "length": length, "words": words}
    column = frame[text_column]
    data = Data(
        kind="text", frame=frame, roles=roles,
        item_loader=lambda i: column.iloc[i]
    )

    return data


def sniff_csv(path: Path) -> float:
    """
    区切り文字の表として読めるかの確率を返す関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    score: float
        確率
    """
    # 拡張子と, 先頭の行の区切りの揃い方で判定
    if not path.is_file():
        return 0.0
    suffix = path.suffix.lower()
    head = read_head(path)
    if b"\x00" in head[:4096]:
        return 0.0
    text = head.decode(guess_encoding(head), errors="replace")
    lines = [line for line in text.splitlines()[:20] if line.strip()]
    if len(lines) < 2:
        return 0.2 if suffix in (".csv", ".tsv") else 0.0
    delimiter = guess_delimiter(text)
    counts = {line.count(delimiter) for line in lines[:-1]}
    regular = len(counts) == 1 and counts != {0}
    if suffix in (".csv", ".tsv"):
        score = 0.9 if regular else 0.6
    elif suffix in (".txt", ".dat", ".data", ""):
        score = 0.6 if regular and delimiter != " " else 0.0
    else:
        score = 0.0

    return score


def field_counts(text: str, sep: str) -> list[tuple[str, int]]:
    """
    先頭の文の, 空でない行ごとの列の数を返す関数

    Parameters
    ----------
    text: str
        ファイルの先頭の文
    sep: str
        区切り文字 (空白は連続した空白を 1 つとして数える)

    Returns
    ----------
    counts: list[tuple[str, int]]
        空でない行と, その列の数の組 (最後の行は途中で切れているので除く)
    """
    lines = [line for line in split_lines(text)[:-1] if line.strip()]
    if sep == " ":
        counts = [(line, len(line.split())) for line in lines]
    else:
        counts = [
            (line, len(fields))
            for line, fields in zip(
                lines, csv.reader(lines, delimiter=sep[:1] or ",")
            )
        ]

    return counts


def short_header_message(name: str, text: str, sep: str) -> str:
    """
    列の名前の行より列の多いデータの行がある表の, 読めない理由と直し方を
    返す関数

    Parameters
    ----------
    name: str
        ファイルの名前
    text: str
        ファイルの先頭の文
    sep: str
        区切り文字

    Returns
    ----------
    message: str
        列の名前の行とデータの行の列の数と, 読み方を決めて読めることの
        案内
    """
    # 列の名前の行 (先頭の空でない行) と, データの行に多い列の数を比べる
    counts = field_counts(text, sep)
    if not counts:
        message = (
            f"{name} を表として読めません。列の名前の行より列の多いデータの"
            "行があります。"
            "「読み方を決める」で、列の名前の行とデータの始まる行を選ぶと"
            "読めます。"
        )
        return message
    line, width = counts[0]
    below = [count for _, count in counts[1:]]
    most = max(set(below), key=below.count) if below else width
    shown = line if len(line) <= 30 else line[:30] + "…"
    message = (
        f"{name} を表として読めません。列の名前の行 (「{shown}」) は "
        f"{width} 列ですが、データの行は {most} 列あります。"
    )
    # 列の名前の行が 1 列か, データの行と同じ列の数で空の欄の無い行が後ろに
    # あれば, 先頭に説明の行がある CSV (気象庁の CSV など)
    named = any(
        count == most and all(cell.strip() for cell in split_line(row, sep))
        for row, count in counts[1:]
    )
    if width == 1 or named:
        message += "先頭に説明の行がある CSV のようです。"
    else:
        message += (
            "行の末尾に余分な区切り文字があるか、列の名前の行に、名前の"
            "無い列があるようです。"
        )
    message += (
        "「読み方を決める」で、列の名前の行、データの始まる行、使う列を"
        "選ぶと読めます。"
    )

    return message


def uneven_message(name: str, error: str) -> str:
    """
    行ごとに列の数が違う表の, 読めない理由と直し方を返す関数

    Parameters
    ----------
    name: str
        ファイルの名前
    error: str
        pandas の読み込みのエラーの文

    Returns
    ----------
    message: str
        列の数が違う行と, 直し方
    """
    # pandas の文「Expected 3 fields in line 5, saw 4」から数を取り出す
    found = re.search(r"Expected (\d+) fields in line (\d+), saw (\d+)", error)
    if found:
        expected, line, saw = found.groups()
        where = (
            f"{line} 行目は {saw} 列で、それより前の行の {expected} 列と"
            "違います。"
        )
    else:
        where = "行ごとに列の数が違います。"
    message = (
        f"{name} を表として読めません。{where}"
        "区切り文字か列の名前の行が合っていないか、値の中の区切り文字が"
        "引用符で囲まれていない可能性があります。「読み方を決める」で"
        "区切り文字やデータの始まる行を選び直すか、列の数がそろうように"
        "ファイルを直してください。"
    )

    return message


def to_position(value: Any, label: str) -> Optional[int]:
    """
    行か列の位置の設定 (0 以上の整数) を読む関数 (画面からの文字列も読む)

    Parameters
    ----------
    value: Any
        設定の値 (整数か, 数字の文字列. None と空の文字列は指定なし)
    label: str
        設定の画面での呼び名 (エラーの文に書く. 列の名前の行など)

    Returns
    ----------
    position: Optional[int]
        位置 (指定が無ければ None)

    Raises
    ----------
    ValueError
        0 以上の整数として読めない場合
    """
    # 真偽値は整数として扱わない
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        if value >= 0:
            return int(value)
    elif isinstance(value, str) and value.strip().isdecimal():
        return int(value.strip())
    raise ValueError(
        f"{label}は 0 以上の整数で指定してください (今の値: {value})。"
    )


def to_positions(value: Any) -> Optional[list[int]]:
    """
    使う列の位置のリストの設定 (columns) を読む関数 (画面からの「0,1,4」
    の文字列も読む)

    Parameters
    ----------
    value: Any
        設定の値 (整数のリストか, カンマ区切りの文字列. None と空は指定
        なし)

    Returns
    ----------
    positions: Optional[list[int]]
        位置のリスト (指定が無ければ None)

    Raises
    ----------
    ValueError
        リストとして読めない場合と, 同じ位置が 2 回ある場合
    """
    # 文字列はカンマで分ける
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, (list, tuple)) or not value or any(
        isinstance(item, str) and not item.strip() for item in value
    ):
        raise ValueError(
            "使う列の位置は、0,1,4 のようにカンマで区切って指定して"
            "ください。"
        )
    positions = [to_position(item, "使う列の位置") for item in value]
    if len(set(positions)) < len(positions):
        raise ValueError(
            "使う列に同じ列が 2 回あります。どちらかを外してください。"
        )

    return [int(position) for position in positions if position is not None]


def to_names(value: Any) -> Optional[list[str]]:
    """
    列の名前のリストの設定 (names, headers) を読む関数

    Parameters
    ----------
    value: Any
        設定の値 (文字列のリスト. None と空のリストは指定なし)

    Returns
    ----------
    names: Optional[list[str]]
        前後の空白を除いた名前のリスト (指定が無ければ None)

    Raises
    ----------
    ValueError
        文字列のリストでない場合
    """
    # 名前は使う列の順
    if value is None or (isinstance(value, (list, tuple)) and not value):
        return None
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(item, str) for item in value
    ):
        raise ValueError(
            "列の名前は、使う列ごとに 1 つずつ指定してください。"
        )
    names = [item.strip() for item in value]

    return names


def check_names(names: list[str]) -> None:
    """
    使う列に付ける名前に, 空の名前と重なる名前が無いことを確かめる関数

    Parameters
    ----------
    names: list[str]
        列の名前のリスト

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        空の名前か, 重なる名前がある場合
    """
    # 作る列が名前で列を指すので重ねない
    if not all(names):
        raise ValueError("列の名前に空のものがあります。名前を入れてください。")
    repeated = sorted({item for item in names if names.count(item) > 1})
    if repeated:
        raise ValueError(
            f"列の名前 {'、'.join(repeated)} が 2 回あります。"
            "別の名前にしてください。"
        )


def split_lines(text: str) -> list[str]:
    """
    文字列を行に分ける関数 (改行は \\r\\n, \\n, \\r のどれも 1 つ)

    ファイルの行 (newline="" で開いた行) と pandas の skiprows と同じ
    数え方にするため, str.splitlines (他の区切りでも分ける) は使わない

    Parameters
    ----------
    text: str
        文字列

    Returns
    ----------
    lines: list[str]
        行のリスト (改行を除く. 末尾の改行の後の空の行は除く)
    """
    # 末尾の改行の後は行にしない
    lines = re.split(r"\r\n|\r|\n", text)
    if lines and lines[-1] == "":
        lines.pop()

    return lines


def read_row(path: Path, encoding: str, sep: str, index: int) -> list[str]:
    """
    ファイルの 1 行を, 区切り文字で分けたセルのリストにして返す関数

    Parameters
    ----------
    path: Path
        ファイル
    encoding: str
        文字コード
    sep: str
        区切り文字 (空白は連続した空白を 1 つとして分ける)
    index: int
        行の位置 (先頭の行を 0 とし, 空行も数える. 引用符の中の改行は
        行の区切りとしない)

    Returns
    ----------
    cells: list[str]
        セルのリスト (空行は空のリスト)

    Raises
    ----------
    ValueError
        ファイルにその行が無い場合と, その行までに閉じない引用符で大きく
        なりすぎた欄がある場合
    """
    # 先頭から index 行目まで読む (大きなファイルでも後ろは読まない)
    with open(path, encoding=encoding, newline="") as file:
        if sep == " ":
            for number, line in enumerate(file):
                if number == index:
                    return split_line(line.rstrip("\r\n"), sep)
        else:
            reader = csv.reader(file, delimiter=sep[:1] or ",")
            try:
                for number, cells in enumerate(reader):
                    if number == index:
                        return blank_as_empty(cells)
            except csv.Error as error:
                raise ValueError(
                    unclosed_message(path.name, index + 1)
                ) from error
    raise ValueError(
        f"{path.name} には、列の名前の行に選んだ行 (上から {index + 1} 行目) "
        "がありません。列の名前の行を選び直してください。"
    )


def unclosed_before(path: Path, encoding: str, sep: str, end: int) -> bool:
    """
    行の位置が end より前で始まる欄に, 閉じない引用符があるかを返す関数

    pandas と csv.reader (strict でない) は, 閉じない引用符の後を
    ファイルの終わりまで 1 つの欄として読み, エラーにしない. 読めないと
    決まった後に, エラーの文を選ぶためだけに使う

    Parameters
    ----------
    path: Path
        ファイル
    encoding: str
        文字コード
    sep: str
        区切り文字 (1 文字)
    end: int
        調べる行の終わり (先頭の行を 0 とし, 空行も数える)

    Returns
    ----------
    unclosed: bool
        引用符を厳しく見た csv.reader が, end 行目までにエラーになるか
    """
    # strict=True は, 閉じない引用符をファイルの終わりでエラーにする
    with open(path, encoding=encoding, newline="") as file:
        reader = csv.reader(file, delimiter=sep[:1] or ",", strict=True)
        try:
            for number, _ in enumerate(reader):
                if number + 1 >= end:
                    return False
        except csv.Error:
            return True

    return False


def unclosed_message(name: str, last: int) -> str:
    """
    閉じない引用符の欄があって読めないときの, エラーの文を返す関数

    Parameters
    ----------
    name: str
        ファイルの名前
    last: int
        調べた最後の行 (上から何行目か. 1 から数える)

    Returns
    ----------
    message: str
        読めない理由と, 何を直すかの案内
    """
    # 直す範囲を, 上から何行目までかで書く
    message = (
        f"{name} の上から {last} 行目までに、引用符「\"」が閉じていない欄が"
        "あるので読めません。テキストエディタで開き、閉じていない「\"」を"
        "直して保存してください。その後、読み方を決め直してから選び直して"
        "ください。"
    )

    return message


def split_rows(text: str, sep: str) -> list[list[str]]:
    """
    文字列を行に分け, 行ごとにセルのリストにする関数

    行の数え方は pandas の skiprows と同じで, 引用符の中の改行は行の
    区切りとしない (列の名前に改行がある CSV でも, 行の位置を読み込みと
    そろえるため). 空白の区切り文字は引用符を見ないので, 改行で分ける

    Parameters
    ----------
    text: str
        文字列
    sep: str
        区切り文字 (空白は連続した空白を 1 つとして分ける)

    Returns
    ----------
    rows: list[list[str]]
        行ごとのセルのリスト (空行は空のリスト. 末尾の改行の後の空の行は
        除く)
    """
    # csv で読めない文字 (古い Python の NUL など) があれば改行で分ける
    if sep != " ":
        try:
            reader = csv.reader(
                io.StringIO(text, newline=""), delimiter=sep[:1] or ","
            )
            return [blank_as_empty(cells) for cells in reader]
        except csv.Error:
            pass
    rows = [split_line(line, sep) for line in split_lines(text)]

    return rows


def blank_as_empty(cells: list[str]) -> list[str]:
    """
    空白だけの行を空のリストにする関数

    1 つのセルが空白だけの行は, split_line と同じく空行とする. 区切り
    文字だけの行 (タブ区切りの「\\t\\t」など) は, 空のセルのリストの
    ままにする

    Parameters
    ----------
    cells: list[str]
        csv.reader で分けた 1 行のセル

    Returns
    ----------
    cells: list[str]
        1 つのセルが空白だけなら空のリスト, それ以外はそのまま
    """
    # 空白だけの行は空行
    if len(cells) == 1 and not cells[0].strip():
        return []

    return cells


def split_line(line: str, sep: str) -> list[str]:
    """
    1 行の文字列を, 区切り文字で分けたセルのリストにする関数

    Parameters
    ----------
    line: str
        1 行の文字列 (改行を除く)
    sep: str
        区切り文字 (空白は連続した空白を 1 つとして分ける)

    Returns
    ----------
    cells: list[str]
        セルのリスト (空行は空のリスト. 引用符で囲んだ区切り文字は
        分けない)
    """
    # 空行は空のリスト
    if not line.strip():
        return []
    if sep == " ":
        return line.split()
    cells = next(csv.reader([line], delimiter=sep[:1] or ","))

    return cells


def shape_given(options: dict[str, Any]) -> bool:
    """
    表に整える読み込みの設定があるかを返す関数

    Parameters
    ----------
    options: dict[str, Any]
        読み込みの設定

    Returns
    ----------
    given: bool
        header_row, data_start, columns, names, headers のどれかが空で
        ないか
    """
    # 空の文字列と空のリストは指定なし
    values = (
        options.get("header_row"), options.get("data_start"),
        options.get("columns"), options.get("names"), options.get("headers"),
    )
    given = any(
        value is not None and value != "" and value != []
        for value in values
    )

    return given


def check_headers(
    header: list[str], positions: list[int], expected: list[str]
) -> None:
    """
    列の名前の行の文字列が, 読み方を決めたときと同じかを確かめる関数

    Parameters
    ----------
    header: list[str]
        今のファイルの列の名前の行のセル
    positions: list[int]
        使う列の位置
    expected: list[str]
        読み方を決めたときに, 使う列の位置で列の名前の行に書かれていた
        文字列 (位置の順)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        数が合わない場合と, 文字列が違う列がある場合
    """
    # 列が増えたり減ったりして位置がずれると, 黙って別の列を読むので止める
    if len(expected) != len(positions):
        raise ValueError(
            f"読み方を決めたときに保存した列の名前は {len(expected)} 個ですが、"
            f"使う列は {len(positions)} 列です。読み方を決め直して"
            "ください。"
        )
    for position, text in zip(positions, expected):
        found = header[position].strip() if position < len(header) else ""
        # 全角と半角の違い (％ と %) では止めない. 大文字と小文字は区別
        if same_text(found, text):
            continue
        where = f"列の名前の行の左から {position + 1} 列目"
        now = (
            f"{where}は「{found}」で、" if found
            else f"{where}には列の名前がありません。"
        )
        raise ValueError(
            f"{now}読み方を決めたときに保存した列の名前は「{text}」です。"
            "ファイルの列が増えたか減ったか、列の名前が変わった可能性が"
            "あります。読み方を決め直してください。"
        )


def same_text(first: str, second: str) -> bool:
    """
    2 つの文字列が, 全角と半角の違いを除いて同じかを返す関数

    Parameters
    ----------
    first: str
        文字列
    second: str
        文字列

    Returns
    ----------
    same: bool
        NFKC で正規化し, 前後の空白を除いた文字列が同じか (大文字と
        小文字は区別する)
    """
    # 全角の英数字と記号を半角にそろえて比べる
    same = unicodedata.normalize("NFKC", first).strip() == (
        unicodedata.normalize("NFKC", second).strip()
    )

    return same


def read_shaped(
    path: Path, sep: str, encoding: str, options: dict[str, Any]
) -> tuple[pd.DataFrame, dict, list[int]]:
    """
    説明の行がある CSV を, 列の名前の行, データの始まる行, 使う列の
    設定どおりに読む関数

    Parameters
    ----------
    path: Path
        ファイル
    sep: str
        区切り文字
    encoding: str
        文字コード
    options: dict[str, Any]
        読み込みの設定 (header_row, data_start, columns, names, headers)

    Returns
    ----------
    frame: pd.DataFrame
        使う列だけを, 設定の順と名前で並べた表
    settings: dict
        表を読むのに使った, pandas の read_csv の引数
    positions: list[int]
        表の列ごとの, ファイルの中の位置

    Raises
    ----------
    ValueError
        設定が読めない場合と, ファイルと合わない場合
    """
    # 行の位置は先頭の行を 0 とし, 空行も数える (pandas の skiprows と同じ).
    # header の infer は指定なしと同じ
    if options.get("header", "infer") not in (None, "infer"):
        raise ValueError(
            "見出しの行の指定と、読み方を決める設定は一緒に使えません。"
            "見出しの行の指定を外してください。"
        )
    header_row = to_position(options.get("header_row"), "列の名前の行")
    data_start = to_position(options.get("data_start"), "データの始まる行")
    if data_start is None:
        data_start = 0 if header_row is None else header_row + 1
    if header_row is not None and data_start <= header_row:
        raise ValueError(
            "データの始まる行は、列の名前の行より後にしてください。"
        )
    settings = {
        "sep": r"\s+" if sep == " " else sep, "encoding": encoding,
        "header": None, "skiprows": data_start,
        "engine": "python" if sep == " " else "c",
        **({} if sep == " " else {"low_memory": False})
    }
    try:
        frame = pd.read_csv(path, **settings)
    except pd.errors.EmptyDataError as error:
        # 閉じない引用符の欄があると, pandas はその後を全て 1 つの欄として
        # 読み, 行が無いという的外れなエラーになる
        if sep != " " and unclosed_before(path, encoding, sep, data_start):
            raise ValueError(
                unclosed_message(path.name, data_start)
            ) from error
        raise ValueError(
            f"{path.name} には、データの始まる行 (上から {data_start + 1} "
            "行目) より後に行がありません。データの始まる行を選び直して"
            "ください。"
        ) from error

    # 使う列を選ぶ
    width = frame.shape[1]
    positions = to_positions(options.get("columns"))
    if positions is None:
        positions = list(range(width))
    outside = [position for position in positions if position >= width]
    if outside:
        raise ValueError(
            f"ファイルに無い列 (左から {outside[0] + 1} 列目) があります。"
            f"このファイルのデータは {width} 列です。使う列を選び直して"
            "ください。"
        )

    # 列の名前の行が読み方を決めたときと同じかを確かめ, 名前を付ける
    # (無ければ列の名前の行の文字列, それも無ければ位置の番号)
    header = (
        [] if header_row is None
        else read_row(path, encoding, sep, header_row)
    )
    expected = to_names(options.get("headers"))
    if expected is not None and header_row is not None:
        check_headers(header, positions, expected)
    names = to_names(options.get("names"))
    if names is not None:
        if len(names) != len(positions):
            raise ValueError(
                f"列の名前は {len(names)} 個ですが、使う列は "
                f"{len(positions)} 列です。数をそろえてください。"
            )
        check_names(names)
    else:
        names = unique_names([
            header[position].strip()
            if position < len(header) and header[position].strip()
            else str(position)
            for position in positions
        ])
    frame = frame[positions]
    frame.columns = names

    return frame, settings, positions


def number_value(value: Any) -> Optional[float]:
    """
    比べる値を数として読む関数 (画面からの文字列も読む)

    Parameters
    ----------
    value: Any
        比べる値

    Returns
    ----------
    number: Optional[float]
        数 (数として読めなければ None)
    """
    # 真偽値は数にしない. 全角の数字と桁区切りのカンマも読む
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if not isinstance(value, str):
        return None
    text = unicodedata.normalize("NFKC", value).strip().replace(",", "")
    try:
        number = float(text)
    except ValueError:
        return None

    return number


def compared_values(
    values: pd.Series, compare: str, value: Any, name: str
) -> tuple[pd.Series, Any]:
    """
    作る列の元の列と比べる値を, 比べられる形にそろえる関数

    Parameters
    ----------
    values: pd.Series
        元の列
    compare: str
        比べ方
    value: Any
        比べる値 (画面からは文字列)
    name: str
        作る列の名前 (エラーの文に書く)

    Returns
    ----------
    values: pd.Series
        比べる列 (大小を比べる文字列の列は数にしたもの)
    value: Any
        比べる値 (数の列と比べる数の文字列は数. in はリスト)

    Raises
    ----------
    ValueError
        大小を比べる値が数でない場合
    """
    # in の値はリスト (文字列は先にカンマで分ける). 数の列なら各値を数に
    numeric = pd.api.types.is_numeric_dtype(values) and not (
        pd.api.types.is_bool_dtype(values)
    )
    if compare == "in":
        items = value.split(",") if isinstance(value, str) else value
        if not isinstance(items, (list, tuple)):
            items = [items]
        items = [item.strip() if isinstance(item, str) else item
                 for item in items]
        if numeric:
            items = [
                number if (number := number_value(item)) is not None
                else item
                for item in items
            ]
        return values, items

    # 大小を比べる場合は, 値と列を数にそろえる
    number = number_value(value)
    ordered = compare in ("<", "<=", ">", ">=")
    if ordered and number is None:
        raise ValueError(
            f"作る列 {name} の比べる値 {value} が数ではありません。"
            "数を入れてください。"
        )
    if (ordered or numeric) and number is not None:
        value = number
        if not numeric:
            converted = to_numbers(values)
            values = converted if converted is not None else (
                pd.to_numeric(values, errors="coerce")
            )

    return values, value


def derive_columns(frame: pd.DataFrame, specs: Any) -> pd.DataFrame:
    """
    読み込みの設定 derive の, 条件から作る列を表に足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        読み込んだ表
    specs: Any
        作る列の辞書のリスト (1 つなら辞書でもよい). 辞書のキーは前処理の
        手順 condition と同じ (name, column, compare, value, positive,
        negative). name は必ず書く

    Returns
    ----------
    result: pd.DataFrame
        作った列を後ろに足した表. 合う値と合わない値が両方とも数なら,
        作る列は欠損の有無に依らず float にする (学習と推論で型を
        そろえるため)

    Raises
    ----------
    ValueError
        設定が読めない場合と, 元の列が無い場合, 作る列の名前が重なる場合
    """
    # 比べ方は前処理の手順 condition と同じものを使う
    if specs is None or specs == [] or specs == "":
        return frame
    if isinstance(specs, dict):
        specs = [specs]
    if not isinstance(specs, (list, tuple)) or not all(
        isinstance(spec, dict) for spec in specs
    ):
        raise ValueError(
            "作る列の設定が読めません。作る列ごとに、名前、元の列、比べ方、"
            "比べる値を指定してください。"
        )
    result = frame
    for spec in specs:
        name = str(spec.get("name") or "").strip()
        column = spec.get("column")
        compare = spec.get("compare", "==")
        if not name:
            raise ValueError("作る列の名前を入れてください。")
        if name in result.columns:
            raise ValueError(
                f"作る列の名前 {name} は、もうある列と同じです。"
                "別の名前にしてください。"
            )
        if column not in result.columns:
            raise ValueError(
                f"作る列 {name} の元の列 {column} がありません。"
                "元の列を選び直してください。"
            )
        if compare not in COMPARES:
            raise ValueError(
                f"作る列 {name} の比べ方 {compare} には対応していません。"
                f"{'、'.join(COMPARES)} のどれかを選んでください。"
            )
        values, value = compared_values(
            result[column], compare, spec.get("value"), name
        )
        positive, negative = spec.get("positive", 1), spec.get("negative", 0)
        made = apply_condition(
            pd.DataFrame({"value": values}),
            {"column": "value", "compare": compare, "value": value,
             "name": "made", "positive": positive, "negative": negative},
            {}
        )["made"]

        # 数の値は欠損が無くても float (欠損が入る推論のときと同じ型)
        if all(
            isinstance(item, (int, float, np.integer, np.floating))
            and not isinstance(item, bool) for item in (positive, negative)
        ):
            made = made.astype(float)
        result = result.copy()
        result[name] = made.to_numpy()

    return result


def only_text_column(text: str, options: dict) -> bool:
    """
    列が文の列 1 つだけの表 (推論する文だけを並べた表など) かを返す関数

    Parameters
    ----------
    text: str
        ファイルの先頭の文字
    options: dict
        読み込みの設定

    Returns
    ----------
    only: bool
        列の名前の行 (先頭の空でない行) が, 設定の文の列か文字のまま読む列の
        名前だけか
    """
    # 名前は引用符で囲んで書かれることもある. 前後の空白とタブは, 列の名前の
    # 一部か, 値の無い列の区切りなので取り除かない
    first = next((line for line in split_lines(text) if line.strip()), "")
    names = [options.get("text_column"), *written_names(
        options.get("as_written"), [first]
    )]
    only = any(name and first in (name, f'"{name}"') for name in names)

    return only


def load_csv(path: Path, **options: Any) -> Data:
    """
    区切り文字の表を読み込む関数

    Parameters
    ----------
    path: Path
        ファイル
    **options: Any
        sep (区切り文字), encoding (文字コード), header (ヘッダーの行,
        無い場合は None), header_row (列の名前の行), data_start (データの
        始まる行), columns (使う列の位置), names (使う列の名前), headers
        (読み方を決めたときに列の名前の行に書かれていた文字列), derive
        (条件から作る列), time_column (日時の列), kind (table で時系列の
        推定を止める), text_column (文の列), as_written (文字のまま読む列)

    Returns
    ----------
    data: Data
        表か時系列のデータ
    """
    # 文字コードと区切り文字の推定
    head = read_head(path)
    encoding = options.get("encoding") or guess_encoding(head)
    text = head.decode(encoding, errors="replace")
    sep = options.get("sep")
    if not sep:
        # 文の列だけの表には区切り文字が無い. 推定すると, 英語の文の語の
        # 間の空白を区切りと取り違える
        sep = ("," if only_text_column(text, options)
               else guess_delimiter(text))
    header = options.get("header", "infer")
    shaped = shape_given(options)

    # 読み込み (空白区切りは連続した空白を 1 つとして扱う). 先頭より後で
    # 読めない文字があれば, 次の文字コードで読み直す
    order = [encoding] + [e for e in ENCODINGS if e != encoding]
    if options.get("encoding"):
        order = [encoding]
    for candidate in order:
        try:
            if shaped:
                frame, settings, positions = read_shaped(
                    path, sep, candidate, options
                )
            else:
                settings = {
                    "sep": r"\s+" if sep == " " else sep,
                    "encoding": candidate, "header": header,
                    "engine": "python" if sep == " " else "c",
                    **({} if sep == " " else {"low_memory": False})
                }
                frame = pd.read_csv(path, **settings)
                positions = list(range(frame.shape[1]))
            encoding = candidate
            break
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError as error:
            raise ValueError(f"{path.name} は空です。") from error
        except pd.errors.ParserError as error:
            raise ValueError(uneven_message(path.name, str(error))) from error
    else:
        # 選んだ文字コードで読めない (推定では最後の候補が必ず読める)
        raise ValueError(
            f"{path.name} は文字コード「{encoding}」では読めません。"
            "読み込みの設定で文字コードを選び直してください。"
        )

    # 見出しの行より列の多い行があると, pandas は多い分を行の名前 (index)
    # にして読む. 列を取り違えた表になるので, 読めないとして止める (気付き
    # を読み違えた表に出さないため)
    if not frame.index.equals(pd.RangeIndex(len(frame))):
        raise ValueError(short_header_message(
            path.name, head.decode(encoding, errors="replace"), sep
        ))

    # 条件から作る列は, 数の列と比べられるよう, 文字に入れ替える前の値で作る
    places = list(written_places(list(frame.columns), options))
    frame = derive_columns(frame, options.get("derive"))
    if places:
        put_texts(frame, places, csv_cells(
            path, [positions[place] for place in places], settings
        ))
    data = finish_table(frame, options)
    data.source = {"encoding": encoding, "sep": sep}

    return data


def sniff_json(path: Path) -> float:
    """
    JSON の表として読めるかの確率を返す関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    score: float
        確率
    """
    # 拡張子と先頭の文字で判定
    if not path.is_file():
        return 0.0
    suffix = path.suffix.lower()
    head = read_head(path, 4096).lstrip()
    if suffix in (".jsonl", ".ndjson"):
        return 0.9 if head.startswith(b"{") else 0.3
    if suffix == ".json":
        return 0.9 if head[:1] in (b"[", b"{") else 0.2
    if head[:1] == b"{" and b"\n{" in head:
        return 0.5

    return 0.0


def load_json(path: Path, **options: Any) -> Data:
    """
    JSON (レコードの配列, 列の辞書, 1 行 1 レコード) を表として読む関数

    Parameters
    ----------
    path: Path
        ファイル
    **options: Any
        records (レコードの配列がある鍵の名前, 入れ子の場合), encoding
        (文字コード), time_column, kind, text_column, as_written (文字のまま
        読む列. 数と真偽値も, ファイルに書いてあるとおりの文字にする)

    Returns
    ----------
    data: Data
        表か時系列のデータ
    """
    text = path.read_text(encoding=options.get("encoding", "utf-8-sig"))
    lines = path.suffix.lower() in (".jsonl", ".ndjson")
    frame = json_frame(text, lines, options.get("records"), {})
    places = list(written_places(list(frame.columns), options))
    if places:
        # 5.0 や 1e3 も, 書いてある文字のまま
        cells = json_frame(text, lines, options.get("records"), {
            "parse_int": str, "parse_float": str
        })
        put_texts(
            frame, places, cells.iloc[:, places], ("false", "true")
        )
    data = finish_table(frame, options)

    return data


def json_frame(
    text: str, lines: bool, records: Optional[str], parsers: dict
) -> pd.DataFrame:
    """
    JSON の文字を表にする関数

    Parameters
    ----------
    text: str
        ファイルの中身
    lines: bool
        1 行 1 レコードと決まっているか (拡張子から)
    records: Optional[str]
        レコードの配列がある鍵の名前
    parsers: dict
        json.loads に渡す, 数の読み方 (parse_int, parse_float)

    Returns
    ----------
    frame: pd.DataFrame
        表

    Raises
    ----------
    ValueError
        中身が表の形でない場合
    """
    # 1 行 1 レコードの形
    stripped = text.lstrip()
    if lines or (
        stripped.startswith("{") and "\n{" in stripped
        and not looks_like_single_object(stripped)
    ):
        rows = [json.loads(line, **parsers) for line in text.splitlines()
                if line.strip()]
        frame = pd.json_normalize(rows)
        return frame

    # レコードの配列か, 配列を持つ辞書か, 列の辞書の形
    value = json.loads(text, **parsers)
    if records:
        value = value[records]
    elif isinstance(value, dict):
        lists = [key for key, item in value.items() if isinstance(item, list)]
        if len(lists) == 1 and all(
            isinstance(row, dict) for row in value[lists[0]][:10]
        ):
            value = value[lists[0]]
    if isinstance(value, list):
        frame = pd.json_normalize(value)
    elif isinstance(value, dict):
        frame = pd.DataFrame(value)
    else:
        raise ValueError("JSON の中身が表の形 (配列か辞書) ではありません。")

    return frame


def looks_like_single_object(text: str) -> bool:
    """
    文字が 1 つの JSON の値 (整形された辞書など) かを判定する関数

    Parameters
    ----------
    text: str
        ファイルの中身

    Returns
    ----------
    single: bool
        全体が 1 つの JSON として読めるか
    """
    # 全体を JSON として読めるかで判定
    try:
        json.loads(text)
        single = True
    except json.JSONDecodeError:
        single = False

    return single


def sniff_parquet(path: Path) -> float:
    """
    parquet として読めるかの確率を返す関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    score: float
        確率
    """
    # 拡張子と先頭の目印で判定
    if not path.is_file():
        return 0.0
    score = 0.95 if read_head(path, 4) == b"PAR1" else 0.0

    return score


def load_parquet(path: Path, **options: Any) -> Data:
    """
    parquet を読み込む関数

    Parameters
    ----------
    path: Path
        ファイル
    **options: Any
        time_column, kind, text_column, as_written (文字のまま読む列. 数で保
        存された列は, 値を書いた文字にする)

    Returns
    ----------
    data: Data
        表か時系列のデータ
    """
    # pyarrow で読み込み
    try:
        frame = pd.read_parquet(path)
    except ImportError as error:
        raise ImportError(
            "parquet を読むには pyarrow が必要です (pip install pyarrow)。"
        ) from error
    places = list(written_places(list(frame.columns), options))
    if places:
        # 欠損のある整数の列を小数にしない型で読み直す (大きな番号の桁を失わ
        # ないため)
        put_texts(frame, places, pd.read_parquet(
            path, columns=[frame.columns[place] for place in places],
            dtype_backend="numpy_nullable"
        ))
    data = finish_table(frame, options)

    return data


def sniff_excel(path: Path) -> float:
    """
    Excel として読めるかの確率を返す関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    score: float
        確率
    """
    # 拡張子と, xlsx の中身の zip の目印で判定
    if not path.is_file() or path.suffix.lower() not in (".xlsx", ".xlsm"):
        return 0.0
    score = 0.9 if read_head(path, 2) == b"PK" else 0.0

    return score


def load_excel(path: Path, **options: Any) -> Data:
    """
    Excel のシートを読み込む関数

    Parameters
    ----------
    path: Path
        ファイル
    **options: Any
        sheet (シートの名前か番号, 既定は最初のシート), time_column, kind,
        text_column, as_written (文字のまま読む列. 文字で保存されたセルはその
        まま, 数で保存されたセルは値を書いた文字にする. 書式で 001 と見せて
        いる 1 は「1」, 12% は「0.12」になる)

    Returns
    ----------
    data: Data
        表か時系列のデータ
    """
    # openpyxl で 1 つのシートを読み込み, 全てのシートの名前も記録 (他の
    # シートがあることを気付きにするため)
    sheet = options.get("sheet", 0)
    try:
        with pd.ExcelFile(path) as book:
            names = [str(name) for name in book.sheet_names]
            # 番号は範囲の中, 名前は有るものだけ (無いものは日本語のエラー)
            if isinstance(sheet, (int, np.integer)):
                if not -len(names) <= int(sheet) < len(names):
                    raise ValueError(
                        f"シートの番号 {sheet} がありません (0 から "
                        f"{len(names) - 1}。シート: {', '.join(names)})。"
                    )
                current = names[int(sheet)]
                sheet = int(sheet)
            elif str(sheet) in names:
                current = sheet = str(sheet)
            else:
                raise ValueError(
                    f"シート {sheet} がありません (シート: {', '.join(names)})。"
                )
            frame = pd.read_excel(book, sheet_name=sheet)
            places = list(written_places(list(frame.columns), options))
            if places:
                put_texts(frame, places, pd.read_excel(
                    book, sheet_name=sheet, usecols=places,
                    dtype=object, keep_default_na=False, na_values=[""]
                ), ("FALSE", "TRUE"))
    except ImportError as error:
        raise ImportError(
            "Excel を読むには openpyxl が必要です (pip install openpyxl)。"
        ) from error
    header = [None if str(name).startswith("Unnamed: ") else name
              for name in frame.columns]
    if title_above([header] + frame.head(TITLE_ROWS - 1).values.tolist()):
        raise ValueError(title_message(path.name, current))
    data = finish_table(frame, options)
    data.source = {**data.source, "sheets": names, "sheet": current}

    return data


def blank_cell(value: Any) -> bool:
    """
    表のセルが空かを返す関数

    Parameters
    ----------
    value: Any
        セルの値

    Returns
    ----------
    blank: bool
        None, NaN, 空白だけの文字列なら True
    """
    # 欠損と空白だけの文字
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    blank = isinstance(value, str) and not value.strip()

    return blank


def title_above(rows: list[list[Any]]) -> bool:
    """
    シートの先頭の行が, 表の上に置いた題か空の行かを返す関数

    Parameters
    ----------
    rows: list[list[Any]]
        シートの先頭の行 (セルの値の並び. 空のセルは None か NaN)

    Returns
    ----------
    title: bool
        先頭の行が空か, 左端のセルだけに値があり (題), その後に 2 つ以上の
        セルに値のある行があって, その最初の行が数でないセルだけ (列の
        名前の行) なら True
    """
    # 名前の無い列の見出しを題と取り違えないよう, 後の行が列の名前の行に
    # 見えるときだけにする
    if not rows:
        return False
    filled = [k for k, value in enumerate(rows[0]) if not blank_cell(value)]
    if filled not in ([], [0]):
        return False
    for row in rows[1:]:
        values = [value for value in row if not blank_cell(value)]
        if len(values) >= 2:
            title = all(isinstance(value, str) for value in values)
            return title

    return False


def title_message(name: str, sheet: str) -> str:
    """
    表の上に題か空の行があるシートの, 理由と直し方の文を返す関数

    Parameters
    ----------
    name: str
        ファイルの名前
    sheet: str
        シートの名前

    Returns
    ----------
    message: str
        理由と直し方
    """
    # 何が起きたかと, Excel での直し方 (1 行目が列の名前の行で, 右の列の
    # 名前が空の表も同じ判定に当たるので, その直し方も添える)
    message = (
        f"{name} のシート「{sheet}」は、表の上に題か空の行があるので、列の"
        "名前の行が分かりません。Excel で表より上の行を消し、1 行目を列の"
        "名前の行にして保存し直してから、選び直してください。列の名前が"
        " 1 行目にあり、右の列の名前が空のときは、空の列にも名前を入れて"
        "保存し直してから選び直してください。"
    )

    return message


def excel_title_reason(path: Path) -> Optional[str]:
    """
    Excel の最初のシートの, 表の上に題か空の行があるときの理由を返す関数

    Parameters
    ----------
    path: Path
        xlsx か xlsm のファイル

    Returns
    ----------
    reason: Optional[str]
        題か空の行があれば理由と直し方. 無いか, openpyxl が無いか,
        読めなければ None (読み込みのエラーに任せる)
    """
    # 先頭の行だけを読み出し専用で読む
    try:
        import openpyxl
    except ImportError:
        return None
    try:
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            sheet = book.worksheets[0]
            rows = [list(row) for row in sheet.iter_rows(
                max_row=TITLE_ROWS, values_only=True
            )]
            name = sheet.title
        finally:
            book.close()
    except Exception as error:  # noqa: BLE001 (壊れたファイルは読み込みで)
        LOGGER.warning("Excel の先頭を読めません: %s", error)
        return None
    reason = title_message(path.name, name) if title_above(rows) else None

    return reason


def sniff_npy(path: Path) -> float:
    """
    numpy の配列のファイルとして読めるかの確率を返す関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    score: float
        確率
    """
    # 拡張子と先頭の目印で判定
    if not path.is_file():
        return 0.0
    head = read_head(path, 6)
    if path.suffix.lower() == ".npy" and head == b"\x93NUMPY":
        return 0.8
    if path.suffix.lower() == ".npz" and head[:2] == b"PK":
        return 0.8

    return 0.0


def load_npy(path: Path, **options: Any) -> Data:
    """
    numpy の 1 次元か 2 次元の配列を表として読む関数

    Parameters
    ----------
    path: Path
        ファイル (.npy か .npz. pickle は使わない)
    **options: Any
        key (.npz の中の配列の名前, 既定は最初の配列), columns (列の名前)

    Returns
    ----------
    data: Data
        表のデータ. .npz にほかの配列もあれば, 読み込みの記録の unread_arrays に
        その名前と形を残す

    Raises
    ----------
    ValueError
        3 次元以上の配列の場合と, Python のオブジェクトか複素数の配列の場合
    """
    # pickle を許さずに読み込み
    key, unread = path.stem, None
    try:
        loaded = np.load(path, allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            key = options.get("key") or loaded.files[0]
            array = loaded[key]
            unread = unread_arrays(path, key)
        else:
            array = loaded
    except ValueError as error:
        # numpy の英語の例外の代わりに, 直し方の文
        if not str(error).startswith("Object arrays"):
            raise
        raise ValueError(
            f"{path.name} の配列 {key} は{dtype_reason(np.dtype(object))}"
        ) from error

    # 列の統計では虚部が黙って消え, 表のファイルにも書けない
    if np.iscomplexobj(array):
        raise ValueError(
            f"{path.name} の配列 {key} は複素数なので、表の列にできません。"
            f"読み方を「{LOADER_NAMES['array_file']}」にして、選び直して"
            "ください。"
        )
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError(
            f"表として読めるのは 1 次元か 2 次元の配列です (形 {array.shape})。"
        )

    # 列の名前を付けて表にする
    columns = unique_names(options.get("columns") or [
        f"x{index}" for index in range(array.shape[1])
    ])
    frame = pd.DataFrame(array, columns=columns)
    data = Data(kind="table", frame=frame)
    if unread is not None:
        data.source = {"unread_arrays": unread}

    return data


def unread_arrays(path: Path, key: str) -> Optional[dict]:
    """
    .npz の 1 つの配列だけを表として読むときの, 使わないほかの配列の記録を返す関数

    Parameters
    ----------
    path: Path
        .npz のファイル
    key: str
        表として読む配列の名前

    Returns
    ----------
    record: Optional[dict]
        read (読む配列の名前), arrays (使わない配列の name と shape の辞書の並び.
        ファイルの中の順), as_arrays (数値の配列のファイルとしても読めるか). ほか
        の配列が無いか, 形の書き方を知らない配列があれば None
    """
    # 循環の import を避けるため, ここで読む
    from ml_eda.arrays import sniff_array_file
    from ml_eda.npzfiles import npz_headers

    # ほかの配列の頭を読めなくても, 表は読める
    try:
        headers = npz_headers(path)
    except ValueError:
        return None
    others = [{"name": name, "shape": list(shape)}
              for name, (shape, _) in headers.items() if name != key]
    if not others:
        return None

    # 入力にする配列を決められないファイルは, 数値の配列としては読めない
    try:
        as_arrays = sniff_array_file(path) > 0
    except ValueError:
        as_arrays = False
    record = {"read": key, "arrays": others, "as_arrays": as_arrays}

    return record


def register_builtin() -> None:
    """
    組み込みの読み込みを登録する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 表と時系列の読み込み
    table_options = {
        "time_column": "日時の列 (時系列として読む。省略すると推定)",
        "kind": "table と書くと時系列の推定をしない",
        "text_column": "文の列 (1 行が 1 つの文の、文のデータとして読む)",
        "as_written": "文字のまま読む列のリスト (数や None に見える文字も変え"
                      "ず、空のセルだけを欠損にする)",
    }
    register_loader(Loader(
        "csv", "table", (".csv", ".tsv", ".txt", ".dat", ".data"),
        sniff_csv, load_csv,
        {"sep": "区切り文字 (省略すると推定)",
         "encoding": "文字コード (省略すると推定)",
         "header": "列の名前の行 (先頭の行を 0 とする。無い場合は null)",
         "header_row": "表に整えるときの列の名前の行 (先頭の行を 0 とし、"
                       "空行も数える。もう一方の列の名前の行の設定とは"
                       "一緒に使えない)",
         "data_start": "データの始まる行 (数え方は列の名前の行と同じ。"
                       "省略すると列の名前の行の次の行)",
         "columns": "使う列の位置のリスト (左端の列を 0 とする。省略すると"
                    "全ての列)",
         "names": "使う列に付ける名前のリスト (使う列の位置の順。省略すると"
                  "列の名前の行の文字列)",
         "headers": "読み方を決めたときに、使う列の位置で列の名前の行に"
                    "書かれていた文字列 (使う列の位置の順。違うファイルは"
                    "エラーにする)",
         "derive": "条件から作る列のリスト (name、column、compare、value、"
                   "positive、negative。比べ方は前処理の condition と同じ)",
         **table_options},
        "区切り文字の表 (csv, tsv など)"
    ))
    register_loader(Loader(
        "json", "table", (".json", ".jsonl", ".ndjson"), sniff_json,
        load_json,
        {"records": "レコードの配列がある鍵 (入れ子の場合)",
         "encoding": "文字コード (既定 utf-8)", **table_options},
        "JSON (レコードの配列、列の辞書、1 行 1 レコード)"
    ))
    register_loader(Loader(
        "parquet", "table", (".parquet",), sniff_parquet, load_parquet,
        dict(table_options), "parquet (pyarrow が必要)"
    ))
    register_loader(Loader(
        "excel", "table", (".xlsx", ".xlsm"), sniff_excel, load_excel,
        {"sheet": "シートの名前か番号 (既定は最初)", **table_options},
        "Excel のシート (openpyxl が必要)"
    ))
    register_loader(Loader(
        "npy", "table", (".npy", ".npz"), sniff_npy, load_npy,
        {"key": ".npz の中の配列の名前", "columns": "列の名前の並び"},
        "numpy の 1 次元か 2 次元の配列"
    ))


register_builtin()
