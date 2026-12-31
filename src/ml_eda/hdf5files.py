"""
HDF5 (.h5, .hdf5 など) を, 同じ中身の .npz に広げて読む部品

ロボットの動きの記録や計算の結果は, 何回分もの記録を 1 つの HDF5 に入れて配ることが多
い. グループをフォルダと同じにみて, 同じ種類の配列を持つグループが並んでいれば, 1 つを
1 回の記録とし, .npz を並べたフォルダに広げる. 並んでいなければ, 全体を 1 つの .npz に
する. 広げた後は, どの段階も .npz と同じ所を通る
"""
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple, Optional, Union

import numpy as np

from ml_eda.data import SourceChanged
from ml_eda.loaders import check_inside
from ml_eda.media import (
    IMAGE_LEVELS, METADATA_TABLE, NOTE_SUFFIXES, SPLIT_NAMES, is_readme,
    list_files, metadata_key, read_metadata, scan_levels
)

# HDF5 の拡張子
HDF5_EXTENSIONS = (".h5", ".hdf5", ".hdf", ".he5")

# h5py が無いときの案内 (画面の文)
INSTALL_HELP = "HDF5 を読むには h5py が必要です (pip install h5py)。"

# 広げた物が消えていて, 元の HDF5 からも作り直せないときの文 (画面の文)
GONE_MESSAGE = (
    "元の HDF5 が、読み込んだ後に変わったか、無くなっています。データを読み込み直し"
    "てください。"
)

# 正解の表を使わないときの文 (画面の文)
TABLE_MESSAGE = (
    f"表 {METADATA_TABLE} は使いません。表の行と結び付けられるのは、1 件を 1 つの "
    "HDF5 にして、2 つ以上並べたときだけです。"
)

# 読む配列の型 (真偽値, 整数, 小数, 複素数)
NUMBER_KINDS = "biufc"

# 1 度に読む大きさと, 圧縮のまとまりに合わせて増やすときの上限 (バイト)
BLOCK_BYTES, CHUNK_BYTES = 32 * 2 ** 20, 256 * 2 ** 20

# 広げた後に残しておくディスクの空き (バイト)
SPARE_BYTES = 2 ** 30

# .npz の中の配列 1 つに, 中身のほかに要る大きさの見込み (バイト)
HEAD_BYTES = 512

# たどるグループの深さと, 1 つのファイルから読む配列とグループの数の上限 (同じグループ
# を何度も指すファイルで終わらなくなることを防ぐ)
GROUP_LEVELS, MAX_MEMBERS = 32, 1_000_000

# 番号が付いていても, 1 回の記録の中の部品の名前 (cam_0, joint_1 など)
PART_WORDS = (
    "arm", "body", "cam", "camera", "finger", "hand", "joint", "leg", "link",
    "obj", "object", "part", "robot", "sensor", "view"
)

# 動作の配列の名前
ACTION_NAMES = ("action", "actions")

# 圧縮した写真の, 先頭の目印
PHOTO_MARKS = {b"\xff\xd8\xff": "JPEG", b"\x89PNG": "PNG"}

# フォルダの名前に使えない文字 (使えない OS があるものも)
UNSAFE = re.compile(r'[\\:*?"<>|\x00-\x1f]')

# 名前の長さの上限
NAME_LENGTH = 100

# 広げた物を置くフォルダの名前と, 使われなくなってから消すまでの秒数
CACHE_NAME, KEEP_SECONDS = "ml_eda_hdf5", 24 * 60 * 60

# 広げ終わったことと, ファイルごとの大きさの記録
DONE_NAME = "sizes.json"

# 広げ方の番号 (広げ方を変えたら増やし, 前に広げた物を使わないようにする)
LAYOUT_VERSION = 1

# 気付きに並べる名前の数
SHOWN_NAMES = 3

# このプロセスで広げた場所 (使っている間に消さないため)
USED: set[Path] = set()

# 同じファイルを同時に 2 度広げないための鍵
LOCK = threading.Lock()


class Held(NamedTuple):
    # ファイルの中の場所
    place: str
    shape: tuple
    dtype: np.dtype


class Branch(NamedTuple):
    # 直下の数値の配列と, 下のグループ (どちらも名前から)
    arrays: dict
    groups: dict


class Pack(NamedTuple):
    # 広げた先の場所 (名前の並び. 拡張子は付けない)
    parts: tuple
    file: Path
    # 配列の名前から Held
    arrays: dict


class Plan(NamedTuple):
    # 広げた後の名前 (フォルダでなければ .npz まで付ける)
    name: str
    folder: bool
    packs: tuple
    # 読み方と, 使わなかったものの説明 (画面の文)
    notes: tuple
    # 一緒に置く正解の表 (使わなければ None)
    table: Optional[Path]


def hdf5_files(target: Path) -> list[Path]:
    """
    HDF5 として読む場所の, HDF5 のファイルを並べる関数

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ

    Returns
    ----------
    files: list[Path]
        HDF5 のファイル (名前の順). HDF5 でないか, 説明のほかのファイルの方が多い
        ディレクトリでは空
    """
    if not target.is_dir():
        files = [target] if target.is_file() and (
            target.suffix.lower() in HDF5_EXTENSIONS
        ) else []
        return files
    files = list_files(target, HDF5_EXTENSIONS, IMAGE_LEVELS)
    if not files:
        return files

    return files if len(files) > len(other_files(target)) else []


def other_files(target: Path) -> list[str]:
    """
    HDF5 と一緒に置いた, ほかの種類のファイルを並べる関数

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ

    Returns
    ----------
    others: list[str]
        ディレクトリからの場所 (名前の順). 説明のファイルと, 直下の正解の表は除く. フ
        ァイルなら空
    """
    others = sorted(
        "/".join(parts) for entry, parts in scan_levels(target, IMAGE_LEVELS)
        if entry.is_file() and not is_readme(entry.name)
        and parts != (METADATA_TABLE,)
        and Path(entry.name).suffix.lower() not in (
            *HDF5_EXTENSIONS, *NOTE_SUFFIXES
        )
    ) if target.is_dir() else []

    return others


def table_of(target: Path) -> Optional[Path]:
    """
    HDF5 と一緒に置いた正解の表の場所を返す関数

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ

    Returns
    ----------
    table: Optional[Path]
        直下の metadata.csv (無ければ None)
    """
    place = target / METADATA_TABLE
    table = place if target.is_dir() and place.is_file() else None

    return table


def is_hdf5(path: Union[str, Path]) -> bool:
    """
    HDF5 として読む場所かを返す関数

    Parameters
    ----------
    path: Union[str, Path]
        場所

    Returns
    ----------
    hdf5: bool
        HDF5 のファイルか, HDF5 を並べたディレクトリなら True (中は見ない)
    """
    hdf5 = bool(hdf5_files(Path(path).expanduser()))

    return hdf5


def import_h5py() -> Any:
    """
    h5py を読み込む関数

    Parameters
    ----------
    None

    Returns
    ----------
    h5py: Any
        h5py

    Raises
    ----------
    ValueError
        入っていない場合 (入れ方の案内)
    """
    # ほかの読めない理由と同じ形で伝えるため, ImportError にはしない
    try:
        import h5py
    except ImportError as error:
        raise ValueError(INSTALL_HELP) from error

    return h5py


def unusable_reason(dataset: Any, h5py: Any) -> Optional[str]:
    """
    読まない配列なら, その理由を返す関数

    Parameters
    ----------
    dataset: Any
        h5py の Dataset
    h5py: Any
        h5py

    Returns
    ----------
    reason: Optional[str]
        画面の文に入れる理由 (読めるなら None)
    """
    # ほかのファイルを指す配列は, 選んでいない場所の中身を読むことになる
    if dataset.is_virtual or dataset.external:
        return "ほかのファイルの中身を指す配列"
    if dataset.shape is None:
        return "中身の無い配列"
    filters = dataset.id.get_create_plist()
    for index in range(filters.get_nfilters()):
        code, _, _, name = filters.get_filter(index)
        if not h5py.h5z.filter_avail(code):
            label = name.decode("utf-8", "replace").split(";")[0] or str(code)
            return f"この PC では開けない圧縮 ({label}) の配列"
    form = photo_form(dataset, h5py)
    if form is not None:
        return f"{form} に圧縮したままの写真"
    if dataset.dtype.kind in NUMBER_KINDS:
        return None
    reason = "文字の配列" if (
        dataset.dtype.kind in "SU" or h5py.check_string_dtype(dataset.dtype)
    ) else "数値でない配列"

    return reason


def photo_form(dataset: Any, h5py: Any) -> Optional[str]:
    """
    写真を圧縮したまま入れた配列なら, その形式を返す関数

    Parameters
    ----------
    dataset: Any
        h5py の Dataset (1 行に 1 枚の, バイトの並び)
    h5py: Any
        h5py

    Returns
    ----------
    form: Optional[str]
        JPEG か PNG (写真でなければ None)
    """
    # バイトの並びを入れる形だけを見て, 先頭の 1 枚の頭を読む
    kept = h5py.check_vlen_dtype(dataset.dtype)
    rows = dataset.dtype == np.uint8 and dataset.ndim == 2
    if not (rows or kept == np.uint8 or dataset.dtype.kind in "SV") or (
        dataset.ndim == 0 or 0 in dataset.shape
    ):
        return None
    try:
        head = bytes(np.asarray(dataset[(0,) * (dataset.ndim - rows)]))[:4]
    except (OSError, TypeError, ValueError):
        return None
    form = next((form for mark, form in PHOTO_MARKS.items()
                 if head.startswith(mark)), None)

    return form


def read_branch(
    group: Any, h5py: Any, skipped: list, above: tuple = (),
    found: Optional[Counter] = None
) -> Branch:
    """
    グループの下の, 数値の配列の名前, 形, 型を, 中身を読まずに並べる関数

    Parameters
    ----------
    group: Any
        h5py の File か Group
    h5py: Any
        h5py
    skipped: list
        読まない配列の (場所, 理由) を足す並び
    above: tuple = ()
        上のグループの番地 (自分の上を指すグループで回り続けないため)
    found: Optional[Counter] = None
        見つけた配列とグループの数 (上限を見るため)

    Returns
    ----------
    branch: Branch
        直下の配列と, 下のグループ

    Raises
    ----------
    ValueError
        配列とグループが多すぎる場合
    """
    found = Counter() if found is None else found
    above = (*above, h5py.h5o.get_info(group.id).addr)
    branch = Branch({}, {})
    for given in group:
        link = group.get(given, getlink=True)
        place = f"{group.name.rstrip('/')}/{given}"
        # ほかの場所を指すものは開かない (同じ配列を 2 度読むか, 選んでいないファイ
        # ルを読むことになる)
        if not isinstance(link, h5py.HardLink):
            skipped.append((place, "ほかの場所を指す名前"))
            continue
        found["members"] += 1
        if found["members"] > MAX_MEMBERS:
            raise ValueError(
                f"{Path(group.file.filename).name} は、中の配列とグループが "
                f"{MAX_MEMBERS:,} 個より多いので読めません。"
            )

        # .npz の中の場所として書けない名前は, 書ける名前にする
        name = "_" if given == ".." else given.encode(
            "utf-8", "replace"
        ).decode("utf-8").replace("\\", "_")
        item = group[given]
        if isinstance(item, h5py.Group):
            if h5py.h5o.get_info(item.id).addr not in above and (
                len(above) < GROUP_LEVELS
            ):
                branch.groups[name] = read_branch(
                    item, h5py, skipped, above, found
                )
            continue
        if not isinstance(item, h5py.Dataset):
            continue
        reason = unusable_reason(item, h5py)
        if reason is None:
            branch.arrays[name] = Held(place, item.shape, item.dtype)
        else:
            skipped.append((place, reason))

    return branch


def flat_arrays(branch: Branch) -> dict[str, Held]:
    """
    グループの下の全ての配列を, グループからの名前 (obs/object) で並べる関数

    Parameters
    ----------
    branch: Branch
        グループ

    Returns
    ----------
    arrays: dict[str, Held]
        名前から配列. 浅い所の配列を先にする (名前の順だと, おまけの infos/qpos が,
        主な observations より先に来ることがある)
    """
    found = []
    pending = [("", branch)]
    while pending:
        head, here = pending.pop(0)
        found += [(f"{head}{name}", held)
                  for name, held in here.arrays.items()]
        pending += [(f"{head}{name}/", below)
                    for name, below in here.groups.items()]
    arrays = dict(found)

    return arrays


def is_numbered(name: str) -> bool:
    """
    グループの名前が, 1 回ごとに番号を付けた名前かを返す関数

    Parameters
    ----------
    name: str
        グループの名前

    Returns
    ----------
    numbered: bool
        数字が入っていて, カメラや関節などの部品の名前でなければ True
    """
    words = re.findall(r"[a-z]+", name.lower())
    numbered = re.search(r"[0-9]", name) is not None and (
        not words or words[-1] not in PART_WORDS
    )

    return numbered


def is_split(names: list[str]) -> bool:
    """
    学習用とテスト用に分けた名前だけかを返す関数

    Parameters
    ----------
    names: list[str]
        グループかファイルの名前

    Returns
    ----------
    split: bool
        どれも train や test などの言葉なら True
    """
    split = all(name.lower() in SPLIT_NAMES for name in names)

    return split


def sibling_runs(branch: Branch) -> dict[str, dict[str, Held]]:
    """
    直下のグループのうち, 1 つを 1 回の記録とみなすものを返す関数

    Parameters
    ----------
    branch: Branch
        親のグループ

    Returns
    ----------
    runs: dict[str, dict[str, Held]]
        グループの名前から, 中の配列 (記録が並んでいなければ空)
    """
    held = {name: flat_arrays(below)
            for name, below in branch.groups.items()}
    held = {name: arrays for name, arrays in held.items() if arrays}

    # 番号の付いた名前は, 半分以上 (2 つ以上) にある配列を 1 つでも持つもの
    numbered = {name: arrays for name, arrays in held.items()
                if is_numbered(name)}
    counts = Counter(key for arrays in numbered.values() for key in arrays)
    shared = {key for key, count in counts.items()
              if count >= 2 and 2 * count >= len(numbered)}
    runs = {name: arrays for name, arrays in numbered.items()
            if arrays.keys() & shared}
    if len(runs) >= 2:
        return runs

    # 番号の無い名前は, 学習用とテスト用に分けたものだけ. 速さと渦度のように, 量ごとに
    # x, y, z を分けたグループも同じ形になるため. 下に記録が並べば, そちらを選ぶ
    runs = held if len(held) >= 2 and is_split([*held]) and not any(
        sibling_runs(branch.groups[name]) for name in held
    ) and len({frozenset(arrays) for arrays in held.values()}) == 1 else {}

    return runs


def lone_run(branch: Branch) -> dict[tuple, dict[str, Held]]:
    """
    番号の付いた 1 つのグループに全ての配列が入っていれば, そのグループを返す関数

    Parameters
    ----------
    branch: Branch
        ファイル全体

    Returns
    ----------
    run: dict[tuple, dict[str, Held]]
        グループの場所 (名前の並び) から, 中の配列 (無ければ空)
    """
    parts: tuple = ()
    while not branch.arrays:
        below = [(name, group) for name, group in branch.groups.items()
                 if flat_arrays(group)]
        if len(below) != 1:
            break
        name, branch = below[0]
        parts = (*parts, name)
        if is_numbered(name):
            return {parts: flat_arrays(branch)}

    return {}


def find_runs(branch: Branch) -> dict[tuple, dict[str, Held]]:
    """
    ファイルの中の, 1 つを 1 回の記録とみなすグループを返す関数

    Parameters
    ----------
    branch: Branch
        ファイル全体

    Returns
    ----------
    runs: dict[tuple, dict[str, Held]]
        グループの場所 (名前の並び) から, 中の配列 (無ければ空)
    """
    # 浅い段から見て, 配列の半分より多くが入る初めの段を選ぶ. それより深い段を選ぶの
    # は, 人ごとなどに分けた下に, 全ての配列がもっと多く並ぶときだけ
    total = len(flat_arrays(branch))
    best = lone_run(branch)
    count = len(best)
    level: dict[tuple, Branch] = {(): branch}
    while level:
        found = {parts: sibling_runs(here) for parts, here in level.items()}
        runs = {(*parts, name): arrays for parts, held in found.items()
                for name, arrays in held.items()}
        most = max(map(len, found.values()))
        covered = sum(map(len, runs.values()))
        if most > count and (
            covered == total if best else 2 * covered > total
        ):
            best, count = runs, most
        level = {(*parts, name): below for parts, here in level.items()
                 for name, below in here.groups.items()}

    return best


def shared_head(places: list[tuple]) -> int:
    """
    どの場所にも共通する, 番号の無い上のグループの数を返す関数

    Parameters
    ----------
    places: list[tuple]
        グループの場所 (名前の並び)

    Returns
    ----------
    head: int
        除いてよい数 (data/demo_0 の data など. 最後の名前は残す)
    """
    head = 0
    while places[0] and all(len(parts) > head + 1 for parts in places) and len(
        {parts[head] for parts in places}
    ) == 1 and not is_numbered(places[0][head]):
        head += 1

    return head


def safe_name(name: str) -> str:
    """
    グループの名前を, ファイルの名前に使える形にする関数

    Parameters
    ----------
    name: str
        グループの名前

    Returns
    ----------
    safe: str
        使えない文字を _ にした名前 (. で始まる名前は隠しファイルになるので, 頭に _
        を足す)
    """
    safe = UNSAFE.sub("_", name)[:NAME_LENGTH].rstrip(". ")
    safe = f"_{safe}" if not safe or safe.startswith(".") else safe

    return safe


def number_key(parts: tuple) -> tuple:
    """
    名前の中の番号の順に並べるための鍵を返す関数

    Parameters
    ----------
    parts: tuple
        名前の並び

    Returns
    ----------
    key: tuple
        文字と数を分けた並び (demo_2 が demo_10 より前になる)
    """
    key = tuple(
        tuple(int(piece) if index % 2 else piece
              for index, piece in enumerate(re.split(r"([0-9]+)", part)))
        for part in parts
    )

    return key


def even_numbers(places: list[tuple]) -> list[tuple]:
    """
    名前の順が番号の順と違うときに, 番号の桁をそろえる関数

    Parameters
    ----------
    places: list[tuple]
        番号の順に並べた名前の並び

    Returns
    ----------
    even: list[tuple]
        同じ順の名前の並び. demo_2 と demo_10 があれば, demo_02 と demo_10 にする.
        フォルダの中は名前の順に読むため. 名前の順のままでよければ変えない
    """
    if places == sorted(places):
        return places
    widths: Counter = Counter()
    for parts in places:
        for depth, part in enumerate(parts):
            for index, piece in enumerate(re.split(r"([0-9]+)", part)):
                if index % 2:
                    key = (depth, re.sub(r"[0-9]+", "#", part), index)
                    widths[key] = max(widths[key], len(piece))
    even = [
        tuple(
            "".join(
                piece.zfill(widths[
                    (depth, re.sub(r"[0-9]+", "#", part), index)
                ]) if index % 2 else piece
                for index, piece in enumerate(re.split(r"([0-9]+)", part))
            ) for depth, part in enumerate(parts)
        ) for parts in places
    ]

    return even


def file_packs(file: Path, skipped: list) -> tuple[list[Pack], str]:
    """
    1 つの HDF5 を, どの .npz に広げるかを決める関数

    Parameters
    ----------
    file: Path
        HDF5 のファイル
    skipped: list
        読まない配列の (場所, 理由) を足す並び

    Returns
    ----------
    packs: tuple[list[Pack], str]
        .npz ごとの中身と, 読み方 (runs は並んだグループ, lone は 1 つだけの
        グループ, whole はファイル全体). 数値の配列が無ければ中身は空

    Raises
    ----------
    ValueError
        HDF5 でないか, 壊れている場合, pandas の表の場合
    """
    h5py = import_h5py()
    try:
        with h5py.File(file, "r") as opened:
            if any("pandas_type" in opened[name].attrs for name in opened
                   if isinstance(opened.get(name, getlink=True),
                                 h5py.HardLink)):
                raise ValueError(
                    f"{file.name} は pandas の表を入れた HDF5 なので読めませ"
                    "ん。CSV か parquet で保存し直してから、選び直してください。"
                )
            branch = read_branch(opened, h5py, skipped)
    except (OSError, RuntimeError, KeyError) as error:
        reason = (
            "読み出しの権限が無くて読めません。権限を付けてから、選び直して"
            "ください。"
        ) if isinstance(error, PermissionError) else (
            "ほかのソフトが書き込んでいるので読めません。書き終わってから、選び"
            "直してください。"
        ) if isinstance(error, BlockingIOError) else (
            "途中で切れているか、HDF5 の形式ではないので読めません。"
        )
        raise ValueError(f"{file.name} は、{reason}") from error
    runs = find_runs(branch)
    way = ("runs" if len(runs) > 1 else "lone") if runs else "whole"
    if not runs:
        arrays = flat_arrays(branch)
        runs = {(): arrays} if arrays else {}
    packs = [Pack(parts, file, arrays) for parts, arrays in runs.items()]
    used = {held.place for pack in packs for held in pack.arrays.values()}
    skipped += [(held.place, "記録のグループの外にある配列")
                for held in flat_arrays(branch).values()
                if held.place not in used]

    return packs, way


def read_plan(target: Path) -> Plan:
    """
    HDF5 をどう広げるかを, 中身を広げずに決める関数

    Parameters
    ----------
    target: Path
        HDF5 のファイルか, HDF5 を並べたディレクトリ

    Returns
    ----------
    plan: Plan
        広げ方

    Raises
    ----------
    ValueError
        h5py が無い場合と, 読めない場合 (理由と直し方)
    """
    plan = kept_plan(target, file_states(target))

    return plan


def file_states(target: Path) -> tuple:
    """
    HDF5 のファイルと正解の表の, 場所, 大きさ, 更新時刻を並べる関数

    Parameters
    ----------
    target: Path
        HDF5 のファイルか, HDF5 を並べたディレクトリ

    Returns
    ----------
    states: tuple
        読むファイルごとの組 (書き直すと変わる) の並びと, 使わないファイルの場所の並び
    """
    table = table_of(target)
    states = (tuple(
        (str(file), file.stat().st_size, file.stat().st_mtime_ns)
        for file in [*hdf5_files(target), *([table] if table else [])]
    ), tuple(other_files(target)))

    return states


@lru_cache(maxsize=4)
def kept_plan(target: Path, states: tuple) -> Plan:
    """
    広げ方を決めて, 覚えておく関数

    入れる前の確認, 読み込み, 写しで, 同じファイルの何万個もの配列を何度も並べるため

    Parameters
    ----------
    target: Path
        HDF5 のファイルか, HDF5 を並べたディレクトリ
    states: tuple
        file_states の結果 (書き直したファイルの古い広げ方を返さないため)

    Returns
    ----------
    plan: Plan
        広げ方

    Raises
    ----------
    ValueError
        h5py が無い場合と, 読めない場合 (理由と直し方)
    """
    files = hdf5_files(target)
    skipped: list = []
    held = [file_packs(file, skipped) for file in files]
    ways = {way for packs, way in held if packs}
    if not ways:
        raise ValueError(empty_message(target, skipped))

    # ファイルが 1 つなら, フォルダに入れてあっても, そのファイルを選んだのと同じ.
    # どのファイルにも記録が 1 つなら, ファイルの名前だけで分かる
    single = len(files) == 1
    named = single or "runs" in ways
    packs = []
    for file, (found, _) in zip(files, held):
        base = () if single else file.relative_to(target).with_suffix("").parts
        head = 0 if not found else shared_head(
            [pack.parts for pack in found]
        ) if named else len(found[0].parts)
        packs += [
            pack._replace(parts=(*base, *pack.parts[head:])
                          or (file.stem,)) for pack in found
        ]
    packs.sort(key=lambda pack: number_key(pack.parts))
    given = [pack.parts for pack in packs]
    places = even_numbers([
        tuple(map(safe_name, parts)) for parts in given
    ])
    if len({"/".join(parts).lower() for parts in places}) < len(places):
        raise ValueError(
            f"{target.name} には、ファイルの名前にすると同じになるグループがある"
            "ので読めません。大文字と小文字や記号のほかも違う名前に変えてから、選"
            "び直してください。"
        )
    packs = [pack._replace(parts=parts)
             for pack, parts in zip(packs, places)]
    folder = len(packs) > 1
    name = safe_name(files[0].stem if single else target.name) if (
        folder
    ) else f"{places[0][-1]}.npz"
    check_names(target, packs)
    check_steps(target, packs)

    # 表の行は, 1 つのファイルが 1 件のときだけ結び付く
    skipped += [(place, "ほかの種類のファイル") for place in other_files(target)]
    notes, table = plan_notes(packs, given, ways, skipped), table_of(target)
    if table is not None and not (
        folder and len({pack.file for pack in packs}) == len(packs)
    ):
        notes.append(TABLE_MESSAGE)
        table = None

    return Plan(name, folder, tuple(packs), tuple(notes), table)


def empty_message(target: Path, skipped: list) -> str:
    """
    数値の配列が無い HDF5 の, 読めない理由を返す関数

    Parameters
    ----------
    target: Path
        選んだ場所
    skipped: list
        読まない配列の (場所, 理由)

    Returns
    ----------
    message: str
        理由と直し方
    """
    held = f"中にあるのは、{skipped_text(skipped)}です。" if skipped else ""
    message = (
        f"{target.name} には、読める数値の配列がありません。{held}数値の配列が"
        "入った HDF5 を選び直してください。"
    )

    return message


def check_names(target: Path, packs: list[Pack]) -> None:
    """
    中の配列の名前がそろわない HDF5 の集まりを断る関数

    Parameters
    ----------
    target: Path
        選んだ場所
    packs: list[Pack]
        広げる .npz

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        半分以上 (2 つ以上) に入っている配列が 1 つも無い場合
    """
    counts = Counter(name for pack in packs for name in pack.arrays)
    most = max(counts.values())
    if len(packs) == 1 or most >= 2 and 2 * most >= len(packs):
        return
    shown = [f"{pack.file.name} は {'、'.join([*pack.arrays][:SHOWN_NAMES])}"
             for pack in packs[:2]]
    raise ValueError(
        f"{target.name} の {len(packs):,} 件は、中の配列の名前がそろっていない"
        f"ので、1 つを 1 件としては読めません (例: {'、'.join(shown)})。同じ種"
        "類の配列を同じ名前で入れた HDF5 だけを選び直してください。"
    )


def check_steps(target: Path, packs: list[Pack]) -> None:
    """
    観測が動作より 1 つ長い記録を断る関数

    動作の前と後の観測を全て入れた記録では, そのまま長さをそろえると, 観測と動作の時
    刻がずれる

    Parameters
    ----------
    target: Path
        選んだ場所
    packs: list[Pack]
        広げる .npz

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        動作の配列のある記録の半分より多くで, ほかの配列がちょうど 1 つ長い場合
    """
    longer: list[tuple[str, str, int]] = []
    counted = 0
    for pack in packs:
        action = next((
            name for name, held in pack.arrays.items() if held.shape
            and name.split("/")[-1].lower() in ACTION_NAMES
        ), None)
        if action is None:
            continue
        counted += 1
        length = pack.arrays[action].shape[0]
        name = next((
            name for name, held in pack.arrays.items() if held.shape
            and held.shape[0] == length + 1 and length > 1
        ), None)
        if name is not None:
            longer.append((name, action, length))
    if 2 * len(longer) <= counted:
        return
    name, action, length = longer[0]
    raise ValueError(
        f"{target.name} では、{name} が {length + 1:,} 時刻、{action} が "
        f"{length:,} 時刻で、観測が動作より 1 つ長くなっています。このまま読むと"
        "観測と動作の時刻がずれるので読めません。長い方の配列から最後の 1 時刻を"
        "除いて保存し直してから、選び直してください。"
    )


def skipped_text(skipped: list) -> str:
    """
    読まない配列を, 理由ごとに名前と数でまとめた文を返す関数

    Parameters
    ----------
    skipped: list
        読まない配列の (場所, 理由)

    Returns
    ----------
    text: str
        画面の文に入れる並び
    """
    # 記録ごとに繰り返す名前は, 最後の名前でまとめる
    held: dict[str, Counter] = {}
    for place, reason in skipped:
        held.setdefault(reason, Counter())[place.split("/")[-1]] += 1
    text = "、".join(
        f"{reason} {sum(names.values()):,} 個 "
        f"({'、'.join([*names][:SHOWN_NAMES])}"
        f"{' など' if len(names) > SHOWN_NAMES else ''})"
        for reason, names in held.items()
    )

    return text


def plan_notes(
    packs: list[Pack], given: list[tuple], ways: set, skipped: list
) -> list[str]:
    """
    どう読んだかと, 使わなかったものの説明を返す関数

    Parameters
    ----------
    packs: list[Pack]
        広げる .npz
    given: list[tuple]
        名前を直す前の, グループとファイルの名前
    ways: set
        ファイルごとの読み方
    skipped: list
        読まない配列の (場所, 理由)

    Returns
    ----------
    notes: list[str]
        画面の文
    """
    names = ["/".join(parts) for parts in given]
    shown = "、".join(names[:2]) + (" など" if len(names) > 2 else "")
    count = len(packs)
    if count == 1 and "lone" in ways:
        notes = [
            f"HDF5 の中のグループは {names[0]} の 1 つだけなので、その中の配列を "
            "1 回の記録として読みます。"
        ]
    elif count == 1:
        notes = [
            "HDF5 の中に、同じ配列を持つグループの並びが無いので、全ての配列を 1 "
            "つのファイルにまとめた配列として読みます。"
        ]
    else:
        noun = "グループ" if "runs" in ways else "ファイル"
        way = "学習用とテスト用などに分けたデータ" if is_split(names) else (
            "1 つずつ 1 件"
        )
        notes = [
            f"HDF5 の{noun} {count:,} 個 ({shown}) を、{way}として読みます。"
        ]
    changed = next((
        (name, "/".join(pack.parts)) for name, pack in zip(names, packs)
        if name != "/".join(pack.parts)
    ), None)
    if changed is not None:
        notes.append(
            "番号の順に並ぶように、名前の番号の桁をそろえます "
            f"({changed[0]} は {changed[1]})。"
            if [number_key((name,)) for name in names] == [
                number_key(("/".join(pack.parts),)) for pack in packs
            ] else
            "ファイルの名前に使えない文字を置き換えます "
            f"({changed[0]} は {changed[1]})。"
        )

    # 一部の記録にだけ無い配列と, 読まなかった配列
    counts = Counter(name for pack in packs for name in pack.arrays)
    lacking = [(name, count - held) for name, held in counts.items()
               if held < count]
    if lacking:
        listed = "、".join(f"{name} は {lost:,} 件"
                          for name, lost in lacking[:SHOWN_NAMES])
        more = " など" if len(lacking) > SHOWN_NAMES else ""
        notes.append(f"一部の件に無い配列があります ({listed}に無い{more})。")
    if skipped:
        notes.append(f"使わないものは、{skipped_text(skipped)}です。")

    return notes


def needed_bytes(plan: Plan) -> int:
    """
    広げるのに要るディスクの大きさを, 形と型から見積もる関数

    Parameters
    ----------
    plan: Plan
        広げ方

    Returns
    ----------
    needed: int
        バイトの数
    """
    needed = sum(
        HEAD_BYTES + held.dtype.itemsize * int(np.prod(
            held.shape, dtype=object
        )) for pack in plan.packs for held in pack.arrays.values()
    )

    return needed


def read_blocks(dataset: Any) -> Iterator[np.ndarray]:
    """
    配列を先頭の軸で分けて, 少しずつ読む関数

    Parameters
    ----------
    dataset: Any
        h5py の Dataset

    Returns
    ----------
    blocks: Iterator[np.ndarray]
        続けて並べると元の配列になる部分
    """
    if dataset.ndim == 0 or 0 in dataset.shape:
        yield np.asarray(dataset[()])
        return

    # 圧縮のまとまりを何度も広げないように, その行の数の倍数にする
    row = dataset.dtype.itemsize * int(np.prod(
        dataset.shape[1:], dtype=object
    ))
    step = max(1, BLOCK_BYTES // max(1, row))
    held = dataset.chunks[0] if dataset.chunks else 1
    if held * row <= CHUNK_BYTES:
        step = max(1, step // held) * held
    for start in range(0, dataset.shape[0], step):
        yield dataset[start:start + step]


def pack_place(root: Path, pack: Pack) -> Path:
    """
    広げる .npz の場所を返す関数

    Parameters
    ----------
    root: Path
        広げる先のディレクトリ
    pack: Pack
        .npz の中身

    Returns
    ----------
    place: Path
        場所
    """
    place = root.joinpath(*pack.parts[:-1], f"{pack.parts[-1]}.npz")

    return place


def write_pack(file: Any, pack: Pack, place: Path) -> None:
    """
    グループの配列を, 圧縮しない .npz に少しずつ書く関数

    Parameters
    ----------
    file: Any
        開いた h5py の File (None なら, 中身を書かずに形と型だけを書く)
    pack: Pack
        書く配列
    place: Path
        .npz の場所

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        途中で切れているなど, 中身を読めない場合
    """
    place.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(place, "w", zipfile.ZIP_STORED) as archive:
        for name, held in pack.arrays.items():
            # 同じ中身なら同じファイルになるように, 日時は決まった値のまま
            entry = zipfile.ZipInfo(f"{name}.npy")
            dtype = np.dtype(held.dtype.str).newbyteorder("=")
            with archive.open(entry, "w", force_zip64=True) as stream:
                np.lib.format.write_array_header_1_0(stream, {
                    "descr": np.lib.format.dtype_to_descr(dtype),
                    "fortran_order": False, "shape": held.shape,
                })
                if file is None:
                    continue
                try:
                    for block in read_blocks(file[held.place]):
                        stream.write(np.ascontiguousarray(
                            block, dtype
                        ).tobytes())
                except (OSError, RuntimeError, KeyError) as error:
                    if getattr(error, "errno", None) is not None:
                        raise
                    raise ValueError(
                        f"{pack.file.name} の {held.place} を読めません。ファ"
                        "イルが途中で切れているか、壊れています。"
                    ) from error


def write_table(plan: Plan, target: Path, root: Path) -> None:
    """
    正解の表を, ファイルの場所を広げた後の名前に直して書く関数

    Parameters
    ----------
    plan: Plan
        広げ方
    target: Path
        HDF5 を並べたディレクトリ
    root: Path
        .npz を並べたディレクトリ

    Returns
    ----------
    None
    """
    if plan.table is None:
        return
    place = root / plan.table.name
    try:
        frame = read_metadata(plan.table, "array")
    except ValueError:
        # 読めない理由は, .npz と一緒に置いた表と同じ所で伝える
        shutil.copyfile(plan.table, place)
        return
    moved = {
        metadata_key(pack.file.relative_to(target).as_posix()):
        pack_place(root, pack).relative_to(root).as_posix()
        for pack in plan.packs
    }
    frame.apply(
        lambda column: column.map(metadata_key).map(moved).fillna(column)
    ).to_csv(place, index=False, encoding="utf-8")


@contextmanager
def hdf5_heads(target: Path) -> Iterator[Path]:
    """
    形と型だけを書いた .npz に広げて, その場所を貸す関数

    読み込みの選び方は, .npz の頭だけで決まる. 大きい中身を広げる前に, 同じ中身の
    .npz と同じ所で選ぶため

    Parameters
    ----------
    target: Path
        HDF5 のファイルか, HDF5 を並べたディレクトリ

    Returns
    ----------
    place: Iterator[Path]
        .npz を並べたディレクトリか, 1 つの .npz (使い終わると消える)

    Raises
    ----------
    ValueError
        h5py が無い場合と, 読めない場合
    """
    plan = read_plan(target)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder) / plan.name if plan.folder else Path(folder)
        for pack in plan.packs:
            write_pack(None, pack, pack_place(root, pack))
        write_table(plan, target, root)
        yield root if plan.folder else pack_place(root, plan.packs[0])


def hdf5_notes(target: Path) -> list[str]:
    """
    読む前に伝える, HDF5 の読み方と, 要るディスクの空きの文を返す関数

    Parameters
    ----------
    target: Path
        HDF5 のファイルか, HDF5 を並べたディレクトリ

    Returns
    ----------
    notes: list[str]
        画面の文

    Raises
    ----------
    ValueError
        h5py が無い場合と, 読めない場合
    """
    plan = read_plan(target)
    needed = needed_bytes(plan)
    notes = [*plan.notes] + ([
        f"中身を広げてから読むので、ディスクに {size_text(needed)} の空きが要り"
        "ます。"
    ] if needed >= SPARE_BYTES else [])

    return notes


def check_links(target: Path) -> None:
    """
    HDF5 か正解の表が, 選んだディレクトリの外を指すリンクなら止まる関数 (.npz と同じ決
    まり)

    Parameters
    ----------
    target: Path
        HDF5 のファイルか, HDF5 を並べたディレクトリ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        外を指すリンクがある場合. 選んだもの自体はリンクでもよい
    """
    if target.is_dir():
        for state in file_states(target)[0]:
            place = Path(state[0])
            check_inside(target, place, place.relative_to(target).as_posix())


def unpack_hdf5(
    path: Union[str, Path], folder: Union[str, Path],
    follow_links: bool = False
) -> tuple[Path, list[str]]:
    """
    HDF5 を, 同じ中身の圧縮しない .npz に広げる関数

    Parameters
    ----------
    path: Union[str, Path]
        HDF5 のファイルか, HDF5 を並べたディレクトリ
    folder: Union[str, Path]
        広げる先のディレクトリ (無ければ作る)
    follow_links: bool = False
        選んだディレクトリの外を指すリンクも読むか

    Returns
    ----------
    opened: tuple[Path, list[str]]
        広げた場所 (.npz を並べたディレクトリか, 1 つの .npz. 同じ名前は置き換える)
        と, どう読んだかの説明 (画面の文)

    Raises
    ----------
    ValueError
        読めない場合と, 空きが足りない場合 (どちらも広げかけを残さない)
    """
    target = Path(path).expanduser()
    plan = read_plan(target)
    if not follow_links:
        check_links(target)
    home = Path(folder).expanduser()
    home.mkdir(parents=True, exist_ok=True)
    needed, free = needed_bytes(plan), shutil.disk_usage(home).free
    if needed + SPARE_BYTES > free:
        raise ValueError(
            f"{target.name} を広げると {size_text(needed)} になりますが、空き"
            f"は {size_text(free)} です。{size_text(needed + SPARE_BYTES)} 以上の"
            "空きを作ってから、選び直してください。"
        )

    # ほかと重ならない一時の名前に広げてから, 名前を変える
    h5py = import_h5py()
    writing = home / f".{uuid.uuid4().hex}.opening"
    held: dict[Path, list[Pack]] = {}
    for pack in plan.packs:
        held.setdefault(pack.file, []).append(pack)
    try:
        writing.mkdir()
        for file, packs in held.items():
            with h5py.File(file, "r") as source:
                for pack in packs:
                    write_pack(source, pack, pack_place(writing, pack))
        write_table(plan, target, writing)
        opened = home / plan.name
        remove_place(opened)
        (
            writing if plan.folder else pack_place(writing, plan.packs[0])
        ).replace(opened)
    finally:
        shutil.rmtree(writing, ignore_errors=True)

    return opened, list(plan.notes)


def remove_place(place: Path) -> None:
    """
    ファイルかディレクトリがあれば消す関数

    Parameters
    ----------
    place: Path
        場所

    Returns
    ----------
    None
    """
    if place.is_dir() and not place.is_symlink():
        shutil.rmtree(place)
    else:
        place.unlink(missing_ok=True)


def size_text(size: int) -> str:
    """
    バイトの数を, 画面に出す大きさの文字にする関数

    Parameters
    ----------
    size: int
        バイトの数

    Returns
    ----------
    text: str
        GB (1 GB より小さければ MB) の文字
    """
    text = f"{size / 1e9:,.1f} GB" if size >= 1e9 else f"{size / 1e6:,.0f} MB"

    return text


def cache_home() -> Path:
    """
    広げた物を置くフォルダを, 無ければ作って返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    home: Path
        一時フォルダの中の, 自分だけが読めるフォルダ (場所は, OS の一時フォルダの設
        定 (TMPDIR など) で変わる)
    """
    # 同じ PC のほかの人が先に作ったフォルダには置かない
    home = Path(tempfile.gettempdir()) / CACHE_NAME
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    if hasattr(os, "getuid") and (
        home.is_symlink() or home.stat().st_uid != os.getuid()
    ):
        home = Path(tempfile.gettempdir()) / f"{CACHE_NAME}_{os.getuid()}"
        home.mkdir(mode=0o700, exist_ok=True)

    return home


def entry_names(target: Path) -> tuple[str, str]:
    """
    広げた物を置く場所の名前を, 元の場所と中身から決める関数

    Parameters
    ----------
    target: Path
        HDF5 のファイルか, HDF5 を並べたディレクトリ

    Returns
    ----------
    names: tuple[str, str]
        元の場所だけで決まる頭と, ファイルの大きさと更新時刻でも変わる名前
    """
    head = hashlib.sha256(str(target.resolve()).encode()).hexdigest()[:16]
    state = hashlib.sha256(
        repr((LAYOUT_VERSION, file_states(target))).encode()
    ).hexdigest()[:16]
    names = (head, f"{head}-{state}")

    return names


def kept_place(entry: Path) -> Optional[tuple[Path, list[str]]]:
    """
    前に広げた物が全て残っていれば, その場所を返す関数

    Parameters
    ----------
    entry: Path
        広げた物を置く場所

    Returns
    ----------
    kept: Optional[tuple[Path, list[str]]]
        広げた場所と, どう読んだかの説明 (OS が一時フォルダを片付けて, 一部でも無く
        なっていれば None)
    """
    try:
        record = json.loads((entry / DONE_NAME).read_text(encoding="utf-8"))
        whole = all(
            (entry / place).stat().st_size == size
            for place, size in record["sizes"].items()
        )
    except (OSError, ValueError, KeyError):
        return None
    kept = (entry / record["name"], record["notes"]) if whole else None

    return kept


def clean_cache(home: Path, head: str, entry: Path) -> None:
    """
    使わなくなった, 広げた物を消す関数

    Parameters
    ----------
    home: Path
        広げた物を置くフォルダ
    head: str
        今から読む場所の, 名前の頭
    entry: Path
        今から使う場所

    Returns
    ----------
    None
    """
    # 元のファイルが変わる前の物と, 1 日使っていない物. 消せない物は残す
    for old in home.iterdir():
        try:
            unused = time.time() - old.stat().st_mtime > KEEP_SECONDS
        except OSError:
            continue
        if old != entry and (
            old.name.startswith(f"{head}-") or unused and old not in USED
        ):
            shutil.rmtree(old, ignore_errors=True)


def fill_entry(target: Path, entry: Path) -> tuple[Path, list[str]]:
    """
    HDF5 を広げて, 広げ終わったことを記録する関数

    Parameters
    ----------
    target: Path
        HDF5 のファイルか, HDF5 を並べたディレクトリ
    entry: Path
        広げた物を置く場所

    Returns
    ----------
    opened: tuple[Path, list[str]]
        広げた場所と, どう読んだかの説明

    Raises
    ----------
    ValueError
        読めない場合と, 空きが足りない場合 (置く場所も残さない)
    """
    try:
        place, notes = unpack_hdf5(target, entry, True)
        files = [place] if place.is_file() else [
            file for file in place.rglob("*") if file.is_file()
        ]
        record = {
            "name": place.name, "notes": notes,
            "sizes": {file.relative_to(entry).as_posix(): file.stat().st_size
                      for file in files},
        }
        writing = entry / f".{uuid.uuid4().hex}.json"
        writing.write_text(json.dumps(record), encoding="utf-8")
        writing.replace(entry / DONE_NAME)
    except BaseException:
        shutil.rmtree(entry, ignore_errors=True)
        raise
    opened = (place, notes)

    return opened


def open_hdf5(
    path: Union[str, Path], follow_links: bool = False
) -> tuple[Path, list[str]]:
    """
    HDF5 を一時フォルダに広げて, 広げた場所を返す関数

    同じファイルを続けて読むときは, 前に広げた物を使う. 広げた物は, 元のファイルが変
    わったときと, 1 日使わなかったときに, 次に HDF5 を開くときに消す

    Parameters
    ----------
    path: Union[str, Path]
        場所
    follow_links: bool = False
        選んだディレクトリの外を指すリンクも読むか

    Returns
    ----------
    opened: tuple[Path, list[str]]
        広げた場所と, どう読んだかの説明. HDF5 として読む場所でなければ, 渡した場所
        と空

    Raises
    ----------
    ValueError
        読めない場合と, 空きが足りない場合
    """
    target = Path(path).expanduser()
    if not hdf5_files(target):
        return target, []
    if not follow_links:
        check_links(target)
    with LOCK:
        home = cache_home()
        head, name = entry_names(target)
        entry = home / name
        clean_cache(home, head, entry)
        opened = kept_place(entry) or fill_entry(target, entry)
        USED.add(entry)
        os.utime(entry)

    return opened


def read_restored(
    loader: Callable[[Any], Any], target: Path, place: Path, key: Any
) -> Any:
    """
    1 件の中身を読み, 読めなければ, 広げた物を確かめてから読み直す関数

    一時フォルダの物は, 読み込んでから長く経つと, OS などが消すことがある

    Parameters
    ----------
    loader: Callable[[Any], Any]
        1 件の中身を読む関数
    target: Path
        HDF5 のファイルか, HDF5 を並べたディレクトリ
    place: Path
        読み込んだときに広げた場所
    key: Any
        loader に渡す, 件の位置か場所

    Returns
    ----------
    item: Any
        中身

    Raises
    ----------
    SourceChanged
        広げた物が消えていて, 元の HDF5 も変わったか無くなっている場合
    """
    try:
        item = loader(key)
    except (OSError, ValueError):
        # 元が同じなら, 広げ直す場所も同じになる
        if open_hdf5(target, True)[0] != place:
            raise SourceChanged(GONE_MESSAGE)
        item = loader(key)

    return item
