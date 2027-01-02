"""
1 件を 1 つの .npz に入れて並べたフォルダを, .npy のフォルダと同じに読む部品

配列が 2 つ以上入った .npz は, 中の配列の場所を run_000.npz/heat の形で書く. 1 つ
だけなら .npy と同じに扱う. .npy を開く所は, この部品の array_header と load_array
を使う
"""
import struct
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Optional

import numpy as np

from ml_eda.arrayprep import dtype_reason, read_header
from ml_eda.media import IMAGE_LEVELS, MAX_FILES, SPLIT_NAMES, list_files

# 1 つの配列のファイルと, 名前の付いた配列を集めたファイルの拡張子
ARRAY_SUFFIX, NPZ_SUFFIX = ".npy", ".npz"

# zip の中の 1 つのファイルの頭の長さと, 名前と追加の情報の長さを書いた場所
ZIP_HEAD, ZIP_SIZES = 30, 26

# 1 つの .npz を 1 件とみなすのに要る, .npz の数
LEAST_ITEMS = 2

# 読めない理由 (画面の文)
BROKEN_NPZ = "途中で切れているか、壊れた .npz です。"


def npz_headers(path: Path) -> dict[str, tuple[tuple, np.dtype]]:
    """
    .npz の中の配列の形と型を, 中身を読まずに並べる関数

    Parameters
    ----------
    path: Path
        .npz のファイル

    Returns
    ----------
    headers: dict[str, tuple[tuple, np.dtype]]
        配列の名前から形と型

    Raises
    ----------
    ValueError
        頭の形式を知らない場合
    zipfile.BadZipFile
        .npz として読めない場合
    """
    state = path.stat()
    headers = dict(kept_headers(path, state.st_mtime_ns, state.st_size))

    return headers


@lru_cache(maxsize=MAX_FILES)
def kept_headers(path: Path, modified: int, size: int) -> dict:
    """
    .npz の中の配列の形と型を読んで, 覚えておく関数

    .npz を何千個並べたフォルダでは, 同じ頭を何度も見るため

    Parameters
    ----------
    path: Path
        .npz のファイル
    modified: int
        更新時刻 (古い頭を返さないため)
    size: int
        ファイルの大きさ (同じ)

    Returns
    ----------
    headers: dict
        npz_headers の結果
    """
    # .npz は .npy を集めた zip なので, 頭だけを読む
    headers = {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if member.endswith(ARRAY_SUFFIX):
                with archive.open(member) as file:
                    headers[member.removesuffix(ARRAY_SUFFIX)] = (
                        read_header(file)
                    )

    return headers


def placed_names(path: Path) -> list[str]:
    """
    .npz の中の配列のうち, 場所として書ける名前を返す関数

    Parameters
    ----------
    path: Path
        .npz のファイル

    Returns
    ----------
    names: list[str]
        名前 (場所にすると別のものを指す ../a などは除く)
    """
    try:
        names = [*npz_headers(path)]
    except (zipfile.BadZipFile, ValueError, OSError, EOFError):
        return []
    names = [
        name for name in names if name and "\\" not in name
        and not PurePosixPath(name).is_absolute()
        and PurePosixPath(name).as_posix() == name
        and ".." not in PurePosixPath(name).parts
    ]

    return names


def array_paths(
    root: Path, levels: int = 2, wanted: tuple = (), each: bool = False
) -> list[Path]:
    """
    ディレクトリの下の数値の配列を, 1 つずつ別の場所として並べる関数

    Parameters
    ----------
    root: Path
        ディレクトリか, 1 つの .npz のファイル
    levels: int = 2
        探す深さ (list_files と同じ)
    wanted: tuple = ()
        設定で選んだ配列の名前 (配列が 1 つだけの .npz でも中の場所にする)
    each: bool = False
        配列が 1 つだけの .npz も中の場所にするか

    Returns
    ----------
    paths: list[Path]
        .npy の場所と, .npz の中の配列の場所 (run_000.npz/heat). .npy の方が多い
        フォルダでは .npz を入れない
    """
    files = list_files(root, (ARRAY_SUFFIX, NPZ_SUFFIX), levels) if (
        root.is_dir()
    ) else [root]
    packs = [file for file in files if file.suffix.lower() == NPZ_SUFFIX]
    if 2 * len(packs) <= len(files):
        return [file for file in files if file not in {*packs}]
    names = {file: placed_names(file) for file in packs}
    inside = each or any(
        len(held) > 1 or {*held} & {*wanted} for held in names.values()
    )

    # 読めない .npz はそのままの場所で返し, 読むときに理由を伝える
    paths = [
        path for file in files for path in (
            [file / name for name in names[file]]
            if inside and names.get(file) else [file]
        )
    ]

    return paths


def npz_spot(path: Path) -> Optional[tuple[Path, str]]:
    """
    .npz の中の配列の場所を, ファイルと配列の名前に分ける関数

    Parameters
    ----------
    path: Path
        場所 (run_000.npz/heat か .npz)

    Returns
    ----------
    spot: Optional[tuple[Path, str]]
        .npz のファイルと配列の名前 (.npz の中でなければ None)

    Raises
    ----------
    ValueError
        .npz そのものの場所で中の配列が 1 つでない場合と, .npz として読め
        ない場合
    """
    for parent in path.parents:
        if parent.suffix.lower() == NPZ_SUFFIX and parent.is_file():
            return parent, path.relative_to(parent).as_posix()
    if path.suffix.lower() != NPZ_SUFFIX:
        return None
    try:
        names = [*npz_headers(path)]
    except zipfile.BadZipFile as error:
        raise ValueError(BROKEN_NPZ) from error
    if len(names) != 1:
        raise ValueError(f"{path.name} には配列が {len(names)} 個あります。")
    spot = (path, names[0])

    return spot


def array_header(path: Path) -> tuple[tuple, np.dtype]:
    """
    .npy か .npz の中の配列の形と型を, 中身を読まずに返す関数

    Parameters
    ----------
    path: Path
        .npy のファイルか, .npz の中の配列の場所

    Returns
    ----------
    header: tuple[tuple, np.dtype]
        形と型

    Raises
    ----------
    ValueError
        .npy でない場合と, その名前の配列が無い場合
    """
    spot = npz_spot(path)
    if spot is None:
        with path.open("rb") as stream:
            header = read_header(stream)
        return header
    file, name = spot
    try:
        header = npz_headers(file).get(name)
    except zipfile.BadZipFile as error:
        raise ValueError(BROKEN_NPZ) from error
    if header is None:
        raise ValueError(f"{file.name} に配列 {name} がありません。")

    return header


def load_array(path: Path, mode: Optional[str] = None) -> np.ndarray:
    """
    .npy か .npz の中の配列を, 元の型のまま読む関数

    Parameters
    ----------
    path: Path
        .npy のファイルか, .npz の中の配列の場所
    mode: Optional[str] = None
        numpy の load の mmap_mode (None なら全てを読む)

    Returns
    ----------
    array: np.ndarray
        配列 (pickle は読まない)

    Raises
    ----------
    ValueError
        .npy でない場合, その名前の配列が無い場合, オブジェクトの配列の場合
    """
    spot = npz_spot(path)
    if spot is None:
        array = np.load(path, mmap_mode=mode, allow_pickle=False)
        return array
    shape, dtype = array_header(path)
    if dtype_reason(dtype) is not None or 0 in shape:
        # 文字の配列と, 中身の無い配列はディスクに置いたままでは開けない
        with np.load(spot[0], allow_pickle=False) as archive:
            array = archive[spot[1]]
        return array
    array = packed_array(*spot, whole=mode is None)

    return array


def packed_array(path: Path, name: str, whole: bool = False) -> np.ndarray:
    """
    .npz の中の配列の 1 つを開く関数

    1 件ずつ読むたびに全体を読まないように, 圧縮していないファイルは中身をディスク
    に置いたまま開き, 圧縮したファイルは広げた配列を覚えておく. 全て使うなら whole
    でそのまま読む方が速い (ディスクに置いたままだと, 読むたびに待つことが
    あるため)

    Parameters
    ----------
    path: Path
        .npz のファイル
    name: str
        配列の名前
    whole: bool = False
        全てをメモリに読むか

    Returns
    ----------
    held: np.ndarray
        配列 (whole なら書き換えてもほかに影響しない)

    Raises
    ----------
    ValueError
        その名前の配列が無い場合, 数値の配列でない場合, 中身を読めない場合
    """
    try:
        with zipfile.ZipFile(path) as archive:
            entry = archive.getinfo(f"{name}.npy")
    except KeyError as error:
        raise ValueError(f"{path.name} に配列 {name} がありません。") from error
    except zipfile.BadZipFile as error:
        raise ValueError(f"{path.name} を読めません。") from error
    if entry.compress_type != zipfile.ZIP_STORED:
        state = path.stat()
        held = unpacked_arrays(path, state.st_mtime_ns, state.st_size)
        if name not in held:
            with np.load(path, allow_pickle=False) as archive:
                held[name] = archive[name]
        return np.array(held[name]) if whole else held[name]

    # 圧縮していなければ .npy がそのまま入っている (頭の形式は読み込みのときに
    # file_headers が確かめ済み)
    with path.open("rb") as file:
        file.seek(entry.header_offset + ZIP_SIZES)
        sizes = struct.unpack("<HH", file.read(ZIP_HEAD - ZIP_SIZES))
        start = entry.header_offset + ZIP_HEAD + sum(sizes)
        file.seek(start)
        reader = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0
        }[np.lib.format.read_magic(file)]
        shape, fortran, dtype = reader(file)
        reason = dtype_reason(dtype)
        if reason is not None:
            raise ValueError(f"{path.name} の配列 {name} は{reason}")
        if whole:
            file.seek(start)
            return np.lib.format.read_array(file, allow_pickle=False)
        opened = np.memmap(path, dtype=dtype, mode="r", offset=file.tell(),
                           shape=shape, order="F" if fortran else "C")

    return opened


@lru_cache(maxsize=1)
def unpacked_arrays(path: Path, modified: int, size: int) -> dict:
    """
    圧縮した .npz の, 広げた配列を覚えておく辞書を返す関数

    Parameters
    ----------
    path: Path
        .npz のファイル
    modified: int
        更新時刻 (古い中身を返さないため)
    size: int
        ファイルの大きさ (同じ)

    Returns
    ----------
    held: dict
        配列の名前から, 広げた配列 (別のファイルを読むと忘れる)
    """
    held: dict = {}

    return held


def npz_groups(places: list[str]) -> dict[str, dict[str, str]]:
    """
    .npz の中の配列の場所を, ファイルごとの辞書にする関数

    Parameters
    ----------
    places: list[str]
        読むディレクトリからの場所

    Returns
    ----------
    groups: dict[str, dict[str, str]]
        .npz の場所から, 配列の名前から場所への辞書
    """
    groups: dict[str, dict[str, str]] = {}
    for place in places:
        file = item_place(place)
        if file != place:
            groups.setdefault(file, {})[place[len(file) + 1:]] = place

    return groups


def item_place(place: str) -> str:
    """
    .npz の中の配列の場所を, その .npz の場所にして返す関数

    Parameters
    ----------
    place: str
        読むディレクトリからの場所

    Returns
    ----------
    item: str
        .npz の場所 (中の場所でなければ渡したまま)
    """
    parts = PurePosixPath(place).parts
    index = next((index for index, part in enumerate(parts[:-1], 1)
                  if part.lower().endswith(NPZ_SUFFIX)), len(parts))
    item = "/".join(parts[:index]) if index < len(parts) else place

    return item


def is_split_packs(places: list[str]) -> bool:
    """
    train.npz と test.npz のように分けて入れた置き方かを返す関数

    Parameters
    ----------
    places: list[str]
        読むディレクトリからの場所

    Returns
    ----------
    splits: bool
        どれも学習用やテスト用の名前なら True
    """
    groups = npz_groups(places)
    splits = bool(groups) and all(
        PurePosixPath(file).stem.lower() in SPLIT_NAMES for file in groups
    )

    return splits


def packs_problem(root: Path) -> Optional[str]:
    """
    .npz を並べたフォルダを, 1 件ずつには読めない理由を返す関数

    Parameters
    ----------
    root: Path
        ディレクトリ

    Returns
    ----------
    problem: Optional[str]
        理由と直し方の文 (読めるか, .npz が 1 つ以下なら None)
    """
    files = list_files(root, (NPZ_SUFFIX,), IMAGE_LEVELS)
    if len(files) < LEAST_ITEMS:
        return None
    names = {file: placed_names(file) for file in files}
    shared = Counter(name for held in names.values() for name in held)
    if shared and 2 * max(shared.values()) >= len(files):
        return None
    shown = [
        f"{file.relative_to(root).as_posix()} は {'、'.join(held[:3])}"
        for file, held in names.items() if held
    ][:2]
    problem = (
        f"{root.name} の .npz {len(files):,} 個は中の配列の名前がそろっていない"
        f"ので、1 つを 1 件としては読めません (例: {'、'.join(shown)})。どの .npz に"
        "も、同じ種類の配列を同じ名前で入れて保存し直してください。"
    ) if shown else (
        f"{root.name} の .npz {len(files):,} 個は中の配列を読めません。NumPy の "
        "savez で、数値の配列に名前を付けて保存し直してください。"
    )

    return problem
