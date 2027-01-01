"""
写真や音声や点群の 1 件ごとに組にする, 数値の配列 (カメラの位置の 3 x 4, 動きの値,
深度, 点ごとの圧力など). 数値の配列どうしの組 (arraykinds) の相手も, 同じ形の記録で
残す

置き方は 4 つ. 件と同じ名前か同じ番号の .npy (隣か, 別のフォルダ), 1 件ずつのフォルダ
に同じ名前で置いた .npy, 全ての件をまとめた 1 つの .npy, 正解の表 metadata.csv の列に
書いた .npy の場所. どれも, 件ごとの配列の場所を表の 1 列に入れ, 書き出しでは入力データ
(materials) の種類 array として読む.
値と軸の並びは, 元のファイルのまま. transforms.json などに書いた写真ごとのカメラの
位置 (cameras) は, 数の並びそのものを列に入れる
"""
import json
import keyword
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any, Callable, NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd

from ml_eda.arrayprep import (
    dtype_reason, read_array, to_float, to_single
)
from ml_eda.cameras import (
    BOUNDS, LLFF_FILE, SCENE, SHAPES, SPLIT, TIME, attach_cameras,
    camera_findings
)
from ml_eda.data import Data
from ml_eda.loaders import check_inside, error_reason
from ml_eda.materials import MAIN_MATERIAL, NAME_FORM, RESERVED_NAMES
from ml_eda.media import (
    ARRAY_SUFFIX, CLOUD_EXTENSIONS, EXAMPLES, IMAGE_LEVELS, METADATA_KINDS,
    METADATA_TABLE, SPLIT_NAMES, list_files, metadata_key
)
from ml_eda.names import OPTION_NAMES, quoted_step
from ml_eda.npzfiles import array_header, load_array
from ml_eda.pointvalues import along_points, different_text

# 件の隣に置いた配列の列の名前 (フォルダの名前も列の名前も無いため)
BESIDE = "array"

# 全ての件をまとめた 1 つの配列かを, 形で調べる .npy の数の上限
STACKED_LIMIT = 20

# まとめた配列の 1 件の場所の書き方 (poses.npy[3])
STACKED_PLACE = re.compile(r"(.+)\[(\d+)\]")

# 組にしない, 配列をまとめたファイルの拡張子 (使っていないことを伝える)
PACKED_SUFFIX = ".npz"

# .npz の中の配列の書き方 (membrane.npz/heat. 配列の名前にも / を使える)
PACKED_PLACE = re.compile(r"(.+?\.npz)/(.+)", re.IGNORECASE)

# 点群のファイルの中の点ごとの値の場所 (shape/000.ply/pressure の形). .ply で終わる名
# 前のフォルダに置いた .npy は除く
CLOUD_PLACE = re.compile(
    rf"(.+?(?:{'|'.join(map(re.escape, CLOUD_EXTENSIONS))}))/"
    r"(?!.*\.npy(?:\[\d+\])?$)(.+)", re.IGNORECASE
)

# 点群のファイルの中に書いた値の, 記録の layout
CLOUD_LAYOUT = "cloud"

# 1 件に 1 つの値の配列を, 表の列にする numpy の型の種類 (真偽値, 整数, 小数)
VALUE_KINDS = "biuf"

# 点群のファイルの中の, まとめた列の名前を全て書く数の上限
SHOWN_COLUMNS = 4

# 値の無い件の除き方
KEEP_ROWS = (f"{quoted_step('filter_rows')}で列「{{column}}」に値のある行だけを"
             "残すと、残りを書き出せます。")


class Group(NamedTuple):
    # 表の列にする名前と, 文に書く置き場所 (フォルダ, ファイル, 表の列の名前.
    # 件の隣なら空)
    column: str
    place: str
    # 置き方 (beside, folder, numbered, inside, stacked, table. 点群のファイルの中の
    # 値は cloud, カメラの位置は camera, 画像, 音声, 配列どうしの組では folder,
    # name, inside, table, frame, array)
    layout: str
    # 件ごとの配列の場所 (無い件は None)
    places: list[Optional[str]]
    # 組になる件の無い配列の場所
    extra: list[str]


def stem_key(place: str) -> tuple[str, ...]:
    """
    場所を, 拡張子を除いた名前の組にする関数

    Parameters
    ----------
    place: str
        読むディレクトリからの場所

    Returns
    ----------
    key: tuple[str, ...]
        途中のフォルダと, 拡張子を除いたファイルの名前 (日本語は NFC に
        そろえる)
    """
    path = PurePosixPath(unicodedata.normalize("NFC", place))
    key = (*path.parent.parts, path.stem)

    return key


def known_places(items: list[str]) -> tuple[set, dict]:
    """
    件の場所を, 配列の場所と比べる形にする関数

    Parameters
    ----------
    items: list[str]
        件の場所

    Returns
    ----------
    places: tuple[set, dict]
        全ての件の場所 (stem_key) と, 何番目のフォルダを除いたかと残りの名前の
        組から件の場所の集まり (学習用やテスト用のフォルダは除かない)
    """
    known = {stem_key(place) for place in items}
    cut: dict[tuple, set] = {}
    for key in known:
        for spot, folder in enumerate(key[:-1]):
            if folder.lower() not in SPLIT_NAMES:
                rest = key[:spot] + key[spot + 1:]
                cut.setdefault((spot, rest), set()).add(key)
    places = (known, cut)

    return places


def owner_of(
    key: tuple[str, ...], known: set, cut: dict
) -> tuple[Optional[str], Optional[tuple[str, ...]]]:
    """
    配列の場所から, 組になる件を 1 つに決める関数

    件の隣にあるか, 途中のフォルダの 1 つだけが違えば組とする (images/0001.png
    と poses/0001.npy, train/images/0001.png と train/poses/0001.npy,
    0001.png と poses/0001.npy)

    Parameters
    ----------
    key: tuple[str, ...]
        配列の場所 (stem_key)
    known: set
        全ての件の場所 (known_places)
    cut: dict
        フォルダを 1 つ除いた名前からの, 件の場所の集まり (known_places)

    Returns
    ----------
    found: tuple[Optional[str], Optional[tuple[str, ...]]]
        配列のフォルダの名前 (件の隣なら空の文字) と, 件の場所. 組になる件が
        無いか, 1 つに決まらなければ None の組
    """
    if key in known:
        found = ("", key)
        return found
    for spot, folder in enumerate(key[:-1]):
        # 学習用やテスト用のフォルダの違いは, 別の件
        if folder.lower() in SPLIT_NAMES:
            continue
        rest = key[:spot] + key[spot + 1:]
        owners = {rest} if rest in known else cut.get((spot, rest), set())
        if len(owners) == 1:
            found = (folder, next(iter(owners)))
            return found

    return None, None


def match_files(
    items: list[str], arrays: list[str]
) -> tuple[list[Group], list[str]]:
    """
    同じ名前の .npy を, 件と組にする関数

    Parameters
    ----------
    items: list[str]
        件の場所
    arrays: list[str]
        .npy の場所

    Returns
    ----------
    matched: tuple[list[Group], list[str]]
        フォルダごとの組と, 組にならなかった .npy の場所. 件の数か .npy の数の
        半分に届かないフォルダは, 名前がたまたま同じだけとみて組にしない
    """
    keys = [stem_key(place) for place in items]
    known, cut = known_places(items)

    # 配列のフォルダごとの, 件から配列の場所
    held: dict[str, dict] = {}
    alone: dict[str, list[str]] = {}
    left = []
    for place in arrays:
        key = stem_key(place)
        folder, owner = owner_of(key, known, cut)
        if folder is None:
            left.append(place)
        elif owner in held.setdefault(folder, {}):
            alone.setdefault(folder, []).append(place)
        else:
            held[folder][owner] = place

    # 同じフォルダにあるのに, 組になる件の無い配列
    groups = []
    for folder, owners in held.items():
        inside = [place for place in left
                  if folder in PurePosixPath(place).parts[:-1]]
        extra = [*alone.get(folder, []), *inside]
        count = len(owners)
        if 2 * count < min(len(known), count + len(extra)):
            left += [*owners.values(), *alone.get(folder, [])]
            continue
        left = [place for place in left if place not in set(inside)]
        groups.append(Group(
            folder or BESIDE, folder, "folder" if folder else "beside",
            [owners.get(key) for key in keys], extra
        ))
    matched = (groups, sorted(left))

    return matched


def digit_names(places: list[str]) -> dict[tuple, list]:
    """
    場所を, 番号を除いた名前ごとにまとめる関数

    Parameters
    ----------
    places: list[str]
        ファイルの場所

    Returns
    ----------
    held: dict[tuple, list]
        フォルダと番号を除いた名前の組から, 番号の並びと場所の組の並び
    """
    held: dict[tuple, list] = {}
    for place in places:
        *folder, stem = stem_key(place)
        parts = re.split(r"([0-9]+)", stem)
        held.setdefault((tuple(folder), tuple(parts[::2])), []).append(
            (parts[1::2], place)
        )

    return held


def has_lone(places: list[str]) -> bool:
    """
    番号の数が同じほかの名前から件の番号が分かる, 1 つしか無い名前があるかを返す
    関数

    Parameters
    ----------
    places: list[str]
        ファイルの場所

    Returns
    ----------
    found: bool
        あれば True (無ければ, numbered の結果は lone で変わらない)
    """
    held = digit_names(places).values()
    known = {len(entries[0][0]) for entries in held if len(entries) > 1}
    found = any(len(entries) == 1 and entries[0][0]
                and len(entries[0][0]) in known for entries in held)

    return found


def numbered(
    places: list[str], lone: bool = False
) -> dict[tuple, dict[tuple, list[str]]]:
    """
    場所を, 番号だけが違う名前の並びに分ける関数

    Parameters
    ----------
    places: list[str]
        ファイルの場所
    lone: bool = False
        1 つしか無い名前も, 番号の数が同じほかの名前と同じ所を件の番号とみて入れ
        るか

    Returns
    ----------
    series: dict[tuple, dict[tuple, list[str]]]
        フォルダと番号を除いた名前の組から, 番号ごとの場所. 全てのファイルで
        同じ番号 (場面の番号など) は比べない. 1 つしか無い名前は, どの番号が件の
        番号か分からないので, lone でなければ入れない
    """
    held = digit_names(places)
    series: dict[tuple, dict[tuple, list[str]]] = {}
    # 名前にある番号の数ごとの, 件の番号の所
    known: dict[int, set] = {}
    singles = []
    for key, entries in held.items():
        if len(entries) < 2:
            singles.append((key, *entries[0]))
            continue
        spots = [spot for spot in range(len(entries[0][0]))
                 if len({digits[spot] for digits, _ in entries}) > 1]
        known.setdefault(len(entries[0][0]), set()).add(tuple(spots))
        for digits, place in entries:
            number = tuple(int(digits[spot]) for spot in spots)
            series.setdefault(key, {}).setdefault(number, []).append(place)
    for key, digits, place in singles if lone else []:
        found = known.get(len(digits), set())
        if len(found) == 1 and digits:
            number = tuple(int(digits[spot]) for spot in next(iter(found)))
            series[key] = {number: [place]}

    return series


def folder_between(
    folder: tuple[str, ...], above: tuple[str, ...]
) -> Optional[str]:
    """
    配列のフォルダが, 件のフォルダと 1 か所だけ違うときの名前を返す関数

    Parameters
    ----------
    folder: tuple[str, ...]
        配列のフォルダ
    above: tuple[str, ...]
        件のフォルダ

    Returns
    ----------
    name: Optional[str]
        違うフォルダの名前 (同じフォルダなら空の文字. 2 か所より多く違うか,
        学習用やテスト用のフォルダが違えば None)
    """
    if folder == above:
        return ""
    for spot, name in enumerate(folder):
        rest = folder[:spot] + folder[spot + 1:]
        swapped = len(above) == len(folder) and (
            above[:spot] + above[spot + 1:] == rest
            and above[spot].lower() not in SPLIT_NAMES
        )
        if name.lower() not in SPLIT_NAMES and (above == rest or swapped):
            return name

    return None


def match_numbers(
    items: list[str], arrays: list[str]
) -> tuple[list[Group], list[str]]:
    """
    名前の番号が同じ .npy を, 件と組にする関数

    img_000.png と depth_000.npy のように, 番号のほかの部分が違う置き方.
    フォルダの全ての番号が両側にあり, 1 つずつに決まるときだけ組にする

    Parameters
    ----------
    items: list[str]
        件の場所
    arrays: list[str]
        件と同じ名前で組にならなかった .npy の場所

    Returns
    ----------
    matched: tuple[list[Group], list[str]]
        フォルダか名前ごとの組と, 組にならなかった .npy の場所
    """
    shots: dict[frozenset, list] = {}
    for (above, _), numbers in numbered(items).items():
        shots.setdefault(frozenset(numbers), []).append((above, numbers))
    series = numbered(arrays)
    kinds = Counter(folder for folder, _ in series)
    held: dict[tuple[str, str], dict] = {}
    for (folder, words), numbers in series.items():
        owners = [
            (name, found)
            for above, found in shots.get(frozenset(numbers), [])
            if (name := folder_between(folder, above)) is not None
        ]
        every = [*numbers.values(), *(owners[0][1].values() if owners else [])]
        if len(owners) != 1 or any(len(places) > 1 for places in every):
            continue

        # 1 つのフォルダに 2 種類の配列があれば, 番号のほかの部分を名前に
        inside, found = owners[0]
        head = "_".join(filter(None, (word.strip("_-. ") for word in words)))
        name = (inside, inside) if inside and (
            kinds[folder] == 1 or not head
        ) else (head or BESIDE, "")
        pairs = {found[number][0]: numbers[number][0] for number in numbers}
        known = held.setdefault(name, {})
        if not any(item in known for item in pairs):
            known.update(pairs)
    used = {place for pairs in held.values() for place in pairs.values()}
    groups = [
        Group(name, place, "numbered", [pairs.get(item) for item in items], [])
        for (name, place), pairs in held.items()
    ]
    matched = (groups, [place for place in arrays if place not in used])

    return matched


def plain_name(stem: str) -> str:
    """
    名前から, 番号と, その前後の区切りを除く関数

    Parameters
    ----------
    stem: str
        拡張子の無いファイルの名前

    Returns
    ----------
    name: str
        番号のほかの部分 (番号だけの名前なら空)
    """
    words = re.split(r"[0-9]+", stem)
    name = "_".join(filter(None, (word.strip("_-. ") for word in words)))

    return name


def own_numbered(root: Path, item: str, arrays: list[str]) -> set[str]:
    """
    件が 1 つだけのときに, 名前の番号を件の番号とみなす .npy を選ぶ関数

    room05/pressure_05.npy の 05 は, ほかのフォルダと比べられなくても, フォルダの名前と
    同じなので, 名前の一部ではない. 番号を残すと, 学習のときの名前 (pressure) と合わない

    Parameters
    ----------
    root: Path
        読むディレクトリ (件をその直下に置いていれば, 名前の番号も比べる)
    item: str
        件の場所
    arrays: list[str]
        件と同じフォルダの .npy の場所

    Returns
    ----------
    places: set[str]
        フォルダか件の名前と同じ番号が入った場所. 番号を除くと同じ名前になるものが 2 つ
        以上あれば (layer1.npy と layer2.npy など), 名前の一部とみて選ばない
    """
    key = stem_key(item)
    parts = key if len(key) > 1 else (root.absolute().name, *key)
    numbers = {int(digits) for part in parts
               for digits in re.findall(r"[0-9]+", part)}
    stems = {place: stem_key(place)[-1] for place in arrays}
    counts = Counter(plain_name(stem) for stem in stems.values())
    places = {
        place for place, stem in stems.items()
        if counts[plain_name(stem)] == 1
        and numbers & {int(digits) for digits in re.findall(r"[0-9]+", stem)}
    }

    return places


def match_folders(
    root: Path, items: list[str], arrays: list[str], base: Optional[Path]
) -> tuple[list[Group], list[str]]:
    """
    1 件ずつのフォルダに同じ名前で置いた .npy を, 件と組にする関数

    room00/scan.ply と room00/pressure.npy, room01/scan.ply と
    room01/pressure.npy のように, 名前が違っても, 同じフォルダに件が 1 つだけなら, 組
    が決まる. 名前の番号だけがフォルダごとに違うもの (room01/pressure_01.npy) も, 同じ
    名前とみなす

    Parameters
    ----------
    root: Path
        読むディレクトリ
    items: list[str]
        件の場所
    arrays: list[str]
        件と同じ名前や番号で組にならなかった .npy の場所
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    matched: tuple[list[Group], list[str]]
        名前ごとの組と, 組にならなかった .npy の場所. 件が 2 つ以上あるフォルダがあれ
        ば組にしない. 半分に届かない件にしか無い名前も, 組にしない
    """
    owners = {stem_key(place)[:-1]: index
              for index, place in enumerate(items)}
    if len(owners) < len(items):
        return [], arrays

    # 件が 1 つだけのときは, 番号をほかのフォルダと比べられない. 直下に置いた (1,) の値
    # は, 件ごとに 1 つの値をまとめたものと見分けられないので使わない
    beside = [place for place in arrays if stem_key(place)[:-1] in owners]
    alone = len(items) == 1
    own = own_numbered(root, items[0], beside) if alone else set()
    unclear = {
        place for place in beside if alone and "/" not in place
        and array_form(root, place, base)[0] == (1,)
    }

    # 同じ名前を先に, 残りは番号を除いた名前で
    groups: list[Group] = []
    left = [place for place in arrays if place not in unclear]
    for whole in (True, False):
        held: dict[str, list[str]] = {}
        for place in left:
            stem = stem_key(place)[-1]
            name = stem if whole and place not in own else plain_name(stem)
            held.setdefault(name, []).append(place)
        for name, places in held.items():
            folders = {place: stem_key(place)[:-1] for place in places}
            found = {owners[folder]: place
                     for place, folder in folders.items() if folder in owners}
            used = set(found.values())
            extra = [place for place in places if place not in used]
            if not found or 2 * len(found) < len(items) or (
                len(found) < min(2, len(items))
            ) or any(folders[place] in owners for place in extra):
                continue
            groups.append(Group(
                name or BESIDE, name, "inside",
                [found.get(index) for index in range(len(items))], extra
            ))
            left = [place for place in left if place not in folders]
    matched = (groups, [
        place for place in arrays if place in unclear or place in left
    ])

    return matched


def single_items(items: list[str], arrays: list[str]) -> set[str]:
    """
    全ての件をまとめた配列ではなく, 1 件に 1 つの配列とみなす .npy を選ぶ関数

    1 件の配列の先頭の大きさ (深度の縦の画素数など) が件数と同じだと, まとめた
    配列と取り違えて, 誤った組を作るため

    Parameters
    ----------
    items: list[str]
        件の場所
    arrays: list[str]
        組にならなかった .npy の場所

    Returns
    ----------
    singles: set[str]
        件と名前が同じもの, 同じフォルダに番号だけが違う名前の .npy があるもの,
        件 (か, 最も多いフォルダの件) と同じ数の .npy が 1 つのフォルダに並ぶもの
    """
    names = {stem_key(place)[-1] for place in items}
    singles = {place for place in arrays if stem_key(place)[-1] in names}
    for numbers in numbered(arrays).values():
        singles |= {place for places in numbers.values() for place in places}
    counts = Counter(stem_key(place)[:-1] for place in items)
    sizes = {len(items), max(counts.values())}
    folders = Counter(stem_key(place)[:-1] for place in arrays)
    singles |= {
        place for place in arrays
        if (count := folders[stem_key(place)[:-1]]) > 2 and count in sizes
    }

    return singles


def undecided(items: list[str], arrays: list[str]) -> set[str]:
    """
    同じ名前の件はあるのに, どの件の分か決まらない配列を選ぶ関数

    Parameters
    ----------
    items: list[str]
        件の場所
    arrays: list[str]
        組にならなかった .npy の場所

    Returns
    ----------
    places: set[str]
        配列の場所
    """
    names = {stem_key(place)[-1] for place in items}
    known, cut = known_places(items)
    keys = {place: stem_key(place) for place in arrays}
    places = {place for place, key in keys.items() if key[-1] in names
              and owner_of(key, known, cut)[1] is None}

    return places


def better_place(items: list[str], place: str) -> tuple[list[str], str]:
    """
    どの件の分か決まらない配列の, 組になる置き場所を返す関数

    Parameters
    ----------
    items: list[str]
        件の場所
    place: str
        配列の場所 (undecided)

    Returns
    ----------
    better: tuple[list[str], str]
        名前の同じ件と, その先頭の件の配列を置く場所 (組になる場所が分から
        なければ空の文字)
    """
    key = stem_key(place)
    owners = [item for item in items if stem_key(item)[-1] == key[-1]]
    inside = [part for part in key[:-1] if part.lower() not in SPLIT_NAMES]
    name = inside[-1] if inside else "arrays"

    # 件のフォルダの最後か最初を配列のフォルダに替えるか, 上に足す. 名前の同じ
    # 全ての件で, 組が 1 つに決まる置き方だけを使う
    keys = [stem_key(owner) for owner in owners]
    ways = (
        [(*item[:-2], name, item[-1]) for item in keys],
        [(name, *item[1:]) if len(item) > 1 else (name, *item)
         for item in keys],
        [(name, *item) for item in keys],
    )
    known, cut = known_places(items)
    spot = next((
        "/".join(way[0]) + ARRAY_SUFFIX for way in ways
        if all(owner_of(there, known, cut)[1] == item
               for there, item in zip(way, keys))
    ), "")
    better = (owners, spot)

    return better


def match_stacked(
    root: Path, items: list[str], arrays: list[str], base: Optional[Path],
    noun: str
) -> tuple[list[Group], dict[str, np.ndarray], dict[str, list[str]]]:
    """
    全ての件をまとめた 1 つの .npy を, 件の順に組にする関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    items: list[str]
        件の場所 (ファイルの名前の順)
    arrays: list[str]
        .npy の場所
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)
    noun: str
        件の呼び方 (画像か音声)

    Returns
    ----------
    matched: tuple[list[Group], dict[str, np.ndarray], dict[str, list[str]]]
        先頭の数が件の数と同じ配列の組, 1 件に 1 つの値の配列 (名前から値),
        組にならなかった .npy (理由から, 場所か形の説明. 理由は folder (どの件の
        分か決まらない), name (名前が合わない), unreadable (読めない), size (件の
        数と合わない))
    """
    groups, values = [], {}
    left: dict[str, list[str]] = {}
    singles = single_items(items, arrays)
    unsure = undecided(items, arrays)
    for place in arrays:
        if place in singles:
            reason = "folder" if place in unsure else "name"
            left.setdefault(reason, []).append(place)
    whole = [place for place in arrays if place not in singles]
    for place in whole[:STACKED_LIMIT]:
        shape, dtype, reason = array_form(root, place, base)
        if reason is not None:
            left.setdefault("unreadable", []).append(place)
            continue
        name = PurePosixPath(place).stem
        problem = size_problem(shape, len(items), noun)
        if problem:
            left.setdefault("size", []).append(f"{place} は{problem}")
        elif len(shape) == 1 and dtype.kind in VALUE_KINDS:
            values[name] = np.load(root / place, allow_pickle=False)
        else:
            groups.append(Group(
                name, place, "stacked",
                [f"{place}[{index}]" for index in range(len(items))], []
            ))
    if whole[STACKED_LIMIT:]:
        left.setdefault("name", []).extend(whole[STACKED_LIMIT:])
    matched = (groups, values, left)

    return matched


def size_problem(shape: tuple, count: int, noun: str) -> str:
    """
    全ての件をまとめた配列とみなせない理由を返す関数

    Parameters
    ----------
    shape: tuple
        配列の形
    count: int
        件の数
    noun: str
        件の呼び方 (画像か音声)

    Returns
    ----------
    problem: str
        理由 (みなせれば空の文字)
    """
    shown = " x ".join(map(str, shape))
    problem = ""
    if not shape:
        problem = " 1 つの数だけで、件ごとの値がありません"
    elif shape[0] != count:
        problem = (f"形 {shown} で、先頭の数 {shape[0]} が{noun}の件数 {count} と"
                   "違います")
    elif count < 2:
        problem = (f"形 {shown} で、{noun}が 1 件だけなので、まとめた配列か"
                   "分かりません")
    elif shape == (count, count):
        # カメラの内部パラメータの 3 x 3, 件どうしの距離の表など
        problem = (f"形 {shown} で、{noun} {count} 件分を並べた配列か、1 つの行列か"
                   "分かりません")

    return problem


def match_columns(
    root: Path, frame: pd.DataFrame, columns: list[str]
) -> list[Group]:
    """
    正解の表の列のうち, .npy の場所を書いたものを組にする関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    frame: pd.DataFrame
        1 行が 1 件の表
    columns: list[str]
        正解の表から足した列

    Returns
    ----------
    groups: list[Group]
        値のある行が全て .npy の場所の列の組
    """
    groups = []
    for name in columns:
        given = frame[name].dropna().astype(str)
        if given.empty or not given.str.lower().str.endswith(
            ARRAY_SUFFIX
        ).all():
            continue
        places = [metadata_key(value) or None for value in frame[name]]
        groups.append(Group(name, name, "table", places, []))

    return groups


def array_form(
    root: Path, place: str, base: Optional[Path]
) -> tuple[tuple, Any, Optional[str]]:
    """
    .npy の形と型を, 中身を読まずに調べる関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    place: str
        読むディレクトリからの場所
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    form: tuple[tuple, Any, Optional[str]]
        形, 型, 使えない理由 (使えれば None)
    """
    try:
        shape, dtype = array_header(check_inside(base, root / place, place))
    except (ValueError, OSError, EOFError) as error:
        return (), None, error_reason(error).removesuffix("。")
    reason = dtype_reason(dtype)
    form = (shape, dtype,
            None if reason is None else reason.strip().removesuffix("。"))

    return form


def material_name(
    column: str, used: set[str], base: str = BESIDE
) -> str:
    """
    列の名前から, 学習のコードで使う入力データの名前を決める関数

    Parameters
    ----------
    column: str
        列の名前
    used: set[str]
        使った名前 (小文字. 決めた名前を足す)
    base: str = BESIDE
        列の名前が使えないときの名前

    Returns
    ----------
    name: str
        英字で始まる英数字と _ の名前 (英数字の無い列の名前では base. 使えない
        名前には _ と base を付ける)
    """
    text = unicodedata.normalize("NFKC", column)
    name = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_") or base
    if not NAME_FORM.fullmatch(name):
        name = f"{base}_{name}"
    if name.lower() in (*RESERVED_NAMES, MAIN_MATERIAL) or (
        keyword.iskeyword(name)
    ):
        name = f"{name}_{base}"
    first, number = name, 2
    while name.lower() in used:
        name, number = f"{first}_{number}", number + 1
    used.add(name.lower())

    return name


def free_column(name: str, taken: set[str]) -> str:
    """
    表の列と重ならない, 配列の列の名前を決める関数

    Parameters
    ----------
    name: str
        付けたい名前
    taken: set[str]
        使われている列の名前 (決めた名前を足す)

    Returns
    ----------
    column: str
        列の名前 (重なれば _array を付ける)
    """
    column = name
    while column in taken:
        column += f"_{BESIDE}"
    taken.add(column)

    return column


def is_unsorted(items: list[str]) -> bool:
    """
    件の名前の順と, 名前の中の数の順が違うかを返す関数

    Parameters
    ----------
    items: list[str]
        件の場所 (ファイルの名前の順)

    Returns
    ----------
    unsorted: bool
        1, 10, 2 のように並んでいるなら True
    """
    keys = [
        [(int(part), "") if part.isdecimal() else (-1, part)
         for part in re.split(r"([0-9]+)", place)] for place in items
    ]
    unsorted = sorted(keys) != keys

    return unsorted


def form_text(shape: Sequence[int], valued: bool) -> str:
    """
    1 件の配列の形を, 文に書く形にする関数

    Parameters
    ----------
    shape: Sequence[int]
        1 件の形
    valued: bool
        点ごとの値か (点の数は件ごとに違うので, 1 点の値の数だけを書く)

    Returns
    ----------
    text: str
        形の文
    """
    text = f"1 点に {shape[1]} 個の値" if valued else (
        " x ".join(map(str, shape))
    )

    return text


def describe_group(
    root: Path, items: list[str], group: Group, name: str,
    base: Optional[Path], form: Callable[..., tuple] = array_form,
    counts: Optional[list[Optional[int]]] = None
) -> tuple[list[Optional[str]], dict]:
    """
    組にした配列の形を調べ, 使えない配列を除いた場所と, 記録を返す関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    items: list[str]
        件の場所
    group: Group
        組にした配列
    name: str
        入力データの名前
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)
    form: Callable[..., tuple] = array_form
        1 件の形, 型, 使えない理由を返す関数 (画像と音声の組では, その種類の
        もの)
    counts: Optional[list[Optional[int]]] = None
        点群の件ごとの点の数 (点群でなければ None). 先頭の数が点の数と同じ配列は,
        点ごとの値として読む

    Returns
    ----------
    described: tuple[list[Optional[str]], dict]
        件ごとの配列の場所 (無いか読めない件は None) と, 記録. name (入力データの
        名前), column (表の列), layout, place (置き場所), shape (最も多い 1 件の
        形), dtype (書き出す型), count (組にした件), missing, extra, unreadable,
        odd (配列の無い件, 件の無い配列, 読めない配列, 形か型の違う配列の数) と,
        それぞれの例 (<名前>_examples), unsorted (名前の数字の順と, 組にした順が
        違うか), 読めない配列があれば reason (先頭の理由), まとめた配列なら first
        (先頭の件), 番号で組にしたなら pair (件と配列の例), 点ごとの値なら along
        (points) と, 1 点の値が行列なら value_shape (並べる前の, 1 点の値の形), 点ご
        との値にするには数が違うなら uneven (その例の文)
    """
    # まとめた配列は 1 つのファイルだけ. 形の先頭は件の数
    stacked = group.layout == "stacked"
    places = list(group.places)
    forms, broken = {}, []
    for index, place in enumerate(places):
        if place is None:
            continue
        shape, dtype, reason = (
            forms[0] if stacked and forms else form(
                root, group.place if stacked else place, base
            )
        )
        if reason is not None:
            broken.append((place, reason))
            places[index] = None
            continue
        forms[index] = (shape, dtype, reason)
    kinds = {
        index: (shape[1:] if stacked else shape or (1,),
                "complex64" if dtype.kind == "c" else "float32")
        for index, (shape, dtype, _) in forms.items()
    }

    # 点ごとの値は, 点の数が件ごとに違ってよい. 1 点に 1 つの値も, 行列の値も, 値の軸が
    # 1 つの形にする
    along = None if counts is None or not kinds else along_points(
        {index: shape for index, (shape, _) in kinds.items()}, counts
    )
    texts = [] if along is None else [
        different_text(places[index], kinds[index][0], items[index],
                       counts[index]) for index in along.different
    ]
    valued, sides = along is not None and along.values, None
    if valued:
        for index, text in zip(along.different, texts):
            broken.append((places[index], text))
            places[index] = None
            del kinds[index]
        sides = Counter(shape[1:] for shape, _ in kinds.values()).most_common(
            1
        )[0][0]
        kinds = {index: ((shape[0], math.prod(shape[1:])), dtype)
                 for index, (shape, dtype) in kinds.items()}
    tails = {index: (shape[1:] if valued else shape, dtype)
             for index, (shape, dtype) in kinds.items()}
    most = Counter(tails.values()).most_common(1)[0][0] if kinds else None
    odd = [
        f"{places[index]} は {form_text(shape, valued)}"
        + ("" if dtype == most[1] else f" の {dtype}")
        for index, (shape, dtype) in kinds.items() if tails[index] != most
    ]
    common = Counter(
        kinds[index] for index, tail in tails.items() if tail == most
    ).most_common(1)[0][0] if kinds else ((), "float32")
    lost = [item for item, place in zip(items, group.places) if place is None]
    record = {
        "name": name, "column": group.column, "layout": group.layout,
        "place": group.place, "shape": list(common[0]), "dtype": common[1],
        "count": len(kinds),
        "unsorted": stacked and is_unsorted(items),
    }
    for key, found in (("missing", lost), ("extra", group.extra),
                       ("unreadable", [place for place, _ in broken]),
                       ("odd", odd)):
        record[key] = len(found)
        record[f"{key}_examples"] = found[:EXAMPLES]
    if broken:
        record["reason"] = broken[0][1]
    if valued:
        record["along"] = "points"
        if len(sides) > 1:
            record["value_shape"] = list(sides)
    elif along is not None and along.near:
        record["uneven"] = texts[0]
    if stacked:
        record["first"] = items[0]
    elif group.layout == "numbered":
        record["pair"] = next(
            [item, place] for item, place in zip(items, group.places) if place
        )
    described = (places, record)

    return described


def camera_record(
    cameras: dict, name: str, column: str, values: list[Optional[str]]
) -> dict:
    """
    写真ごとのカメラの値を, ほかの配列と同じ形の記録にする関数

    Parameters
    ----------
    cameras: dict
        attach_cameras の記録
    name: str
        入力データの名前
    column: str
        表の列の名前
    values: list[Optional[str]]
        行ごとの値 (無い件は None)

    Returns
    ----------
    record: dict
        describe_group と同じキーの記録. missing は, 位置のある写真のうち, この
        値だけが無い件の数 (位置の列では, 位置の無い件の数)
    """
    count = sum(value is not None for value in values)
    first = name == cameras["columns"][0]
    record = {
        "name": name, "column": column, "layout": "camera",
        "place": cameras["files"][0], "shape": SHAPES[name],
        "dtype": "float32", "count": count, "unsorted": False,
        "missing": (len(values) if first else cameras["count"]) - count,
        "missing_examples": cameras["missing_examples"] if first else [],
    }
    for key in ("extra", "unreadable", "odd"):
        record[key] = 0
        record[f"{key}_examples"] = []

    return record


def attach_arrays(
    frame: pd.DataFrame, root: Path, kind: str, items: list[str],
    columns: list[str], base: Optional[Path],
    counts: Optional[list[Optional[int]]] = None
) -> tuple[pd.DataFrame, dict]:
    """
    件と組になる数値の配列の場所を, 表の列に足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        1 行が 1 件の表 (列 path を持つ)
    root: Path
        読むディレクトリ
    kind: str
        データの種類 (image か audio か pointcloud)
    items: list[str]
        ラベルの表で除いたものも含む, 全ての件の場所 (ファイルの名前の順)
    columns: list[str]
        正解の表から足した列
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)
    counts: Optional[list[Optional[int]]] = None
        点群の, items の順の点の数 (点群では, 表の行も items と同じ順)

    Returns
    ----------
    attached: tuple[pd.DataFrame, dict]
        列を足した表と, source に足す記録. paired_arrays (describe_group の
        記録の並び), array_values (まとめた配列から足した, 1 件に 1 つの値の
        列 columns と, 先頭の件 first, unsorted), unpaired_arrays (組になら
        なかった配列の, 理由 reason ごとの数 count と例 examples), cameras
        (attach_cameras の記録), depth_files (深度の画像の場所から, 場所を書い
        たキーと, メートルにするために掛ける数. attach_files が使って除く),
        modified (配列の最も新しい更新時刻). 配列が無ければ空
    """
    # 写真ごとのカメラの位置. その配列は, ほかの配列と同じには扱わない
    cameras = attach_cameras(frame, root, items, base) if (
        kind == "image"
    ) else None
    shots = [*cameras.files, root / LLFF_FILE] if cameras else []

    # 正解の表が指す配列は, 名前では組にしない
    named = match_columns(root, frame, columns)
    pointed = {place for group in named for place in group.places if place}
    files = [file for file in list_files(
        root, (ARRAY_SUFFIX, PACKED_SUFFIX), IMAGE_LEVELS
    ) if file not in shots]
    if not (named or files or cameras):
        return frame, {}
    found = [file.relative_to(root).as_posix() for file in files]
    groups, left = match_files(items, [
        place for place in found if metadata_key(place) not in pointed
        and place.lower().endswith(ARRAY_SUFFIX)
    ])
    same, left = match_numbers(items, left)
    rooms, left = match_folders(root, items, left, base)
    stacked, values, unused = match_stacked(
        root, items, left, base, METADATA_KINDS[kind]["noun"]
    )

    # 表の列にする. 名前は, 読み込みが作る列と正解の表の列に重ねない
    taken = {*frame.columns, *METADATA_KINDS[kind]["made"], "label"}
    used: set[str] = set()
    paths = frame["path"].tolist()
    spots = {place: index for index, place in enumerate(items)}
    rows = [spots[place] for place in paths]
    records = []
    frame = frame.copy()
    for name, written in (cameras.columns if cameras else {}).items():
        column = free_column(name, taken)
        records.append(camera_record(
            cameras.record, material_name(name, used), column, written
        ))
        frame[column] = pd.Series(written, dtype=object)
    if cameras is not None and cameras.splits:
        column = free_column(SPLIT, taken)
        cameras.record["split_column"] = column
        frame[column] = pd.Series(cameras.splits, dtype=object)
    if cameras is not None and cameras.scenes:
        column = free_column(SCENE, taken)
        cameras.record["scenes"]["column"] = column
        frame[column] = pd.Series(cameras.scenes, dtype=object)
    for group in [*named, *groups, *same, *rooms, *stacked]:
        if group.layout == "table":
            places, record = describe_group(
                root, paths, group, material_name(group.column, used), base,
                counts=counts
            )
            frame[group.column] = pd.Series(places, dtype=object)
            records.append(record)
            continue
        group = group._replace(column=free_column(group.column, taken))
        places, record = describe_group(
            root, items, group, material_name(group.column, used), base,
            counts=counts
        )
        frame[group.column] = pd.Series(
            [places[row] for row in rows], dtype=object
        )
        if group.layout == "inside":
            record["pair"] = next(
                [item, place] for item, place in zip(items, group.places)
                if place
            )
        records.append(record)
    added = {free_column(name, taken): value[rows]
             for name, value in values.items()}
    frame = frame.assign(**added)
    unused["packed"] = [place for place in found
                        if place.lower().endswith(PACKED_SUFFIX)]
    source: dict = {"modified": max(
        (file.stat().st_mtime for file in [*files, *shots] if file.exists()),
        default=0.0
    )}
    if cameras is not None:
        source["cameras"] = cameras.record
        source["depth_files"] = cameras.depths
    if records:
        source["paired_arrays"] = records
    if added:
        source["array_values"] = {
            "columns": list(added), "first": items[0],
            "unsorted": is_unsorted(items),
        }
    rest = [
        {"reason": reason, "count": len(places), "item": items[0],
         "examples": places[:EXAMPLES]}
        for reason, places in unused.items() if places
    ]
    for entry in rest:
        if entry["reason"] == "folder":
            owners, spot = better_place(items, entry["examples"][0])
            folders = {str(PurePosixPath(owner).parent) for owner in owners}
            entry.update({"item": owners[0], "better": spot,
                          "folders": sorted(folders)[:EXAMPLES]})
        elif entry["reason"] == "unreadable":
            entry["why"] = array_form(root, entry["examples"][0], base)[2]
    if rest:
        source["unpaired_arrays"] = rest

    return frame, source


def shown_place(value: str) -> str:
    """
    件の配列の場所を, 画面の文に書く形にする関数

    Parameters
    ----------
    value: str
        列の値

    Returns
    ----------
    shown: str
        まとめた配列なら「poses.npy の 4 番目」の形 (1 から数える). 点群のファイ
        ルの中の値なら「000.ply の中の pressure」の形. 数の並びそのものなら, その
        ことだけ. ほかはそのまま
    """
    if is_written(value):
        return "表に書いた数の並び"
    inside = CLOUD_PLACE.fullmatch(value)
    if inside is not None:
        return f"{inside[1]} の中の {inside[2]}"
    packed = STACKED_PLACE.fullmatch(value)
    shown = value if packed is None else (
        f"{packed[1]} の {int(packed[2]) + 1} 番目"
    )

    return shown


def read_paired(root: Path, value: str) -> np.ndarray:
    """
    件の配列の 1 つを, 元の形のまま読む関数

    Parameters
    ----------
    root: Path
        場所の起点 (外を指す場所は読まない)
    value: str
        起点からの場所. まとめた配列は poses.npy[3], .npz の中の配列は
        membrane.npz/heat[3] か run_000.npz/heat の形, 点群のファイルの中の点ご
        との値は shape/000.ply/pressure の形. 数の並びそのもの ([[1, 0], [0, 1]]
        の形) でもよい

    Returns
    ----------
    array: np.ndarray
        1 件の配列 (型は to_float と同じ. 1 つの数だけのファイルは長さ 1)

    Raises
    ----------
    ValueError
        数値の配列でない場合, まとめた配列にその件が無い場合と, NaN か, 無限大か,
        float32 で表せない値がある場合
    """
    packed = STACKED_PLACE.fullmatch(value)
    place = value if packed is None else packed[1]
    inside = CLOUD_PLACE.fullmatch(value)
    if is_written(value):
        array = written_array(value)
    elif inside is not None:
        # 点群のファイルの中の部品は, この部品を使う側なので使うときに読む
        from ml_eda.cloudfields import read_cloud_values

        array = to_float(read_cloud_values(
            check_inside(root, root / inside[1], inside[1]), inside[2]
        ))
    elif packed is None:
        array = read_array(check_inside(root, root / place, place))
    else:
        # 1 件だけを読む (まとめた配列は大きいことがある)
        held = load_array(check_inside(root, root / place, place), "r")
        index = int(packed[2])
        reason = dtype_reason(held.dtype)
        if reason is not None:
            raise ValueError(f"{place} は{reason}")
        if not held.ndim or index >= len(held):
            raise ValueError(f"{place} に {index + 1} 番目の件がありません。")
        array = np.atleast_1d(np.array(to_float(held[index])))
    if not np.isfinite(to_single(array)).all():
        raise ValueError(
            "値の無い位置 (NaN) か、無限大か、大きすぎて float32 で表せない値が"
            "あります。"
        )

    return array


def is_written(value: Any) -> bool:
    """
    ファイルの場所でなく, 数の並びそのものを書いた値かを返す関数

    Parameters
    ----------
    value: Any
        列の値

    Returns
    ----------
    written: bool
        [ で始まり ] で終わる文字なら True (まとめた配列の場所は除く)
    """
    text = value.strip() if isinstance(value, str) else ""
    written = text.startswith("[") and text.endswith("]") and (
        STACKED_PLACE.fullmatch(text) is None
    )

    return written


def written_array(value: str) -> np.ndarray:
    """
    文字に書いた数の並びを, 配列にする関数

    Parameters
    ----------
    value: str
        JSON の並び

    Returns
    ----------
    array: np.ndarray
        float64 の配列

    Raises
    ----------
    ValueError
        数の並びとして読めない場合と, 行の長さがそろわない場合
    """
    try:
        array = np.array(json.loads(value), dtype=np.float64)
    except (ValueError, TypeError) as error:
        raise ValueError(
            "数の並びとして読めません。[[1, 0], [0, 1]] のように、行の長さを"
            "そろえて書いてください。"
        ) from error

    return array


def paired_recipe(source: dict) -> Optional[dict]:
    """
    組にした配列, 画像, 音声を書き出すレシピの下書きを返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)

    Returns
    ----------
    recipe: Optional[dict]
        materials (組にした配列と, 画像か音声の全て. 使う人が選ぶまで足さない配列
        (is_optional) は除く). 相手の無い件があれば, その行を除く steps. カメラの
        位置に分け方が書いてあれば, そのとおりに分ける split. 組にしたものが無け
        れば None
    """
    # 画像と音声の組の部品は, この部品を使う側なので使うときに読む
    from ml_eda.filepairs import files_recipe

    records = [item for item in source.get("paired_arrays") or []
               if not is_optional(item)]
    materials = array_materials(records) + files_recipe(source)
    if not materials:
        return None
    recipe: dict = {"materials": materials}
    chosen = {item["column"] for item in materials}
    steps = missing_steps([
        item for item in [*records, *(source.get("paired_files") or [])]
        if item["column"] in chosen
    ])
    if steps:
        recipe["steps"] = steps
    column = (source.get("cameras") or {}).get("split_column")
    if column is not None:
        recipe["split"] = {"method": "given", "column": column}

    return recipe


def optional_recipe(source: dict) -> Optional[dict]:
    """
    下書きには入れていないが, 選べば使える配列を足す所だけのレシピを返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)

    Returns
    ----------
    recipe: Optional[dict]
        materials (is_optional の配列) と, その配列の無い件を除く steps (どの件に
        もあれば無し). そのような配列が無ければ None
    """
    records = [item for item in source.get("paired_arrays") or []
               if is_optional(item)]
    if not records:
        return None
    steps = missing_steps(records)
    recipe = {"materials": array_materials(records),
              **({"steps": steps} if steps else {})}

    return recipe


def array_materials(records: list[dict]) -> list[dict]:
    """
    組にした配列を書き出す入力データの並びを返す関数

    Parameters
    ----------
    records: list[dict]
        describe_group の記録

    Returns
    ----------
    materials: list[dict]
        レシピの materials (点ごとの値は, 点群と同じ点を選ぶ align も)
    """
    materials = [
        {"name": item["name"], "kind": "array", "column": item["column"],
         **({"align": True} if item.get("along") else {})}
        for item in records
    ]

    return materials


def missing_steps(records: list[dict]) -> list[dict]:
    """
    相手が無いか, 読めない件の行を除く手順を返す関数

    Parameters
    ----------
    records: list[dict]
        組にしたものの記録

    Returns
    ----------
    steps: list[dict]
        列ごとの filter_rows (どの件にも相手のある列には無い)
    """
    steps = [
        {"op": "filter_rows", "column": item["column"], "compare": "notna"}
        for item in records if item["missing"] or item["unreadable"]
    ]

    return steps


def is_optional(item: dict) -> bool:
    """
    使う人が選ぶまで, 書き出しの入力データに足さない配列かを返す関数

    Parameters
    ----------
    item: dict
        describe_group の記録

    Returns
    ----------
    optional: bool
        一部の写真にしか書いていない時刻と深度の範囲 (残りの写真を除かないため)
        か, 少しの件にしか無い種類 (is_sparse) か, 正解がほかにあるときなどの点ご
        との値 (aside_text) なら True
    """
    partial = item["layout"] == "camera" and item["missing"] and (
        item["name"] in (TIME, BOUNDS)
    )
    optional = bool(partial or is_sparse(item) or aside_text(item))

    return optional


def is_sparse(item: dict) -> bool:
    """
    1 件に 2 種類以上の配列を使うデータと, 点群のファイルの中の値で, 半分より少ない
    件にしか無い種類かを返す関数

    混ざった 1 つの配列のために, 残りの件を全て除かないように, 使う人が選ぶまで入力データに入れない. カメラの位置は,
    位置の分かる写真だけを使うので当てはめない

    Parameters
    ----------
    item: dict
        describe_group の記録

    Returns
    ----------
    sparse: bool
        半分より少なければ True
    """
    lost = item["missing"] + item["unreadable"]
    sparse = item["count"] < lost and (
        "main" in item or item["layout"] == CLOUD_LAYOUT
    )

    return sparse


def aside_text(item: dict) -> str:
    """
    点群のファイルの中の値を, 使う人が選ぶまで書き出しの入力データに足さない理由を返す関
    数

    強度や印の列を持つファイルは多い. クラスのフォルダや正解の表のあるデータに足す
    と, 今まで読めていたデータの課題が変わる

    Parameters
    ----------
    item: dict
        describe_group の記録

    Returns
    ----------
    text: str
        画面に出す理由 (初めから足す値と, ほかの配列なら空)
    """
    text = {
        "answered": "クラスのフォルダか、正解の表か、組にした .npy がほかにある",
        "constant": "全ての点で値が同じな",
    }.get(item.get("aside", ""), "")

    return text


def check_paired_recipe(data: Data, recipe: dict) -> None:
    """
    組にした配列の列を, 1 つの値の目的変数に選んでいないかを確かめる関数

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
        配列の列を目的変数に選んだ場合 (場所の文字を, 1 件ずつ別のクラスと
        取り違えるため)
    """
    targets = {recipe.get("target") or data.roles.get("target"),
               *(recipe.get("targets") or [])}
    chosen = (f"この配列を予測する課題なら、読み込みの設定の「"
              f"{OPTION_NAMES['target']}」で選んでください。"
              if data.kind == "array" else "")
    for item in data.source.get("paired_arrays") or []:
        if item["column"] in targets:
            raise ValueError(
                f"列「{item['column']}」は 1 件ごとの数値の配列なので、目的変数に"
                "選べません。目的変数を空にし、タスクを「決めない」にしてから、"
                f"入力データに {item['name']} を足して書き出してください。学習の式で、"
                f"正解としても入力としても {item['name']} を使えます。{chosen}"
            )


def unused_paired_notes(data: Data, recipe: dict) -> list[str]:
    """
    組にしたのに, 書き出しの入力データに選んでいない配列の注意を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        レシピ

    Returns
    ----------
    notes: list[str]
        注意 (無ければ空)
    """
    chosen = {item.get("column") for item in recipe.get("materials") or []}
    unused = [item["name"] for item in data.source.get("paired_arrays") or []
              if item["column"] not in chosen]
    notes = [
        f"1 件ごとの配列 {'、'.join(unused)} は、入力データに選んでいないので書き出し"
        "ません。"
    ] if unused else []

    return notes


def group_message(item: dict, kind: str) -> str:
    """
    配列をどう組にしたかを伝える文を作る関数

    Parameters
    ----------
    item: dict
        describe_group の記録
    kind: str
        データの種類

    Returns
    ----------
    message: str
        組にした理由, 形, 学習のコードでの名前
    """
    noun = METADATA_KINDS[kind]["noun"]
    shape = form_text(item["shape"], "along" in item)
    if item["layout"] == CLOUD_LAYOUT:
        return inside_message(item)
    ways = {
        "beside": f"{noun}の隣にある同じ名前の .npy ",
        "folder": f"フォルダ「{item['place']}」にある同じ名前の .npy ",
        "numbered": f"フォルダ「{item['place']}」の .npy " if item["place"]
                    else f"「{item['column']}」の .npy ",
        "inside": f"同じフォルダにある「{item['column']}」の .npy ",
        "table": f"正解の表 {METADATA_TABLE} の列「{item['place']}」に場所を"
                 "書いた .npy ",
        "stacked": f"{item['place']} の中の配列",
    }
    message = (
        f"{ways[item['layout']]}を、{noun} {item['count']:,} 件と組にしました "
        f"(1 件の形は {shape})。"
    )
    if item["layout"] == "stacked":
        message += (
            f"配列の先頭の数と{noun}の件数が同じなので、ファイルの名前の順に"
            f"並んでいるとみなしています (先頭は {item['first']} の分)。"
        )
    elif item["layout"] == "numbered":
        message += (
            f"名前の番号が同じものを組にしています ({' と '.join(item['pair'])} "
            "など)。"
        )
    elif item["layout"] == "inside":
        message += (
            f"1 つのフォルダに{noun}が 1 件ずつなので、同じフォルダのものを組にし"
            f"ています ({' と '.join(item['pair'])} など)。"
        )
    if "along" in item:
        message += (
            "先頭の数が点の数と同じなので、点と同じ順に並んだ、点ごとの値とみなし"
            f"ています。{quoted_step('sample_points')}で点を選ぶときは、同じ点の値"
            "を選びます。"
        )
    if "value_shape" in item:
        message += (
            f"1 点に {' x '.join(map(str, item['value_shape']))} の値は、行ごとに並"
            f"べて、{item['shape'][1]} 個の値にします。"
        )
    message += (
        f"書き出しの入力データに足すと、学習のコードに {item['name']} という名前で"
        "届きます。"
    )

    return message


def inside_message(item: dict) -> str:
    """
    点群のファイルの中に, 点ごとの値があることを伝える文を作る関数

    Parameters
    ----------
    item: dict
        describe_group の記録

    Returns
    ----------
    message: str
        値の名前, 分けて書いた列, 点を選ぶときの動き, 学習のコードでの名前
    """
    columns = item["columns_inside"]
    message = (
        f"点群 {item['count']:,} 件のファイルの中に、点ごとの値 {item['place']} が"
        f"あります ({form_text(item['shape'], True)})。"
    )
    if len(columns) > 1:
        shown = "、".join(columns) if len(columns) <= SHOWN_COLUMNS else (
            f"{columns[0]} から {columns[-1]} まで"
        )
        message += (
            f"{shown} の {len(columns)} 列を、1 つの値としてまとめています。"
        )
    message += (
        f"{quoted_step('sample_points')}で点を選ぶときは、同じ点の値を選びます。"
    )
    aside = aside_text(item)
    if aside:
        message += f"{aside}ので、書き出しの入力データには、選ぶまで入れません。"
    message += (
        f"書き出しの入力データに足すと、学習のコードに {item['name']} という名前で"
        "届きます。"
    )

    return message


def group_warnings(
    item: dict, noun: str, thing: str = "配列"
) -> list[tuple[str, str]]:
    """
    組にした配列の, 足りない件や形の違う件を伝える文を作る関数

    Parameters
    ----------
    item: dict
        describe_group の記録
    noun: str
        件の呼び方 (画像か音声か点群)
    thing: str = "配列"
        組にしたものの呼び方

    Returns
    ----------
    warnings: list[tuple[str, str]]
        気付きのコードと文 (直す所が無ければ空)
    """
    name = item["name"]
    examples = {key: "、".join(item[f"{key}_examples"])
                for key in ("missing", "extra", "unreadable", "odd")}
    shape = form_text(item["shape"], "along" in item)
    keep = KEEP_ROWS.format(column=item["column"])
    if is_sparse(item):
        total = item["count"] + item["missing"] + item["unreadable"]
        keep = (
            f"{name} を使えるのは {total:,} 件のうち {item['count']:,} 件なの"
            "で、書き出しの入力データには、選ぶまで入れません。使うなら、入力データに選んで"
            f"から、{quoted_step('filter_rows')}で列「{item['column']}」に値の"
            "ある行だけを残してください。"
        )
    lone = f"カメラの位置のファイルに組になる{noun}が書いていない" if (
        item["layout"] == "frame"
    ) else f"組になる{' ' if noun[:1].isascii() else ''}{noun}が無い"
    messages = {
        "unsorted": ("paired_order", order_message(
            f"{item['place']} の中の配列", noun
        )),
        "missing": ("paired_missing", (
            f"{noun} {item['missing']:,} 件に、組になる{thing} {name} がありません "
            f"(例: {examples['missing']})。{keep}"
        )),
        "extra": ("paired_extra", (
            f"{thing} {name} のうち {item['extra']:,} 個は、{lone}ので使いません "
            f"(例: {examples['extra']})。"
        )),
        "unreadable": ("paired_unreadable", (
            f"{thing} {name} のうち {item['unreadable']:,} 個を読めません "
            f"(例: {examples['unreadable']})。先頭の理由は次のとおりです: "
            f"{item.get('reason')}。{keep}"
        )),
        "odd": ("paired_shapes", (
            f"{thing} {name} のうち {item['odd']:,} 個は、形か型がほかと違います "
            f"(最も多い形は {shape}、例: {examples['odd']})。そろえて保存し直す"
            "まで、書き出せません。"
        )),
        "uneven": ("paired_points", (
            f"{thing} {name} は、数が点の数と違うので、点ごとの値としては読んでいま"
            f"せん ({item.get('uneven')})。点ごとの値なら、点と同じ順に、点と同じ数"
            "だけ並べて保存し直してください。"
        )),
    }
    warnings = [message for key, message in messages.items() if item.get(key)]

    return warnings


def order_message(place: str, noun: str) -> str:
    """
    名前の数字の桁がそろわず, 配列と違う順で組にしたかもしれないことを伝える
    文を作る関数

    Parameters
    ----------
    place: str
        まとめた配列のファイルか, 作った列
    noun: str
        件の呼び方 (画像か音声)

    Returns
    ----------
    message: str
        組にした順と, 違うときの直し方
    """
    message = (
        f"{noun}の名前の数字の桁がそろっていないので、{noun}を 1、10、2 の順に"
        f"並べて、{place}と組にしました。配列を 1、2、10 の順で保存した場合は、"
        f"{noun}の名前を 0001 のように桁をそろえて付け直し、データを選び直して"
        "ください。"
    )

    return message


def left_message(item: dict, noun: str) -> str:
    """
    組にならなかった配列の, 理由と直し方を伝える文を作る関数

    Parameters
    ----------
    item: dict
        source の unpaired_arrays の 1 つ
    noun: str
        件の呼び方 (画像か音声)

    Returns
    ----------
    message: str
        数, 例, 理由, 直し方
    """
    count, examples = f"{item['count']:,} 個", "、".join(item["examples"])
    if item["reason"] == "folder":
        folders = "、".join(item["folders"])
        why = (
            f"同じ名前の{noun}が複数のフォルダ ({folders}) にあるため、どの{noun}"
            f"の分か決まりません。{noun}のフォルダごとに、配列のフォルダを分けて"
        ) if len(item["folders"]) > 1 else (
            f"同じ名前の{noun}とフォルダの分け方が違うため、どの{noun}の分か決まり"
            f"ません。{noun}のフォルダに合わせて"
        )
        better = (f" (例: {item['item']} の分は {item['better']})"
                  if item["better"] else "")
        message = (
            f"配列のファイル {count} (例: {examples}) は使っていません。{why}"
            f"置いてください{better}。"
        )
        return message
    whys = {
        "name": f"名前が同じ{noun}がありません。番号だけが違う .npy や、{noun}と"
                "同じ数の .npy が並んでいるときは、1 件に 1 つの配列とみなし、"
                "まとめた配列としては扱いません。番号で組にするには、全ての"
                f"{noun}に同じ番号の .npy が 1 つずつ必要です。",
        "packed": ".npz は組にできません。",
        "unreadable": f"先頭の理由は次のとおりです: {item.get('why')}。",
    }
    shot = PurePosixPath(item["item"])
    message = (
        f"{noun}と組にできない配列のファイルが {count}あり、使っていません "
        f"(例: {examples})。{whys.get(item['reason'], '')}使うなら、{noun}と同じ"
        f"名前の .npy ({shot.name} なら {shot.stem}.npy) を 1 つのフォルダに"
        f"置くか、{noun}を 1 件ずつのフォルダに分けて、その中に .npy を置くか、"
        f"全ての{noun}の分を先頭の軸に並べた 1 つの .npy にしてください。"
    )

    return message


def paired_findings(source: dict, kind: str) -> list[dict]:
    """
    組にした配列と, 組にならなかった配列の気付きを返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)
    kind: str
        データの種類

    Returns
    ----------
    findings: list[dict]
        気付き (配列が無ければ空)
    """
    noun = METADATA_KINDS[kind]["noun"]
    found: list[tuple[str, str, str, list]] = camera_findings(
        source.get("cameras"), noun, KEEP_ROWS
    )
    for item in source.get("paired_arrays") or []:
        if item["layout"] == "camera":
            continue
        columns = [item["column"]]
        found.append(
            ("info", "paired_arrays", group_message(item, kind), columns)
        )
        thing = "点ごとの値" if item["layout"] == CLOUD_LAYOUT else "配列"
        found += [("warning", code, message, columns)
                  for code, message in group_warnings(item, noun, thing)]
    values = source.get("array_values")
    if values:
        names = "、".join(values["columns"])
        found.append(("info", "paired_values", (
            f"{noun}と同じ数の値が入った .npy を、ファイルの名前の順に並んでいる"
            f"とみなして、列「{names}」に入れました (先頭は {values['first']} の"
            "分)。目的変数や、表の列の入力データに選べます。"
        ), values["columns"]))
    if values and values["unsorted"]:
        found.append(("warning", "paired_order", order_message(
            f"列「{names}」の値", noun
        ), values["columns"]))
    found += [("warning", f"unpaired_{item['reason']}",
               left_message(item, noun), [])
              for item in source.get("unpaired_arrays") or []]
    findings = [
        {"severity": severity, "code": code, "message": message,
         "columns": columns} for severity, code, message, columns in found
    ]

    return findings
