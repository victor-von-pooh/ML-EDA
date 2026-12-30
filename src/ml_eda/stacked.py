"""
全ての件を 1 つにまとめた .npy を, 配列ごとに分けて置いたフォルダを読む部品 (力の
force.npy と動いた量の moved.npy など)

ファイルの名前を配列の名前, 先頭の軸を件とみなす. 1 つの .npz に入れた配列と同じ
読み方になる. 学習用とテスト用に分けたもの (X_train.npy, train/X.npy) は, つないで
1 つのデータにする
"""
import re
from collections import Counter
from itertools import chain
from pathlib import Path, PurePosixPath
from typing import NamedTuple, Optional

import numpy as np
import pandas as pd

from ml_eda.arrayprep import dtype_reason
from ml_eda.arrays import (
    COLUMN_KINDS, INPUT_NAMES, SINGLE_NAMES, TARGET_FOLDERS, answer_names,
    coordinate_names, decode_column, file_forms, is_column, is_single,
    made_columns, named_examples, pick_named, placed_header, side_folders
)
from ml_eda.loaders import check_inside
from ml_eda.media import (
    IMAGE_LEVELS, MAX_FILES, METADATA_TABLE, SPLIT_NAMES, link_base
)
from ml_eda.names import OPTION_NAMES
from ml_eda.npzfiles import (
    NPZ_SUFFIX, array_paths, is_split_packs, item_place, load_array
)

# 読み込みの設定 folders の値と, 画面の名前
STACKED_WAY, STACKED_NAME = "stacked", "まとめた配列"

# 設定で選んでいないときに, まとめた配列かを調べるファイルの数の上限
STACKED_LIMIT = 24

# 1 件に使う配列の種類の数の目安. 大きさの違うファイルがこれより多ければ, 1 件ずつの
# ファイルとみなす
KINDS_LIMIT = 8

# 配列の名前の前か後ろに付けた, 学習用やテスト用の言葉 (train_x と x_train)
SPLIT_WORDS = "|".join(sorted(SPLIT_NAMES, key=len, reverse=True))
SPLIT_MARKS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    rf"(?P<split>{SPLIT_WORDS})[_\-. ]+(?P<name>.+)",
    rf"(?P<name>.+?)[_\-. ]+(?P<split>{SPLIT_WORDS})"
))


class Stacks(NamedTuple):
    # 学習用やテスト用の言葉 (分けていなければ空の 1 つ) ごとの, 配列の名前から場
    # 所への辞書と, 件の数. 1 件に 1 つの値の配列も入る
    groups: dict[str, dict[str, str]]
    counts: dict[str, int]
    # 1 件に 1 つの値の配列の名前 (表の列にする)
    values: list[str]
    # 使わないファイル (先頭の軸の長さが件の数と違うもの) と, 読めない型の配列の
    # 名前
    outside: list[str]
    skipped: list[str]


def split_mark(place: str) -> Optional[tuple[str, str]]:
    """
    場所を, 学習用やテスト用の言葉と配列の名前に分ける関数

    Parameters
    ----------
    place: str
        読むディレクトリからの場所

    Returns
    ----------
    parts: Optional[tuple[str, str]]
        言葉 (小文字. 分けていなければ空) と配列の名前. 学習用とテスト用のほかの
        フォルダに入っていれば None
    """
    # .npz の中の配列の名前には, 拡張子が無い
    path = PurePosixPath(place)
    path = path if item_place(place) != place else path.with_suffix("")
    *folders, name = path.parts
    split = folders[0].lower().removesuffix(NPZ_SUFFIX) if folders else ""
    if len(folders) > 1 or folders and split not in SPLIT_NAMES:
        return None
    found = next(filter(None, (
        pattern.fullmatch(name) for pattern in SPLIT_MARKS
    )), None)
    if found is not None and split in ("", found["split"].lower()):
        split, name = found["split"].lower(), found["name"]
    parts = (split, name)

    return parts


def stacked_groups(places: list[str]) -> dict[str, dict[str, str]]:
    """
    ファイルの場所を, 学習用やテスト用の言葉ごとの, 配列の名前からの辞書にする関数

    Parameters
    ----------
    places: list[str]
        読むディレクトリからの, 配列のファイルの場所

    Returns
    ----------
    groups: dict[str, dict[str, str]]
        言葉から, 配列の名前から場所への辞書. 一部だけを分けてあれば, 分けていな
        いファイル (座標など) は入れない. まとめた配列の置き方でなければ空
    """
    groups: dict[str, dict[str, str]] = {}
    for place in places:
        parts = split_mark(place)
        if parts is None or parts[1] in groups.get(parts[0], {}):
            return {}
        groups.setdefault(parts[0], {})[parts[1]] = place
    if len(groups) > 1:
        groups.pop("", None)

    return groups


def find_stacks(
    root: Path, places: list[str], options: dict, base: Optional[Path]
) -> Optional[Stacks]:
    """
    まとめた配列の, 件の数と使うファイルを決める関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    places: list[str]
        読むディレクトリからの, 配列のファイルの場所
    options: dict
        読み込みの設定 (input と target. 名前で決めるときは無くてよい)
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    stacks: Optional[Stacks]
        まとめた配列 (置き方が合わなければ None)

    Raises
    ----------
    ValueError
        読めないファイルがある場合, 入力か正解が読めない型の場合, 件が無い場合,
        入力と正解の件の数が違う場合
    """
    groups = stacked_groups(places)
    if not groups:
        return None
    headers = {
        place: placed_header(root / place, place, base)
        for held in groups.values() for place in held.values()
    }
    names = list(dict.fromkeys(
        name for held in groups.values() for name in held
    ))
    shapes = {place: shape or (1,) for place, (shape, _) in headers.items()}
    grids = {name for held in groups.values() for name in coordinate_names(
        {name: shapes[place] for name, place in held.items()}
    )}
    likely = [name for name in names if name not in grids]
    main = options.get("input") or pick_named(likely, INPUT_NAMES)
    sought = options.get("target") or pick_named(likely, answer_names(names))
    groups, skipped = readable_groups(
        groups, headers, {main, answer_named(likely, options)}
    )

    # 件の数は入力の配列から. 入力の名前が分からなければ, 座標を除いて一番多い長さ
    counts, outside = {}, []
    for split, held in groups.items():
        lengths = {name: shapes[place][0] for name, place in held.items()}
        count = lengths.get(main) or Counter(
            size for name, size in lengths.items()
            if name not in grids or {*lengths} <= grids
        ).most_common(1)[0][0]
        first = next(name for name, size in lengths.items() if size == count)
        if not count:
            raise ValueError(
                f"{held[first]} には件がありません (形 {shapes[held[first]]})。"
                "先頭の軸に件を並べて保存し直してください。"
            )
        if lengths.get(sought, count) != count:
            raise ValueError(
                f"入力の配列 {held[first]} は {count:,} 件、正解の配列 "
                f"{held[sought]} は {lengths[sought]:,} 件で、件数が違います。"
                "先頭の軸に同じ件を同じ順に並べて、保存し直してください。"
            )
        counts[split] = count
        outside += [held[name] for name, size in lengths.items()
                    if size != count]
        groups[split] = {name: place for name, place in held.items()
                         if lengths[name] == count}

    # どの側でも 1 件に 1 つの値なら, 配列でなく表の列
    values = [
        name for name in names if name != options.get("input") and all(
            is_value(*headers[held[name]])
            for held in groups.values() if name in held
        ) and any(name in held for held in groups.values())
    ]
    stacks = Stacks(groups, counts, values, outside, skipped)

    return stacks


def is_value(shape: tuple, dtype: np.dtype) -> bool:
    """
    まとめた配列が, 1 件に 1 つの値だけを持つかを返す関数

    Parameters
    ----------
    shape: tuple
        先頭の軸が件の配列の形
    dtype: np.dtype
        配列の型

    Returns
    ----------
    value: bool
        表の列にできる型 (文字も含む) で, (件数,) か (件数, 1) などの形なら True
    """
    value = is_column(shape, dtype) and dtype.kind in COLUMN_KINDS

    return value


def unread_reason(shape: tuple, dtype: np.dtype) -> Optional[str]:
    """
    まとめた配列を, 配列としても表の列としても読めない理由を返す関数

    Parameters
    ----------
    shape: tuple
        先頭の軸が件の配列の形
    dtype: np.dtype
        配列の型

    Returns
    ----------
    reason: Optional[str]
        「は」に続く理由と直し方 (読めれば None)
    """
    reason = None if is_value(shape, dtype) else dtype_reason(dtype)

    return reason


def readable_groups(
    groups: dict[str, dict[str, str]], headers: dict, needed: set
) -> tuple[dict[str, dict[str, str]], list[str]]:
    """
    読めない型の配列を除いて, まとめた配列を返す関数

    件の説明などを入れた配列が 1 つ混ざっただけで, 全体を止めないため

    Parameters
    ----------
    groups: dict[str, dict[str, str]]
        stacked_groups の結果
    headers: dict
        場所ごとの形と型 (placed_header)
    needed: set
        入力と正解の配列の名前. 決まらなければ None

    Returns
    ----------
    kept: dict[str, dict[str, str]]
        読める配列だけの, groups と同じ形の辞書
    skipped: list[str]
        除いた配列の名前

    Raises
    ----------
    ValueError
        入力か正解が読めない場合, 読める配列が 1 つも無い場合
    """
    kept, skipped = {}, []
    for split, held in groups.items():
        reasons = {name: unread_reason(*headers[place])
                   for name, place in held.items()}
        kept[split] = {name: place for name, place in held.items()
                       if reasons[name] is None}
        lost = [name for name in held if name not in kept[split]]
        fatal = [name for name in lost if name in needed] or (
            [] if kept[split] else lost
        )
        if fatal:
            raise ValueError(f"{held[fatal[0]]} は{reasons[fatal[0]]}")
        skipped += [name for name in lost if name not in skipped]

    return kept, skipped


def answer_named(names: list[str], options: dict) -> Optional[str]:
    """
    正解にする配列の名前を, 設定か, 正解によく使う名前から返す関数

    Parameters
    ----------
    names: list[str]
        配列の名前
    options: dict
        読み込みの設定 (target)

    Returns
    ----------
    name: Optional[str]
        名前 (決まらなければ None)
    """
    name = options.get("target") or pick_named(names, (
        *answer_names(names), *TARGET_FOLDERS, *SINGLE_NAMES
    ))

    return name


def value_target(stacks: Stacks, options: dict) -> Optional[str]:
    """
    正解にする, 1 件に 1 つの値の配列の名前を返す関数

    Parameters
    ----------
    stacks: Stacks
        まとめた配列
    options: dict
        読み込みの設定 (target)

    Returns
    ----------
    name: Optional[str]
        設定で選んだ名前か, 正解によく使う名前 (正解が配列か, 決まらなければ None)
    """
    names = list(dict.fromkeys(
        name for held in stacks.groups.values() for name in held
    ))
    found = answer_named(names, options)
    name = found if found in stacks.values else None

    return name


def attach_values(
    frame: pd.DataFrame, root: Path, stacks: Stacks, paired: bool
) -> pd.DataFrame:
    """
    1 件に 1 つの値の配列を, 表の列として足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        件の行 (stacks の groups の順に, 側ごとの件が並ぶ)
    root: Path
        読むディレクトリ
    stacks: Stacks
        まとめた配列
    paired: bool
        正解の配列があるか

    Returns
    ----------
    frame: pd.DataFrame
        列を足した行 (その配列の無い側の件では欠損)

    Raises
    ----------
    ValueError
        読み込みが作る列と名前が重なる場合と, 文字を読めない場合
    """
    made = made_columns(paired)
    clashes = [name for name in stacks.values if name in made]
    if clashes:
        raise ValueError(
            f"配列 {'、'.join(clashes)} は、読み込みが作る列 "
            f"({'、'.join(made)}) と名前が重なります。ファイルの名前を変えて"
            "から、読み込み直してください。"
        )
    columns = {}
    for name in stacks.values:
        parts = []
        for split, held in stacks.groups.items():
            count = stacks.counts[split]
            if name not in held:
                parts.append(pd.Series([np.nan] * count))
                continue
            values = load_array(root / held[name]).reshape(count)
            if values.dtype.kind == "S":
                values = decode_column(values, held[name])
            column = pd.Series(values)
            if values.dtype.kind in "SU":
                # 空か空白だけの文字は, 空の名前のクラスを作らないように欠損
                column[np.char.strip(values.astype(str)) == ""] = np.nan
            parts.append(column)
        columns[name] = pd.concat(parts, ignore_index=True)
    frame = frame.assign(**columns)

    return frame


def with_stacked(root: Path, options: dict) -> dict:
    """
    読み方を選んでいないフォルダがまとめた配列なら, その設定を足して返す関数

    1 つのファイルを 1 件として読めるフォルダの読み方は変えない. 入力と正解の名前
    のファイルがあるか, ファイルごとに大きさが違って 1 件ずつには読めないときだけ,
    まとめた配列とみなす. 1 つのファイルが 1 件のこともあれば, そろえる長さを書いた
    ときは, まとめた配列とみなさない

    Parameters
    ----------
    root: Path
        読む場所 (絶対パス)
    options: dict
        読み込みの設定

    Returns
    ----------
    chosen: dict
        読み込みの設定 (まとめた配列なら folders を足したもの)
    """
    if options.get("folders") or options.get("split_frames") not in (
        None, ""
    ) or not root.is_dir() or (root / METADATA_TABLE).is_file():
        return options
    files = array_paths(root)
    if not 0 < len(files) <= STACKED_LIMIT:
        return options
    places = [file.relative_to(root).as_posix() for file in files]
    stacked = is_split_packs(places) or looks_stacked(
        root, places, link_base(root, options)
    )
    length = options.get("item_length")
    if stacked and length:
        # 学習のときの記録 (辞書) があれば, 1 つのファイルを 1 件として読んだもの
        from ml_eda.arraykinds import guess_kinds

        stacked = not isinstance(length, dict) and not (
            guess_kinds(root) or {}
        ).get("unsure")
    chosen = {**options, "folders": STACKED_WAY} if stacked else options

    return chosen


def with_placed_way(root: Path, options: dict) -> dict:
    """
    まとめた配列で学習した後の, 1 件ずつのファイルに分けた新しいデータを, その置き
    方で読む設定にして返す関数

    Parameters
    ----------
    root: Path
        読む場所 (絶対パス)
    options: dict
        読み込みの設定 (学習のときの folders と input と target)

    Returns
    ----------
    placed: dict
        読み込みの設定. 入力の種類のファイルが 1 件に 1 つずつあれば folders を組
        にし, 番号だけの名前なら, 1 つのファイルを 1 件とする. ほかの場合は変えな
        い
    """
    from ml_eda.arraykinds import is_series, name_ways, names_of

    main = options.get("input") or None
    if options.get("folders") != STACKED_WAY or main is None or (
        not root.is_dir()
    ):
        return options
    places = [file.relative_to(root).as_posix()
              for file in array_paths(root, IMAGE_LEVELS, (main,))]
    names = {name for held in stacked_groups(places).values()
             for name in held}
    if main in names:
        return options
    if names and is_series([*names]):
        placed = {key: value for key, value in options.items()
                  if key not in ("folders", "input", "target")}
        return placed
    paired = {**options, "folders": "pair"}
    placed = paired if any(
        main in names_of(groups) for _, groups in name_ways(places, paired)
    ) else options

    return placed


def looks_stacked(
    root: Path, places: list[str], base: Optional[Path]
) -> bool:
    """
    1 つのファイルを 1 件としては読めない, まとめた配列かを返す関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    places: list[str]
        読むディレクトリからの, 配列のファイルの場所
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    stacked: bool
        まとめた配列なら True (名前から分からず, 読めないファイルがあれば False.
        理由は, この後の読み込みが伝える)
    """
    groups = stacked_groups(places)
    names = list(dict.fromkeys(
        name for held in groups.values() for name in held
    ))
    if pick_named(names, INPUT_NAMES) and pick_named(names, SINGLE_NAMES):
        return True
    if not names or mostly_numbered(names):
        return False
    listed = [place for held in groups.values() for place in held.values()]
    try:
        headers = {place: placed_header(root / place, place, base)
                   for place in listed}
        groups, skipped = readable_groups(groups, headers, set())
    except ValueError:
        return False

    # 名前で分からなければ, 1 件ずつには読めないときだけ. 使わない配列 (座標など)
    # があってもよいが, 先頭の軸だけが違うなら, 長さの違う計算のこともある
    shapes = {place: headers[place][0] or (1,)
              for held in groups.values() for place in held.values()}
    if len(listed) != len(places) or (
        len({*chain(*groups.values())}) < 2 and len(groups) < 2
    ):
        return False
    if len(set(shapes.values())) < 2 and (
        not skipped or min(map(len, shapes.values())) < 3
    ):
        # 同じ形だけなら, 読めない型が混ざって 1 件ずつには読めないときに限る. 軸が
        # 2 つの配列は, 1 件ずつの画像を分けて置いたものと区別できない
        return False
    for held in groups.values():
        sizes = [shapes[place] for place in held.values()]
        count = Counter(size[0] for size in sizes).most_common(1)[0][0]
        usual = [size[1:] for size in sizes if size[0] == count]
        if count < 2 or 2 * len(usual) <= len(sizes) or any(
            size[1:] in usual for size in sizes if size[0] != count
        ):
            return False
    stacked = not looks_single(groups, shapes)

    return stacked


def looks_single(
    groups: dict[str, dict[str, str]], shapes: dict[str, tuple]
) -> bool:
    """
    先頭の軸の長さがそろう配列が, まとめた配列でなく, 大きさの違う 1 件ずつのファイル
    に見えるかを返す関数

    メルスペクトログラム (80 x 212, 80 x 347 など) は, 周波数の軸の長さがどのファイル
    でも同じなので, 80 件をまとめた配列と形では区別できない

    Parameters
    ----------
    groups: dict[str, dict[str, str]]
        stacked_groups の結果
    shapes: dict[str, tuple]
        場所ごとの形

    Returns
    ----------
    single: bool
        uneven_items で, 種類にしては数が多いか, 件の数より種類が多いか, 学習用とテ
        スト用に同じ名前が 1 つも無ければ True
    """
    forms, total = {}, 0
    for held in groups.values():
        count = Counter(
            shapes[place][0] for place in held.values()
        ).most_common(1)[0][0]
        total += count
        forms.update({name: shapes[place][1:] for name, place in held.items()
                      if shapes[place][0] == count})
    sides = [len(held) for held in groups.values()]
    apart = len(sides) > 1 and min(sides) > 1 and (
        sum(sides) == len({*chain(*groups.values())})
    )
    single = uneven_items(forms) and (
        len(forms) > min(KINDS_LIMIT, total) or apart
    )

    return single


def uneven_items(forms: dict[str, tuple]) -> bool:
    """
    まとめた配列とみなしたファイルが, 大きさの違う 1 件ずつのファイルのこともあるかを
    返す関数

    Parameters
    ----------
    forms: dict[str, tuple]
        配列の名前から, 先頭の軸を除いた形への辞書. 1 件に 1 つの値の配列は見ない

    Returns
    ----------
    uneven: bool
        入力や正解の名前が無く, 軸の数が同じで, 半分より多くの形が違えば True
    """
    forms = {name: form for name, form in forms.items() if form}
    names = [*forms]
    known = pick_named(names, (*INPUT_NAMES, *answer_names(names)))
    uneven = known is None and len({*map(len, forms.values())}) == 1 and (
        2 * len({*forms.values()}) > len(forms) > 1
    )

    return uneven


def mostly_numbered(names: list[str]) -> bool:
    """
    半分より多くが, 番号だけの違う名前 (000, 001 など) かを返す関数

    番号の付いた件ごとのファイルの横に, クラスの番号の labels.npy などを 1 つ置いた
    フォルダを, まとめた配列と取り違えないため

    Parameters
    ----------
    names: list[str]
        配列の名前

    Returns
    ----------
    numbered: bool
        数の部分を除くと同じになる名前が, 半分より多ければ True
    """
    shapes = Counter(re.sub(r"[0-9]+", "#", name) for name in names)
    count = max((count for shape, count in shapes.items() if "#" in shape),
                default=0)
    numbered = 2 * count > len(names)

    return numbered


def even_counts(
    root: Path, places: list[str], base: Optional[Path], axes: int = 3
) -> bool:
    """
    1 つのファイルを 1 件としても, まとめた配列としても読めるかを返す関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    places: list[str]
        読むディレクトリからの, 配列のファイルの場所
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)
    axes: int = 3
        配列の軸の数の下限

    Returns
    ----------
    even: bool
        番号だけの違いでない名前が 2 つ以上あり, どの配列も軸が axes 個以上で, 側
        ごとに先頭の軸の長さがそろうなら True. 1 件に 1 つの値の配列があれば False
    """
    from ml_eda.arraykinds import is_series

    groups = stacked_groups(places)
    names = {name for held in groups.values() for name in held}
    listed = [place for held in groups.values() for place in held.values()]
    if not 1 < len(names) or len(listed) != min(
        len(places), STACKED_LIMIT
    ) or is_series([*names]):
        return False
    try:
        forms = file_forms([root / place for place in listed], listed, base)
    except ValueError:
        return False
    shapes = dict(zip(listed, (shape for shape, _ in forms)))
    even = all(
        len(shape) >= axes and shape[0] > 1 and not is_single(shape)
        for shape in shapes.values()
    )
    even = even and all(
        len({shapes[place][0] for place in held.values()}) == 1
        for held in groups.values()
    )

    return even


def stacked_pairs(root: Path, options: dict) -> dict:
    """
    まとめた配列のファイルを, 入力と正解と残りの配列に分ける関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    options: dict
        読み込みの設定 (input, target)

    Returns
    ----------
    pairs: dict
        arrays の kinds_pairs と同じ項目に, stacks (Stacks) と, 入力のファイルごと
        の件の数の counts を足したもの

    Raises
    ----------
    ValueError
        配列のファイルが無い場合, 置き方が合わない場合と, find_stacks と
        choose_kinds が止める場合
    """
    from ml_eda.arraykinds import choose_kinds

    every = array_paths(root, IMAGE_LEVELS, (
        options.get("input"), options.get("target")
    ))
    if not every:
        raise ValueError(f"{root.name} に配列 (.npy) がありません。")
    places = [file.relative_to(root).as_posix() for file in every]
    base = link_base(root, options)
    stacks = find_stacks(root, places, options, base)
    if stacks is None:
        raise ValueError(
            f"{root.name} のファイルは、全ての件を 1 つにまとめた配列の置き方に"
            "合いません。force.npy と moved.npy のように、配列ごとに 1 つの"
            "ファイルにして、フォルダの直下か、train と test のフォルダに置いて"
            f"ください。違う置き方なら、読み込みの設定「{OPTION_NAMES['folders']}"
            "」を選び直してください。"
        )
    single = value_target(stacks, options)
    groups = {
        split: {name: place for name, place in held.items()
                if name not in stacks.values}
        for split, held in stacks.groups.items()
    }
    listed = [place for held in groups.values() for place in held.values()]
    if not listed:
        raise ValueError(
            f"{root.name} に、1 件が 2 つ以上の値を持つ配列がありません。1 件に "
            "1 つの値だけのデータは、表 (csv など) にしてから選んでください。"
        )
    names = {name for held in groups.values() for name in held}
    if not options.get("input") and names == {options.get("target")}:
        raise ValueError(
            f"{root.name} には、正解に選んだ {options['target']} のほかに配列が"
            "ありません。入力の配列も一緒に置いてください。"
        )
    kinds = choose_kinds(root, listed, {
        "folders": STACKED_WAY, "input": options.get("input"),
        "target": single or options.get("target")
    }, base, [(STACKED_WAY, groups)])
    lengths = {place: stacks.counts[split]
               for split, held in groups.items() for place in held.values()}
    inputs = list(kinds.parts.places)
    kept = [split for split, held in groups.items()
            if held.get(kinds.parts.main) in inputs]
    given = options.get("target") or None
    pairs = {
        "files": [[root / place for place in inputs]],
        "names": [kinds.parts.main], "column": None,
        "candidates": kinds.names, "single": single, "places": [],
        "absent": None if given in (single, kinds.target) else given,
        "capped": len(every) >= MAX_FILES, "folders": None, "labels": None,
        "inside": None, "kinds": kinds, "counts": [
            lengths[place] for place in inputs
        ],
        "stacks": stacks._replace(
            groups={split: stacks.groups[split] for split in kept},
            counts={split: stacks.counts[split] for split in kept}
        ),
    }
    if kinds.target is not None:
        pairs["files"].append([
            None if place is None else root / place for place in kinds.truths
        ])
        pairs["names"].append(kinds.target)

    return pairs
