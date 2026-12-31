"""
数値の配列のフォルダを, 1 件に 2 種類以上の配列がそろう組として読む部品 (部品に
かかる力, 部品の形, 温度の分布から, 部品が動いた量を求める計算など)

置き方は 3 つ. 種類ごとのフォルダ (force/0001.npy), 計算ごとのフォルダ
(0001/force.npy), 名前の一部に種類を書いたファイル (0001_force.npy). 名前の違う所の
候補は画像と音声の組 (filepairs) と同じで, 選び方だけが違う. 種類の 1 つを入力と
し, 正解に選んだ種類は列 target, 残りは組の配列 (paired) として読む. クラスごとの
フォルダでもファイルの名前はそろうので, 読み込みの設定 folders で組を選んだときだけ
使う
"""
import math
import re
import zipfile
from collections import Counter
from itertools import combinations
from pathlib import Path, PurePosixPath
from statistics import median
from typing import Any, NamedTuple, Optional, Union

import numpy as np
import pandas as pd

from ml_eda.arrayprep import raw_shape
from ml_eda.arrays import (
    SINGLE_NAMES, TARGET_FOLDERS, answer_names, array_finding, choose_arrays,
    file_headers, folder_files, pick_named, place_columns, placed_header,
    side_folders, split_sides, with_items
)
from ml_eda.arrayvalues import (
    Values, all_values, read_values, value_record
)
from ml_eda.filepairs import (
    ANSWER_WORDS, FOLDER_WAYS, MAIN_WORDS, Parts, divisions, front_names,
    is_known, made_parts, main_part, natural_key, no_parts_message
)
from ml_eda.loaders import check_inside, error_reason
from ml_eda.media import (
    EXAMPLES, IMAGE_LEVELS, METADATA_TABLE, SPLIT_NAMES, link_base,
    read_metadata
)
from ml_eda.names import OPTION_NAMES
from ml_eda.npzfiles import (
    NPZ_SUFFIX, array_paths, item_place, load_array, npz_groups
)
from ml_eda.packed import ARRAY_WAY, EXTRA_OPTION, extra_names
from ml_eda.stacked import (
    STACKED_NAME, STACKED_WAY, even_counts, looks_single, stacked_groups,
    stacked_pairs, uneven_items, with_stacked
)
from ml_eda.paired import (
    KEEP_ROWS, STACKED_PLACE, Group, array_form, describe_group, free_column,
    group_warnings, has_lone, material_name
)

# 1 件に並べる配列の種類の数の上限 (これより多い名前は, 件の名前とみる)
KIND_LIMIT = 32

# 種類らしい分け方かを調べるときに読む, 件の数, 種類の数, 1 つの配列の値の数
SPREAD_ITEMS = 5
SPREAD_KINDS = 8
SPREAD_VALUES = 4096

# 種類どうしの値の大きさの違い (常用対数) を, 2 つの分け方で比べるときに, 差がある
# と言う大きさ (2 倍)
SPREAD_GAP = math.log10(2)

# 種類どうしの値の大きさの違いだけから, 配列の種類と見てよい大きさ (10 倍. クラス
# や条件どうしでは, 2, 3 倍の違いはよくある)
CLEAR_SPREAD = 1.0

# 1 件の中で配列の長さが対応しているかを調べる, 件と種類の数の上限
SHARED_ITEMS, SHARED_KINDS = 60, 10

# 長さが対応しているとみなす, そろう件の割合の下限 (偶然にそろう分を除く. 少しの件だけ
# 短く切れていても組とみなす) と, 比が決まっている配列 (標本化の細かさが 2 倍の音など)
# で端数とみなす割合と差
SHARED_PART, SHARED_SLACK = 0.4, {"rtol": 0.02, "atol": 1}

# 比は揺れても一緒に変わる長さ (文と, それを読む声など) を対応とみなす, 長さの順の相関
# の下限と, 件が少ないときに下限を上げる強さ (関係の無い長さでは, 100 回に 1 回ほど)
SHARED_ORDER, SHARED_CHANCE = 0.6, 2.4

# 種類の配列が全ての件で同じ値かを調べるときに, 初めから終わりまでに散らして先に比べ
# る件の数. 違う値の配列の多くは, 残りの件を読まずに分かる
SAME_ITEMS = 5

# 種類の名前が使えない (英数字が無い) ときの, 学習のコードでの名前
PAIR_NAME = "other"

# 気付きの文に並べる種類の名前の数
NAMES_SHOWN = 6


class Reading(NamedTuple):
    # 名前の違う所 (Parts の way) と, 残りの名前から種類ごとの場所への辞書
    way: str
    groups: dict
    # 種類の名前, 入力にする種類, 正解にする種類 (決まらなければ None)
    names: list[str]
    main: str
    target: Optional[str]
    # 選ぶ順. 設定で選んだ種類がある数, 名前が番号だけの違いでないか, 種類ごとに
    # 形がそろうか, 入力か正解によく使う名前があって半分以上のファイルを使うか
    rank: tuple[int, bool, bool, bool]
    # 種類がそろう件の数 (少しの件にしか無い種類は, 選ぶまで使わないので数えない.
    # common_names) と, 全ての種類がそろう件に全てのファイルが入るか
    full: int
    whole: bool
    # 1 件に 1 つの値だけの種類 (表の列にする. 入力にした種類は除く)
    values: list[str]
    # 全ての件で同じ値なので, 名前で入力か正解に選ばなかった種類 (座標など)
    same: tuple[str, ...] = ()


class Kinds(NamedTuple):
    # 正解の配列を除いた種類の分け方と, 全ての種類の名前
    parts: Parts
    names: list[str]
    # 正解にした配列の種類と, その件ごとの場所 (無い件は None)
    target: Optional[str]
    truths: list[Optional[str]]
    # 1 件に 1 つの値だけの種類と, そのうち正解にした種類
    values: list[str]
    single: Optional[str]
    # 種類と件を入れ替えても読めるときの, もう一方の分け方と, 件の多さだけで選んだ
    # か (名前と値からは決まらなかったか)
    rival: Optional[Reading]
    doubt: bool
    # 全ての件で同じ値なので, 名前で入力か正解に選ばなかった種類
    same: tuple[str, ...] = ()


def kinds_seen(
    ways: list[tuple[str, dict]], options: dict, found: list[Reading]
) -> list[str]:
    """
    入力に選んだ種類が無いときに, 代わりに何を渡したかが分かる名前を返す関数

    Parameters
    ----------
    ways: list[tuple[str, dict]]
        ファイルの場所の分け方 (divisions の結果)
    options: dict
        読み込みの設定 (target)
    found: list[Reading]
        種類として読める分け方 (readings)

    Returns
    ----------
    names: list[str]
        種類の名前. 正解に選んだ種類のある分け方 (正解の配列だけを渡したとき) を先
        にし, 無ければ, 番号だけの違いでない名前の分け方 (どれも無ければ空)
    """
    listed = [names_of(groups) for _, groups in ways]
    seen = [names for names in listed if options.get("target") in names] + [
        item.names for item in found
        # 名前が 1 つだけの分け方は, 深い所のものほど配列の種類に近い
    ] + listed[::-1]
    names = next((
        names for names in seen if names and "" not in names
        and len(names) <= KIND_LIMIT and not is_series(names)
    ), found[0].names if found else [])

    return names


def choose_kinds(
    root: Path, places: list[str], options: dict, base: Optional[Path],
    ways: Optional[list[tuple[str, dict]]] = None,
    found: Optional[list[Reading]] = None
) -> Kinds:
    """
    配列のファイルの場所から, 1 件に並べる種類の分け方を決める関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    places: list[str]
        読むディレクトリからの, 配列のファイルの場所
    options: dict
        読み込みの設定. folders (WAY_SPOTS のキー), input と target (入力と正解に
        する種類の名前)
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)
    ways: Optional[list[tuple[str, dict]]] = None
        決まっている分け方 (まとめた配列. None なら, 名前の違う所から探す)
    found: Optional[list[Reading]] = None
        同じ引数の readings の結果 (先に調べてあれば, 読み直さずに使う)

    Returns
    ----------
    kinds: Kinds
        分け方

    Raises
    ----------
    ValueError
        組にできるファイルが無い場合, 設定で選んだ入力の種類が無い場合, 入力と
        正解に同じ種類を選んだ場合, 1 件に 1 つの値だけの種類しか無い場合
    """
    asked = options.get("input") or None
    if asked is not None and asked == (options.get("target") or None):
        raise ValueError(
            f"入力と正解に同じ配列 {asked} を選んでいます。別の配列を選んでく"
            "ださい。"
        )
    ways = ways or npz_ways(places)
    if found is None:
        found = readings(root, places, options, base, ways)
    if asked is not None and not any(asked in item.names for item in found):
        names = kinds_seen(ways or divisions(
            places, chosen=options["folders"]
        ), options, found)
        if names:
            raise ValueError(
                f"読み込みの設定「{OPTION_NAMES['input']}」で選んだ「{asked}」の"
                f"配列がありません (今ある種類: {named(names)})。"
            )
    if not found:
        raise ValueError(
            no_parts_message(places[0], "array", options["folders"])
        )

    # 同じ順位の分け方が残れば, 種類どうしで値の大きさがより違うものを選ぶ (力と
    # 温度は桁から違うことが多いが, 計算どうしはあまり違わない). それでも決まらな
    # ければ, 件の多いもの
    best = found[0]
    tied = [item for item in found if item.rank == best.rank]
    far = tied[:1]
    if any(item.names != best.names for item in tied):
        gaps = [value_spread(root, item, base) for item in tied]
        far = [item for item, gap in zip(tied, gaps)
               if gap >= max(gaps) - SPREAD_GAP]
        best = max(far, key=lambda item: item.full)
    rival = next((
        item for item in found
        if options["folders"] == "pair" and asked is None
        and item.names != best.names and item.whole and best.whole
        and item.rank[:3] == best.rank[:3]
    ), None)

    if best.main in best.values:
        raise ValueError(
            f"{root.name} に、1 件が 2 つ以上の値を持つ配列がありません "
            f"({named(best.names)} は 1 件に 1 つの値です)。1 件に 1 つの値だけの"
            "データは、表 (csv など) にしてから選んでください。"
        )

    # 正解の配列は, 組の相手から外す. 1 件に 1 つの値の正解は, ほかの値と同じく表
    # の列にする
    parts = made_parts(places, best.way, best.groups, best.names, best.main)
    truths = [held.get(best.target) for held in parts.places.values()]
    single = best.target if best.target in best.values else None
    target = best.target if single is None else None
    parts = parts._replace(
        others=[name for name in parts.others if name != target],
        places={place: {name: spot for name, spot in held.items()
                        if name != target}
                for place, held in parts.places.items()}
    )
    if best.target is not None and not any(truths):
        raise ValueError(
            f"正解の配列 {best.target} が、どの {best.main} とも組になりません。"
            "同じ件の配列に、同じ名前か同じ番号を付けてください。"
        )
    kinds = Kinds(
        parts, best.names, target, truths, best.values, single, rival, any(
            rival is not None and item.names == rival.names for item in far
        ), best.same
    )

    return kinds


def named(names: list[str]) -> str:
    """
    種類の名前を, 文に入れる数まで並べる関数

    Parameters
    ----------
    names: list[str]
        種類の名前

    Returns
    ----------
    text: str
        「、」で並べた名前 (多ければ末尾に「など」)
    """
    text = "、".join(names[:NAMES_SHOWN]) + (
        " など" if len(names) > NAMES_SHOWN else ""
    )

    return text


def is_series(names: list[str]) -> bool:
    """
    番号だけが違う名前の並び (run_000, run_001 など) かを返す関数

    Parameters
    ----------
    names: list[str]
        名前

    Returns
    ----------
    series: bool
        数の部分を除くと, 全て同じ名前になるなら True
    """
    shapes = {re.sub(r"[0-9]+", "#", name) for name in names}
    series = len(shapes) == 1 and "#" in shapes.pop()

    return series


def alone_groups(places: list[str]) -> dict:
    """
    1 件分の配列だけを置いたフォルダを, 1 件の分け方にする関数

    1 回の計算のフォルダをそのまま選んだときは, 比べる件が無いので, 名前の違う
    所を決められない

    Parameters
    ----------
    places: list[str]
        読むディレクトリからの場所

    Returns
    ----------
    groups: dict
        種類の名前 (ファイルの名前から番号を除いたもの) から場所への辞書を 1 つ持
        つ辞書 (下のフォルダにファイルがあるか, 同じ名前になるファイルがあれば空)
    """
    held = {}
    for place in places:
        words = re.split(r"[0-9]+", PurePosixPath(place).stem)
        name = "_".join(filter(None, (word.strip("_-. ") for word in words)))
        held[name] = place
    alone = len(held) == len(places) and not any(
        "/" in place for place in places
    )
    groups = {(): held} if alone else {}

    return groups


def word_groups(places: list[str]) -> list[dict]:
    """
    ファイルの名前を, 端の区切りで種類と件に分ける分け方を返す関数

    番号でなく言葉で件を区別する名前 (wing_force.npy と tail_force.npy) は, 番号
    のほかの部分を種類とする divisions では分けられない

    Parameters
    ----------
    places: list[str]
        読むディレクトリからの場所

    Returns
    ----------
    ways: list[dict]
        最後の区切りより後ろを種類とするものと, 最初の区切りより前を種類とするも
        の. どちらも, 残りの名前から種類ごとの場所への辞書 (区切りの無い名前があ
        るか, 同じ名前になるファイルがあれば除く)
    """
    ways = []
    for pattern in (r"(?P<rest>.+)[_\-. ](?P<kind>[^_\-. ]+)",
                    r"(?P<kind>[^_\-. ]+)[_\-. ](?P<rest>.+)"):
        groups: dict = {}
        for place in places:
            path = PurePosixPath(place)
            found = re.fullmatch(pattern, path.stem)
            if found is not None:
                held = groups.setdefault((path.parent, found["rest"]), {})
                held.setdefault(found["kind"], place)
        if sum(map(len, groups.values())) == len(places):
            ways.append(groups)

    return ways


def full_count(
    groups: dict, asked: Optional[str]
) -> tuple[bool, bool, int]:
    """
    ファイルの名前の分け方を比べるための, 種類のそろう件の数を返す関数

    Parameters
    ----------
    groups: dict
        残りの名前から, 種類ごとの場所への辞書
    asked: Optional[str]
        設定で選んだ入力の種類 (選んでいなければ None)

    Returns
    ----------
    count: tuple[bool, bool, int]
        設定で選んだ種類があるか, どの件にも全ての種類があるか, 全ての種類がある
        件の数 (種類の名前が番号だけの違いか, 多すぎれば 0)
    """
    names = names_of(groups)
    usable = 2 <= len(names) <= KIND_LIMIT and not is_series(names)
    full = sum(
        len(held) == len(names) for held in groups.values()
    ) if usable else 0
    count = (asked in names, full == len(groups), full)

    return count


def joined_count(groups: dict) -> int:
    """
    組の相手のある件の数を返す関数

    Parameters
    ----------
    groups: dict
        残りの名前から, 種類ごとの場所への辞書

    Returns
    ----------
    count: int
        2 種類以上がある件の数
    """
    count = sum(len(held) > 1 for held in groups.values())

    return count


def npz_ways(places: list[str]) -> Optional[list[tuple[str, dict]]]:
    """
    1 件を 1 つの .npz に入れて並べたフォルダの, 決まった分け方を返す関数

    Parameters
    ----------
    places: list[str]
        読むディレクトリからの, 配列の場所

    Returns
    ----------
    ways: Optional[list[tuple[str, dict]]]
        計算ごとのフォルダ (inside) と同じ分け方 1 つ. .npz の中の配列の名前が種類
        で, .npz が件 (.npz の中の場所が無ければ None)
    """
    groups = npz_groups(places)
    ways = [("inside", groups)] if groups else None

    return ways


def kind_paths(
    root: Path, options: dict, base: Optional[Path]
) -> list[Path]:
    """
    組にして読む配列の場所を並べる関数

    配列が 1 つだけの .npz は, 種類ごとのフォルダ (force/000.npz) に分けたものか,
    1 件に使う配列の 1 つだけを入れたもの (正解の無い新しいデータ) か, どちらかになる

    Parameters
    ----------
    root: Path
        読むディレクトリ
    options: dict
        読み込みの設定 (folders, input, target)
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    paths: list[Path]
        場所 (学習用とテスト用や条件のフォルダの下に組を置けるように, 画像と同じ深
        さまで探す)
    """
    paths = array_paths(root, IMAGE_LEVELS, (
        options.get("input"), options.get("target")
    ))
    places = [path.relative_to(root).as_posix() for path in paths]
    if npz_groups(places) or not any(
        path.suffix.lower() == NPZ_SUFFIX for path in paths
    ):
        return paths
    found = readings(root, places, options, base)
    if not found or is_series(found[0].names):
        paths = array_paths(root, IMAGE_LEVELS, each=True)

    return paths


def name_ways(places: list[str], options: dict) -> list[tuple[str, dict]]:
    """
    ファイルの場所の分け方を, 名前の違う所から探して並べる関数

    Parameters
    ----------
    places: list[str]
        読むディレクトリからの, 配列のファイルの場所
    options: dict
        読み込みの設定 (folders, input)

    Returns
    ----------
    ways: list[tuple[str, dict]]
        名前の違う所 (Parts の way) と, 残りの名前から種類ごとの場所への辞書
    """
    asked = options.get("input") or None
    packed = npz_ways(places)
    if packed is not None:
        return packed
    ways = divisions(places, chosen=options["folders"])
    if options["folders"] != "pair_folder" and not any(
        len(names_of(groups)) > 1 or asked in names_of(groups)
        for _, groups in ways
    ):
        ways = [("name", alone_groups(places))]
    for groups in [groups for way, groups in ways if way == "name"]:
        # 番号で件を分けるより, 端の言葉を種類とする方が多くの件になるなら替える
        least = full_count(groups, asked)
        words = [("name", held) for held in word_groups(places)
                 if full_count(held, asked) > least]
        if words:
            ways = [*(item for item in ways if item[0] != "name"), *words]
    if asked is not None and has_lone(places):
        # 1 件にしか無い種類も入れた分け方
        ways += [item for item in divisions(
            places, chosen=options["folders"], lone=True
        ) if item not in ways]

    return ways


def readings(
    root: Path, places: list[str], options: dict, base: Optional[Path],
    fixed: Optional[list[tuple[str, dict]]] = None
) -> list[Reading]:
    """
    種類として読める分け方を, 選ぶ順に並べる関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    places: list[str]
        読むディレクトリからの, 配列のファイルの場所
    options: dict
        読み込みの設定 (folders, input, target)
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)
    fixed: Optional[list[tuple[str, dict]]] = None
        決まっている分け方 (まとめた配列. None なら, 名前の違う所から探す)

    Returns
    ----------
    found: list[Reading]
        分け方 (無ければ空)
    """
    given = {"input": options.get("input") or None,
             "target": options.get("target") or None}
    fixed = fixed or npz_ways(places)
    ways = fixed or name_ways(places, options)
    found = []
    for way, groups in ways:
        # 設定で選んだ入力の種類があれば, 種類が 1 つでも, 相手の無い件が多くても
        # 種類の分け方とみる (推論に渡すデータには, 正解の配列が無い)
        names = names_of(groups)
        known = given["input"] in names or (
            fixed is not None and given["input"] is None
        )
        if not 2 - known <= len(names) or "" in names or fixed is None and (
            len(names) > KIND_LIMIT
            or any(name.lower() in SPLIT_NAMES for name in names)
        ):
            continue
        # 名前で選ぶ前に, 混ざったファイルと, 横に置いた座標を外す
        met = met_names(groups, names, given)
        if len(met) < len(names):
            names = met
            groups = {key: {name: place for name, place in held.items()
                            if name in met} for key, held in groups.items()}

        # まとめた配列の 1 件に 1 つの値は, 分ける前に除いてある
        values = [] if way == STACKED_WAY else [
            name for name in names if name != given["input"] and all_values(
                root, [held.get(name) for held in groups.values()], base
            )
        ]

        # 入力か正解を設定で選んだデータは, 前と同じ読み方のままにする. ただし, 1 件
        # に 1 つの値は入力の組に入らないので, 正解だけを選んだときも, 座標だけから
        # 求める課題にしない. まとめた配列は, 比べる相手の件が同じファイルにある
        compared = way != STACKED_WAY and given["input"] is None and (
            given["target"] is None or len(values) > 0
        )
        main, target, same = varied_sides(
            root, groups, names, values, given, base, compared
        )
        if target is not None and target not in values:
            values = [name for name in values if name != main]
        owners = [held for held in groups.values() if main in held]
        met = {name for held in owners for name in held} | {main, target}
        if not {*names} <= met:
            # 入力の件と 1 つも組にならない名前は, 種類ではなく, 混ざったファイル
            names = [name for name in names if name in met]
            groups = {key: {name: place for name, place in held.items()
                            if name in met} for key, held in groups.items()}
        values = [name for name in values if name in names]
        others = [name for name in names if name not in (
            *values, main, *same
        )]
        if given["target"] is None and target is None and len(others) == 1:
            # 1 つの .npz と同じく, 残りが 1 つだけなら正解とみなす. 全ての件で同じ値
            # の配列は, 入力が違うのに同じ答えになるので選ばない
            if compared and is_same(
                root, placed_kind(groups, others[0]), base
            ) and not is_same(root, placed_kind(groups, main), base):
                same = (*same, others[0])
            else:
                target = others[0]

        # 相手のある件が半分に満たない分け方は, 組の置き方ではない
        joined = sum(len(held) > 1 for held in owners)
        used = {*common_names(groups, names, main)}
        full = sum(used <= {*held} for held in owners)
        whole = sum(len(held) == len(names) for held in owners)
        if not known and (not joined or 2 * joined < len(owners)):
            continue
        found.append(Reading(way, groups, names, main, target, (
            sum(name in names for name in given.values()),
            not is_series(names), has_forms(root, groups, names, base),
            # 横に置いた座標 (grid の x と y) だけの組を, 名前で先にしない
            2 * sum(map(len, owners)) >= len(places) and any(
                is_known(name, MAIN_WORDS + ANSWER_WORDS) for name in names
            )
        ), full, whole * len(names) == len(places), values, same))
    if given["input"] is not None:
        # 少しの件にしか無い種類 (送り忘れなど) を落とした分け方は選ばない
        found = [item for item in found if not any(
            {*item.names} < {*other.names} and joined_count(other.groups)
            for other in found
        )]
    found.sort(key=lambda item: (
        item.rank, item.full, joined_count(item.groups)
    ), reverse=True)

    return found


def met_names(groups: dict, names: list[str], given: dict) -> list[str]:
    """
    ほかの種類と同じ件に 1 度も無い種類を除いて, 種類の名前を返す関数

    計算の結果の横に座標のファイル (grid.npz の x と y) を 1 つ置いたデータで, 座標を
    名前だけで入力や正解に選ばないため

    Parameters
    ----------
    groups: dict
        残りの名前から, 種類ごとの場所への辞書
    names: list[str]
        種類の名前
    given: dict
        設定で選んだ種類 (input と target. 無ければ None)

    Returns
    ----------
    met: list[str]
        同じ件にある種類どうしをつないだまとまりのうち, 設定で選んだ種類のあるもの.
        選んでいなければ, ファイルが一番多いもの (同じ数なら全て). 選んだ正解がどの
        種類とも同じ件に無ければ, 全ての種類
    """
    unions = []
    for held in groups.values():
        joined = {*held}.union(*(item for item in unions if item & {*held}))
        unions = [item for item in unions if not item & joined] + [joined]
    chosen = {name for name in given.values() if name in names}
    counts = [sum(len(item & {*held}) for held in groups.values())
              for item in unions]
    met = {name for item, count in zip(unions, counts) for name in item
           if (item & chosen if chosen else count == max(counts))}
    if met == {given["target"]}:
        # 選んだ正解と組になる種類が無い. 理由は choose_kinds が伝える
        return names

    return [name for name in names if name in met]


def varied_sides(
    root: Path, groups: dict, names: list[str], values: list[str],
    given: dict, base: Optional[Path], compared: bool
) -> tuple[str, Optional[str], tuple[str, ...]]:
    """
    入力と正解にする種類を, 全ての件で同じ値のものを避けて選ぶ関数

    計算ごとに座標 (x と y など) も一緒に保存したデータで, 名前だけで座標を入力と正
    解に選ぶと, どの件も同じ問題になるため

    Parameters
    ----------
    root: Path
        読むディレクトリ
    groups: dict
        残りの名前から, 種類ごとの場所への辞書
    names: list[str]
        種類の名前
    values: list[str]
        そのうち, 1 件に 1 つの値だけの種類
    given: dict
        設定で選んだ種類 (input と target. 無ければ None)
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)
    compared: bool
        値を比べるか

    Returns
    ----------
    sides: tuple[str, Optional[str], tuple[str, ...]]
        入力の種類, 正解の種類 (決まらなければ None), 避けた種類. 避けると 1 件に 1
        つの値しか残らないなら, 名前だけで選ぶ
    """
    first = named_sides(groups, names, values, given)
    known = {
        name: is_same(root, placed_kind(groups, name), base)
        for name in first if compared and name is not None
    }
    if not any(known.values()):
        return *first, ()

    # 1 つ見つかれば, 残りの種類も調べる (x と y のほかに z や t もあることが多い)
    known |= {name: is_same(root, placed_kind(groups, name), base)
              for name in names if name not in known}
    same = tuple(name for name in names
                 if known[name] and name != given["target"])
    left = [name for name in names if name not in same]
    if {*left} <= {*values} or {*left} == {given["target"]}:
        # 入力にできる配列が残らない
        return *first, ()
    sides = *named_sides(groups, left, [
        name for name in values if name in left
    ], given), same

    return sides


def placed_kind(groups: dict, name: str) -> list[str]:
    """
    1 つの種類の配列の, 件ごとの場所を返す関数

    Parameters
    ----------
    groups: dict
        残りの名前から, 種類ごとの場所への辞書
    name: str
        種類の名前

    Returns
    ----------
    places: list[str]
        読むディレクトリからの場所 (無い件は飛ばす)
    """
    places = [held[name] for held in groups.values() if name in held]

    return places


def named_sides(
    groups: dict, names: list[str], values: list[str], given: dict
) -> tuple[str, Optional[str]]:
    """
    入力と正解にする種類を, 設定, 名前の順に選ぶ関数

    Parameters
    ----------
    groups: dict
        残りの名前から, 種類ごとの場所への辞書
    names: list[str]
        選べる種類の名前
    values: list[str]
        そのうち, 1 件に 1 つの値だけの種類
    given: dict
        設定で選んだ種類 (input と target. 無ければ None)

    Returns
    ----------
    sides: tuple[str, Optional[str]]
        入力の種類と, 正解の種類 (決まらなければ None)
    """
    target = given["target"]
    if target is None:
        target = pick_named(names, (
            *answer_names(names), *TARGET_FOLDERS
        )) or pick_named(values, SINGLE_NAMES)
        if target is not None and target == given["input"]:
            target = None
    target = target if target in names else None

    # 入力は配列から選ぶ. 正解の配列のほかに値しか無ければ, 条件の数 1 つから場を予
    # 測する課題とみて, その値を長さ 1 の配列として入力にする
    arrays = [name for name in names if name not in (*values, target)]
    rest = arrays or [name for name in names if name != target]
    if not rest:
        # 名前が y でも, ほかに何も無ければ予測する相手でなく入力
        target, rest = None, names
    main = given["input"] if given["input"] in rest else (
        common_main(groups, rest)
    )

    return main, target


def is_same(root: Path, places: list[str], base: Optional[Path]) -> bool:
    """
    1 つの種類の配列が, 座標のように全ての件で同じ値かを調べる関数

    不良のまれな写真のマスクや正解のように, 何件かだけが違うものを座標とみなさないよ
    うに, 全ての件を比べる. 始めの値が全て 0 の配列のように, 中の値が 1 つだけのもの
    も座標とみなさない. NaN のある配列も, この後の読み込みが直し方を伝えられるように
    同じとみなさない

    Parameters
    ----------
    root: Path
        読むディレクトリ
    places: list[str]
        読むディレクトリからの, 件ごとの場所
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    same: bool
        同じ値か (比べる件が無いか, 数でないか, 2 つ以上の値が全て等しいか, 読めなけれ
        ば False. 読めない理由は, この後の読み込みが伝える)
    """
    if len(places) < 2:
        return False
    # 先に散らした何件かを比べ, 同じときだけ残りの全ての件を比べる
    spots = sorted({round(part * (len(places) - 1) / (SAME_ITEMS - 1))
                    for part in range(SAME_ITEMS)})
    ordered = [places[spot] for spot in spots] + [
        place for index, place in enumerate(places) if index not in spots
    ]
    first = None
    try:
        for index, place in enumerate(ordered):
            held = load_array(check_inside(base, root / place, place),
                              "r" if index < len(spots) else None)
            first = held if first is None else first
            if held.dtype.kind not in "biufc" or held.shape != first.shape:
                return False
            if index == 0 and held.size > 1 and (held == held.flat[0]).all():
                return False
            # 違う配列の多くは, 一部の値だけで分かる
            parts = np.linspace(0, max(held.size - 1, 0), min(
                held.size, SPREAD_VALUES
            )).astype(np.int64)
            if not np.array_equal(held.flat[parts], first.flat[parts]):
                return False
            if not np.array_equal(held, first):
                return False
    except (OSError, ValueError, EOFError):
        return False

    return True


def common_main(groups: dict, names: list[str]) -> str:
    """
    入力にする種類を, 名前と, ある件の数から選ぶ関数

    混ざった配列の名前が先頭に来ても, それを入力にして, 残りの件を捨てないため

    Parameters
    ----------
    groups: dict
        残りの名前から, 種類ごとの場所への辞書
    names: list[str]
        正解を除いた種類の名前

    Returns
    ----------
    main: str
        入力によく使う名前. 無ければ, 一番多い種類の 4 分の 3 以上の件にある名前の
        先頭 (何件かのファイルが足りないだけなら, 名前の順のまま). どちらも,
        next_obs や temperature_end のような後の時刻の側は, ほかに無いときだけ選ぶ
    """
    main = main_part(front_names(names))
    if is_known(main, MAIN_WORDS):
        return main
    counts = {name: sum(name in held for held in groups.values())
              for name in names}
    most = max(counts.values())
    main = main_part(front_names(
        [name for name in names if 4 * counts[name] >= 3 * most]
    ))

    return main


def common_names(groups: dict, names: list[str], main: str) -> list[str]:
    """
    半分より少ない件にしか無い種類を除いて, 種類の名前を返す関数

    1 つだけ混ざった関係の無い配列のために, 種類のそろう件が無いとみなさないため.
    書き出すときも, 選ぶまで使わない (paired.is_sparse)

    Parameters
    ----------
    groups: dict
        残りの名前から, 種類ごとの場所への辞書
    names: list[str]
        全ての種類の名前
    main: str
        入力にする種類

    Returns
    ----------
    common: list[str]
        残した名前 (入力のほかに 1 つも残らなければ, 組の置き方とは言えないので,
        全ての名前)
    """
    owners = [held for held in groups.values() if main in held]
    kept = [
        name for name in names
        if 2 * sum(name in held for held in owners) >= len(owners)
    ]
    common = kept if len(kept) > 1 else names

    return common


def names_of(groups: dict) -> list[str]:
    """
    分け方の, 違う所の名前を並べる関数

    Parameters
    ----------
    groups: dict
        残りの名前から, 名前ごとの場所への辞書 (divisions)

    Returns
    ----------
    names: list[str]
        名前 (番号の順)
    """
    names = sorted({name for held in groups.values() for name in held},
                   key=natural_key)

    return names


def kind_form(
    root: Path, place: str, base: Optional[Path]
) -> tuple[tuple, bool]:
    """
    .npy の形と, 複素数の配列かを, 中身を読まずに調べる関数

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
    form: tuple[tuple, bool]
        形と, 複素数か (読めなければ () と False)
    """
    shape, dtype, _ = array_form(root, place, base)
    form = (shape, dtype is not None and dtype.kind == "c")

    return form


def has_forms(
    root: Path, groups: dict, names: list[str], base: Optional[Path]
) -> bool:
    """
    同じ種類の配列の形と, 複素数か実数かが, 件どうしでそろっているかを調べる関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    groups: dict
        残りの名前から, 種類ごとの場所への辞書
    names: list[str]
        種類の名前
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    even: bool
        最初の何件かで, どの種類も形と, 複素数か実数かが 1 通りなら True
    """
    chosen = list(groups.values())[:SPREAD_ITEMS]
    even = all(
        len({kind_form(root, held[name], base)
             for held in chosen if name in held}) < 2 for name in names
    )

    return even


def value_spread(root: Path, reading: Reading, base: Optional[Path]) -> float:
    """
    同じ件の中で, 種類どうしの値の大きさがどれだけ違うかを調べる関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    reading: Reading
        分け方
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    spread: float
        大きさ (2 乗の平均の平方根) の常用対数の, 一番大きい種類と一番小さい種
        類の差. 調べた件の真ん中の値 (比べられなければ 0)
    """
    names = common_names(
        reading.groups, reading.names, reading.main
    )[:SPREAD_KINDS]
    whole = [held for held in reading.groups.values()
             if all(name in held for name in names)]
    gaps = []
    for held in whole[::max(1, len(whole) // SPREAD_ITEMS)][:SPREAD_ITEMS]:
        sizes = [value_size(root, held[name], base) for name in names]
        known = [math.log10(size) for size in sizes if size > 0]
        gaps.append(max(known) - min(known) if len(known) > 1 else 0.0)
    spread = median(gaps) if gaps else 0.0

    return spread


def value_size(root: Path, place: str, base: Optional[Path]) -> float:
    """
    配列の値の大きさを, 一部の値から調べる関数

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
    size: float
        2 乗の平均の平方根 (読めないか, 数でなければ 0. 理由は, この後の読み込み
        が伝える)
    """
    try:
        held = load_array(check_inside(base, root / place, place), "r")
        if held.dtype.kind not in "biufc" or not held.size:
            return 0.0
        spots = np.linspace(0, held.size - 1,
                            min(held.size, SPREAD_VALUES)).astype(np.int64)
        values = np.abs(np.asarray(held.flat[spots])).astype(np.float64)
    except (OSError, ValueError, EOFError):
        return 0.0
    size = float(np.sqrt(np.mean(values ** 2)))
    size = size if math.isfinite(size) else 0.0

    return size


def item_names(kinds: Kinds) -> list[str]:
    """
    件の名前を, 入力のファイルの場所から種類の名前を除いて作る関数

    Parameters
    ----------
    kinds: Kinds
        種類の分け方

    Returns
    ----------
    names: list[str]
        件ごとの名前 (種類ごとのフォルダなら, そのフォルダを除いた場所. 計算ごと
        のフォルダなら, そのフォルダの場所. どちらも拡張子は除く)
    """
    main, way = kinds.parts.main, kinds.parts.way
    names = []
    for place in kinds.parts.places:
        item = item_place(place)
        path = PurePosixPath(item).with_suffix("")
        if item != place:
            names.append(path.as_posix())
            continue
        folders = list(path.parts[:-1])
        if way == "folder" and main in folders:
            folders.remove(main)
        names.append("/".join(
            folders if way == "inside" else [*folders, path.name]
        ))

    return names


def time_form(
    forms: dict[str, tuple], root: Path, place: str, base: Optional[Path]
) -> tuple[tuple, Any, Optional[str]]:
    """
    時刻ごとに分けた配列の, 1 件の形と型を返す関数 (describe_group に渡す)

    Parameters
    ----------
    forms: dict[str, tuple]
        ファイルの場所から array_form の結果 (読んだものを足す)
    root: Path
        読むディレクトリ
    place: str
        場所 (時刻ごとに分けたものは「ファイル[時刻の番号]」の形)
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    form: tuple[tuple, Any, Optional[str]]
        形, 型, 使えない理由 (使えれば None)
    """
    packed = STACKED_PLACE.fullmatch(place)
    file = place if packed is None else packed[1]
    if file not in forms:
        forms[file] = array_form(root, file, base)
    shape, dtype, reason = forms[file]
    form = (shape if packed is None else shape[1:], dtype, reason)

    return form


def fitted_form(
    form: tuple[tuple, Any, Optional[str]], plan: Optional[dict]
) -> tuple[tuple, Any, Optional[str]]:
    """
    配列の形を, 長さをそろえた後の形にする関数

    Parameters
    ----------
    form: tuple[tuple, Any, Optional[str]]
        time_form の結果
    plan: Optional[dict]
        そろえ方 (None ならそろえない)

    Returns
    ----------
    fitted: tuple[tuple, Any, Optional[str]]
        形, 型, 使えない理由 (使えない配列は元のまま)
    """
    from ml_eda.lengths import fitted_shape

    shape, dtype, reason = form
    if plan is None or reason is not None or len(shape) <= plan["axis"]:
        return form
    fitted = (fitted_shape(shape, plan["axis"], plan["length"]), dtype, None)

    return fitted


def in_times(
    forms: dict[str, tuple], root: Path, files: list[Optional[str]],
    counts: list[int], frame: tuple, base: Optional[Path]
) -> bool:
    """
    入力を時刻ごとに分けたときに, 相手の配列も時刻ごとに分けるかを返す関数

    Parameters
    ----------
    forms: dict[str, tuple]
        ファイルの場所から array_form の結果 (読んだものを足す)
    root: Path
        読むディレクトリ
    files: list[Optional[str]]
        計算ごとの相手の場所 (無い計算は None)
    counts: list[int]
        計算ごとの時刻の数
    frame: tuple
        入力の 1 つの時刻の形
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    timed: bool
        どの計算でも先頭の軸の長さが時刻の数と同じなら True. 入力の 1 つの時刻
        と同じ形の配列 (部品の形など, 時刻で変わらない場) では False
    """
    shapes = [(time_form(forms, root, file, base)[0], count)
              for file, count in zip(files, counts) if file is not None]
    timed = bool(shapes) and all(
        shape[:1] == (count,) and shape != frame for shape, count in shapes
    )

    return timed


def attach_kinds(
    frame: pd.DataFrame, root: Path, kinds: Kinds,
    counts: Optional[list[int]], shape: tuple, base: Optional[Path],
    forms: Optional[dict[str, tuple]] = None,
    plans: Optional[dict[str, Optional[dict]]] = None
) -> tuple[pd.DataFrame, dict]:
    """
    入力と正解のほかの種類の配列を, 組の配列の列として足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        件の行 (列 path を持つ)
    root: Path
        読むディレクトリ
    kinds: Kinds
        種類の分け方
    counts: Optional[list[int]]
        時刻ごとに分けたときの, ファイルごとの時刻の数 (分けなければ None)
    shape: tuple
        入力の 1 件の形 (元の軸の並び)
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)
    forms: Optional[dict[str, tuple]] = None
        ファイルの場所から, 読み終えた array_form の結果 (None なら新しく読む)
    plans: Optional[dict[str, Optional[dict]]] = None
        種類の名前から, 長さのそろえ方 (lengths の plan_lengths の結果)

    Returns
    ----------
    attached: tuple[pd.DataFrame, dict]
        列を足した行と, 読み込みの記録に足すもの. paired_arrays (describe_group
        の記録に main (入力の種類の名前) を足したもの) と, array_kinds (分け方の
        記録. way, main, names, target, items (件の数), 正解の配列の無い件と例,
        入力の無い正解の数と例, 組に入らないファイルの数と例, もう一方の分け方の
        rival. その doubt は, 件の多さだけで選んだか. packed は, 種類の名前が .npz の
        中の配列の名前か. values は, 1 件に 1 つの値なので表の列にした種類の
        value_record の並び)
    """
    parts, items = kinds.parts, frame["path"].tolist()
    stacked = parts.way == STACKED_WAY
    lengths = counts or [1] * len(parts.places)
    taken, used = {*frame.columns, "label"}, set()
    forms = {} if forms is None else forms
    frame, records, values = frame.copy(), [], []
    for name in parts.others:
        files = [held.get(name) for held in parts.places.values()]
        timed = counts is not None and (stacked or in_times(
            forms, root, files, lengths, shape, base
        ))
        single = name in kinds.values
        if single or timed and not stacked and all_values(
            root, files, base, lengths
        ):
            # 1 つの .npz と同じく, 1 件に 1 つの値は表の列にする
            held = Values(files, lengths, not single)
            column = free_column(name, {*frame.columns})
            taken.add(column)
            frame[column] = read_values(root, held)
            values.append(value_record(
                name, column, held, [*parts.places], parts.extra.get(name, [])
            ))
            continue
        spots = [
            None if file is None else f"{file}[{index}]" if timed else file
            for file, length in zip(files, lengths) for index in range(length)
        ]
        group = Group(
            free_column(name, taken), name,
            ARRAY_WAY if stacked else parts.way, spots,
            parts.extra.get(name, [])
        )
        plan = (plans or {}).get(name)
        found, record = describe_group(
            root, items, group, material_name(group.column, used, PAIR_NAME),
            base, lambda *where, plan=plan: fitted_form(
                time_form(forms, *where), plan
            )
        )
        frame[group.column] = pd.Series(found, dtype=object)
        records.append({**record, "main": parts.main})
    lost = [
        f"{place}[{index}]" if stacked else place for place, truth, length
        in zip(parts.places, kinds.truths, lengths) if truth is None
        for index in range(length if stacked else 1)
    ] if kinds.target is not None else []
    extra = parts.extra.get(kinds.target, [])
    rival = None if kinds.rival is None else {
        "way": kinds.rival.way, "names": kinds.rival.names,
        "main": kinds.rival.main, "items": kinds.rival.full,
        "doubt": kinds.doubt,
    }
    source = {
        "paired_arrays": records,
        "array_kinds": {
            "way": parts.way, "main": parts.main, "names": kinds.names,
            "target": kinds.target,
            "items": len(items if stacked else parts.places),
            "missing": len(lost), "missing_examples": lost[:EXAMPLES],
            "extra": len(extra), "extra_examples": extra[:EXAMPLES],
            "outside": len(parts.outside),
            "outside_examples": parts.outside[:EXAMPLES], "rival": rival,
            "packed": bool(npz_groups([*parts.places])), "values": values,
        },
    }
    if kinds.same:
        source["array_kinds"]["same"] = [*kinds.same]

    return frame, source


def way_text(way: str, names: list[str]) -> str:
    """
    種類の名前がどこに書いてあるかの文を返す関数

    Parameters
    ----------
    way: str
        名前の違う所 (Parts の way)
    names: list[str]
        種類の名前

    Returns
    ----------
    text: str
        「フォルダの名前 (force、heat) を配列の種類」の形の文
    """
    where = {"folder": "フォルダの名前", ARRAY_WAY: "ファイルの中の配列の名前"}
    text = f"{where.get(way, 'ファイルの名前')} ({named(names)}) を配列の種類"

    return text


def pair_text(item: dict) -> str:
    """
    組の配列の, 種類と形の文を返す関数

    Parameters
    ----------
    item: dict
        paired_arrays の 1 つ

    Returns
    ----------
    text: str
        「heat (24 x 24)」の形の文 (学習のコードでの名前が違えば, その名前も)
    """
    shape = " x ".join(map(str, item["shape"]))
    other = "" if item["name"] == item["place"] else (
        f"。コードでの名前は {item['name']}"
    )
    text = f"{item['place']} ({shape}{other})"

    return text


def kinds_findings(source: dict, count: int) -> list[dict]:
    """
    組として読んだ配列の, 読み方と足りない件の気付きを返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)
    count: int
        読んだ件の数

    Returns
    ----------
    findings: list[dict]
        array_kinds (読み方), array_kinds_swapped (種類と件を入れ替えても読める),
        stacked_unsure (まとめた配列とみなしたファイルが, 1 件ずつのこともある),
        paired_missing などの気付き (組として読んでいなければ空)
    """
    record = source.get("array_kinds")
    if record is None:
        return []
    main, target = record["main"], record["target"]
    pairs = source.get("paired_arrays") or []
    values = {item["column"]: item["place"]
              for item in record.get("values") or []}
    single = (source.get("array_choice") or {}).get("single")
    answer = target or values.pop(single, single)
    answer = f"、正解は {answer}" if answer else ""
    rest = "" if not record.get("same") else (
        f"{'、'.join(record['same'])} は、調べた全ての件で同じ値なので、座標など、全"
        "ての件に共通の配列とみなして、入力にも正解にも選んでいません。"
    )
    rest += (
        f"{'、'.join(map(pair_text, pairs))} は、書き出しの材料に選ぶと、入力と"
        "一緒に学習のコードに届きます。"
    ) if pairs else ""
    rest += (
        f"{named([*values.values()])} は 1 件に 1 つの値なので、表の列にしまし"
        "た。"
    ) if values else ""
    joined = "先頭の軸の番号が同じもの" if (
        record["way"] in (ARRAY_WAY, STACKED_WAY)
    ) else "残りの名前が同じもの"
    stacked, packed = record["way"] == STACKED_WAY, record.get("packed")
    kinds = way_text(ARRAY_WAY if packed else record["way"], record["names"])
    unit = "1 回の計算" if (
        (source.get("array_choice") or {}).get("frames")
    ) else "1 件"
    read = f"1 つの .npz を {unit}とし、{kinds}とみなして" if (
        packed and not stacked
    ) else f"{kinds}とみなし、{joined}を 1 件にまとめて"
    findings = [array_finding("info", "array_kinds", (
        f"{read}、{count:,} 件として読みました。入力は {main}"
        f"{answer} です。{rest}入力と正解が違う場合は、読み込みの設定の「"
        f"{OPTION_NAMES['input']}」と「{OPTION_NAMES['target']}」で選び直して"
        "ください。"
    ))]
    if stacked and is_unsure(source):
        # 件が 2 つか 3 つだけのデータは学習に使えないので, 強くは疑わない
        files = len(record["names"])
        findings.append(array_finding(
            "warning" if files > 3 else "info", "stacked_unsure",
            f"{named(record['names'])} は先頭の軸の長さがそろっているので、全ての"
            f"件をまとめた配列とみなして {count:,} 件としました。残りの軸の長さは"
            "ファイルごとに違うので、長さの違うスペクトログラムのように、1 つのフ"
            f"ァイルが 1 件 (全部で {files:,} 件) のことも考えられます。その場合は"
            f"、読み込みの設定「{OPTION_NAMES['folders']}」を「"
            f"{FOLDER_WAYS['class']}」にすると、長さをそろえて読めます。まとめた配"
            f"列で合っていれば、「{STACKED_NAME}」を選ぶと、この注意は出なくなりま"
            "す。"
        ))
    if record["rival"] is not None:
        findings.append(array_finding(
            "warning" if record["rival"]["doubt"] else "info",
            "array_kinds_swapped", swapped_message(record)
        ))
    findings += [
        array_finding("warning", code, message, [item["column"]])
        for item in pairs
        for code, message in group_warnings(item, f"{main} の配列")
    ]
    for item in record.get("values") or []:
        if item["missing"]:
            findings.append(array_finding("warning", "paired_missing", (
                f"{main} の配列 {item['missing']:,} 個に、組になる {item['place']} "
                f"がありません (例: {'、'.join(item['missing_examples'])})。"
                f"{KEEP_ROWS.format(column=item['column'])}"
            ), [item["column"]]))
        if item["extra"]:
            findings.append(array_finding("warning", "paired_extra", (
                f"{item['place']} のうち {item['extra']:,} 個は、組になる {main} の"
                f"配列が無いので使いません (例: {'、'.join(item['extra_examples'])})。"
            ), [item["column"]]))
    if record["missing"]:
        findings.append(array_finding("warning", "paired_missing", (
            f"{main} の配列 {record['missing']:,} 件に、正解にした配列 {target} "
            f"がありません (例: {'、'.join(record['missing_examples'])})。"
            f"{KEEP_ROWS.format(column='target')}"
        ), ["target"]))
    if record["extra"]:
        findings.append(array_finding("warning", "paired_extra", (
            f"正解にした配列 {target} のうち {record['extra']:,} 個は、組になる "
            f"{main} の配列が無いので使いません (例: "
            f"{'、'.join(record['extra_examples'])})。"
        ), ["target"]))
    if record["outside"]:
        why = "先頭の軸の長さが件の数と違う" if (
            record["way"] == STACKED_WAY
        ) else "組の置き方に合わない"
        findings.append(array_finding("warning", "unpaired_files", (
            f"配列 {record['outside']:,} 個は、{why}ので使っていません (例: "
            f"{'、'.join(record['outside_examples'])})。"
        )))

    return findings


def is_unsure(source: dict) -> bool:
    """
    読み方を選ばずにまとめた配列とみなしたファイルが, 1 件ずつのファイルのこともある
    かを返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source. まとめた配列として読んだもの)

    Returns
    ----------
    unsure: bool
        設定で読み方を選んでおらず, 名前と形から決められなければ True. 学習用とテス
        ト用に同じ名前で分けてあれば, まとめた配列と分かるので False
    """
    if (source.get("options") or {}).get("folders") or len(
        source["array_choice"]["stacked"]["splits"]
    ) > 1:
        return False
    record, sides = source["array_kinds"], source["arrays"]
    forms = {
        name: raw_shape(side) for name, side in (
            (record["main"], sides["input"]),
            (record["target"], sides["target"])
        ) if name is not None and side is not None
    } | {item["place"]: tuple(item["shape"])
         for item in source.get("paired_arrays") or []}
    unsure = uneven_items(forms)

    return unsure


def rival_option(way: str, rival: dict) -> dict[str, str]:
    """
    種類と件を入れ替えた, もう一方の読み方にする設定を返す関数

    Parameters
    ----------
    way: str
        今の読み方の, 名前の違う所 (Parts の way)
    rival: dict
        もう一方の読み方の way と main

    Returns
    ----------
    option: dict[str, str]
        設定の名前と値を 1 組. 名前の違う所がフォルダとファイルに分かれていれば
        folders, どちらもファイルの名前の中なら input
    """
    sides = [item == "folder" for item in (way, rival["way"])]
    option = {"input": rival["main"]} if sides[0] == sides[1] else {
        "folders": "pair_folder" if sides[1] else "pair_file"
    }

    return option


def swapped_message(record: dict) -> str:
    """
    種類と件を取り違えているかもしれないことと, 直し方の文を作る関数

    Parameters
    ----------
    record: dict
        attach_kinds の array_kinds (rival を持つ)

    Returns
    ----------
    message: str
        画面の文
    """
    rival = record["rival"]
    ((option, value),) = rival_option(record["way"], rival).items()
    fix = f"「{OPTION_NAMES[option]}」を「{FOLDER_WAYS.get(value, value)}」"
    message = (
        f"{named(record['names'])} は、配列の種類の名前ですか。1 回ごとの計算や"
        "条件の名前なら、種類と件を取り違えて読んでいます。その場合は、読み込みの"
        f"設定の{fix}にしてください。{named(rival['names'])} を配列の種類とし、"
        f"{rival['items']:,} 件として読み直します。"
    )

    return message


def placed_names(root: Path) -> Optional[list[str]]:
    """
    組を選ばなくても, 入力と正解として読むフォルダの名前を返す関数

    Parameters
    ----------
    root: Path
        ディレクトリ

    Returns
    ----------
    names: Optional[list[str]]
        inputs と targets などのフォルダの名前 (無いものは除く. どちらも無ければ
        空. 学習用とテスト用のフォルダの下にあるもの (train/inputs など) も数え
        る). 正解の表の列で配列の場所を決めていれば None (表を読めないときも
        None. 理由は, この後の読み込みが伝える)
    """
    table = root / METADATA_TABLE
    try:
        columns = place_columns(
            read_metadata(table, "array")
        ) if table.is_file() else []
    except (OSError, ValueError):
        return None
    if columns:
        return None
    sides = side_folders(root)
    names = [name for name in sides if folder_files(root, name)]
    if sides[0] not in names:
        # 学習用とテスト用のフォルダの下に分けた置き方
        divided = split_sides(root)
        names = [] if divided is None else [*divided[2]]

    return names


def guess_packed(path: Path) -> Optional[dict]:
    """
    1 つの .npz に, 1 件に使える配列が 3 つ以上あるかを調べる関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    guess: Optional[dict]
        guess_kinds の結果と同じ形 (.npz でないか, 読めないか, 入力と正解のほかに
        1 件ごとの配列が無ければ None)
    """
    if path.suffix.lower() != ".npz":
        return None
    try:
        headers = file_headers(path)
        plain, chosen = [
            choose_arrays(headers, {"extra": extra}, path.name)
            for extra in (False, True)
        ]
    except (zipfile.BadZipFile, ValueError, OSError, EOFError):
        return None
    names = extra_names(chosen)
    if not names:
        return None
    main, target = chosen["input"], chosen["target"]
    count = headers[main][0][0]
    used = [name for name in (
        plain["input"], plain["target"] or plain["single"]
    ) if name]
    guess = {
        "files": 1, "clear": len(used) < 2,
        "plain": {"names": used, "items": count},
        "readings": [{
            "names": [name for name in (main, *names, target) if name],
            "main": main, "target": target, "items": count,
            "options": {EXTRA_OPTION: True},
        }],
    }

    return guess


def guess_kinds(path: Union[str, Path]) -> Optional[dict]:
    """
    配列のデータの 1 件に, 2 種類以上の配列がそろうように見えるかを, 読み込む前に
    調べる関数

    Parameters
    ----------
    path: Union[str, Path]
        ディレクトリか, .npz のファイル

    Returns
    ----------
    guess: Optional[dict]
        files (配列のファイルの数. フォルダを何も選ばずに読むときの件の数),
        clear (配列の種類と見てよいか. 入力や正解によく使う名前があるか, 種類ど
        うしで形, 値の大きさ, 複素数か実数かのどれかが違えば True. 件ごとに長さの
        違う同じ形の配列のフォルダは, 1 件の中で長さが対応すれば True
        (shares_lengths). クラスごとのフォルダのように, どちらとも決まらなければ
        False. 何も選ばなくても入力と正解の両方が決まるときも, 残りの配列は座標の
        格子などかもしれないので False), readings
        (読み方. 一番もっともらしいものと, 種類と件を入れ替えても読めればもう一方.
        それぞれ names, main, target, items (件の数) と, その読み方にする読み込み
        の設定 options. 1 件ずつのファイルのフォルダでは, 1 件に 1 つの値なので表
        の列になる種類の values も). 何も選ばなくても入力と正解を決めて読むデータ
        (inputs と targets のフォルダか .npz) では, そのときに使う配列の names と,
        件の数の items を持つ plain も付ける. 全ての件をまとめた配列のフォルダも
        同じ形で返し, 何も選ばなくてもそう読むなら, plain の names は全ての配列に
        なる. 1 件を 1 つの .npz に入れて並べたフォルダも同じ. まとめた配列が, 長さ
        の違うスペクトログラムのような 1 件ずつのファイルのことも考えられれば,
        unsure (True) も付ける. 1 件に 2 種類以上がそろう形でないか, 名前が番号だけ
        の違いか, 種類の足りない件があって clear でないか, 何も選ばなくても入力と
        正解の 2 つだけを使うなら None
    """
    root = Path(path).absolute()
    if not root.is_dir():
        return guess_packed(root)
    placed = placed_names(root)
    if placed is None:
        return None
    files = array_paths(root, IMAGE_LEVELS)
    places = [file.relative_to(root).as_posix() for file in files]
    options, base = {"folders": "pair"}, link_base(root, {})
    stacked = with_stacked(root, {}) != {}
    if not stacked and with_items(root, {}) != {}:
        return guess_items(root, places, base)
    if stacked or not placed and even_counts(root, places, base):
        return guess_stacked(root, places, base, stacked)
    found = readings(root, places, options, base) if places else []
    if not found or found[0].full < 2 or is_series(found[0].names) or (
        found[0].main in found[0].values
    ):
        # 軸が 2 つの配列 (件数 x 長さの波形など) は, 1 件ずつのファイルの形でもある
        # ので, 名前から組が見つからないときだけ, まとめた配列かを調べる
        guess = guess_stacked(root, places, base, False) if (
            not placed and even_counts(root, places, base, 2)
        ) else None
        return guess
    kinds = choose_kinds(root, places, options, base, found=found)
    best = next(item for item in found if item.names == kinds.names)
    if placed and not {*placed} < {*best.names}:
        return None
    held = max(best.groups.values(), key=len)
    forms = [kind_form(root, place, base) for place in held.values()]

    # 1 件だけ間違えて複素数で保存したときに, クラスを種類とみなさない
    marks = {mark for _, mark in forms} if best.rank[2] else set()
    # 種類の名前がファイルの名前にあれば (1 件ごとのフォルダなど), 長さが対応しなくて
    # も, 1 件に集めた配列らしい
    shared = shares_lengths(root, best, base)
    apart = shared if shared or shared is False and best.way == "folder" else (
        len({shape for shape, _ in forms}) > 1
    )
    clear = not kinds.doubt and (
        best.rank[-1] or apart or len(marks) > 1
        or value_spread(root, best, base) >= CLEAR_SPREAD
    )
    if not best.whole and not clear:
        return None
    shown = [(best, options)] + ([] if kinds.rival is None or placed else [
        (kinds.rival, {**options, **rival_option(best.way, {
            "way": kinds.rival.way, "main": kinds.rival.main
        })})
    ])
    guess = {"files": len(files), "clear": clear, "readings": [
        {"names": item.names, "main": item.main, "target": item.target,
         "items": item.full, "values": item.values,
         "options": {**chosen, **varied_options(item)}}
        for item, chosen in shown
    ]}
    if placed:
        count = len(folder_files(root, placed[0]) or split_sides(root)[0])
        guess |= {"clear": clear and len(placed) < 2,
                  "plain": {"names": placed, "items": count}}

    return guess


def shares_lengths(
    root: Path, reading: Reading, base: Optional[Path]
) -> Optional[bool]:
    """
    件ごとに長さの違う同じ形の配列で, 1 件の中の長さが対応しているかを返す関数

    音の特徴と口の動きのように, 1 件に一緒に使う配列は, 長さがそろうか, 一緒に変わる
    ことが多い. 話し声と音楽のように, 別々に録ったクラスのフォルダでは, 同じ番号のフ
    ァイルでも長さは関係しない

    Parameters
    ----------
    root: Path
        読むディレクトリ
    reading: Reading
        種類の分け方
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    shared: Optional[bool]
        同じ間隔で選んだ件と種類で, 半分以上の種類に, 長さの対応する種類
        (follows_length) があれば True. 長さの違う軸が 1 つだけで残りの形が同じ配列
        でないか, いつも同じ長さの種類があって, 残りの種類の長さがそれと違えば None
    """
    from ml_eda.lengths import varied_axes

    groups = [group for group in reading.groups.values()
              if {*reading.names} <= {*group}]
    groups = groups[::math.ceil(len(groups) / SHARED_ITEMS) or 1]
    names = reading.names[::math.ceil(len(reading.names) / SHARED_KINDS)]
    first = [kind_form(root, group[name], base)[0]
             for group in groups[:1] for name in reading.names]
    kinds = [[kind_form(root, group[name], base)[0] for group in groups]
             for name in names]
    axes = varied_axes([*first, *(shape for kind in kinds for shape in kind)])
    if axes is None or len(axes) != 1:
        return None
    lengths = np.array(kinds)[..., axes[0]]
    fixed = lengths[np.ptp(lengths, axis=1) == 0, :1]
    if (fixed != np.median(lengths, axis=1)).any():
        return None
    linked = {
        place for pair in combinations(range(len(names)), 2)
        if follows_length(*lengths[[*pair]]) for place in pair
    }
    shared = 2 * len(linked) >= len(names)

    return shared


def follows_length(one: np.ndarray, other: np.ndarray) -> bool:
    """
    2 つの種類の長さが, 件どうしで対応しているかを返す関数

    ほとんどの件が同じ長さのデータ (1 秒に切った音など) では, 関係の無い件どうしでも
    長さがそろう. 別の件と比べたときにそろう割合を求めて, その分を除く

    Parameters
    ----------
    one: np.ndarray
        1 つ目の種類の, 件ごとの長さ
    other: np.ndarray
        2 つ目の種類の, 同じ件の長さ

    Returns
    ----------
    follows: bool
        長さがそろうか比が決まっている件の割合が, 偶然の分を除いて SHARED_PART 以上
        か, 長さの順がよく合えば (same_order) True
    """
    ratio = np.median(other / np.maximum(one, 1))
    pairs = [(match.diagonal().mean(), match.mean()) for match in (
        one[:, None] == other,
        np.isclose(one[:, None] * ratio, other, **SHARED_SLACK)
    )]
    follows = same_order(one, other) or any(
        chance < 1 and held - chance >= SHARED_PART * (1 - chance)
        for held, chance in pairs
    )

    return follows


def same_order(one: np.ndarray, other: np.ndarray) -> bool:
    """
    2 つの種類の長さの順が, 偶然とは言えないほど合っているかを返す関数

    Parameters
    ----------
    one: np.ndarray
        1 つ目の種類の, 件ごとの長さ
    other: np.ndarray
        2 つ目の種類の, 同じ件の長さ

    Returns
    ----------
    same: bool
        順位の相関が下限以上なら True. 下限は件が少ないほど高い. 3 件以下か, 同じ長
        さが半分を超えて, 順が決まらなければ False
    """
    count = len(one)
    often = max(np.unique(sizes, return_counts=True)[1].max()
                for sizes in (one, other))
    if count < 4 or 2 * often > count:
        return False
    ranks = [pd.Series(sizes).rank() for sizes in (one, other)]
    least = math.tanh(SHARED_CHANCE / math.sqrt(count - 3))
    same = bool(np.corrcoef(ranks)[0, 1] >= max(SHARED_ORDER, least))

    return same


def varied_options(reading: Reading) -> dict[str, str]:
    """
    全ての件で同じ値の配列を避けて入力と正解を決めた読み方の, その名前を選ぶ設定を返
    す関数

    入力か正解の片方だけを後で選び直しても, もう片方が座標に戻らないようにするため

    Parameters
    ----------
    reading: Reading
        分け方

    Returns
    ----------
    options: dict[str, str]
        input と target (同じ値の配列が無いか, 正解が決まらなければ空)
    """
    options = {} if not reading.same or reading.target is None else {
        "input": reading.main, "target": reading.target
    }

    return options


def guess_items(
    root: Path, places: list[str], base: Optional[Path]
) -> Optional[dict]:
    """
    1 件を 1 つの .npz に入れて並べたフォルダの, 1 件に使う配列を調べる関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    places: list[str]
        読むディレクトリからの, 配列の場所
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    guess: Optional[dict]
        guess_kinds の結果と同じ形. 何も選ばなくても同じ配列を組として読むので,
        plain も同じ配列にする (読めないか, 件か配列が 1 つだけか, 正解が名前から決
        まり, 配列が入力と正解だけなら None)
    """
    options = {"folders": "pair"}
    found = readings(root, places, options, base)
    try:
        kinds = choose_kinds(root, places, options, base, found=found)
    except ValueError:
        return None
    best = next(item for item in found if item.names == kinds.names)
    arrays = [name for name in best.names if name not in best.values]
    known = kinds.single or pick_named(
        arrays, (*answer_names(arrays), *TARGET_FOLDERS)
    )
    if best.full < 2 or len(best.names) < 2 or (
        known and len({*arrays, known}) < 3
    ):
        return None
    guess = {
        "files": len(npz_groups(places)), "clear": True,
        "readings": [{
            "names": best.names, "main": best.main, "target": best.target,
            "items": best.full, "values": best.values,
            "options": {**options, **varied_options(best)}
        }],
        "plain": {"names": best.names, "items": len(kinds.parts.places)},
    }

    return guess


def guess_stacked(
    root: Path, places: list[str], base: Optional[Path], decided: bool
) -> Optional[dict]:
    """
    まとめた配列のフォルダの, 1 件に使う配列を調べる関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    places: list[str]
        読むディレクトリからの, 配列のファイルの場所
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)
    decided: bool
        何も選ばなくても, まとめた配列として読むか

    Returns
    ----------
    guess: Optional[dict]
        guess_kinds の結果と同じ形. decided なら plain も同じ配列にする (読めない
        か, 何も選ばなくても正解が名前から決まり, 配列が入力と正解だけか, 1 つの
        ファイルが 1 件としか見えなければ None). 1 つのファイルが 1 件のことも考え
        られれば unsure (True) も付ける
    """
    try:
        pairs = stacked_pairs(root, {})
    except ValueError:
        return None
    kinds, count = pairs["kinds"], sum(pairs["counts"])
    known = pairs["single"] or pick_named(
        kinds.names, (*answer_names(kinds.names), *TARGET_FOLDERS)
    )
    if decided and known and len({*kinds.names, known}) < 3:
        return None
    files = {name: next(
        held[name] for held in pairs["stacks"].groups.values() if name in held
    ) for name in kinds.names}
    forms = [kind_form(root, place, base) for place in files.values()]
    looks = {(shape[1:], mark) for shape, mark in forms}
    groups = stacked_groups(places)
    single = not decided and looks_single(groups, {
        place: placed_header(root / place, place, base)[0] for place in places
    })
    if single and (count < len(files) or len(files) < len(
        {name for held in groups.values() for name in held}
    )):
        # 件より種類が多いか, 学習用とテスト用で名前が違うなら, まとめた配列の読み方
        # は勧めない
        return None
    clear = decided or not single and (any(
        is_known(name, MAIN_WORDS + ANSWER_WORDS) for name in files
    ) or len(looks) > 1)

    # 値の大きさの違いを見るのは, 軸が 3 つ以上のときだけ. 軸が 2 つなら, 明るさの
    # 違う画像を 1 枚ずつ置いたものかもしれない
    if not clear and not single and max(len(shape) for shape, _ in forms) > 2:
        clear = value_spread(root, Reading(
            STACKED_WAY, {"": files}, [*files], kinds.parts.main, None,
            (0, True, True, True), 1, True, []
        ), base) >= CLEAR_SPREAD
    guess = {"files": len(places), "clear": clear, "readings": [{
        "names": kinds.names, "main": kinds.parts.main,
        "target": kinds.target, "items": count,
        "options": {"folders": STACKED_WAY}
    }]}
    if decided:
        guess["plain"] = {"names": kinds.names, "items": count}
    if single or decided and len(pairs["counts"]) < 2 and uneven_items({
        name: shape[1:] for name, (shape, _) in zip(files, forms)
    }):
        guess["unsure"] = True

    return guess


def stacked_finding(root: Path, places: list[str]) -> Optional[dict]:
    """
    1 つのファイルを 1 件として読んだ配列が, 全ての件をまとめた配列にも見えるときの
    気付きを返す関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    places: list[str]
        読むディレクトリからの, 配列のファイルの場所

    Returns
    ----------
    found: Optional[dict]
        pairable_files の気付き (まとめた配列には見えなければ None)
    """
    guess = guess_kinds(root)
    reading = {} if guess is None else guess["readings"][0]
    if (reading.get("options") or {}).get("folders") != STACKED_WAY:
        return None
    found = array_finding("info", "pairable_files", (
        f"{named(reading['names'])} は、先頭の軸の長さがそろっていますが、1 つの"
        f"ファイルを 1 件として、{len(places):,} 件と読みました。全ての件をまとめ"
        f"た配列なら、読み込みの設定「{OPTION_NAMES['folders']}」を「"
        f"{STACKED_NAME}」にすると、{reading['items']:,} 件として読めます。"
    ))

    return found


def kinds_advice(guess: Optional[dict]) -> str:
    """
    1 件に 2 種類以上の配列を使うデータを, その形で読む設定を伝える文を返す関数

    Parameters
    ----------
    guess: Optional[dict]
        guess_kinds の結果

    Returns
    ----------
    advice: str
        種類の名前, 設定, 件の数を書いた文 (種類ごとの配列に見えなければ空)
    """
    if guess is None or "plain" in guess:
        return ""
    reading = guess["readings"][0]
    shapes = Counter(re.sub(r"[0-9]+", "#", name) for name in reading["names"])
    if max(shapes.values()) > reading["items"]:
        # 計算の番号 (run_000, run_001 など) を種類と取り違えた読み方
        return ""
    way = STACKED_NAME if reading["options"]["folders"] == STACKED_WAY else (
        FOLDER_WAYS["pair"]
    )
    names = f"{named(reading['names'])} を".replace("など を", "などを")
    advice = (
        f"{names} 1 件に一緒に使うなら、読み込みの設定「"
        f"{OPTION_NAMES['folders']}」を「{way}」にすると、{reading['items']:,} "
        "件として読めます。"
    )

    return advice


def mixed_advice(
    root: Optional[Path], places: list[str], marks: list[str]
) -> str:
    """
    1 つのファイルを 1 件として読むと, 複素数の件と実数の件が混ざるデータの, 直し方
    を返す関数

    Parameters
    ----------
    root: Optional[Path]
        読むディレクトリ (組として読んだときは None)
    places: list[str]
        読むディレクトリからの, 配列のファイルの場所
    marks: list[str]
        ファイルごとの, 複素数か実数

    Returns
    ----------
    advice: str
        波は複素数で材質は実数のように, 配列の種類ごとにそろっていれば, 1 件に一緒
        に使う読み方を先に伝える文
    """
    whole = "全ての件を、複素数か実数のどちらかにそろえて保存し直してください。"
    guess = None if root is None else guess_kinds(root)
    advice = kinds_advice(guess)
    if root is None or guess is None or not advice:
        return whole
    reading = guess["readings"][0]
    if reading["options"]["folders"] != STACKED_WAY:
        # 同じ種類の中で混ざっていれば, 組として読んでも使えない
        known = dict(zip(places, marks))
        groups = next((
            item.groups for item in readings(
                root, places, reading["options"], link_base(root, {})
            ) if item.names == reading["names"]
        ), {})
        if any(len({known[held[name]] for held in groups.values()
                    if name in held}) > 1 for name in reading["names"]):
            return whole
    advice += f"1 つのファイルが 1 件なら、{whole}"

    return advice


def spare_finding(root: Path) -> Optional[dict]:
    """
    inputs と targets のフォルダの横にある, 使っていない配列の気付きを返す関数

    Parameters
    ----------
    root: Path
        読むディレクトリ

    Returns
    ----------
    found: Optional[dict]
        pairable_files の気付き (1 件に一緒に使えるフォルダが無ければ None)
    """
    guess = guess_kinds(root)
    if guess is None or "plain" not in guess:
        return None
    names = [name for name in guess["readings"][0]["names"]
             if name not in guess["plain"]["names"]]
    found = array_finding("info", "pairable_files", (
        f"フォルダ {named(names)} の配列は使っていません。1 件に一緒に使うなら、"
        f"読み込みの設定「{OPTION_NAMES['folders']}」を「{FOLDER_WAYS['pair']}」"
        "にしてください。"
    ))

    return found


def pairable_finding(
    root: Path, places: list[str], base: Optional[Path]
) -> Optional[dict]:
    """
    1 つずつ別の件として読んだ配列が, 組にも見えるときの気付きを返す関数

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
    advice: Optional[dict]
        pairable_files の気付き (全てのファイルが, 欠けの無い組になる分け方が無
        いか, 計算の番号のように, 番号だけが違う名前しか無ければ None)
    """
    stacked = stacked_finding(root, places)
    if stacked is not None:
        return stacked
    options = {"folders": "pair"}
    found = readings(root, places, options, base)
    if not any(item.whole and item.full > 1 and not is_series(item.names)
               and item.main not in item.values for item in found):
        return None
    kinds = choose_kinds(root, places, options, base, found=found)
    names = "".join(f"「{name}」" for name in kinds.names[:NAMES_SHOWN])
    more = " など" if len(kinds.names) > NAMES_SHOWN else ""
    advice = array_finding("info", "pairable_files", (
        f"名前の{names}{more}の所だけが違う配列が {len(kinds.parts.places):,} "
        "組ありますが、1 つずつ別の件として読みました。1 件に 2 種類以上の配列を"
        "使う課題 (力と形から動いた量を求めるなど) なら、読み込みの設定「"
        f"{OPTION_NAMES['folders']}」を「{FOLDER_WAYS['pair']}」にしてください。"
    ))

    return advice
