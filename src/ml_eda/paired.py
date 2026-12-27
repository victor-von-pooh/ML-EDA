"""
写真や音声の 1 件ごとに組にする, 数値の配列 (カメラの位置の 3 x 4, 動きの値,
深度など)

置き方は 3 つ. 件と同じ名前の .npy (隣か, 別のフォルダ), 全ての件をまとめた 1 つの
.npy, 正解の表 metadata.csv の列に書いた .npy の場所. どれも, 件ごとの配列の場所を
表の 1 列に入れ, 書き出しでは材料 (materials) の種類 array として読む. 値と軸の
並びは, 元のファイルのまま
"""
import keyword
import re
import unicodedata
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple, Optional

import numpy as np
import pandas as pd

from ml_eda.arrayprep import (
    dtype_reason, read_array, read_header, to_float, to_single
)
from ml_eda.data import Data
from ml_eda.loaders import check_inside, error_reason
from ml_eda.materials import MAIN_MATERIAL, NAME_FORM, RESERVED_NAMES
from ml_eda.media import (
    ARRAY_SUFFIX, EXAMPLES, IMAGE_LEVELS, METADATA_KINDS, METADATA_TABLE,
    SPLIT_NAMES, list_files, metadata_key
)
from ml_eda.names import quoted_step

# 件の隣に置いた配列の列の名前 (フォルダの名前も列の名前も無いため)
BESIDE = "array"

# 全ての件をまとめた 1 つの配列かを, 形で調べる .npy の数の上限
STACKED_LIMIT = 20

# まとめた配列の 1 件の場所の書き方 (poses.npy[3])
STACKED_PLACE = re.compile(r"(.+)\[(\d+)\]")

# 組にしない, 配列をまとめたファイルの拡張子 (使っていないことを伝える)
PACKED_SUFFIX = ".npz"

# 1 件に 1 つの値の配列を, 表の列にする numpy の型の種類 (真偽値, 整数, 小数)
VALUE_KINDS = "biuf"


class Group(NamedTuple):
    # 表の列にする名前と, 文に書く置き場所 (フォルダ, ファイル, 表の列の名前)
    column: str
    place: str
    # 置き方 (beside, folder, stacked, table)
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
        全ての件の場所 (stem_key)
    cut: dict
        何番目のフォルダを除いたかと残りの名前の組から, 件の場所の集まり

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
    # 件の場所の, フォルダを 1 つ除いた名前の組
    keys = [stem_key(place) for place in items]
    known = set(keys)
    cut: dict[tuple, set] = {}
    for key in known:
        for spot, folder in enumerate(key[:-1]):
            if folder.lower() not in SPLIT_NAMES:
                rest = key[:spot] + key[spot + 1:]
                cut.setdefault((spot, rest), set()).add(key)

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


def match_stacked(
    root: Path, items: list[str], arrays: list[str], base: Optional[Path]
) -> tuple[list[Group], dict[str, np.ndarray], list[str]]:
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

    Returns
    ----------
    matched: tuple[list[Group], dict[str, np.ndarray], list[str]]
        先頭の数が件の数と同じ配列の組, 1 件に 1 つの値の配列 (名前から値),
        組にならなかった .npy の, 理由を付けた場所
    """
    groups, values, left = [], {}, []
    for place in arrays[:STACKED_LIMIT]:
        shape, dtype, reason = array_form(root, place, base)
        if reason is not None:
            left.append(f"{place} ({reason})")
            continue
        name = PurePosixPath(place).stem
        if len(items) < 2 or shape[:1] != (len(items),):
            shown = " x ".join(map(str, shape)) or "1 つの数"
            left.append(f"{place} (形 {shown})")
        elif len(shape) == 1 and dtype.kind in VALUE_KINDS:
            values[name] = np.load(root / place, allow_pickle=False)
        else:
            groups.append(Group(
                name, place, "stacked",
                [f"{place}[{index}]" for index in range(len(items))], []
            ))
    matched = (groups, values, [*left, *arrays[STACKED_LIMIT:]])

    return matched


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
        with check_inside(base, root / place, place).open("rb") as file:
            shape, dtype = read_header(file)
    except (ValueError, OSError, EOFError) as error:
        return (), None, error_reason(error).removesuffix("。")
    reason = dtype_reason(dtype)
    form = (shape, dtype,
            None if reason is None else reason.strip().removesuffix("。"))

    return form


def material_name(column: str, used: set[str]) -> str:
    """
    列の名前から, 学習のコードで使う材料の名前を決める関数

    Parameters
    ----------
    column: str
        列の名前
    used: set[str]
        使った名前 (小文字. 決めた名前を足す)

    Returns
    ----------
    name: str
        英字で始まる英数字と _ の名前 (英数字の無い列の名前では array. 使えない
        名前には _array を付ける)
    """
    text = unicodedata.normalize("NFKC", column)
    name = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_") or BESIDE
    if not NAME_FORM.fullmatch(name):
        name = f"{BESIDE}_{name}"
    if name.lower() in (*RESERVED_NAMES, MAIN_MATERIAL) or (
        keyword.iskeyword(name)
    ):
        name = f"{name}_{BESIDE}"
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


def describe_group(
    root: Path, items: list[str], group: Group, name: str,
    base: Optional[Path]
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
        材料の名前
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    described: tuple[list[Optional[str]], dict]
        件ごとの配列の場所 (無いか読めない件は None) と, 記録. name (材料の
        名前), column (表の列), layout, place (置き場所), shape (最も多い 1 件の
        形), dtype (書き出す型), count (組にした件), missing, extra, unreadable,
        odd (配列の無い件, 件の無い配列, 読めない配列, 形か型の違う配列の数) と,
        それぞれの例 (<名前>_examples), unsorted (名前の数字の順と, 組にした順が
        違うか)
    """
    # まとめた配列は 1 つのファイルだけ. 形の先頭は件の数
    stacked = group.layout == "stacked"
    places = list(group.places)
    forms, broken = {}, []
    for index, place in enumerate(places):
        if place is None:
            continue
        shape, dtype, reason = (
            forms[0] if stacked and forms else array_form(
                root, group.place if stacked else place, base
            )
        )
        if reason is not None:
            broken.append(f"{place} ({reason})")
            places[index] = None
            continue
        forms[index] = (shape, dtype, reason)
    kinds = {
        index: (shape[1:] if stacked else shape or (1,),
                "complex64" if dtype.kind == "c" else "float32")
        for index, (shape, dtype, _) in forms.items()
    }
    common = Counter(kinds.values()).most_common(1)[0][0] if kinds else (
        (), "float32"
    )
    odd = [
        f"{places[index]} (形 {' x '.join(map(str, shape))}"
        + (")" if dtype == common[1] else f"、{dtype})")
        for index, (shape, dtype) in kinds.items() if (shape, dtype) != common
    ]
    lost = [item for item, place in zip(items, group.places) if place is None]
    record = {
        "name": name, "column": group.column, "layout": group.layout,
        "place": group.place, "shape": list(common[0]), "dtype": common[1],
        "count": len(kinds),
        "unsorted": stacked and is_unsorted(items),
    }
    for key, found in (("missing", lost), ("extra", group.extra),
                       ("unreadable", broken), ("odd", odd)):
        record[key] = len(found)
        record[f"{key}_examples"] = found[:EXAMPLES]
    if stacked:
        record["first"] = items[0]
    described = (places, record)

    return described


def attach_arrays(
    frame: pd.DataFrame, root: Path, kind: str, items: list[str],
    columns: list[str], base: Optional[Path]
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
        データの種類 (image か audio)
    items: list[str]
        ラベルの表で除いたものも含む, 全ての件の場所 (ファイルの名前の順)
    columns: list[str]
        正解の表から足した列
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    attached: tuple[pd.DataFrame, dict]
        列を足した表と, source に足す記録. paired_arrays (describe_group の
        記録の並び), array_values (まとめた配列から足した, 1 件に 1 つの値の
        列 columns と, 先頭の件 first, unsorted), unpaired_arrays (組になら
        なかった配列の数 count と例 examples), modified (配列の最も新しい
        更新時刻). 配列が無ければ空
    """
    # 正解の表が指す配列は, 名前では組にしない
    named = match_columns(root, frame, columns)
    pointed = {place for group in named for place in group.places if place}
    files = list_files(root, (ARRAY_SUFFIX, PACKED_SUFFIX), IMAGE_LEVELS)
    if not (named or files):
        return frame, {}
    found = [file.relative_to(root).as_posix() for file in files]
    groups, left = match_files(items, [
        place for place in found if metadata_key(place) not in pointed
        and place.lower().endswith(ARRAY_SUFFIX)
    ])
    stacked, values, left = match_stacked(root, items, left, base)

    # 表の列にする. 名前は, 読み込みが作る列と正解の表の列に重ねない
    taken = {*frame.columns, *METADATA_KINDS[kind]["made"], "label"}
    used: set[str] = set()
    paths = frame["path"].tolist()
    spots = {place: index for index, place in enumerate(items)}
    rows = [spots[place] for place in paths]
    records = []
    frame = frame.copy()
    for group in [*named, *groups, *stacked]:
        if group.layout == "table":
            places, record = describe_group(
                root, paths, group, material_name(group.column, used), base
            )
            frame[group.column] = pd.Series(places, dtype=object)
            records.append(record)
            continue
        group = group._replace(column=free_column(group.column, taken))
        places, record = describe_group(
            root, items, group, material_name(group.column, used), base
        )
        frame[group.column] = pd.Series(
            [places[row] for row in rows], dtype=object
        )
        records.append(record)
    added = {free_column(name, taken): value[rows]
             for name, value in values.items()}
    frame = frame.assign(**added)
    left += [place for place in found
             if place.lower().endswith(PACKED_SUFFIX)]
    source: dict = {"modified": max(
        (file.stat().st_mtime for file in files if file.exists()), default=0.0
    )}
    if records:
        source["paired_arrays"] = records
    if added:
        source["array_values"] = {
            "columns": list(added), "first": items[0],
            "unsorted": is_unsorted(items),
        }
    if left:
        source["unpaired_arrays"] = {
            "count": len(left), "examples": left[:EXAMPLES]
        }

    return frame, source


def read_paired(root: Path, value: str) -> np.ndarray:
    """
    件の配列の 1 つを, 元の形のまま読む関数

    Parameters
    ----------
    root: Path
        場所の起点 (外を指す場所は読まない)
    value: str
        起点からの場所. まとめた配列は poses.npy[3] の形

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
    file = check_inside(root, root / place, place)
    if packed is None:
        array = read_array(file)
    else:
        # 1 件だけを読む (まとめた配列は大きいことがある)
        held = np.load(file, mmap_mode="r", allow_pickle=False)
        index = int(packed[2])
        reason = dtype_reason(held.dtype)
        if reason is not None:
            raise ValueError(f"{place} は{reason}")
        if held.ndim < 2 or index >= len(held):
            raise ValueError(f"{place} に {index} 番目の件がありません。")
        array = np.array(to_float(held[index]))
    if not np.isfinite(to_single(array)).all():
        raise ValueError(
            "値の無い位置 (NaN) か、無限大か、大きすぎて float32 で表せない値が"
            "あります。値を直して保存し直してください。"
        )

    return array


def paired_recipe(source: dict) -> Optional[dict]:
    """
    組にした配列を書き出すレシピの下書きを返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)

    Returns
    ----------
    recipe: Optional[dict]
        materials (組にした配列の全て) と, 配列の無い件があれば, その行を除く
        steps. 組にした配列が無ければ None
    """
    records = source.get("paired_arrays")
    if not records:
        return None
    recipe: dict = {"materials": [
        {"name": item["name"], "kind": "array", "column": item["column"]}
        for item in records
    ]}
    steps = [
        {"op": "filter_rows", "column": item["column"], "compare": "notna"}
        for item in records if item["missing"] or item["unreadable"]
    ]
    if steps:
        recipe["steps"] = steps

    return recipe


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
    for item in data.source.get("paired_arrays") or []:
        if item["column"] in targets:
            raise ValueError(
                f"列「{item['column']}」は 1 件ごとの数値の配列なので、目的変数に"
                "選べません。目的変数を空にし、タスクを「決めない」にしてから、"
                f"材料に {item['name']} を足して書き出してください。学習の式で、"
                f"正解としても入力としても {item['name']} を使えます。"
            )


def unused_paired_notes(data: Data, recipe: dict) -> list[str]:
    """
    組にしたのに, 書き出しの材料に選んでいない配列の注意を返す関数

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
        f"1 件ごとの配列 {'、'.join(unused)} は、材料に選んでいないので書き出し"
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
    shape = " x ".join(map(str, item["shape"]))
    ways = {
        "beside": f"{noun}の隣にある同じ名前の .npy",
        "folder": f"フォルダ「{item['place']}」にある同じ名前の .npy",
        "table": f"正解の表 {METADATA_TABLE} の列「{item['place']}」に場所を"
                 "書いた .npy",
        "stacked": f"{item['place']} の中の配列",
    }
    message = (
        f"{ways[item['layout']]} を、{noun} {item['count']:,} 件と組にしました "
        f"(1 件の形は {shape})。"
    )
    if item["layout"] == "stacked":
        message += (
            f"配列の数と{noun}の数が同じなので、ファイルの名前の順に並んで"
            f"いるとみなしています (先頭は {item['first']} の分)。"
        )
    message += (
        f"書き出しの材料に足すと、学習のコードに {item['name']} という名前で"
        "届きます。"
    )

    return message


def group_warnings(item: dict, noun: str) -> list[tuple[str, str]]:
    """
    組にした配列の, 足りない件や形の違う件を伝える文を作る関数

    Parameters
    ----------
    item: dict
        describe_group の記録
    noun: str
        件の呼び方 (画像か音声)

    Returns
    ----------
    warnings: list[tuple[str, str]]
        気付きのコードと文 (直す所が無ければ空)
    """
    name = item["name"]
    examples = {key: "、".join(item[f"{key}_examples"])
                for key in ("missing", "extra", "unreadable", "odd")}
    shape = " x ".join(map(str, item["shape"]))
    keep = (f"{quoted_step('filter_rows')}で列「{item['column']}」に値のある行"
            "だけを残すと、残りを書き出せます。")
    messages = {
        "unsorted": ("paired_order", order_message(item["place"], noun)),
        "missing": ("paired_missing", (
            f"{noun} {item['missing']:,} 件に、組になる配列 {name} がありません "
            f"(例: {examples['missing']})。{keep}"
        )),
        "extra": ("paired_extra", (
            f"配列 {name} のうち {item['extra']:,} 個は、組になる{noun}が無いの"
            f"で使いません (例: {examples['extra']})。"
        )),
        "unreadable": ("paired_unreadable", (
            f"配列 {name} のうち {item['unreadable']:,} 個を読めません "
            f"(例: {examples['unreadable']})。{keep}"
        )),
        "odd": ("paired_shapes", (
            f"配列 {name} のうち {item['odd']:,} 個は、最も多い形 {shape} か型と"
            f"違います (例: {examples['odd']})。そろえて保存し直すまで、書き出せ"
            "ません。"
        )),
    }
    warnings = [message for key, message in messages.items() if item[key]]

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
        f"{noun}の名前の数字の桁がそろっていないので、1、10、2 のような順で "
        f"{place} と組にしました。1、2、10 の順で保存した配列なら、{noun}の名前"
        "を 0001 のように桁をそろえて付け直してから、選び直してください。"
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
    found: list[tuple[str, str, str, list]] = []
    for item in source.get("paired_arrays") or []:
        columns = [item["column"]]
        found.append(
            ("info", "paired_arrays", group_message(item, kind), columns)
        )
        found += [("warning", code, message, columns)
                  for code, message in group_warnings(item, noun)]
    values = source.get("array_values")
    if values:
        names = "、".join(values["columns"])
        found.append(("info", "paired_values", (
            f"{noun}と同じ数の値が入った .npy を、ファイルの名前の順に並んでいる"
            f"とみなして、列「{names}」に入れました (先頭は {values['first']} の"
            "分)。目的変数や、表の列の材料に選べます。"
        ), values["columns"]))
    if values and values["unsorted"]:
        found.append(("warning", "paired_order", order_message(
            f"列「{names}」の値", noun
        ), values["columns"]))
    left = source.get("unpaired_arrays")
    if left:
        found.append(("warning", "unpaired_arrays", (
            f"{noun}と組にできない配列のファイルが {left['count']:,} 個あり、"
            f"使っていません (例: {'、'.join(left['examples'])})。使うなら、"
            f"{noun}と同じ名前の .npy を 1 つのフォルダに置くか、全ての{noun}の"
            "分を先頭の軸に並べた 1 つの .npy にしてください。"
        ), []))
    findings = [
        {"severity": severity, "code": code, "message": message,
         "columns": columns} for severity, code, message, columns in found
    ]

    return findings
