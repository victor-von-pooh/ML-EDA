"""
件ごとに長さの違う配列 (メルスペクトログラムの 80 x 212 と 80 x 347, 動きの記録の
時刻 x 関節の数など) を, 読むときに決めた長さにそろえる部品

- そろえるのは, 件ごとに長さの違う軸が 1 つだけの配列. 足りない所はいつも後ろを埋め
  るので, 元の長さの列だけから, 埋めた所が分かる
- どの件でも元の長さが同じ配列 (音と口の動き, 入力と正解など) は, 同じ長さにそろえ
  る. 別々に決めると, 片方だけが切られて時刻がずれるため
- 長さを選んでいなければ, 一番長い件に合わせる. 少しの件だけ長さが違う (書き間違い
  か, 壊れたファイルかもしれない) ときと, メモリに載らないときは, そろえずに直し方を
  伝える
- 埋めるのは, その件の平均. 0 で埋めると, 0 から離れた値 (300 K の周りの温度, 対数の
  スペクトログラムなど) では, 標準化の平均と幅も, 学習で比べる正解もずれる. 値が全て整
  数の配列は, 途中の値に意味の無い番号や印のことがあるので 0
- 元の長さの列は, 正解の候補にも入力の入力データにも自動では選ばない. 長さだけで正解が当た
  るデータで, 気付かずに良い数字が出るのを防ぐため
"""
from collections import Counter
from math import ceil, prod
from pathlib import Path, PurePosixPath
from statistics import median
from typing import Any, Callable, NamedTuple, Optional

import numpy as np
import pandas as pd

from ml_eda.arrayprep import read_array
from ml_eda.arrays import (
    FRAMES_OPTION, MEMORY_FACTOR, MEMORY_SHARE, SPACE_LIMIT, STACKED_FILES,
    array_finding, describe_side, named_examples, shared_folders,
    total_memory
)
from ml_eda.names import OPTION_NAMES

# 読み込みの設定の名前 (そろえる長さ, 足りない所の埋め方, 長い件の残す所)
LENGTH_OPTION, FILL_OPTION, CUT_OPTION = (
    "item_length", "length_fill", "length_cut"
)

# 埋め方と残す所の値と, 画面の文での言い方. 先頭が既定
FILLS = {"mean": "その件の平均", "zero": " 0 ", "edge": "端の値"}
CUTS = {"start": "先頭", "center": "真ん中"}

# 元の長さを入れる列の名前 (入力の配列の長さ. 長さの違う配列は, 前に名前を付ける)
LENGTH_COLUMN = "length"

# 入力と正解の, 設定に書く名前. ほかの種類は, 種類の名前で書く
INPUT_KEY, TARGET_KEY, PAIRED_KEY = "input", "target", "paired"

# 長さを選んでいないときにそろえる, 1 件の軸の数の上限. 軸が 3 つ以上あれば, 時刻ごと
# の場を並べたファイルのこともある
AUTO_AXES = 2

# 書き間違いか壊れたファイルとみなす, 長さの違う件の数と割合の上限
SLIP_COUNT, SLIP_SHARE = 2, 0.1

# 一番長い件が真ん中の長さのこの倍を超えれば, 短い長さを勧める. 勧める長さは, この割
# 合の件が切れずに入る長さ
LONG_RATIO, COVERED = 2, 0.95

# 値が全て整数の配列かを, 中身を読んで調べる件の数
LOOKED = 20

# 長さの違う配列を切ったときに, 同じ時間を残したとみなす, 残す割合の違いの上限
SAME_SPAN = 1.02


class Side(NamedTuple):
    """
    1 件に使う配列の 1 種類

    Attributes
    ----------
    key: str
        入力なら INPUT_KEY, 正解なら TARGET_KEY, ほかの種類は PAIRED_KEY
    word: str
        設定に書く名前 (種類の名前. 種類の名前が無ければ key)
    label: str
        画面の文での呼び方
    places: list[Optional[str]]
        件ごとのファイルの場所 (無ければ None)
    shapes: list[Optional[tuple]]
        件ごとの, 元の軸の並びの形 (無いか読めなければ None)
    width: int
        書き出すときの 1 つの値のバイト数
    """
    key: str
    word: str
    label: str
    places: list[Optional[str]]
    shapes: list[Optional[tuple]]
    width: int = 4


class Given(NamedTuple):
    # 設定で決めた長さと, 軸の番号と埋め方 (学習のときの記録から読むときだけ. ほかは
    # None)
    length: int
    axis: Optional[int] = None
    fill: Optional[str] = None


def folder_sides(
    names: list[str], beside: list[tuple[list, list[str]]],
    marks: list[bool], kinds: Any, form: Callable[[str], tuple]
) -> list[Side]:
    """
    フォルダから読む 1 件に使う, 全ての種類の配列を並べる関数

    Parameters
    ----------
    names: list[str]
        入力と, あれば正解の配列の名前
    beside: list[tuple[list, list[str]]]
        names の順の, 件ごとの形 (file_forms の結果) と場所 (正解の無い件の場所は
        空)
    marks: list[bool]
        names の順の, 複素数の配列か
    kinds: Any
        組として読むときの種類の分け方 (arraykinds の Kinds. 組でなければ None)
    form: Callable[[str], tuple]
        場所から, 形, 型, 使えない理由を返す関数 (ほかの種類の配列に使う)

    Returns
    ----------
    sides: list[Side]
        入力, あれば正解, ほかの種類の順
    """
    sides = [
        Side(key, name, f"{name} " if kinds is not None else label,
             [place or None for place in places],
             [shape if place else None
              for (shape, _), place in zip(forms, places)],
             8 if mark else 4)
        for key, label, name, (forms, places), mark in zip(
            (INPUT_KEY, TARGET_KEY), ("入力", "正解"), names, beside, marks
        )
    ]
    for name in () if kinds is None else kinds.parts.others:
        if name in kinds.values:
            continue
        places = [held.get(name) for held in kinds.parts.places.values()]
        found = [None if place is None else form(place) for place in places]
        width = 8 if any(item is not None and item[2] is None
                         and item[1].kind == "c" for item in found) else 4
        sides.append(Side(PAIRED_KEY, name, f"{name} ", places, [
            None if item is None or item[2] is not None else item[0] or (1,)
            for item in found
        ], width))

    return sides


def looks_other(root: Path, side: Side, counts: list[Optional[int]]) -> bool:
    """
    読み方を選んでいないフォルダが, 1 件に 2 種類以上の配列を使うデータか, まとめた配
    列に見えるかを返す関数

    1 つのファイルを 1 件として長さをそろえると, 意味の違う配列を同じものとして学ん
    でしまうので, そのときは読まずに, 読み方の選び方を伝える

    Parameters
    ----------
    root: Path
        読むディレクトリ
    side: Side
        入力の配列
    counts: list[Optional[int]]
        件ごとの長さ

    Returns
    ----------
    other: bool
        そう見えれば True
    """
    # 種類の部品は, この部品を使う側なので使うときに読む
    from ml_eda.arraykinds import guess_kinds

    places = [str(place) for place in side.places]
    if len(places) <= STACKED_FILES:
        return True

    # フォルダごとに同じ名前のファイルがあり, 長さもそろっていれば, 入力と正解の組
    folders, _ = shared_folders(places)
    held: dict[str, set] = {}
    for place, count in zip(places, counts):
        name = "/".join(part for part in PurePosixPath(place).parts
                        if part not in folders)
        held.setdefault(name, set()).add(count)
    if folders and all(len(found) == 1 for found in held.values()):
        return True
    guess = guess_kinds(root) or {}
    other = bool(guess.get("clear")) and not guess.get("unsure")

    return other


def fit_folder(
    sides: list[Side], options: dict, root: Path, chosen: bool
) -> list[Optional[dict]]:
    """
    フォルダから読む配列の, 長さのそろえ方を決める関数

    Parameters
    ----------
    sides: list[Side]
        folder_sides の結果
    options: dict
        読み込みの設定
    root: Path
        読むディレクトリ
    chosen: bool
        1 つのファイルを 1 件とすることが, 設定か, 正解の表か, 置き方から決まって
        いるか

    Returns
    ----------
    plans: list[Optional[dict]]
        plan_lengths の結果

    Raises
    ----------
    ValueError
        plan_lengths が止める場合
    """
    memory = total_memory()
    plans = plan_lengths(
        sides, options, None if memory is None else memory * MEMORY_SHARE,
        None if chosen else lambda counts: looks_other(root, sides[0], counts),
        lambda side: whole_range(root, side)
    )

    return plans


def whole_range(root: Path, side: Side) -> Optional[tuple[float, float]]:
    """
    値が全て整数の配列なら, 値の範囲を返す関数

    番号の並びや, 0 と 1 の印のことがあり, 途中の値で埋めると意味が無くなる. 先頭か
    ら最後までの件から, 同じ間隔で LOOKED 件までを読む

    Parameters
    ----------
    root: Path
        読むディレクトリ
    side: Side
        配列の種類

    Returns
    ----------
    found: Optional[tuple[float, float]]
        読んだ値の最小と最大 (整数でない値があるか, 複素数の配列か, 1 件も読めない
        ときは None)
    """
    places = [place for place, shape in zip(side.places, side.shapes)
              if place is not None and shape is not None]
    ends: list[float] = []
    for place in places[::ceil(len(places) / LOOKED) or 1]:
        try:
            array = read_array(root / place)
        except (ValueError, OSError, EOFError):
            # 読めない件は, 値の範囲を読むときに名前を挙げて伝える
            continue
        if np.iscomplexobj(array) or (array != np.rint(array)).any():
            return None
        ends += [float(array.min()), float(array.max())]
    found = (min(ends), max(ends)) if ends else None

    return found


def spatial_axes(
    sides: list[dict], shapes: list[tuple], given: dict,
    plans: list[Optional[dict]]
) -> list[dict]:
    """
    長さをそろえた軸を, 形からの推定でチャンネルの軸にしていれば, 空間の軸に戻す関
    数

    時刻の軸の長さは, たまたまチャンネルの数ほど短いこともあるため

    Parameters
    ----------
    sides: list[dict]
        describe_sides の結果
    shapes: list[tuple]
        元の軸の並びの 1 件の形
    given: dict
        チャンネルの軸の設定の名前から値 (sides の順. 選んだ軸は変えない)
    plans: list[Optional[dict]]
        そろえ方

    Returns
    ----------
    fixed: list[dict]
        直した説明
    """
    fixed = []
    for side, shape, (option, value), plan in zip(
        sides, shapes, given.items(), plans
    ):
        axis = side["channel_axis"]
        timed = plan is not None and not value and axis is not None and (
            axis % len(shape) == plan["axis"] and len(shape) <= SPACE_LIMIT
        )
        fixed.append(
            describe_side(side["name"], shape, "none", option) if timed
            else side
        )

    return fixed


def fitted_forms(
    forms: list[tuple[tuple, str]], places: list[str], plan: Optional[dict]
) -> list[tuple[tuple, str]]:
    """
    件ごとの形を, 長さをそろえた後の形にする関数

    Parameters
    ----------
    forms: list[tuple[tuple, str]]
        file_forms の結果
    places: list[str]
        ファイルの場所 (正解の無い件は空)
    plan: Optional[dict]
        そろえ方 (None ならそろえない)

    Returns
    ----------
    fitted: list[tuple[tuple, str]]
        ファイルのある件だけの, そろえた後の形
    """
    fitted = [
        (shape if plan is None else fitted_shape(
            shape, plan["axis"], plan["length"]
        ), kind) for (shape, kind), place in zip(forms, places) if place
    ]

    return fitted


def check_unused(options: dict, stacked: bool) -> None:
    """
    長さをそろえられない読み方で, そろえる設定を書いていないかを確かめる関数

    Parameters
    ----------
    options: dict
        読み込みの設定
    stacked: bool
        全ての件をまとめた配列として読むか (False なら, 時刻ごとに分ける読み方)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        そろえる長さを書いてある場合
    """
    from ml_eda.filepairs import FOLDER_WAYS

    if options.get("item_length") in (None, "", {}):
        return
    name = f"読み込みの設定「{OPTION_NAMES[LENGTH_OPTION]}」"
    if stacked:
        raise ValueError(
            f"{name}は、全ての件を 1 つのファイルにまとめた配列では使えません。1 "
            f"つのファイルが 1 件なら、「{OPTION_NAMES['folders']}」を「"
            f"{FOLDER_WAYS['class']}」にしてください。まとめた配列なら、「"
            f"{OPTION_NAMES[LENGTH_OPTION]}」を空にしてください。"
        )
    raise ValueError(
        f"{name}は、先頭の軸を時刻として分けるときは使えません。1 つのファイルを "
        f"1 件にするなら、「{OPTION_NAMES[FRAMES_OPTION]}」を false にしてくだ"
        f"さい。時刻ごとに分けるなら、「{OPTION_NAMES[LENGTH_OPTION]}」を空にし"
        "てください。"
    )


def uneven_advice(shapes: list[tuple], name: Optional[str]) -> str:
    """
    1 つの軸の長さだけが違うデータに, そろえて読む設定を伝える文を返す関数

    Parameters
    ----------
    shapes: list[tuple]
        件ごとの形
    name: Optional[str]
        設定に書く配列の名前 (数だけでよければ None)

    Returns
    ----------
    advice: str
        伝える文 (違う軸が 1 つでなければ空)
    """
    from ml_eda.filepairs import FOLDER_WAYS

    axes = varied_axes(shapes)
    if axes is None or len(axes) != 1:
        return ""
    axis, count = axes[0], len(shapes[0])
    if count <= AUTO_AXES:
        advice = (
            "1 つのファイルが 1 件なら、読み込みの設定「"
            f"{OPTION_NAMES['folders']}」を「{FOLDER_WAYS['class']}」にすると、"
            "長さをそろえて読めます。"
        )
        return advice
    longest = max(shape[axis] for shape in shapes)
    written = f"{longest}" if name is None else f"{name}={longest}"
    advice = (
        f"{axis_text(axis, count)}だけが違うので、読み込みの設定「"
        f"{OPTION_NAMES[LENGTH_OPTION]}」に {written} と書いて、短い件の後ろを埋め"
        "てそろえることもできます。"
    )

    return advice


def varied_axes(shapes: list[Optional[tuple]]) -> Optional[list[int]]:
    """
    件ごとに長さの違う軸の番号を返す関数

    Parameters
    ----------
    shapes: list[Optional[tuple]]
        件ごとの形

    Returns
    ----------
    axes: Optional[list[int]]
        長さの違う軸 (全ての件が同じ形なら空. 軸の数が違うか, 配列が無ければ
        None)
    """
    held = {shape for shape in shapes if shape is not None}
    if len({*map(len, held)}) != 1:
        return None
    axes = [place for place, sizes in enumerate(zip(*held))
            if len({*sizes}) > 1]

    return axes


def axis_text(axis: int, count: int) -> str:
    """
    軸の位置を, 画面の文での言い方にする関数

    Parameters
    ----------
    axis: int
        軸の番号
    count: int
        軸の数

    Returns
    ----------
    text: str
        「最後の軸の長さ」の形の文字 (軸が 1 つなら「長さ」)
    """
    place = {0: "先頭の軸の", count - 1: "最後の軸の"}.get(
        axis, f"{axis + 1} 番目の軸の"
    )
    text = "長さ" if count == 1 else f"{place}長さ"

    return text


def choice_of(given: Any, name: str, choices: dict[str, str]) -> str:
    """
    決まった値から選ぶ読み込みの設定を読む関数

    Parameters
    ----------
    given: Any
        設定に書いた値 (空なら既定の値)
    name: str
        設定の名前 (エラーの文に書く)
    choices: dict[str, str]
        値から, 画面の文での言い方 (先頭が既定)

    Returns
    ----------
    value: str
        値

    Raises
    ----------
    ValueError
        知らない値の場合
    """
    value = str(given or next(iter(choices))).strip().lower()
    if value not in choices:
        listed = " か ".join(
            f"{key} ({text.strip()})" for key, text in choices.items()
        )
        raise ValueError(
            f"読み込みの設定「{OPTION_NAMES[name]}」は、{listed} にしてくださ"
            f"い (今は {given})。"
        )

    return value


def whole_length(value: Any) -> int:
    """
    設定に書いた長さを, 1 以上の整数にする関数

    Parameters
    ----------
    value: Any
        設定の値 (数か, 数を書いた文字)

    Returns
    ----------
    length: int
        長さ

    Raises
    ----------
    ValueError
        1 以上の整数でない場合
    """
    text = str(value).strip()
    length = 0 if isinstance(value, bool) or not text.isdecimal() else (
        int(text)
    )
    if length < 1:
        raise ValueError(
            f"読み込みの設定「{OPTION_NAMES[LENGTH_OPTION]}」は、1 以上の整数で"
            f"書いてください (今は {value})。配列の種類ごとに変えるなら、"
            "mel=300, wave=76800 のように書きます。"
        )

    return length


def given_lengths(
    value: Any, sides: list[Side], first: int
) -> dict[int, Given]:
    """
    設定に書いた長さを, 配列の種類ごとに読む関数

    Parameters
    ----------
    value: Any
        設定の値. 1 つの数, 「mel=300, wave=76800」の形の文字, 名前から数への辞書
        か, 書き出しの記録 (kept_lengths の結果)
    sides: list[Side]
        配列の種類
    first: int
        数を 1 つだけ書いたときに当てる種類の番号

    Returns
    ----------
    given: dict[int, Given]
        種類の番号から, 決めた長さ (設定が空なら空)

    Raises
    ----------
    ValueError
        1 以上の整数でない場合と, 知らない種類の名前がある場合
    """
    if value is None or isinstance(value, str) and not value.strip():
        return {}
    if isinstance(value, dict) and all(
        isinstance(item, dict) for item in value.values()
    ):
        # 学習のときの記録. 新しいデータには, 正解などの無い種類もある
        kept = {(key, None): item for key, item in value.items()
                if key != PAIRED_KEY}
        kept |= {(PAIRED_KEY, name): item
                 for name, item in (value.get(PAIRED_KEY) or {}).items()}
        places = {(side.key, side.word if side.key == PAIRED_KEY else None):
                  index for index, side in enumerate(sides)}
        given = {
            places[key]: Given(whole_length(item["length"]),
                               int(item["axis"]), item.get("fill"))
            for key, item in kept.items() if key in places
        }
        return given
    if isinstance(value, str) and "=" in value:
        value = dict(
            (part.partition("=")[0].strip(), part.partition("=")[2])
            for part in value.replace("、", ",").split(",") if part.strip()
        )
    if not isinstance(value, dict):
        return {first: Given(whole_length(value))}

    # 種類の名前が先. input と target は, 種類の名前が無いデータでも使える
    known = {side.key: index for index, side in enumerate(sides)
             if side.key != PAIRED_KEY}
    known |= {side.word: index for index, side in enumerate(sides)}
    strange = [str(name) for name in value if name not in known]
    if strange:
        raise ValueError(
            f"読み込みの設定「{OPTION_NAMES[LENGTH_OPTION]}」に書いた「"
            f"{'、'.join(strange)}」の配列がありません (今ある配列: "
            f"{'、'.join(side.word for side in sides)})。"
        )
    given = {known[name]: Given(whole_length(length))
             for name, length in value.items()}

    return given


def is_slip(total: int, odd: int) -> bool:
    """
    長さの違う件が, 書き間違いか壊れたファイルと思えるほど少ないかを返す関数

    Parameters
    ----------
    total: int
        全ての件の数
    odd: int
        長さの違う件の数

    Returns
    ----------
    slip: bool
        少なければ True (1 件も無ければ False)
    """
    slip = 0 < 2 * odd < total - odd and (
        odd <= SLIP_COUNT or odd <= SLIP_SHARE * total
    )

    return slip


def apart_items(
    one: list[Optional[int]], other: list[Optional[int]]
) -> Optional[list[int]]:
    """
    2 種類の配列の元の長さが, どの件でも同じかを比べる関数

    Parameters
    ----------
    one: list[Optional[int]]
        件ごとの長さ
    other: list[Optional[int]]
        もう一方の, 件ごとの長さ

    Returns
    ----------
    apart: Optional[list[int]]
        同じ長さにそろえる組なら, 長さの違う件の番号 (書き間違いと思えるほど少ない
        ときだけ. 無ければ空). 違う長さの配列なら None
    """
    both = [index for index, pair in enumerate(zip(one, other))
            if None not in pair]
    apart = [index for index in both if one[index] != other[index]]
    if not both or apart and not is_slip(len(both), len(apart)):
        return None

    return apart


def group_lengths(
    lengths: dict[int, list[Optional[int]]]
) -> list[dict[int, list[int]]]:
    """
    どの件でも元の長さが同じ配列を, 1 つの組にまとめる関数

    Parameters
    ----------
    lengths: dict[int, list[Optional[int]]]
        種類の番号から, 件ごとの長さ (長さの違う種類だけ)

    Returns
    ----------
    groups: list[dict[int, list[int]]]
        組ごとの, 種類の番号から, 組の先頭の種類と長さの違う件の番号
    """
    groups: list[dict[int, list[int]]] = []
    for index, counts in lengths.items():
        for group in groups:
            apart = apart_items(lengths[next(iter(group))], counts)
            if apart is not None:
                group[index] = apart
                break
        else:
            groups.append({index: []})

    return groups


def advised_length(counts: list[int]) -> int:
    """
    長い件が一部だけのデータに勧める長さを返す関数

    Parameters
    ----------
    counts: list[int]
        件ごとの長さ

    Returns
    ----------
    length: int
        COVERED の割合の件が切れずに入る長さ (真ん中の長さの LONG_RATIO 倍まで)
    """
    ordered = sorted(counts)
    covered = ordered[ceil(COVERED * len(ordered)) - 1]
    length = min(covered, int(LONG_RATIO * median(ordered)))

    return length


def rounded(length: float) -> int:
    """
    メモリに載る長さを, 書きやすい数に切り下げる関数

    Parameters
    ----------
    length: float
        長さ

    Returns
    ----------
    lower: int
        上の 2 桁だけを残した数
    """
    whole = int(length)
    unit = 10 ** max(len(str(whole)) - 2, 0)
    lower = whole // unit * unit

    return lower


def option_text(sides: list[Side], lengths: dict[int, int]) -> str:
    """
    そろえる長さの設定に書く文字を作る関数

    Parameters
    ----------
    sides: list[Side]
        配列の種類
    lengths: dict[int, int]
        組の先頭の種類の番号から, 長さ

    Returns
    ----------
    text: str
        1 つなら数だけ, 2 つ以上なら「mel=300, wave=76800」の形
    """
    text = str(next(iter(lengths.values()))) if len(lengths) == 1 else (
        ", ".join(f"{sides[index].word}={length}"
                  for index, length in lengths.items())
    )

    return text


def check_slips(
    side: Side, counts: list[Optional[int]], axis: int
) -> None:
    """
    少しの件だけ長さの違うデータを, ファイルの名前を挙げて止める関数

    Parameters
    ----------
    side: Side
        配列の種類
    counts: list[Optional[int]]
        件ごとの長さ
    axis: int
        長さの違う軸

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        ほとんどの件が同じ長さで, 少しだけ違う場合
    """
    held = [(place, count) for place, count in zip(side.places, counts)
            if count is not None]
    usual, most = Counter(count for _, count in held).most_common(1)[0]
    odd = [f"{place} は {count:,}" for place, count in held if count != usual]
    if not is_slip(len(held), len(odd)):
        return
    axes = len(next(shape for shape in side.shapes if shape is not None))
    raise ValueError(
        f"{side.label}の {len(held):,} 件のうち {most:,} 件は{axis_text(axis, axes)}"
        f"が {usual:,} で、{len(odd):,} 件だけ違います (例: "
        f"{named_examples(odd)})。書き間違いか、壊れたファイルかもしれないので、"
        "そろえずに止めました。そのファイルを直すか、フォルダから外してください。"
        "このまま使うなら、読み込みの設定「"
        f"{OPTION_NAMES[LENGTH_OPTION]}」に {usual} と書いてください。短い件は後ろ"
        "を埋め、長い件は後ろを切ります。"
    )


def check_apart(
    sides: list[Side], lengths: dict[int, list[Optional[int]]],
    group: dict[int, list[int]], length: int
) -> None:
    """
    同じ長さのはずの配列で, 少しの件だけ長さの違うデータを止める関数

    Parameters
    ----------
    sides: list[Side]
        配列の種類
    lengths: dict[int, list[Optional[int]]]
        種類の番号から, 件ごとの長さ
    group: dict[int, list[int]]
        group_lengths の組
    length: int
        そろえる長さ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        長さの違う件がある場合
    """
    first = next(iter(group))
    for index, apart in group.items():
        if not apart:
            continue
        one, other = sides[first], sides[index]
        shown = [
            f"{one.places[item]} は {lengths[first][item]:,}、"
            f"{other.places[item]} は {lengths[index][item]:,}"
            for item in apart
        ]
        raise ValueError(
            f"{joined([one.label, other.label])}は、ほとんどの件で長さが同じで"
            "すが、"
            f"{len(apart):,} 件だけ違います (例: {named_examples(shown)})。時刻が"
            "ずれているか、壊れたファイルかもしれないので、そろえずに止めまし"
            "た。そのファイルを直すか、フォルダから外してください。このまま使うな"
            f"ら、読み込みの設定「{OPTION_NAMES[LENGTH_OPTION]}」に {length} と書"
            "いてください。"
        )


def usual_shape(side: Side) -> tuple:
    """
    最も多い 1 件の形を返す関数

    Parameters
    ----------
    side: Side
        配列の種類

    Returns
    ----------
    shape: tuple
        形 (配列が無ければ空)
    """
    held = Counter(shape for shape in side.shapes if shape is not None)
    shape = held.most_common(1)[0][0] if held else ()

    return shape


def fitted_shape(shape: tuple, axis: int, length: int) -> tuple:
    """
    1 つの軸の長さを替えた形を返す関数

    Parameters
    ----------
    shape: tuple
        元の形
    axis: int
        替える軸
    length: int
        長さ

    Returns
    ----------
    fitted: tuple
        替えた形
    """
    fitted = (*shape[:axis], length, *shape[axis + 1:])

    return fitted


def check_room(
    sides: list[Side], axes: dict[int, int],
    lengths: dict[int, list[Optional[int]]],
    groups: list[dict[int, list[int]]], chosen: dict[int, int],
    room: Optional[float]
) -> None:
    """
    そろえた後の配列がメモリに載るかを, 中身を読む前に確かめる関数

    Parameters
    ----------
    sides: list[Side]
        配列の種類
    axes: dict[int, int]
        そろえる種類の番号から, 軸
    lengths: dict[int, list[Optional[int]]]
        種類の番号から, 件ごとの長さ
    groups: list[dict[int, list[int]]]
        group_lengths の結果
    chosen: dict[int, int]
        種類の番号から, そろえる長さ
    room: Optional[float]
        使えるメモリ (分からなければ None)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        載らない場合 (勧める長さを添える. 短くしても載らなければ何もしない. 件を減
        らすように伝えるのは, 読み込みの共通の確認)
    """
    if room is None:
        return
    count = len(sides[0].shapes)
    fixed, moved = 0, 0
    for index, side in enumerate(sides):
        shape = usual_shape(side)
        size = MEMORY_FACTOR * count * side.width
        if index in chosen:
            shape = fitted_shape(shape, axes[index], chosen[index])
            moved += size * prod(shape)
        else:
            fixed += size * prod(shape)
    whole = fixed + moved
    if whole <= room or fixed >= room:
        return

    # 組が 2 つ以上なら, 同じ割合で短くして, 時刻の対応を保つ
    share = (room - fixed) / moved
    first = [next(iter(group)) for group in groups]
    main = first[0]
    held = [item for item in lengths[main] if item is not None]
    share = min(share, advised_length(held) / chosen[main])
    advice = {index: rounded(share * chosen[index]) for index in first}
    if not min(advice.values()):
        return
    cut = sum(item > advice[main] for item in held)
    size = (fixed + moved * advice[main] / chosen[main]) / 2 ** 30
    names = "、".join(
        f"{sides[index].label}を {chosen[index]:,}" for index in first
    )
    raise ValueError(
        f"件ごとに長さが違うので、{names} にそろえると、学習でメモリに載りません "
        f"({count:,} 件で {whole / 2 ** 30:.1f} GB の見込み。使えるのは "
        f"{room / 2 ** 30:.1f} GB まで)。読み込みの設定「"
        f"{OPTION_NAMES[LENGTH_OPTION]}」に {option_text(sides, advice)} と書く"
        f"と、{size:.1f} GB の見込みになります。それより長い {cut:,} 件は、後ろを"
        "切ります。"
    )


def plan_lengths(
    sides: list[Side], options: dict, room: Optional[float] = None,
    doubt: Optional[Callable[[list[Optional[int]]], bool]] = None,
    whole: Optional[Callable[[Side], Optional[tuple]]] = None
) -> list[Optional[dict]]:
    """
    件ごとに長さの違う配列を, どの長さにそろえるかを決める関数

    Parameters
    ----------
    sides: list[Side]
        1 件に使う配列の種類 (先頭は入力)
    options: dict
        読み込みの設定
    room: Optional[float] = None
        学習に使えるメモリのバイト数 (分からなければ None)
    doubt: Optional[Callable[[list[Optional[int]]], bool]] = None
        長さを選んでいないときに, 件ごとの長さから, ほかの読み方のデータに見えるか
        を返す関数 (True ならそろえない. None なら見ない)
    whole: Optional[Callable[[Side], Optional[tuple]]] = None
        値が全て整数の配列なら, 値の最小と最大を返す関数 (返せば, 平均でなく 0 で埋
        める. None なら見ない)

    Returns
    ----------
    plans: list[Optional[dict]]
        sides の順の, そろえ方 (そろえない配列は None). axis (元の並びの軸の番
        号), length (そろえる長さ), fill, cut (FILLS と CUTS の値), shortest,
        median, longest (元の長さの, 一番短い, 真ん中, 一番長い値), long_items
        (length より長い件の数), blank (埋めた所の割合). 長い件が一部だけなら
        advised (勧める長さ) も持つ. 同じ長さの組の配列で, 少しの件だけ長さが違え
        ば, apart (その件の数) と apart_examples も持つ. 値が全て整数なので平均の代
        わりに 0 で埋めた配列は, 0 と 1 だけでなければ whole (True) も持つ

    Raises
    ----------
    ValueError
        設定の値が読めない場合, 少しの件だけ長さが違う場合, そろえるとメモリに載ら
        ない場合, 長さが 0 の配列がある場合
    """
    plans: list[Optional[dict]] = [None] * len(sides)
    varied = [varied_axes(side.shapes) for side in sides]
    uneven = [index for index, axes in enumerate(varied)
              if axes is not None and len(axes) == 1]
    given = given_lengths(
        options.get("item_length"), sides, uneven[0] if uneven else 0
    )
    fill = choice_of(options.get("length_fill"), FILL_OPTION, FILLS)
    cut = choice_of(options.get("length_cut"), CUT_OPTION, CUTS)
    if not given and not uneven:
        return plans

    # そろえる軸. 全ての件が同じ形でも, 長さを書いてあれば一番長い軸をそろえる
    axes = {index: varied[index][0] for index in uneven}
    for index, wanted in given.items():
        shape, found = usual_shape(sides[index]), varied[index]
        axis = wanted.axis if wanted.axis is not None else axes.get(
            index, None if not shape or found else shape.index(max(shape))
        )
        if axis is not None and found is not None and axis < len(shape) and (
            {*found} <= {axis}
        ):
            axes[index] = axis
    lengths = {
        index: [None if shape is None else shape[axes[index]]
                for shape in sides[index].shapes] for index in sorted(axes)
    }
    check_blank(sides, lengths)

    # 長さを書いていない組は, 一番長い件に合わせる
    groups, chosen = [], {}
    for group in group_lengths(lengths):
        written = {given[index].length for index in group if index in given}
        if len(written) > 1 and all(
            given[index].axis is None for index in group if index in given
        ):
            names = "と".join(sides[index].word for index in group)
            raise ValueError(
                f"{names} は、どの件でも元の長さが同じです。時刻がずれないように"
                f"、読み込みの設定「{OPTION_NAMES[LENGTH_OPTION]}」には、同じ長さ"
                "を書いてください。"
            )
        longest = max(item for index in group for item in lengths[index]
                      if item is not None)
        if not written and not is_plain(
            sides, axes, lengths, group, longest, doubt
        ):
            continue
        groups.append(group)
        chosen |= {
            index: given[index].length if index in given
            else max(written, default=longest) for index in group
        }
    if not groups:
        return plans
    check_room(sides, axes, lengths, groups, chosen, room)
    for index, apart in (item for group in groups for item in group.items()):
        filled = given[index].fill if index in given else None
        found = whole(sides[index]) if (
            filled is None and fill == "mean" and whole is not None
        ) else None
        if filled is None:
            filled = fill if found is None else "zero"
        plans[index] = {
            "axis": axes[index], "length": chosen[index], "fill": filled,
            "cut": cut, **length_counts(lengths[index], chosen[index]),
            **({"apart": len(apart), "apart_examples": [
                str(sides[index].places[item]) for item in apart[:3]
            ]} if apart else {}),
            **({} if found is None or 0 <= found[0] <= found[1] <= 1
               else {"whole": True}),
        }

    return plans


def check_blank(
    sides: list[Side], lengths: dict[int, list[Optional[int]]]
) -> None:
    """
    入力か正解に長さが 0 の配列があれば, ファイルの名前を挙げて止める関数

    ほかの種類は, 使うまで止めない (前から, 形の違う件として伝えている)

    Parameters
    ----------
    sides: list[Side]
        配列の種類
    lengths: dict[int, list[Optional[int]]]
        種類の番号から, 件ごとの長さ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        長さが 0 の配列がある場合
    """
    empty = [str(place) for index, counts in lengths.items()
             if sides[index].key != PAIRED_KEY
             for place, count in zip(sides[index].places, counts)
             if count == 0]
    if empty:
        raise ValueError(
            f"長さが 0 の配列が {len(empty):,} 件あります (例: "
            f"{named_examples(empty)})。値のあるファイルに直すか、フォルダから外し"
            "てください。"
        )


def is_plain(
    sides: list[Side], axes: dict[int, int],
    lengths: dict[int, list[Optional[int]]], group: dict[int, list[int]],
    longest: int, doubt: Optional[Callable[[list[Optional[int]]], bool]]
) -> bool:
    """
    長さを選んでいなくても, 一番長い件に合わせてよい組かを返す関数

    Parameters
    ----------
    sides: list[Side]
        配列の種類
    axes: dict[int, int]
        種類の番号から, そろえる軸
    lengths: dict[int, list[Optional[int]]]
        種類の番号から, 件ごとの長さ
    group: dict[int, list[int]]
        group_lengths の組
    longest: int
        組の一番長い件
    doubt: Optional[Callable[[list[Optional[int]]], bool]]
        ほかの読み方のデータに見えるかを返す関数

    Returns
    ----------
    plain: bool
        そろえてよければ True

    Raises
    ----------
    ValueError
        入力か正解で, 少しの件だけ長さが違う場合
    """
    if any(len(usual_shape(sides[index])) > AUTO_AXES for index in group):
        return False
    if 0 in group and doubt is not None and doubt(lengths[0]):
        return False
    if all(sides[index].key == PAIRED_KEY for index in group):
        # 入力と正解のほかの種類で, 少しだけ形の違う件は, 前から件ごとに伝えている
        counts = [Counter(item for item in lengths[index] if item is not None)
                  for index in group]
        plain = not any(group.values()) and not any(
            0 in found or is_slip(
                sum(found.values()), sum(found.values()) - max(found.values())
            ) for found in counts
        )
        return plain
    for index in group:
        check_slips(sides[index], lengths[index], axes[index])
    check_apart(sides, lengths, group, longest)

    return True


def length_counts(counts: list[Optional[int]], length: int) -> dict:
    """
    元の長さの幅と, 切った件と埋めた所の量を数える関数

    Parameters
    ----------
    counts: list[Optional[int]]
        件ごとの元の長さ
    length: int
        そろえる長さ

    Returns
    ----------
    found: dict
        shortest, median, longest, long_items, advised, blank (plan_lengths の項
        目)
    """
    held = [item for item in counts if item is not None]
    kept = sum(min(item, length) for item in held)
    found = {
        "shortest": min(held), "median": float(median(held)),
        "longest": max(held),
        "long_items": sum(item > length for item in held),
        **({"advised": advised_length(held)}
           if max(held) > LONG_RATIO * median(held) else {}),
        "blank": round(1 - kept / (length * len(held)), 4),
    }

    return found


def add_length_columns(
    frame: pd.DataFrame, sides: list[Side], plans: list[Optional[dict]]
) -> tuple[pd.DataFrame, list[Optional[dict]]]:
    """
    そろえた配列の元の長さを, 表の列に足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        件の行
    sides: list[Side]
        配列の種類
    plans: list[Optional[dict]]
        plan_lengths の結果

    Returns
    ----------
    added: tuple[pd.DataFrame, list[Optional[dict]]]
        列を足した行と, 列の名前 (column) を足したそろえ方. 列の名前は, 入力なら
        length, ほかは target_length や wave_length. どの件でも同じ長さの配列は, 前
        の列を一緒に使う. 表に同じ名前の列があれば, 前に array_ を付ける
    """
    taken, named = {*map(str, frame.columns)}, []
    held: dict[str, list[Optional[int]]] = {}
    for side, plan in zip(sides, plans):
        if plan is None:
            named.append(None)
            continue
        counts = [None if shape is None else shape[plan["axis"]]
                  for shape in side.shapes]
        column = next((name for name, known in held.items()
                       if all(item in (None, other) for item, other
                              in zip(counts, known))), None)
        if column is None:
            head = {INPUT_KEY: "", TARGET_KEY: "target_"}.get(
                side.key, f"{side.word}_"
            )
            column = f"{head}{LENGTH_COLUMN}"
            while column in taken:
                column = f"array_{column}"
            taken.add(column)
            held[column] = counts
            frame = frame.assign(**{column: pd.Series(
                counts, index=frame.index,
                dtype="float64" if None in counts else "int64"
            )})
        named.append({**plan, "column": column})

    return frame, named


def fitted_arrays(source: dict) -> list[tuple[str, str, int, dict]]:
    """
    長さをそろえた配列の, 種類と名前とそろえ方を並べる関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)

    Returns
    ----------
    found: list[tuple[str, str, int, dict]]
        INPUT_KEY か TARGET_KEY か PAIRED_KEY, 名前, 元の軸の数, そろえ方 (fitted)
    """
    from ml_eda.arrayprep import raw_shape

    arrays = source.get("arrays") or {}
    found = [
        (key, str(arrays[key]["name"]), len(raw_shape(arrays[key])),
         arrays[key]["fitted"]) for key in (INPUT_KEY, TARGET_KEY)
        if (arrays.get(key) or {}).get("fitted")
    ] + [
        (PAIRED_KEY, str(item["place"]), len(item["shape"]), item["fitted"])
        for item in source.get("paired_arrays") or [] if item.get("fitted")
    ]

    return found


def length_columns(source: dict) -> list[str]:
    """
    元の長さを入れた列を返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)

    Returns
    ----------
    columns: list[str]
        列の名前 (長さをそろえていなければ空)
    """
    columns = [*dict.fromkeys(
        fitted["column"] for _, _, _, fitted in fitted_arrays(source)
    )]

    return columns


def kept_lengths(source: dict) -> dict:
    """
    新しいデータも学習と同じ長さにそろえるための, 読み込みの設定を返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)

    Returns
    ----------
    options: dict
        item_length (種類ごとの軸と長さと埋め方. 新しいデータが 1 件だけでも, どの軸
        かが分かるように軸も残す), length_fill, length_cut (長さをそろえていなければ
        空)
    """
    found = fitted_arrays(source)
    if not found:
        return {}
    kept: dict = {}
    for key, name, _, fitted in found:
        entry = {name: fitted[name] for name in ("axis", "length", "fill")}
        if key == PAIRED_KEY:
            kept.setdefault(key, {})[name] = entry
        else:
            kept[key] = entry
    first = found[0][3]
    options = {LENGTH_OPTION: kept, FILL_OPTION: first["fill"],
               CUT_OPTION: first["cut"]}

    return options


def fit_materials(source: dict, recipe: dict) -> None:
    """
    組の配列の入力データに, 読み込みで決めたそろえ方を書く関数

    新しい 1 件の入力データは, 書き出したレシピだけから学習と同じ形にする

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)
    recipe: dict
        レシピ (materials を書き換える)

    Returns
    ----------
    None
    """
    fitted = {item["column"]: item["fitted"]
              for item in source.get("paired_arrays") or []
              if item.get("fitted")}
    for material in recipe.get("materials") or []:
        material.pop("fitted", None)
        if material["kind"] == "array" and material["column"] in fitted:
            material["fitted"] = {
                key: fitted[material["column"]][key]
                for key in ("axis", "length", "fill", "cut")
            }


def length_findings(source: dict) -> list[dict]:
    """
    長さをそろえた配列の気付きを返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)

    Returns
    ----------
    findings: list[dict]
        fitted_lengths (元の長さが同じ配列の組ごとの, そろえ方), apart_lengths (同
        じ長さのはずの配列で, 長さの違う件), cut_times (長さの違う配列を別々に切っ
        たときの, 時刻の対応) の気付き (長さをそろえていなければ空)
    """
    groups: dict[str, list[tuple[str, str, int, dict]]] = {}
    for item in fitted_arrays(source):
        groups.setdefault(item[3]["column"], []).append(item)
    kinds = source.get("array_kinds") is not None
    firsts = [items[0] for items in groups.values()]
    findings = []
    for column, items in groups.items():
        findings.append(fitted_finding(column, items, kinds, (
            "" if len(groups) < 2
            else length_pairs(firsts, [item[3]["length"] for item in firsts])
        )))
        findings += [array_finding(
            "warning", "apart_lengths",
            f"{shown_name(key, name, kinds)}の {fitted['apart']:,} 件は、組になる"
            "配列と元の長さが違います (例: "
            f"{'、'.join(fitted['apart_examples'])})。時刻がずれていないかを確認し"
            "てください。", [column]
        ) for key, name, _, fitted in items if fitted.get("apart")]
    found = cut_finding(firsts, [*groups], kinds)
    findings += [] if found is None else [found]

    return findings


def length_pairs(
    items: list[tuple[str, str, int, dict]], lengths: list[int]
) -> str:
    """
    配列ごとの長さを, そろえる長さの設定に書く形の文字にする関数

    Parameters
    ----------
    items: list[tuple[str, str, int, dict]]
        fitted_arrays の結果のうち, 書く配列
    lengths: list[int]
        items の順の長さ

    Returns
    ----------
    text: str
        「mel=300, wave=76800」の形の文字
    """
    text = ", ".join(f"{item[1]}={length}"
                     for item, length in zip(items, lengths))

    return text


def cut_finding(
    items: list[tuple[str, str, int, dict]], columns: list[str], kinds: bool
) -> Optional[dict]:
    """
    元の長さの違う配列を別々に切って, 残した所の時間の長さが変わったときの気付きを
    返す関数

    Parameters
    ----------
    items: list[tuple[str, str, int, dict]]
        元の長さの列ごとの, 先頭の配列 (fitted_arrays の形)
    columns: list[str]
        items の順の, 元の長さの列
    kinds: bool
        種類の名前のある読み方か

    Returns
    ----------
    found: Optional[dict]
        cut_times の気付き (配列が 1 つか, 切っていないか, どの配列も同じ割合を残し
        ていれば None)
    """
    plans = [item[3] for item in items]
    shares = [plan["length"] / plan["median"] for plan in plans]
    if len(items) < 2 or not any(plan["long_items"] for plan in plans) or (
        max(shares) <= SAME_SPAN * min(shares)
    ):
        return None
    kept = "、".join(
        f"{shown_name(key, name, kinds)}は {plan['length']:,}"
        for key, name, _, plan in items
    )
    advice = length_pairs(items, [
        max(round(min(shares) * plan["median"]), 1) for plan in plans
    ])
    found = array_finding(
        "warning", "cut_times",
        f"長さの違う配列を、それぞれの長さで切りました ({kept})。残した所の時間の長"
        "さが違うので、時刻の対応が崩れているかもしれません。同じ時間だけを残すな"
        f"ら、読み込みの設定「{OPTION_NAMES[LENGTH_OPTION]}」に {advice} と書いて"
        "ください。", columns
    )

    return found


def shown_name(key: str, name: str, kinds: bool) -> str:
    """
    配列の, 画面の文での呼び方を返す関数

    Parameters
    ----------
    key: str
        INPUT_KEY か TARGET_KEY か PAIRED_KEY
    name: str
        配列の名前
    kinds: bool
        種類の名前のある読み方か

    Returns
    ----------
    shown: str
        種類の名前があればその名前, 無ければ入力か正解
    """
    shown = f"{name} " if kinds else (
        "入力" if key == INPUT_KEY else "正解"
    )

    return shown


def joined(labels: list[str]) -> str:
    """
    配列の呼び方を「と」でつなぐ関数

    Parameters
    ----------
    labels: list[str]
        呼び方 (英字の名前は, 後ろに空白がある)

    Returns
    ----------
    text: str
        「入力と正解」か「mel と mouth 」の形の文字
    """
    text = ("と " if labels[0].endswith(" ") else "と").join(labels)

    return text


def filled_text(
    items: list[tuple[str, str, int, dict]], kinds: bool
) -> str:
    """
    元の長さが同じ配列の組の, 埋めた値を伝える文を返す関数

    Parameters
    ----------
    items: list[tuple[str, str, int, dict]]
        fitted_arrays の結果のうち, 列が同じもの
    kinds: bool
        種類の名前のある読み方か

    Returns
    ----------
    text: str
        「短い件は、後ろをその件の平均で埋めました」か, 埋めた値が配列ごとに違えば「短
        い件の後ろは、入力をその件の平均、正解を 0 で埋めました」の形の文字
    """
    held: dict[str, list[str]] = {}
    for key, name, _, fitted in items:
        held.setdefault(fitted["fill"], []).append(
            shown_name(key, name, kinds)
        )
    text = "短い件は、後ろを" + FILLS[next(iter(held))] if len(held) == 1 else (
        "短い件の後ろは、" + "、".join(
            f"{joined(names)}を{FILLS[fill]}" for fill, names in held.items()
        ).replace(" 、", "、")
    )
    text = f"{text}で埋めました"

    return text


def fitted_finding(
    column: str, items: list[tuple[str, str, int, dict]], kinds: bool,
    written: str
) -> dict:
    """
    元の長さが同じ配列の組の, そろえ方の気付きを返す関数

    Parameters
    ----------
    column: str
        元の長さの列
    items: list[tuple[str, str, int, dict]]
        fitted_arrays の結果のうち, 列が同じもの
    kinds: bool
        種類の名前のある読み方か
    written: str
        長さを変えるときに, 設定に書く形の例 (数だけでよければ空)

    Returns
    ----------
    found: dict
        fitted_lengths の気付き. 切った件か, 長い件が一部だけで埋めた所の多いデー
        タでは warning
    """
    key, name, axes, fitted = items[0]
    names = joined([shown_name(kind, word, kinds)
                    for kind, word, _, _ in items])
    length, blank, cut = (
        fitted["length"], fitted["blank"], fitted["long_items"]
    )
    where = axis_text(fitted["axis"], axes)
    whole = "一番長い件の " if length == fitted["longest"] else ""
    parts = [
        f"{names}は、件ごとに{where}が違うので ({fitted['shortest']:,} から "
        f"{fitted['longest']:,})、{whole}{length:,} にそろえました。"
        if fitted["shortest"] < fitted["longest"] else
        f"{names}の{where}を、{fitted['longest']:,} から {length:,} にしまし"
        "た。"
    ]
    if cut:
        parts.append(f"{length:,} より長い {cut:,} 件は、{CUTS[fitted['cut']]}の "
                     f"{length:,} だけを残しました。")
    if blank:
        share = f"{100 * blank:.0f}%" if blank >= 0.01 else "1% 未満"
        parts.append(
            f"{filled_text(items, kinds)} (埋めた所は全体の {share})。"
        )
    parts.append(f"元の長さは、列 {column} に入れました。")
    if blank and any(kind == TARGET_KEY for kind, _, _, _ in items):
        parts.append("正解の埋めた所も、学習の誤差に数えます。")
    long = not cut and "advised" in fitted
    option = f"読み込みの設定「{OPTION_NAMES[LENGTH_OPTION]}」に"
    example = f"{name}={fitted.get('advised')}" if written else (
        str(fitted.get("advised"))
    )
    form = f" {written} の形で" if written else "数を"
    parts.append(
        f"長い件が一部だけなので、{option} {example} と書くと、それより長い件の後"
        "ろを切って、埋める所を減らせます。" if long else
        f"長さを変えるときは、{option}{form}書いてください。"
    )
    zeros = [shown_name(kind, word, kinds)
             for kind, word, _, item in items if item.get("whole")]
    if blank and zeros:
        parts.append(
            f"{joined(zeros)}は値が全て整数なので 0 で埋めました。番号や印でない"
            f"なら、「{OPTION_NAMES[FILL_OPTION]}」に edge と書くと、端の値で埋め"
            "ます。"
        )
    if blank and any(item["fill"] == "mean" for _, _, _, item in items):
        parts.append(
            "音の波形のように、0 が無音や動きの無いことを表すなら、「"
            f"{OPTION_NAMES[FILL_OPTION]}」に zero と書くと、0 で埋めます。"
        )
    if key == INPUT_KEY and fitted["axis"] == 0 and axes > 1:
        parts.append(
            f"時刻ごとに 1 件にするなら、「{OPTION_NAMES[FRAMES_OPTION]}」を true "
            "にしてください。"
        )
    found = array_finding(
        "warning" if cut or long else "info", "fitted_lengths",
        "".join(parts), [column]
    )

    return found
