"""
画像どうし, 音声どうしのファイルの組 (ぼけた画像ときれいな画像, 混ざった音と
元の音, 続きの 2 枚の画像など)

組の相手は, 名前の 1 か所だけが違うファイル (blur/001.png と sharp/001.png,
001_blur.png と 001_sharp.png, 001/mix.wav と 001/voice.wav) か, 正解の表
metadata.csv の列か transforms.json の 1 枚の項目 (depth_file_path など) に場所
を書いたファイル. 片方を件とし, 相手の場所を表の列に入れて, 書き出しでは材料
(materials) の種類 image か audio として読む.
同じ名前のファイルがそろうフォルダは, クラスごとのフォルダのこともあるので,
読み込みの設定 folders で組を選んだときだけ組にし, ほかでは気付きで伝える.
数値の配列のフォルダを組として読むとき (arraykinds) と, 画像と音声のように種類の
違うファイルを組にするとき (mixedkinds) も, 同じ分け方の候補を使う
"""
import re
import struct
from collections import Counter
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import (
    Any, Container, Iterable, Mapping, NamedTuple, Optional, Union
)

import numpy as np
import pandas as pd

from ml_eda.cameras import (
    DEPTH_FILES, PLACE_KEY, FrameFiles, frame_files, match_photos, scene_depths
)
from ml_eda.data import Data
from ml_eda.loaders import check_inside, error_reason
from ml_eda.media import (
    CLOUD_EXTENSIONS, EXAMPLES, IMAGE_EXTENSIONS, IMAGE_LEVELS, METADATA_FILE,
    METADATA_KINDS, METADATA_TABLE, NUMBER_MODES, SPLIT_NAMES, image_header,
    labels_of, list_files, metadata_key, read_cloud, read_image
)
from ml_eda.names import OPTION_NAMES, PARAM_NAMES, quoted_step
from ml_eda.paired import (
    KEEP_ROWS, Group, describe_group, free_column, group_warnings,
    material_name, numbered, stem_key
)
from ml_eda.partnersteps import (
    fit_text, is_scattered, large_message, partner_fit, uneven_text
)
from ml_eda.runs import words_of

# 読み込みの設定 folders の値 (フォルダの名前をクラスにするか, 名前の 1 か所だけが
# 違うファイルを組にするか) と, 画面に出す名前. pair は名前の違う所を推定し, 続く 2
# つは, 推定が違ったときに選ぶ
FOLDER_WAYS = {
    "class": "クラス", "pair": "組",
    "pair_folder": "組 (フォルダごとに種類が違う)",
    "pair_file": "組 (ファイル名ごとに種類が違う)",
}

# folders の値ごとの, 組にしてよい名前の違う所 (Parts の way)
WAY_SPOTS = {
    "pair": ("folder", "name", "inside"), "pair_folder": ("folder",),
    "pair_file": ("name", "inside"),
}

# 組にする名前の数の上限 (これより多ければ, クラスか場面の名前とみる)
PART_LIMIT = 8

# 件にする側 (モデルの入力になることが多い側) の名前. 先に書いた語を優先する
MAIN_WORDS = (
    "input", "inputs", "x", "source", "src", "mix", "mixture", "mixed",
    "noisy", "noise", "blur", "blurred", "blurry", "degraded", "corrupted",
    "masked", "hazy", "rainy", "lr", "lq", "low", "before", "first", "left",
    "image", "images", "photo", "photos", "rgb", "入力", "混ざ", "混合",
    "雑音", "ノイズ", "ぼけ", "ぼか", "前",
)

# 相手の側 (正解になることが多い側) の名前
ANSWER_WORDS = (
    "target", "targets", "y", "output", "outputs", "gt", "truth", "label",
    "labels", "clean", "sharp", "hr", "hq", "high", "after", "second", "next",
    "right", "original", "depth", "正解", "出力", "元", "きれい", "後", "深度",
)

# 次の時刻の値の名前に付く語
NEXT_WORD, NEXT_LETTERS = "next", "次の"

# 1 語だけが違う 2 つの名前で, 前の側と後の側と分かる語の組. 語で分けられない名前
# は, 文字のまま入れ替えて比べる
TURN_WORDS = (
    ("start", "end"), ("begin", "end"), ("initial", "final"),
    ("before", "after"), ("input", "output")
)
TURN_LETTERS = (("始め", "終わり"), ("前", "後"))

# 件と相手が似ているかを調べる組の数の上限と, 似ていると言うのに要る組の数
ALIKE_LIMIT = 24
ALIKE_LEAST = 6

# 場所を書いた項目の名前から, 材料の名前にするときに除く終わり
FILE_KEY = f"_file{PLACE_KEY}"

# ミリメートルをメートルにする倍率
MILLIMETER = 0.001

# 数を書いた画像の, 範囲と 0 の割合を調べる枚数の上限
NUMBERS_LIMIT = 12

# 深度を書いた画像とみなす名前の語と, その語があっても深度でない名前の語
DEPTH_WORDS = ("depth", "深度")
NOT_DEPTH_WORDS = ("conf", "mask")

# 測れなかった所の印に使われることのある, 16 ビットの最大の値
MARK = 65535

# 65,535 を印とみなす, 次に大きい値までの間の広さ (65,535 に対する割合).
# 0 から 65,535 に伸ばした画像では間が狭い. 部屋の深度と視差, 滑らかな高さの
# 画像, 雑音の画像で測ると, 32 x 24 の 1 枚だけで最大 15 %, 12 枚をまとめると最
# 大 1.4 % だった. 印に使う深度では間が広い. ミリメートルなら 40 m まで測っても
# 39 %, 0.25 mm の単位で 9 m まで測っても 45 % 空く. その間の値にする
MARK_GAP = 0.25

# 浮動小数の画像で, 一番大きい値を印とみなす, 次に大きい値に対する倍率. 背景を
# 1e10 と書く CG の深度や, 65,504 と書く深度がある
FAR_TIMES = 10

# 浮動小数の深度で, 調べた画像に印が無いときに, 残りの画像や新しい写真のために書い
# ておく印. 深度は 0 より小さくならないので, 測った値とは重ならない
NEGATIVE_MARK = -1

# 印を整数で書く大きさの上限 (浮動小数の最大の値は 39 桁になる)
PLAIN_LIMIT = 1e15

# 間が狭くても, 印かもしれないと伝える, 65,535 の画素の割合. 伸ばした画像で
# 65,535 になるのは, 一番大きい画素だけ (32 x 24 の 1 枚で 0.13 %) のため
MARK_SHARE = 0.01

# 似ているかを調べるときの, 画像の縦横と, 音声から取る点の数と秒
THUMB_SIDE = 16
WAVE_POINTS = 4096
WAVE_SECONDS = 10.0

# 名前が使えないときの材料の名前と, 気付きの例
KIND_WORDS = {
    "image": {"base": "picture", "example": "ぼけた画像ときれいな画像"},
    "audio": {"base": "sound", "example": "混ざった音と元の音"},

    # 点群は, 写真の相手にするときだけ
    "pointcloud": {"base": "cloud", "example": ""},
}


class Top(NamedTuple):
    # 0 と数でない値を除いた, 一番大きい値, その値の画素の数と割合, 次に大きい値
    # (無ければ -inf)
    value: float
    count: int
    share: float
    rest: float


class Parts(NamedTuple):
    # 件にする側の名前と, 相手の名前
    main: str
    others: list[str]
    # 名前の違う所. folder (フォルダ), name (ファイルの名前の一部), inside
    # (件ごとのフォルダの中のファイルの名前)
    way: str
    # 件の場所から, 相手の名前ごとの場所
    places: dict[str, dict[str, str]]
    # 件の無い相手の場所 (相手の名前ごと) と, 組に関わらないファイル
    extra: dict[str, list[str]]
    outside: list[str]


def folder_way(chosen: Optional[str], more: tuple[str, ...] = ()) -> str:
    """
    読み込みの設定 folders の値を確かめて返す関数

    Parameters
    ----------
    chosen: Optional[str]
        設定の値
    more: tuple[str, ...] = ()
        FOLDER_WAYS のほかに選べる値 (数値の配列だけの読み方)

    Returns
    ----------
    way: str
        FOLDER_WAYS のキーか more の値 (無ければ class)

    Raises
    ----------
    ValueError
        知らない値の場合
    """
    way, ways = chosen or "class", (*FOLDER_WAYS, *more)
    if way not in ways:
        raise ValueError(
            f"読み込みの設定「{OPTION_NAMES['folders']}」は "
            f"{'、'.join(ways)} のどれかにしてください: {way}"
        )

    return str(way)


def is_known(name: str, words: tuple[str, ...]) -> list[int]:
    """
    名前に入っている語の, 一覧の中での順番を返す関数

    Parameters
    ----------
    name: str
        フォルダかファイルの名前
    words: tuple[str, ...]
        MAIN_WORDS か ANSWER_WORDS

    Returns
    ----------
    found: list[int]
        順番 (英字の語は, 区切られた語として入っているものだけ. 無ければ空)
    """
    tokens = re.findall(r"[a-z]+", name.lower())
    found = [index for index, word in enumerate(words)
             if (word in tokens if word.isascii() else word in name)]

    return found


def is_behind(name: str, names: Iterable[str]) -> bool:
    """
    並べた名前のうち, 後の時刻の側と名前で分かるものかを返す関数

    HDF5 のように名前の順に並ぶファイルでは, next_obs が obs より, temperature_end が
    temperature_start より前に来る. 並びの順だけで入力を選ぶと, 時刻が逆になる

    Parameters
    ----------
    name: str
        配列やファイルの名前
    names: Iterable[str]
        一緒に並ぶ名前

    Returns
    ----------
    behind: bool
        next の語か「次の」があるか, start と end のような 1 語だけが違う, 前の側の
        名前が names にあれば True
    """
    # 数字と英字でない文字は, 同じでなければ組とみなさない
    words, rest = words_of(name), re.findall(r"[^\W_A-Za-z]+", name)
    behind = NEXT_WORD in words or NEXT_LETTERS in name
    for other in names:
        parted = words_of(other)
        apart = [pair for pair in zip(parted, words) if pair[0] != pair[1]]
        behind = behind or len(parted) == len(words) and len(apart) == 1 and (
            apart[0] in TURN_WORDS
            and re.findall(r"[^\W_A-Za-z]+", other) == rest
        ) or any(
            back in name and other == name.replace(back, front, 1)
            for front, back in TURN_LETTERS
        )

    return behind


def front_names(names: list[str]) -> list[str]:
    """
    後の時刻の側と名前で分かるものを除いて, 名前を返す関数

    Parameters
    ----------
    names: list[str]
        名前

    Returns
    ----------
    fronts: list[str]
        is_behind でない名前 (1 つも無ければ, 元のまま)
    """
    fronts = [name for name in names if not is_behind(name, names)] or names

    return fronts


def main_part(names: list[str]) -> str:
    """
    組の名前のうち, 件にする側を選ぶ関数

    Parameters
    ----------
    names: list[str]
        名前 (番号の順)

    Returns
    ----------
    main: str
        入力によく使う名前か, 正解によく使う名前でない最初の名前
    """
    ranks = [(found[0], place) for place, name in enumerate(names)
             if (found := is_known(name, MAIN_WORDS))]
    if ranks:
        main = names[min(ranks)[1]]
        return main
    plain = [name for name in names if not is_known(name, ANSWER_WORDS)]
    main = (plain or names)[0]

    return main


def natural_key(name: str) -> list[tuple[int, str]]:
    """
    名前の中の数を数として並べるための鍵を返す関数

    Parameters
    ----------
    name: str
        名前

    Returns
    ----------
    key: list[tuple[int, str]]
        数の部分は数, ほかは文字の並び
    """
    key = [(int(part), "") if part.isdecimal() else (-1, part)
           for part in re.split(r"([0-9]+)", name)]

    return key


def divisions(
    places: list[str], depths: Mapping[str, int] = MappingProxyType({}),
    chosen: str = "pair", lone: bool = False
) -> list[tuple[str, dict]]:
    """
    ファイルの場所を, 名前の 1 か所とその残りに分ける分け方を並べる関数

    Parameters
    ----------
    places: list[str]
        読むディレクトリからの場所
    depths: Mapping[str, int] = MappingProxyType({})
        カメラの位置が付いた場面の写真なら, 場面のフォルダの深さ. 違う場面の写真
        と, 同じ場面を違う向きから撮った写真は, 組の相手ではない
    chosen: str = "pair"
        読み込みの設定 folders の値 (WAY_SPOTS のキー)
    lone: bool = False
        1 件にしか無い名前も入れるか (numbered)

    Returns
    ----------
    ways: list[tuple[str, dict]]
        違う所 (Parts の way. 設定が許すものだけ) と, 残りの名前から, その 1 か所
        の名前ごとの場所への辞書. 同じ名前が 2 つあれば, 先のものだけを入れる
    """
    keys = {place: stem_key(place) for place in places}
    depth = max((len(key) for key in keys.values()), default=1) - 1
    ways: list[tuple[str, dict]] = []

    # フォルダの 1 つが違い, ファイルの名前は同じ
    for spot in range(depth):
        groups: dict[Any, dict[str, str]] = {}
        for place, key in keys.items():
            if len(key) - 1 > spot >= depths.get(place, 0):
                rest = key[:spot] + key[spot + 1:]
                groups.setdefault(rest, {}).setdefault(key[spot], place)
        ways.append(("folder", groups))

    # フォルダの 1 つが違い, ファイルの名前は番号だけが同じ
    # (blur/blur_001.png と sharp/sharp_001.png)
    series = numbered(places, lone)
    for spot in range(depth):
        groups = {}
        for (folder, _), numbers in series.items():
            for number, found in numbers.items():
                if len(folder) > spot >= depths.get(found[0], 0):
                    rest = (folder[:spot] + folder[spot + 1:], number)
                    groups.setdefault(rest, {}).setdefault(
                        folder[spot], found[0]
                    )
        ways.append(("folder", groups))

    # 同じフォルダにあり, 番号のほかの部分が違う (001_blur.png と
    # 001_sharp.png)
    groups = {}
    for (folder, words), numbers in series.items():
        name = "_".join(filter(None, (word.strip("_-. ") for word in words)))
        for number, found in numbers.items():
            groups.setdefault((folder, number), {}).setdefault(name, found[0])
    ways.append(("name", groups))

    # 件ごとのフォルダの中で, ファイルの名前が違う (001/mix.wav と
    # 001/voice.wav)
    groups = {}
    for place, key in keys.items():
        if len(key) > 1 and place not in depths:
            groups.setdefault(key[:-1], {}).setdefault(key[-1], place)
    ways.append(("inside", groups))
    ways = [item for item in ways if item[0] in WAY_SPOTS[chosen]]

    return ways


def made_parts(
    places: list[str], way: str, groups: dict, names: list[str], main: str
) -> Parts:
    """
    選んだ分け方から, 件の場所ごとの相手の場所をまとめる関数

    Parameters
    ----------
    places: list[str]
        読むディレクトリからの場所
    way: str
        名前の違う所 (Parts の way)
    groups: dict
        残りの名前から, 名前ごとの場所への辞書 (divisions)
    names: list[str]
        件にする側と相手の名前
    main: str
        件にする側の名前

    Returns
    ----------
    parts: Parts
        分け方
    """
    others = [name for name in names if name != main]
    extra: dict[str, list[str]] = {}
    for held in groups.values():
        for name, place in held.items():
            if main not in held:
                extra.setdefault(name, []).append(place)
    inside = {place for held in groups.values() for place in held.values()}
    parts = Parts(
        main, others, way,
        {held[main]: {name: held[name] for name in others if name in held}
         for held in groups.values() if main in held},
        extra, [place for place in places if place not in inside]
    )

    return parts


def find_parts(
    places: list[str], whole: bool = True,
    depths: Mapping[str, int] = MappingProxyType({}), chosen: str = "pair"
) -> Optional[Parts]:
    """
    ファイルの場所から, 組にできる名前の分け方を 1 つ選ぶ関数

    Parameters
    ----------
    places: list[str]
        読むディレクトリからの場所
    whole: bool = True
        全てのファイルが, 欠けの無い組になる分け方だけを選ぶか. False なら,
        相手の無い件や, 組に関わらないファイルがあってもよい
    depths: Mapping[str, int] = MappingProxyType({})
        場面の写真なら, 場面のフォルダの深さ (divisions)
    chosen: str = "pair"
        読み込みの設定 folders の値 (WAY_SPOTS のキー)

    Returns
    ----------
    parts: Optional[Parts]
        分け方 (無ければ None). 学習用やテスト用のフォルダの違いは組にしない
    """
    best, found = (False, 0), None
    for way, groups in divisions(places, depths, chosen):
        names = sorted({name for held in groups.values() for name in held},
                       key=natural_key)
        if not 2 <= len(names) <= PART_LIMIT or "" in names or any(
            name.lower() in SPLIT_NAMES for name in names
        ):
            continue
        main = main_part(names)
        owners = [held for held in groups.values() if main in held]
        full = sum(len(held) == len(names) for held in owners)
        if whole:
            fits = full >= 2 and full * len(names) == len(places)
        else:
            joined = sum(len(held) > 1 for held in owners)
            fits = joined >= 1 and 2 * joined >= len(owners)

        # 組の名前によく使う語のある分け方を先に. 次に, 組の数の多いもの
        known = any(is_known(name, MAIN_WORDS + ANSWER_WORDS)
                    for name in names)
        if fits and (known, full) > best:
            best, found = (known, full), (way, groups, names, main)
    parts = None if found is None else made_parts(places, *found)

    return parts


def choose_parts(
    places: list[str], kind: str,
    depths: Mapping[str, int] = MappingProxyType({}), chosen: str = "pair",
    more: str = ""
) -> Parts:
    """
    読み込みの設定で組を選んだフォルダの, 名前の分け方を返す関数

    Parameters
    ----------
    places: list[str]
        ファイルの場所
    kind: str
        image か audio
    depths: Mapping[str, int] = MappingProxyType({})
        場面の写真なら, 場面のフォルダの深さ (divisions)
    chosen: str = "pair"
        読み込みの設定 folders の値 (WAY_SPOTS のキー)
    more: str = ""
        組にできないときの文の後ろに足す文

    Returns
    ----------
    parts: Parts
        分け方

    Raises
    ----------
    ValueError
        組にできるファイルが無い場合
    """
    parts = find_parts(places, False, depths, chosen)
    if parts is None:
        raise ValueError(no_parts_message(places[0], kind, chosen) + more)

    return parts


def no_parts_message(place: str, kind: str, chosen: str) -> str:
    """
    組にできるファイルが無いときの, 置き方と設定の直し方の文を作る関数

    Parameters
    ----------
    place: str
        読むファイルの 1 つの場所
    kind: str
        image か audio か array
    chosen: str
        読み込みの設定 folders の値 (WAY_SPOTS のキー)

    Returns
    ----------
    message: str
        画面の文 (名前の違う所を設定で選んでいれば, 選び直し方も)
    """
    noun, tail = METADATA_KINDS[kind]["noun"], PurePosixPath(place).suffix
    again = "" if chosen == "pair" else (
        f"今の設定は「{FOLDER_WAYS[chosen]}」です。違う所を決めずに読むなら「"
        f"{FOLDER_WAYS['pair']}」にしてください。"
    )
    message = (
        f"組にできる{noun}が見つかりません。{again}組にする{noun}を、a/001{tail} "
        f"と b/001{tail} のように、フォルダを分けて同じ名前で置くか、"
        f"001_a{tail} と 001_b{tail} のように、同じ番号の名前で置いてくだ"
        f"さい。クラスごとのフォルダなら、読み込みの設定「"
        f"{OPTION_NAMES['folders']}」を「{FOLDER_WAYS['class']}」にしてくだ"
        "さい。"
    )

    return message


def guess_pairs(
    path: Union[str, Path], kind: str, mixed: bool = False
) -> Optional[dict]:
    """
    フォルダの中のファイルが, 名前の 1 か所だけが違う組に見えるかを, 読み込む
    前に調べる関数

    Parameters
    ----------
    path: Union[str, Path]
        ディレクトリ
    kind: str
        image か audio
    mixed: bool = False
        画像と音声のように, 種類の違うファイルの組も調べるか (同じ種類の組と分かると
        きは調べない)

    Returns
    ----------
    guess: Optional[dict]
        main (件にする側の名前), others (相手の名前), names (組として読んだと
        きの相手の材料の名前. ほかの列と重なれば変わる), way (名前の違う所),
        count (相手のそろった組の数), alike (組とみなすか. 写真と深度の組は, 明
        るさの分かれ方が似ないことも多いので, 名前で分かれば True. ほかは, 同じ
        組どうしの中身が, ほかの組より似ているかで, 組が少なくて分からなければ
        None). 組の形でないか, 相手の欠けた件があって alike が True でなければ
        None. 種類の違う組なら, mixedkinds.mixed_guess の結果
    """
    path = Path(path)
    if not path.is_dir():
        return None
    files = list_files(path, extensions_of(kind), IMAGE_LEVELS)
    if kind == "image":
        files, _ = split_frames(path, files, None)
    guess = described_guess(
        path, kind, [file.relative_to(path).as_posix() for file in files]
    )
    if mixed and not (guess and guess["alike"]):
        # 種類の違う組の部品は, この部品を使う側なので使うときに読む
        from ml_eda.mixedkinds import mixed_guess

        guess = mixed_guess(path, kind) or guess

    return guess


def described_guess(
    root: Path, kind: str, places: list[str]
) -> Optional[dict]:
    """
    ファイルの場所から, 組に見えるかの記録を作る関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    kind: str
        image か audio
    places: list[str]
        ファイルの場所

    Returns
    ----------
    guess: Optional[dict]
        guess_pairs の記録
    """
    # 相手の欠けた件があれば, 中身も似ているか, 名前で写真と深度の組と分かるときだけ
    # 組とみなす (枚数の違うクラスのフォルダに, 同じ番号を付けたデータが多いため)
    depths = scene_depths(root, places, None) if kind == "image" else {}
    whole = find_parts(places, True, depths)
    parts = whole or find_parts(places, False, depths)
    if parts is None:
        return None
    alike = (kind == "image" and bool(
        depth_parts([parts.main, *parts.others])
    )) or is_alike(root, kind, parts)
    if whole is None and not alike:
        return None
    used: set[str] = set()
    names = [material_name(name, used, KIND_WORDS[kind]["base"])
             for name in parts.others]
    guess = {
        "main": parts.main, "others": parts.others, "names": names,
        "way": parts.way,
        "count": len(full_pairs(parts)), "alike": alike
    }

    return guess


def full_pairs(parts: Parts) -> list[tuple[str, dict[str, str]]]:
    """
    全ての相手がそろった件を並べる関数

    Parameters
    ----------
    parts: Parts
        分け方

    Returns
    ----------
    pairs: list[tuple[str, dict[str, str]]]
        件の場所と, 相手の名前ごとの場所
    """
    pairs = [(place, held) for place, held in parts.places.items()
             if len(held) == len(parts.others)]

    return pairs


def kind_of(place: str) -> Optional[str]:
    """
    ファイルの場所の拡張子から, 1 件の種類を返す関数

    Parameters
    ----------
    place: str
        ファイルの場所

    Returns
    ----------
    kind: Optional[str]
        KIND_WORDS のキー (画像でも音声でも点群でもなければ None)
    """
    suffix = PurePosixPath(place).suffix.lower()
    kind = next((name for name in KIND_WORDS
                 if suffix in extensions_of(name)), None)

    return kind


def extensions_of(kind: str) -> tuple:
    """
    組にするファイルの拡張子を返す関数

    Parameters
    ----------
    kind: str
        image, audio, pointcloud のどれか

    Returns
    ----------
    extensions: tuple
        小文字の拡張子
    """
    # 音声の部品は, この部品を使う側なので使うときに読む
    from ml_eda.audio import AUDIO_EXTENSIONS

    kinds = {"image": IMAGE_EXTENSIONS, "pointcloud": CLOUD_EXTENSIONS}
    extensions = kinds.get(kind, AUDIO_EXTENSIONS)

    return extensions


def is_alike(root: Path, kind: str, parts: Parts) -> Optional[bool]:
    """
    同じ組の件と相手が, ほかの組の相手よりも似ているかを返す関数

    クラスごとのフォルダに 001.png から同じ番号を付けたデータも, 名前だけでは
    組に見える. 組なら, 中身の大まかな形が, 同じ番号どうしだけ似る

    Parameters
    ----------
    root: Path
        読むディレクトリ
    kind: str
        image か audio
    parts: Parts
        分け方

    Returns
    ----------
    alike: Optional[bool]
        どれかの相手で, 半分より多くの件の一番似た相手が同じ組なら True (読める
        組が ALIKE_LEAST より少なければ None)
    """
    places = full_pairs(parts)
    step = max(len(places) // ALIKE_LIMIT, 1)
    chosen = places[::step][:ALIKE_LIMIT]
    try:
        shown = {name: np.stack([
            outline(check_inside(root, root / place, place), kind)
            for place in ([item for item, _ in chosen] if name == parts.main
                          else [held[name] for _, held in chosen])
        ]) for name in (parts.main, *parts.others)}
    except Exception:
        # 1 つでも読めなければ, 似ているかは分からない
        return None
    if len(chosen) < ALIKE_LEAST:
        return None

    # 全ての件に共通の部分 (同じ背景など) を引いてから, 向きの近さで比べる
    units = {}
    for name, rows in shown.items():
        moved = rows - rows.mean(axis=0)
        size = np.linalg.norm(moved, axis=1, keepdims=True)
        units[name] = moved / np.maximum(size, 1e-12)
    order = np.arange(len(chosen))
    alike = any(
        2 * int((
            np.abs(units[parts.main] @ units[name].T).argmax(axis=1) == order
        ).sum()) > len(chosen)
        for name in parts.others
    )

    return alike


def outline(path: Path, kind: str) -> np.ndarray:
    """
    似ているかを比べるための, 中身の大まかな形を読む関数

    Parameters
    ----------
    path: Path
        ファイル
    kind: str
        image か audio

    Returns
    ----------
    values: np.ndarray
        画像は小さな灰色の画素, 音声は先頭の決まった秒から取った点の並び
    """
    if kind == "image":
        from PIL import Image

        image = Image.fromarray(read_image(path)).convert("L")
        values = np.asarray(
            image.resize((THUMB_SIDE, THUMB_SIDE), Image.BILINEAR),
            dtype=np.float64
        ).reshape(-1)
        return values
    from ml_eda.audio import read_audio

    # 周波数が違っても, 同じ時刻の値を比べる
    audio = read_audio(path, WAVE_SECONDS)
    mono = audio["samples"].astype(np.float64).mean(axis=1)
    times = np.linspace(0, len(mono) / audio["sample_rate"], WAVE_POINTS,
                        endpoint=False)
    values = np.interp(times * audio["sample_rate"], np.arange(len(mono)),
                       mono)

    return values


def file_head(root: Path, place: str, kind: str, base: Optional[Path]) -> dict:
    """
    組の相手の 1 件の形を調べる関数 (画像と音声は, 中身を読まずに調べる)

    Parameters
    ----------
    root: Path
        読むディレクトリ
    place: str
        読むディレクトリからの場所
    kind: str
        image, audio, pointcloud のどれか
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    head: dict
        shape (画像は色の数, 高さ, 幅. 音声はチャンネルの数, サンプルの数. 点群は点
        の数と 3), rate (音声のサンプリング周波数. ほかは None), mode (画像の色の形
        式. ほかは空), reason (読めない理由. 読めれば None) と, 点群では lost (位置
        が数でない点の数)
    """
    head: dict = {"shape": (), "rate": None, "reason": None, "mode": ""}
    try:
        file = check_inside(base, root / place, place)
        if kind == "image":
            info = image_header(file)
            if info["width"] is None:
                raise ValueError("壊れているか、読めない形式の画像です。")
            head["shape"] = (info["channels"], info["height"], info["width"])
            head["mode"] = info["mode"]
        elif kind == "pointcloud":
            points = read_cloud(file)["points"]
            lost = int((~np.isfinite(points).all(axis=1)).sum())
            if lost == len(points):
                raise ValueError("使える点が無い点群です。")
            head.update({"shape": (len(points), 3), "lost": lost})
        else:
            from ml_eda.audio import audio_chunks

            chunks = audio_chunks(file)
            head.update({"shape": (chunks["channels"], chunks["frames"]),
                         "rate": chunks["sample_rate"]})
    except (ValueError, OSError, ImportError, IndexError,
            struct.error) as error:
        head["reason"] = error_reason(error).removesuffix("。")

    return head


def table_groups(
    root: Path, frame: pd.DataFrame, kind: str, columns: list[str],
    found: dict[str, str]
) -> list[Group]:
    """
    正解の表の列のうち, 組の相手の場所を書いたものを組にする関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    frame: pd.DataFrame
        1 行が 1 件の表
    kind: str
        image か audio
    columns: list[str]
        正解の表から足した列
    found: dict[str, str]
        metadata_key でそろえた場所から, ファイルの場所

    Returns
    ----------
    groups: list[Group]
        値のある行が全て, 同じ種類のファイルの場所の列の組 (見つからない
        ファイルの件は None. 1 つも見つからない列は組にしない)
    """
    groups = []
    for name in columns:
        keys = [metadata_key(value) for value in frame[name]]
        given = [key for key in keys if key]
        if not given or not all(
            Path(key).suffix.lower() in extensions_of(kind) for key in given
        ):
            continue
        places = [found.get(key) for key in keys]
        if any(places):
            groups.append(Group(name, name, "table", places, []))

    return groups


def frame_groups(
    paths: list[str], beside: Iterable[FrameFiles]
) -> list[Group]:
    """
    transforms.json が写真のほかに指す画像を組にする関数

    Parameters
    ----------
    paths: list[str]
        件の場所
    beside: Iterable[FrameFiles]
        項目ごとの画像 (split_frames)

    Returns
    ----------
    groups: list[Group]
        項目ごとの組 (件に 1 つも当たらない項目は組にしない). 列の名前は, 項目の
        名前から終わりの _file_path か _path を除いたもの
    """
    groups = [
        Group(
            item.key.removesuffix(FILE_KEY).removesuffix(PLACE_KEY)
            or item.key, item.key, "frame",
            [item.places.get(path) for path in paths], item.extra
        ) for item in beside
        if any(path in item.places for path in paths)
    ]

    return groups


def crossed_groups(
    frame: pd.DataFrame, crossed: Mapping[str, Mapping[str, str]]
) -> list[Group]:
    """
    正解の表の列のうち, 件と種類の違うファイルの場所を書いたものを組にする関数

    Parameters
    ----------
    frame: pd.DataFrame
        1 行が 1 件の表
    crossed: Mapping[str, Mapping[str, str]]
        列の名前から, 書いた場所 (metadata_key) ごとの, 相手の場所

    Returns
    ----------
    groups: list[Group]
        列ごとの組 (見つからないファイルの件は None)
    """
    groups = [
        Group(name, name, "table",
              [places.get(metadata_key(value)) for value in frame[name]], [])
        for name, places in crossed.items()
    ]

    return groups


def named_groups(paths: list[str], parts: Parts) -> list[Group]:
    """
    名前で決めた組の相手を, 相手の名前ごとの組にする関数

    Parameters
    ----------
    paths: list[str]
        件の場所
    parts: Parts
        分け方

    Returns
    ----------
    groups: list[Group]
        相手の名前ごとの組 (相手の無い件は None)
    """
    groups = [Group(
        name, name, parts.way,
        [parts.places[path].get(name) for path in paths],
        parts.extra.get(name, [])
    ) for name in parts.others]

    return groups


def attach_files(
    frame: pd.DataFrame, root: Path, kind: str, parts: Optional[Parts],
    columns: list[str], found: dict[str, str], base: Optional[Path],
    source: dict, beside: Iterable[FrameFiles] = (),
    crossed: Mapping[str, Mapping[str, str]] = MappingProxyType({}),
    same: Optional[Parts] = None, more: Optional[Parts] = None
) -> pd.DataFrame:
    """
    件と組になる画像か音声の場所を, 表の列に足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        1 行が 1 件の表 (列 path を持つ)
    root: Path
        読むディレクトリ
    kind: str
        image か audio
    parts: Optional[Parts]
        名前で決めた組 (組にしない読み方なら None)
    columns: list[str]
        正解の表から足した列
    found: dict[str, str]
        正解の表が指すファイルの, metadata_key でそろえた場所から, 場所
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)
    source: dict
        読み込みの記録に足すもの (attach_arrays が返した記録. depth_files は
        使って除く. 組があれば paired_files を, 組の置き方に合わないファイルがあ
        れば unpaired_files を足し, 組にした項目は cameras の unused から外す).
        paired_files の要素は, describe_group のキーのほかに, kind, main (件に
        した側の名前. 名前で組にしていなければ空), steps (色の数が混ざっていれば
        そろえる手順. 数の画像なら, 元の数のまま使う手順. 無ければ空), 数の画
        像なら numbers (numbers_record), 音声なら rate (最も多いサンプリング周波数)
        と rates (件と周波数が違う組の数), 件と種類が違えば main_kind (件の種類)
        と, 同じ種類の組にもできたなら rival (その組の名前 names と way)
    beside: Iterable[FrameFiles] = ()
        transforms.json が写真のほかに指す画像 (split_frames)
    crossed: Mapping[str, Mapping[str, str]] = MappingProxyType({})
        正解の表の列ごとの, 件と種類の違うファイル (mixedkinds.Mixed の columns)
    same: Optional[Parts] = None
        種類の違う組にしたときに, 組にもできた同じ種類のファイルの分け方
    more: Optional[Parts] = None
        parts が同じ種類の組のときに, 種類の違う相手も足す分け方

    Returns
    ----------
    frame: pd.DataFrame
        列を足した表
    """
    depths, used_keys = source.pop("depth_files", {}), set()
    paths = frame["path"].tolist()
    groups = [*table_groups(root, frame, kind, columns, found),
              *frame_groups(paths, beside), *crossed_groups(frame, crossed)]
    mains = [""] * len(groups)
    for held in (parts, more):
        if held is None:
            continue
        groups += named_groups(paths, held)
        mains += [held.main] * len(held.others)
    if not groups:
        return frame

    # 名前は, 読み込みが作る列, 正解の表の列, 組にした配列に重ねない
    taken = {*frame.columns, *METADATA_KINDS[kind]["made"], "label"}
    used = {item["name"].lower() for item in source.get("paired_arrays") or []}
    records, frame = [], frame.copy()

    # 件の側も 16 ビットなら, 片方だけ数の大きさが変わらないように, どちらも縮める
    plain = kind != "image" or not any(
        str(mode).startswith(NUMBER_MODES) for mode in frame["mode"]
    )
    for group, main in zip(groups, mains):
        # 組の相手の種類 (件と違うのは, 種類の違う組だけ)
        own = next((kind_of(place) for place in (*group.places, *group.extra)
                    if place is not None), None) or kind
        heads = {place: file_head(root, place, own, base)
                 for place in group.places if place is not None}
        if group.layout != "table":
            group = group._replace(column=free_column(group.column, taken))
        places, record = describe_group(
            root, paths, group,
            material_name(group.column, used, KIND_WORDS[own]["base"]), base,
            lambda _, place, __: (heads[place]["shape"], np.dtype("float32"),
                                  heads[place]["reason"])
        )
        read = [head for head in heads.values() if head["reason"] is None]
        record.update({
            "kind": own, "main": main,
            "steps": [{"op": "rgb"}] if own == "image" and len(
                {head["shape"][0] for head in read}
            ) > 1 else [],
            **({"main_kind": kind} if own != kind else {}),
            **({"rival": {"names": [same.main, *same.others],
                          "way": same.way}} if same is not None else {}),
        })
        written = {
            place: depth for place, depth
            in zip(match_photos([*depths], [*heads]), depths.values()) if place
        }
        used_keys |= {key for key, _ in written.values()} | (
            {group.place} if group.layout == "frame" else set()
        )
        if own == "image" and plain and read and all(
            head["mode"].startswith(NUMBER_MODES) for head in read
        ):
            record["numbers"] = numbers_record(
                root, {place: head["mode"] for place, head in heads.items()
                       if head["reason"] is None}, written,
                any(map(is_depth, [group.place, group.column,
                                   *{key for key, _ in written.values()}]))
            )
            record["steps"] = [{"op": "raw_values", **{
                key: record["numbers"][key] for key in ("scale", "missing")
                if record["numbers"][key] is not None
            }}]
        if own == "audio":
            # 周波数を比べる相手は, 件も音声ならその件の音声, ほかでは最も多い周波数
            rates = Counter(head["rate"] for head in read)
            common = rates.most_common(1)[0][0] if rates else None
            record.update({"rate": common, "rates": sum(
                place is not None and pd.notna(rate)
                and heads[place]["rate"] != rate
                for place, rate in zip(places, frame["sample_rate"].tolist())
            ) if kind == own else sum(
                head["rate"] != common for head in read
            )})
        if own != kind:
            record["fit"] = partner_fit(record, [
                heads[place] for place in places if place is not None
            ])
        frame[group.column] = pd.Series(places, dtype=object)
        records.append(record)
    source["paired_files"] = records
    cameras = source.get("cameras") or {}
    if "unused" in cameras:
        cameras["unused"] = [
            key for key in cameras["unused"] if key not in used_keys
        ]
    outside = [place for held in (parts, more) if held is not None
               for place in held.outside]
    if outside:
        source["unpaired_files"] = {
            "count": len(outside), "examples": outside[:EXAMPLES]
        }

    return frame


def is_depth(name: str) -> bool:
    """
    深度を書いた画像の名前かを返す関数

    Parameters
    ----------
    name: str
        フォルダか列か, カメラの位置のファイルの項目の名前

    Returns
    ----------
    depth: bool
        depth か深度の語が入れば True (深度の信頼度やマスクの名前なら False)
    """
    lowered = name.lower()
    depth = any(word in lowered for word in DEPTH_WORDS) and not any(
        word in lowered for word in NOT_DEPTH_WORDS
    )

    return depth


def depth_parts(names: list[str]) -> list[str]:
    """
    組の名前のうち, 写真などと組にした深度の画像の名前を返す関数

    Parameters
    ----------
    names: list[str]
        組の名前

    Returns
    ----------
    depths: list[str]
        深度の画像の名前 (どの名前も深度なら, 深度ごとのクラスかもしれないので空)
    """
    depths = [name for name in names if is_depth(name)]
    depths = [] if len(depths) == len(names) else depths

    return depths


def top_of(numbers: np.ndarray) -> Top:
    """
    画像 1 枚の, 一番大きい値と次に大きい値を調べる関数

    Parameters
    ----------
    numbers: np.ndarray
        元の数

    Returns
    ----------
    top: Top
        0 と数でない値を除いた値 (1 つも無ければ, 値は -inf で画素の数は 0)
    """
    held = numbers[np.isfinite(numbers) & (numbers != 0)]
    value = float(held.max(initial=-np.inf))
    below = held[held < value]
    count = int(held.size - below.size)
    top = Top(value, count, count / max(numbers.size, 1),
              float(below.max(initial=-np.inf)))

    return top


def joined_top(tops: list[Top]) -> Top:
    """
    画像ごとの一番大きい値を, 1 つにまとめる関数

    Parameters
    ----------
    tops: list[Top]
        画像ごとの値

    Returns
    ----------
    top: Top
        全ての画像の中の値 (割合は, 画像ごとの割合の平均)
    """
    value = max((top.value for top in tops), default=-np.inf)
    same = [top for top in tops if top.value == value]
    joined = Top(
        value, sum(top.count for top in same),
        sum(top.share for top in same) / max(len(tops), 1),
        max((top.rest if top.value == value else top.value for top in tops),
            default=-np.inf)
    )

    return joined


def numbers_mark(
    top: Top, low: Top, whole: bool, depth: bool
) -> tuple[Optional[float], float, bool]:
    """
    測れなかった所の印に見える数を決める関数

    Parameters
    ----------
    top: Top
        調べた画像の一番大きい値
    low: Top
        符号を逆にした画像の一番大きい値 (元の一番小さい値)
    whole: bool
        整数の画像だけか
    depth: bool
        名前から深度と分かるか

    Returns
    ----------
    result: tuple[Optional[float], float, bool]
        印に見える数 (無ければ None), その画素の割合, ほかの値から離れているか
    """
    share = top.share if top.value == MARK else 0.0
    if whole:
        # 0 と 65,535 しか無い画像は, 測った値が無いので, 離れているとしない (マ
        # スクなど)
        most = top.rest if share else top.value
        apart = -np.inf < most <= MARK * (1 - MARK_GAP)
        return MARK, share, apart
    if (share and 0 < top.rest <= MARK * (1 - MARK_GAP)) or (
        top.count > 1 and 0 < FAR_TIMES * top.rest < top.value
    ):
        return top.value, top.share, True
    if depth and low.value > 0:
        # 負の数が 1 通りで, 測った値もあるときだけ
        single = -np.inf < low.rest <= 0
        found = (-low.value, low.share, True) if single else (None, 0.0, False)
        return found
    found = (NEGATIVE_MARK if depth and top.count else None, 0.0, depth)

    return found


def numbers_record(
    root: Path, modes: Mapping[str, str],
    depths: Mapping[str, tuple[str, Optional[float]]], depth: bool
) -> dict:
    """
    1 色の 16 ビットか浮動小数の画像の, 数の範囲と単位を調べる関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    modes: Mapping[str, str]
        読める画像の場所から, 色の形式 (1 つ以上)
    depths: Mapping[str, tuple[str, Optional[float]]]
        カメラの位置のファイルに書いた深度の画像の場所から, 場所を書いたキーと,
        メートルにするために掛ける数 (書いていなければ None)
    depth: bool
        名前から深度と分かるか

    Returns
    ----------
    record: dict
        scale (メートルにするために掛ける数. 分からないか, 画像ごとに違えば
        None), missing (測れなかった所の印とみなして 0 に直す数. 無ければ
        None), mark (印に見える数. 深度と分からない画像では, 伝えるだけ. 無けれ
        ば None), seen (調べた画像の数), least と most (0 でない値の最小と最大.
        印がほかの値から離れていれば, 印も除く. 掛ける前の数), zeros (0 か, 数で
        ない画素の割合), marks (印に見える数の画素の割合)
    """
    # Nerfstudio のキーに書いた整数の深度は, 単位が無ければ, 決まりのミリメートル
    # とみなす. ほかのキー (depth_path など) には, 単位の決まりが無い
    known = set()
    for place, mode in modes.items():
        key, scale = depths.get(place, ("", None))
        known.add(MILLIMETER if (
            scale is None and key in DEPTH_FILES and not mode.startswith("F")
        ) else scale)
    places = [*modes]
    step = max(len(places) // NUMBERS_LIMIT, 1)
    whole = not any(mode.startswith("F") for mode in modes.values())
    zeros, tops, lows = [], [], []
    for place in places[::step][:NUMBERS_LIMIT]:
        try:
            numbers = read_image(root / place).numbers
        except Exception:
            # 途中で切れた画像は, 書き出すときに理由と一緒に伝える
            continue
        given = np.isfinite(numbers) & (numbers != 0)
        zeros.append(1 - int(given.sum()) / max(numbers.size, 1))
        tops.append(top_of(numbers))
        lows.append(top_of(-numbers))
    top, low = joined_top(tops), joined_top(lows)
    mark, marks, apart = numbers_mark(top, low, whole, depth)
    lost = bool(marks) and apart
    least = -(low.rest if lost and mark == -low.value else low.value)
    most = top.rest if lost and mark == top.value else top.value
    if mark is not None and is_plain(mark):
        mark = int(mark)

    # 調べた画像に印が無くても, 残りの画像や新しい写真にあれば同じように直るよう
    # に, 印とみなす数を必ず書く
    record = {
        "scale": known.pop() if len(known) == 1 else None,
        "missing": mark if depth and apart else None, "mark": mark,
        "seen": len(tops),
        "least": float(least) if least <= most else 0.0,
        "most": float(most) if least <= most else 0.0,
        "zeros": float(np.mean(zeros)) if zeros else 0.0, "marks": marks,
    }

    return record


def main_files(
    root: Path, files: list[Path], kind: str, joined: bool,
    base: Optional[Path] = None, chosen: str = "pair", more: str = "",
    rows: Container[str] = ()
) -> tuple[list[Path], Optional[Parts]]:
    """
    名前で組を決め, 件にする側のファイルだけを返す関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    files: list[Path]
        読むディレクトリのファイル
    kind: str
        image か audio
    joined: bool
        正解の表が, 組の相手をもう指しているか (True なら, 名前で決まらなくても
        止めない)
    base: Optional[Path] = None
        外を指すリンクを確かめるときのルート (None なら確かめない)
    chosen: str = "pair"
        読み込みの設定 folders の値 (WAY_SPOTS のキー)
    more: str = ""
        組にできないときの文の後ろに足す文
    rows: Container[str] = ()
        正解の表に自分の行があるファイルの場所 (metadata_key). 表で 1 件としたもの
        を, 名前だけでほかの件の相手にしない

    Returns
    ----------
    found: tuple[list[Path], Optional[Parts]]
        件にするファイルと, 分け方 (名前で決まらなければ, ファイルはそのままで
        None)

    Raises
    ----------
    ValueError
        組にできるファイルが無い場合
    """
    places = [file.relative_to(root).as_posix() for file in files]
    depths = scene_depths(root, places, base) if kind == "image" else {}
    parts = (find_parts(places, False, depths, chosen) if joined
             else choose_parts(places, kind, depths, chosen, more))
    if parts is None or any(
        metadata_key(place) in rows for held in parts.places.values()
        for place in held.values()
    ):
        return files, None
    kept = [file for file, place in zip(files, places)
            if place in parts.places]

    return kept, parts


def pair_labels(
    root: Path, files: list[Path], parts: Optional[Parts],
    splits: bool = False
) -> Optional[list[str]]:
    """
    フォルダの名前から, 件ごとのクラスを返す関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    files: list[Path]
        件にするファイル
    parts: Optional[Parts]
        名前で決めた組 (組にしない読み方なら None)
    splits: bool = False
        分割の名前だけが並ぶ段を飛ばすか

    Returns
    ----------
    labels: Optional[list[str]]
        クラス (決まらなければ None). 件ごとのフォルダ (001/mix.wav) の名前は,
        件の番号なのでクラスにしない
    """
    if parts is not None and parts.way == "inside":
        files = [file.parent for file in files]
    labels = labels_of(root, files, splits=splits)

    return labels


def split_pointed(
    table: pd.DataFrame, root: Path, files: list[Path], kind: str = "image"
) -> tuple[list[Path], dict[str, str]]:
    """
    読む画像のうち, 正解の表の列が組の相手として指す画像を, 件から外す関数

    Parameters
    ----------
    table: pd.DataFrame
        正解の表 (file_name を持つ)
    root: Path
        読むディレクトリ
    files: list[Path]
        読むディレクトリの画像
    kind: str = "image"
        読むデータの種類 (audio なら音声を分ける)

    Returns
    ----------
    split: tuple[list[Path], dict[str, str]]
        件にする画像と, 指された画像の, metadata_key でそろえた場所から場所
        (相手を指す列が無ければ, 画像はそのままで空の辞書). 表に自分の行も
        ある画像 (続きの画像を指す表の 2 枚目など) は, 件にも残す
    """
    # 音声の部品は, この部品を使う側なので使うときに読む
    from ml_eda.audio import split_target_audio

    _, record = split_target_audio(table, root, files, kind)
    places = dict(record.get("places") or {})
    left = {*places} - {metadata_key(value) for value in table[METADATA_FILE]}
    kept = [file for file in files if metadata_key(
        file.relative_to(root).as_posix()
    ) not in left]
    split = (kept, places) if kept else (files, {})

    return split


def split_listed(
    table: pd.DataFrame, root: Path, files: list[Path]
) -> tuple[list[Path], dict[str, str]]:
    """
    ラベルの列などもある正解の表で, 画像の行の列が組の相手として指す画像を, 件から
    外す関数

    点群や音声を件にして画像を相手に書いた表は, 画像の側から読むときに相手と取り違え
    ないように, 画像の行だけを見る

    Parameters
    ----------
    table: pd.DataFrame
        正解の表 (file_name を持つ)
    root: Path
        読むディレクトリ
    files: list[Path]
        読むディレクトリの画像

    Returns
    ----------
    split: tuple[list[Path], dict[str, str]]
        split_pointed と同じ
    """
    known = {metadata_key(file.relative_to(root).as_posix())
             for file in files}
    listed = table[table[METADATA_FILE].map(metadata_key).isin(known)]
    split = split_pointed(listed, root, files)

    return split


def split_frames(
    root: Path, files: list[Path], base: Optional[Path]
) -> tuple[list[Path], list[FrameFiles]]:
    """
    読む画像のうち, transforms.json が写真のほかに指す画像 (深度, マスクなど) を,
    件から外す関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    files: list[Path]
        読むディレクトリの画像
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    split: tuple[list[Path], list[FrameFiles]]
        件にする画像と, 項目ごとの指された画像. 自分も写真である画像 (次の写真を
        指す項目など) は, 件にも残す
    """
    places = [file.relative_to(root).as_posix() for file in files]
    beside, left = frame_files(root, places, base)
    split = ([file for file, place in zip(files, places)
              if place not in left], beside)

    return split


def files_recipe(source: dict) -> list[dict]:
    """
    組にした画像と音声を書き出す, 材料の下書きを返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)

    Returns
    ----------
    materials: list[dict]
        レシピの materials の要素. 先頭の材料と同じ種類なら, 大きさをそろえる
        align を付ける. 種類が違えば, その材料だけをそろえる手順を入れる. 正解の表
        が指す音声は, 目的変数にもできるので入れない
    """
    materials = [
        {"name": item["name"], "kind": item["kind"],
         "column": item["column"],
         **({} if "main_kind" in item else {"align": True}),
         "item_steps": [dict(step) for step in (
             *item["steps"], *(item.get("fit") or {}).get("steps", [])
         )]}
        for item in source.get("paired_files") or [] if not is_answer(item)
    ]

    return materials


def is_answer(item: dict) -> bool:
    """
    正解の表が指す音声 (目的変数に選ぶと, 正解の音声として書き出すもの) かを
    返す関数

    Parameters
    ----------
    item: dict
        paired_files の 1 つ

    Returns
    ----------
    answer: bool
        正解の音声にできるか
    """
    answer = item["kind"] == "audio" and item["layout"] == "table" and (
        "main_kind" not in item
    )

    return answer


def pair_message(item: dict) -> str:
    """
    画像か音声をどう組にしたかを伝える文を作る関数

    Parameters
    ----------
    item: dict
        paired_files の 1 つ

    Returns
    ----------
    message: str
        組にした理由, 形, 学習のコードでの名前
    """
    noun = METADATA_KINDS[item["kind"]]["noun"]
    owner = METADATA_KINDS[item.get("main_kind", item["kind"])]["noun"]
    shape = " x ".join(map(str, item["shape"]))
    main, place, count = item["main"], item["place"], f"{item['count']:,}"
    ways = {
        "folder": f"フォルダ「{main}」の{owner}を 1 件ずつのデータとし、フォルダ"
                  f"「{place}」の名前か番号が同じ{noun} {count} 件と組にしま"
                  "した",
        "name": f"名前に「{main}」の付く{owner}を 1 件ずつのデータとし、番号が"
                f"同じで名前に「{place}」の付く{noun} {count} 件と組にしました",
        "inside": f"名前が「{main}」の{owner}を 1 件ずつのデータとし、同じフォル"
                  f"ダの「{place}」の{noun} {count} 件と組にしました",
        "beside": f"{owner}を 1 件ずつのデータとし、拡張子だけが違う同じ名前の"
                  f"{noun} {count} 件と組にしました",
        "table": f"正解の表 {METADATA_TABLE} の列「{place}」に場所を書いた{noun} "
                 f"{count} 件を組にしました。この{noun}は、1 件ずつのデータには"
                 "数えていません",
        # 件の側から見た表では, 相手の列の名前が元の表と違うことがある
        "crossed": f"正解の表 {METADATA_TABLE} に場所を書いた{noun} {count} 件"
                   f"を、列「{place}」の相手として組にしました",
        "frame": f"カメラの位置のファイルの項目 {place} に場所を書いた{noun} "
                 f"{count} 件を、写真と組にしました。この{noun}は、1 件ずつのデー"
                 "タには数えていません",
    }
    way = "crossed" if item["layout"] == "table" and (
        "main_kind" in item
    ) else item["layout"]
    message = (
        f"{ways[way]} (1 件の形は {shape})。書き出しの材料に足す"
        f"と、学習のコードに {item['name']} という名前で届きます。"
        f"{rival_text(item)}"
    )

    return message


def rival_text(item: dict) -> str:
    """
    種類の違う組にしたときに, 同じ種類のファイルどうしを組にする選び方を伝える文を
    作る関数

    Parameters
    ----------
    item: dict
        paired_files の 1 つ

    Returns
    ----------
    text: str
        文 (同じ種類の組にはできなければ空)
    """
    rival = item.get("rival")
    if not rival:
        return ""
    noun, partner = (METADATA_KINDS[item[key]]["noun"]
                     for key in ("main_kind", "kind"))
    names = "".join(f"「{name}」" for name in rival["names"])
    way = "pair_folder" if rival["way"] == "folder" else "pair_file"
    text = (
        f"名前の{names}の所だけが違う{noun}どうしも名前では組に見えますが、全ての"
        f"{noun}に{partner}があるので、{noun}どうしは組にしていません。{noun}ど"
        "うしを組にするなら、読み込みの設定「"
        f"{OPTION_NAMES['folders']}」を「{FOLDER_WAYS[way]}」にしてください。"
    )

    return text


def file_findings(source: dict, kind: str) -> list[dict]:
    """
    組にした画像か音声の気付きを返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)
    kind: str
        データの種類

    Returns
    ----------
    findings: list[dict]
        気付き (組にしたファイルが無ければ空)
    """
    noun = METADATA_KINDS[kind]["noun"]
    found: list[tuple[str, str, str, list]] = []
    for item in source.get("paired_files") or []:
        # 正解の表が指す音声は, 正解の音声の気付きがもう伝えている
        columns = [item["column"]]
        if not is_answer(item):
            found.append(
                ("info", "paired_files", pair_message(item), columns)
            )
            found += [("warning", code, message, columns) for code, message
                      in group_warnings(item, noun, METADATA_KINDS[
                          item["kind"]
                      ]["noun"]) if code != "paired_shapes"]
        if item.get("numbers"):
            found += [(severity, code, message, columns) for
                      severity, code, message in number_messages(item)]
        if item["odd"]:
            found.append(("warning", "paired_shapes", odd_message(item),
                          columns))
        if item.get("rates") and "main_kind" in item:
            found.append(("warning", "paired_rates", (
                f"{METADATA_KINDS[item['kind']]['noun']} {item['name']} のうち "
                f"{item['rates']:,} 件は、サンプリング周波数がほかと違います (最も"
                f"多いのは {item['rate']:,} Hz)。" + (
                    # 形の気付きがあれば, 手順はそこで伝える
                    "" if item["odd"] else fit_text(item)
                )
            ), columns))
        elif item.get("rates"):
            found.append(("warning", "paired_rates", (
                f"{noun} {item['name']} のうち {item['rates']:,} 件は、組の相手と"
                "サンプリング周波数が違います。同じ時刻の音を比べられるように、"
                f"1 件ごとの前処理に{quoted_step('resample')}を足してください。"
            ), columns))
        large = large_message(item)
        if large is not None:
            found.append(("info", "paired_large", large, columns))
    outside = source.get("unpaired_files")
    if outside:
        # 種類の違う組では, 余ったファイルに両方の種類が混ざる
        thing = "ファイル" if any(
            "main_kind" in item for item in source.get("paired_files") or []
        ) else noun
        found.append(("warning", "unpaired_files", (
            f"{thing} {outside['count']:,} 件は、組の置き方に合わないので使って"
            f"いません (例: {'、'.join(outside['examples'])})。"
        ), []))
    findings = [
        {"severity": severity, "code": code, "message": message,
         "columns": columns} for severity, code, message, columns in found
    ]

    return findings


def shown_number(value: float) -> str:
    """
    元の数を, 画面に出す文字にする関数

    Parameters
    ----------
    value: float
        元の数

    Returns
    ----------
    shown: str
        4 桁の数 (1,000 以上なら, 小数を落として桁を区切った整数)
    """
    shown = f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"

    return shown


def is_plain(mark: float) -> bool:
    """
    印に見える数を, 整数で書くかを返す関数

    Parameters
    ----------
    mark: float
        元の数

    Returns
    ----------
    plain: bool
        整数で, 桁が多すぎなければ True
    """
    plain = float(mark).is_integer() and abs(mark) < PLAIN_LIMIT

    return plain


def mark_text(mark: float) -> str:
    """
    印に見える数を, 画面に出す文字にする関数

    Parameters
    ----------
    mark: float
        元の数

    Returns
    ----------
    shown: str
        桁を区切った整数 (整数でないか, 桁が多すぎれば, 指数の形)
    """
    shown = f"{mark:,.0f}" if is_plain(mark) else f"{mark:g}"

    return shown


def shown_share(share: float) -> str:
    """
    画素の割合を, 画面に出すパーセントの数にする関数

    Parameters
    ----------
    share: float
        割合 (0 より大きい)

    Returns
    ----------
    shown: str
        パーセントの数 (0.1 より小さければ 0.1)
    """
    percent = max(100 * share, 0.1)
    shown = f"{percent:.0f}" if percent >= 10 else f"{percent:.1f}"

    return shown


def number_messages(item: dict) -> list[tuple[str, str, str]]:
    """
    元の数のまま使う画像の, 数の範囲と単位と, 測れなかった所を伝える文を作る関数

    Parameters
    ----------
    item: dict
        paired_files の 1 つ (numbers を持つもの)

    Returns
    ----------
    messages: list[tuple[str, str, str]]
        重さ, コード, 文
    """
    name, numbers = item["name"], item["numbers"]
    scale, most = numbers["scale"], numbers["most"]
    zeros, marks, mark = numbers["zeros"], numbers["marks"], numbers["mark"]
    step = f"「書き出す材料」の {name} にある{quoted_step('raw_values')}"
    told = "" if mark is None else mark_text(mark)
    apart = bool(marks) and not numbers["least"] <= mark <= most
    reason = ("16 ビットの最大の値" if mark == MARK else
              f"ほかの値の {FAR_TIMES} 倍より大きい同じ数")
    unit = (
        f"カメラの位置のファイルの決まりに合わせて {scale:g} を掛け、メートルに"
        f"します (最大 {most * scale:.4g} m)。カメラの位置の長さの単位とは違うこ"
        "とがあります。"
    ) if scale else (
        "単位はファイルから分からないので、値の大きさから確かめてください。"
        f"大きな数のままでは学習が進みにくいので、{step}の「"
        f"{PARAM_NAMES['scale']}」で小さくできます (ミリメートルをメートルにする"
        "なら 0.001)。"
    )
    messages = [("info", "paired_numbers", (
        f"{name} は、1 色の 16 ビットか浮動小数の画像です。明るさでなく、深度のよ"
        "うな数を書いた画像とみなし、0 から 1 に縮めずに、元の数で使います。調べ"
        f"た {numbers['seen']:,} 件では、{f'0 と {told}' if apart else '0'} で"
        f"ない値は {shown_number(numbers['least'])} から {shown_number(most)} で"
        f"す。{unit}"
    ) + (
        f"{told} の画素があれば、測れなかった所の印とみなして 0 に直します。"
        if numbers["missing"] and not marks else ""
    ))]
    if numbers["missing"] and marks:
        words = f"0 か {told}" if zeros else told
        messages.append(("warning", "paired_zeros", (
            f"{name} の画素の約 {shown_share(zeros + marks)} % は {words} です。"
            + (
                f"{told} は {reason}で、ほかの値から離れているので、"
                if mark == MARK else
                f"深度は 0 より小さくならないので、{told} は" if mark < 0 else
                f"{told} は{reason}なので、"
            ) + "測れなかった所の印とみなして 0 に直します。そのまま正解にすると、"
            "測れなかった所の深度を 0 と学びます。0 より大きい画素だけで、誤差を計"
            "算してください。" + (
                f"{told} も測った値なら、{step}の「{PARAM_NAMES['missing']}」を空"
                "にしてください。" if mark > 0 else ""
            )
        )))
    elif zeros:
        messages.append(("warning", "paired_zeros", (
            f"{name} の画素の約 {shown_share(zeros)} % は 0 です。深度のカメラ"
            "は、測れなかった所を 0 と書くことが多いです。そのまま正解にすると、測"
            "れなかった所の深度を 0 と学びます。0 より大きい画素だけで、誤差を計算"
            "してください。"
        )))
    if not numbers["missing"] and (apart or marks >= MARK_SHARE):
        messages.append(("warning", "paired_marks", (
            f"{name} の画素の約 {shown_share(marks)} % は {told} です。{reason}な"
            f"ので、測れなかった所の印かもしれません。印なら、{step}の「"
            f"{PARAM_NAMES['missing']}」に {mark} と書いてください。その画素を 0 "
            "に直して使います。"
        )))

    return messages


def odd_message(item: dict) -> str:
    """
    組の相手の大きさがそろっていないことを伝える文を作る関数

    Parameters
    ----------
    item: dict
        paired_files の 1 つ

    Returns
    ----------
    message: str
        数, 例, そろえ方
    """
    if item["kind"] == "pointcloud":
        message = uneven_text(item)
        return message
    noun = METADATA_KINDS[item["kind"]]["noun"]
    steps = quoted_step("resize") if item["kind"] == "image" else (
        f"{quoted_step('resample')}{quoted_step('fix_length')}"
    )
    shape = " x ".join(map(str, item["shape"]))
    examples = "、".join(item["odd_examples"])
    if "main_kind" in item and is_scattered(item):
        told = (f"{noun} {item['name']} は、形が 1 件ごとに違います (先頭の件は "
                f"{shape}、例: {examples})。")
    else:
        told = (f"{noun} {item['name']} のうち {item['odd']:,} 件は、形がほかと違"
                f"います (最も多い形は {shape}、例: {examples})。")
    message = told + (
        fit_text(item) if "main_kind" in item else
        f"1 件ごとの前処理に{steps}を足すと、組の両方を同じ手順でそろえます。"
    )

    return message


def table_findings(data: Data) -> list[dict]:
    """
    正解の表の列に相手の画像の場所があるのに, 組にしていないときの気付きを返す関数

    ラベルの列などもある表では, 読み込みの設定で組を選ぶまで, 相手の画像も 1 件ずつ
    のデータとして読む

    Parameters
    ----------
    data: Data
        組にしていない画像か音声のデータ

    Returns
    ----------
    findings: list[dict]
        列ごとに相手のある件の数と, 組として読む選び方の気付き (画像でないか, 表が
        無いか, 場所のとおりの画像が 1 つも無ければ空)
    """
    # 音声の部品は, この部品を使う側なので使うときに読む
    from ml_eda.audio import pointed_keys, target_audio_columns

    metadata = data.source.get("metadata")
    if data.kind != "image" or metadata is None:
        return []
    table = data.frame[["path", *metadata["columns"]]].rename(
        columns={"path": METADATA_FILE}
    )
    columns = target_audio_columns(table, "image")
    if not columns:
        return []
    root = Path(data.source["root"])
    _, places = split_pointed(
        table, root, list_files(root, IMAGE_EXTENSIONS, IMAGE_LEVELS)
    )
    counts = {name: sum(key in places for key in pointed_keys(table, name))
              for name in columns}
    counts = {name: count for name, count in counts.items() if count}
    if not counts:
        return []

    # 相手の欠ける件があれば, 全ての件を組にできるとは伝えない
    total = len(data.frame) - metadata["unlisted"]
    told = "、".join(f"「{name}」は {count:,} 件"
                    for name, count in counts.items())
    short = "" if min(counts.values()) == total else (
        "場所を書いていない件と、その場所に画像が無い件は、その列の相手が欠けたま"
        "まになります。"
    )
    findings = [{
        "severity": "info" if short else "warning", "code": "pairable_files",
        "message": (
            f"正解の表 {METADATA_TABLE} の列に、組の相手になる画像の場所が書いて"
            f"ありますが、組にはしていません (表にある画像 {total:,} 件のうち、"
            f"{told})。組にして使うなら、読み込みの設定「{OPTION_NAMES['folders']}"
            f"」を「{FOLDER_WAYS['pair']}」にしてください。名前や番号ではなく、"
            f"表に書いた相手と組にして読み直します。{short}"
        ), "columns": [*counts],
    }]

    return findings


def class_findings(data: Data) -> list[dict]:
    """
    クラスか別の件として読んだファイルが, 組にも見えるときの気付きを返す関数

    Parameters
    ----------
    data: Data
        画像か音声のデータ

    Returns
    ----------
    findings: list[dict]
        読んだとおりの読み方と, 組として読む選び方の気付き (組の形でないか,
        もう組にしているか, クラスとして読むことを設定で選んでいるか, ラベルの
        表を使っているか, 件がファイルでない実演のデータなら空). 正解の表に相手の
        場所があれば, ラベルの表を使っていても table_findings の気付き
    """
    source = data.source
    if source.get("paired_files") or not source.get("root") or (
        len(data.frame) < 2 or "path" not in data.frame
        or (source.get("options") or {}).get("folders")
    ):
        return []
    written = table_findings(data)
    if written or "label_table" in source:
        return written
    # 種類の違う組の部品は, この部品を使う側なので使うときに読む
    from ml_eda.mixedkinds import mixed_findings

    # 区間に分けた録音は, 元のファイルの名前で見分ける
    column = "file" if source.get("sound_split") else "path"
    guess = described_guess(
        Path(source["root"]), data.kind,
        data.frame[column].drop_duplicates().tolist()
    )
    # 場面ごとに 001 から番号を付けたデータのように, 同じ種類の組にも種類の違う組に
    # も見えるときは, 組を選んだときの読み方を伝える
    crossed = [] if guess and guess["alike"] else mixed_findings(data)
    if crossed or guess is None:
        return crossed
    noun = METADATA_KINDS[data.kind]["noun"]
    names = "".join(f"「{name}」" for name in (
        guess["main"], *guess["others"]
    ))
    labels = set(data.frame.get("label", pd.Series(dtype=object)))
    if labels == {guess["main"], *guess["others"]}:
        head = (f"フォルダの名前{names}を、{noun}のクラスとして読みました。どの"
                f"フォルダにもある、名前か番号が同じ{noun}が "
                f"{guess['count']:,} 組あります。")
    else:
        head = (f"名前の{names}の所だけが違う{noun}が {guess['count']:,} 組あり"
                "ますが、1 つずつ別のデータとして読みました。")
    depths = depth_parts([guess["main"], *guess["others"]]) if (
        data.kind == "image"
    ) else []
    look = "その中身がよく似ているので、" if guess["alike"] else ""
    likely = (
        f"「{'」「'.join(depths)}」は深度の画像によくある名前です。写真と深度の"
        "組なら"
    ) if depths else (
        f"{look}{KIND_WORDS[data.kind]['example']}のような組なら"
    )
    message = (
        f"{head}{likely}、読み込みの設定「{OPTION_NAMES['folders']}」を「"
        f"{FOLDER_WAYS['pair']}」にしてください。片方を 1 件ずつのデータ、もう片"
        "方をその相手として読み直します。"
    )
    findings = [{
        "severity": "warning" if guess["alike"] else "info",
        "code": "pairable_files", "message": message,
        "columns": ["label"] if labels else [],
    }]

    return findings


def check_files_recipe(data: Data, recipe: dict) -> None:
    """
    組にした画像か音声の列を, 1 つの値の目的変数に選んでいないかを確かめる関数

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
        組の列を目的変数に選んだ場合 (場所の文字を, 1 件ずつ別のクラスと取り
        違えるため. 正解の表が指す音声は, 正解の音声にできるので除く)
    """
    targets = {recipe.get("target") or data.roles.get("target"),
               *(recipe.get("targets") or [])}
    for item in data.source.get("paired_files") or []:
        if item["column"] in targets and not is_answer(item):
            noun = METADATA_KINDS[item["kind"]]["noun"]
            raise ValueError(
                f"列「{item['column']}」は組にした{noun}の場所なので、目的変数に"
                "選べません。目的変数を空にし、タスクを「決めない」にしてから、"
                f"材料に {item['name']} を足して書き出してください。学習の式で、"
                f"正解としても入力としても {item['name']} を使えます。"
            )


def unused_files_notes(data: Data, recipe: dict) -> list[str]:
    """
    組にしたのに, 材料にも目的変数にも選んでいない画像か音声の注意を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        レシピ

    Returns
    ----------
    notes: list[str]
        注意 (無ければ空. 正解の表が指す音声は, 選ばなくてもよい列なので除く)
    """
    chosen = {item.get("column") for item in recipe.get("materials") or []}
    unused = [
        item for item in data.source.get("paired_files") or []
        if item["column"] not in chosen and not is_answer(item)
    ]
    notes = [
        f"組にした{METADATA_KINDS[unused[0]['kind']]['noun']} "
        f"{'、'.join(item['name'] for item in unused)} は、材料に選んでいないの"
        "で書き出しません。"
    ] if unused else []

    return notes
