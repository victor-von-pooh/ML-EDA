"""
画像と音声や, 画像と点群のように, 種類の違うファイルの組 (写真と, 同じ所で録った音
や, 写した物の 3D の形など)

組の決め方は, 同じ種類のファイルの組 (filepairs) と同じで, 名前の 1 か所だけが違
うファイルか, 正解の表 metadata.csv の列に場所を書いたファイル. 同じ名前で拡張子だ
けが違うファイルも組にする. 件にするのは, 読み込みで選んだ種類の側. 読み込みの設定
folders で組を選んだときだけ組にし, ほかでは気付きで伝える
"""
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, NamedTuple, Optional, Union

import pandas as pd

from ml_eda.audio import read_inside, split_target_audio
from ml_eda.cameras import scene_depths
from ml_eda.data import Data
from ml_eda.filepairs import (
    ANSWER_WORDS, FOLDER_WAYS, KIND_WORDS, MAIN_WORDS, PART_LIMIT, Parts,
    crossed_groups, depth_parts, divisions, extensions_of, find_parts,
    full_pairs, is_alike, is_known, kind_of, made_parts, main_files, main_part,
    named_groups, natural_key, pair_labels, split_frames, split_listed,
    split_pointed, table_groups
)
from ml_eda.loaders import check_inside
from ml_eda.media import (
    IMAGE_LEVELS, METADATA_FILE, METADATA_KINDS, METADATA_TABLE, SPLIT_NAMES,
    attach_metadata, label_tables, list_files, metadata_key, metadata_plan,
    read_cloud, read_image, read_metadata, read_planned, table_labels
)
from ml_eda.names import LOADER_NAMES, OPTION_NAMES
from ml_eda.paired import Group, free_column, material_name, stem_key

# 件の種類ごとの, 組の相手にできる種類. 点群は写真の相手にだけできる (写真から形を作
# る課題では写真を渡すので, 点群の側から読む組は作らない)
PARTNER_KINDS = {"image": ("audio", "pointcloud"), "audio": ("image",)}

# 読み込みの設定 folders の値のうち, 同じ種類のファイルの組に, 種類の違う相手も全て足
# す読み方と, 画面に出す名前 (左右の写真と 3D の形など)
EVERY_WAY = "pair_all"
EVERY_NAME = "組 (種類の違うファイルも全て)"


class Mixed(NamedTuple):
    # 名前で決めた組 (正解の表で決めたなら None)
    parts: Optional[Parts]
    # 正解の表の列ごとの, 書いた場所 (metadata_key) から, 相手のファイルの場所
    columns: dict[str, dict[str, str]]
    # 種類の違う組にしたときに, 組にもできた同じ種類のファイルの分け方
    same: Optional[Parts]
    # parts が同じ種類の組のときに, 種類の違う相手も足す分け方 (EVERY_WAY だけ)
    more: Optional[Parts] = None


def other_places(root: Path, kind: str) -> list[str]:
    """
    読むディレクトリにある, 件と種類の違うファイルの場所を並べる関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    kind: str
        件の種類

    Returns
    ----------
    places: list[str]
        名前の順の場所 (組の相手にできる種類だけ)
    """
    places = [
        file.relative_to(root).as_posix()
        for other in PARTNER_KINDS.get(kind, ())
        for file in list_files(root, extensions_of(other), IMAGE_LEVELS)
    ]

    return places


def beside_parts(
    places: list[str], others: list[str],
    keys: Mapping[str, tuple[str, ...]] = MappingProxyType({})
) -> Optional[Parts]:
    """
    同じ名前で拡張子だけが違うファイル (001.png と 001.wav) を組にする関数

    Parameters
    ----------
    places: list[str]
        件の場所
    others: list[str]
        種類の違うファイルの場所
    keys: Mapping[str, tuple[str, ...]] = MappingProxyType({})
        件の場所から, 相手と比べる場所 (bare_keys. 無い件は, 件の場所のまま比べる)

    Returns
    ----------
    parts: Optional[Parts]
        分け方 (半分より少ない件にしか相手が無ければ None). 名前に違う所が無いの
        で, 件の側の名前は空, 相手の名前は種類の名前
    """
    owners: dict[tuple[str, ...], str] = {}
    for place in places:
        owners.setdefault(keys.get(place) or stem_key(place), place)
    held: dict[str, dict[str, str]] = {place: {} for place in places}
    extra: dict[str, list[str]] = {}
    for place in others:
        name, owner = str(kind_of(place)), owners.get(stem_key(place))
        if owner is None or name in held[owner]:
            extra.setdefault(name, []).append(place)
        else:
            held[owner][name] = place
    joined = sum(bool(found) for found in held.values())
    names = sorted({name for found in held.values() for name in found})
    parts = Parts("", names, "beside", held, extra, []) if (
        joined and 2 * joined >= len(places)
    ) else None

    return parts


def find_mixed(
    places: list[str], others: list[str], kind: str,
    depths: Mapping[str, int] = MappingProxyType({})
) -> Optional[Parts]:
    """
    件と, 種類の違うファイルを組にできる, 名前の分け方を 1 つ選ぶ関数

    Parameters
    ----------
    places: list[str]
        件の場所
    others: list[str]
        種類の違うファイルの場所
    kind: str
        件の種類
    depths: Mapping[str, int] = MappingProxyType({})
        場面の写真なら, 場面のフォルダの深さ (filepairs.divisions)

    Returns
    ----------
    parts: Optional[Parts]
        分け方 (無ければ None). 1 つの名前に種類の違うファイルが並ぶ分け方は, 名前が
        種類ではないので選ばない
    """
    best, found = 0, None
    for way, groups in divisions([*places, *others], depths):
        kinds: dict[str, set] = {}
        for held in groups.values():
            for name, place in held.items():
                kinds.setdefault(name, set()).add(kind_of(place))
        names = sorted(kinds, key=natural_key)
        mains = [name for name in names if kinds[name] == {kind}]
        if not mains or len(names) > PART_LIMIT or "" in names or any(
            len(kinds[name]) > 1 or name.lower() in SPLIT_NAMES
            for name in names
        ) or len(mains) == len(names):
            continue
        main = main_part(mains)
        owners = [held for held in groups.values() if main in held]
        joined = sum(len(held) > 1 for held in owners)
        full = sum(len(held) == len(names) for held in owners)
        if joined and 2 * joined >= len(owners) and full > best:
            best, found = full, (way, groups, names, main)
    parts = beside_parts(places, others) if found is None else made_parts(
        [*places, *others], *found
    )

    return parts


def pointed_columns(
    table: pd.DataFrame, root: Path, kind: str, columns: Iterable[str]
) -> dict[str, dict[str, str]]:
    """
    正解の表の列のうち, 件と種類の違うファイルの場所を書いたものを返す関数

    Parameters
    ----------
    table: pd.DataFrame
        正解の表か, その列を足した読み込みの行
    root: Path
        読むディレクトリ
    kind: str
        件の種類
    columns: Iterable[str]
        調べる列

    Returns
    ----------
    pointed: dict[str, dict[str, str]]
        列の名前から, 書いた場所 (metadata_key) ごとの, 相手の場所. 値のある行が全
        て同じ種類の拡張子で, 1 つ以上のファイルがある列だけ
    """
    known: dict[str, str] = {}
    pointed = {}
    for name in columns:
        keys = {metadata_key(value) for value in table[name]} - {""}
        kinds = {kind_of(key) for key in keys}
        if len(kinds) != 1 or not kinds & {*PARTNER_KINDS.get(kind, ())}:
            continue
        if not known:
            known = {metadata_key(place): place
                     for place in other_places(root, kind)}
        found = {key: known[key] for key in keys if key in known}
        if found:
            pointed[str(name)] = found

    return pointed


def is_named_pair(root: Path, kind: str, parts: Parts) -> bool:
    """
    同じ種類のファイルの組が, 名前か中身から, 本当の組と分かるかを返す関数

    場面や動画のフォルダごとに 001 から番号を付けたデータでは, 違う場面の写真どうし
    も名前だけでは組に見える

    Parameters
    ----------
    root: Path
        読むディレクトリ
    kind: str
        件の種類
    parts: Parts
        同じ種類の組の分け方

    Returns
    ----------
    named: bool
        組によく使う名前か深度の名前があるか, 中身がほかの組より似ていれば True
    """
    names = [parts.main, *parts.others]
    named = any(
        is_known(name, MAIN_WORDS + ANSWER_WORDS) for name in names
    ) or kind == "image" and bool(depth_parts(names)) or bool(
        is_alike(root, kind, parts)
    )

    return named


def mixed_ways(
    root: Path, places: list[str], kind: str,
    depths: Mapping[str, int] = MappingProxyType({}),
    table: Optional[pd.DataFrame] = None, forced: bool = False
) -> Optional[Mixed]:
    """
    件と, 種類の違うファイルの組にする読み方を決める関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    places: list[str]
        件にする種類の, 全てのファイルの場所
    kind: str
        件の種類
    depths: Mapping[str, int] = MappingProxyType({})
        場面の写真なら, 場面のフォルダの深さ
    table: Optional[pd.DataFrame] = None
        正解の表 (無ければ None)
    forced: bool = False
        種類の違う組と決まっているか (同じ種類のファイルどうしの組を考えない)

    Returns
    ----------
    mixed: Optional[Mixed]
        読み方 (種類の違う組にしなければ None. 1 つのファイルを何件もの相手にした表
        は, 件の側からは組にできない). 同じ種類のファイルどうしも組にできる
        ときは, 全ての件に種類の違う相手があり, 同じ種類の組が is_named_pair でな
        いときだけ. ただし, 同じ種類の組が全てのファイルをまとめた 1 組だけなら,
        相手の無い件があってもよい
    """
    others = other_places(root, kind)
    if not others or not places or shared_text(table, kind):
        return None
    columns = {} if table is None else pointed_columns(
        table, root, kind,
        [name for name in table.columns if name != METADATA_FILE]
    )
    parts = None if columns else find_mixed(places, others, kind, depths)
    if not columns and parts is None:
        return None
    same = None if forced else find_parts(places, False, depths)
    if same is None:
        mixed = Mixed(parts, columns, None)
        return mixed

    # 件ごとのフォルダが PART_LIMIT 個までのデータでは, 全ての写真をまとめた 1 組も
    # 名前だけは組に見える
    joined = joined_count(places, parts, columns, table, kind)
    single = len(full_pairs(same)) < 2
    chosen = joined and (
        joined == len(places) or single and joined > 1
    ) and not is_named_pair(root, kind, same)
    mixed = Mixed(
        parts, columns, None if single else same
    ) if chosen else None

    return mixed


def joined_count(
    places: list[str], parts: Optional[Parts],
    columns: dict[str, dict[str, str]], table: Optional[pd.DataFrame],
    kind: str
) -> int:
    """
    種類の違う相手のある件を数える関数

    Parameters
    ----------
    places: list[str]
        件の場所
    parts: Optional[Parts]
        名前で決めた組 (表の列で決めたなら None)
    columns: dict[str, dict[str, str]]
        pointed_columns の結果
    table: Optional[pd.DataFrame]
        正解の表 (無ければ None)
    kind: str
        件の種類

    Returns
    ----------
    count: int
        件の数. 同じ種類の相手も入る組 (写真と深度と音) は, 同じ種類の組のままにする
        ので 0
    """
    if parts is None and table is not None:
        held = {
            metadata_key(owner) for name, found in columns.items()
            for owner, value in zip(table[METADATA_FILE], table[name])
            if metadata_key(value) in found
        }
        count = sum(metadata_key(place) in held for place in places)
        return count
    pairs = [] if parts is None else full_pairs(parts)
    count = 0 if any(
        kind_of(place) == kind for _, held in pairs for place in held.values()
    ) else len(pairs)

    return count


def item_files(
    root: Path, files: list[Path], kind: str, joined: bool,
    base: Optional[Path] = None, chosen: str = "pair",
    table: Optional[pd.DataFrame] = None, partner: Optional[str] = None
) -> tuple[list[Path], Mixed]:
    """
    組にする読み方を決め, 件にする側のファイルだけを返す関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    files: list[Path]
        読むディレクトリの, 件の種類のファイル
    kind: str
        image か audio
    joined: bool
        正解の表が, 同じ種類の組の相手をもう指しているか
    base: Optional[Path] = None
        外を指すリンクを確かめるときのルート (None なら確かめない)
    chosen: str = "pair"
        読み込みの設定 folders の値 (WAY_SPOTS のキーか EVERY_WAY)
    table: Optional[pd.DataFrame] = None
        正解の表 (無ければ None)
    partner: Optional[str] = None
        組の相手の種類 (None なら, ファイルの名前と中身から決める)

    Returns
    ----------
    found: tuple[list[Path], Mixed]
        件にするファイルと, 組の決め方

    Raises
    ----------
    ValueError
        組にできるファイルが無い場合
    """
    if chosen == EVERY_WAY:
        return every_files(root, files, kind, joined, base, table)

    # 名前の違う所を設定で選んだときと, 表が同じ種類の相手を指すときは, 同じ種類の
    # 組だけにする
    more = ""
    if chosen == "pair" and not joined and partner != kind:
        places = [file.relative_to(root).as_posix() for file in files]
        depths = scene_depths(root, places, base) if kind == "image" else {}
        mixed = mixed_ways(root, places, kind, depths, table,
                           partner is not None)
        if mixed is not None:
            held = {*places} if mixed.parts is None else mixed.parts.places
            kept = [file for file, place in zip(files, places)
                    if place in held]
            return kept, mixed
        shared = shared_text(table, kind)
        same = find_parts(places, False, depths) if shared else None
        if shared and (same is None or len(full_pairs(same)) < 2):
            # 全ての写真を 1 件にまとめるような, 名前だけの組にもしない
            raise ValueError(shared)
        more = shared or mixed_hint(places, other_places(root, kind))
        if partner is not None:
            # 決まった種類の相手が無いのに, 同じ種類の組として読まないように止める
            owner, noun = (METADATA_KINDS[name]["noun"]
                           for name in (kind, partner))
            raise ValueError(
                f"{owner}と組になる{noun}が見つかりません。{more}"
            )
    kept, parts = main_files(
        root, files, kind, joined, base, chosen, more,
        table_rows(table) if joined else ()
    )

    return kept, Mixed(parts, {}, None)


def table_rows(table: Optional[pd.DataFrame]) -> set[str]:
    """
    正解の表に自分の行があるファイルの場所を並べる関数

    Parameters
    ----------
    table: Optional[pd.DataFrame]
        正解の表 (無ければ None)

    Returns
    ----------
    rows: set[str]
        metadata_key でそろえた場所
    """
    rows = set() if table is None else {
        metadata_key(value) for value in table[METADATA_FILE]
    }

    return rows


def every_files(
    root: Path, files: list[Path], kind: str, joined: bool,
    base: Optional[Path] = None, table: Optional[pd.DataFrame] = None
) -> tuple[list[Path], Mixed]:
    """
    同じ種類の組の相手と, 種類の違う相手の両方を, 1 件に足す読み方を決める関数

    左右の写真から 3D の形を求める課題のように, 写真どうしの組と, 種類の違う組の両方に
    なるデータのため. 種類の違うファイルが無ければ, 同じ種類の組だけにする

    Parameters
    ----------
    root: Path
        読むディレクトリ
    files: list[Path]
        読むディレクトリの, 件の種類のファイル
    kind: str
        image か audio
    joined: bool
        正解の表が, 同じ種類の組の相手をもう指しているか
    base: Optional[Path] = None
        外を指すリンクを確かめるときのルート (None なら確かめない)
    table: Optional[pd.DataFrame] = None
        正解の表 (無ければ None)

    Returns
    ----------
    found: tuple[list[Path], Mixed]
        件にするファイルと, 組の決め方

    Raises
    ----------
    ValueError
        組にできるファイルが無い場合
    """
    if shared := shared_text(table, kind):
        raise ValueError(shared)
    places = [file.relative_to(root).as_posix() for file in files]
    others = other_places(root, kind)
    depths = scene_depths(root, places, base) if kind == "image" else {}

    # 「組」でも種類の違う相手と組にする読み方なら, そのまま使う
    mixed = None if joined else mixed_ways(root, places, kind, depths, table)
    if mixed is not None:
        held = {*places} if mixed.parts is None else mixed.parts.places
        kept = [file for file, place in zip(files, places) if place in held]
        return kept, mixed
    columns = {} if table is None else pointed_columns(
        table, root, kind,
        [name for name in table.columns if name != METADATA_FILE]
    )
    kept, parts = main_files(
        root, files, kind, joined or bool(columns), base, "pair",
        mixed_hint(places, others), table_rows(table) if joined else ()
    )

    # 同じ種類の組の, 件にする側だけと組にする
    mains = [file.relative_to(root).as_posix() for file in kept]
    more = None if columns or not others else added_parts(
        mains, others, kind, depths, parts
    )

    return kept, Mixed(parts, columns, None, more)


def added_parts(
    mains: list[str], others: list[str], kind: str,
    depths: Mapping[str, int], parts: Optional[Parts]
) -> Optional[Parts]:
    """
    同じ種類の組の件に, 種類の違う相手だけを足す分け方を決める関数

    件ごとのフォルダが少ないデータでは, フォルダどうしの組と読んだときに, 名前の分け方
    が件の一部だけを拾うか, 件と同じ種類のファイルも相手に数えることがある

    Parameters
    ----------
    mains: list[str]
        同じ種類の組の, 件にする側の場所
    others: list[str]
        種類の違うファイルの場所
    kind: str
        件の種類
    depths: Mapping[str, int]
        場面の写真なら, 場面のフォルダの深さ
    parts: Optional[Parts]
        同じ種類の組の分け方

    Returns
    ----------
    more: Optional[Parts]
        分け方 (全ての件があり, 相手が全て件と違う種類のものだけ. 無ければ None)
    """
    found = find_mixed(mains, others, kind, depths)
    fits = found is not None and {*mains} == {*found.places} and all(
        kind_of(place) != kind for held in found.places.values()
        for place in held.values()
    )
    more = found if fits else beside_parts(mains, others, bare_keys(parts))

    return more


def bare_keys(parts: Optional[Parts]) -> dict[str, tuple[str, ...]]:
    """
    件の場所から, 種類の名前を除いた場所を求める関数

    000_left.png, 000_right.png, 000.ply のように, 種類の違うファイルには種類の名前を付
    けないデータのため

    Parameters
    ----------
    parts: Optional[Parts]
        同じ種類の組の分け方

    Returns
    ----------
    keys: dict[str, tuple[str, ...]]
        件の場所から, stem_key の形の場所 (名前の一部が違う組でなければ空)
    """
    if parts is None or parts.way != "name":
        return {}
    keys = {}
    for place in parts.places:
        *folders, stem = stem_key(place)
        keys[place] = (
            *folders, stem.replace(parts.main, "", 1).strip("_-. ")
        )

    return keys


def mixed_hint(places: list[str], others: list[str]) -> str:
    """
    種類の違うファイルもあるのに組にできなかったときの, 置き方を伝える文を作る関数

    Parameters
    ----------
    places: list[str]
        件の場所
    others: list[str]
        種類の違うファイルの場所

    Returns
    ----------
    text: str
        文 (種類の違うファイルが無ければ空)
    """
    if not places or not others:
        return ""
    kinds = [str(kind_of(place)) for place in (places[0], others[0])]
    owner, noun = (METADATA_KINDS[kind]["noun"] for kind in kinds)
    tails = [Path(place).suffix for place in (places[0], others[0])]
    text = (
        f"{owner}と{noun}を組にするなら、{kinds[0]}/001{tails[0]} と {kinds[1]}"
        f"/001{tails[1]} のように同じ名前か番号で置くか、正解の表 "
        f"{METADATA_TABLE} の列に{noun}の場所を書いてください。"
    )

    return text


def turned_column(
    table: Optional[pd.DataFrame], kind: str
) -> Optional[tuple[str, str]]:
    """
    相手の種類のファイルを file_name に書いた正解の表の, 件の場所を書いた列を返す関数

    Parameters
    ----------
    table: Optional[pd.DataFrame]
        正解の表 (無ければ None)
    kind: str
        件の種類

    Returns
    ----------
    found: Optional[tuple[str, str]]
        件の場所の列の名前と, 相手の種類 (そういう表でないか, 件の場所の列が 1 つに
        決まらなければ None)
    """
    if table is None:
        return None
    others = [name for name in table.columns if name != METADATA_FILE]
    kinds = {name: {kind_of(metadata_key(value)) for value in table[name]
                    if metadata_key(value)} for name in table.columns}
    own = [name for name in others if kinds[name] == {kind}]
    partner = next(iter(kinds[METADATA_FILE]), None)
    if len(own) != 1 or partner in others or (
        kinds[METADATA_FILE] != {partner}
        or partner not in PARTNER_KINDS.get(kind, ())
    ):
        return None
    found = (own[0], str(partner))

    return found


def shared_text(table: Optional[pd.DataFrame], kind: str) -> str:
    """
    1 つのファイルを何件もの相手にした正解の表を, そのファイルの側から読もうとしたと
    きの文を作る関数

    Parameters
    ----------
    table: Optional[pd.DataFrame]
        正解の表 (無ければ None)
    kind: str
        件の種類

    Returns
    ----------
    text: str
        組にできない理由と, 組になる読み方 (そういう表でなければ空)
    """
    found = turned_column(table, kind)
    if table is None or found is None:
        return ""
    column, partner = found
    keys = table[column].dropna().map(metadata_key)
    if not keys.duplicated().any():
        return ""
    owner, noun = (METADATA_KINDS[name]["noun"] for name in (kind, partner))
    text = (
        f"正解の表 {METADATA_TABLE} では、同じ{owner}を何件もの{noun}の相手にして"
        f"います (例: {keys[keys.duplicated()].iloc[0]})。"
    )

    # 点群の側から読む組は無いので, 件の側を点群の数だけ用意する案内
    loader = LOADER_NAMES.get(f"{partner}_folder")
    text += (
        f"1 つの{owner}と組にできる{noun}は 1 つだけです。{noun}ごとに、{owner}を"
        "別の名前でコピーして置き、その場所を表に書いてください。"
    ) if loader is None else (
        f"{owner}を 1 件ずつのデータにはできないので、「{loader}」として読み込"
        f"み、読み込みの設定「{OPTION_NAMES['folders']}」を「{FOLDER_WAYS['pair']}"
        f"」にしてください。{noun}を 1 件ずつのデータ、{owner}をその相手として読み"
        "ます。"
    )

    return text


def turned_table(
    table: Optional[pd.DataFrame], kind: str
) -> Optional[pd.DataFrame]:
    """
    相手の種類のファイルを file_name に書いた正解の表を, 件の側から見た表にする関
    数

    写真の場所を file_name, 音の場所を別の列に書いた表は, 音声のフォルダとして読むと
    きも同じ組になる

    Parameters
    ----------
    table: Optional[pd.DataFrame]
        正解の表 (無ければ None)
    kind: str
        件の種類

    Returns
    ----------
    turned: Optional[pd.DataFrame]
        件の場所を file_name に, 相手の場所を種類の名前の列に置いた表 (そういう表で
        ないか, 件の場所の列が 1 つに決まらないか, 1 つの件を何行にも書いた表なら
        None)
    """
    found = turned_column(table, kind)
    if table is None or found is None or shared_text(table, kind):
        return None
    column, partner = found
    turned = table.dropna(subset=[column]).rename(columns={
        METADATA_FILE: partner, column: METADATA_FILE
    })

    return turned


def read_partner(
    base: Optional[Path], root: Path, place: str, kind: str
) -> Any:
    """
    組の相手か正解のファイルを, その種類の読み方で読む関数

    Parameters
    ----------
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)
    root: Path
        読むディレクトリ
    place: str
        ファイルの場所
    kind: str
        件の種類 (拡張子から種類の分からないファイルは, この種類とみなす)

    Returns
    ----------
    item: Any
        画像は画素の配列, 音声は samples と sample_rate の辞書, 点群は points,
        colors, normals の辞書
    """
    own = kind_of(place) or kind
    if own == "audio":
        item = read_inside(base, root, place)
    else:
        read = read_cloud if own == "pointcloud" else read_image
        item = read(check_inside(base, root / place, place))

    return item


def mixed_guess(root: Path, kind: str) -> Optional[dict]:
    """
    フォルダの中のファイルが, 種類の違うファイルの組に見えるかを, 読み込む前に調べる
    関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    kind: str
        件の種類

    Returns
    ----------
    guess: Optional[dict]
        main (件にする側の名前. 名前で組にしていなければ空), others (相手のフォルダか
        ファイルか列の名前), names (相手の入力データの名前), kinds (相手の種類), way (名前の
        違う所. 正解の表の列なら table), count (相手のある件の数), alike (組にしても,
        件になるファイルが組にしないときと同じなら True). 種類の違う組にできなければ
        None
    """
    if not other_places(root, kind):
        return None
    files, table, plain, pointed = guess_files(root, kind)
    if pointed or not plain:
        return None

    # 組にしない読み方では, transforms.json が指す画像は件にしない
    if kind == "image":
        plain, _ = split_frames(root, plain, None)
    places = [file.relative_to(root).as_posix() for file in files]
    depths = scene_depths(root, places, None) if kind == "image" else {}
    mixed = mixed_ways(root, places, kind, depths, table)
    if mixed is None:
        return None
    pairs = mixed.columns or {
        name: [held[name] for held in mixed.parts.places.values()
               if name in held] for name in mixed.parts.others
    }
    kinds = [str(next(kind_of(place) for place in (
        found.values() if isinstance(found, dict) else found
    ))) for found in pairs.values()]
    used: set[str] = set()
    held = {*places} if mixed.columns else {*mixed.parts.places}
    guess = {
        "main": "" if mixed.columns else mixed.parts.main,
        "others": [*pairs], "kinds": kinds,
        "names": [material_name(name, used, KIND_WORDS[other]["base"])
                  for name, other in zip(pairs, kinds)],
        "way": "table" if mixed.columns else mixed.parts.way,
        "count": max(map(len, pairs.values())),
        "alike": held == {file.relative_to(root).as_posix()
                          for file in plain}
    }

    return guess


def guess_files(
    root: Path, kind: str
) -> tuple[list[Path], Optional[pd.DataFrame], list[Path], dict[str, str]]:
    """
    読み込む前に, 件の種類のファイルと正解の表を調べる関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    kind: str
        件の種類

    Returns
    ----------
    found: tuple[
        list[Path], Optional[pd.DataFrame], list[Path], dict[str, str]
    ]
        ファイル, 正解の表 (無いか, 使えなければ None), 表が同じ種類の組の相手として
        指すものを除いたファイル, 指されたファイルの場所 (split_pointed)
    """
    files = list_files(root, extensions_of(kind), IMAGE_LEVELS)
    try:
        table = read_metadata(root / METADATA_TABLE, kind) if (
            (root / METADATA_TABLE).is_file()
        ) else None
    except ValueError:
        table = None
    plain, pointed = files, {}
    if table is not None:
        turned = turned_table(table, kind)
        table = table if turned is None else turned
        plain, pointed = split_pointed(table, root, files, kind)

    return files, table, plain, pointed


def guess_every(path: Union[str, Path], kind: str) -> Optional[dict]:
    """
    同じ種類の組に, 種類の違う相手も足せるフォルダかを, 読み込む前に調べる関数

    Parameters
    ----------
    path: Union[str, Path]
        ディレクトリ
    kind: str
        image か audio

    Returns
    ----------
    guess: Optional[dict]
        EVERY_WAY で読んだときの main (件にする側の名前. 名前で組にしていなければ
        空), others (相手のフォルダかファイルか列の名前), names (相手の入力データの名前),
        kinds (相手の種類), count (種類の違う相手のある件の数). 「組」で読むときと相手
        が変わらなければ None
    """
    root = Path(path)
    if not root.is_dir() or not other_places(root, kind):
        return None
    try:
        files, table, pointed = planned_files(root, kind)
        if not files:
            return None
        kept, mixed = every_files(
            root, files, kind, bool(pointed), None, table
        )
        kept = kept if kind != "image" else labeled_files(
            root, kept, mixed.parts
        )
        groups = every_groups(
            root, [file.relative_to(root).as_posix() for file in kept], kind,
            table, pointed, mixed
        )
    except ValueError:
        return None
    if mixed.more is None and not (
        mixed.columns and (pointed or mixed.parts is not None)
    ):
        return None

    # 種類の違う相手のある件の数
    kinds = [next((kind_of(place) for place in (*group.places, *group.extra)
                   if place is not None), None) or kind for group in groups]
    crossed = [group.places for group, own in zip(groups, kinds)
               if own != kind]
    count = sum(any(held) for held in zip(*crossed))
    if not count:
        return None
    used: set[str] = set()
    guess = {
        "main": "" if mixed.parts is None else mixed.parts.main,
        "others": [group.place for group in groups], "kinds": kinds,
        "names": [material_name(group.column, used, KIND_WORDS[own]["base"])
                  for group, own in zip(groups, kinds)],
        "count": count,
    }

    return guess


def planned_files(
    root: Path, kind: str
) -> tuple[list[Path], Optional[pd.DataFrame], dict[str, str]]:
    """
    組を決める前の件にするファイルと正解の表を, 読み込みと同じ手順で決める関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    kind: str
        image か audio

    Returns
    ----------
    planned: tuple[list[Path], Optional[pd.DataFrame], dict[str, str]]
        件にするファイル (読み込みが理由を伝えて止まる, 全ての音声が正解の音声のフォル
        ダでは空), 正解の表 (無いか使わなければ None), 表が指す同じ種類のファイルの
        場所

    Raises
    ----------
    ValueError
        正解の表を使えず, 読み込みも止まる場合
    """
    files = list_files(root, extensions_of(kind), IMAGE_LEVELS)
    kept, table, pointed = files, None, {}
    if kind == "image" and files:
        plan = metadata_plan(root)
        if plan is not None:
            table, _ = read_planned(plan, root, files, None)
        if table is not None:
            split = split_listed if plan["optional"] else split_pointed
            kept, pointed = split(table, root, files)
    elif files and (root / METADATA_TABLE).is_file():
        table = read_metadata(root / METADATA_TABLE, kind)
        kept, record = split_target_audio(table, root, files)
        pointed = dict(record.get("places") or {})

    # 相手の側を file_name に書いた表なら, 件の側から見た表への置き換え
    turned = None if kept and pointed else turned_table(table, kind)
    planned = (kept, table, pointed) if turned is None else (
        files, turned, {}
    )

    return planned


def labeled_files(
    root: Path, files: list[Path], parts: Optional[Parts]
) -> list[Path]:
    """
    件にする画像のうち, ラベルの表に無くて読み込みが除くものを, 件から外す関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    files: list[Path]
        件にする画像
    parts: Optional[Parts]
        同じ種類の組の分け方

    Returns
    ----------
    kept: list[Path]
        残る画像 (クラスのフォルダがあるか, ラベルの表が 1 つでなければ全て)

    Raises
    ----------
    ValueError
        ラベルの表を使えず, 読み込みも止まる場合
    """
    tables = label_tables(root) if (
        pair_labels(root, files, parts, splits=True) is None
    ) else []
    kept = files if len(tables) != 1 else (
        table_labels(root, files, *tables[0])[0]
    )

    return kept


def every_groups(
    root: Path, mains: list[str], kind: str, table: Optional[pd.DataFrame],
    pointed: dict[str, str], mixed: Mixed
) -> list[Group]:
    """
    EVERY_WAY で読むときの組を, 読み込む前に, 読み込みと同じ順で並べる関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    mains: list[str]
        件の場所
    kind: str
        件の種類
    table: Optional[pd.DataFrame]
        正解の表 (無ければ None)
    pointed: dict[str, str]
        正解の表が指す同じ種類のファイルの場所 (split_pointed)
    mixed: Mixed
        組の決め方 (every_files)

    Returns
    ----------
    groups: list[Group]
        表の列が指す同じ種類のファイル, 表の列が指す種類の違うファイル, 名前で決め
        た同じ種類の組と種類の違う組の順

    Raises
    ----------
    ValueError
        正解の表の列を足せず, 読み込みも止まる場合
    """
    groups, columns = [], []
    if table is not None:
        rows, record = attach_metadata(
            pd.DataFrame({"path": mains}), table, kind
        )
        columns = record["columns"]
        groups = [*table_groups(root, rows, kind, columns, pointed),
                  *crossed_groups(rows, mixed.columns)]

    # 名前で決めた組の列は, 読み込みが作る列と正解の表の列に重ねない
    taken = {*METADATA_KINDS[kind]["made"], *columns, "path", "label"}
    for parts in (mixed.parts, mixed.more):
        if parts is not None:
            groups += [
                group._replace(column=free_column(group.column, taken))
                for group in named_groups(mains, parts)
            ]

    return groups


def every_findings(data: Data) -> list[dict]:
    """
    同じ種類の組に, 種類の違う相手も足せるのに読んでいないときの気付きを返す関数

    Parameters
    ----------
    data: Data
        画像か音声のデータ

    Returns
    ----------
    findings: list[dict]
        全ての種類を足す読み方の気付き (足せるものが無いか, 分け方を「組」のほかに決め
        ていれば空)
    """
    chosen = (data.source.get("options") or {}).get("folders")
    root = data.source.get("root")
    guess = guess_every(root, data.kind) if root and (
        chosen in (None, "pair") and "path" in data.frame
    ) else None
    if guess is None:
        return []
    owner, noun = METADATA_KINDS[data.kind]["noun"], "と".join(
        METADATA_KINDS[other]["noun"]
        for other in dict.fromkeys(guess["kinds"]) if other != data.kind
    )

    # クラスか別の件として読んだファイルは, 組とは限らない
    paired = bool(data.source.get("paired_files"))
    findings = [{
        "severity": "warning" if paired else "info",
        "code": "unread_partners", "message": (
            f"{owner}どうしの組になる件に、{noun}も {guess['count']:,} 件分ありま"
            f"すが、読んでいません。{owner}どうしの組と{noun}を一緒に使うなら、読"
            f"み込みの設定「{OPTION_NAMES['folders']}」を「{EVERY_NAME}」にして"
            "ください。"
        ), "columns": [name for name in guess["others"]
                       if name in data.frame],
    }]

    return findings


def mixed_findings(data: Data) -> list[dict]:
    """
    件の種類のファイルだけを読んだフォルダに, 種類の違う組の相手があるときの気付きを
    返す関数

    Parameters
    ----------
    data: Data
        画像か音声のデータ

    Returns
    ----------
    findings: list[dict]
        組として読む選び方の気付き (種類の違う組にできなければ空)
    """
    root, kind = Path(data.source["root"]), data.kind
    guess = mixed_guess(root, kind) if root.is_dir() else None
    if guess is None:
        return []
    owner = METADATA_KINDS[kind]["noun"]
    noun = "と".join(METADATA_KINDS[other]["noun"]
                     for other in dict.fromkeys(guess["kinds"]))
    head = (
        f"正解の表 {METADATA_TABLE} には、{owner}と組になる{noun}のファイルの場所"
        f"も書いてありますが、{owner}だけを読みました。"
    ) if guess["way"] == "table" else (
        f"名前か番号が同じ{noun}が {guess['count']:,} 件ありますが、{owner}だけを"
        "読みました。"
    )
    findings = [{
        "severity": "warning" if guess["alike"] else "info",
        "code": "pairable_files", "message": (
            f"{head}{owner}と{noun}を組にして使うなら、読み込みの設定「"
            f"{OPTION_NAMES['folders']}」を「{FOLDER_WAYS['pair']}」にしてくだ"
            f"さい。{owner}を 1 件ずつのデータ、{noun}をその相手として読み直しま"
            "す。"
        ), "columns": [name for name in guess["others"]
                       if guess["way"] == "table" and name in data.frame],
    }]

    return findings


def cloud_findings(data: Data) -> list[dict]:
    """
    点群だけを読んだフォルダに, 組にできる画像があるときの気付きを返す関数

    Parameters
    ----------
    data: Data
        点群のデータ

    Returns
    ----------
    findings: list[dict]
        画像の側から組として読む選び方の気付き (画像と点群の組にできなければ空)
    """
    root = Path(data.source["root"])
    guess = mixed_guess(root, "image") if (
        root.is_dir() and "path" in data.frame
    ) else None
    if guess is None or "pointcloud" not in guess["kinds"]:
        return []
    owner, noun = (METADATA_KINDS[kind]["noun"]
                   for kind in ("image", "pointcloud"))
    findings = [{
        "severity": "info", "code": "pairable_files", "message": (
            f"この{noun}と組になる{owner}もありますが、{noun}だけを読みました。"
            f"{owner}から{noun}を作る課題のように、組にして使うなら、「"
            f"{LOADER_NAMES['image_folder']}」として読み込み、読み込みの設定「"
            f"{OPTION_NAMES['folders']}」を「{FOLDER_WAYS['pair']}」にしてくだ"
            f"さい。{owner}を 1 件ずつのデータ、{noun}をその相手として読みます。"
        ), "columns": [],
    }]

    return findings
