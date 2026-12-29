"""
長い録音を, 決まった秒数の区間に分けて 1 件ずつ読む部品

10 分の録音を 1 件として学習すると, メモリが足りなくなり, 件数も増えない. 音声の
ファイルは書き換えずに, 表の行だけを区間ごとに増やし, 場所の列に区間を付ける
(frames.sound_part). 組の相手と正解の音声も, 同じ秒の区間にする

- 最後の余りは, 録音の終わりに合わせて手前へずらした区間にする. 捨てる音も, 足す無
  音も無い代わりに, 1 つ前の区間と重なる
- 分ける長さより短い録音だけは, 後ろに無音を足して 1 件にする
- 隣の区間と重ねて分けることもできる. 区間の端は, モデルが外側の音を見られず, 周波数を
  そろえる計算でも値が崩れるので, 推論で答えをつなぐときに, 端の答えを使わずに済む
"""
import math
import struct
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ml_eda.audio import audio_chunks
from ml_eda.data import Data
from ml_eda.demonstrations import FRAME_COLUMN, TEST_RATIO, VALID_RATIO
from ml_eda.frames import sound_part
from ml_eda.media import EXAMPLES, MAX_FILES, METADATA_TABLE
from ml_eda.names import OPTION_NAMES, SPLIT_METHOD_NAMES

# 読み込みの設定の名前 (分ける長さと, 隣の区間と重ねる長さ)
SECONDS_OPTION, OVERLAP_OPTION = "split_seconds", "split_overlap"

# 足す列. 録音の場所, 区間の番号, 始まりの秒, 足した無音の秒, 録音の全体の秒. 1 つの
# 正解の音声を何本もの録音で使うときだけ, 同じ音を使う録音のまとまりの列も足す
FILE_COLUMN, START_COLUMN, SILENCE_COLUMN, WHOLE_COLUMN, GROUP_COLUMN = (
    "file", "start", "silence", "whole_seconds", "sound_group"
)
PART_COLUMNS = [FILE_COLUMN, FRAME_COLUMN, START_COLUMN, SILENCE_COLUMN,
                WHOLE_COLUMN]

# 組の長さが同じとみなす差 (秒). 録音の道具によって, 終わりが数サンプル違うことがある
NEAR_SECONDS = 0.05

# 重ねて分けるときに, 区間の始まりを合わせる細かさ (1 秒をいくつに分けるか). 8000,
# 11025, 16000, 22050, 44100, 48000 など, よく使う周波数は 25 で割り切れる
GRID_RATE = 25

# 無音を足した割合を注意にする下限. 正解も無音なら, RMSE が 5% ほど小さく出る
SILENT_SHARE = 0.1

# 分けられることを伝える, 一番長い音の秒
LONG_SECONDS = 30.0

# これより多くの録音 (同じ音を使うまとまり) があれば, 録音ごとに分割する
FEW_SOUNDS = 2


def chosen_seconds(given: Any) -> Optional[float]:
    """
    読み込みの設定に書いた, 録音を分ける長さを読む関数

    Parameters
    ----------
    given: Any
        設定の値 (画面の欄からは文字で届く)

    Returns
    ----------
    seconds: Optional[float]
        秒 (設定が無いか空なら None. 1 つの音声を 1 件にする)

    Raises
    ----------
    ValueError
        0 より大きい数でない場合
    """
    if given is None or given == "":
        return None
    try:
        seconds = float(given)
    except (TypeError, ValueError):
        seconds = math.nan
    if not (math.isfinite(seconds) and seconds > 0):
        raise ValueError(
            f"「{OPTION_NAMES[SECONDS_OPTION]}」は 0 より大きい数にしてください: "
            f"{given}"
        )

    return seconds


def chosen_overlap(given: Any, seconds: Optional[float]) -> float:
    """
    読み込みの設定に書いた, 隣の区間と重ねる長さを読む関数

    Parameters
    ----------
    given: Any
        設定の値 (画面の欄からは文字で届く)
    seconds: Optional[float]
        録音を分ける長さ (分けないなら None)

    Returns
    ----------
    overlap: float
        秒 (設定が無いか空なら 0. 重ねない)

    Raises
    ----------
    ValueError
        0 以上で, 分ける長さの半分までの数でない場合と, 録音を分けていない場合
    """
    if given is None or given == "":
        return 0.0
    try:
        overlap = float(given)
    except (TypeError, ValueError):
        overlap = math.nan
    if overlap == 0:
        return 0.0
    label, whole = OPTION_NAMES[OVERLAP_OPTION], OPTION_NAMES[SECONDS_OPTION]
    if seconds is None:
        raise ValueError(
            f"「{label}」は、録音を分けるときだけ使えます。「{whole}」も入れてくだ"
            "さい。"
        )

    # 半分より長く重ねると, 1 つの所を 3 つ以上の区間が含む
    if not 0 < overlap <= seconds / 2:
        raise ValueError(
            f"「{label}」は、0 以上で、「{whole}」の半分 ({seconds / 2:g}) までの"
            f"数にしてください: {given}"
        )

    return overlap


def lapped_step(length: int, overlap: int, rate: int) -> tuple[int, int]:
    """
    重ねて分けるときの, 隣の区間の始まりまでのサンプルの数を返す関数

    前処理で周波数をそろえても, 区間の始まりがそろえた後のサンプルの番号と合うように,
    始まりを 1/GRID_RATE 秒の倍数にする. 合わないと, つなぐときに 1 サンプルより短い
    ずれが残る

    Parameters
    ----------
    length: int
        区間のサンプルの数
    overlap: int
        重ねるサンプルの数
    rate: int
        サンプリング周波数

    Returns
    ----------
    step: tuple[int, int]
        始まりまでのサンプルの数と, 始まりをそろえるサンプルの数 (重ねないか, 区間が
        短くてそろえられなければ 1)
    """
    if not overlap:
        return length, 1
    grid = rate // math.gcd(rate, GRID_RATE)
    apart = max(length - overlap, 1)

    # 重なりを半分より長くしないように切り上げ, 重なりが無くなるときだけ切り捨てる
    even = math.ceil(apart / grid) * grid
    even = even if even < length else apart // grid * grid
    step = (even, grid) if even else (apart, 1)

    return step


def part_starts(
    count: int, length: int, step: int, grid: int = 1
) -> list[int]:
    """
    1 本の録音の, 区間の始まりを返す関数

    Parameters
    ----------
    count: int
        録音のサンプルの数
    length: int
        区間のサンプルの数
    step: int
        隣の区間の始まりまでのサンプルの数 (length なら重ねない)
    grid: int = 1
        始まりをそろえるサンプルの数

    Returns
    ----------
    starts: list[int]
        始まりのサンプルの番号. 余りがあれば, 最後の区間は録音の終わりに合わせる
        (grid の倍数にするために, 終わりを少しだけ越えることがある. 録音が区間より短
        ければ, 初めからの 1 つだけ)
    """
    starts = list(range(0, max(count - length, 0) + 1, step))
    if starts[-1] + length < count:
        starts.append(math.ceil((count - length) / grid) * grid)

    return starts


def split_sounds(
    frame: pd.DataFrame, root: Path, seconds: float, columns: list[str],
    pairs: list[dict], overlap: float = 0.0
) -> tuple[pd.DataFrame, dict]:
    """
    1 行が 1 つの音声の表を, 1 行が 1 つの区間の表にする関数

    Parameters
    ----------
    frame: pd.DataFrame
        読み込みの表 (path, sample_rate, frames, duration, error など)
    root: Path
        読むディレクトリ
    seconds: float
        分ける長さ (秒)
    columns: list[str]
        組の相手と正解の音声の場所の列 (同じ秒の区間に分ける)
    pairs: list[dict]
        組にした音声の記録 (paired_files). 1 件の形と, 形の違う数を書き替える
    overlap: float = 0.0
        隣の区間と重ねる長さ (秒)

    Returns
    ----------
    split: tuple[pd.DataFrame, dict]
        区間ごとの表 (PART_COLUMNS を足す. 読めない音声は 1 行のまま) と, 記録
        (seconds, files: 録音の数, uneven: 組の長さが違う録音の数,
        uneven_examples, 重ねたときだけ overlap)

    Raises
    ----------
    ValueError
        列の名前が重なる場合と, 件数が多すぎる場合
    """
    clashes = [name for name in (*PART_COLUMNS, GROUP_COLUMN)
               if name in frame.columns]
    if clashes:
        raise ValueError(
            f"正解の表 {METADATA_TABLE} の列 {'、'.join(clashes)} は、録音を分け"
            "るときに読み込みが作る列と名前が重なります。表の列の名前を変えてから、"
            "選び直してください。"
        )

    # 録音ごとの区間. 読めない音声は, 理由を残したまま 1 行にする
    heads: dict[str, Optional[dict]] = {}
    places: dict[str, list] = {name: [] for name in ("path", *columns)}
    rows: list[int] = []
    made: list[tuple] = []
    uneven: list[str] = []
    for index, name in enumerate(frame["path"].tolist()):
        given = {"path": name, **{
            column: frame[column].iloc[index] for column in columns
        }}
        rate = frame["sample_rate"].iloc[index]
        if pd.isna(rate) or pd.notna(frame["error"].iloc[index]):
            rows.append(index)
            made.append((name, 0, 0.0, *[math.nan] * 4))
            for column, value in given.items():
                places[column].append(value)
            continue

        # 組の長さが違えば, 短いほうの終わりまで
        rate, count = int(rate), int(frame["frames"].iloc[index])
        length, usable = max(round(seconds * rate), 1), count
        step, grid = lapped_step(length, round(overlap * rate), rate)
        for column in columns:
            head = partner_head(root, given[column], heads)
            other = count / rate if head is None else (
                head["frames"] / head["sample_rate"]
            )
            if abs(other - count / rate) > NEAR_SECONDS:
                usable = min(usable, int(other * rate + 1e-6))
                uneven += [name] if name not in uneven[-1:] else []
        if len(rows) + usable // step > MAX_FILES:
            raise ValueError(
                f"録音を {seconds:g} 秒ごとに分けると、上限の {MAX_FILES:,} 件を超え"
                f"ます。「{OPTION_NAMES[SECONDS_OPTION]}」を大きくしてください。"
            )
        for number, first in enumerate(
            part_starts(usable, length, step, grid)
        ):
            start, end = first / rate, (first + length) / rate
            silent = max(first + length - usable, 0) / rate
            rows.append(index)
            made.append((name, number, start, silent, count / rate, length,
                         length / rate))
            for column, value in given.items():
                places[column].append(
                    sound_part(value, start, end)
                    if isinstance(value, str) else None
                )

    # 行を増やし, 場所, 長さ, 大きさを区間のものにする
    table = frame.iloc[rows].reset_index(drop=True)
    for column, values in places.items():
        table[column] = pd.Series(values, dtype=object)
    added = pd.DataFrame(made, columns=[*PART_COLUMNS, "length", "seconds"])
    if "bytes" in table.columns:
        share = added["length"] / table["frames"].where(table["frames"] > 0)
        table["bytes"] = (table["bytes"] * share.clip(upper=1)).round()
        table["frames"] = added["length"]
    table["duration"] = added["seconds"]
    table[PART_COLUMNS] = added[PART_COLUMNS]
    groups = shared_groups(frame, columns)
    if groups is not None:
        table[GROUP_COLUMN] = groups.iloc[rows].to_numpy()

    # 組の相手の形も区間のものにする
    for item in pairs:
        shape_parts(item, frame[item["column"]].tolist(), heads, seconds)
    split = (table, {
        "seconds": seconds, "files": int(frame["error"].isna().sum()),
        "uneven": len(uneven), "uneven_examples": uneven[:EXAMPLES],
        **({"overlap": overlap} if overlap else {})
    })

    return split


def partner_head(
    root: Path, value: Any, heads: dict[str, Optional[dict]]
) -> Optional[dict]:
    """
    組の相手の音声のヘッダーを, 1 つの音声につき 1 度だけ読む関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    value: Any
        音声の場所 (相手が無ければ文字でない値)
    heads: dict[str, Optional[dict]]
        読んだヘッダー (書き足す)

    Returns
    ----------
    head: Optional[dict]
        audio_chunks の結果 (相手が無いか, 読めなければ None. 読めない理由は, 1 件
        を読むときに伝わる)
    """
    if not isinstance(value, str):
        return None
    if value not in heads:
        try:
            heads[value] = audio_chunks(root / value)
        except (ImportError, ValueError, OSError, struct.error):
            heads[value] = None
    head = heads[value]

    return head


def shape_parts(
    item: dict, places: list, heads: dict[str, Optional[dict]],
    seconds: float
) -> None:
    """
    組にした音声の記録の, 1 件の形と, 形の違う数を, 区間のものに書き替える関数

    Parameters
    ----------
    item: dict
        paired_files の 1 つ
    places: list
        録音ごとの, 相手の音声の場所
    heads: dict[str, Optional[dict]]
        場所から, 相手の音声のヘッダー
    seconds: float
        分ける長さ (秒)

    Returns
    ----------
    None
    """
    found = {place: heads.get(place) for place in places
             if isinstance(place, str)}
    shapes = {
        place: (head["channels"], max(round(seconds * head["sample_rate"]), 1))
        for place, head in found.items() if head is not None
    }
    if not shapes:
        return
    common = Counter(shapes.values()).most_common(1)[0][0]
    odd = [f"{place} は {' x '.join(map(str, shape))}"
           for place, shape in shapes.items() if shape != common]
    item.update({"shape": list(common), "odd": len(odd),
                 "odd_examples": odd[:EXAMPLES]})


def shared_groups(
    frame: pd.DataFrame, columns: list[str]
) -> Optional[pd.Series]:
    """
    同じ相手の音声を使う録音を, 1 つのまとまりにする関数

    1 つの雑音の無い音声に, 違う雑音を足した録音などは, 学習用と検証用に分かれると,
    正解が同じになる

    Parameters
    ----------
    frame: pd.DataFrame
        1 行が 1 つの録音の表
    columns: list[str]
        組の相手と正解の音声の場所の列

    Returns
    ----------
    groups: Optional[pd.Series]
        行ごとの, まとまりの先頭の録音の場所 (同じ相手を使う録音が無ければ None)
    """
    # 相手を通してつながる録音を, 先に出た録音の番号へまとめる
    owner = list(range(len(frame)))
    first: dict[str, int] = {}
    for column in columns:
        for index, place in enumerate(frame[column].tolist()):
            if isinstance(place, str):
                low, high = sorted((
                    top_owner(owner, index),
                    top_owner(owner, first.setdefault(place, index))
                ))
                owner[high] = low
    tops = [top_owner(owner, index) for index in range(len(frame))]
    if tops == list(range(len(frame))):
        return None
    groups = frame["path"].iloc[tops].reset_index(drop=True)

    return groups


def top_owner(owner: list[int], index: int) -> int:
    """
    まとまりの先頭の番号をたどる関数

    Parameters
    ----------
    owner: list[int]
        番号ごとの, 1 つ前の番号
    index: int
        たどり始める番号

    Returns
    ----------
    index: int
        先頭の番号
    """
    while owner[index] != index:
        index = owner[index]

    return index


def group_name(frame: pd.DataFrame) -> str:
    """
    学習用と検証用に分けてはいけないまとまりの列を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        区間ごとの表

    Returns
    ----------
    column: str
        録音の列か, 同じ相手を使う録音のまとまりの列
    """
    column = GROUP_COLUMN if GROUP_COLUMN in frame.columns else FILE_COLUMN

    return column


def sounds_split(frame: pd.DataFrame) -> dict:
    """
    録音を区間に分けたデータの, 分割の下書きを返す関数

    同じ録音の区間は似ているので, 件ごとに無作為に分けると, 新しい録音での誤差が実際
    より小さく出る

    Parameters
    ----------
    frame: pd.DataFrame
        区間ごとの表

    Returns
    ----------
    split: dict
        録音 (同じ相手を使う録音があれば, そのまとまり) ごとの分割. 2 つまでなら, 時
        刻の後ろを検証用とテスト用にする分割
    """
    parts = frame[frame["error"].isna()]
    column = group_name(frame)
    if parts[column].nunique() > FEW_SOUNDS:
        # 割合に収まる録音が無ければ, 小さい録音が検証用になる
        split = {"method": "group", "column": column, "valid": VALID_RATIO,
                 "test": TEST_RATIO, "seed": 0}
        return split

    # 分け目で重なる最後の区間を除いても (part_boundary), どの分割も 0 件にならない
    # だけの割合にする. 学習用が 4 割を切るなら, テスト用を作らない
    needed = needed_share(parts)
    valid, test = max(VALID_RATIO, needed), max(TEST_RATIO, needed)
    if valid + test > 0.6:
        valid, test = min(valid, 0.5), 0.0
    split = {"method": "time", "time": FRAME_COLUMN, "valid": valid,
             "test": test, "seed": 0}

    return split


def needed_share(parts: pd.DataFrame) -> float:
    """
    時刻の順に分けるときに, 1 つの分割に要る割合を返す関数

    Parameters
    ----------
    parts: pd.DataFrame
        読めた区間の表

    Returns
    ----------
    share: float
        割合 (小数の 2 桁に切り上げ. 重なる区間があれば, 録音 1 本につき 2 件の分)
    """
    each = 2 if is_lapped(parts).any() else 1
    least = parts[FILE_COLUMN].nunique() * each
    share = math.ceil(least / max(len(parts), 1) * 100) / 100

    return share


def previous_ends(parts: pd.DataFrame) -> pd.Series:
    """
    同じ録音の 1 つ前の区間の終わりを返す関数

    Parameters
    ----------
    parts: pd.DataFrame
        区間の表 (録音ごとに, 始まりの順に並んでいる)

    Returns
    ----------
    ends: pd.Series
        終わりの秒 (初めの区間では欠損)
    """
    ends = (parts[START_COLUMN] + parts["duration"]).groupby(
        parts[FILE_COLUMN], sort=False
    ).shift()

    return ends


def is_lapped(parts: pd.DataFrame) -> pd.Series:
    """
    1 つ前の区間と重なる区間かを返す関数

    Parameters
    ----------
    parts: pd.DataFrame
        区間の表 (録音ごとに, 始まりの順に並んでいる)

    Returns
    ----------
    lapped: pd.Series
        重なるなら True (録音の終わりに合わせて手前へずらした区間)
    """
    lapped = previous_ends(parts) > parts[START_COLUMN] + 1e-6

    return lapped


def part_boundary(
    data: Data, rows: list[int], assigned: pd.Series, mark: str
) -> pd.Series:
    """
    前の区間と違う分割に入った, 前の区間と重なる区間に目印を付ける関数

    同じ音が学習用と検証用の両方に入ると, 誤差が実際より小さく出る

    Parameters
    ----------
    data: Data
        読み込んだデータ
    rows: list[int]
        行ごとの, 元のデータの位置
    assigned: pd.Series
        行ごとの分割の名前
    mark: str
        除く行の目印

    Returns
    ----------
    marked: pd.Series
        除く行を mark にした分割の名前 (録音を分けていなければ, 渡したもの)
    """
    if not data.source.get("sound_split"):
        return assigned

    # 手順で落とした区間は, 比べる相手にも除く行にもしない
    names = pd.Series(None, index=range(len(data.frame)), dtype=object)
    names.iloc[rows] = assigned.to_numpy()
    before = names.shift()
    crossing = is_lapped(data.frame.reset_index(drop=True)) & (
        before.notna() & (before != names)
    )
    marked = assigned.astype(object).copy()
    marked[crossing.iloc[rows].to_numpy()] = mark

    return marked


def divided_text(
    data: Data, rows: Any, splits: pd.Series, group: Optional[str]
) -> str:
    """
    同じ録音の区間が複数の分割に分かれていることを伝える文を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    rows: Any
        元の行の位置
    splits: pd.Series
        行ごとの分割の名前 (rows と同じ並び)
    group: Optional[str]
        分割に使ったまとまりの列 (無ければ None)

    Returns
    ----------
    text: str
        文 (録音を分けていないか, 分かれていなければ空)
    """
    if not data.source.get("sound_split"):
        return ""
    column = group_name(data.frame)
    names = data.frame[column].iloc[rows].to_numpy()
    count = int((splits.groupby(names).nunique() > 1).sum())
    if not count or group == column:
        return ""
    what = "録音の区間" if column == FILE_COLUMN else (
        "まとまり (同じ相手の音を使う録音) の区間"
    )
    text = (
        f"{count} 個の{what}が、学習用と検証用などに分かれています。同じ録音の区間は"
        "よく似ているので、新しい録音での誤差を実際より小さく測ってしまいます。分割"
        f"を{split_text(sounds_split(data.frame))}にしてください。"
    )

    return text


def split_text(split: dict) -> str:
    """
    分割の下書きを, 画面の設定の名前で書く関数

    Parameters
    ----------
    split: dict
        sounds_split の結果

    Returns
    ----------
    text: str
        分割のしかたと列
    """
    column = split.get("column", split.get("time"))
    text = f"「{SPLIT_METHOD_NAMES[split['method']]}」(列 {column})"

    return text


def silent_share(
    wholes: np.ndarray, seconds: float, overlap: float = 0.0
) -> float:
    """
    録音を分けたときに, 足した無音が全体に占める割合を返す関数

    Parameters
    ----------
    wholes: np.ndarray
        録音ごとの長さ (秒)
    seconds: float
        分ける長さ (秒)
    overlap: float = 0.0
        隣の区間と重ねる長さ (秒)

    Returns
    ----------
    share: float
        割合
    """
    counts = np.ceil((wholes - overlap) / (seconds - overlap) - 1e-9)
    parts = np.maximum(counts, 1).sum()
    silent = np.maximum(seconds - wholes, 0).sum()
    share = float(silent / max(parts * seconds, 1e-12))

    return share


def shorter_seconds(wholes: np.ndarray, seconds: float) -> float:
    """
    足す無音の割合が SILENT_SHARE より少なくなる, 一番大きい秒数を返す関数

    Parameters
    ----------
    wholes: np.ndarray
        録音ごとの長さ (秒. 0 は除いてある)
    seconds: float
        今の分ける長さ (秒)

    Returns
    ----------
    shorter: float
        秒 (読みやすい桁に切り捨て)
    """
    fits = [length for length in np.unique(wholes)
            if length < seconds
            and silent_share(wholes, length) < SILENT_SHARE]
    shorter = float(max(fits, default=wholes.min()))
    scale = 10 if shorter >= 1 else 1000
    shorter = max(math.floor(shorter * scale), 1) / scale

    return shorter


def sound_split_findings(data: Data, longest: float) -> list[dict]:
    """
    録音を区間に分けたことか, 分けられることの気付きを返す関数

    Parameters
    ----------
    data: Data
        音声のデータ
    longest: float
        一番長い 1 件の秒

    Returns
    ----------
    findings: list[dict]
        split_sounds, few_parts, silent_parts, uneven_sounds (分けたとき) か,
        long_sounds (分けずに読んだ長い録音があるとき) の気付き
    """
    found: list[tuple[str, str, str, list[str]]] = []
    if data.source.get("sound_split"):
        found = [*split_messages(data), *length_messages(data)]
    elif longest >= LONG_SECONDS:
        found = [("info", "long_sounds", (
            f"一番長い音は {longest:,.0f} 秒あります。1 本を丸ごとモデルに渡すと、メモ"
            "リが足りないことがあります。読み込みの設定「"
            f"{OPTION_NAMES[SECONDS_OPTION]}」に秒数を入れると、録音を短い区間に分け"
            "て、1 件ずつ使えます。"
        ), ["duration"])]
    findings = [
        {"severity": severity, "code": code, "message": message,
         "columns": columns} for severity, code, message, columns in found
    ]

    return findings


def split_messages(data: Data) -> list[tuple[str, str, str, list[str]]]:
    """
    録音を区間に分けたことと, 分割のしかたを伝える文を作る関数

    Parameters
    ----------
    data: Data
        録音を区間に分けたデータ

    Returns
    ----------
    messages: list[tuple[str, str, str, list[str]]]
        重さ, コード, 文, 列
    """
    parts = data.frame[data.frame["error"].isna()]
    record, split = data.source["sound_split"], sounds_split(data.frame)
    metadata = data.source.get("metadata") or {}
    sounds = {
        *(item["column"] for item in data.source.get("paired_files") or []),
        *((metadata.get("target_audio") or {}).get("columns") or [])
    }
    given = [name for name in ("label", *(metadata.get("columns") or []))
             if name in data.frame.columns and name not in sounds]
    messages = [("info", "split_sounds", (
        f"録音 {record['files']:,} 本を、{record['seconds']:g} 秒ごとの "
        f"{len(parts):,} 件に分けて読みました。"
        + (overlap_text(parts, record["overlap"]) if record.get("overlap") else
           "最後の余りは、録音の終わりに合わせて手前へずらした区間にしました (1 つ前の"
           "区間と重なります)。" if is_lapped(parts).any() else "")
        + "同じ録音の区間はよく似ているので、分割は"
        f"{split_text(split)}にしてください。"
        + (f"録音 1 本に 1 つの値を付けた列 ({'、'.join(given)}) を正解にすると、ど"
           "の区間にも同じ答えが付きます。音の一部だけでは決まらない答えなら、分けず"
           "に使ってください。" if given else "")
    ), [FILE_COLUMN, FRAME_COLUMN])]
    if split["method"] == "time" and needed_share(parts) > 0.5:
        messages.append(("warning", "few_parts", (
            f"区間が {len(parts):,} 件しか無いので、検証用の区間を作れません。「"
            f"{OPTION_NAMES[SECONDS_OPTION]}」を小さくしてください。"
        ), [FILE_COLUMN]))

    return messages


def overlap_text(parts: pd.DataFrame, chosen: float) -> str:
    """
    隣の区間と重ねた実際の長さを伝える文を作る関数

    区間の始まりをそろえるので, 設定の秒数から少し変わる

    Parameters
    ----------
    parts: pd.DataFrame
        区間の表 (録音ごとに, 始まりの順に並んでいる)
    chosen: float
        設定で選んだ, 重ねる長さ (秒)

    Returns
    ----------
    text: str
        画面の文 (重なる区間が無ければ空)
    """
    laps = previous_ends(parts) - parts[START_COLUMN]

    # 最後の区間は録音の終わりに合わせるので, ほかより長く重なることがある. どの録音も
    # 2 つまでにしか分かれなければ, その長さを言う
    inner = laps[parts[FILE_COLUMN].duplicated(keep="last")].dropna()
    laps = (inner if len(inner) else laps.dropna()).round(3)
    if laps.empty:
        return ""
    low, high = laps.min(), laps.max()
    if inner.empty and high > chosen + 1 / GRID_RATE:
        most = "" if low == high else "最大 "
        text = (
            "隣の区間と重ねました。最後の区間は録音の終わりに合わせるので、入れた "
            f"{chosen:g} 秒より長く、{most}{high:g} 秒重なります。"
        )
        return text
    told = f"{low:g} 秒" if low == high else f"{low:g} 秒から {high:g} 秒"
    changed = "" if low == high == round(chosen, 3) else (
        f" (区間の始まりをそろえるので、入れた {chosen:g} 秒とは少し違います)"
    )
    text = f"隣の区間と {told}ずつ重ねました{changed}。"

    return text


def length_messages(data: Data) -> list[tuple[str, str, str, list[str]]]:
    """
    短い録音に足した無音と, 組の音の長さの違いを伝える文を作る関数

    Parameters
    ----------
    data: Data
        録音を区間に分けたデータ

    Returns
    ----------
    messages: list[tuple[str, str, str, list[str]]]
        重さ, コード, 文, 列 (伝えることが無ければ空)
    """
    parts = data.frame[data.frame["error"].isna()]
    record, messages = data.source["sound_split"], []
    seconds = record["seconds"]
    ends = parts[START_COLUMN] + parts["duration"] - parts[SILENCE_COLUMN]
    wholes = ends.groupby(parts[FILE_COLUMN]).max().to_numpy(float)
    wholes = wholes[wholes > 0]
    share = silent_share(wholes, seconds, record.get("overlap", 0.0))
    if share >= SILENT_SHARE:
        messages.append(("warning", "silent_parts", (
            f"録音 {int((wholes < seconds).sum()):,} 本は {seconds:g} 秒より短いので、"
            f"後ろに無音を足しました。無音は全体の {share:.0%} です。正解の音も無音に"
            "なるので、RMSE は、無音が無いときより約 "
            f"{1 - math.sqrt(1 - share):.0%} 小さく出ます。「"
            f"{OPTION_NAMES[SECONDS_OPTION]}」を "
            f"{shorter_seconds(wholes, seconds):g} 秒以下にすると、無音を減らせます。"
        ), [SILENCE_COLUMN]))
    if record["uneven"]:
        messages.append(("warning", "uneven_sounds", (
            f"組の音の長さが {NEAR_SECONDS:g} 秒より大きく違う録音が "
            f"{record['uneven']:,} 本あります (例: "
            f"{'、'.join(record['uneven_examples'])})。短いほうの終わりまでを使い、"
            "その先は使っていません。始まりの時刻がそろっているかを確認してくださ"
            "い。"
        ), [FILE_COLUMN]))

    return messages
