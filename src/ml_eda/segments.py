"""
時間の区間の正解. 音声のフォルダに置いた区間の表 (segments.csv) を音声ごとの
区間の列に読み, 正解の手順 segment_frames で刻みごとのクラスの並びにする
"""
import json
import math
import unicodedata
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ml_eda.audioprep import positive_number
from ml_eda.names import quoted_step

# 区間の表の名前 (音声のフォルダの直下に置く)
SEGMENTS_TABLE = "segments.csv"

# 区間の表の音声の場所の列 (正解の表 metadata.csv と同じ名前. 同じ
# フォルダに 2 つの表を書くとき, 片方だけ名前が違うと迷うため)
FILE_COLUMN = "file_name"

# 区間の表の列 (音声の場所, 始まりと終わりの秒, 区間の種類)
SEGMENT_COLUMNS = (FILE_COLUMN, "start", "end", "label")

# 読み込みが音声の行に足す, 区間の並びの列
SEGMENTS_COLUMN = "segments"

# 区間を刻みごとのクラスの並びにする正解の手順の名前
SEGMENT_STEP = "segment_frames"

# 刻みの秒の既定 (多くの学習済みの音声のモデルの出力の 1 刻みと同じ)
DEFAULT_STEP = 0.02

# 刻みの秒の下限. 学習済みの音声のモデルの多くは出力の 1 刻みが 0.02 秒で,
# スペクトログラムから作るモデルでも 0.01 秒が多い. それより細かい正解は
# モデルが出せないので, 0.01 秒のモデルにも半分の余裕を残した値にする
SEGMENT_MIN_STEP = 0.005

# 秒どうしの比べで, 丸めの誤差とみなす幅
TOLERANCE = 1e-9

# 秒を刻みの秒で割った数を, 割り切れたとみなす幅
DIVISIBLE = 1e-6

# 区間の表の呼び方 (エラーと気付きの文に使う)
TITLE = f"区間の表 {SEGMENTS_TABLE}"

# 文に挙げる例の数
EXAMPLES = 3


def read_segments(table: Path) -> pd.DataFrame:
    """
    区間の表を読み, 全ての行が区間として読めるかを確かめる関数

    Parameters
    ----------
    table: Path
        区間の表のファイル

    Returns
    ----------
    segments: pd.DataFrame
        1 行が 1 つの区間の表 (key は音声の場所を比べる形にしたもの,
        file_name は表に書いた場所, start と end は秒の float, label は区間の
        種類). 全ての列が空の行は除く

    Raises
    ----------
    ValueError
        表を読めない, 列が足りない, 音声の場所か種類が空, 秒が数でない,
        始まりが 0 より小さい, 始まりが終わり以上の行がある場合
    """
    # 列の名前 (列 file で書いた表には, 正解の表と同じ名前にするよう
    # 添える). 読み込みの登録が正解の手順を読むので, 読み込みの部品は
    # ここで読む
    from ml_eda.media import metadata_key, read_string_table

    frame = read_string_table(table, TITLE)
    missing = [name for name in SEGMENT_COLUMNS if name not in frame.columns]
    if missing:
        hint = (
            "列 file は、正解の表 metadata.csv と同じ列 file_name に"
            "名前を変えてください。"
            if FILE_COLUMN in missing and "file" in frame.columns else ""
        )
        raise ValueError(
            f"{TITLE} に列 {'、'.join(missing)} がありません。列 "
            "file_name に選んだフォルダからの音声の場所、列 start と end に"
            "区間の始まりと終わりの秒、列 label に区間の種類を書いてから、"
            f"選び直してください。{hint}"
        )
    frame = frame[list(SEGMENT_COLUMNS)]
    frame = frame[frame.notna().any(axis=1)].reset_index(drop=True)

    # 音声の場所と種類は空にできない (どの音声のどの区間かが決まらない
    # ため)
    blank = int(frame[[FILE_COLUMN, "label"]].isna().any(axis=1).sum())
    if blank:
        raise ValueError(
            f"{TITLE} に、列 file_name か label が空の行が {blank} 行あります。"
            "どの音声のどの種類の区間かを書いてから、選び直してください。"
        )

    # 秒は有限の数で, 始まりは 0 以上で終わりより前
    start = pd.to_numeric(frame["start"], errors="coerce")
    end = pd.to_numeric(frame["end"], errors="coerce")
    finite = np.isfinite(start.to_numpy(dtype=float)) & np.isfinite(
        end.to_numpy(dtype=float)
    )
    rules = (
        (~finite, "列 start か end が秒の数でない行",
         "秒を数で書いてから"),
        (finite & (start < 0).to_numpy(), "start が 0 より小さい行",
         "start を 0 以上にしてから"),
        (finite & (start >= end).to_numpy(), "start が end 以上の行",
         "start を end より小さくしてから"),
    )
    for broken, what, fix in rules:
        if broken.any():
            rows = frame[broken].head(EXAMPLES)
            shown = "、".join(
                f"{file} の {first} から {last}" for file, first, last in zip(
                    rows[FILE_COLUMN], rows["start"].fillna("(空)"),
                    rows["end"].fillna("(空)")
                )
            )
            raise ValueError(
                f"{TITLE} に、{what}が {int(broken.sum())} 行あります "
                f"(例: {shown})。{fix}、選び直してください。"
            )

    # 比べる形にそろえた場所と種類 (種類も Unicode の NFC にそろえる)
    segments = pd.DataFrame({
        "key": frame[FILE_COLUMN].map(metadata_key),
        FILE_COLUMN: frame[FILE_COLUMN].str.strip(),
        "start": start.astype(float), "end": end.astype(float),
        "label": frame["label"].map(
            lambda value: unicodedata.normalize("NFC", value.strip())
        ),
    })

    return segments


def attach_segments(
    frame: pd.DataFrame, table: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """
    区間の表の区間を, 同じ場所の音声の行に区間の列として足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        音声の読み込みの行 (path と duration を持つ)
    table: pd.DataFrame
        read_segments で読んだ区間の表

    Returns
    ----------
    attached: tuple[pd.DataFrame, dict]
        区間の列 (1 件の区間の並びの JSON. 区間の無い音声は空の並び) を
        足した行と, 表の記録 (rows 区間の行の数, clipped 音声の終わりで
        切った区間の数, clipped_examples その例, missing 音声の見つから
        ない行の数, missing_examples その例)

    Raises
    ----------
    ValueError
        読み込みの行に区間の列と同じ名前の列がある場合と, 始まりが音声の
        長さ以上の区間がある場合
    """
    # 正解の表の列と名前が重なれば止める (目的変数に選ぶ列を取り違える
    # ため)
    if SEGMENTS_COLUMN in frame.columns:
        raise ValueError(
            f"正解の表 metadata.csv の列 {SEGMENTS_COLUMN} は、{TITLE} から"
            "作る列と名前が重なります。正解の表の列の名前を変えてから、"
            "選び直してください。"
        )

    # 音声の見つからない行は使わない (数と例を気付きにする). 読み込みの
    # 部品はここで読む (read_segments と同じ)
    from ml_eda.media import metadata_key

    paths = frame["path"].map(metadata_key)
    durations = dict(zip(paths, pd.to_numeric(
        frame["duration"], errors="coerce"
    )))
    found = table["key"].isin(set(paths))
    missing = table.loc[~found, FILE_COLUMN].tolist()
    used = table[found].reset_index(drop=True)

    # 始まりが音声の長さ以上の区間は置けないので止める. 終わりが長さを
    # 超える区間は音声の終わりで切る (長さの丸めの違いでよく起きるため)
    length = used["key"].map(durations).astype(float)
    known = length.notna()
    outside = used[known & (used["start"] >= length)]
    if len(outside):
        rows = outside.head(EXAMPLES)
        shown = "、".join(
            f"{file} の区間の始まり {first:g} 秒 (音声は "
            f"{durations[key]:g} 秒)"
            for file, first, key in zip(rows[FILE_COLUMN], rows["start"],
                                        rows["key"])
        )
        raise ValueError(
            f"{TITLE} に、start が音声の長さ以上の行が {len(outside)} 行"
            f"あります。例: {shown}。区間を秒で書いているかと、列 "
            "file_name の音声が合っているかを確認してから、選び直して"
            "ください。"
        )
    over = known & (used["end"] > length)
    clipped = [
        f"{file} の区間の終わり {last:g} 秒 (音声は {limit:g} 秒)"
        for file, last, limit in zip(
            used.loc[over, FILE_COLUMN], used.loc[over, "end"], length[over]
        )
    ]
    used.loc[over, "end"] = length[over]

    # 音声ごとの区間の並び (始まり, 終わり, 種類の順)
    grouped: dict = {}
    for key, first, last, label in sorted(zip(
        used["key"], used["start"], used["end"], used["label"]
    )):
        grouped.setdefault(key, []).append(
            {"start": float(first), "end": float(last), "label": label}
        )
    attached = frame.reset_index(drop=True).copy()
    attached[SEGMENTS_COLUMN] = [
        json.dumps(grouped.get(key, []), ensure_ascii=False) for key in paths
    ]
    record = {
        "rows": int(len(table)),
        "clipped": len(clipped), "clipped_examples": clipped[:EXAMPLES],
        "missing": len(missing),
        "missing_examples": [str(value) for value in missing[:EXAMPLES]],
    }

    return attached, record


def segments_findings(record: Optional[dict]) -> list[dict]:
    """
    区間の表の, 音声の終わりで切った区間と, 音声の見つからない行の気付きを
    返す関数

    Parameters
    ----------
    record: Optional[dict]
        読み込みが source の segments に残した表の記録 (無ければ None)

    Returns
    ----------
    findings: list[dict]
        segments_over_length と missing_segment_audio の気付き (無ければ空)
    """
    # 表を使っていなければ無い
    findings: list[dict] = []
    if not record:
        return findings
    if record.get("clipped"):
        examples = "、".join(record.get("clipped_examples") or [])
        findings.append({
            "severity": "info", "code": "segments_over_length",
            "message": (
                f"{TITLE} に、音声の長さを超えて続く区間が "
                f"{record['clipped']} 行あり、音声の終わりで切りました。"
                f"例: {examples}。区間の終わりの秒が合っているかを確認して"
                "ください。"
            ),
            "columns": [SEGMENTS_COLUMN],
        })
    if record.get("missing"):
        examples = "、".join(record.get("missing_examples") or [])
        findings.append({
            "severity": "warning", "code": "missing_segment_audio",
            "message": (
                f"{TITLE} に、音声の見つからない行が {record['missing']} 行"
                f"あります (例: {examples})。その区間は使っていません。"
                "列 file_name の値が、選んだフォルダからの音声の場所 "
                "(a/0001.wav など) と合っているかを確認してください。"
            ),
            "columns": [SEGMENTS_COLUMN],
        })

    return findings


def parse_segments(value: Any, target: str) -> list[tuple]:
    """
    区間の列の 1 件の値を, 区間の並びにする関数

    Parameters
    ----------
    value: Any
        区間の列の値 (区間の並びの JSON)
    target: str
        目的変数の列の名前 (エラーの文に使う)

    Returns
    ----------
    segments: list[tuple]
        (始まりの秒, 終わりの秒, 種類) の並び

    Raises
    ----------
    ValueError
        値が区間の並びとして読めない場合
    """
    # 読み込みが作った列でなければ, 列の選び方を案内して止める
    try:
        items = json.loads(value)
        segments = [
            (float(item["start"]), float(item["end"]), str(item["label"]))
            for item in items
        ]
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError(
            f"目的変数の列 {target} は、区間の並びの列ではありません。音声の"
            f"フォルダの直下に {SEGMENTS_TABLE} を置き、読み込みが作る列 "
            f"{SEGMENTS_COLUMN} を目的変数にしてください。"
        ) from error

    return segments


def segment_seconds(item_steps: list) -> float:
    """
    1 件ごとの前処理から, 音声をそろえる秒数を返す関数

    Parameters
    ----------
    item_steps: list
        1 件ごとの前処理の並び

    Returns
    ----------
    seconds: float
        最後に長さをそろえる手順 (fix_length か, seconds を書いた
        pretrained_feature_extractor) の秒数

    Raises
    ----------
    ValueError
        長さをそろえる手順が無い場合と, fix_length が真ん中を残す場合
    """
    # 区間は音声の先頭から数えるので, 先頭を残してそろえた音声にだけ
    # 合わせられる
    seconds = None
    for spec in item_steps:
        op = spec.get("op") if isinstance(spec, dict) else None
        if op == "fix_length":
            if spec.get("align", "start") != "start":
                raise ValueError(
                    "区間の正解は、先頭を残して長さをそろえた音声にだけ"
                    f"合わせられます。{quoted_step('fix_length')}の残す位置を "
                    "start にしてください。"
                )
            seconds = positive_number(op, "seconds", spec.get("seconds"))
        elif op == "pretrained_feature_extractor" and (
            spec.get("seconds") is not None
        ):
            seconds = positive_number(op, "seconds", spec["seconds"])
    if seconds is None:
        raise ValueError(
            "区間の正解を刻みに分けるには、音声の長さをそろえる秒数が要り"
            f"ます。1 件ごとの前処理に{quoted_step('fix_length')}を置くか、"
            f"{quoted_step('pretrained_feature_extractor')}に長さの秒数を書いて"
            "ください。"
        )

    return seconds


def segment_step(value: Any) -> float:
    """
    区間の正解の手順の刻みの秒を確かめる関数

    Parameters
    ----------
    value: Any
        刻みの秒 (手順の引数 step)

    Returns
    ----------
    step: float
        刻みの秒

    Raises
    ----------
    ValueError
        0 より大きい有限の数でない場合と, 下限 SEGMENT_MIN_STEP より
        細かい場合
    """
    # 細かすぎる刻みは, モデルが出せない細かさで正解の配列を大きくする
    # だけなので止める
    step = positive_number(SEGMENT_STEP, "step", value)
    if step < SEGMENT_MIN_STEP - TOLERANCE:
        raise ValueError(
            f"{quoted_step(SEGMENT_STEP)}の刻みの秒 (step) は "
            f"{SEGMENT_MIN_STEP} 秒以上にしてください (今は {value})。"
            "モデルが出す刻みは多くが "
            f"{DEFAULT_STEP} 秒で、それより細かい正解はモデルが出せず、"
            f"正解の配列が大きくなるだけです。既定の {DEFAULT_STEP} 秒か、"
            "使うモデルの出力の 1 刻みに近い秒にしてください。"
        )

    return step


def check_segment_step(kind: str, item_steps: list) -> None:
    """
    区間の正解の手順を, 中身を読まずに種類と 1 件ごとの前処理で確かめる
    関数

    Parameters
    ----------
    kind: str
        データの種類
    item_steps: list
        1 件ごとの前処理の並び

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        音声でない場合と, 音声の長さをそろえる秒数が決まらない場合
    """
    # 区間は音声の時間の区間
    if kind != "audio":
        raise ValueError(
            f"{quoted_step(SEGMENT_STEP)}は、音声のデータだけで使えます。"
        )
    segment_seconds(item_steps)


def frame_count(seconds: float, step: float) -> int:
    """
    そろえた秒数を刻みの秒で割った刻みの数を返す関数

    Parameters
    ----------
    seconds: float
        音声をそろえる秒数
    step: float
        刻みの秒

    Returns
    ----------
    count: int
        割り切れれば商, 割り切れなければ切り上げた数 (最後の刻みは
        そろえた長さの後ろにはみ出す). 1 以上
    """
    # 3 / 0.02 が 150.00000000000003 になるような丸めの誤差は割り切れた
    # とみなす
    ratio = seconds / step
    nearest = round(ratio)
    count = nearest if abs(ratio - nearest) < DIVISIBLE else math.ceil(ratio)
    count = max(int(count), 1)

    return count


def fit_segment_frames(values: list, params: dict) -> dict:
    """
    学習用の区間から, 刻みごとのクラスの並びにするのに要る値を求める関数

    Parameters
    ----------
    values: list
        学習用の件ごとの区間の並び (parse_segments の値)
    params: dict
        step (刻みの秒. 既定 0.02) と seconds (音声をそろえる秒数.
        segment_seconds の値)

    Returns
    ----------
    state: dict
        classes (学習用の区間の種類を名前の順に並べたもの), step (刻みの
        秒), seconds (そろえた秒数)

    Raises
    ----------
    ValueError
        刻みの秒が 0 より大きい数でないか下限より細かい場合と, 学習用に
        区間が 1 つも無い場合
    """
    # 種類は学習用に出たものだけ
    step = segment_step(params.get("step", DEFAULT_STEP))
    classes = sorted({label for segments in values for *_, label in segments})
    if not classes:
        raise ValueError(
            f"学習用の音声に、区間が 1 つもありません。{TITLE} の列 "
            "file_name が、選んだフォルダからの音声の場所と合っているかを"
            "確認してください。"
        )
    state = {
        "classes": classes, "step": step,
        "seconds": float(params["seconds"]),
    }

    return state


def unseen_labels(found: dict, classes: list) -> Optional[str]:
    """
    検証用とテスト用の区間に学習用に無い種類があれば, 直し方の文を返す
    関数

    Parameters
    ----------
    found: dict
        分割の名前から, 件ごとの区間の並びの並び
    classes: list
        学習用の区間の種類

    Returns
    ----------
    message: Optional[str]
        分割ごとの知らない種類と直し方の文 (無ければ None)
    """
    # 学習用に無い種類はモデルが出せないので, 黙って捨てずに止める
    names = {"valid": "検証用", "test": "テスト用"}
    known = set(classes)
    unseen = []
    for split, title in names.items():
        labels = sorted({
            label for segments in found.get(split, [])
            for *_, label in segments
        } - known)
        if labels:
            unseen.append(f"{title}: {'、'.join(labels[:EXAMPLES])}")
    if not unseen:
        return None
    message = (
        f"学習用の区間に無い種類が、ほかの分割にあります ({' / '.join(unseen)})"
        "。学習用に無い種類は学習できません。分割の乱数のシードか割合を"
        "変えて学習用にも入るようにするか、区間の表からその種類の行を"
        "除いてください。"
    )

    return message


def merged_spans(segments: list) -> dict:
    """
    区間の並びを種類ごとに分け, 重なるか接する区間を 1 つにつなぐ関数

    Parameters
    ----------
    segments: list
        (始まりの秒, 終わりの秒, 種類) の並び

    Returns
    ----------
    spans: dict
        種類から, 重ならない (始まり, 終わり) の並び (始まりの順)
    """
    # 同じ種類の重なりを 2 度数えないように, 先につなぐ
    spans: dict = {}
    for first, last, label in sorted(segments, key=lambda s: s[:2]):
        joined = spans.setdefault(label, [])
        if joined and first <= joined[-1][1]:
            joined[-1] = (joined[-1][0], max(joined[-1][1], last))
        else:
            joined.append((first, last))

    return spans


def segment_array(segments: list, state: dict) -> np.ndarray:
    """
    1 件の区間の並びを, 刻みごとのクラスの 0 と 1 の配列にする関数

    Parameters
    ----------
    segments: list
        (始まりの秒, 終わりの秒, 種類) の並び (種類は state の classes の
        どれか)
    state: dict
        当てはめた値 (classes, step, seconds)

    Returns
    ----------
    array: np.ndarray
        (刻みの数, クラスの数) の uint8. 刻みの時間 (刻みの番号 × step
        から step 秒) の半分以上が, そのクラスの区間に入れば 1. 区間は
        0 秒からそろえた秒数までに切る
    """
    # 刻みの境目は番号 × 刻みの秒 (足し合わせの誤差をためないため)
    step = float(state["step"])
    seconds = float(state["seconds"])
    index = {name: number for number, name in enumerate(state["classes"])}
    count = frame_count(seconds, step)
    edges = np.arange(count + 1, dtype=np.float64) * step
    array = np.zeros((count, len(index)), dtype=np.uint8)

    # 種類ごとに, 刻みのうち区間に入る秒を足し, 半分以上なら 1
    for label, spans in merged_spans(segments).items():
        covered = np.zeros(count, dtype=np.float64)
        for first, last in spans:
            first, last = max(first, 0.0), min(last, seconds)
            if last <= first:
                continue
            covered += np.clip(
                np.minimum(last, edges[1:]) - np.maximum(first, edges[:-1]),
                0.0, None
            )
        array[:, index[label]] = covered >= step / 2 - TOLERANCE

    return array


def encode_segments(value: Any, params: dict, state: dict) -> np.ndarray:
    """
    区間の列の 1 件の値を, 当てはめた値で刻みごとのクラスの配列にする関数

    Parameters
    ----------
    value: Any
        区間の列の値 (区間の並びの JSON)
    params: dict
        手順の引数 (使わない. 刻みの秒は state のもの)
    state: dict
        当てはめた値 (classes, step, seconds)

    Returns
    ----------
    array: np.ndarray
        (刻みの数, クラスの数) の uint8 の配列

    Raises
    ----------
    ValueError
        値が区間の並びとして読めない場合と, 学習用に無い種類の区間がある
        場合
    """
    # 当てはめたときに無かった種類は, 刻みのどのクラスにも置けない
    segments = parse_segments(value, SEGMENTS_COLUMN)
    unknown = sorted({label for *_, label in segments} - set(state["classes"]))
    if unknown:
        raise ValueError(
            f"区間の種類 {'、'.join(unknown[:EXAMPLES])} は、学習用の区間に"
            f"ありません (学習用の種類: {'、'.join(state['classes'])})。"
        )
    array = segment_array(segments, state)

    return array
