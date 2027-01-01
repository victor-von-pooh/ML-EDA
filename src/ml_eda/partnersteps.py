"""
件と種類の違う組の相手 (写真の件の音声など) をそろえる, 1 件ごとの前処理の下書き

件の側の手順は, 種類の違う相手にはかからない. 実際に録った音声は長さがほとんどそろわ
ないので, 相手だけにかける手順を, 書き出しの下書きに初めから入れる. 手順の順と数は,
ML-Quest の式で組み立てる課題の下書きと同じにする (同じデータを, どちらから始めても,
同じ長さと大きさにするため)
"""
from collections import Counter
import math
from typing import Optional

from ml_eda.names import quoted_step

# これより長い (サンプルの数) 音声は, 1 件でもメモリに入らないことがあるので, 始めの
# 所だけを使う. 使う長さは, 候補 (秒. 長い順) のうち, 1 件のサンプルの数が上限までの
# もの
WHOLE_SAMPLES, PART_SAMPLES = 10 * 44_100, 100_000
WAYS = (8, 4, 2, 1, 0.5, 0.25)

# 一番多い長さの音声が全体のこの数分の 1 に満たなければ, たまたま同じ長さになったとみ
# る. 100 件の録音では, ほとんどの場合, 2, 3 件の長さが同じになる. 決めた長さで区切っ
# たデータでは, もっと多くの件がそろう
COMMON_PART = 4

# 長い辺がこれより大きい画像は, この長さまで縮める. 縮めた後の辺をそろえる倍数と, 大き
# さのそろった画像を縮めてよい, 縮めた後の短い辺の下限 (細長い画像は縮めない)
LONG_SIDE, SIDE_STEP, SHORT_SIDE = 256, 8, 64

# 点群の点の数は, この割合の件で同じ点を重ねずに済む, 2 の累乗の数にそろえる. 点ど
# うしの近さの計算は点の数の 2 乗で増えるので, 上限を置く. 点の数のそろった点群は,
# LARGE_CLOUD より多いときだけ間引く
FULL_RATE, MOST_POINTS, LARGE_CLOUD = 0.9, 1024, 2048

# 色の数ごとの, 色の形式をそろえる手順
COLOR_STEPS = {3: "rgb", 1: "grayscale"}

# 縦横の比がこの割合より違う画像は, そろえると形がゆがむとみなす
BENT_RATE = 0.02

# 手順ごとの, 何をどうそろえるかの文
STEP_TEXTS = {
    "resample": "で {rate:,} Hz に",
    "mix_channels": "で {channels} チャンネルに",
    "fix_length": "で {seconds:g} 秒に",
    "rgb": "で 3 つの色に",
    "grayscale": "で白黒に",
    "resize": "で {width:,} x {height:,} に",
    "sample_points": "で {points:,} 点に",
}


def partner_fit(record: dict, heads: list[dict]) -> dict:
    """
    種類の違う相手をそろえる手順と, その手順で変わる件の数を調べる関数

    Parameters
    ----------
    record: dict
        paired_files の 1 つ (kind, shape, odd, steps と, 音声なら rate, rates)
    heads: list[dict]
        読めた相手の, 件ごとの形 (filepairs.file_head の返り値)

    Returns
    ----------
    fit: dict
        steps (手順. そろっていて, 長くも大きくもなければ空), large (長いので始めの
        所だけにするか, 大きいので縮めるか, 点が多いので間引くか) と, 音声なら cut (
        終わりを切る件の数), filled (無音を足す件の数) と, 相手の記録の shape と違う
        形に合わせるなら shape (合わせる形) と middle (真ん中の長さに合わせるか), 画
        像なら changed (大きさを変える件の数), bent (そのうち, 縦横の比が変わる件の
        数), 点群なら cut (間引く件の数), filled (同じ点を重ねる件の数), least と
        most (点の数の範囲), lost (位置が数でない点のある件の数)
    """
    makers = {"audio": sound_fit, "pointcloud": cloud_fit}
    fit = makers.get(record["kind"], picture_fit)(record, heads)

    return fit


def sound_fit(record: dict, heads: list[dict]) -> dict:
    """
    音声の相手の周波数, チャンネルの数, 長さをそろえる手順を決める関数

    Parameters
    ----------
    record: dict
        paired_files の 1 つ
    heads: list[dict]
        読めた相手の, 件ごとの形

    Returns
    ----------
    fit: dict
        steps, large, cut, filled, shape, middle (partner_fit を参照)
    """
    fit: dict = {"steps": [], "large": False, "cut": 0, "filled": 0}
    if not heads:
        return fit
    # 長さは, 周波数をそろえた後で比べる
    rate = record["rate"]
    lengths = [-(-head["shape"][1] * rate // head["rate"]) for head in heads]
    (channels, count), middle = sound_form(
        [head["shape"][0] for head in heads], lengths
    )
    if middle or [channels, count] != [*record["shape"]]:
        fit.update({"shape": [channels, count], "middle": middle})
    fit["large"] = count > WHOLE_SAMPLES
    if record["rates"]:
        fit["steps"].append({"op": "resample", "rate": rate})
    if record["rates"] or record["odd"]:
        fit["steps"].append({"op": "mix_channels", "channels": channels})
    elif not fit["large"]:
        return fit
    seconds = next(
        (way for way in WAYS if way * rate <= PART_SAMPLES), WAYS[-1]
    ) if fit["large"] else even_seconds(count, rate)
    fit["steps"].append({"op": "fix_length", "seconds": seconds})

    # 周波数をそろえた後の長さとの比べ
    length = samples_of(seconds, rate)
    fit["cut"] = sum(size > length for size in lengths)
    fit["filled"] = sum(size < length for size in lengths)

    return fit


def sound_form(
    channels: list[int], lengths: list[int]
) -> tuple[tuple[int, int], bool]:
    """
    長さのそろわない音声を, どの形にそろえるかを決める関数

    録音の長さはほとんどそろわないので, 先頭の件や, たまたま同じ長さになった 2, 3 件に
    合わせると, それが短いだけで全ての件の終わりを切る

    Parameters
    ----------
    channels: list[int]
        件ごとのチャンネルの数
    lengths: list[int]
        件ごとの, 周波数をそろえた後のサンプルの数

    Returns
    ----------
    form: tuple[tuple[int, int], bool]
        チャンネルの数とサンプルの数と, 真ん中の長さにしたか (一番多い長さが 1 件だけ
        か, 全体の 1 / COMMON_PART に満たないとき. 件の数が偶数なら, 真ん中の 2 つの長
        い方で, チャンネルは一番多い数)
    """
    total, (length, most) = len(lengths), Counter(lengths).most_common(1)[0]
    middle = total > 1 and (most == 1 or most * COMMON_PART < total)
    if middle:
        length = sorted(lengths)[total // 2]
    shape, count = Counter(zip(channels, lengths)).most_common(1)[0]
    if middle or count == 1:
        shape = Counter(channels).most_common(1)[0][0], length
    form = shape, middle

    return form


def samples_of(seconds: float, rate: int) -> int:
    """
    長さを決まった秒にそろえた後の, サンプルの数を返す関数

    Parameters
    ----------
    seconds: float
        秒
    rate: int
        サンプリング周波数

    Returns
    ----------
    count: int
        サンプルの数 (audioprep.fix_length と同じ四捨五入)
    """
    count = max(math.floor(seconds * rate + 0.5), 1)

    return count


def even_seconds(count: int, rate: int) -> float:
    """
    サンプルの数を, 同じ数に戻せる短い小数の秒数にする関数

    Parameters
    ----------
    count: int
        1 件のサンプルの数
    rate: int
        サンプリング周波数

    Returns
    ----------
    seconds: float
        秒数
    """
    exact = count / rate
    shorts = [round(exact, digits) for digits in range(1, 9)]
    seconds = next(
        (short for short in shorts if samples_of(short, rate) == count), exact
    )

    return seconds


def picture_fit(record: dict, heads: list[dict]) -> dict:
    """
    画像の相手の大きさと色の形式を, そろえる手順を決める関数

    Parameters
    ----------
    record: dict
        paired_files の 1 つ
    heads: list[dict]
        読めた相手の, 件ごとの形

    Returns
    ----------
    fit: dict
        steps, large, changed, bent (partner_fit を参照)
    """
    fit: dict = {"steps": [], "large": False, "changed": 0, "bent": 0}
    if not heads:
        return fit
    channels, *common = record["shape"]
    small = [
        max(round(side * LONG_SIDE / max(common) / SIDE_STEP), 1) * SIDE_STEP
        for side in common
    ]
    fit["large"] = max(common) > LONG_SIDE and (
        bool(record["odd"]) or min(small) >= SHORT_SIDE
    )
    if not record["odd"] and not fit["large"]:
        return fit
    height, width = small if fit["large"] else common

    # 色は, 形がそろわないときだけそろえる. 読み込みが付けた手順 (色をそろえる手順か, 元
    # の数で使う手順) があれば変えない
    if record["odd"] and channels in COLOR_STEPS and not record["steps"]:
        fit["steps"].append({"op": COLOR_STEPS[channels]})
    fit["steps"].append({"op": "resize", "width": width, "height": height})
    sizes = [head["shape"][1:] for head in heads]
    fit["changed"] = sum([*size] != [height, width] for size in sizes)
    fit["bent"] = sum(
        abs(tall * common[1] / (wide * common[0]) - 1) > BENT_RATE
        for tall, wide in sizes
    )

    return fit


def cloud_fit(record: dict, heads: list[dict]) -> dict:
    """
    点群の相手の点の数をそろえる手順を決める関数

    Parameters
    ----------
    record: dict
        paired_files の 1 つ
    heads: list[dict]
        読めた相手の, 件ごとの形

    Returns
    ----------
    fit: dict
        steps, large, cut, filled, least, most, lost (partner_fit を参照)
    """
    # 位置が数でない点は, 点の数をそろえる手順が除く
    sizes = sorted(head["shape"][0] - head["lost"] for head in heads)
    lost = sum(head["lost"] > 0 for head in heads)
    fit: dict = {"steps": [], "large": False, "cut": 0, "filled": 0,
                 "least": sizes[0] if sizes else 0,
                 "most": sizes[-1] if sizes else 0, "lost": lost}
    if not sizes:
        return fit
    full = sizes[int(len(sizes) * (1 - FULL_RATE))]
    fit["large"] = full > LARGE_CLOUD
    if not record["odd"] and not lost and not fit["large"]:
        return fit
    count = min(2 ** int(math.log2(full)), MOST_POINTS)
    fit["steps"].append({"op": "sample_points", "points": count})
    fit["cut"] = sum(size > count for size in sizes)
    fit["filled"] = sum(size < count for size in sizes)

    return fit


def fit_text(item: dict) -> str:
    """
    相手をそろえる手順を下書きに入れたことと, 変わる件の数を伝える文を作る関数

    Parameters
    ----------
    item: dict
        paired_files の 1 つ (fit の手順があるもの)

    Returns
    ----------
    text: str
        手順, 変わる件の数, 理由
    """
    # ML-Quest は, この文の「入力データ … の 1 件ごとの前処理に」から後ろを, 自分の下書きの文
    # に替える. 書き出しを変えるときは, ML-Quest も一緒に変える
    fit, makers = item["fit"], {"audio": sound_text, "pointcloud": cloud_text}
    steps = [step for step in [*item["steps"], *fit["steps"]]
             if step["op"] in STEP_TEXTS]
    text = (
        f"入力データ {item['name']} の 1 件ごとの前処理に、{steps_text(steps)}そろえる"
        f"手順を下書きに入れてあります。{reason_text(item)}"
    ) + makers.get(item["kind"], picture_text)(item)

    return text


def steps_text(steps: list[dict]) -> str:
    """
    手順ごとに, 何をどうそろえるかを並べた文を作る関数

    Parameters
    ----------
    steps: list[dict]
        手順 (STEP_TEXTS にあるもの)

    Returns
    ----------
    text: str
        手順の名前と, そろえた後の値を「、」で並べた文
    """
    text = "、".join(
        quoted_step(step["op"]) + STEP_TEXTS[step["op"]].format(**step)
        for step in steps
    )

    return text


def reason_text(item: dict) -> str:
    """
    どの件の形に合わせたかの文を作る関数

    Parameters
    ----------
    item: dict
        paired_files の 1 つ

    Returns
    ----------
    text: str
        文 (形がそろっているか, 長いか大きいので小さくするなら空. 点群の点の数は, 1
        つの件に合わせるものではないので空)
    """
    fit = item["fit"]
    if fit["large"] or item["kind"] == "pointcloud":
        text = ""
    elif fit.get("middle"):
        text = "長さがほとんどそろっていないので、真ん中の長さに合わせてあります。"
    elif not item["odd"]:
        text = ""
    elif is_scattered(item) and item["kind"] != "audio":
        text = "同じ形の件が無いので、先頭の件に合わせてあります。"
    else:
        text = "一番多い形に合わせてあります。"

    return text


def is_scattered(item: dict) -> bool:
    """
    相手の形が, 1 件ごとに全て違うかを返す関数

    Parameters
    ----------
    item: dict
        paired_files の 1 つ

    Returns
    ----------
    scattered: bool
        2 件以上あり, 同じ形の件が 1 組も無ければ True
    """
    scattered = item["odd"] > 0 and item["count"] - item["odd"] == 1

    return scattered


def sound_text(item: dict) -> str:
    """
    音声の相手で, 切る件と無音を足す件の数を伝える文を作る関数

    Parameters
    ----------
    item: dict
        paired_files の 1 つ

    Returns
    ----------
    text: str
        文 (どの件の長さも変わらなければ空)
    """
    fit = item["fit"]
    seconds = fit.get("shape", item["shape"])[1] / item["rate"]
    parts = [text.format(count=count) for text, count in (
        ("長い {count:,} 件は終わりを切り", fit["cut"]),
        ("短い {count:,} 件は足りない所を無音にし", fit["filled"]),
    ) if count]
    text = f"{'、'.join(parts)}ます。" if parts else ""
    if fit["large"]:
        length = f"{seconds:,.0f} 秒" if seconds < 120 else (
            f"{seconds / 60:,.0f} 分"
        )
        text += (
            f"元の音声は {length}と長く、そのままでは 1 件でもメモリが足りなくなる"
            "ことがあるので、始めの所だけを使います。長い音が要る課題なら、秒数を大"
            "きくしてください。"
        )

    return text


def picture_text(item: dict) -> str:
    """
    画像の相手で, 大きさを変える件の数を伝える文を作る関数

    Parameters
    ----------
    item: dict
        paired_files の 1 つ

    Returns
    ----------
    text: str
        文 (どの件の大きさも変わらなければ空)
    """
    fit = item["fit"]
    height, width = item["shape"][1:]
    text = f"大きさの違う {fit['changed']:,} 件を伸び縮みさせます。" if (
        fit["changed"] and not fit["large"]
    ) else ""
    if fit["bent"]:
        text += f"縦横の比が違う {fit['bent']:,} 件は、形がゆがみます。"
    if fit["large"]:
        text += (
            f"元の画像は {width:,} x {height:,} と大きいので、縮めてあります。細か"
            "い所を見る課題なら、大きさを書き直してください。"
        )

    return text


def cloud_text(item: dict) -> str:
    """
    点群の相手で, 間引く件と点を重ねる件の数を伝える文を作る関数

    Parameters
    ----------
    item: dict
        paired_files の 1 つ

    Returns
    ----------
    text: str
        文
    """
    fit = item["fit"]
    parts = [text.format(count=count) for text, count in (
        ("点の多い {count:,} 件は選んだ点だけを使い", fit["cut"]),
        ("点の少ない {count:,} 件は同じ点を重ねて使い", fit["filled"]),
    ) if count]
    text = f"{'、'.join(parts)}ます。" if parts else ""
    text += "細かい形まで比べる課題なら、点の数を大きくしてください。"

    return text


def uneven_text(item: dict) -> str:
    """
    点群の相手の点の数がそろっていないことを伝える文を作る関数

    Parameters
    ----------
    item: dict
        paired_files の 1 つ

    Returns
    ----------
    text: str
        点の数の範囲と, そろえる手順
    """
    fit = item["fit"]
    text = (f"点群 {item['name']} は、点の数が件ごとに違います ({fit['least']:,}"
            f" 点から {fit['most']:,} 点)。{fit_text(item)}")

    return text


def large_message(item: dict) -> Optional[str]:
    """
    形のそろった長い音声, 大きい画像, 点の多い点群を, 小さくする下書きを伝える文を作
    る関数. 位置が数でない点を除く下書きも伝える

    Parameters
    ----------
    item: dict
        paired_files の 1 つ

    Returns
    ----------
    message: Optional[str]
        文 (形か周波数がそろっていなければ, ほかの気付きが伝えるので None. 小さくも
        せず, 除く点も無ければ None)
    """
    fit = item.get("fit") or {}
    if item["odd"] or item.get("rates") or not (
        fit.get("large") or fit.get("lost")
    ):
        return None
    noun = {
        "audio": "は長い音声です", "image": "は大きい画像です",
        "pointcloud": f"は、1 件に {fit.get('most', 0):,} 点の点群です"
    }[item["kind"]] if fit["large"] else (
        f"のうち {fit['lost']:,} 件には、位置が数でない点があります"
    )
    message = f"組にした {item['name']} {noun}。{fit_text(item)}"

    return message
