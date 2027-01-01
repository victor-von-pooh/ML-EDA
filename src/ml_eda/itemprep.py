import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from ml_eda.arrayprep import (
    fit_standardize_array, standardize_array, to_single
)
from ml_eda.audioprep import (
    ALIGNS, RESAMPLE_METHODS, apply_extractor, audio_array, fit_extractor,
    fix_length, mix_channels, positive_number, resample, whole_number
)
from ml_eda.coarsen import COARSE_STEP, check_coarse_params, coarsen_array
from ml_eda.imageprep import apply_image_processor, fit_image_processor
from ml_eda.names import (
    PARAM_NAMES, param_name, quoted_step, unset_params
)

# 当てはめに使う学習用の件数の上限 (画像の平均など)
FIT_SAMPLE = 500


class Picture(np.ndarray):
    # 1 色の 16 ビットか浮動小数の画像. 画素は, ほかの画像と同じ 0 から 255 に縮
    # めた uint8 で, 元の数を numbers に持つ. 計算や切り出しをした配列は, 元の数
    # を持たない普通の画像になる
    numbers: Optional[np.ndarray]

    def __array_finalize__(self, source: Any) -> None:
        """
        新しい配列に, 元の数を引き継がないようにする関数

        Parameters
        ----------
        source: Any
            元の配列

        Returns
        ----------
        None
        """
        self.numbers = None


def picture_of(pixels: np.ndarray, numbers: np.ndarray) -> Picture:
    """
    縮めた画素と元の数から, 画像の配列を作る関数

    Parameters
    ----------
    pixels: np.ndarray
        (高さ, 幅) の uint8 の画素
    numbers: np.ndarray
        (高さ, 幅) の元の数

    Returns
    ----------
    picture: Picture
        画素の配列 (元の数を numbers に持つ)
    """
    picture = pixels.view(Picture)
    picture.numbers = numbers

    return picture


@dataclass
class ItemStep:
    # 手順の名前 (レシピの item_steps の op)
    name: str
    # 使える種類
    kind: str
    # 当てはめ (学習用の中身から値を学ぶ. 学ばない手順は None)
    fit: Optional[Callable[[list, dict], dict]]
    # 1 件の中身を変える
    apply: Callable[[Any, dict, dict], Any]
    # 引数の説明
    params: dict = field(default_factory=dict)
    # 説明
    description: str = ""
    # 当てはめに全ての学習用の件を使うか (語を数えるだけの軽いもの)
    fit_all: bool = False
    # 当てはめに読む件の数の上限 (None なら見本の全て. 中身から学ばず,
    # 形だけを見る手順の読み込みを減らすため)
    fit_count: Optional[int] = None
    # 省けない引数
    required: tuple = ()


# 中身の手順の登録簿
ITEM_STEPS: dict[str, ItemStep] = {}

# バージョン 2 の書き出しの項目の種類ごとに, かけられる中身の手順 (かけた後もその
# 項目のファイルの形に収まるもの)
ENTRY_STEPS = {
    "image": ("resize", "grayscale", "rgb"),
    "capture": ("resize", "grayscale", "rgb"),
    "mask": ("resize_mask",),
    "point_cloud": ("sample_points",),
}

# 学習済みのモデルを読む手順 (transformers が要る)
PRETRAINED_STEPS = (
    "pretrained_tokenizer", "pretrained_feature_extractor",
    "pretrained_image_processor"
)

# 元の数で使う画像の縮め方 (最も近い 1 画素を選ぶ, 測れた画素だけを平均する) と, 測
# れなかった所の扱い (0 にする, 周りの測れた値で埋める). 先頭が既定
SHRINK_METHODS = ("nearest", "mean")
LOST_FILLS = ("zero", "near")

# 決まった値から選ぶ引数 (手順の名前から, 引数の名前と値の並び)
NUMBER_CHOICES = {
    "resize": ("method", SHRINK_METHODS),
    "raw_values": ("fill", LOST_FILLS),
}

# 整数にそろえる引数 (seed は 0 以上, 他は 1 以上)
COUNT_PARAMS = ("width", "height", "points", "seed")


def register_item_step(step: ItemStep) -> None:
    """
    中身の手順を登録簿に加える関数

    Parameters
    ----------
    step: ItemStep
        加える手順

    Returns
    ----------
    None
    """
    # 名前で登録
    ITEM_STEPS[step.name] = step


def describe_item_steps() -> list[dict]:
    """
    中身の手順の一覧を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    steps: list[dict]
        名前, 種類, 引数の説明, 説明, 当てはめるか の辞書の並び
    """
    # JSON にできる形に変換
    steps = [
        {
            "op": step.name, "kind": step.kind, "params": dict(step.params),
            "description": step.description, "fits": step.fit is not None,
        }
        for step in ITEM_STEPS.values()
    ]

    return steps


def resize(image: np.ndarray, params: dict, state: dict) -> np.ndarray:
    """
    画像の大きさを変える関数

    Parameters
    ----------
    image: np.ndarray
        (高さ, 幅) か (高さ, 幅, チャンネル) の配列
    params: dict
        width, height, method (元の数の縮め方. SHRINK_METHODS のどれか)
    state: dict
        使わない

    Returns
    ----------
    resized: np.ndarray
        大きさを変えた配列
    """
    # Pillow で縮小と拡大 (uint8 にそろえてから). 元の数は, 測れなかった所の 0 や
    # 物の境目の値を混ぜないように, 最も近い画素を選ぶ. 平均を選んだときも, 0 は
    # 混ぜない
    from PIL import Image

    width, height = int(params["width"]), int(params["height"])
    numbers = getattr(image, "numbers", None)
    if numbers is None and image.dtype == np.float32 and image.ndim == 2:
        shrink = measured_mean if params.get("method") == "mean" else nearest
        resized = shrink(image, width, height)
        return resized
    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    resized = np.asarray(
        Image.fromarray(array).resize((width, height), Image.BILINEAR)
    )
    if numbers is not None:
        resized = picture_of(resized.copy(), nearest(numbers, width, height))

    return resized


def raw_values(image: np.ndarray, params: dict, state: dict) -> np.ndarray:
    """
    1 色の 16 ビットか浮動小数の画像を, 0 から 1 に縮めずに, 元の数にする関数

    深度の画像のように, 画素の数が明るさでなく測った値のときに使う

    Parameters
    ----------
    image: np.ndarray
        read_image で読んだ画像
    params: dict
        scale (元の数に掛ける数. 省けば 1), missing (測れなかった所の印に使って
        いる元の数. 省けば, 印は無いとみなす), fill (測れなかった所の扱い.
        LOST_FILLS のどれか)
    state: dict
        使わない

    Returns
    ----------
    numbers: np.ndarray
        (高さ, 幅) の float32. 数でない値, 無限大, 印の数は, 測れなかった所なの
        で 0. 埋めるなら, その 0 と元からの 0 を, 周りの測れた値にする

    Raises
    ----------
    ValueError
        元の数の無い画像の場合
    """
    numbers = getattr(image, "numbers", None)
    if numbers is None:
        raise ValueError(
            f"{quoted_step('raw_values')}を使えるのは、1 色の 16 ビットか浮動小数"
            "の画像だけです。深度などの数を入れた画像を選び直すか、この手順を外し"
            "てください。"
        )
    lost, missing = ~np.isfinite(numbers), params.get("missing")
    if missing is not None:
        lost |= numbers == np.float32(missing)
    scaled = np.where(lost, 0.0, numbers) * float(params.get("scale") or 1.0)
    numbers = scaled.astype(np.float32)
    if params.get("fill") == "near":
        numbers = fill_lost(numbers)

    return numbers


def check_number_choices(steps: list) -> None:
    """
    元の数の縮め方と, 測れなかった所の扱いを, 中身を読まずに確かめる関数

    Parameters
    ----------
    steps: list
        item_steps

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        決まった値でない場合と, 平均で縮める手順の前に, 元の数にする手順が無い
        場合 (測れなかった所の印が混ざるか, 縮め方が効かないため)
    """
    ops = [spec.get("op") if isinstance(spec, dict) else spec
           for spec in steps]
    for index, op in enumerate(ops):
        if op not in NUMBER_CHOICES or not isinstance(steps[index], dict):
            continue
        name, usable = NUMBER_CHOICES[op]
        value = steps[index].get(name)
        if value is None:
            continue
        if value not in usable:
            raise ValueError(
                f"{quoted_step(op)}の「{param_name(name, op)}」は、"
                f"{' か '.join(usable)} にしてください: {value}"
            )
        if value == "mean" and "raw_values" not in ops[:index]:
            raise ValueError(
                f"{quoted_step(op)}の「{param_name(name, op)}」を {value} に"
                f"するときは、前に{quoted_step('raw_values')}を置いてください。"
            )


def is_finite(value: Any) -> bool:
    """
    有限の数かを返す関数

    Parameters
    ----------
    value: Any
        調べる値

    Returns
    ----------
    finite: bool
        有限の数なら True (真偽の値は数とみなさない)
    """
    finite = isinstance(value, (int, float)) and (
        not isinstance(value, bool)
        and float("-inf") < value < float("inf")
    )

    return finite


def is_positive(value: Any) -> bool:
    """
    0 より大きい有限の数かを返す関数

    Parameters
    ----------
    value: Any
        調べる値

    Returns
    ----------
    positive: bool
        数で, 0 より大きければ True
    """
    positive = is_finite(value) and value > 0

    return positive


def fill_lost(numbers: np.ndarray) -> np.ndarray:
    """
    測れなかった所の 0 を, 周りの測れた値の平均で埋める関数

    縦横を半分ずつにまとめながら, 測れた画素が入るまで広げた範囲の平均を使う. 測れ
    た画素の値は変えない

    Parameters
    ----------
    numbers: np.ndarray
        (高さ, 幅) の数 (測れなかった所は 0)

    Returns
    ----------
    filled: np.ndarray
        (高さ, 幅) の float32 (測れた画素が 1 つも無ければ, 全て 0)
    """
    # 細かい側から順に, 測れた画素の合計と数
    total = np.asarray(numbers, dtype=np.float64)
    count = (total != 0).astype(np.float64)
    finer = []
    while not count.all() and count.size > 1:
        finer.append((total, count))
        total, count = halved(total), halved(count)

    # 粗い側の平均で, 1 つ細かい側の空いた升を埋める
    filled = total / np.maximum(count, 1)
    for total, count in reversed(finer):
        height, width = total.shape
        wide = filled.repeat(2, axis=0).repeat(2, axis=1)[:height, :width]
        filled = np.where(count > 0, total / np.maximum(count, 1), wide)
    filled = filled.astype(np.float32)

    return filled


def halved(array: np.ndarray) -> np.ndarray:
    """
    縦横を 2 つずつまとめた合計を返す関数

    Parameters
    ----------
    array: np.ndarray
        (高さ, 幅) の配列

    Returns
    ----------
    halves: np.ndarray
        縦横が半分の配列 (余る端の行と列は, 1 つだけの合計)
    """
    height, width = [(size + 1) // 2 for size in array.shape]
    even = np.pad(array, (
        (0, 2 * height - array.shape[0]), (0, 2 * width - array.shape[1])
    ))
    halves = even.reshape(height, 2, width, 2).sum(axis=(1, 3))

    return halves


def measured_mean(array: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    元の数の画像の大きさを, 測れた画素だけを平均して変える関数

    Parameters
    ----------
    array: np.ndarray
        (高さ, 幅) の float32 (測れなかった所は 0)
    width: int
        変えた後の幅
    height: int
        変えた後の高さ

    Returns
    ----------
    resized: np.ndarray
        (height, width) の float32 (測れた画素が 1 つも入らない所は 0)
    """
    # 同じ範囲の, 測れた値の平均と, 測れた画素の割合. 大きくする向きでは, 最も近い
    # 1 画素になる
    from PIL import Image

    size, array = (width, height), np.asarray(array, dtype=np.float32)
    values, shares = [
        np.asarray(Image.fromarray(part).resize(size, Image.BOX))
        for part in (array, (array != 0).astype(np.float32))
    ]
    known = shares > 0
    resized = np.divide(values, shares, out=np.zeros_like(values), where=known)

    return resized


def nearest(array: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    配列の大きさを, 最も近い画素を選んで変える関数 (値を混ぜない)

    Parameters
    ----------
    array: np.ndarray
        (高さ, 幅) か (高さ, 幅, チャンネル) の配列
    width: int
        変えた後の幅
    height: int
        変えた後の高さ

    Returns
    ----------
    resized: np.ndarray
        (height, width, ...) の配列 (型と値は元のまま)
    """
    # 変えた後の画素の中心に最も近い元の画素 (Pillow の縮小と同じ中心)
    array = np.asarray(array)
    rows = np.minimum(
        ((np.arange(height) + 0.5) * array.shape[0] / height).astype(int),
        array.shape[0] - 1
    )
    columns = np.minimum(
        ((np.arange(width) + 0.5) * array.shape[1] / width).astype(int),
        array.shape[1] - 1
    )
    resized = array[rows][:, columns].copy()

    return resized


def resize_mask(mask: np.ndarray, params: dict, state: dict) -> np.ndarray:
    """
    領域の大きさを, 最も近い画素で変える関数 (領域の値を混ぜない)

    Parameters
    ----------
    mask: np.ndarray
        (高さ, 幅) の整数の配列
    params: dict
        width, height
    state: dict
        使わない

    Returns
    ----------
    resized: np.ndarray
        大きさを変えた配列 (型と値は元のまま)
    """
    # 画像の resize と同じ大きさに, 値を混ぜずに
    resized = nearest(mask, int(params["width"]), int(params["height"]))

    return resized


def grayscale(image: np.ndarray, params: dict, state: dict) -> np.ndarray:
    """
    画像を灰色 (1 チャンネル) にする関数

    Parameters
    ----------
    image: np.ndarray
        配列
    params: dict
        使わない
    state: dict
        使わない

    Returns
    ----------
    gray: np.ndarray
        (高さ, 幅) の配列
    """
    # 元の数を持つ画像は, もう 1 色
    if getattr(image, "numbers", None) is not None:
        return image

    # 色の重みで混ぜる (透明度は除く). 他の手順と同じく 0 から 255 の uint8
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 3:
        rgb = array[:, :, :3]
        weights = np.array([0.299, 0.587, 0.114][:rgb.shape[2]])
        array = (rgb * weights).sum(axis=2) / weights.sum()
    gray = np.clip(np.round(array), 0, 255).astype(np.uint8)

    return gray


def rgb(image: np.ndarray, params: dict, state: dict) -> np.ndarray:
    """
    画像を 3 チャンネル (RGB) にする関数 (灰色とカラーが混ざる場合)

    Parameters
    ----------
    image: np.ndarray
        配列
    params: dict
        使わない
    state: dict
        使わない

    Returns
    ----------
    color: np.ndarray
        (高さ, 幅, 3) の uint8 の配列
    """
    # 灰色は 3 つ重ね, 透明度は落とす
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=2)
    color = array[:, :, :3].astype(np.uint8)

    return color


def as_channels(image: np.ndarray) -> np.ndarray:
    """
    画像を (チャンネル, 高さ, 幅) の float32 にする関数

    Parameters
    ----------
    image: np.ndarray
        (高さ, 幅) か (高さ, 幅, チャンネル) の配列

    Returns
    ----------
    array: np.ndarray
        (チャンネル, 高さ, 幅) の配列
    """
    # PyTorch の画像の並びにそろえる
    array = np.asarray(image, dtype=np.float32)
    array = array[None] if array.ndim == 2 else array.transpose(2, 0, 1)

    return array


def fit_normalize_image(items: list, params: dict) -> dict:
    """
    画素の平均と標準偏差をチャンネルごとに求める関数

    Parameters
    ----------
    items: list
        学習用の画像 (前の手順をかけたもの)
    params: dict
        使わない

    Returns
    ----------
    state: dict
        チャンネルごとの mean と std (0 から 1 の値で)
    """
    # チャンネルごとの和と二乗和を 1 件ずつ足す (全てを並べない)
    total = squares = None
    count = 0
    for item in items:
        array = as_channels(item).astype(np.float64) / 255.0
        flat = array.reshape(array.shape[0], -1)
        if total is None:
            total = np.zeros(flat.shape[0])
            squares = np.zeros(flat.shape[0])
        if flat.shape[0] != len(total):
            raise ValueError(
                f"チャンネル数がそろいません。先に{quoted_step('grayscale')}か"
                f"{quoted_step('rgb')}でそろえてください。"
            )
        total += flat.sum(axis=1)
        squares += (flat ** 2).sum(axis=1)
        count += flat.shape[1]
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 0))
    state = {
        "mean": mean.round(6).tolist(),
        "std": np.where(std > 0, std, 1.0).round(6).tolist(),
    }

    return state


def normalize_image(
    image: np.ndarray, params: dict, state: dict
) -> np.ndarray:
    """
    画像を (チャンネル, 高さ, 幅) にし, 平均と標準偏差で正規化する関数

    Parameters
    ----------
    image: np.ndarray
        画像
    params: dict
        使わない
    state: dict
        チャンネルごとの mean と std

    Returns
    ----------
    normalized: np.ndarray
        (チャンネル, 高さ, 幅) の float32 の配列
    """
    # 0 から 1 にしてから平均を引き, 標準偏差で割る (チャンネル数を確認)
    array = as_channels(image) / 255.0
    if array.shape[0] != len(state["mean"]):
        raise ValueError(
            f"チャンネル数 {array.shape[0]} が当てはめたとき "
            f"({len(state['mean'])}) と違います。{quoted_step('grayscale')}か"
            f"{quoted_step('rgb')}でそろえてください。"
        )
    mean = np.array(state["mean"], dtype=np.float32)[:, None, None]
    std = np.array(state["std"], dtype=np.float32)[:, None, None]
    normalized = ((array - mean) / std).astype(np.float32)

    return normalized


def normalize_item_text(text: Any, params: dict, state: dict) -> str:
    """
    文の表記のゆれ (全角と半角, 前後の空白, 大文字と小文字) をそろえる関数

    Parameters
    ----------
    text: Any
        文
    params: dict
        lowercase (小文字にするか)
    state: dict
        使わない

    Returns
    ----------
    normalized: str
        そろえた文
    """
    from ml_eda.recipe import normal_text

    normalized = normal_text(
        str(text), bool(params.get("lowercase", False))
    )

    return normalized


def tokenize(text: str, params: dict) -> list[str]:
    """
    文を語に分ける関数

    Parameters
    ----------
    text: str
        文
    params: dict
        lowercase (小文字にするか, 既定 true), unit (word か char)

    Returns
    ----------
    tokens: list[str]
        語 (unit が char なら文字) の並び
    """
    # 語は文字と数字の並び (漢字, かなは 1 文字ずつ), 記号も 1 つずつ.
    # 文字は空白以外の 1 文字ずつ
    value = str(text)
    if params.get("lowercase", True):
        value = value.lower()
    if params.get("unit", "word") == "char":
        return [c for c in value if not c.isspace()]
    tokens = re.findall(
        r"[\u3040-\u30ff\u3400-\u9fff]|[^\W_\u3040-\u30ff\u3400-\u9fff]+"
        r"|[^\w\s]", value
    )

    return tokens


def fit_vocabulary(items: list, params: dict) -> dict:
    """
    学習用の文から語彙を作る関数

    Parameters
    ----------
    items: list
        学習用の文
    params: dict
        max_tokens (語彙の上限, 既定 20000. 部分語は語彙の大きさで既定
        8000), min_count (最小の出現数, 既定 1. 部分語では使わない),
        lowercase, unit (word, char, subword)

    Returns
    ----------
    state: dict
        語彙 (0 は埋め草, 1 は語彙に無い語. 部分語は区切りの JSON の
        tokenizer も)
    """
    # 部分語は学習用の文での BPE の区切りの作成
    if params.get("unit", "word") == "subword":
        from ml_eda.textunits import fit_subword, subword_vocabulary

        lower = params.get("lowercase", True)
        serialized = fit_subword(
            [str(item).lower() if lower else str(item) for item in items],
            int(params.get("max_tokens", 8000))
        )
        # 語彙の並びは区切りの JSON と重なるが, 番号を語に戻す使い手の
        # ため (前と後の表示, 語彙の大きさ) の保存
        return {
            "vocabulary": subword_vocabulary(serialized),
            "tokenizer": serialized,
        }

    # 頻度の上位を語彙にする
    counts: Counter = Counter()
    for item in items:
        counts.update(tokenize(item, params))
    limit = int(params.get("max_tokens", 20000))
    minimum = int(params.get("min_count", 1))
    words = [w for w, c in counts.most_common(limit) if c >= minimum]
    state = {"vocabulary": ["<pad>", "<unk>"] + words}

    return state


# 語彙から番号への辞書 (語彙ごとに 1 度だけ作る). 値は (語彙, 辞書) の組
INDEX_CACHE: dict[int, tuple[list, dict[str, int]]] = {}


def vocabulary_index(vocabulary: list) -> dict[str, int]:
    """
    語彙の語から番号への辞書を返す関数 (同じ語彙なら作り直さない)

    Parameters
    ----------
    vocabulary: list
        語彙

    Returns
    ----------
    index: dict[str, int]
        語から番号
    """
    # 語彙の並びの id でキャッシュする (多くなったら捨てる). 消えた語彙の
    # id は別の語彙に使い回されるので, 同じ並びのものかも見る (並びを
    # 持っておくので, 持っている間は使い回されない)
    key = id(vocabulary)
    cached = INDEX_CACHE.get(key)
    if (cached is not None and cached[0] is vocabulary
            and len(cached[1]) == len(vocabulary)):
        return cached[1]
    if len(INDEX_CACHE) > 8:
        INDEX_CACHE.clear()
    index = {word: k for k, word in enumerate(vocabulary)}
    INDEX_CACHE[key] = (vocabulary, index)

    return index


def encode_text(text: str, params: dict, state: dict) -> np.ndarray:
    """
    文を語の番号の並び (決まった長さ) にする関数

    Parameters
    ----------
    text: str
        文
    params: dict
        length (並びの長さ, 既定 128), lowercase, unit
    state: dict
        語彙

    Returns
    ----------
    ids: np.ndarray
        (length,) の int64 の配列 (短い場合は 0 で埋め, 長い場合は切る)
    """
    # 長さで切り, 短い場合は 0 で埋めた並び
    length = int(params.get("length", 128))
    tokens = encode_tokens(text, params, state)[:length]
    ids = np.zeros(length, dtype=np.int64)
    ids[:len(tokens)] = tokens

    return ids


def encode_tokens(text: str, params: dict, state: dict) -> list[int]:
    """
    文を語の番号の並び (長さをそろえない) にする関数

    Parameters
    ----------
    text: str
        文
    params: dict
        lowercase, unit
    state: dict
        語彙 (部分語は区切りの JSON の tokenizer も)

    Returns
    ----------
    ids: list[int]
        語の番号 (語彙に無い語は 1)
    """
    # 部分語は保存した区切りでの分割
    if params.get("unit", "word") == "subword":
        from ml_eda.textunits import subword_tokenizer

        if "tokenizer" not in state:
            raise ValueError(
                f"サブワードの区切りがありません。{quoted_step('vocabulary')}を"
                "当てはめ直してください。"
            )
        value = str(text)
        if params.get("lowercase", True):
            value = value.lower()
        ids = list(subword_tokenizer(state["tokenizer"]).encode(value).ids)
        return ids
    index = vocabulary_index(state["vocabulary"])
    ids = [index.get(token, 1) for token in tokenize(text, params)]

    return ids


def fit_pretrained(items: list, params: dict) -> dict:
    """
    学習済みのモデルの tokenizer を読み込み, 使ったモデルと revision を返す関数

    Parameters
    ----------
    items: list
        学習用の文 (使わない. 語彙は学習済みのモデルのもの)
    params: dict
        model (モデルの名前), revision (省けば既定), length (トークン列の
        長さ, 既定 128)

    Returns
    ----------
    state: dict
        model (モデルの名前) と revision (分かればコミットのハッシュに
        固定したもの. 保存したディレクトリでは書かれた値)

    Raises
    ----------
    ValueError
        transformers が無い, tokenizer を読めない, パディングトークンが無い,
        トークン列の長さがモデルの上限を超える場合
    """
    # 読み込み (配布元のコードは動かさない) と, 長さをそろえられるかの確認
    from ml_eda.textunits import pinned_revision, pretrained_tokenizer

    model = str(params["model"])
    revision = params.get("revision")
    revision = None if revision is None else str(revision)
    tokenizer = pretrained_tokenizer(model, revision)
    if tokenizer.pad_token is None:
        raise ValueError(
            "この tokenizer はパディングトークン (pad_token) を持たないので、"
            "トークン列の長さをそろえられません。文の分類に向く学習済みのモデル"
            " (BERT など) を選んでください。"
        )
    length = int(params.get("length", 128))
    limit = getattr(tokenizer, "model_max_length", None)
    if isinstance(limit, int) and 0 < limit < 10 ** 6 and length > limit:
        raise ValueError(
            f"トークン列の長さ {length} が、学習済みのモデルの上限 {limit} を"
            "超えています。"
            f"{quoted_step('pretrained_tokenizer')}の「並びの長さ」を {limit} 以下"
            "にしてください。"
        )

    # 推論でも同じトークンの分け方で同じ番号になるよう, revision を
    # ハッシュに固定して残す
    state = {"model": model, "revision": pinned_revision(model, revision)}

    return state


def encode_pretrained(text: str, params: dict, state: dict) -> np.ndarray:
    """
    文を学習済みのモデルの tokenizer で, input_ids と attention_mask の決まった
    長さの 2 行の配列にする関数

    Parameters
    ----------
    text: str
        文
    params: dict
        model, revision, length (トークン列の長さ, 既定 128), prefix (文の前に
        付ける言葉. 「query: 」のような決まった言葉を付けて学習したモデルで,
        同じ言葉を付ける)
    state: dict
        当てはめたモデルと revision (無ければ params のもの)

    Returns
    ----------
    pair: np.ndarray
        (2, length) の int64 の配列. 0 行目は input_ids (短い場合は
        パディングの番号で埋め, 長い場合は切る), 1 行目は attention_mask
        (パディングの位置が 0)
    """
    # 当てはめたモデルと revision の tokenizer で, 長さをそろえて番号に
    from ml_eda.textunits import pretrained_tokenizer

    source = state if "model" in state else params
    model = str(source["model"])
    revision = source.get("revision")
    tokenizer = pretrained_tokenizer(
        model, None if revision is None else str(revision)
    )
    length = int(params.get("length", 128))
    encoded = tokenizer(
        f"{params.get('prefix') or ''}{text}", padding="max_length",
        truncation=True, max_length=length
    )
    pair = np.array(
        [encoded["input_ids"], encoded["attention_mask"]], dtype=np.int64
    )

    return pair


def cut_text_note(
    load: Callable[[int], Any], steps: list, positions: dict, arrays: dict
) -> str:
    """
    学習済みのモデルの tokenizer で番号にしたときに, 長すぎて後ろを切った文の件数の
    注意を作る関数

    Parameters
    ----------
    load: Callable[[int], Any]
        元のデータの位置から文を読む関数
    steps: list
        item_steps (当てはめたもの)
    positions: dict
        分割の名前から元のデータの位置の並び
    arrays: dict
        分割の名前から, 書き出す (件数, 2, 長さ) の配列

    Returns
    ----------
    note: str
        注意 (切った文が無いか, この手順を使わなければ空)
    """
    last = steps[-1] if steps else {}
    if last.get("op") != "pretrained_tokenizer":
        return ""
    params = {**last, "length": int(last.get("length", 128)) + 1}
    count = 0
    for split, rows in positions.items():
        if not len(rows):
            continue
        # 足した所の無い文だけを 1 つ長く区切り直し, 続きがあるかを見る
        full = np.flatnonzero(arrays[split][:, 1].all(axis=1))
        count += sum(
            bool(encode_pretrained(
                apply_steps(load(rows[index]), steps[:-1]), params,
                last.get("state") or {}
            )[1].all()) for index in full
        )
    note = (
        f"長すぎて後ろを切った文が {count:,} 件あります (並びの長さは "
        f"{params['length'] - 1})。後ろまで使うなら、"
        f"{quoted_step('pretrained_tokenizer')}の「並びの長さ」を増やしてくだ"
        "さい。"
    ) if count else ""

    return note


def chosen_points(points: np.ndarray, params: dict) -> np.ndarray:
    """
    点の数をそろえるときに使う点の番号を返す関数

    Parameters
    ----------
    points: np.ndarray
        (点の数, 3) の float64 の座標
    params: dict
        points (そろえる点の数, 既定 1024), seed

    Returns
    ----------
    chosen: np.ndarray
        使う点の番号 (足りなければ同じ番号が重なる)

    Raises
    ----------
    ValueError
        座標が数の点が無い場合
    """
    # 同じ点群からは毎回同じ点の選択 (有効な点が無い点群はエラー)
    valid = np.flatnonzero(np.isfinite(points).all(axis=1))
    if len(valid) == 0:
        raise ValueError("有効な点が無い点群があります。")
    count = int(params.get("points", 1024))
    rng = np.random.default_rng(int(params.get("seed", 0)))
    replace = len(valid) < count
    chosen = valid[rng.choice(len(valid), count, replace=replace)]

    return chosen


def sample_points(cloud: Any, params: dict, state: dict) -> dict:
    """
    点群の点の数をそろえる関数 (多い場合は間引き, 少ない場合は重ねる)

    Parameters
    ----------
    cloud: Any
        points を持つ辞書
    params: dict
        points (そろえる点の数, 既定 1024), seed
    state: dict
        使わない

    Returns
    ----------
    sampled: dict
        点の数をそろえた points (と colors)
    """
    points = np.asarray(cloud["points"], dtype=np.float64)
    chosen = chosen_points(points, params)
    sampled = {"points": points[chosen]}
    colors = cloud.get("colors")
    if colors is not None:
        sampled["colors"] = np.asarray(colors)[chosen]

    return sampled


def normalize_cloud(cloud: Any, params: dict, state: dict) -> dict:
    """
    点群の中心を原点にし, 最も遠い点までの距離を 1 にする関数

    Parameters
    ----------
    cloud: Any
        points を持つ辞書
    params: dict
        使わない
    state: dict
        使わない

    Returns
    ----------
    normalized: dict
        変換した points (色はそのまま)
    """
    # 点群ごとに中心と大きさをそろえる
    points = np.asarray(cloud["points"], dtype=np.float64)
    centered = points - points.mean(axis=0)
    radius = float(np.linalg.norm(centered, axis=1).max(initial=0.0))
    normalized = {
        **cloud, "points": centered / radius if radius > 0 else centered
    }

    return normalized


def to_array(item: Any, kind: str) -> np.ndarray:
    """
    手順の後の中身を, 学習に渡す配列にする関数

    Parameters
    ----------
    item: Any
        中身
    kind: str
        種類

    Returns
    ----------
    array: np.ndarray
        画像は (チャンネル, 高さ, 幅) の float32 (0 から 1, 正規化した
        場合と学習済みのモデルの画像の前処理の後はその値), 点群は (点の数, 3)
        の float32, 文は番号の並び, 音声は (チャンネル, サンプル数) の
        float32 (学習済みのモデルの特徴の抽出の後は feature extractor の入力の
        配列のまま), 数値の配列は (チャンネル, 空間...) の float32 (複素数は
        complex64)
    """
    # 種類ごとの形にそろえる
    if kind == "pointcloud" and isinstance(item, dict):
        return np.asarray(item["points"], dtype=np.float32)
    if kind == "audio":
        # 学習済みのモデルの特徴の抽出の後は, 既に学習に渡す配列
        if isinstance(item, np.ndarray):
            return item
        return audio_array(item)
    if kind == "image":
        image = np.asarray(item)
        if image.dtype == np.bool_:
            image = image.astype(np.uint8) * 255
        if image.dtype == np.uint8:
            return as_channels(image) / 255.0
        return as_channels(image) if image.ndim == 2 else (
            image.astype(np.float32)
        )
    if kind == "array":
        return to_single(item)
    array = np.asarray(item)

    return array


def check_item_steps(steps: Any, kind: str) -> None:
    """
    中身の手順の並びを, 中身を読まずに確かめる関数

    Parameters
    ----------
    steps: Any
        item_steps
    kind: str
        種類

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        並びでない, 知らない手順, 種類に合わない手順, 引数が足りない,
        文に vocabulary が無い場合, 学習済みのモデルの tokenizer の並びの長さが
        1 以上の整数でない場合
    """
    # 1 つずつ, 名前と種類と省けない引数を確かめる
    if not isinstance(steps, list):
        raise ValueError("item_steps は手順の並び (リスト) にしてください。")
    for spec in steps:
        op = spec.get("op") if isinstance(spec, dict) else spec
        step = ITEM_STEPS.get(op) if isinstance(op, str) else None
        if step is None or step.kind != kind:
            raise ValueError(f"{kind} に使えない 1 件ごとの前処理です: {op}")
        missing = [name for name in step.required if spec.get(name) is None]
        if missing:
            raise ValueError(unset_params(op, missing))

        # 文の区切り方 (部分語は tokenizers が要る)
        if op == "vocabulary":
            unit = spec.get("unit", "word")
            if unit not in ("word", "char", "subword"):
                raise ValueError(
                    f"vocabulary の unit は word, char, subword のどれかに"
                    f"してください: {unit}"
                )
            if unit == "subword" and "state" not in spec:
                from ml_eda.textunits import has_subword

                if not has_subword():
                    raise ValueError(
                        "サブワード (unit: subword) には tokenizers が必要です "
                        "(pip install tokenizers)。"
                    )

        # 学習済みのモデルの tokenizer, feature extractor, 画像の前処理器
        # (当てはめにも, 当てはめた後に 1 件へ使うときにも transformers が
        # 要る)
        if op in PRETRAINED_STEPS:
            from ml_eda.textunits import PRETRAINED_INSTALL, has_pretrained

            if not has_pretrained():
                raise ValueError(
                    f"{quoted_step(op)}には transformers が必要です "
                    f"({PRETRAINED_INSTALL})。"
                )

        # 学習済みのモデルの tokenizer の並びの長さ (1 以上の整数)
        if op == "pretrained_tokenizer" and isinstance(spec, dict) and (
            "length" in spec
        ):
            whole_number(op, "length", spec["length"])
        if op == "pretrained_tokenizer" and isinstance(spec, dict) and (
            not isinstance(spec.get("prefix") or "", str)
        ):
            raise ValueError(
                f"{quoted_step(op)}の「文の前に付ける言葉」は文字で書いてくださ"
                f"い: {spec['prefix']}"
            )

        # 音声の引数 (中身を読む前に止める)
        if kind == "audio":
            check_audio_params(op, spec)

    # 文は語彙か学習済みのモデルの tokenizer で番号にしないと学習に渡せない
    ops = [s["op"] for s in steps]
    if kind == "text" and not {"vocabulary", "pretrained_tokenizer"} & set(
        ops
    ):
        raise ValueError(
            f"文は 1 件ごとの前処理の{quoted_step('vocabulary')}か"
            f"{quoted_step('pretrained_tokenizer')}の手順で番号にしてください。"
        )

    # 学習済みのモデルの tokenizer は文を読む最後の手順で, 自前の語彙とは
    # 一緒に使わない (番号にしたトークン列は文として読めないため)
    if "pretrained_tokenizer" in ops and (
        ops[-1] != "pretrained_tokenizer" or "vocabulary" in ops
        or ops.count("pretrained_tokenizer") > 1
    ):
        raise ValueError(
            f"{quoted_step('pretrained_tokenizer')}は 1 件ごとの前処理の最後に"
            f"1 つだけ置き、{quoted_step('vocabulary')}とは一緒に使わないで"
            "ください。"
        )

    # 学習済みのモデルの特徴の抽出の置き方 (最後に 1 つだけ. 推論で渡す音声の
    # 周波数を学習とそろえるため, 前に周波数をそろえる手順)
    step = "pretrained_feature_extractor"
    if step in ops and (
        ops[-1] != step or ops.count(step) > 1
        or "resample" not in ops[:-1]
    ):
        raise ValueError(
            f"{quoted_step(step)}は 1 件ごとの前処理の最後に 1 つだけ置き、"
            f"その前に{quoted_step('resample')}を置いてください。"
        )

    # 学習済みのモデルの画像の前処理の置き方 (最後に 1 つだけ. 学習用の平均と
    # 標準偏差の正規化とは一緒に使わない. 前処理器がモデルの学んだ値で
    # 正規化するため)
    image = "pretrained_image_processor"
    if image in ops and (
        ops[-1] != image or ops.count(image) > 1 or "normalize" in ops
    ):
        raise ValueError(
            f"{quoted_step(image)}は 1 件ごとの前処理の最後に 1 つだけ置き、"
            f"{quoted_step('normalize')}とは一緒に使わないでください。"
            "学習済みのモデルが学習したときの値で正規化するためです。"
        )

    # 元の数は 1 色なので, 色を 3 つにする手順とは一緒に使わない
    if "raw_values" in ops and (
        {"rgb", image} & {*ops} or ops.count("raw_values") > 1
    ):
        raise ValueError(
            f"{quoted_step('raw_values')}は 1 つだけ置き、{quoted_step('rgb')}と"
            f"{quoted_step(image)}とは一緒に使わないでください。"
        )
    for key, check, need in (("scale", is_positive, "0 より大きい数"),
                             ("missing", is_finite, "数 (65535 など)")):
        given = [spec.get(key) for spec in steps
                 if isinstance(spec, dict) and spec["op"] == "raw_values"]
        if any(value is not None and not check(value) for value in given):
            raise ValueError(
                f"{quoted_step('raw_values')}の「{PARAM_NAMES[key]}」は、{need}に"
                "してください。"
            )

    check_number_choices(steps)

    # 配列の標準化は 1 つだけ (推論は平均と標準偏差の 1 組で値を元の単位に
    # 戻すため)
    if ops.count("standardize_array") > 1:
        raise ValueError(
            f"{quoted_step('standardize_array')}は 1 件ごとの前処理に 1 つだけ"
            "置いてください。"
        )

    # 格子を粗くする手順も 1 つだけ (正解にかける割合を 1 つに決めるため)
    if ops.count(COARSE_STEP) > 1:
        raise ValueError(
            f"{quoted_step(COARSE_STEP)}は 1 件ごとの前処理に 1 つだけ置いて"
            "ください。"
        )
    for spec in steps:
        if spec["op"] == COARSE_STEP:
            check_coarse_params(spec)

    # 波形のモデル (seconds を書いたもの) の前の長さの統一の禁止 (0 で
    # 埋めた所までマスクが 1 になり, 正規化にも入るため)
    if step in ops and steps[-1].get("seconds") is not None and (
        "fix_length" in ops
    ):
        raise ValueError(
            f"{quoted_step(step)}で長さをそろえる場合は、前に"
            f"{quoted_step('fix_length')}を置かないでください。"
            f"{quoted_step('fix_length')}で埋めた無音まで音声として扱われ、"
            "予測が悪くなります。"
        )


def check_audio_params(op: str, spec: dict) -> None:
    """
    音声の中身の手順の引数の値を, 中身を読まずに確かめる関数

    Parameters
    ----------
    op: str
        手順の名前
    spec: dict
        手順 (op と引数)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        数の引数の範囲の外と, 選び方の引数が決まった値でない場合
    """
    # 数の引数 (rate と channels は 1 以上の整数, seconds は正の数)
    counts = {"resample": "rate", "mix_channels": "channels"}
    if op in counts:
        whole_number(op, counts[op], spec.get(counts[op]))
    if op == "fix_length":
        positive_number(op, "seconds", spec.get("seconds"))
    if op == "pretrained_feature_extractor" and spec.get(
        "seconds"
    ) is not None:
        positive_number(op, "seconds", spec["seconds"])

    # 選び方の引数
    choices = {"resample": ("method", RESAMPLE_METHODS),
               "fix_length": ("align", ALIGNS)}
    if op in choices:
        name, allowed = choices[op]
        value = spec.get(name, allowed[0])
        if value not in allowed:
            raise ValueError(
                f"{op} の {name} は {', '.join(allowed)} のどれかにして"
                f"ください: {value}"
            )


def item_notes(frame: pd.DataFrame, steps: list, kind: str) -> list[str]:
    """
    読み込みの表 (大きさ, 色の形式, 点の数, 読めない件) から, 書き出しで
    失敗しそうなことを中身を読まずに挙げる関数

    Parameters
    ----------
    frame: pd.DataFrame
        書き出す件の, 読み込みの表の行
    steps: list
        item_steps
    kind: str
        種類

    Returns
    ----------
    notes: list[str]
        注意
    """
    # 読めない件 (画像は大きさが欠損, 点群は error がある件)
    ops = {spec["op"] for spec in steps}
    notes = []
    unreadable = 0
    if kind == "image" and "width" in frame.columns:
        unreadable = int(frame["width"].isna().sum())
    elif "error" in frame.columns:
        unreadable = int(frame["error"].notna().sum())
    if unreadable:
        how = (
            "列 width が欠損でない" if kind == "image" else "列 error が欠損の"
        )
        notes.append(
            f"読めない件が {unreadable} 件あります。書き出しで失敗するので、"
            f"表の手順{quoted_step('filter_rows')}で{how}行だけを残してください。"
        )

    # 形がそろわない (大きさ, 色の形式, 点の数)
    readable = frame.dropna(subset=["width"]) if (
        kind == "image" and "width" in frame.columns
    ) else frame
    if kind == "image":
        notes.extend(image_shape_notes(readable, ops))
    if kind == "pointcloud" and "sample_points" not in ops and (
        "points" in readable.columns and readable["points"].nunique() > 1
    ):
        notes.append(
            f"点の数がそろっていません。{quoted_step('sample_points')}を足して"
            "ください。"
        )
    if kind == "audio":
        notes.extend(audio_notes(readable, ops))

    return notes


def unaligned_image(ops: set) -> bool:
    """
    画像の手順に, 大きさか色の形式をそろえる手順が足りないかを返す関数

    Parameters
    ----------
    ops: set
        item_steps の手順の名前

    Returns
    ----------
    unaligned: bool
        元の画像の大きさか色の形式が違えば, 書き出しで形がそろわない手順か
        (学習済みのモデルの画像の前処理器は, どちらもそろえる)
    """
    unaligned = "pretrained_image_processor" not in ops and (
        "resize" not in ops or not ops & {"rgb", "grayscale"}
    )

    return unaligned


def image_shape_notes(frame: pd.DataFrame, ops: set) -> list[str]:
    """
    画像の大きさと色の形式がそろわず, そろえる手順も無いことの注意を返す
    関数

    Parameters
    ----------
    frame: pd.DataFrame
        読める画像ごとの width, height, channels の行 (channels は無くても
        よい)
    ops: set
        item_steps の手順の名前

    Returns
    ----------
    notes: list[str]
        注意
    """
    notes: list[str] = []
    if not unaligned_image(ops):
        return notes
    if "resize" not in ops and len(frame.groupby(["width", "height"])) > 1:
        notes.append(
            f"画像の大きさがそろっていません。{quoted_step('resize')}を足して"
            "ください。"
        )
    if not ops & {"rgb", "grayscale"} and "channels" in frame.columns and (
        frame["channels"].nunique() > 1
    ):
        notes.append(
            f"灰色とカラーの画像が混ざっています。{quoted_step('rgb')}か"
            f"{quoted_step('grayscale')}を足してください。"
        )

    return notes


def audio_notes(frame: pd.DataFrame, ops: set) -> list[str]:
    """
    読み込みの表から, 音声の形がそろわないことを挙げる関数

    Parameters
    ----------
    frame: pd.DataFrame
        書き出す件の, 読み込みの表の行
    ops: set
        item_steps の手順の名前

    Returns
    ----------
    notes: list[str]
        注意
    """
    # 周波数, チャンネル, 長さのうち, そろえる手順の無いもの (周波数を
    # そろえる場合, 長さは秒での比べ. 学習済みのモデルの特徴の抽出も長さを
    # そろえる)
    length = "duration" if "resample" in ops else "frames"
    checks = (
        ("sample_rate", "resample", "標本化の周波数"),
        ("channels", "mix_channels", "チャンネルの数"),
        (length, "fix_length", "長さ"),
    )
    notes = []
    for column, op, label in checks:
        if op in ops or column not in frame.columns:
            continue
        if op == "fix_length" and "pretrained_feature_extractor" in ops:
            continue
        values = frame[column].dropna()
        if column == "duration":
            values = values.round(3)
        if values.nunique() > 1:
            notes.append(f"音声の{label}がそろっていません。"
                         f"{quoted_step(op)}を足してください。")

    return notes


def fit_item_steps(
    load: Callable[[int], Any], train: list[int], steps: list,
    seed: int = 0, limit: int = FIT_SAMPLE, limit_all: Optional[int] = None
) -> None:
    """
    中身の手順を, 前から順に学習用の件で当てはめる関数

    Parameters
    ----------
    load: Callable[[int], Any]
        元のデータの位置から中身を読む関数
    train: list[int]
        学習用の位置
    steps: list
        item_steps (当てはめた値を state に書き込む)
    seed: int = 0
        当てはめの見本を選ぶ乱数のシード
    limit: int = FIT_SAMPLE
        当てはめに使う件数の上限 (無作為に選ぶ)
    limit_all: Optional[int] = None
        全ての学習用の件で当てはめる手順 (語彙) の件数の上限. None なら
        全て

    Returns
    ----------
    None
    """
    # 学習用の無作為な見本 (語彙は全て, または limit_all まで)
    rng = np.random.default_rng(seed)
    sample = (
        rng.choice(train, limit, replace=False).tolist()
        if len(train) > limit else list(train)
    )
    if limit_all is None or len(train) <= limit_all:
        every = list(train)
    elif limit_all <= len(sample):
        every = sample[:limit_all]
    else:
        every = rng.choice(train, limit_all, replace=False).tolist()
    for number, spec in enumerate(steps):
        step = ITEM_STEPS[spec["op"]]
        if step.fit is None:
            continue
        chosen = every if step.fit_all else sample
        if step.fit_count is not None:
            chosen = chosen[:step.fit_count]
        items = (apply_steps(load(i), steps[:number]) for i in chosen)
        params = {k: v for k, v in spec.items() if k not in ("op", "state")}
        spec["state"] = step.fit(list(items), params)


def run_item_steps(
    load: Callable[[int], Any], train: list[int], splits: dict,
    steps: list, kind: str, out_dir: Optional[Any] = None, seed: int = 0,
    finish: Callable[[np.ndarray], np.ndarray] = np.asarray
) -> dict:
    """
    中身の手順を当てはめてかけ, 分割ごとの配列を作る関数

    Parameters
    ----------
    load: Callable[[int], Any]
        元のデータの位置から中身を読む関数
    train: list[int]
        学習用の位置
    splits: dict
        分割の名前から元のデータの位置の並び
    steps: list
        item_steps (当てはめた値を state に書き込む)
    kind: str
        種類
    out_dir: Optional[Any] = None
        配列を書くディレクトリ (Path). 指定すると 1 件ずつファイルに
        書き (全てをメモリに並べない), 読み込み専用の配列を返す
    seed: int = 0
        当てはめの見本を選ぶ乱数のシード
    finish: Callable[[np.ndarray], np.ndarray] = np.asarray
        手順の後の 1 件の配列に, 積む前にかける関数

    Returns
    ----------
    arrays: dict
        分割の名前から (件数, ...) の配列

    Raises
    ----------
    ValueError
        知らない手順, 種類に合わない手順, 形のそろわない中身の場合
    """
    # 手順の確認と当てはめ
    check_item_steps(steps, kind)
    fit_item_steps(load, train, steps, seed)

    # 分割ごとに全ての手順をかけ, 最初の件の形にそろうかを確かめて積む
    arrays = {}
    for name, positions in splits.items():
        arrays[name] = stack_items(
            (finish(to_array(apply_steps(load(i), steps), kind))
             for i in positions),
            len(positions), out_dir, name, kind
        )

    return arrays


def stack_items(
    values: Any, count: int, out_dir: Optional[Any], name: str,
    kind: Optional[str] = None
) -> np.ndarray:
    """
    1 件ずつの配列を, 形を確かめながら 1 つの配列に積む関数

    Parameters
    ----------
    values: Any
        1 件ずつの配列を返すイテレータ
    count: int
        件数
    out_dir: Optional[Any]
        書くディレクトリ (Path). None ならメモリに積む
    name: str
        分割の名前 (ファイルの名前に使う)
    kind: Optional[str] = None
        種類 (そろえ方の案内を選ぶ)

    Returns
    ----------
    stacked: np.ndarray
        (件数, ...) の配列

    Raises
    ----------
    ValueError
        形がそろわない場合
    """
    # 最初の件で形を決め, 入れ物を用意してから 1 件ずつ入れる
    stacked: Optional[np.ndarray] = None
    for number, value in enumerate(values):
        if stacked is None:
            shape = (count, *value.shape)
            stacked = (
                np.lib.format.open_memmap(
                    out_dir / f"{name}_items.npy", mode="w+",
                    dtype=value.dtype, shape=shape
                )
                if out_dir is not None
                else np.empty(shape, dtype=value.dtype)
            )
        if value.shape != stacked.shape[1:]:
            uneven = (f"中身の形がそろいません ({stacked.shape[1:]} と "
                      f"{value.shape})。")
            if kind == "array":
                raise ValueError(
                    f"{uneven}同じ形にそろえて保存し直してください。"
                )
            raise ValueError(
                f"{uneven}画像は{quoted_step('resize')}(と"
                f"{quoted_step('grayscale')}か{quoted_step('rgb')})、点群は"
                f"{quoted_step('sample_points')}、音声は{quoted_step('resample')}"
                f"{quoted_step('mix_channels')}{quoted_step('fix_length')}で形を"
                "そろえてください。"
            )
        stacked[number] = value
    if stacked is None:
        stacked = np.zeros((0,))
    if isinstance(stacked, np.memmap):
        stacked.flush()

    return stacked


def apply_steps(item: Any, steps: list) -> Any:
    """
    1 件の中身に手順を順にかける関数

    Parameters
    ----------
    item: Any
        中身
    steps: list
        item_steps (当てはめた値は state)

    Returns
    ----------
    result: Any
        手順をかけた中身
    """
    # 当てはめた値を使って順にかける
    result = item
    for spec in steps:
        step = ITEM_STEPS[spec["op"]]
        params = {k: v for k, v in spec.items() if k not in ("op", "state")}
        result = step.apply(result, params, spec.get("state", {}))

    return result


def check_entry_steps(steps: Any, kind: str) -> list[dict]:
    """
    バージョン 2 の書き出しの項目にかける中身の手順を確かめ, 書く形にそろえる
    関数

    Parameters
    ----------
    steps: Any
        手順の並び (op と引数の辞書か, op の名前)
    kind: str
        項目の種類 (image, mask, capture, point_cloud)

    Returns
    ----------
    checked: list[dict]
        op と引数だけの辞書の並び (大きさと点の数は整数)

    Raises
    ----------
    ValueError
        並びでない, その項目に使えない手順, 知らない引数, 省けない引数が
        無い, 大きさと点の数が 1 以上の整数でない場合
    """
    # 項目の種類ごとに使える手順 (ファイルに残せるもの)
    if kind not in ENTRY_STEPS:
        raise ValueError(f"項目の種類 {kind} には 1 件ごとの前処理をかけられません。")
    usable = ENTRY_STEPS[kind]
    if not isinstance(steps, list):
        raise ValueError("1 件ごとの前処理は手順の並び (リスト) にしてください。")
    checked = []
    for spec in steps:
        spec = {"op": spec} if isinstance(spec, str) else spec
        op = spec.get("op") if isinstance(spec, dict) else None
        if op not in usable or op not in ITEM_STEPS:
            raise ValueError(
                f"{kind} の項目に使えない 1 件ごとの前処理です: {op} (使えるもの: "
                f"{', '.join(usable)})"
            )
        step = ITEM_STEPS[op]

        # 登録簿の引数だけ (知らない引数は黙って無視しない). 元の数の縮め方は, 元の
        # 数にする手順と組で使うので, ファイルに残す項目では使えない
        params = [name for name in step.params
                  if op != "resize" or name != "method"]
        unknown = sorted(set(spec) - {"op", *params})
        if unknown:
            raise ValueError(
                f"{op} に対応していない引数があります: {', '.join(unknown)} (使える"
                f"もの: {', '.join(params) or '無し'})"
            )
        missing = [name for name in step.required if spec.get(name) is None]
        if missing:
            raise ValueError(unset_params(op, missing))
        clean = {"op": op}
        for name in params:
            if spec.get(name) is None:
                continue
            value = spec[name]
            if name in COUNT_PARAMS:
                lowest = 0 if name == "seed" else 1
                if isinstance(value, bool) or not isinstance(
                    value, (int, np.integer)
                ) or value < lowest:
                    raise ValueError(
                        f"{op} の {name} は {lowest} 以上の整数にしてください"
                        f" (今は {value})。"
                    )
                value = int(value)
            clean[name] = value
        checked.append(clean)

    return checked


def mask_steps(image_steps: list[dict]) -> list[dict]:
    """
    画像の中身の手順から, 組の領域にかける手順を決める関数

    Parameters
    ----------
    image_steps: list[dict]
        画像の手順 (check_entry_steps でそろえたもの)

    Returns
    ----------
    steps: list[dict]
        画像の resize ごとの, 同じ大きさの resize_mask の並び
    """
    # 色の手順は領域にかけず, 大きさだけを画像とそろえた手順
    steps = [
        {"op": "resize_mask", "width": spec["width"],
         "height": spec["height"]}
        for spec in image_steps if spec["op"] == "resize"
    ]

    return steps


def register_builtin_item_steps() -> None:
    """
    組み込みの中身の手順を登録する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 画像
    register_item_step(ItemStep(
        "resize", "image", None, resize,
        {"width": "幅", "height": "高さ",
         "method": "元の数で使う画像の縮め方。nearest (最も近い 1 画素を選ぶ。既"
                   "定) か mean (測れた画素だけを平均する。深度をモデルの入力にす"
                   "るとき)"},
        "画像の大きさをそろえる", required=("width", "height")
    ))
    register_item_step(ItemStep(
        "grayscale", "image", None, grayscale, {}, "灰色 (1 チャンネル) にする"
    ))
    register_item_step(ItemStep(
        "rgb", "image", None, rgb, {},
        "3 チャンネル (RGB) にする (灰色とカラーが混ざる場合)"
    ))
    register_item_step(ItemStep(
        "raw_values", "image", None, raw_values,
        {"scale": "元の数に掛ける数 (ミリメートルをメートルにするなら 0.001。"
                  "既定は 1)",
         "missing": "測れなかった所の印に使っている元の数 (65535 や -1 など)。"
                    "この数の画素を 0 に直す。空なら直さない",
         "fill": "測れなかった所の扱い。zero (0 のまま。既定) か near (周りの測れ"
                 "た値で埋める。深度をモデルの入力にするとき)"},
        "1 色の 16 ビットか浮動小数の画像を、0 から 1 に縮めずに元の数で使う "
        "(深度など)"
    ))
    register_item_step(ItemStep(
        "normalize", "image", fit_normalize_image, normalize_image, {},
        "画素を学習用の平均と標準偏差で正規化する ((チャンネル, 高さ, 幅) に)"
    ))

    # 文
    register_item_step(ItemStep(
        "normalize_text", "text", None, normalize_item_text,
        {"lowercase": "小文字にするか (既定 false)"},
        "表記のゆれ (全角と半角、前後の空白) をそろえる (NFKC)"
    ))
    register_item_step(ItemStep(
        "vocabulary", "text", fit_vocabulary, encode_text,
        {"max_tokens": "語彙の上限", "min_count": "語彙に入れる最小の出現数",
         "length": "並びの長さ", "lowercase": "小文字にするか",
         "unit": "word (語), char (文字), subword (サブワード)"},
        "学習用の文で語彙を作り、語の番号の並び (決まった長さ) にする",
        fit_all=True
    ))
    register_item_step(ItemStep(
        "pretrained_tokenizer", "text", fit_pretrained, encode_pretrained,
        {"model": "学習済みのモデルの名前 (Hugging Face の名前)",
         "revision": "リビジョン (ブランチ、タグ、コミットのハッシュ。既定は main)",
         "length": "トークン列の長さ (既定 128)",
         "prefix": "文の前に付ける言葉 (「query: 」のような決まった言葉を付け"
                   "て学習したモデルで使う)"},
        "学習済みのモデルの tokenizer で、input_ids と attention_mask を決まった"
        "長さの 2 行の配列にする",
        required=("model",)
    ))

    # 領域 (バージョン 2 の書き出しが画像の resize から決める)
    register_item_step(ItemStep(
        "resize_mask", "mask", None, resize_mask,
        {"width": "幅", "height": "高さ"},
        "領域の大きさを最も近い画素でそろえる (値を混ぜない)",
        required=("width", "height")
    ))

    # 点群
    register_item_step(ItemStep(
        "sample_points", "pointcloud", None, sample_points,
        {"points": "そろえる点の数", "seed": "乱数のシード"},
        "点の数をそろえる (間引きと重ね)", required=("points",)
    ))
    register_item_step(ItemStep(
        "normalize_cloud", "pointcloud", None, normalize_cloud, {},
        "中心を原点にし、最も遠い点までを 1 にする"
    ))

    # 音声
    register_item_step(ItemStep(
        "resample", "audio", None, resample,
        {"rate": "そろえる標本化の周波数",
         "method": "sinc (多相のフィルタ。既定) か linear (線形補間)"},
        "標本化の周波数をそろえる", required=("rate",)
    ))
    register_item_step(ItemStep(
        "mix_channels", "audio", None, mix_channels,
        {"channels": "そろえるチャンネルの数"},
        "チャンネルの数をそろえる (1 は平均、1 チャンネルからは同じ音を並べる)",
        required=("channels",)
    ))
    register_item_step(ItemStep(
        "fix_length", "audio", None, fix_length,
        {"seconds": "そろえる長さ (秒)",
         "align": "start (先頭を残す。既定) か center (真ん中を残す)"},
        "決まった長さに切るか、0 (無音) で埋める", required=("seconds",)
    ))
    register_item_step(ItemStep(
        "pretrained_feature_extractor", "audio", fit_extractor,
        apply_extractor,
        {"model": "学習済みのモデルの名前 (Hugging Face の名前)",
         "revision": "リビジョン (ブランチ、タグ、コミットのハッシュ。既定は main)",
         "seconds": "そろえる長さ (秒)。波形をそのまま受けるモデルだけ"},
        "学習済みのモデルの feature extractor で、そのモデルが学習したときと同じ"
        "特徴を取り出す (最後に置き、前に周波数をそろえる)",
        required=("model",), fit_count=1
    ))

    # 学習済みのモデルの画像の前処理 (画像の最後に置く)
    register_item_step(ItemStep(
        "pretrained_image_processor", "image", fit_image_processor,
        apply_image_processor,
        {"model": "学習済みのモデルの名前 (Hugging Face の名前)",
         "revision": "リビジョン (ブランチ、タグ、コミットのハッシュ。既定は main)"},
        "学習済みのモデルの画像の前処理器で、そのモデルが学習したときと同じ大きさと"
        "正規化の pixel_values にする (最後に置く)",
        required=("model",), fit_count=1
    ))

    # 数値の配列
    register_item_step(ItemStep(
        COARSE_STEP, "array", None, coarsen_array,
        {"cells": "まとめる点の数。2 なら、どの軸も 2 点を 1 点にする。軸ごとに"
                  "変えるなら [1, 2, 2] のように書く",
         "target_cells": "正解でまとめる点の数。入力と正解の格子が違うときだけ"
                         "書く (同じ格子なら、正解も入力と同じ割合で粗くする)",
         "method": "auto (値を見て決める。既定)、mean (平均)、point (真ん中に"
                   "近い 1 点) のどれか"},
        "隣り合う点を 1 点にまとめて、格子を粗くする (細かい格子のままでは学習の"
        "メモリが足りない課題のため)。正解も同じ格子なら同じ割合で粗くし、推論の"
        "答えも粗い格子で出る。測れなかった所の印か種類の番号がありそうなら 1 点を"
        "使い、ほかは平均する。割り切れない軸は、終わりの点を使わない",
        required=("cells",)
    ))
    register_item_step(ItemStep(
        "standardize_array", "array", fit_standardize_array,
        standardize_array, {},
        "配列を学習用の平均と標準偏差で、チャンネルごとに標準化する。複素数の"
        "配列は、位相を変えずに大きさだけをそろえる "
        f"(学習用が {FIT_SAMPLE} 件を超える場合は、無作為に選んだ "
        f"{FIT_SAMPLE} 件から求める)"
    ))


register_builtin_item_steps()
