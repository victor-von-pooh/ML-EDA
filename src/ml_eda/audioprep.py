import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ml_eda import textunits
from ml_eda.names import quoted_step

# 多相のフィルタの片側の零点の数 (下げる場合は比で広げる)
SINC_ZEROS = 16

# Kaiser の窓の beta
KAISER_BETA = 8.6

# 周波数のそろえ方
RESAMPLE_METHODS = ("sinc", "linear")

# 長さをそろえるときに残す位置
ALIGNS = ("start", "center")

# 読み込んだ学習済みのモデルの feature extractor (モデルの名前と revision ごとに
# 1 度だけ. tokenizer とは別)
EXTRACTOR_CACHE: dict[tuple[str, Optional[str]], Any] = {}

# feature extractor の入力の名前のうち, 扱えるもの (波形とメルスペクトログラム
# などの特徴)
EXTRACTOR_INPUTS = ("input_values", "input_features")

# 開発者向けのログ (読めなかった元の例外を残す)
LOGGER = logging.getLogger(__name__)


def audio_parts(audio: Any, op: str) -> tuple[np.ndarray, int]:
    """
    音声の中身から, 標本と標本化の周波数を取り出す関数

    Parameters
    ----------
    audio: Any
        samples ((標本の数, チャンネル)) と sample_rate の辞書
    op: str
        手順の名前 (エラーメッセージに使う)

    Returns
    ----------
    parts: tuple[np.ndarray, int]
        (標本の数, チャンネル) の float32 と標本化の周波数

    Raises
    ----------
    ValueError
        辞書でない, 標本が 2 次元でない, 周波数が 1 以上でない場合
    """
    # read_audio の返す形だけの受け取り
    if not isinstance(audio, dict) or "samples" not in audio:
        raise ValueError(
            f"{op} には read_audio の形 (samples と sample_rate の辞書) を"
            "渡してください。"
        )
    samples = np.asarray(audio["samples"], dtype=np.float32)
    if samples.ndim != 2:
        raise ValueError(
            f"{op} の samples は (標本の数, チャンネル) の 2 次元にして"
            f"ください (今は {samples.ndim} 次元)。"
        )
    rate = audio.get("sample_rate")
    if isinstance(rate, bool) or not isinstance(
        rate, (int, np.integer)
    ) or rate < 1:
        raise ValueError(
            f"{op} の sample_rate は 1 以上の整数にしてください (今は {rate})。"
        )
    parts = (samples, int(rate))

    return parts


def whole_number(op: str, name: str, value: Any) -> int:
    """
    手順の引数を 1 以上の整数として確かめる関数

    Parameters
    ----------
    op: str
        手順の名前
    name: str
        引数の名前
    value: Any
        引数の値

    Returns
    ----------
    number: int
        値

    Raises
    ----------
    ValueError
        1 以上の整数でない場合
    """
    # 真偽値と小数はエラー
    if isinstance(value, bool) or not isinstance(
        value, (int, np.integer)
    ) or value < 1:
        raise ValueError(
            f"{op} の {name} は 1 以上の整数にしてください (今は {value})。"
        )
    number = int(value)

    return number


def positive_number(op: str, name: str, value: Any) -> float:
    """
    手順の引数を 0 より大きい有限の数として確かめる関数

    Parameters
    ----------
    op: str
        手順の名前
    name: str
        引数の名前
    value: Any
        引数の値

    Returns
    ----------
    number: float
        値

    Raises
    ----------
    ValueError
        0 より大きい有限の数でない場合
    """
    # 真偽値と文字はエラー
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ) or not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"{op} の {name} は 0 より大きい数にしてください (今は {value})。"
        )
    number = float(value)

    return number


@lru_cache(maxsize=16)
def sinc_bank(up: int, down: int) -> tuple[np.ndarray, int]:
    """
    多相のフィルタの位相ごとの重みを作る関数 (比ごとに 1 度だけ作り,
    書き込めない配列を返す)

    Parameters
    ----------
    up: int
        周波数の比の分子 (先の周波数 / 最大公約数)
    down: int
        周波数の比の分母 (元の周波数 / 最大公約数)

    Returns
    ----------
    bank: tuple[np.ndarray, int]
        (位相, 重み) の配列と, 片側の重みの数
    """
    # 下げる場合は先の周波数の半分での切り (零点の間を比で広げる)
    cutoff = min(1.0, up / down)
    half = int(math.ceil(SINC_ZEROS / cutoff))
    offsets = np.arange(-half + 1, half + 1)

    # 位相 p の出力の位置 (元の標本の単位) から見た, 各元の標本の隔たり
    distance = np.arange(up)[:, None] / up - offsets[None, :]
    window = np.i0(
        KAISER_BETA * np.sqrt(np.clip(1.0 - (distance / half) ** 2, 0, 1))
    ) / np.i0(KAISER_BETA)
    weights = cutoff * np.sinc(cutoff * distance) * window

    # 位相ごとに重みの和を 1 (直流をそのまま通す)
    weights /= weights.sum(axis=1, keepdims=True)
    weights.flags.writeable = False
    bank = (weights, half)

    return bank


def resample_sinc(samples: np.ndarray, up: int, down: int) -> np.ndarray:
    """
    多相のフィルタで標本化の周波数を変える関数

    Parameters
    ----------
    samples: np.ndarray
        (標本の数, チャンネル) の float32
    up: int
        周波数の比の分子
    down: int
        周波数の比の分母

    Returns
    ----------
    result: np.ndarray
        (ceil(標本の数 × up / down), チャンネル) の float32
    """
    # 出力の各標本の, 元の標本の位置の整数部と位相
    count = len(samples)
    total = -(-count * up // down)
    weights, half = sinc_bank(up, down)
    numerator = np.arange(total, dtype=np.int64) * down
    base = numerator // up
    phase = numerator % up

    # 両側の 0 の埋め
    padded = np.zeros((count + 2 * half, samples.shape[1]), dtype=np.float64)
    padded[half:half + count] = samples
    accumulated = np.zeros((total, samples.shape[1]), dtype=np.float64)

    # 少ない方の軸での繰り返し (重みの列ごとか, 出力の標本ごと)
    if total < 2 * half:
        for number in range(total):
            start = base[number] + 1
            accumulated[number] = (
                weights[phase[number]] @ padded[start:start + 2 * half]
            )
    else:
        for column, offset in enumerate(range(-half + 1, half + 1)):
            accumulated += (
                padded[base + offset + half] * weights[phase, column][:, None]
            )
    result = accumulated.astype(np.float32)

    return result


def resample_linear(
    samples: np.ndarray, up: int, down: int
) -> np.ndarray:
    """
    線形補間で標本化の周波数を変える関数

    Parameters
    ----------
    samples: np.ndarray
        (標本の数, チャンネル) の float32
    up: int
        周波数の比の分子
    down: int
        周波数の比の分母

    Returns
    ----------
    result: np.ndarray
        (ceil(標本の数 × up / down), チャンネル) の float32
    """
    # 出力の各標本の元の位置 (最後の標本より後は最後の値)
    count = len(samples)
    total = -(-count * up // down)
    places = np.arange(total, dtype=np.float64) * down / up
    known = np.arange(count, dtype=np.float64)
    result = np.empty((total, samples.shape[1]), dtype=np.float32)
    for channel in range(samples.shape[1]):
        result[:, channel] = np.interp(places, known, samples[:, channel])

    return result


def resample(audio: Any, params: dict, state: dict) -> dict:
    """
    音声の標本化の周波数をそろえる関数

    Parameters
    ----------
    audio: Any
        samples と sample_rate の辞書
    params: dict
        rate (そろえる周波数), method (sinc か linear. 既定 sinc)
    state: dict
        使わない

    Returns
    ----------
    resampled: dict
        rate の周波数にした samples と sample_rate

    Raises
    ----------
    ValueError
        rate が 1 以上の整数でない場合と, 知らない method の場合
    """
    # 引数の確認
    samples, source = audio_parts(audio, "resample")
    rate = whole_number("resample", "rate", params.get("rate"))
    method = params.get("method", "sinc")
    if method not in RESAMPLE_METHODS:
        raise ValueError(
            f"resample の method は {', '.join(RESAMPLE_METHODS)} のどれかに"
            f"してください: {method}"
        )
    if rate == source or len(samples) == 0:
        resampled = {**audio, "samples": samples, "sample_rate": rate}
        return resampled

    # 既約の比での変換
    divisor = math.gcd(rate, source)
    up, down = rate // divisor, source // divisor
    change = resample_sinc if method == "sinc" else resample_linear
    resampled = {
        **audio, "samples": change(samples, up, down), "sample_rate": rate
    }

    return resampled


def mix_channels(audio: Any, params: dict, state: dict) -> dict:
    """
    音声のチャンネルの数をそろえる関数

    Parameters
    ----------
    audio: Any
        samples と sample_rate の辞書
    params: dict
        channels (そろえるチャンネルの数)
    state: dict
        使わない

    Returns
    ----------
    mixed: dict
        channels のチャンネルにした samples と sample_rate

    Raises
    ----------
    ValueError
        channels が 1 以上の整数でない場合と, 混ぜ方の決まらない組の場合
    """
    # 1 は平均, 1 チャンネルからは同じ音の並び
    samples, _ = audio_parts(audio, "mix_channels")
    channels = whole_number("mix_channels", "channels", params.get("channels"))
    have = samples.shape[1]
    if have == channels:
        mixed = {**audio, "samples": samples}
        return mixed
    if channels == 1:
        values = samples.mean(axis=1, keepdims=True, dtype=np.float32)
    elif have == 1:
        values = np.repeat(samples, channels, axis=1)
    else:
        raise ValueError(
            f"{have} チャンネルの音声を {channels} チャンネルにする混ぜ方は"
            "決まっていません (1 チャンネルにするか、同じチャンネルの数の"
            "音声だけにしてください)。"
        )
    mixed = {**audio, "samples": values}

    return mixed


def fix_length(audio: Any, params: dict, state: dict) -> dict:
    """
    音声を決まった長さに切るか, 0 で埋める関数

    Parameters
    ----------
    audio: Any
        samples と sample_rate の辞書
    params: dict
        seconds (そろえる長さの秒), align (start か center. 既定 start)
    state: dict
        使わない

    Returns
    ----------
    fixed: dict
        seconds × sample_rate (四捨五入) の標本の数にした samples と
        sample_rate

    Raises
    ----------
    ValueError
        seconds が 0 より大きい数でない場合と, 知らない align の場合
    """
    # 引数の確認と, そろえる標本の数
    samples, rate = audio_parts(audio, "fix_length")
    seconds = positive_number("fix_length", "seconds", params.get("seconds"))
    align = params.get("align", "start")
    if align not in ALIGNS:
        raise ValueError(
            f"fix_length の align は {', '.join(ALIGNS)} のどれかにして"
            f"ください: {align}"
        )
    length = max(int(math.floor(seconds * rate + 0.5)), 1)

    # 長ければ切り, 短ければ 0 の埋め (center は両側, 余りは後ろ)
    count = len(samples)
    gap = abs(count - length)
    before = gap // 2 if align == "center" else 0
    if count >= length:
        values = samples[before:before + length]
    else:
        values = np.zeros((length, samples.shape[1]), dtype=np.float32)
        values[before:before + count] = samples
    fixed = {**audio, "samples": values}

    return fixed


def audio_array(audio: Any) -> np.ndarray:
    """
    音声の中身を, 学習に渡す (チャンネル, 標本の数) の配列にする関数

    Parameters
    ----------
    audio: Any
        samples と sample_rate の辞書

    Returns
    ----------
    array: np.ndarray
        (チャンネル, 標本の数) の float32
    """
    # PyTorch の音声の慣例の並び
    samples, _ = audio_parts(audio, "音声の配列")
    array = np.ascontiguousarray(samples.T)

    return array


def pretrained_extractor(model: str, revision: Optional[str]) -> Any:
    """
    学習済みのモデルの feature extractor を読み込む関数 (配布元のコードは
    動かさない)

    Parameters
    ----------
    model: str
        モデルの名前 (Hugging Face の名前か, 保存したディレクトリ)
    revision: Optional[str]
        revision (ブランチ, タグ, コミットのハッシュ. None なら既定)

    Returns
    ----------
    extractor: Any
        transformers の feature extractor

    Raises
    ----------
    ValueError
        transformers が無い場合と, feature extractor を読めない場合
    """
    # 同じモデルと revision の読み直しの省略 (4 つまで保持)
    key = (model, revision)
    extractor = EXTRACTOR_CACHE.get(key)
    if extractor is not None:
        return extractor
    if not textunits.has_pretrained():
        raise ValueError(
            "学習済みのモデルの特徴の抽出には transformers が必要です "
            f"({textunits.PRETRAINED_INSTALL})。"
        )
    from transformers import AutoFeatureExtractor

    # 配布元のコード (trust_remote_code) を動かさない読み込み
    try:
        extractor = AutoFeatureExtractor.from_pretrained(
            model, revision=revision, trust_remote_code=False
        )
    except Exception as error:
        LOGGER.warning(
            "feature extractor を読めません: %s: %s",
            type(error).__name__, error
        )
        local = Path(model).expanduser()
        shown = local.name if local.is_absolute() or local.is_dir() else model
        raise ValueError(
            f"学習済みのモデル {shown} の feature extractor を読めませんでした。"
            "モデルの名前とリビジョンが正しいか (Hugging Face の名前の場合は、"
            "ネットワークに接続できるかも) を確認してください。配布元のコードを"
            "動かす必要のあるモデルは使えません。"
        ) from error
    if len(EXTRACTOR_CACHE) >= 4:
        EXTRACTOR_CACHE.pop(next(iter(EXTRACTOR_CACHE)))
    EXTRACTOR_CACHE[key] = extractor

    return extractor


def mono_samples(audio: Any, rate: int) -> np.ndarray:
    """
    音声の中身が学習済みのモデルの周波数の 1 チャンネルかを確かめ, 標本を返す
    関数

    Parameters
    ----------
    audio: Any
        samples と sample_rate の辞書
    rate: int
        学習済みのモデルの標本化の周波数

    Returns
    ----------
    samples: np.ndarray
        (サンプル数,) の float32

    Raises
    ----------
    ValueError
        周波数がモデルと違う場合と, 2 チャンネル以上の場合
    """
    # 形の合ってしまう, 周波数の違う音声の停止
    op = "pretrained_feature_extractor"
    values, source = audio_parts(audio, op)
    if source != rate:
        raise ValueError(
            f"音声の標本化の周波数 {source} Hz が、学習済みのモデルの周波数 "
            f"{rate} Hz と違います。周波数が違うまま学習すると予測だけが"
            f"悪くなるので、前の{quoted_step('resample')}の「標本化の周波数」"
            f"を {rate} にしてください。"
        )
    if values.shape[1] != 1:
        raise ValueError(
            f"学習済みのモデルの特徴の抽出は 1 チャンネルの音声だけを受けます "
            f"(今は {values.shape[1]} チャンネル)。前に"
            f"{quoted_step('mix_channels')}を置き、「チャンネルの数」を 1 に"
            "してください。"
        )
    samples = values[:, 0]

    return samples


def extract(
    extractor: Any, samples: np.ndarray, rate: int, length: Optional[int]
) -> dict:
    """
    feature extractor を 1 件のサンプルにかける関数

    Parameters
    ----------
    extractor: Any
        transformers の feature extractor
    samples: np.ndarray
        (サンプル数,) の float32
    rate: int
        標本化の周波数
    length: Optional[int]
        パディングで埋めるか切るサンプル数. None ならモデルの決める長さ

    Returns
    ----------
    encoded: dict
        入力の名前から, 件数の軸を除いた配列. 波形を埋めた場合は
        attention_mask も
    """
    # 波形は決まった長さへのパディングか切り詰め, 特徴はモデルの既定の
    # 長さ. 波形はマスクを使わないモデルでも常にマスクを返させる指定
    # (返させないと Wav2Vec2FeatureExtractor が平均と分散をパディングの 0
    # まで含めて求めるため. 使わないモデルではマスクの行を後で破棄)
    options: dict = {"sampling_rate": rate, "return_tensors": "np"}
    if length is not None:
        options.update(
            padding="max_length", max_length=length, truncation=True,
            return_attention_mask=True
        )
    output = extractor(samples, **options)
    encoded = {name: np.asarray(value)[0] for name, value in output.items()}

    return encoded


def fit_extractor(items: list, params: dict) -> dict:
    """
    学習済みのモデルの feature extractor を読み込み, 使ったモデルと 1 件の形の
    決め方を返す関数

    Parameters
    ----------
    items: list
        学習用の音声 (周波数とチャンネルの確認に使う. 登録簿の fit_count
        で先頭の 1 件だけ. 推論でも 1 件ごとに確かめる)
    params: dict
        model (モデルの名前), revision (省けば既定), seconds (波形の
        モデルで長さをそろえる秒数)

    Returns
    ----------
    state: dict
        model, revision (分かればコミットのハッシュに固定したもの),
        transformers (当てはめたときのバージョン), sampling_rate (モデルの
        周波数), input (input_values か input_features), attention_mask
        (マスクの行を書くか)

    Raises
    ----------
    ValueError
        transformers が無い, 読めない, 扱えない入力, seconds が形に合わない,
        周波数かチャンネルが合わない場合
    """
    # 読み込み (配布元のコードは動かさない) と, モデルの周波数と入力の名前
    model = str(params["model"])
    revision = params.get("revision")
    revision = None if revision is None else str(revision)
    extractor = pretrained_extractor(model, revision)
    import transformers

    rate = int(extractor.sampling_rate)
    name = list(extractor.model_input_names)[0]
    if name not in EXTRACTOR_INPUTS:
        raise ValueError(
            f"学習済みのモデル {model} の入力 {name} はまだ扱えません。入力が "
            f"{' か '.join(EXTRACTOR_INPUTS)} のモデルを選んでください。"
        )

    # 1 秒の無音での, 1 件が波形 (1 次元) か特徴 (2 次元以上) かの判定
    probe = extract(extractor, np.zeros(rate, dtype=np.float32), rate, None)
    wave = probe[name].ndim == 1
    mask = bool(getattr(extractor, "return_attention_mask", False))
    seconds = params.get("seconds")
    step = quoted_step("pretrained_feature_extractor")
    if wave and seconds is None:
        raise ValueError(
            f"学習済みのモデル {model} は波形をそのまま受けるので、長さを"
            f"そろえる秒数が要ります。{step}の「そろえる長さ (秒)」を"
            "決めてください。"
        )
    if not wave and seconds is not None:
        raise ValueError(
            f"学習済みのモデル {model} は長さをモデルが決めるので、{step}の"
            "「そろえる長さ (秒)」は書かないでください。長さの決まらないモデルは、"
            f"前に{quoted_step('fix_length')}を置いてそろえてください。"
        )
    if not wave and mask:
        raise ValueError(
            f"学習済みのモデル {model} はメルスペクトログラムなどの特徴と注意の"
            "マスクの両方を受けるので、まだ扱えません。"
        )
    if seconds is not None:
        positive_number("pretrained_feature_extractor", "seconds", seconds)

    # 学習用の音声の周波数とチャンネル (先頭の 1 件だけ. 推論でも 1 件
    # ごとに確認)
    for audio in items[:1]:
        mono_samples(audio, rate)

    # 推論でも同じ特徴になるための, revision のハッシュへの固定と, 当てはめた
    # ときの transformers のバージョンの記録
    state = {
        "model": model,
        "revision": textunits.pinned_revision(
            model, revision, "preprocessor_config.json"
        ),
        "transformers": str(transformers.__version__),
        "sampling_rate": rate, "input": name,
        "attention_mask": wave and mask,
    }

    return state


def apply_extractor(audio: Any, params: dict, state: dict) -> np.ndarray:
    """
    音声に学習済みのモデルの feature extractor をかけ, 学習に渡す配列にする
    関数

    Parameters
    ----------
    audio: Any
        samples と sample_rate の辞書
    params: dict
        model, revision, seconds
    state: dict
        当てはめた値 (fit_extractor の返すもの)

    Returns
    ----------
    array: np.ndarray
        float32 の配列. 波形でマスクを書く場合は (2, サンプル数) で, 0 行目が
        input_values, 1 行目が attention_mask. 波形でマスクを書かない場合は
        (サンプル数,). 特徴は feature extractor の返す形

    Raises
    ----------
    ValueError
        当てはめていない場合, 周波数かチャンネルが合わない場合
    """
    # 当てはめたモデルと revision で, 周波数とチャンネルを確かめてから抽出
    if "input" not in state:
        raise ValueError(
            f"{quoted_step('pretrained_feature_extractor')}を当てはめてから"
            "使ってください。"
        )
    revision = state.get("revision")
    extractor = pretrained_extractor(
        str(state["model"]), None if revision is None else str(revision)
    )
    rate = int(state["sampling_rate"])
    samples = mono_samples(audio, rate)
    seconds = params.get("seconds")
    length = None if seconds is None else max(
        int(math.floor(float(seconds) * rate + 0.5)), 1
    )
    mask = bool(state.get("attention_mask"))
    encoded = extract(extractor, samples, rate, length)
    values = encoded[state["input"]].astype(np.float32)
    if mask:
        values = np.stack(
            [values, encoded["attention_mask"].astype(np.float32)]
        )
    array = np.ascontiguousarray(values)

    return array
