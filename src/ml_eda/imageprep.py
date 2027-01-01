"""
学習済みのモデルの画像の前処理 (1 件ごとの前処理の pretrained_image_processor).
学習済みの画像のモデルが学習したときと同じ大きさと正規化で, 画像を pixel_values
にする
"""
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ml_eda import textunits
from ml_eda.names import quoted_step

# 開発者向けのログ (読めなかった元の例外を残す)
LOGGER = logging.getLogger(__name__)

# 読み込んだ画像の前処理器 (モデルと revision ごと. 4 つまで)
PROCESSOR_CACHE: dict[tuple[str, Optional[str]], Any] = {}

# 扱える画像の前処理器の最初の入力
PROCESSOR_INPUTS = ("pixel_values",)

# 画像の全体が残っているとみなす, 端の画素の場所のずれ (辺の長さとの比)
EDGE_GAP = 0.02


def pretrained_processor(model: str, revision: Optional[str]) -> Any:
    """
    学習済みのモデルの画像の前処理器を読み込む関数 (配布元のコードは動かさない)

    Parameters
    ----------
    model: str
        モデルの名前 (Hugging Face の名前か, 保存したディレクトリ)
    revision: Optional[str]
        revision (ブランチ, タグ, コミットのハッシュ. None なら既定)

    Returns
    ----------
    processor: Any
        transformers の画像の前処理器 (image processor)

    Raises
    ----------
    ValueError
        transformers が無い場合と, 画像の前処理器を読めない場合
    """
    # 同じモデルと revision の読み直しの省略 (4 つまで保持)
    key = (model, revision)
    processor = PROCESSOR_CACHE.get(key)
    if processor is not None:
        return processor
    if not textunits.has_pretrained():
        raise ValueError(
            "学習済みのモデルの画像の前処理には transformers が必要です "
            f"({textunits.PRETRAINED_INSTALL})。"
        )
    from transformers import AutoImageProcessor

    # 配布元のコード (trust_remote_code) を動かさない読み込み
    try:
        processor = AutoImageProcessor.from_pretrained(
            model, revision=revision, trust_remote_code=False
        )
    except Exception as error:
        LOGGER.warning(
            "画像の前処理器を読めません: %s: %s", type(error).__name__, error
        )
        local = Path(model).expanduser()
        shown = local.name if local.is_absolute() or local.is_dir() else model
        raise ValueError(
            f"学習済みのモデル {shown} の画像の前処理器 (image processor) を読め"
            "ませんでした。モデルの名前とリビジョンが正しいか (Hugging Face "
            "の名前の場合は、ネットワークに接続できるかも) を確認してください。"
            "配布元のコードを動かす必要のあるモデルは使えません。"
        ) from error
    if len(PROCESSOR_CACHE) >= 4:
        PROCESSOR_CACHE.pop(next(iter(PROCESSOR_CACHE)))
    PROCESSOR_CACHE[key] = processor

    return processor


def rgb_image(image: Any) -> Any:
    """
    1 件の画像を, 画像の前処理器に渡す RGB の Pillow の画像にする関数

    Parameters
    ----------
    image: Any
        (高さ, 幅) か (高さ, 幅, チャンネル) の配列

    Returns
    ----------
    picture: Any
        RGB の Pillow の画像 (灰色は 3 チャンネルに広げ, 透明度は捨てる)
    """
    # uint8 へのそろえ (前の resize, grayscale, rgb は uint8 を返す)
    from PIL import Image

    array = np.asarray(image)
    if array.dtype == np.bool_:
        array = array.astype(np.uint8) * 255
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    picture = Image.fromarray(array).convert("RGB")

    return picture


def fit_image_processor(items: list, params: dict) -> dict:
    """
    学習済みのモデルの画像の前処理器を読み込み, 使ったモデルと入力の名前を返す
    関数

    Parameters
    ----------
    items: list
        学習用の画像 (中身からは何も学ばない. 登録簿の fit_count で先頭の
        1 件だけ)
    params: dict
        model (モデルの名前), revision (省けば既定)

    Returns
    ----------
    state: dict
        model, revision (分かればコミットのハッシュに固定したもの),
        transformers (当てはめたときのバージョン), input (pixel_values)

    Raises
    ----------
    ValueError
        transformers が無い, 読めない, 扱えない入力の場合
    """
    # 読み込み (配布元のコードは動かさない) と入力の名前
    model = str(params["model"])
    revision = params.get("revision")
    revision = None if revision is None else str(revision)
    processor = pretrained_processor(model, revision)
    import transformers

    names = list(getattr(processor, "model_input_names", None) or [])
    name = names[0] if names else "pixel_values"
    if name not in PROCESSOR_INPUTS:
        raise ValueError(
            f"学習済みのモデル {model} の画像の入力 {name} はまだ扱えません。入力が "
            f"{' か '.join(PROCESSOR_INPUTS)} のモデルを選んでください。"
        )

    # 推論でも同じ配列になるための, revision のハッシュへの固定と, 当てはめた
    # ときの transformers のバージョンの記録
    state = {
        "model": model,
        "revision": textunits.pinned_revision(
            model, revision, "preprocessor_config.json"
        ),
        "transformers": str(transformers.__version__),
        "input": name,
    }

    return state


def apply_image_processor(
    image: Any, params: dict, state: dict
) -> np.ndarray:
    """
    画像に学習済みのモデルの画像の前処理器をかけ, 学習に渡す配列にする関数

    Parameters
    ----------
    image: Any
        (高さ, 幅) か (高さ, 幅, チャンネル) の配列
    params: dict
        model, revision
    state: dict
        当てはめた値 (fit_image_processor の返すもの)

    Returns
    ----------
    array: np.ndarray
        画像の前処理器が返す pixel_values の 1 件 ((チャンネル, 高さ, 幅)
        の float32)

    Raises
    ----------
    ValueError
        当てはめていない場合
    """
    # 当てはめたモデルと revision の前処理器への, RGB にした画像の受け渡し
    if "input" not in state:
        raise ValueError(
            f"{quoted_step('pretrained_image_processor')}を当てはめてから"
            "使ってください。"
        )
    revision = state.get("revision")
    processor = pretrained_processor(
        str(state["model"]), None if revision is None else str(revision)
    )
    output = processor(images=rgb_image(image), return_tensors="np")
    values = np.asarray(output[state["input"]])[0].astype(np.float32)
    array = np.ascontiguousarray(values)

    return array


def keeps_frame(step: dict, width: int, height: int) -> bool:
    """
    画像の前処理器が, 端を切り抜かず, 余白も足さずに, 画像の全体を残すかを返す
    関数

    Parameters
    ----------
    step: dict
        pretrained_image_processor の手順 (model, revision)
    width: int
        画像の幅
    height: int
        画像の高さ

    Returns
    ----------
    kept: bool
        全体を残すなら True (1 枚の画像を返さない前処理器は, 確かめられないの
        で True)
    """
    # 左から右と, 上から下へ明るくなる画像をかけ, 黒と白の値で 0 から 1 に戻す
    across = np.tile((np.arange(width) + 0.5) / width, (height, 1))
    down = np.tile((np.arange(height) + 0.5) / height, (width, 1)).T
    pictures = [np.zeros_like(across), np.ones_like(across), across, down]
    revision = step.get("revision")
    processor = pretrained_processor(
        str(step["model"]), None if revision is None else str(revision)
    )
    name = (getattr(processor, "model_input_names", None) or [None])[0]
    if name not in PROCESSOR_INPUTS:
        return True
    dark, light, side, fall = (np.asarray(processor(
        images=rgb_image(255 * picture), return_tensors="np"
    )[name])[0].astype(np.float32) for picture in pictures)
    if dark.ndim != 3:
        return True
    with np.errstate(divide="ignore", invalid="ignore"):
        side, fall = ((value - dark) / (light - dark)
                      for value in (side, fall))

    # 端の画素が, 元の画像の端のままか (余白は割れない値か, 中ほどの値になる)
    kept = all(
        abs(line[place] - (place % len(line) + 0.5) / len(line))
        < EDGE_GAP + 0.5 / len(line)
        for line in (side[0].mean(0), fall[0].mean(1)) for place in (0, -1)
    )

    return kept
