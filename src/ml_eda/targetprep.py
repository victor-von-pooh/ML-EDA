"""
正解の文の手順 (レシピの target_steps). 目的変数の列の文を, 既製のモデルの
tokenizer で番号の並びにする (文を出すモデルの学習の正解にするため)
"""
from importlib import import_module
from typing import Any, Optional

import numpy as np
import pandas as pd

from ml_eda.itemprep import ItemStep, stack_items
from ml_eda.names import quoted_step

# 正解の文の手順を書ける種類 (中身の配列を入力にするもの)
TARGET_KINDS = ("image", "text", "pointcloud", "audio")

# 正解の配列を書く分割 (正解の無い unlabeled にはかけない)
TARGET_SPLITS = ("train", "valid", "test")

# 正解の配列の, 分割ごとのファイルの名前の頭 (stack_items が _items.npy を
# 足す)
TARGET_FILE = "{split}_target"


def fit_target_tokenizer(texts: list, params: dict) -> dict:
    """
    既製のモデルの tokenizer を読み込み, 正解の文を番号にするのに要る値を
    学習用の文から求める関数

    Parameters
    ----------
    texts: list
        学習用の正解の文
    params: dict
        model (モデルの名前), revision (省けば既定), length (並びの長さ,
        既定 128)

    Returns
    ----------
    state: dict
        model, revision (分かればコミットのハッシュに固定したもの),
        transformers (当てはめたときの版), length, pad (詰め物の番号), eos
        (終わりの番号. 無ければ None), prefix (全ての件の先頭に共通する
        特別な番号の並び), vocabulary (語彙の数)

    Raises
    ----------
    ValueError
        transformers が無い, tokenizer を読めない, 詰め物の番号が無い,
        並びの長さがモデルの上限を超える場合
    """
    # 読み込み (配布元のコードは動かさない) と, 長さをそろえられるかの確認
    from ml_eda.textunits import pinned_revision, pretrained_tokenizer

    model = str(params["model"])
    revision = params.get("revision")
    revision = None if revision is None else str(revision)
    tokenizer = pretrained_tokenizer(model, revision)
    if tokenizer.pad_token_id is None:
        raise ValueError(
            "この tokenizer はパディングトークン (pad_token) を持たないので、"
            "正解の文の長さをそろえられません。パディングトークンを持つ既製の"
            "モデルを選んでください。"
        )
    length = int(params.get("length", 128))
    limit = model_limit(tokenizer)
    if limit is not None and length > limit:
        raise ValueError(
            f"正解の文のトークン列の長さ {length} が、既製のモデルの上限 "
            f"{limit} を超えています。正解の文の"
            f"{quoted_step('pretrained_tokenizer')}の「並びの長さ」を {limit} "
            "以下にしてください。"
        )

    # 学習用の全ての件の先頭に共通する特別な番号 (生成の始まりに使う) と,
    # 当てはめたときの transformers の版
    special = {int(number) for number in tokenizer.all_special_ids}
    prefix = common_prefix(
        [token_ids(tokenizer, text) for text in texts], special
    )
    eos = tokenizer.eos_token_id
    state = {
        "model": model, "revision": pinned_revision(model, revision),
        "transformers": str(import_module("transformers").__version__),
        "length": length,
        "pad": int(tokenizer.pad_token_id),
        "eos": None if eos is None else int(eos),
        "prefix": prefix, "vocabulary": int(len(tokenizer)),
    }

    return state


def model_limit(tokenizer: Any) -> Optional[int]:
    """
    tokenizer が持つモデルの並びの長さの上限を返す関数

    Parameters
    ----------
    tokenizer: Any
        transformers の tokenizer

    Returns
    ----------
    limit: Optional[int]
        上限 (書いていない tokenizer の大きな既定の値は None)
    """
    # 上限を書いていない tokenizer の大きな値 (10 の 30 乗ほど) は除外
    value = getattr(tokenizer, "model_max_length", None)
    limit = value if isinstance(value, int) and 0 < value < 10 ** 6 else None

    return limit


def token_ids(tokenizer: Any, text: Any) -> list[int]:
    """
    正解の文 1 つを, tokenizer が付ける特別な番号を含めた番号の並びにする
    関数 (切らず, 詰め物も入れない)

    Parameters
    ----------
    tokenizer: Any
        transformers の tokenizer
    text: Any
        正解の文

    Returns
    ----------
    ids: list[int]
        tokenizer が返したままの番号の並び
    """
    # 特別な番号 (先頭の言語と課題, 最後の終わりなど) は tokenizer に任せる
    ids = [int(number) for number in tokenizer(str(text))["input_ids"]]

    return ids


def common_prefix(sequences: list[list[int]], special: set) -> list[int]:
    """
    全ての並びの先頭に共通する, 特別な番号の並びを返す関数

    Parameters
    ----------
    sequences: list[list[int]]
        番号の並び
    special: set
        特別な番号

    Returns
    ----------
    prefix: list[int]
        全ての並びで同じ先頭のうち, 特別な番号が続く所まで (並びが無ければ
        空)
    """
    # 1 つ目の並びの先頭から, 全てで同じ特別な番号が続く限り伸ばす
    prefix: list[int] = []
    if not sequences:
        return prefix
    for position, number in enumerate(sequences[0]):
        if number not in special or any(
            len(ids) <= position or ids[position] != number
            for ids in sequences[1:]
        ):
            break
        prefix.append(number)

    return prefix


def padded_pair(ids: list[int], state: dict) -> np.ndarray:
    """
    番号の並びを, 決まった長さの番号の並びと注意のマスクの 2 行にする関数

    Parameters
    ----------
    ids: list[int]
        番号の並び (長さは state の length 以下)
    state: dict
        当てはめた値 (length, pad)

    Returns
    ----------
    pair: np.ndarray
        (2, length) の int64. 0 行目は番号の並び (後ろを詰め物の番号で
        埋める), 1 行目は注意のマスク (詰め物の位置が 0)
    """
    # 詰め物は後ろ. 詰め物と終わりが同じ番号でもマスクで見分けられる
    length = int(state["length"])
    pair = np.zeros((2, length), dtype=np.int64)
    pair[0] = int(state["pad"])
    pair[0, :len(ids)] = ids
    pair[1, :len(ids)] = 1

    return pair


def encode_target(text: Any, params: dict, state: dict) -> np.ndarray:
    """
    正解の文 1 つを, 当てはめた tokenizer で番号の並びと注意のマスクの
    2 行にする関数

    Parameters
    ----------
    text: Any
        正解の文
    params: dict
        使わない (当てはめた値を使う)
    state: dict
        当てはめた値 (model, revision, length, pad)

    Returns
    ----------
    pair: np.ndarray
        (2, length) の int64 の配列

    Raises
    ----------
    ValueError
        並びの長さを超える文の場合
    """
    # 当てはめたモデルと版の tokenizer で, 切らずに番号に
    from ml_eda.textunits import pretrained_tokenizer

    revision = state.get("revision")
    tokenizer = pretrained_tokenizer(
        str(state["model"]), None if revision is None else str(revision)
    )
    ids = token_ids(tokenizer, text)
    message = over_length(
        {"one": [ids]}, int(state["length"]), model_limit(tokenizer)
    )
    if message is not None:
        raise ValueError(message)
    pair = padded_pair(ids, state)

    return pair


def check_target_steps(steps: list, kind: str) -> None:
    """
    正解の文の手順を, 中身を読まずに種類と依存で確かめる関数

    Parameters
    ----------
    steps: list
        target_steps (load_recipe で形を確かめたもの)
    kind: str
        データの種類

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        中身の無い種類 (表と時系列) の場合と, transformers が無い場合
    """
    # 手順が無ければ何もしない
    if not steps:
        return
    if kind not in TARGET_KINDS:
        raise ValueError(
            "正解の文の手順は、画像、文、点群、音声のデータだけで使えます。"
        )
    from ml_eda.textunits import PRETRAINED_INSTALL, has_pretrained

    if not has_pretrained():
        raise ValueError(
            f"正解の文の{quoted_step('pretrained_tokenizer')}には transformers "
            f"が必要です ({PRETRAINED_INSTALL})。"
        )


def over_length(
    found: dict, length: int, limit: Optional[int]
) -> Optional[str]:
    """
    並びの長さを超える正解の文があれば, 直し方の文を返す関数

    Parameters
    ----------
    found: dict
        分割の名前から, その分割の番号の並びの並び
    length: int
        並びの長さ
    limit: Optional[int]
        モデルの上限 (無ければ None)

    Returns
    ----------
    message: Optional[str]
        超えた件数, 最も長い文の番号の数, 直し方の文 (超えなければ None)
    """
    # 超えた件の数え上げ (切ると終わりの番号が落ちるので切らない)
    sizes = [len(ids) for sequences in found.values() for ids in sequences]
    over = [size for size in sizes if size > length]
    if not over:
        return None
    longest = max(over)
    head = (
        f"正解の文のうち {len(over)} 件が、トークン列の長さ {length} を超えます"
        f" (最も長い文は {longest} トークン)。正解の文は切らずに書き出すので、"
    )
    if limit is not None and longest > limit:
        message = head + (
            f"既製のモデルの上限 {limit} を超える文の件を、正解の表から除いて"
            "ください。"
        )
        return message
    message = head + (
        f"正解の文の{quoted_step('pretrained_tokenizer')}の「並びの長さ」を "
        f"{longest} 以上にしてください。"
    )

    return message


def run_target_steps(
    frames: dict, target: str, steps: list, out_dir: Optional[Any] = None
) -> dict:
    """
    正解の文の手順を学習用の文で当てはめ, 分割ごとの正解の配列を作る関数

    Parameters
    ----------
    frames: dict
        分割の名前から分割の表 (目的変数の列を持つ)
    target: str
        目的変数の列 (正解の文)
    steps: list
        target_steps (当てはめた値を state に書き込む)
    out_dir: Optional[Any] = None
        配列を書くディレクトリ (Path). 指定すると分割ごとのファイルに書く

    Returns
    ----------
    arrays: dict
        分割の名前から (件数, 2, 並びの長さ) の int64 の配列 (手順が無ければ
        空)

    Raises
    ----------
    ValueError
        tokenizer を読めない場合と, 並びの長さを超える正解の文がある場合
    """
    # 手順が無ければ何もしない
    arrays: dict = {}
    if not steps:
        return arrays

    # 学習用の全ての文で当てはめ
    from ml_eda.textunits import pretrained_tokenizer

    step = steps[-1]
    params = {k: v for k, v in step.items() if k not in ("op", "state")}
    texts = frames["train"][target].tolist() if "train" in frames else []
    state = fit_target_tokenizer(texts, params)
    step["state"] = state

    # 全ての分割を番号にしてから, 長さを超える文が無いことを確かめて積む
    tokenizer = pretrained_tokenizer(state["model"], state["revision"])
    found = {
        name: [token_ids(tokenizer, text) for text in frames[name][target]]
        for name in TARGET_SPLITS if name in frames
    }
    message = over_length(found, state["length"], model_limit(tokenizer))
    if message is not None:
        raise ValueError(message)
    for name, sequences in found.items():
        arrays[name] = stack_items(
            (padded_pair(ids, state) for ids in sequences), len(sequences),
            out_dir, TARGET_FILE.format(split=name)
        )

    return arrays


# 正解の文の手順の登録簿 (引数は 1 件ごとの前処理の pretrained_tokenizer と
# 同じ. 当てはめと配列にするのは run_target_steps が全ての件をまとめて行う)
TARGET_STEPS: dict[str, ItemStep] = {
    "pretrained_tokenizer": ItemStep(
        "pretrained_tokenizer", "text", fit_target_tokenizer,
        encode_target,
        {"model": "既製のモデルの名前 (Hugging Face の名前)",
         "revision": "リビジョン (ブランチ、タグ、コミットのハッシュ。既定は main)",
         "length": "トークン列の長さ (既定 128)"},
        "既製のモデルの tokenizer で、正解の文を番号の並びと注意のマスクの 2 行"
        "の配列にする (特別な番号を含め、長い文は切らない)",
        fit_all=True, required=("model",)
    ),
}
