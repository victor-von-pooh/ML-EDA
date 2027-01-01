"""
正解の手順 (レシピの target_steps). 目的変数の列を学習の正解の配列にする.
正解の文の手順 (pretrained_tokenizer) は, 列の文を学習済みのモデルの tokenizer
で番号の並びにする (文を出すモデルの学習の正解にするため). 区間の正解の手順
(segment_frames) は ml_eda.segments に, 正解の音声を入力にそろえる手順
(align_audio) は ml_eda.audiotarget に, 正解の配列をそろえる手順
(align_array) は ml_eda.arraytarget に置く
"""
import copy
import logging
from importlib import import_module
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ml_eda.arraytarget import (
    ARRAY_STEP, apply_align_array, check_array_step, run_array_step
)
from ml_eda.audiotarget import (
    ALIGN_STEP, apply_align, check_align_step, run_align_step, target_places
)
from ml_eda.coarsen import COARSE_STEP
from ml_eda.itemprep import ItemStep, stack_items
from ml_eda.names import quoted_step
from ml_eda.segments import (
    SEGMENT_STEP, check_segment_step, encode_segments, fit_segment_frames,
    parse_segments, segment_array, segment_seconds, unseen_labels
)

# 正解の文の手順を書ける種類 (中身の配列を入力にするもの)
TARGET_KINDS = ("image", "text", "pointcloud", "audio")

# 正解の手順ごとの, 書けるデータの種類 (区間は音声の時間の区間)
TARGET_STEP_KINDS = {
    "pretrained_tokenizer": TARGET_KINDS,
    SEGMENT_STEP: ("audio",),
    ALIGN_STEP: ("audio",),
    ARRAY_STEP: ("array",),
}

# 正解の配列を書く分割 (正解の無い unlabeled にはかけない)
TARGET_SPLITS = ("train", "valid", "test")

# 開発者向けのログ (読めなかった元の例外を残す)
LOGGER = logging.getLogger(__name__)

# 言語と課題の番号を付けた tokenizer (モデル, 版, 言語, 課題ごと. 4 つまで)
PREFIXED_CACHE: dict = {}

# モデルの設定から読んだ値 (モデルと版ごと. 正解の並びの長さの上限,
# 始まりの番号, 終わりの番号, 戻し方)
CONFIG_CACHE: dict = {}

# 番号の並びを文に戻すしかた. autoregressive は 1 語ずつ生成するモデル
# (Whisper など), ctc は入力の刻みごとに番号を出すモデル (wav2vec2 の
# ForCTC など)
DECODINGS = ("autoregressive", "ctc")

# 学習用の正解の文の番号のうち, 語彙に無い番号 (unk_token_id) の割合の
# 上限. 超えると止める (語彙の大文字と小文字や言語が合わないモデルのため)
UNKNOWN_LIMIT = 0.1

# 正解の配列の, 分割ごとのファイルの名前の頭 (stack_items が _items.npy を
# 足す)
TARGET_FILE = "{split}_target"


def fit_target_tokenizer(texts: list, params: dict) -> dict:
    """
    学習済みのモデルの tokenizer を読み込み, 正解の文を番号にするのに要る値を
    学習用の文から求める関数

    Parameters
    ----------
    texts: list
        学習用の正解の文
    params: dict
        model (モデルの名前), revision (省けば既定), length (並びの長さ,
        既定 128), language と task (先頭に付ける言語と課題の番号. 省けば
        tokenizer の既定)

    Returns
    ----------
    state: dict
        model, revision (分かればコミットのハッシュに固定したもの),
        transformers (当てはめたときの版), length, pad (詰め物の番号.
        tokenizer が持たなければ終わりの番号), eos
        (終わりの番号. 無いか ctc なら None), end (並びの後ろに足す終わりの番号.
        tokenizer が終わりの番号を付けるか, 終わりの番号が無ければ None),
        start (モデルの設定から並びの頭に足す始まりの番号. tokenizer が
        先頭の番号を付けるなら None), prefix (全ての件の先頭に共通する特別な
        番号の並び), vocabulary (語彙の数), decoding (戻し方. DECODINGS
        のどれか), blank (CTC の空白の番号. ctc なら pad と同じ, そうで
        なければ None). ctc のときは end と start を足さない (None)

    Raises
    ----------
    ValueError
        transformers が無い, tokenizer を読めない, 言語か課題を受け付けない,
        詰め物の番号も終わりの番号も無い, ctc なのに詰め物の番号が無い,
        並びの長さがモデルの上限を超える, 語彙に無い番号が多すぎる場合
    """
    # 読み込み (配布元のコードは動かさない) と, 長さをそろえられるかの確認
    from ml_eda.textunits import pinned_revision

    model = str(params["model"])
    revision = params.get("revision")
    revision = None if revision is None else str(revision)
    tokenizer = target_tokenizer(model, revision, params)
    decoding = target_decoding(model, revision)
    ctc = decoding == "ctc"

    # 詰め物の番号. 持たない tokenizer (GPT-2) は終わりの番号で代える
    # (詰め物と終わりはマスクで見分けるため). CTC は並びに終わりが無く,
    # 詰め物の番号が空白を兼ねるので代えない
    eos, end = (None, None) if ctc else target_end(tokenizer, model, revision)
    pad = tokenizer.pad_token_id
    if ctc and pad is None:
        raise ValueError(
            f"学習済みのモデル {model} は CTC で文を出しますが、tokenizer が"
            "パディングトークン (pad_token) を持たないので、CTC の空白の"
            "番号が分かりません。パディングトークンを持つ学習済みのモデルを"
            "選んでください。"
        )
    pad = eos if pad is None else int(pad)
    if pad is None:
        raise ValueError(
            "この tokenizer はパディングトークン (pad_token) も終わりの番号も"
            "持たないので、正解の文の長さをそろえられません。パディング"
            "トークンを持つ学習済みのモデルを選んでください。"
        )
    message = too_unknown(tokenizer, texts, model)
    if message is not None:
        raise ValueError(message)
    length = int(params.get("length", 128))
    limit = target_limit(tokenizer, model, revision)
    if limit is not None and length > limit:
        raise ValueError(
            f"正解の文のトークン列の長さ {length} が、学習済みのモデルの上限 "
            f"{limit} を超えています。正解の文の"
            f"{quoted_step('pretrained_tokenizer')}の「並びの長さ」を {limit} "
            "以下にしてください。"
        )

    # 全ての件の先頭に付く特別な番号 (生成の始まりに使う) と, 当てはめた
    # ときの transformers の版. CTC は生成をしないので始まりの番号を足さない
    start = None if ctc else target_start(tokenizer, model, revision)
    prefix = target_prefix(tokenizer, texts, start)
    state = {
        "model": model, "revision": pinned_revision(model, revision),
        "transformers": str(import_module("transformers").__version__),
        "length": length,
        "pad": pad, "eos": eos, "end": end,
        "start": start, "prefix": prefix,
        "vocabulary": int(len(tokenizer)),
        "language": params.get("language"), "task": params.get("task"),
        "decoding": decoding, "blank": pad if ctc else None,
    }

    return state


def too_unknown(tokenizer: Any, texts: list, model: str) -> Optional[str]:
    """
    学習用の正解の文の番号のうち, 語彙に無い番号の割合が上限を超えれば,
    直し方の文を返す関数

    Parameters
    ----------
    tokenizer: Any
        transformers の tokenizer
    texts: list
        学習用の正解の文 (欠損は数えない)
    model: str
        モデルの名前 (文に出す)

    Returns
    ----------
    message: Optional[str]
        特別な番号を付けずに番号にした全ての番号のうち, unk_token_id の
        割合が UNKNOWN_LIMIT を超えれば, 割合と直し方の文. 超えないか,
        unk_token_id が無いか, 番号が 1 つも無ければ None
    """
    # 文ごとではなく全ての番号で数える (短い文 1 つの知らない記号で
    # 止めないため). 特別な番号は付けない (文の長さで割合が変わらないため)
    unknown = getattr(tokenizer, "unk_token_id", None)
    if unknown is None:
        return None
    total = 0
    count = 0
    for text in texts:
        if pd.isna(text):
            continue
        ids = tokenizer(text_target=str(text),
                        add_special_tokens=False)["input_ids"]
        total += len(ids)
        count += sum(1 for number in ids if int(number) == int(unknown))
    if not total or count / total <= UNKNOWN_LIMIT:
        return None
    local = Path(model).expanduser()
    shown = local.name if local.is_absolute() or local.is_dir() else model
    message = (
        f"学習用の正解の文のトークンのうち {count / total:.0%} ({count} / "
        f"{total}) が、学習済みのモデル {shown} の語彙に無い文字 (未知の"
        "トークン) になりました。このまま学習すると、その文字を出せない"
        "モデルになります。英語の wav2vec2 のように語彙が大文字だけの"
        "モデルなら、正解の表の文を大文字にそろえてください。そうでなければ、"
        "正解の文と同じ言語と文字で学習した学習済みのモデルを選んでください。"
    )

    return message


def target_prefix(
    tokenizer: Any, texts: list, start: Optional[int] = None
) -> list[int]:
    """
    全ての件の先頭に付く特別な番号の並びを決める関数

    Parameters
    ----------
    tokenizer: Any
        transformers の tokenizer
    texts: list
        学習用の正解の文
    start: Optional[int] = None
        並びの頭に足す始まりの番号 (target_start の値)

    Returns
    ----------
    prefix: list[int]
        tokenizer が prefix_tokens を持てばその並び, 持たなければ空の文と
        学習用の文の共通の先頭の特別な番号. どちらも終わりの番号 (eos と
        sep) の前まで. start があれば, その前に start を足したもの
    """
    # 先頭の番号を tokenizer が決めるもの (Whisper) はそのまま使う. 持たない
    # ものは空の文も比べる. 件が少なくても, 文に書いた特別な番号を先頭と
    # 取り違えないため
    if hasattr(tokenizer, "prefix_tokens"):
        prefix = [int(number) for number in tokenizer.prefix_tokens]
    else:
        special = special_ids(tokenizer)
        prefix = common_prefix(
            [token_ids(tokenizer, text) for text in ["", *texts]], special
        )

    # 終わりの番号は先頭に入れない (全て空の文の場合など)
    ends = [getattr(tokenizer, name, None)
            for name in ("eos_token_id", "sep_token_id")]
    for end in (int(number) for number in ends if number is not None):
        if end in prefix:
            prefix = prefix[:prefix.index(end)]

    # 始まりの番号は token_ids が頭に足すので, 終わりと同じ番号でも残す
    if start is not None:
        prefix = [int(start), *prefix]

    return prefix


def special_ids(tokenizer: Any) -> set:
    """
    文の中にあれば止める特別な番号を返す関数

    Parameters
    ----------
    tokenizer: Any
        transformers の tokenizer

    Returns
    ----------
    special: set
        all_special_ids から語の区切りの番号 (word_delimiter_token_id) を
        除いたもの
    """
    # CTC の tokenizer (Wav2Vec2CTCTokenizer) は文の空白を語の区切りの番号
    # | にし, それを特別な番号にも数える. 空白のある文を止めないよう除く
    special = {int(number) for number in tokenizer.all_special_ids}
    delimiter = getattr(tokenizer, "word_delimiter_token_id", None)
    if delimiter is not None:
        special.discard(int(delimiter))

    return special


def target_start(
    tokenizer: Any, model: str, revision: Optional[str]
) -> Optional[int]:
    """
    tokenizer が先頭の番号を付けないときに, モデルの設定から始まりの番号を
    返す関数 (T5 や Marian のため)

    Parameters
    ----------
    tokenizer: Any
        transformers の tokenizer (言語と課題を付けたものを含む)
    model: str
        モデルの名前
    revision: Optional[str]
        版

    Returns
    ----------
    start: Optional[int]
        tokenizer が先頭の番号を付けず, モデルの設定に
        decoder_start_token_id があればその値. tokenizer が先頭の番号を
        付けるか, 設定に値が無ければ None
    """
    # 先頭の番号を付ける tokenizer (Whisper の言語と課題, BART の <s>) は
    # そのまま使う. 付けない tokenizer (T5, Marian) は, 生成の始まりの番号を
    # モデルの設定だけが持つ
    if target_prefix(tokenizer, []):
        return None
    start = model_config(model, revision)[0].get("start")

    return start


def target_end(
    tokenizer: Any, model: str, revision: Optional[str]
) -> tuple[Optional[int], Optional[int]]:
    """
    終わりの番号と, tokenizer が文の後ろに終わりの番号を付けないときに
    並びの後ろへ足す番号を返す関数 (GPT-2 や BERT の形の文を出す側のため)

    Parameters
    ----------
    tokenizer: Any
        transformers の tokenizer (言語と課題を付けたものを含む)
    model: str
        モデルの名前
    revision: Optional[str]
        版

    Returns
    ----------
    ends: tuple[Optional[int], Optional[int]]
        終わりの番号 (eos) と, 並びの後ろに足す番号 (end). 候補は
        tokenizer の eos_token_id, sep_token_id, モデルの設定の
        eos_token_id の順. tokenizer が文の後ろに候補のどれかを付けるなら,
        付けた番号を eos にし, end は None. 付けないなら, 先の候補を eos
        にし, end も同じ番号. 候補が無ければどちらも None
    """
    # 候補 (BERT は eos_token_id を持たず [SEP] で終わる. GPT-2 の
    # tokenizer は終わりの番号を付けない)
    candidates = [
        int(number) for number in (
            getattr(tokenizer, "eos_token_id", None),
            getattr(tokenizer, "sep_token_id", None),
            model_config(model, revision)[0].get("eos"),
        ) if number is not None
    ]
    if not candidates:
        return None, None

    # 1 文字の文の, 特別な番号を付けた並びと付けない並びの比べ (付け方は
    # 文によらないため. 知らない語の番号が終わりと同じ tokenizer で,
    # 文の最後の番号を後ろに付けた番号と取り違えないため)
    probe = token_ids(tokenizer, "a")
    plain = [int(number) for number in tokenizer(
        text_target="a", add_special_tokens=False
    )["input_ids"]]
    body = probe[:-1]
    if probe and probe[-1] in candidates and (
        not plain or body[len(body) - len(plain):] == plain
    ):
        return probe[-1], None
    ends = (candidates[0], candidates[0])

    return ends


def target_suffix(
    tokenizer: Any, prefix: list[int], start: Optional[int] = None,
    end: Optional[int] = None
) -> list[int]:
    """
    tokenizer が文の後ろに付ける特別な番号の並びを返す関数

    Parameters
    ----------
    tokenizer: Any
        transformers の tokenizer
    prefix: list[int]
        先頭の番号
    start: Optional[int] = None
        並びの頭に足す始まりの番号
    end: Optional[int] = None
        並びの後ろに足す終わりの番号

    Returns
    ----------
    suffix: list[int]
        空の文を番号にした並びから先頭を除いた残り (Whisper は終わりの番号,
        BERT は [SEP]). 先頭が空なら空の文の並びの全て (後ろに 2 つ以上の
        番号を付ける tokenizer のため), 先頭が合わなければ最後の 1 つ
    """
    # 空の文は先頭と後ろの番号だけになる
    empty = token_ids(tokenizer, "", start, end)
    if empty[:len(prefix)] == prefix:
        suffix = empty[len(prefix):]
    else:
        suffix = empty[-1:]

    return suffix


def without_suffix(ids: list[int], suffix: list[int]) -> list[int]:
    """
    番号の並びの後ろの決まった番号を除く関数

    Parameters
    ----------
    ids: list[int]
        番号の並び
    suffix: list[int]
        後ろの決まった番号

    Returns
    ----------
    body: list[int]
        後ろが suffix なら除いた並び, 違えばそのまま
    """
    # 後ろが合うときだけ
    body = ids[:len(ids) - len(suffix)] if suffix and (
        ids[len(ids) - len(suffix):] == suffix
    ) else ids

    return body


def misplaced(
    tokenizer: Any, found: dict, prefix: list[int],
    start: Optional[int] = None, end: Optional[int] = None
) -> Optional[str]:
    """
    先頭が当てはめたときと違う文と, 文の途中に特別な番号が入った文があれば,
    直し方の文を返す関数

    Parameters
    ----------
    tokenizer: Any
        transformers の tokenizer
    found: dict
        分割の名前から, その分割の番号の並びの並び
    prefix: list[int]
        当てはめた先頭の番号
    start: Optional[int] = None
        並びの頭に足した始まりの番号
    end: Optional[int] = None
        並びの後ろに足した終わりの番号

    Returns
    ----------
    message: Optional[str]
        件数と例と直し方の文 (どちらも無ければ None)
    """
    # 先頭と後ろの決まった番号を除いた所に, 特別な番号があるか (知らない
    # 語の番号は, 文に書いた特別な番号の文字ではなく語彙に無い文字から
    # できるので除く. ただし Whisper のように知らない語と終わりが同じ番号
    # なら, 終わりの番号を見逃さないよう除かない)
    special = special_ids(tokenizer)
    unknown = getattr(tokenizer, "unk_token_id", None)
    others = {
        getattr(tokenizer, name, None)
        for name in ("eos_token_id", "pad_token_id", "bos_token_id",
                     "sep_token_id", "cls_token_id")
    }
    if unknown is not None and unknown not in others:
        special.discard(unknown)
    suffix = target_suffix(tokenizer, prefix, start, end)
    shifted = 0
    tokens: list[int] = []
    count = 0
    for ids in (ids for sequences in found.values() for ids in sequences):
        if ids[:len(prefix)] != prefix:
            shifted += 1
            continue
        inside = [n for n in without_suffix(ids[len(prefix):], suffix)
                  if n in special]
        count += bool(inside)
        tokens.extend(n for n in inside if n not in tokens)
    if shifted:
        message = (
            f"正解の文のうち {shifted} 件で、番号の先頭が当てはめたときの先頭"
            "と違います。tokenizer のリビジョンか、言語と課題が当てはめた"
            "ときと同じかを確認してください。"
        )
        return message
    if not count:
        return None
    convert = getattr(tokenizer, "convert_ids_to_tokens", None)
    names = [
        str(convert(number)) if convert is not None else str(number)
        for number in tokens[:3]
    ]
    message = (
        f"正解の文のうち {count} 件に、tokenizer の特別な番号になる文字 "
        f"(例: {'、'.join(names)}) が入っています。文の途中に特別な番号が"
        "入ると、正しい文として学習できません。正解の表のその文から、その"
        "文字を取り除いてください。"
    )

    return message


def target_tokenizer(
    model: str, revision: Optional[str], params: dict
) -> Any:
    """
    正解の文に使う tokenizer を読み込み, 言語と課題を渡されれば先頭の番号を
    付ける関数

    Parameters
    ----------
    model: str
        モデルの名前
    revision: Optional[str]
        版 (None なら既定)
    params: dict
        手順の引数 (language と task を使う)

    Returns
    ----------
    tokenizer: Any
        transformers の tokenizer (言語と課題を付けたものは写し)

    Raises
    ----------
    ValueError
        tokenizer を読めない場合と, 言語か課題を受け付けない場合
    """
    # 言語と課題の無いときは, 入力の手順と同じ読み込みのまま
    from ml_eda.textunits import pretrained_tokenizer

    base = pretrained_tokenizer(model, revision)
    language, task = params.get("language"), params.get("task")
    if language is None and task is None:
        return base
    key = (model, revision, language, task)
    tokenizer = PREFIXED_CACHE.get(key)
    if tokenizer is not None:
        return tokenizer

    # 先頭の番号を付けられる tokenizer (Whisper) だけ. 読み込みのキャッシュ
    # を書き換えないよう写しに付け, 1 度番号にして受け付けるかを見る
    asked = "、".join(
        f"{label} {value}" for label, value in (("言語", language),
                                               ("課題", task))
        if value is not None
    )
    if not hasattr(base, "set_prefix_tokens"):
        raise ValueError(
            f"学習済みのモデルの tokenizer は、言語と課題の番号を付けられません "
            f"({asked})。正解の文の{quoted_step('pretrained_tokenizer')}の"
            "言語と課題を消すか、Whisper のように言語と課題を受け付けるモデルを"
            "選んでください。"
        )
    tokenizer = copy.deepcopy(base)
    try:
        tokenizer.set_prefix_tokens(language=language, task=task)
        tokenizer("")
    except Exception as error:
        LOGGER.warning("言語と課題を付けられません: %s", error)
        raise ValueError(
            f"学習済みのモデルの tokenizer が、{asked} を受け付けませんでした。"
            "言語は japanese や english のような英語の名前、課題は "
            "transcribe (書き起こし) か translate (英語への翻訳) にして"
            "ください。"
        ) from error
    if len(PREFIXED_CACHE) >= 4:
        PREFIXED_CACHE.pop(next(iter(PREFIXED_CACHE)))
    PREFIXED_CACHE[key] = tokenizer

    return tokenizer


def target_decoding(model: str, revision: Optional[str]) -> str:
    """
    学習済みのモデルの設定から, 番号の並びを文に戻すしかたを返す関数

    Parameters
    ----------
    model: str
        モデルの名前
    revision: Optional[str]
        版

    Returns
    ----------
    decoding: str
        モデルの設定の architectures に名前が ForCTC で終わるものがあれば
        ctc, 無いか設定を読めなければ autoregressive
    """
    # 後ろの段階 (学習と推論) はこの値だけを見る
    decoding = model_config(model, revision)[0].get(
        "decoding", "autoregressive"
    )

    return decoding


def target_limit(
    tokenizer: Any, model: str, revision: Optional[str]
) -> Optional[int]:
    """
    正解の並びの長さの上限を返す関数 (モデルの設定に max_target_positions
    があればその値, 無ければ tokenizer の上限)

    Parameters
    ----------
    tokenizer: Any
        transformers の tokenizer
    model: str
        モデルの名前
    revision: Optional[str]
        版

    Returns
    ----------
    limit: Optional[int]
        上限 (分からなければ None)
    """
    # 設定を読めないときは tokenizer の上限
    limit = model_config(model, revision)[0].get("limit")
    if limit is None:
        limit = model_limit(tokenizer)

    return limit


def model_config(
    model: str, revision: Optional[str]
) -> tuple[dict, bool]:
    """
    モデルの設定から, 正解の並びに使う値を読む関数

    Parameters
    ----------
    model: str
        モデルの名前
    revision: Optional[str]
        版

    Returns
    ----------
    config: tuple[dict, bool]
        limit (max_target_positions. 無ければ None), start
        (decoder_start_token_id. 無ければ None), eos (eos_token_id.
        無ければ None), decoding (config_decoding の値. 読めなければ
        autoregressive) の辞書と, 設定を読めたか
    """
    # 読めた設定は 1 度だけ読む. 読めない設定 (tokenizer だけを保存した
    # ディレクトリや, ネットワークの一時的な失敗など) は値を None にし,
    # 次に呼ぶときに読み直す (長く動くプロセスで, 一度の失敗を持ち越さない
    # ため)
    key = (model, revision)
    if key not in CONFIG_CACHE or not CONFIG_CACHE[key][1]:
        values: dict = {"limit": None, "start": None, "eos": None,
                        "decoding": "autoregressive"}
        readable = True
        try:
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(
                model, revision=revision, trust_remote_code=False
            )
            limit = getattr(config, "max_target_positions", None)
            if isinstance(limit, int) and limit > 0:
                values["limit"] = limit
            start = getattr(config, "decoder_start_token_id", None)
            if isinstance(start, int) and start >= 0:
                values["start"] = start
            values["eos"] = config_eos(config)
            values["decoding"] = config_decoding(config)
        except Exception as error:
            LOGGER.info("モデルの設定を読めません: %s", error)
            readable = False
        CONFIG_CACHE[key] = (values, readable)
    config = CONFIG_CACHE[key]

    return config


def config_eos(config: Any) -> Optional[int]:
    """
    モデルの設定から終わりの番号を返す関数

    Parameters
    ----------
    config: Any
        transformers のモデルの設定

    Returns
    ----------
    eos: Optional[int]
        設定の eos_token_id. 無ければ, 文を出す側の設定 (decoder) の
        eos_token_id (VisionEncoderDecoder のように 2 つのモデルを組んだ
        設定のため). どちらも無ければ None
    """
    # 組んだ設定の外側に値が無い場合の, 文を出す側の設定の値
    for part in (config, getattr(config, "decoder", None)):
        eos = getattr(part, "eos_token_id", None)
        if isinstance(eos, int) and not isinstance(eos, bool) and eos >= 0:
            return eos

    return None


def config_decoding(config: Any) -> str:
    """
    モデルの設定の architectures から, 番号の並びを文に戻すしかたを返す
    関数

    Parameters
    ----------
    config: Any
        transformers のモデルの設定

    Returns
    ----------
    decoding: str
        名前が ForCTC で終わるもの (Wav2Vec2ForCTC など) があれば ctc,
        無ければ autoregressive
    """
    # architectures は名前の並び. 無い設定もある
    names = getattr(config, "architectures", None) or []
    decoding = "ctc" if any(
        str(name).endswith("ForCTC") for name in names
    ) else "autoregressive"

    return decoding


def config_unreadable(model: str, revision: Optional[str]) -> bool:
    """
    正解の並びの長さの上限を決めるときに, モデルの設定を読めなかったかを
    返す関数

    Parameters
    ----------
    model: str
        モデルの名前
    revision: Optional[str]
        版

    Returns
    ----------
    unreadable: bool
        model_config が設定を読めなかったか (まだ読んでいなければ
        False)
    """
    # model_config が控えた読めたかの印
    unreadable = not CONFIG_CACHE.get((model, revision), ({}, True))[1]

    return unreadable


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


def token_ids(
    tokenizer: Any, text: Any, start: Optional[int] = None,
    end: Optional[int] = None
) -> list[int]:
    """
    正解の文 1 つを, tokenizer が付ける特別な番号を含めた番号の並びにする
    関数 (切らず, 詰め物も入れない)

    Parameters
    ----------
    tokenizer: Any
        transformers の tokenizer
    text: Any
        正解の文
    start: Optional[int] = None
        並びの頭に足す始まりの番号 (target_start の値)
    end: Optional[int] = None
        並びの後ろに足す終わりの番号 (target_end の値)

    Returns
    ----------
    ids: list[int]
        tokenizer が正解の文として返したままの番号の並び. start があれば
        その頭に start を, end があれば後ろに end を足したもの
    """
    # 特別な番号 (先頭の言語と課題, 最後の終わりなど) は tokenizer に任せる.
    # 正解の側の語彙を使うよう text_target で渡す (Marian は元と先で語彙が
    # 違うため)
    ids = [int(number)
           for number in tokenizer(text_target=str(text))["input_ids"]]
    if start is not None:
        ids = [int(start), *ids]
    if end is not None:
        ids = [*ids, int(end)]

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
        手順の引数 (language と task を使う)
    state: dict
        当てはめた値 (model, revision, length, pad, start, end, prefix,
        language, task. 言語と課題が無い古い値は params のもの. start と
        end が無い古い値は始まりと終わりの番号を足さない)

    Returns
    ----------
    pair: np.ndarray
        (2, length) の int64 の配列

    Raises
    ----------
    ValueError
        先頭が当てはめたときと違う文, 途中に特別な番号が入る文, 並びの長さを
        超える文の場合
    """
    # 当てはめたモデルと版の tokenizer で, 切らずに番号に
    model = str(state["model"])
    revision = state.get("revision")
    revision = None if revision is None else str(revision)
    chosen = {
        name: state[name] if name in state else params.get(name)
        for name in ("language", "task")
    }
    tokenizer = target_tokenizer(model, revision, chosen)
    start, end = state.get("start"), state.get("end")
    ids = token_ids(tokenizer, text, start, end)
    message = misplaced(
        tokenizer, {"one": [ids]}, list(state.get("prefix") or []), start,
        end
    ) or over_length(
        {"one": [ids]}, int(state["length"]),
        target_limit(tokenizer, model, revision)
    )
    if message is not None:
        raise ValueError(message)
    pair = padded_pair(ids, state)

    return pair


def check_target_steps(
    steps: list, kind: str, item_steps: Optional[list] = None
) -> None:
    """
    正解の手順を, 中身を読まずに種類と依存で確かめる関数

    Parameters
    ----------
    steps: list
        target_steps (load_recipe で形を確かめたもの)
    kind: str
        データの種類
    item_steps: Optional[list] = None
        1 件ごとの前処理 (区間の正解の手順が音声をそろえる秒数を, 正解の
        音声を入力にそろえる手順が音声を変える手順を読む)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        正解の文の手順では, 中身の無い種類 (表と時系列) の場合と
        transformers が無い場合. 区間の正解の手順では, 音声でない場合と,
        音声の長さをそろえる秒数が決まらない場合. 正解の音声を入力に
        そろえる手順では, 音声でない場合と, 1 件ごとの前処理で正解の形が
        決まらない場合. 正解の配列をそろえる手順では, 数値の配列でない
        場合
    """
    # 手順が無ければ何もしない. 正解の文の手順の他は transformers が
    # 要らない
    if not steps:
        return
    if steps[-1].get("op") == SEGMENT_STEP:
        check_segment_step(kind, item_steps or [])
        return
    if steps[-1].get("op") == ALIGN_STEP:
        check_align_step(kind, item_steps or [])
        return
    if steps[-1].get("op") == ARRAY_STEP:
        check_array_step(kind)
        return
    if kind not in TARGET_KINDS:
        # 対訳の表のように, 表の 1 列が入力の文なら, 文として読めば使える.
        # コードから使う人には設定の名前, 画面で使う人には欄の名前で案内する
        raise ValueError(
            "正解の文の手順は、画像、文、点群、音声のデータだけで使えます。"
            "表の中の文の列を入力にするなら、読み込みの設定の text_column "
            "(データの分析の画面では「読み方」) でその列を選んで、文のデータ"
            "として読んでください。"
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
            f"学習済みのモデルの上限 {limit} を超える文の件を、正解の表から除いて"
            "ください。"
        )
        return message
    message = head + (
        f"正解の文の{quoted_step('pretrained_tokenizer')}の「並びの長さ」を "
        f"{longest} 以上にしてください。"
    )

    return message


def check_target_values(frames: dict, target: str, steps: list) -> None:
    """
    正解の手順が読む目的変数の値を, 中身を読まずに確かめる関数

    Parameters
    ----------
    frames: dict
        分割の名前から分割の表 (目的変数の列を持つ)
    target: str
        目的変数の列
    steps: list
        target_steps

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        正解の音声を入力にそろえる手順で, 目的変数が正解の音声の場所の列で
        ない場合
    """
    # 今は正解の音声の場所だけ (画面の確認の段階で止めるため)
    if steps and steps[-1].get("op") == ALIGN_STEP:
        target_places(frames, target)


def run_target_steps(
    frames: dict, target: str, steps: list, out_dir: Optional[Any] = None,
    item_steps: Optional[list] = None, reader: Optional[Any] = None
) -> tuple[dict, list]:
    """
    正解の手順を学習用の正解で当てはめ, 分割ごとの正解の配列を作る関数

    Parameters
    ----------
    frames: dict
        分割の名前から分割の表 (目的変数の列を持つ)
    target: str
        目的変数の列 (正解の文, 区間の並び, 正解の音声の場所, 正解の配列の
        件の名前のどれか)
    steps: list
        target_steps (当てはめた値を state に書き込む)
    out_dir: Optional[Any] = None
        配列を書くディレクトリ (Path). 指定すると分割ごとのファイルに書く
    item_steps: Optional[list] = None
        1 件ごとの前処理 (区間の正解の手順が音声をそろえる秒数を, 正解の
        音声を入力にそろえる手順が音声を変える手順を読む)
    reader: Optional[Any] = None
        目的変数の列の値で正解の 1 件を読む関数 (正解の音声と正解の配列の
        手順が使う. 読み込みの Data.file_loader)

    Returns
    ----------
    arrays: dict
        分割の名前から正解の配列 (正解の文の手順は (件数, 2, 並びの長さ)
        の int64, 区間の正解の手順は (件数, 刻みの数, クラスの数) の
        uint8, 正解の音声を入力にそろえる手順は (件数, チャンネル, サンプル
        数) の float32, 正解の配列をそろえる手順は (件数, チャンネル,
        空間...) の float32 (複素数は complex64). 手順が無ければ空)
    findings: list
        正解の文の手順で, 言語と課題の番号を付けないことと, 上限をモデルの
        設定から読めなかったことの気付き

    Raises
    ----------
    ValueError
        tokenizer を読めない場合, 途中に特別な番号が入る文か並びの長さを
        超える文がある場合, 区間の正解の手順の当てはめか, 学習用に無い
        種類で止まる場合, 正解の音声か正解の配列を読めない場合
    """
    # 手順が無ければ何もしない. 正解の文の手順の他は別に作る
    arrays: dict = {}
    findings: list = []
    if not steps:
        return arrays, findings
    if steps[-1]["op"] == SEGMENT_STEP:
        arrays = run_segment_step(
            frames, target, steps[-1], item_steps or [], out_dir
        )
        return arrays, findings
    if steps[-1]["op"] == ALIGN_STEP:
        arrays = run_align_step(
            frames, target, steps[-1], item_steps or [], reader, out_dir
        )
        return arrays, findings
    if steps[-1]["op"] == ARRAY_STEP:
        arrays = run_array_step(
            frames, target, steps[-1], reader, out_dir, item_steps
        )
        return arrays, findings

    # 学習用の全ての文で当てはめ
    step = steps[-1]
    params = {k: v for k, v in step.items() if k not in ("op", "state")}
    texts = frames["train"][target].tolist() if "train" in frames else []
    state = fit_target_tokenizer(texts, params)
    step["state"] = state

    # 全ての分割を番号にしてから, 長さを超える文が無いことを確かめて積む
    tokenizer = target_tokenizer(state["model"], state["revision"], params)
    start, end = state["start"], state["end"]
    found = {
        name: [token_ids(tokenizer, text, start, end)
               for text in frames[name][target]]
        for name in TARGET_SPLITS if name in frames
    }
    limit = target_limit(tokenizer, state["model"], state["revision"])
    message = misplaced(
        tokenizer, found, state["prefix"], start, end
    ) or over_length(found, state["length"], limit)
    if message is not None:
        raise ValueError(message)
    for name, sequences in found.items():
        arrays[name] = stack_items(
            (padded_pair(ids, state) for ids in sequences), len(sequences),
            out_dir, TARGET_FILE.format(split=name)
        )
    findings = target_findings(tokenizer, state, target, limit)

    return arrays, findings


def run_segment_step(
    frames: dict, target: str, step: dict, item_steps: list,
    out_dir: Optional[Any] = None
) -> dict:
    """
    区間の正解の手順を学習用の区間で当てはめ, 分割ごとの刻みごとの
    クラスの配列を作る関数

    Parameters
    ----------
    frames: dict
        分割の名前から分割の表 (目的変数の列を持つ)
    target: str
        目的変数の列 (読み込みが作った区間の並びの列)
    step: dict
        区間の正解の手順 (当てはめた値を state に書き込む)
    item_steps: list
        1 件ごとの前処理 (音声をそろえる秒数を読む)
    out_dir: Optional[Any] = None
        配列を書くディレクトリ (Path). 指定すると分割ごとのファイルに書く

    Returns
    ----------
    arrays: dict
        分割の名前から (件数, 刻みの数, クラスの数) の uint8 の配列

    Raises
    ----------
    ValueError
        目的変数が区間の並びの列でない, 刻みの秒が 0 より大きい数でないか
        下限より細かい, 学習用に区間が無い, 検証用かテスト用に学習用に無い
        種類がある場合
    """
    # 全ての分割の区間を読んでから, 学習用で種類を決める (正解の無い
    # unlabeled にはかけない)
    found = {
        name: [parse_segments(value, target) for value in frames[name][target]]
        for name in TARGET_SPLITS if name in frames
    }
    params = {k: v for k, v in step.items() if k not in ("op", "state")}
    params["seconds"] = segment_seconds(item_steps)
    state = fit_segment_frames(found.get("train", []), params)
    message = unseen_labels(found, state["classes"])
    if message is not None:
        raise ValueError(message)
    step["state"] = state

    # 件ごとに刻みのクラスにして積む
    arrays = {
        name: stack_items(
            (segment_array(segments, state) for segments in values),
            len(values), out_dir, TARGET_FILE.format(split=name)
        )
        for name, values in found.items()
    }

    return arrays


def target_findings(
    tokenizer: Any, state: dict, target: str, limit: Optional[int]
) -> list:
    """
    正解の文の手順の気付きを作る関数

    Parameters
    ----------
    tokenizer: Any
        transformers の tokenizer
    state: dict
        当てはめた値
    target: str
        目的変数の列
    limit: Optional[int]
        並びの長さの上限

    Returns
    ----------
    findings: list
        言語と課題の番号を付けられる tokenizer でどちらも省いたときと,
        上限をモデルの設定から読めず tokenizer の値を使ったときの気付き
    """
    # 言語と課題の番号の無い形で微調整することになる (profile は読み込みの
    # 登録から targetprep を読むので, ここで読む)
    from ml_eda.profile import finding

    findings = []
    if hasattr(tokenizer, "set_prefix_tokens") and (
        state.get("language") is None and state.get("task") is None
    ):
        findings.append(finding(
            "warning", "no_language_prefix",
            f"モデル {state['model']} は言語と課題の番号を先頭に付けられ"
            "ますが、どちらも指定していないため付けずに番号にしました。"
            "そのまま微調整すると、推論で言語と課題を指定したときと形が"
            "合いません。正解の文の手順に language と task を書いてくだ"
            "さい。", [target]
        ))

    # 上限は tokenizer の値で確かめたので, モデルの本当の上限より長いかも
    if config_unreadable(state["model"], state["revision"]):
        known = "の上限は分かりません" if limit is None else (
            f"は tokenizer の上限 ({limit} トークン) で確かめました"
        )
        findings.append(finding(
            "info", "target_limit_unknown",
            f"モデル {state['model']} の設定を読めなかったので、正解の並び"
            f"の長さ{known}。モデルが受け付ける長さと合っているかを確かめ"
            "てください。", [target]
        ))

    return findings


# 正解の手順の登録簿 (正解の文の手順の引数は 1 件ごとの前処理の
# pretrained_tokenizer と同じ. 当てはめと配列にするのは run_target_steps が
# 全ての件をまとめて行う)
TARGET_STEPS: dict[str, ItemStep] = {
    "pretrained_tokenizer": ItemStep(
        "pretrained_tokenizer", "text", fit_target_tokenizer,
        encode_target,
        {"model": "学習済みのモデルの名前 (Hugging Face の名前)",
         "revision": "リビジョン (ブランチ、タグ、コミットのハッシュ。既定は main)",
         "length": "トークン列の長さ (既定 128)",
         "language": "先頭に付ける言語 (Whisper の japanese など。既定は"
                     "付けない)",
         "task": "先頭に付ける課題 (Whisper の transcribe か translate。"
                 "既定は付けない)"},
        "学習済みのモデルの tokenizer で、正解の文を番号の並びと注意のマスクの 2 行"
        "の配列にする (特別な番号を含め、長い文は切らない)",
        fit_all=True, required=("model",)
    ),
    SEGMENT_STEP: ItemStep(
        SEGMENT_STEP, "audio", fit_segment_frames, encode_segments,
        {"step": "刻みの秒 (0.005 以上。既定 0.02)"},
        "区間の表 (segments.csv) から読んだ区間を、決まった秒の刻みごとの"
        "クラスの 0 と 1 の並びにする (刻みの時間の半分以上が区間に入る"
        "クラスを 1 にする。刻みの数は、音声の長さをそろえる秒数を刻みの"
        "秒で割った数)",
        fit_all=True
    ),
    ALIGN_STEP: ItemStep(
        ALIGN_STEP, "audio", None, apply_align, {},
        "正解の表 (metadata.csv) が指す正解の音声を、1 件ごとの前処理の"
        "周波数、チャンネルの数、長さと同じ値でそろえ、入力と同じ形の波形に"
        "する (値は 1 件ごとの前処理から読み、この手順には書かない)"
    ),
    ARRAY_STEP: ItemStep(
        ARRAY_STEP, "array", None, apply_align_array, {},
        "正解の配列を、入力と同じ (チャンネル、空間) の軸の順の配列にする "
        f"(値は元の単位のまま)。1 件ごとの前処理に{quoted_step(COARSE_STEP)}"
        "があれば、正解も粗くする"
    ),
}


def describe_target_steps() -> list[dict]:
    """
    正解の手順の一覧を返す関数 (画面が手順を組む欄に使う)

    Parameters
    ----------
    None

    Returns
    ----------
    steps: list[dict]
        名前 (op), 書けるデータの種類 (kinds), 引数の説明 (params), 説明
        (description), 省けない引数 (required) の辞書の並び
    """
    # JSON にできる形に変換
    steps = [
        {
            "op": step.name, "kinds": list(TARGET_STEP_KINDS[step.name]),
            "params": dict(step.params), "description": step.description,
            "required": list(step.required),
        }
        for step in TARGET_STEPS.values()
    ]

    return steps


def suggest_target_length(texts: list, params: dict) -> dict:
    """
    正解の文を学習済みのモデルの tokenizer で番号にした長さから, 正解の文の
    手順の並びの長さを勧める関数

    長さを超える文は書き出しで止まるので, 最も長い文が収まる長さを勧める.
    数え方は書き出しと同じ (特別な番号を含め, 言語と課題の番号と, モデルの
    設定から足す始まりの番号と, tokenizer が付けないときに足す終わりの
    番号も付ける. CTC のモデルでは始まりと終わりの番号を足さない)

    Parameters
    ----------
    texts: list
        正解の文 (欠損は数えない)
    params: dict
        model, revision (省けば既定), language と task (省けば tokenizer の
        既定)

    Returns
    ----------
    suggested: dict
        count (数えた文の数), longest (最も長い文のトークンの数. 文が無け
        れば 0), limit (学習済みのモデルの上限. 分からなければ None), over
        (上限を超える文の数), length (勧める長さ. 最も長い文を 8 の倍数に
        切り上げ, 上限までに収めたもの. 1 以上)

    Raises
    ----------
    ValueError
        モデルの名前が無い, transformers が無い, tokenizer を読めない, 言語
        か課題を受け付けない場合
    """
    # 書き出しと同じ読み込み (配布元のコードは動かさない)
    from ml_eda.textunits import PRETRAINED_INSTALL, has_pretrained

    if not has_pretrained():
        raise ValueError(
            f"正解の文の{quoted_step('pretrained_tokenizer')}には transformers "
            f"が必要です ({PRETRAINED_INSTALL})。"
        )
    if not params.get("model"):
        raise ValueError(
            f"正解の文の{quoted_step('pretrained_tokenizer')}の「学習済みのモデル"
            "の名前」を入れてください。"
        )
    model = str(params["model"])
    revision = params.get("revision")
    revision = None if revision is None else str(revision)
    tokenizer = target_tokenizer(model, revision, params)
    limit = target_limit(tokenizer, model, revision)
    start, end = None, None
    if target_decoding(model, revision) != "ctc":
        start = target_start(tokenizer, model, revision)
        end = target_end(tokenizer, model, revision)[1]

    # 欠損 (正解の無い件) は書き出しで番号にしないので数えない
    sizes = [len(token_ids(tokenizer, text, start, end)) for text in texts
             if not pd.isna(text)]
    longest = max(sizes, default=0)
    over = sum(1 for size in sizes if limit is not None and size > limit)
    length = max(-(-longest // 8) * 8, 1)
    if limit is not None:
        length = min(length, limit)
    suggested = {"count": len(sizes), "longest": longest, "limit": limit,
                 "over": over, "length": length}

    return suggested
