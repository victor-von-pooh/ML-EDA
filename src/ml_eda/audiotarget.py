"""
音声の正解. 音声のフォルダの正解の表 (metadata.csv) が指す正解の音声を
読み, 正解の手順 align_audio で入力と同じ形の (チャンネル, サンプル数) の
配列にする (雑音の除去のように, 入力も正解も音声の課題のため)
"""
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np

from ml_eda.audioprep import audio_array, fix_length, mix_channels, resample
from ml_eda.itemprep import stack_items
from ml_eda.names import quoted_step

# 正解の音声を入力にそろえる正解の手順の名前
ALIGN_STEP = "align_audio"

# 正解の音声にもかける, 1 件ごとの前処理のうち音声を変える手順 (3 つが
# 全てそろったレシピだけで使い, 1 件ごとの前処理に書いた順にかける)
ALIGN_OPS = ("resample", "mix_channels", "fix_length")

# 手順の名前から, 音声を変える関数
ALIGN_FUNCTIONS = {
    "resample": resample, "mix_channels": mix_channels,
    "fix_length": fix_length,
}

# 正解の音声と一緒に使えない 1 件ごとの前処理 (入力が波形でなくなるため)
ALIGN_CONFLICTS = ("pretrained_feature_extractor",)

# 正解の配列のファイルの名前 (分割ごと. 正解の文の手順と同じ)
TARGET_FILE = "{split}_target"

# 正解の配列を書く分割 (正解の無い unlabeled にはかけない)
TARGET_SPLITS = ("train", "valid", "test")


def align_steps(item_steps: list) -> list[dict]:
    """
    1 件ごとの前処理から, 正解の音声にもかける手順を取り出す関数

    Parameters
    ----------
    item_steps: list
        1 件ごとの前処理の並び

    Returns
    ----------
    steps: list[dict]
        resample, mix_channels, fix_length の手順 (前処理の順のまま)
    """
    # 音声を変える手順だけ (書いた順のまま)
    steps = [
        dict(spec) for spec in item_steps
        if isinstance(spec, dict) and spec.get("op") in ALIGN_OPS
    ]

    return steps


def check_align_step(kind: str, item_steps: list) -> None:
    """
    正解の音声を入力にそろえる手順を, 中身を読まずに種類と 1 件ごとの
    前処理で確かめる関数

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
        音声でない場合, 音声を変える 3 つの手順のどれかが無い場合と,
        学習済みのモデルの特徴の抽出がある場合
    """
    # 音声だけ. 正解は入力と同じ波形の形にするので, 3 つの手順で決まる
    # 形と, 波形のままの入力が前提
    if kind != "audio":
        raise ValueError(
            f"{quoted_step(ALIGN_STEP)}は、音声のデータだけで使えます。"
        )
    ops = [spec.get("op") for spec in item_steps if isinstance(spec, dict)]
    absent = [op for op in ALIGN_OPS if op not in ops]
    if absent:
        names = "、".join(quoted_step(op) for op in absent)
        raise ValueError(
            f"{quoted_step(ALIGN_STEP)}は、正解の音声を入力と同じ形にする"
            f"ために、1 件ごとの前処理の{names}を使います。1 件ごとの前処理に"
            "置いてください。"
        )
    conflicts = [op for op in ALIGN_CONFLICTS if op in ops]
    if conflicts:
        raise ValueError(
            f"{quoted_step(ALIGN_STEP)}は、{quoted_step(conflicts[0])}と一緒に"
            "使えません (入力が波形でなくなり、正解の音声と同じ形にならない"
            f"ため)。1 件ごとの前処理から{quoted_step(conflicts[0])}を除いて"
            "ください。"
        )


def align_target_audio(
    audio: Union[str, Path, dict], item_steps: list
) -> np.ndarray:
    """
    正解の音声の 1 件を, 1 件ごとの前処理と同じ値で入力と同じ形にする
    関数

    Parameters
    ----------
    audio: Union[str, Path, dict]
        正解の音声のファイルの場所か, read_audio の辞書
    item_steps: list
        レシピの 1 件ごとの前処理の並び (resample, mix_channels,
        fix_length の値を使う)

    Returns
    ----------
    array: np.ndarray
        (チャンネル, サンプル数) の float32 の配列 (入力の 1 件と同じ形)

    Raises
    ----------
    ValueError
        音声を変える 3 つの手順のどれかが無い場合と, 学習済みのモデルの特徴の
        抽出がある場合
    """
    # 手順の値は 1 件ごとの前処理のもの (書き出しと推論の正解を同じ処理に
    # するため)
    check_align_step("audio", item_steps)
    if isinstance(audio, (str, Path)):
        from ml_eda.audio import read_audio

        audio = read_audio(Path(audio))
    for spec in align_steps(item_steps):
        params = {k: v for k, v in spec.items() if k not in ("op", "state")}
        audio = ALIGN_FUNCTIONS[spec["op"]](audio, params, {})
    array = audio_array(audio)

    return array


def apply_align(audio: Any, params: dict, state: dict) -> np.ndarray:
    """
    正解の音声の 1 件を, params の item_steps で入力と同じ形にする関数

    正解の手順の登録簿の形に合わせた関数. レシピの手順は引数を持たないので,
    書き出しはこの関数を使わず, run_align_step が 1 件ごとの前処理を渡して
    そろえる

    Parameters
    ----------
    audio: Any
        正解の音声のファイルの場所か, read_audio の辞書
    params: dict
        item_steps (レシピの 1 件ごとの前処理の並び)
    state: dict
        使わない

    Returns
    ----------
    array: np.ndarray
        (チャンネル, サンプル数) の float32 の配列
    """
    # 手順の値は 1 件ごとの前処理のもの (この手順は引数を持たない)
    array = align_target_audio(audio, list(params.get("item_steps") or []))

    return array


def target_places(frames: dict, target: str) -> dict:
    """
    分割ごとの, 正解の音声の読むディレクトリからの場所を返す関数

    Parameters
    ----------
    frames: dict
        分割の名前から分割の表 (目的変数の列を持つ)
    target: str
        目的変数の列 (正解の音声の場所)

    Returns
    ----------
    places: dict
        学習用, 検証用, テスト用の分割の名前から場所の並び (正解の無い
        unlabeled は除く)

    Raises
    ----------
    ValueError
        音声の場所でない値 (欠損, 音声の拡張子で終わらない文字) がある場合
    """
    # 正解の音声の列は, 正解の表が指す音声を読み込みが場所にそろえた列
    from ml_eda.audio import AUDIO_EXTENSIONS
    from ml_eda.frames import frame_file
    from ml_eda.media import METADATA_TABLE

    places = {
        name: list(frames[name][target])
        for name in TARGET_SPLITS if name in frames
    }
    wrong = [
        value for values in places.values() for value in values
        if not isinstance(value, str)
        or frame_file(Path(value)).suffix.lower() not in AUDIO_EXTENSIONS
    ]
    if wrong:
        raise ValueError(
            f"目的変数の列 {target} は、正解の音声の場所の列ではありません。"
            f"正解の表 {METADATA_TABLE} の列に、選んだフォルダからの正解の"
            "音声の場所 (clean/0001.wav など) を書き、その列を目的変数に"
            "してください。"
        )

    return places


def read_target_audio(
    reader: Callable[[str], Any], place: str, item_steps: list
) -> np.ndarray:
    """
    1 件の正解の音声を読み, 入力と同じ形にする関数

    Parameters
    ----------
    reader: Callable[[str], Any]
        読むディレクトリからの場所で音声を読む関数
    place: str
        読むディレクトリからの正解の音声の場所
    item_steps: list
        1 件ごとの前処理 (音声を変える手順の値を読む)

    Returns
    ----------
    array: np.ndarray
        (チャンネル, サンプル数) の float32 の配列

    Raises
    ----------
    ValueError
        正解の音声を読めないか, 入力と同じ形にそろえられない場合
    """
    # 読めない音声とそろえられない音声には, 場所と理由を添えたエラー
    from ml_eda.loaders import error_reason

    try:
        array = align_target_audio(reader(place), item_steps)
    except (ValueError, OSError, ImportError) as error:
        raise ValueError(
            f"正解の音声 {place} を読めません "
            f"({error_reason(error).removesuffix('。')})。"
        ) from error

    return array


def run_align_step(
    frames: dict, target: str, step: dict, item_steps: list,
    reader: Optional[Callable[[str], Any]], out_dir: Optional[Any] = None
) -> dict:
    """
    分割ごとに正解の音声を読み, 入力と同じ形にそろえた正解の配列を作る
    関数

    Parameters
    ----------
    frames: dict
        分割の名前から分割の表 (目的変数の列を持つ)
    target: str
        目的変数の列 (正解の音声の場所)
    step: dict
        正解の音声を入力にそろえる手順 (空の state を書き込む)
    item_steps: list
        1 件ごとの前処理 (音声を変える手順の値を読む)
    reader: Optional[Callable[[str], Any]]
        読むディレクトリからの場所で音声を読む関数 (読み込みの
        Data.file_loader)
    out_dir: Optional[Any] = None
        配列を書くディレクトリ (Path). 指定すると分割ごとのファイルに書く

    Returns
    ----------
    arrays: dict
        分割の名前から (件数, チャンネル, サンプル数) の float32 の配列

    Raises
    ----------
    ValueError
        file_loader の無いデータの場合, 目的変数が正解の音声の列でない
        場合と, 正解の音声を読めない場合
    """
    # 当てはめる値は無し (手順の値は 1 件ごとの前処理のもの)
    if reader is None:
        raise ValueError(
            "このデータからは正解の音声を読めません。音声のフォルダを"
            "読み込み直してください。"
        )
    places = target_places(frames, target)
    step["state"] = {}

    # 件ごとにそろえた配列の積み上げ
    arrays = {
        name: stack_items(
            (read_target_audio(reader, place, item_steps)
             for place in values),
            len(values), out_dir, TARGET_FILE.format(split=name)
        )
        for name, values in places.items()
    }

    return arrays
