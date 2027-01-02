import logging
import struct
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from ml_eda.data import Data
from ml_eda.frames import Part, frame_file, import_av, part_of
from ml_eda.loaders import (
    FOLLOW_LINKS_HELP, Loader, check_inside, error_reason, register_loader
)
from ml_eda.media import (
    EXAMPLES, FOLDERS_HELP, IMAGE_EXTENSIONS, IMAGE_LEVELS, METADATA_FILE,
    METADATA_KINDS, METADATA_TABLE, MAX_FILES, add_paired, attach_metadata,
    attach_splits, count_files, has_classes, link_base, list_files,
    metadata_findings, metadata_key, read_metadata, split_folder_findings
)
from ml_eda.names import OPTION_NAMES
from ml_eda.segments import (
    SEGMENTS_TABLE, attach_segments, read_segments, segments_findings
)

# 開発者向けのログ (読めなかった元の例外を残す)
LOGGER = logging.getLogger(__name__)

# 標準ライブラリと numpy で読む拡張子 (WAVE)
WAVE_EXTENSIONS = (".wav", ".wave")

# soundfile (libsndfile) で読む拡張子 (FLAC, MP3, Ogg, AIFF)
LIBRARY_EXTENSIONS = (".flac", ".mp3", ".ogg", ".opus", ".aif", ".aiff")

# PyAV (FFmpeg) で読む拡張子 (iTunes の曲やスマートフォンの録音)
CONTAINER_EXTENSIONS = (".m4a",)

# 音声の拡張子
AUDIO_EXTENSIONS = (
    WAVE_EXTENSIONS + LIBRARY_EXTENSIONS + CONTAINER_EXTENSIONS
)

# libsndfile の中身の形式 (subtype) ごとの形式と bit 数 (他は compressed)
SUBTYPES = {
    "PCM_S8": ("pcm", 8), "PCM_U8": ("pcm", 8), "PCM_16": ("pcm", 16),
    "PCM_24": ("pcm", 24), "PCM_32": ("pcm", 32), "FLOAT": ("float", 32),
    "DOUBLE": ("float", 64),
}

# MP3 を読める libsndfile のバージョン
MP3_LIBSNDFILE = (1, 1)

# 読み込みの設定 split_seconds の説明
SPLIT_HELP = (
    "録音を分ける長さ (秒。既定は空で、1 つの音声を 1 件にする)。10 なら、長い録音"
    "を 10 秒ごとの区間に分けて 1 件ずつにする。組の音声と正解の音声も同じ所で分け"
    "る。最後の余りは録音の終わりに合わせた区間にする"
)

# 読み込みの設定 split_overlap の説明
OVERLAP_HELP = (
    "録音を分けるときに、隣の区間と重ねる長さ (秒。既定は空で、重ねない)。学習したモ"
    "デルで新しい録音の答えをつなぐときに、区間の端の答えを使わずに済む"
)

# MP3 を途中から読むときに, 余分に手前から読むサンプルの数. 前の枠の続きに書かれた値
# があり, 飛んだ先の初めは正しく戻らない. 1 枠 (1,152 サンプル) 手前から読めば合うが, 余裕を見て 4 枠にする
LEAD_SAMPLES = 4 * 1152

# m4a を途中から読むときに, 余分に手前から読む秒. 隣の枠と重ねて音に戻すので, 飛ん
# だ先の初めは正しく戻らない. 高い音を後から足す形式 (HE-AAC v2) では 1.3 秒ほど続く
LEAD_SECONDS = 2.0

# m4a の始まりの時刻が, 先頭の余分な枠の長さとみなせる上限の秒. これより遅い始まり
# は, 動画と時刻を合わせるためのずれ
PRIMING_SECONDS = 0.5

# 形式の番号 (WAVE の fmt の欄)
PCM = 1
IEEE_FLOAT = 3
EXTENSIBLE = 0xFFFE

# 無音とする RMS (満点を 1 とした値. 約 -60 dBFS)
SILENT_RMS = 1e-3

# 音の割れとする標本の割合 (振幅の端は clip_level)
CLIPPED_SHARE = 0.01

# 長さのばらつきを気付きにする, 最も長いものと最も短いものの比
LENGTH_RATIO = 2.0

# 分析で 1 つの音声から読む長さ (秒. メモリを使いすぎないため)
ANALYSIS_SECONDS = 30.0


def wave_chunks(path: Path) -> dict:
    """
    WAVE のファイルの fmt と data の欄の位置と中身を読む関数

    Parameters
    ----------
    path: Path
        WAVE のファイル

    Returns
    ----------
    chunks: dict
        format (pcm か float), sample_rate, channels, bits, frames,
        offset (data の始まり), size (data のバイト数)

    Raises
    ----------
    ValueError
        WAVE でない場合と, 欄が無いか, 形式が読めないか, block align が
        足りない場合
    """
    # RIFF の頭と, 欄を順にたどる (data の中身は読まない)
    with open(path, "rb") as stream:
        head = stream.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise ValueError(f"{path.name} は WAVE (RIFF) ではありません。")
        fmt = None
        data = None
        while data is None:
            header = stream.read(8)
            if len(header) < 8:
                break
            name, size = header[:4], struct.unpack("<I", header[4:])[0]
            if name == b"fmt ":
                fmt = stream.read(size)
                stream.seek(size % 2, 1)
            elif name == b"data":
                data = (stream.tell(), size)
            else:
                stream.seek(size + size % 2, 1)
        file_size = stream.seek(0, 2)
    if fmt is None or len(fmt) < 16 or data is None:
        raise ValueError(f"{path.name} に fmt か data の欄がありません。")

    # 形式 (拡張の形式は中の形式の番号)
    tag, channels, rate, _, align, bits = struct.unpack("<HHIIHH", fmt[:16])
    if tag == EXTENSIBLE and len(fmt) >= 26:
        tag = struct.unpack("<H", fmt[24:26])[0]
    kinds = {PCM: "pcm", IEEE_FLOAT: "float"}
    if tag not in kinds:
        raise ValueError(
            f"{path.name} の形式 ({tag}) は読めません (PCM と浮動小数だけ)。"
        )
    if channels < 1 or rate < 1 or align < 1 or bits not in (8, 16, 24, 32):
        raise ValueError(f"{path.name} の fmt の値が正しくありません。")
    if kinds[tag] == "float" and bits != 32:
        raise ValueError(f"{path.name} の浮動小数は 32 bit だけ読めます。")
    if align < channels * (bits // 8):
        raise ValueError(
            f"{path.name} の block align ({align}) が、チャンネル × バイト数 "
            f"({channels * (bits // 8)}) より小さいです。"
        )

    # 書かれた大きさがファイルより長ければ, ある分だけ
    offset, size = data
    size = min(size, max(file_size - offset, 0))
    chunks = {
        "format": kinds[tag], "sample_rate": int(rate),
        "channels": int(channels), "bits": int(bits),
        "frames": int(size // align), "offset": int(offset),
        "size": int(size // align * align), "align": int(align),
    }

    return chunks


def soundfile_module() -> Any:
    """
    soundfile を読み込む関数

    Parameters
    ----------
    None

    Returns
    ----------
    module: Any
        soundfile のモジュール

    Raises
    ----------
    ImportError
        soundfile が無い場合
    """
    # 任意の依存 (WAVE の他の形式だけに要る)
    try:
        import soundfile as module
    except ImportError as error:
        raise ImportError(
            "WAVE の他の音声 (FLAC, MP3, Ogg, AIFF) を読むには soundfile が"
            "必要です (pip install soundfile か ml-eda[audio])。"
        ) from error

    return module


def library_chunks(path: Path) -> dict:
    """
    soundfile で読む音声のヘッダーを読む関数

    Parameters
    ----------
    path: Path
        音声のファイル (FLAC, MP3, Ogg, AIFF)

    Returns
    ----------
    chunks: dict
        format (pcm, float, compressed), sample_rate, channels, bits
        (compressed は None), frames

    Raises
    ----------
    ImportError
        soundfile が無い場合
    ValueError
        読めないファイルの場合, MP3 を読めない古い libsndfile の場合
    """
    # libsndfile のバージョン (MP3 は 1.1 から)
    module = soundfile_module()
    if path.suffix.lower() == ".mp3":
        version = str(module.__libsndfile_version__)
        numbers = tuple(
            int(part) for part in version.split(".")[:2] if part.isdigit()
        )
        if numbers < MP3_LIBSNDFILE or "MP3" not in (
            module.available_formats()
        ):
            raise ValueError(
                f"{path.name} の MP3 はこの libsndfile ({version}) では"
                "読めません (1.1 以上が必要です)。"
            )

    # ヘッダーと中身の形式 (libsndfile の英語の文はログだけに残す)
    try:
        info = module.info(str(path))
    except RuntimeError as error:
        LOGGER.warning("音声の形式を読めません: %s", error)
        raise ValueError(
            f"{path.name} を音声として読めません。壊れているか、"
            "読めない形式のファイルです。"
        ) from error
    if info.samplerate < 1 or info.channels < 1:
        raise ValueError(f"{path.name} の周波数かチャンネルが正しくありません。")
    form, bits = SUBTYPES.get(str(info.subtype), ("compressed", None))
    chunks = {
        "format": form, "sample_rate": int(info.samplerate),
        "channels": int(info.channels), "bits": bits,
        "frames": max(int(info.frames), 0),
    }

    return chunks


def container_module() -> Any:
    """
    m4a を読む PyAV を読み込む関数

    Parameters
    ----------
    None

    Returns
    ----------
    module: Any
        PyAV のモジュール

    Raises
    ----------
    ImportError
        PyAV が無い場合
    """
    try:
        module = import_av()
    except ImportError as error:
        raise ImportError(
            "m4a の音声を読むには PyAV が必要です (pip install av か "
            "ml-eda[audio])。"
        ) from error

    return module


def container_chunks(path: Path) -> dict:
    """
    PyAV で読む音声のヘッダーを読む関数

    Parameters
    ----------
    path: Path
        音声のファイル (m4a)

    Returns
    ----------
    chunks: dict
        format (compressed), sample_rate, channels, bits (None), frames (ヘッダ
        ーの長さ. 読んだ音より 1 枠まで長いことがある)

    Raises
    ----------
    ImportError
        PyAV が無い場合
    ValueError
        読めないファイルか, 音の入っていないファイルの場合
    """
    # 名前の「:」を通信の宛先と取り違えないように, 絶対パスで開く. PyAV の英語の文
    # はログだけに残す
    module = container_module()
    try:
        with module.open(str(path.absolute())) as container:
            stream = next(iter(container.streams.audio), None)
            if stream is None:
                raise ValueError(f"{path.name} に音が入っていません。")
            # 音の形式が分からないファイルでは, 読む部品が None になる
            codec = stream.codec_context
            if codec is None:
                raise ValueError(
                    f"{path.name} の音の形式が分からないので読めません。壊れてい"
                    "るか、読めない形式のファイルです。"
                )
            rate, channels = int(codec.sample_rate), int(codec.channels)

            # 書いてある長さは先頭の余分な枠を含み, 始まりのずれは含まない
            unit = stream.time_base
            length = float((stream.duration or 0) * unit)
            start = float((stream.start_time or 0) * unit)
            if start < PRIMING_SECONDS:
                length -= start
            frames = round(length * rate)
    except module.FFmpegError as error:
        LOGGER.warning("音声の形式を読めません: %s", error)
        raise ValueError(
            f"{path.name} を音声として読めません。壊れているか、"
            "読めない形式のファイルです。"
        ) from error
    if rate < 1 or channels < 1:
        raise ValueError(f"{path.name} の周波数かチャンネルが正しくありません。")
    chunks = {
        "format": "compressed", "sample_rate": rate, "channels": channels,
        "bits": None, "frames": max(frames, 0),
    }

    return chunks


def audio_chunks(path: Path) -> dict:
    """
    音声のファイルのヘッダーを, 拡張子に合う読み方で読む関数

    Parameters
    ----------
    path: Path
        音声のファイル

    Returns
    ----------
    chunks: dict
        format, sample_rate, channels, bits, frames (と WAVE の欄の位置. 区間を
        指す場所なら frames は区間の長さ)

    Raises
    ----------
    ImportError
        その形式を読む soundfile か PyAV が無い場合
    ValueError
        読めないファイルの場合
    """
    # 録音の区間はファイルのヘッダーの長さだけを替える
    part = part_of(path)
    if part is not None:
        chunks = audio_chunks(part.file)
        chunks["frames"] = part_span(part, chunks["sample_rate"])[1]
        return chunks

    # WAVE は標準ライブラリと numpy, m4a は PyAV, 他は soundfile
    suffix = path.suffix.lower()
    if suffix in LIBRARY_EXTENSIONS:
        chunks = library_chunks(path)
    elif suffix in CONTAINER_EXTENSIONS:
        chunks = container_chunks(path)
    else:
        chunks = wave_chunks(path)

    return chunks


def part_span(part: Part, rate: int) -> tuple[int, int]:
    """
    録音の区間の秒を, サンプルの番号に直す関数

    Parameters
    ----------
    part: Part
        録音の区間
    rate: int
        標本化の周波数

    Returns
    ----------
    span: tuple[int, int]
        始まりのサンプルの番号と, 長さ
    """
    first = round(part.start * rate)
    span = (first, max(round(part.end * rate) - first, 0))

    return span


def read_library(
    path: Path, chunks: dict, first: int, count: Optional[int]
) -> dict:
    """
    soundfile で読む音声 (FLAC, MP3, Ogg, AIFF) の音を読む関数

    Parameters
    ----------
    path: Path
        音声のファイル
    chunks: dict
        library_chunks のヘッダー
    first: int
        読み始めるサンプルの番号
    count: Optional[int]
        読む長さ (サンプルの数. None は最後まで)

    Returns
    ----------
    audio: dict
        samples ((標本の数, チャンネル) の float32) と sample_rate

    Raises
    ----------
    ImportError
        soundfile が無い場合
    ValueError
        読めないファイルの場合
    """
    # 読み始める所からの標本の組
    module = soundfile_module()
    first = min(first, chunks["frames"])
    lead = min(first, LEAD_SAMPLES if path.suffix.lower() == ".mp3" else 0)
    try:
        with module.SoundFile(str(path)) as stream:
            if first:
                stream.seek(first - lead)
            samples = stream.read(
                -1 if count is None else lead + count, dtype="float32",
                always_2d=True
            )[lead:]
    except RuntimeError as error:
        LOGGER.warning("音声の中身を読めません: %s", error)
        raise ValueError(
            f"{path.name} の音声を最後まで読めません。ファイルが途中で"
            "切れているか、壊れています。"
        ) from error
    audio = {
        "samples": np.ascontiguousarray(samples, dtype=np.float32),
        "sample_rate": chunks["sample_rate"],
    }

    return audio


def read_container(
    path: Path, chunks: dict, first: int, count: Optional[int]
) -> dict:
    """
    PyAV で読む音声 (m4a) の音を読む関数

    Parameters
    ----------
    path: Path
        音声のファイル
    chunks: dict
        container_chunks のヘッダー
    first: int
        読み始めるサンプルの番号
    count: Optional[int]
        読む長さ (サンプルの数. None は最後まで)

    Returns
    ----------
    audio: dict
        samples ((標本の数, チャンネル) の float32) と sample_rate

    Raises
    ----------
    ImportError
        PyAV が無い場合
    ValueError
        読めないファイルの場合
    """
    # 読み始める所の手前の枠から, 要る長さがそろうまで音に戻す. place は読んだ音
    # の先頭の, end は末尾の次のサンプルの番号
    module = container_module()
    rate, channels = chunks["sample_rate"], chunks["channels"]
    parts = [np.zeros((0, channels), np.float32)]
    place = end = None
    try:
        with module.open(str(path.absolute())) as container:
            stream = container.streams.audio[0]
            start, unit = stream.start_time or 0, stream.time_base
            back = first / rate - LEAD_SECONDS
            if back > 0:
                container.seek(start + int(back / unit), stream=stream)
            for frame in container.decode(stream):
                found = (frame.sample_rate, len(frame.layout.channels))
                if found != (rate, channels):
                    raise ValueError(
                        f"{path.name} は、書いてある形式 ({rate} Hz、{channels} "
                        f"チャンネル) と音の形式 ({found[0]} Hz、{found[1]} チャン"
                        "ネル) が違うので読めません。wav に変換してから選び直して"
                        "ください。"
                    )
                if end is None:
                    place = end = round(
                        float((frame.pts - start) * unit) * rate
                    )
                parts.append(frame_samples(frame))
                end += frame.samples
                if count is not None and end >= first + count:
                    break
    except module.FFmpegError as error:
        LOGGER.warning("音声の中身を読めません: %s", error)
        raise ValueError(
            f"{path.name} の音声を最後まで読めません。ファイルが途中で"
            "切れているか、壊れています。"
        ) from error

    # 余分に読んだ手前と後ろの除外
    samples = np.concatenate(parts)[max(first - (place or 0), 0):][:count]
    audio = {"samples": np.ascontiguousarray(samples), "sample_rate": rate}

    return audio


def frame_samples(frame: Any) -> np.ndarray:
    """
    PyAV で読んだ 1 枠の音を, 満点を 1 にそろえた値にする関数

    Parameters
    ----------
    frame: Any
        PyAV の AudioFrame

    Returns
    ----------
    samples: np.ndarray
        (標本の数, チャンネル) の float32
    """
    # チャンネルごとに分かれた形式は (チャンネル, 標本の数), 混ざった形式は 1 行
    values = frame.to_ndarray()
    values = (values.T if frame.format.is_planar
              else values.reshape(frame.samples, -1))
    samples = values.astype(np.float32)
    if np.issubdtype(values.dtype, np.integer):
        samples /= np.float32(1 << (8 * values.dtype.itemsize - 1))

    return samples


def read_audio(
    path: Union[str, Path], seconds: Optional[float] = None
) -> dict:
    """
    音声のファイルの音を読む関数

    Parameters
    ----------
    path: Union[str, Path]
        音声のファイル (WAVE の PCM と 32 bit の浮動小数. m4a は PyAV, 他は
        soundfile で). 録音の区間を指す場所 (`<音声>#t=<始まりの秒>,<終わりの
        秒>`) もよい
    seconds: Optional[float] = None
        先頭から読む長さ (秒. None は全て)

    Returns
    ----------
    audio: dict
        samples ((標本の数, チャンネル) の float32. 整数の形式は満点を 1 にそろ
        えた値) と sample_rate (1 秒の標本の数)

    Raises
    ----------
    ImportError
        その形式を読む soundfile か PyAV が無い場合
    ValueError
        読めない形式の場合
    """
    # 読む範囲 (録音の区間は途中から決まった長さだけ)
    place = Path(path)
    part, first, count = part_of(place), 0, None
    if part is not None:
        place = part.file
    chunks = audio_chunks(place)
    if part is not None:
        first, count = part_span(part, chunks["sample_rate"])
    if seconds is not None:
        most = max(int(seconds * chunks["sample_rate"]), 0)
        count = most if count is None else min(count, most)

    # 拡張子に合う読み方
    suffix = place.suffix.lower()
    if suffix in LIBRARY_EXTENSIONS:
        audio = read_library(place, chunks, first, count)
    elif suffix in CONTAINER_EXTENSIONS:
        audio = read_container(place, chunks, first, count)
    else:
        audio = read_wave(place, chunks, first, count)
    if part is not None and len(audio["samples"]) < count:
        # 録音の終わりより先は無音 (分ける長さより短い録音や, 少し短い組の相手)
        samples = np.zeros((count, audio["samples"].shape[1]), np.float32)
        samples[:len(audio["samples"])] = audio["samples"]
        audio["samples"] = samples

    return audio


def read_wave(
    path: Path, chunks: dict, first: int, count: Optional[int]
) -> dict:
    """
    WAVE のファイルの音を読む関数

    Parameters
    ----------
    path: Path
        WAVE のファイル
    chunks: dict
        wave_chunks のヘッダー
    first: int
        読み始めるサンプルの番号
    count: Optional[int]
        読む長さ (サンプルの数. None は最後まで)

    Returns
    ----------
    audio: dict
        samples ((標本の数, チャンネル) の float32) と sample_rate
    """
    # 読む標本の組の数だけのバイト
    first = min(first, chunks["frames"])
    rest = chunks["frames"] - first
    count = rest if count is None else min(count, rest)
    align = chunks["align"]
    with open(path, "rb") as stream:
        stream.seek(chunks["offset"] + first * align)
        raw = stream.read(count * align)
    count = len(raw) // align
    width = chunks["bits"] // 8
    channels = chunks["channels"]

    # 組の後ろの埋め草を除く (無ければコピーしない)
    packed = width * channels
    if align == packed:
        data = memoryview(raw)[:count * align]
    else:
        data = np.frombuffer(raw, dtype=np.uint8)[:count * align].reshape(
            count, align
        )[:, :packed].tobytes()

    # 型ごとに float32 の数にする (float64 を挟まない)
    if chunks["format"] == "float":
        values = np.frombuffer(data, dtype="<f4").astype(np.float32)
    elif width == 1:
        # 8 bit は符号なし (128 が 0)
        values = np.frombuffer(data, dtype=np.uint8).astype(np.float32)
        values -= np.float32(128.0)
        values /= np.float32(128.0)
    elif width == 3:
        # 24 bit は 3 バイトの符号付きを 4 バイトに広げる
        triple = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3)
        number = triple[:, 0].astype(np.int32)
        number |= triple[:, 1].astype(np.int32) << 8
        number |= triple[:, 2].astype(np.int32) << 16
        number[number >= 1 << 23] -= 1 << 24
        values = number.astype(np.float32)
        values /= np.float32(1 << 23)
    else:
        kind = {2: "<i2", 4: "<i4"}[width]
        values = np.frombuffer(data, dtype=kind).astype(np.float32)
        values /= np.float32(1 << (8 * width - 1))
    audio = {
        "samples": values.reshape(count, channels),
        "sample_rate": chunks["sample_rate"],
    }

    return audio


def sniff_audio(path: Path) -> float:
    """
    音声として読めるかの確率を返す関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    score: float
        確率
    """
    # 1 つの音声か, 音声が多いディレクトリ (読むライブラリが無くても拡張子で見る)
    if path.is_file():
        if path.suffix.lower() not in AUDIO_EXTENSIONS:
            return 0.0
        try:
            audio_chunks(path)
        except ImportError:
            return 0.6
        except (ValueError, OSError, struct.error):
            return 0.2
        return 0.8
    files = audio_files(path)
    every = count_files(path)
    if not files:
        return 0.0
    score = 0.9 if len(files) >= 0.5 * max(every, 1) else 0.4

    return score


def audio_files(path: Path, way: str = "class") -> list[Path]:
    """
    ディレクトリの下の音声を並べる関数

    Parameters
    ----------
    path: Path
        ディレクトリ
    way: str = "class"
        読み込みの設定 folders の値 (組として読むなら, クラスのフォルダの下に組
        のフォルダを置けるように深くまで探す)

    Returns
    ----------
    files: list[Path]
        名前の順の音声 (2 段下までに無ければもっと深い所も探す)
    """
    files = list_files(path, AUDIO_EXTENSIONS) if way == "class" else []
    files = files or list_files(path, AUDIO_EXTENSIONS, IMAGE_LEVELS)

    return files


def pointed_keys(table: pd.DataFrame, name: str) -> list[str]:
    """
    正解の表の 1 つの列の値を, 行ごとに正解の音声として指す場所にする関数

    Parameters
    ----------
    table: pd.DataFrame
        正解の表 (全ての列は文字)
    name: str
        列の名前

    Returns
    ----------
    keys: list[str]
        metadata_key でそろえた場所 (自分を指す値は正解の音声にしないので空の文
        字)
    """
    # file_name と同じ書き方でそろえてから比べる
    files = [metadata_key(value) for value in table[METADATA_FILE]]
    keys = [
        "" if key == own else key
        for key, own in zip(map(metadata_key, table[name]), files)
    ]

    return keys


def target_audio_columns(
    table: pd.DataFrame, kind: str = "audio"
) -> list[str]:
    """
    正解の表のうち, 正解の音声か, 組の相手の画像の場所を書いた列を返す関数

    Parameters
    ----------
    table: pd.DataFrame
        正解の表 (全ての列は文字)
    kind: str = "audio"
        読むデータの種類 (audio か image)

    Returns
    ----------
    columns: list[str]
        自分を指さない値があり, 空でない値が全てその種類の拡張子で終わる列
        (表の列の順)
    """
    # 読み込みが作る列と名前の重なる列は, 正解の表を読むときのエラーに任せる.
    # 画像の列 label は画像の場所ならラベルの表とみなさないので
    # (media.value_label), ここで見分ける
    made = {*METADATA_KINDS[kind]["made"],
            *(["label"] if kind == "audio" else [])}
    extensions = AUDIO_EXTENSIONS if kind == "audio" else IMAGE_EXTENSIONS
    columns = []
    for name in table.columns:
        if name == METADATA_FILE or name in made:
            continue
        given = [metadata_key(value) for value in table[name]]
        given = [key for key in given if key]
        if any(pointed_keys(table, name)) and all(
            Path(key).suffix.lower() in extensions for key in given
        ):
            columns.append(str(name))

    return columns


def split_target_audio(
    table: pd.DataFrame, root: Path, files: list[Path], kind: str = "audio"
) -> tuple[list[Path], dict]:
    """
    読む音声か画像のうち, 正解の表が相手として指すものを入力の件から外す関数

    Parameters
    ----------
    table: pd.DataFrame
        正解の表
    root: Path
        読むディレクトリ
    files: list[Path]
        読むディレクトリの音声か画像
    kind: str = "audio"
        読むデータの種類 (audio か image)

    Returns
    ----------
    found: tuple[list[Path], dict]
        入力の件にする音声と, 正解の音声の記録 (columns, places). 正解の音声の列
        が無ければ記録は空の辞書
    """
    # 正解の音声の列が無ければそのまま
    columns = target_audio_columns(table, kind)
    if not columns:
        found: tuple[list[Path], dict] = (files, {})
        return found

    # 列のどれかが指す音声の除外 (場所は file_name と同じく比べる)
    places = {
        metadata_key(file.relative_to(root).as_posix()):
        file.relative_to(root).as_posix() for file in files
    }
    pointed = {key for name in columns for key in pointed_keys(table, name)}
    chosen = {key: place for key, place in places.items() if key in pointed}
    kept = [
        file for file in files
        if metadata_key(file.relative_to(root).as_posix()) not in chosen
    ]
    found = (kept, {"columns": columns, "places": chosen})

    return found


def attach_target_audio(
    frame: pd.DataFrame, targets: dict
) -> tuple[pd.DataFrame, Optional[dict]]:
    """
    正解の音声の列の値を, 指された音声の場所にそろえる関数

    Parameters
    ----------
    frame: pd.DataFrame
        正解の表の列を足した読み込みの行
    targets: dict
        split_target_audio が返した正解の音声の記録 (空なら何もしない)

    Returns
    ----------
    attached: tuple[pd.DataFrame, Optional[dict]]
        値をそろえた行 (見つからない音声を指す値は欠損) と, 記録 (columns,
        files, missing, missing_examples). 正解の音声の列が無ければ記録は None
    """
    # 正解の音声の列が無ければそのまま
    if not targets:
        attached: tuple[pd.DataFrame, Optional[dict]] = (frame, None)
        return attached

    # 値を音声の場所に替え, 見つからない音声は欠損に (正解の無い件とする)
    frame = frame.copy()
    places = targets["places"]
    missed = pd.Series(False, index=frame.index)
    examples: dict[str, None] = {}
    for name in targets["columns"]:
        keys = frame[name].map(metadata_key)
        lost = (keys != "") & ~keys.isin(set(places))
        missed |= lost
        examples.update(dict.fromkeys(keys[lost]))
        frame[name] = pd.Series(
            [places.get(key) for key in keys], index=frame.index,
            dtype=object
        )
    record = {
        "columns": list(targets["columns"]), "files": len(places),
        "missing": int(missed.sum()),
        "missing_examples": list(examples)[:EXAMPLES],
    }
    attached = (frame, record)

    return attached


def target_audio_findings(record: Optional[dict]) -> list[dict]:
    """
    正解の音声の列が指した音声と, 見つからない音声を指す行の気付きを返す関数

    Parameters
    ----------
    record: Optional[dict]
        source の metadata の target_audio の記録 (無ければ None)

    Returns
    ----------
    findings: list[dict]
        target_audio_items と missing_target_audio の気付き (無ければ空)
    """
    # 正解の音声の列が無ければ空
    findings: list[dict] = []
    if not record:
        return findings
    columns = list(record.get("columns") or [])
    names = "、".join(columns)
    findings.append({
        "severity": "info", "code": "target_audio_items",
        "message": (
            f"正解の表 {METADATA_TABLE} の列 {names} が指す "
            f"{record.get('files', 0)} 件の音声は正解の音声として読み、"
            "入力の件にしていません。入力にしたい音声を指していないかを確認"
            "してください。"
        ),
        "columns": columns,
    })
    if not record.get("missing"):
        return findings
    examples = "、".join(record.get("missing_examples") or [])
    findings.append({
        "severity": "warning", "code": "missing_target_audio",
        "message": (
            f"正解の表 {METADATA_TABLE} の列 {names} に、見つからない音声を"
            f"指す行が {record['missing']} 行あります"
            + (f" (例: {examples})" if examples else "")
            + "。その件は正解の無い件として扱います。値が、選んだフォルダから"
            "の正解の音声の場所 (clean/0001.wav など) と合っているかを確認"
            "してください。"
        ),
        "columns": columns,
    })

    return findings


def load_audio(
    path: Path, partner_kind: Optional[str] = None, **options: Any
) -> Data:
    """
    音声 (1 つのファイルか, 音声を集めたディレクトリ) を読む関数

    Parameters
    ----------
    path: Path
        ファイルかディレクトリ
    partner_kind: Optional[str] = None
        組の相手の種類 (image か audio. None ならファイルから決める). 推論が渡す
        内側の引数で, 読み込みの設定の一覧には出さない
    **options: Any
        follow_links (外を指すリンクの先も読むか), folders (class か pair. pair
        は名前の 1 か所だけが違う音声を組にする), split_seconds (1 つの音声を分
        ける長さの秒), split_overlap (隣の区間と重ねる秒)

    Returns
    ----------
    data: Data
        1 行が 1 つの音声のデータ (path, label, 標本化の周波数, チャンネル, 長さ
        など. 音は load_item で読む). 正解の表の列, 区間の表の列 segments, 組の
        配列と組の相手の音声の場所の列も足す. 正解として指す音声は行にしない

    Raises
    ----------
    ValueError
        音声のファイルが無い場合, 全ての音声が正解の音声の場合, 設定の値が使えな
        い場合, 正解の表か区間の表を読めない場合
    ImportError
        全てのファイルが, 読む soundfile か PyAV の無い形式の場合
    """
    # 組の部品はこの部品を使う側なので使うときに読む
    from ml_eda.filepairs import (
        FOLDER_WAYS, attach_files, folder_way, pair_labels
    )
    from ml_eda.longsounds import (
        chosen_overlap, chosen_seconds, split_sounds
    )
    from ml_eda.mixedkinds import (
        EVERY_WAY, Mixed, item_files, read_partner, shared_text, turned_table
    )

    # ファイルの一覧. ルートは絶対パス
    seconds = chosen_seconds(options.get("split_seconds"))
    overlap = chosen_overlap(options.get("split_overlap"), seconds)
    path = path.absolute()
    root = path if path.is_dir() else path.parent
    way = folder_way(options.get("folders"), (EVERY_WAY,))
    files = audio_files(path, way) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"{path.name} に音声のファイルがありません。")
    capped = len(files) >= MAX_FILES
    base = link_base(path, options)

    # 直下の正解の表が正解として指す音声の除外
    metadata = None
    targets: dict = {}
    table = root / METADATA_TABLE
    if path.is_dir() and table.is_file():
        check_inside(base, table, METADATA_TABLE)
        metadata = read_metadata(table, "audio")
        every = files
        files, targets = split_target_audio(metadata, root, files)
        turned = turned_table(metadata, "audio") if (
            way in ("pair", EVERY_WAY) and not files
        ) else None
        if turned is not None:
            metadata, files, targets = turned, every, {}
        shared = "" if files else shared_text(metadata, "audio")
        if shared:
            raise ValueError(shared)
        if not files and turned_table(metadata, "audio") is not None:
            raise ValueError(
                f"正解の表 {METADATA_TABLE} の列 {METADATA_FILE} には、音声ではな"
                "いファイルの場所が書いてあります。音声を、そのファイルと組にして使"
                f"うなら、読み込みの設定「{OPTION_NAMES['folders']}」を「"
                f"{FOLDER_WAYS['pair']}」にしてください。"
            )
        if not files:
            raise ValueError(
                f"{path.name} の音声は全て、正解の表 {METADATA_TABLE} の列 "
                f"{'、'.join(targets['columns'])} が正解の音声として指して"
                "います。"
                + (f"ファイルが多く、名前の順で先頭の {MAX_FILES} 件だけを"
                   "読んだためかもしれません。入力の音声を先に並ぶ名前の"
                   "フォルダに置くか、件数を減らしてください。" if capped
                   else "入力の音声を置いてから、選び直してください。")
            )
    mixed = Mixed(None, {}, None)
    if path.is_dir() and way != "class":
        files, mixed = item_files(root, files, "audio", bool(targets),
                                  chosen=way, table=metadata,
                                  partner=partner_kind)
    labels = pair_labels(
        root, files, mixed.parts, splits=True
    ) if path.is_dir() else None

    # ファイルごとのヘッダー (読めない件は数える)
    rows = []
    lacking: list[ImportError] = []
    for index, file in enumerate(files):
        row: dict = {"path": file.relative_to(root).as_posix()}
        if labels:
            row["label"] = labels[index]
        try:
            check_inside(base, file, row["path"])
            chunks = audio_chunks(file)
            row.update({
                "sample_rate": chunks["sample_rate"],
                "channels": chunks["channels"], "bits": chunks["bits"],
                "format": chunks["format"], "frames": chunks["frames"],
                "duration": chunks["frames"] / chunks["sample_rate"],
                "bytes": file.stat().st_size,
            })
        except ImportError as error:
            row["error"] = str(error)
            lacking.append(error)
        except (ValueError, OSError, struct.error) as error:
            row["error"] = error_reason(error)
        rows.append(row)
    if len(lacking) == len(files):
        raise lacking[0]
    frame = pd.DataFrame(rows)
    for name in ("sample_rate", "duration", "error"):
        if name not in frame.columns:
            frame[name] = None

    # 直下の正解の表の列と, 区間の表の区間を音声の行に足す. 正解として指した音声
    # は, 表の行の音声の無い行に数えない
    record = None
    if metadata is not None:
        frame, record = attach_metadata(
            frame, metadata, "audio", set(targets.get("places") or {})
        )
        frame, pointed = attach_target_audio(frame, targets)
        if pointed is not None:
            record["target_audio"] = pointed
    spans = None
    segments = root / SEGMENTS_TABLE
    if path.is_dir() and segments.is_file():
        check_inside(base, segments, SEGMENTS_TABLE)
        frame, spans = attach_segments(frame, read_segments(segments))

    # 音声と組になる数値の配列 (口の動き, 場の測定など)
    paired: dict = {}
    if path.is_dir():
        # 配列の部品はこの部品を使う側なので使うときに読む
        from ml_eda.paired import attach_arrays

        frame, paired = attach_arrays(
            frame, root, "audio", frame["path"].tolist(),
            record["columns"] if record else [], base
        )
        # 組の相手の音声
        frame = attach_files(
            frame, root, "audio", mixed.parts,
            record["columns"] if record else [],
            dict(targets.get("places") or {}), base, paired,
            crossed=mixed.columns, same=mixed.same, more=mixed.more
        )

    # 学習用とテスト用などに分けたフォルダの名前
    frame, folders = attach_splits(frame)

    # 長い録音を決まった長さの区間に分ける (組の配列と区間の表は録音の全体のもの
    # なので一緒に分けられない)
    divided = None
    if seconds is not None:
        blocks = [
            *(["区間の表 " + SEGMENTS_TABLE] if spans is not None else []),
            *(f"組の配列 {item['name']}"
              for item in paired.get("paired_arrays") or [])
        ]
        if blocks:
            raise ValueError(
                f"{'、'.join(blocks)} があるデータでは、録音を区間に分けられませ"
                f"ん。「{OPTION_NAMES['split_seconds']}」を空にしてください。"
            )
        pairs = [item for item in paired.get("paired_files") or []
                 if "main_kind" not in item]
        frame, divided = split_sounds(
            frame, root, seconds, list(dict.fromkeys([
                *(item["column"] for item in pairs),
                *(targets.get("columns") or [])
            ])), pairs, overlap
        )
    roles = {"path": "path"}
    if has_classes(labels):
        roles["label"] = "label"
    data = Data(
        kind="audio", frame=frame, roles=roles,
        item_loader=lambda i: read_inside(base, root, frame["path"].iloc[i]),
        head_loader=lambda i, seconds: read_inside(
            base, root, frame["path"].iloc[i], seconds
        ),
        file_loader=lambda place: read_partner(base, root, place, "audio")
    )
    data.source = {
        "root": str(root), "capped": capped, "missing_reader": len(lacking),
        **folders
    }
    if record is not None:
        data.source["metadata"] = record
    if spans is not None:
        data.source["segments"] = spans
    if divided is not None:
        data.source["sound_split"] = divided
    changed = [paired.pop("modified")] if "modified" in paired else []
    data.source.update(paired)
    if record is not None or spans is not None or changed:
        # 表や配列だけを書き直すとディレクトリの更新時刻は変わらないので, 最も
        # 新しい時刻を残す
        places = [path, *([table] if record is not None else []),
                  *([segments] if spans is not None else [])]
        data.source["modified"] = max(
            *changed, *(place.stat().st_mtime for place in places)
        )

    return data


def read_inside(
    base: Optional[Path], root: Path, place: str,
    seconds: Optional[float] = None
) -> dict:
    """
    場所の音を, 外を指すリンクでないことを確かめてから読む関数

    Parameters
    ----------
    base: Optional[Path]
        リンクを確かめるときのルート (None なら確かめない)
    root: Path
        読むディレクトリ
    place: str
        音声の場所 (録音の区間を指す場所でもよい)
    seconds: Optional[float] = None
        先頭から読む長さ (秒. None は全て)

    Returns
    ----------
    audio: dict
        read_audio の結果
    """
    # 区間を指す場所のままでは, リンクをたどれない
    check_inside(base, frame_file(root / place), place)
    audio = read_audio(root / place, seconds)

    return audio


def clip_level(bits: Optional[int], form: str) -> np.float32:
    """
    音の割れとする振幅を, 形式と bit 数から求める関数

    Parameters
    ----------
    bits: Optional[int]
        量子化の bit 数 (compressed は None)
    form: str
        pcm, float, compressed

    Returns
    ----------
    level: np.float32
        整数の形式は正の最大の値, 浮動小数と compressed は 1
    """
    # 読んだ振幅と同じ float32 で比べる (32 bit の PCM の端は 1 に丸まる).
    # 圧縮した形式は, 割れた所の復号した波が 1 を超える
    if form != "pcm" or bits is None or pd.isna(bits):
        level = np.float32(1.0)
        return level
    full = float(1 << (int(bits) - 1))
    level = np.float32((full - 1.0) / full)

    return level


def loudness(samples: np.ndarray, limit: np.float32) -> dict:
    """
    1 つの音の大きさ (RMS, 最大の振幅, 割れた標本の割合) を求める関数

    Parameters
    ----------
    samples: np.ndarray
        (標本の数, チャンネル) の振幅
    limit: np.float32
        音の割れとする振幅 (clip_level)

    Returns
    ----------
    level: dict
        rms, peak, clipped (振幅が limit 以上の標本の割合)
    """
    # 空の音は全て 0. float32 のまま求め, 和だけを float64 で足す
    if samples.size == 0:
        level = {"rms": 0.0, "peak": 0.0, "clipped": 0.0}
        return level
    values = np.abs(samples.astype(np.float32, copy=False))
    level = {
        "rms": float(np.sqrt(np.mean(np.square(values), dtype=np.float64))),
        "peak": float(values.max()),
        "clipped": float(np.mean(values >= limit)),
    }

    return level


def describe_audio(data: Data, seed: int = 0, sample: int = 200) -> dict:
    """
    音声の種類ごとの分析と気付きを求める関数

    Parameters
    ----------
    data: Data
        音声のデータ
    seed: int = 0
        見本を選ぶ乱数のシード
    sample: int = 200
        中身を読む見本の件数 (1 件は先頭の ANALYSIS_SECONDS 秒)

    Returns
    ----------
    result: dict
        count, unreadable, sample_rates, channels, duration (秒の最小, 中央値,
        最大, 合計), level (見本の RMS と最大の振幅の中央値), silent, clipped,
        missing_reader と気付き (findings). 区間に分けたデータは recommended の
        split に分割の下書きも持つ
    """
    # 読めた音声の長さ, 標本化の周波数, チャンネル
    frame = data.frame
    valid = frame[frame["error"].isna()].dropna(subset=["sample_rate"])
    unreadable = int(len(frame) - len(valid))
    durations = valid["duration"].astype(float)
    result: dict = {
        "kind": "audio", "count": int(len(frame)), "unreadable": unreadable,
        "sample_rates": {
            str(int(k)): int(v)
            for k, v in valid["sample_rate"].value_counts().items()
        },
        "channels": {
            str(int(k)): int(v)
            for k, v in valid["channels"].value_counts().items()
        } if "channels" in valid.columns else {},
        "duration": {
            "min": float(durations.min()), "median": float(durations.median()),
            "max": float(durations.max()), "total": float(durations.sum()),
        } if len(durations) else None,
    }

    # 見本の音の大きさ (無音と割れ. 先頭の決まった長さだけ)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(
        valid.index.to_numpy(), min(sample, len(valid)), replace=False
    ) if len(valid) else []
    levels = []
    for index in sorted(int(k) for k in chosen):
        position = int(frame.index.get_loc(index))
        row = frame.iloc[position]
        try:
            audio = data.load_item(position, ANALYSIS_SECONDS)
        except (ValueError, ImportError, OSError, struct.error):
            continue
        bits = None if pd.isna(row["bits"]) else int(row["bits"])
        limit = clip_level(bits, str(row["format"]))
        levels.append(loudness(audio["samples"], limit))
    result["sampled"] = len(levels)
    result["level"] = {
        "rms": float(np.median([item["rms"] for item in levels])),
        "peak": float(np.median([item["peak"] for item in levels])),
    } if levels else None
    result["silent"] = sum(item["rms"] < SILENT_RMS for item in levels)
    result["clipped"] = sum(
        item["clipped"] >= CLIPPED_SHARE for item in levels
    )
    result["missing_reader"] = int(data.source.get("missing_reader", 0))
    result["findings"] = audio_findings(data, result)
    add_paired(result, result["findings"], data)
    if data.source.get("sound_split"):
        # 区間に分ける部品は, この部品を使う側なので使うときに読む
        from ml_eda.longsounds import sounds_split

        result["recommended"] = {
            **result.get("recommended", {}), "split": sounds_split(frame)
        }

    return result


def audio_findings(data: Data, result: dict) -> list[dict]:
    """
    音声の集計から気付きを作る関数

    Parameters
    ----------
    data: Data
        音声のデータ
    result: dict
        describe_audio の集計

    Returns
    ----------
    findings: list[dict]
        too_many_files, unreadable_items, missing_reader, folder_splits,
        mixed_sizes, mixed_lengths, silent_items, clipped_items,
        unlisted_audio, missing_audio, target_audio_items,
        missing_target_audio, segments_over_length, missing_segment_audio,
        録音の区間 (longsounds.sound_split_findings) の気付き
    """
    # 区間に分ける部品はこの部品を使う側なので使うときに読む
    from ml_eda.longsounds import sound_split_findings

    # ファイルの上限と読めないファイル (読むライブラリが無い件は別)
    findings = []
    missing = result.get("missing_reader", 0)
    unreadable = result["unreadable"] - missing
    if data.source.get("capped"):
        findings.append({
            "severity": "warning", "code": "too_many_files",
            "message": (
                f"ファイルが多いので、名前の順で先頭の {MAX_FILES} 件だけを"
                "読みました (後ろのクラスが欠けている場合があります)。"
                + ("正解の表が指す正解の音声もこの件数に入ります。"
                   if (data.source.get("metadata") or {}).get("target_audio")
                   else "")
            ),
            "columns": [],
        })
    if unreadable:
        findings.append({
            "severity": "warning", "code": "unreadable_items",
            "message": (
                f"読めないファイルが {unreadable} 件あります (理由は error "
                "の列。WAVE は PCM と 32 bit の浮動小数だけを読みます)。"
            ),
            "columns": ["error"],
        })
    if missing:
        findings.append({
            "severity": "info", "code": "missing_reader",
            "message": (
                f"音声を読むライブラリが無いので、{missing} 件の音声を読んでい"
                "ません (理由は error の列。pip install ml-eda[audio] で入りま"
                "す)。"
            ),
            "columns": ["error"],
        })

    # 学習用とテスト用に分けたフォルダと, 周波数とチャンネルのばらつき
    findings.extend(split_folder_findings(data.source, "audio"))
    if len(result["sample_rates"]) > 1 or len(result["channels"]) > 1:
        findings.append({
            "severity": "warning", "code": "mixed_sizes",
            "message": (
                "標本化の周波数かチャンネルの数がそろいません (周波数 "
                f"{', '.join(result['sample_rates'])} Hz、チャンネル "
                f"{', '.join(result['channels'])})。同じ長さの音でも配列の"
                "長さが変わるので、学習の前にそろえてください。"
            ),
            "columns": ["sample_rate", "channels"],
        })

    # 長さのばらつき, 無音と割れ (見本で)
    duration = result["duration"]
    findings.extend(sound_split_findings(
        data, duration["max"] if duration else 0.0
    ))
    if duration and duration["max"] > 0 and (
        duration["min"] == 0
        or duration["max"] / duration["min"] >= LENGTH_RATIO
    ):
        findings.append({
            "severity": "info", "code": "mixed_lengths",
            "message": (
                f"音の長さが {duration['min']:.2f} 秒から "
                f"{duration['max']:.2f} 秒までばらつきます。学習では決まった"
                "長さに切るか埋めることになります。"
            ),
            "columns": ["duration"],
        })
    if result["silent"]:
        findings.append({
            "severity": "warning", "code": "silent_items",
            "message": (
                f"見本の {result['sampled']} 件のうち {result['silent']} 件が"
                "ほぼ無音です (RMS が約 -60 dBFS 未満)。録音の失敗でないかを"
                "確認してください。"
            ),
            "columns": [],
        })
    if result["clipped"]:
        findings.append({
            "severity": "info", "code": "clipped_items",
            "message": (
                f"見本の {result['sampled']} 件のうち {result['clipped']} 件で"
                f"、標本の {CLIPPED_SHARE:.0%} 以上が音の大きさの上限 (形式の満点) に"
                "張り付いています (音が割れている)。録音の大きさを確認して"
                "ください。"
            ),
            "columns": [],
        })
    findings.extend(
        metadata_findings(data.source.get("metadata"), "audio")
    )
    findings.extend(target_audio_findings(
        (data.source.get("metadata") or {}).get("target_audio")
    ))
    findings.extend(segments_findings(data.source.get("segments")))

    return findings


def register_audio() -> None:
    """
    音声の読み込みを登録する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # WAVE は標準ライブラリと numpy, 他の形式は soundfile か PyAV で読む
    register_loader(Loader(
        "audio_folder", "audio", AUDIO_EXTENSIONS, sniff_audio, load_audio,
        {"follow_links": FOLLOW_LINKS_HELP, "folders": FOLDERS_HELP,
         "split_seconds": SPLIT_HELP, "split_overlap": OVERLAP_HELP},
        "音声 (.wav の PCM と 32 bit の浮動小数。.flac, .mp3, .ogg, .opus, "
        ".aif, .aiff は soundfile、.m4a は PyAV が必要。1 つか、<クラス>/<音声> の"
        "ディレクトリか、混ざった音と元の音のような音声の組のディレクトリ。"
        "直下に metadata.csv があれば、その列も音声ごとに読み"
        " (音声の場所を書いた列の音声は正解の音声とし、入力にしない)、"
        "segments.csv があれば、区間を音声ごとの列 segments に読む)"
    ))


register_audio()
