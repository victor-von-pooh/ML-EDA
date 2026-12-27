"""
動画のコマと, parquet の列に入った画像を, 1 枚の画像として読む部品

表の列には, ファイルの場所の後ろに, どのコマかを付けた文字を入れる

- 動画のコマ: `<動画>#t=<秒>`
- parquet の列の画像: `<parquet>#column=<列>&row=<行>`

元のフォルダに画像を書き出さずに, 読むときに 1 枚ずつ取り出すため
"""
import io
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple, Optional

import numpy as np

# コマを指す場所の最後の部分の形. 動画と parquet だけを見るので, 名前に #
# を持つ普通の画像 (a#1.png など) はファイルのまま読む
FRAME_FORM = re.compile(
    r"(?P<name>.+\.(?:mp4|mkv|mov|avi|webm|parquet))#"
    r"(?:t=(?P<seconds>\d+(?:\.\d+)?)|column=(?P<column>.+)&row=(?P<row>\d+))",
    re.IGNORECASE
)

# 開いたままにする動画の数 (カメラの数だけ並べて読んでも開き直さない数)
OPEN_VIDEOS = 8

# メモリに残す, parquet の画像の列の塊 (row group) の数
KEPT_GROUPS = 2

# 続きを読むだけで届くとみなす秒 (これより先は, 手前のキーフレームから読む)
NEAR_SECONDS = 2.0

# 動画を読むライブラリが無いときの案内
VIDEO_HELP = "動画を読むには PyAV が必要です (pip install av)。"


class Frame(NamedTuple):
    """
    コマを指す場所

    Attributes
    ----------
    file: Path
        動画か parquet のファイル
    seconds: Optional[float]
        動画の先頭からの秒 (parquet なら None)
    column: Optional[str]
        画像の列 (動画なら None)
    row: Optional[int]
        ファイルの中の行 (動画なら None)
    """
    file: Path
    seconds: Optional[float] = None
    column: Optional[str] = None
    row: Optional[int] = None


def video_frame(file: str, seconds: float) -> str:
    """
    動画のコマを指す文字を作る関数

    Parameters
    ----------
    file: str
        動画の場所
    seconds: float
        動画の先頭からの秒

    Returns
    ----------
    place: str
        表の列に入れる文字
    """
    place = f"{file}#t={max(seconds, 0.0):.6f}"

    return place


def cell_frame(file: str, column: str, row: int) -> str:
    """
    parquet の列の画像を指す文字を作る関数

    Parameters
    ----------
    file: str
        parquet の場所
    column: str
        画像の列
    row: int
        ファイルの中の行

    Returns
    ----------
    place: str
        表の列に入れる文字
    """
    place = f"{file}#column={column}&row={row}"

    return place


def frame_of(path: Any) -> Optional[Frame]:
    """
    場所がコマを指すなら, ファイルとコマに分ける関数

    Parameters
    ----------
    path: Any
        場所 (開いた画像のファイルを読む側が渡すこともある)

    Returns
    ----------
    frame: Optional[Frame]
        ファイルとコマ (普通のファイルの場所か, 場所でなければ None)
    """
    if not isinstance(path, (str, Path)):
        return None

    # 名前に / は入らないので, 最後の部分だけを見る
    place = Path(path)
    found = FRAME_FORM.fullmatch(place.name)
    if found is None:
        return None
    file = place.with_name(found["name"])
    frame = Frame(file, seconds=float(found["seconds"])) if (
        found["seconds"] is not None
    ) else Frame(file, column=found["column"], row=int(found["row"]))

    return frame


def frame_file(path: Path) -> Path:
    """
    コマを指す場所から, ファイルの場所だけを返す関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    file: Path
        動画か parquet の場所 (普通のファイルの場所はそのまま)
    """
    frame = frame_of(path)
    file = path if frame is None else frame.file

    return file


def import_av() -> Any:
    """
    動画を読むライブラリ (PyAV) を読み込む関数

    Parameters
    ----------
    None

    Returns
    ----------
    av: Any
        PyAV のモジュール

    Raises
    ----------
    ImportError
        入っていない場合 (入れ方を案内)
    """
    try:
        import av
    except ImportError as error:
        raise ImportError(VIDEO_HELP) from error

    return av


class VideoReader:
    def __init__(self, path: Path):
        # 動画を開き, コマの間隔の半分を求める
        self.name = path.name
        self.container = import_av().open(str(path))
        self.stream = self.container.streams.video[0]
        self.stream.codec_context.thread_type = "AUTO"
        rate = self.stream.average_rate or self.stream.guessed_rate
        self.half = 0.5 / float(rate) if rate else 0.0
        # 画面は同じ動画を並行して読むことがある
        self.lock = threading.Lock()
        self.frames: Optional[Any] = None
        self.shown: Optional[Any] = None

    def read(self, seconds: float) -> np.ndarray:
        """
        秒に最も近いコマを読む関数

        Parameters
        ----------
        seconds: float
            動画の先頭からの秒

        Returns
        ----------
        array: np.ndarray
            (高さ, 幅, 3) の uint8 の配列

        Raises
        ----------
        ValueError
            動画がその秒より短い場合
        """
        with self.lock:
            # 少し先なら続きを読み, 他は手前のキーフレームから読み直す
            ahead = None if self.shown is None else (
                seconds - self.shown.time
            )
            if self.frames is None or ahead is None or not (
                -self.half <= ahead <= NEAR_SECONDS
            ):
                self.container.seek(
                    int(seconds / self.stream.time_base), stream=self.stream
                )
                self.frames, self.shown = (
                    self.container.decode(self.stream), None
                )
            while self.shown is None or (
                self.shown.time < seconds - self.half
            ):
                following = next(self.frames, None)
                if following is None:
                    # 終わりまで読んだので, 次は読み直す
                    self.frames, self.shown = None, None
                    raise ValueError(
                        f"動画 {self.name} に {seconds:.2f} 秒のコマが"
                        "ありません。"
                    )
                self.shown = following
            array = self.shown.to_ndarray(format="rgb24")

        return array


@lru_cache(maxsize=OPEN_VIDEOS)
def open_video(path: Path, modified: int) -> VideoReader:
    """
    動画を開き, 続きから読めるように開いたまま残す関数

    Parameters
    ----------
    path: Path
        動画
    modified: int
        更新の時刻 (変わったら開き直す)

    Returns
    ----------
    reader: VideoReader
        開いた動画
    """
    reader = VideoReader(path)

    return reader


@lru_cache(maxsize=KEPT_GROUPS)
def image_cells(path: Path, modified: int, column: str, group: int) -> Any:
    """
    parquet の画像の列を, 1 つの塊 (row group) だけ読む関数

    Parameters
    ----------
    path: Path
        parquet のファイル
    modified: int
        更新の時刻 (変わったら読み直す)
    column: str
        画像の列
    group: int
        塊の番号

    Returns
    ----------
    cells: Any
        画像の列 (pyarrow の配列)
    """
    from pyarrow import parquet

    with parquet.ParquetFile(path) as file:
        cells = file.read_row_group(group, columns=[column]).column(0)

    return cells


@lru_cache(maxsize=OPEN_VIDEOS)
def group_ends(path: Path, modified: int) -> np.ndarray:
    """
    parquet の塊 (row group) ごとの, 終わりの行の番号を返す関数

    Parameters
    ----------
    path: Path
        parquet のファイル
    modified: int
        更新の時刻 (変わったら読み直す)

    Returns
    ----------
    ends: np.ndarray
        塊の次の行の番号の並び
    """
    from pyarrow import parquet

    with parquet.ParquetFile(path) as file:
        found = file.metadata
        ends = np.cumsum([
            found.row_group(index).num_rows
            for index in range(found.num_row_groups)
        ])

    return ends


def read_cell(frame: Frame) -> io.BytesIO:
    """
    parquet の列の画像を, 開ける形のバイト列で返す関数

    Parameters
    ----------
    frame: Frame
        コマを指す場所

    Returns
    ----------
    stream: io.BytesIO
        画像のファイルの中身

    Raises
    ----------
    ValueError
        行が無い場合と, 画像の中身が入っていない場合
    """
    # 行のある塊だけの読み込み
    modified = frame.file.stat().st_mtime_ns
    ends = group_ends(frame.file, modified)
    row = int(frame.row or 0)
    group = int(np.searchsorted(ends, row, side="right"))
    if group >= len(ends):
        raise ValueError(f"{frame.file.name} に {row} 行目がありません。")
    first = 0 if group == 0 else int(ends[group - 1])
    cells = image_cells(frame.file, modified, str(frame.column), group)
    value = cells[row - first].as_py()
    content = value.get("bytes") if isinstance(value, dict) else value
    if not isinstance(content, bytes):
        raise ValueError(
            f"{frame.file.name} の列 {frame.column} に画像の中身がありません。"
        )
    stream = io.BytesIO(content)

    return stream


def read_video(frame: Frame) -> np.ndarray:
    """
    動画のコマを読む関数

    Parameters
    ----------
    frame: Frame
        コマを指す場所

    Returns
    ----------
    array: np.ndarray
        (高さ, 幅, 3) の uint8 の配列
    """
    reader = open_video(frame.file, frame.file.stat().st_mtime_ns)
    array = reader.read(float(frame.seconds or 0.0))

    return array


@lru_cache(maxsize=4096)
def video_header(path: Path, modified: int) -> dict:
    """
    動画の幅, 高さを, コマを取り出さずに返す関数

    Parameters
    ----------
    path: Path
        動画
    modified: int
        更新の時刻 (変わったら読み直す)

    Returns
    ----------
    info: dict
        width, height, channels, mode, format
    """
    with import_av().open(str(path)) as container:
        codec = container.streams.video[0].codec_context
        info = {
            "width": int(codec.width), "height": int(codec.height),
            "channels": 3, "mode": "RGB", "format": path.suffix[1:].upper(),
        }

    return info
