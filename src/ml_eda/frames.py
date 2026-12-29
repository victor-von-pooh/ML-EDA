"""
動画のコマと, parquet の列に入った画像を, 1 枚の画像として読む部品と, 長い録音の区間
を指す場所の書き方

表の列には, ファイルの場所の後ろに, どのコマかを付けた文字を入れる

- 動画のコマ: `<動画>#t=<秒>` (動画に書いてある, そのコマの時刻)
- 深度の動画のコマ: `<動画>#t=<秒>&depth=<最小>,<最大>,<ずらし>,<log か linear>`
  (後ろは, 動画の番号を距離に戻すための値)
- parquet の列の画像: `<parquet>#column=<列>&row=<行>`
- 録音の区間: `<音声>#t=<始まりの秒>,<終わりの秒>` (読むのは audio の部品)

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
    r"(?:t=(?P<seconds>\d+(?:\.\d+)?)(?:&depth=(?P<depth>[-+.,\w]+))?|"
    r"column=(?P<column>.+)&row=(?P<row>\d+))",
    re.IGNORECASE
)

# 録音の区間を指す場所の, 最後の部分の形
PART_FORM = re.compile(
    r"(?P<name>.+\.(?:wav|wave|flac|mp3|ogg|opus|aif|aiff))#"
    r"t=(?P<start>\d+(?:\.\d+)?),(?P<end>\d+(?:\.\d+)?)", re.IGNORECASE
)

# 開いたままにする動画の数 (カメラの数だけ並べて読んでも開き直さない数)
OPEN_VIDEOS = 8

# メモリに残す, parquet の画像の列の塊 (row group) の数
KEPT_GROUPS = 2

# 続きを読むだけで届くとみなす秒 (これより先は, 手前のキーフレームから読む)
NEAR_SECONDS = 2.0

# 同じコマとみなす時刻の差 (秒). LeRobot が許す差と同じ
SAME_SECONDS = 1e-4

# キーフレームの後ろに着いたときに, 初めに戻る秒 (着くまで 2 倍ずつ増やす)
BACK_SECONDS = 0.1

# 時刻を残す動画の数 (実演ごとに 1 つの動画がある形でも, 読み直さない数)
KEPT_TIMES = 1024

# 深度の動画の画素のビットの数と, 番号の最大の値
DEPTH_BITS = 12
DEPTH_LAST = 2 ** DEPTH_BITS - 1

# 動画を読むライブラリが無いときの案内
VIDEO_HELP = "動画を読むには PyAV が必要です (pip install av)。"


class DepthRange(NamedTuple):
    """
    深度の動画の番号を, 距離に戻すための値 (LeRobot の決まり. 単位はメートル)

    Attributes
    ----------
    low: float
        番号 0 にした距離 (測れなかった所の 0 も, この番号になる)
    high: float
        最後の番号にした距離
    shift: float
        対数を取る前に足した距離
    log: bool
        番号を対数の間隔で決めたか (False なら等しい間隔)
    """
    low: float
    high: float
    shift: float
    log: bool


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
    depth: Optional[DepthRange]
        番号を距離に戻すための値 (深度の動画でなければ None)
    """
    file: Path
    seconds: Optional[float] = None
    column: Optional[str] = None
    row: Optional[int] = None
    depth: Optional[DepthRange] = None


class Part(NamedTuple):
    """
    録音の区間を指す場所

    Attributes
    ----------
    file: Path
        音声のファイル
    start: float
        区間の始まりの, 録音の先頭からの秒
    end: float
        区間の終わりの秒 (録音の終わりより先なら, 足りない所は無音)
    """
    file: Path
    start: float
    end: float


def video_frame(
    file: str, seconds: float, depth: Optional[DepthRange] = None
) -> str:
    """
    動画のコマを指す文字を作る関数

    Parameters
    ----------
    file: str
        動画の場所
    seconds: float
        動画の先頭からの秒
    depth: Optional[DepthRange] = None
        深度の動画なら, 番号を距離に戻すための値

    Returns
    ----------
    place: str
        表の列に入れる文字
    """
    place = f"{file}#t={max(seconds, 0.0):.6f}"
    if depth is not None:
        numbers = [f"{value:.9g}" for value in depth[:3]]
        place += "&depth=" + ",".join(
            [*numbers, "log" if depth.log else "linear"]
        )

    return place


def depth_range(text: str) -> DepthRange:
    """
    深度の動画のコマを指す文字の後ろを, 距離に戻すための値にする関数

    Parameters
    ----------
    text: str
        「最小,最大,ずらし,log か linear」の文字

    Returns
    ----------
    depth: DepthRange
        距離に戻すための値

    Raises
    ----------
    ValueError
        形が違う場合
    """
    *numbers, way = text.split(",")
    if len(numbers) != 3 or way not in ("log", "linear"):
        raise ValueError(f"深度の動画の値の範囲を読めません: {text}")
    low, high, shift = map(float, numbers)
    depth = DepthRange(low, high, shift, way == "log")

    return depth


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


def sound_part(file: str, start: float, end: float) -> str:
    """
    録音の区間を指す文字を作る関数

    Parameters
    ----------
    file: str
        音声の場所
    start: float
        区間の始まりの秒
    end: float
        区間の終わりの秒

    Returns
    ----------
    place: str
        表の列に入れる文字 (秒は小数の 6 桁まで. サンプルの番号に戻せる細かさ)
    """
    shown = ",".join(
        f"{seconds:.6f}".rstrip("0").rstrip(".") for seconds in (start, end)
    )
    place = f"{file}#t={shown}"

    return place


def part_of(path: Any) -> Optional[Part]:
    """
    場所が録音の区間を指すなら, ファイルと区間に分ける関数

    Parameters
    ----------
    path: Any
        場所

    Returns
    ----------
    part: Optional[Part]
        ファイルと区間 (普通のファイルの場所か, 場所でなければ None. その名前のフ
        ァイルが本当にあれば, 区間とみなさない)
    """
    if not isinstance(path, (str, Path)):
        return None
    place = Path(path)
    found = PART_FORM.fullmatch(place.name)
    if found is None or place.is_file():
        return None
    part = Part(
        place.with_name(found["name"]), float(found["start"]),
        float(found["end"])
    )

    return part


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
    frame = Frame(
        file, seconds=float(found["seconds"]),
        depth=depth_range(found["depth"]) if found["depth"] else None
    ) if found["seconds"] is not None else (
        Frame(file, column=found["column"], row=int(found["row"]))
    )

    return frame


def frame_file(path: Path) -> Path:
    """
    コマか録音の区間を指す場所から, ファイルの場所だけを返す関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    file: Path
        動画か parquet か音声の場所 (普通のファイルの場所はそのまま)
    """
    frame = frame_of(path) or part_of(path)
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
        # 動画を開く
        self.name = path.name
        self.container = import_av().open(str(path))
        self.stream = self.container.streams.video[0]
        self.stream.codec_context.thread_type = "AUTO"
        self.first = float(
            (self.stream.start_time or 0) * self.stream.time_base
        )
        # 画面は同じ動画を並行して読むことがある
        self.lock = threading.Lock()
        self.frames: Any = iter(())
        self.shown: Optional[Any] = None

    def seek(self, seconds: float) -> None:
        """
        秒のコマか, それより手前のコマまで戻る関数

        Parameters
        ----------
        seconds: float
            読みたいコマの時刻

        Returns
        ----------
        None
        """
        # 前のコマに頼るキーフレーム (HEVC やオープン GOP) から読むと, その
        # 手前に見せるコマは飛ばされ, 後ろのコマから始まる. 手前から始まる
        # まで, さらに前のキーフレームに戻る
        back = 0.0
        while True:
            start = max(seconds - back, self.first)
            self.container.seek(
                int(start / self.stream.time_base), stream=self.stream
            )
            self.frames = self.container.decode(self.stream)
            self.shown = next(self.frames, None)
            reached = self.shown is not None and (
                self.shown.time <= seconds + SAME_SECONDS
            )
            if reached or start <= self.first:
                return
            back = back * 2 or BACK_SECONDS

    def read(self, seconds: float, codes: bool = False) -> np.ndarray:
        """
        時刻が秒と同じコマを読む関数

        Parameters
        ----------
        seconds: float
            コマの時刻
        codes: bool = False
            色に直さず, 深度の動画の番号のまま読むか

        Returns
        ----------
        array: np.ndarray
            (高さ, 幅, 3) の uint8 の配列 (codes なら, (高さ, 幅) の uint16)

        Raises
        ----------
        ValueError
            その時刻のコマが無い場合 (近くの違うコマは返さない) と, codes なのに
            12 ビットの動画でない場合
        """
        with self.lock:
            # 少し先なら続きを読み, 他は手前のキーフレームから読み直す
            ahead = -1.0 if self.shown is None else seconds - self.shown.time
            if not -SAME_SECONDS <= ahead <= NEAR_SECONDS:
                self.seek(seconds)
            while self.shown is not None and (
                self.shown.time < seconds - SAME_SECONDS
            ):
                self.shown = next(self.frames, None)
            if self.shown is None or (
                self.shown.time > seconds + SAME_SECONDS
            ):
                raise ValueError(
                    f"動画 {self.name} に {seconds:.2f} 秒のコマがありません。"
                )
            array = self.codes() if codes else (
                self.shown.to_ndarray(format="rgb24")
            )

        return array

    def codes(self) -> np.ndarray:
        """
        今のコマの, 深度の番号を読む関数

        Parameters
        ----------
        None

        Returns
        ----------
        codes: np.ndarray
            (高さ, 幅) の uint16 の番号

        Raises
        ----------
        ValueError
            12 ビットの動画でない場合
        """
        # PyAV の古いバージョンは 12 ビットの形式を配列にできないので, 明るさの面
        # をそのまま読む (1 行の後ろに, 使わない余りが付くことがある)
        shown: Any = self.shown
        if shown.format.components[0].bits != DEPTH_BITS:
            raise ValueError(
                f"動画 {self.name} は {DEPTH_BITS} ビットで記録されていないので、"
                "深度に戻せません。"
            )
        lines = np.frombuffer(shown.planes[0], dtype=np.dtype(
            "<u2" if shown.format.name.endswith("le") else ">u2"
        )).reshape(shown.height, -1)
        codes = lines[:, :shown.width].astype(np.uint16)

        return codes


@lru_cache(maxsize=KEPT_TIMES)
def video_times(path: Path, modified: int) -> np.ndarray:
    """
    動画の全てのコマの時刻を, 画像に戻さずに読む関数

    Parameters
    ----------
    path: Path
        動画
    modified: int
        更新の時刻 (変わったら読み直す)

    Returns
    ----------
    times: np.ndarray
        コマの時刻 (秒) の小さい順の並び
    """
    # 記録の順とコマの順は違うことがある (B フレーム) ので並べ替える
    with import_av().open(str(path)) as container:
        stream = container.streams.video[0]
        times = np.sort(np.array([
            float(packet.pts * stream.time_base)
            for packet in container.demux(stream)
            if packet.pts is not None and not packet.is_discard
        ], dtype=np.float64))

    return times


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
        (高さ, 幅, 3) の uint8 の配列 (深度の動画なら, (高さ, 幅) の uint16 の番
        号)
    """
    reader = open_video(frame.file, frame.file.stat().st_mtime_ns)
    array = reader.read(float(frame.seconds or 0.0), frame.depth is not None)

    return array


def depth_millimeters(codes: np.ndarray, depth: DepthRange) -> np.ndarray:
    """
    深度の動画の番号を, ミリメートルの距離に戻す関数

    深度のカメラの 16 ビットの画像と同じ単位にする

    Parameters
    ----------
    codes: np.ndarray
        番号
    depth: DepthRange
        距離に戻すための値

    Returns
    ----------
    distances: np.ndarray
        float32 の距離. 番号 0 は, 測れなかった所の 0 か, 測れる範囲より近い所なの
        で, 数でない値
    """
    low, high = depth.low, depth.high
    if depth.log:
        low, high = np.log(low + depth.shift), np.log(high + depth.shift)
    distances = low + codes / DEPTH_LAST * (high - low)
    if depth.log:
        distances = np.exp(distances) - depth.shift
    distances = np.where(codes == 0, np.nan, distances * 1000)
    distances = distances.astype(np.float32)

    return distances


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
