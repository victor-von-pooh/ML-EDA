from pathlib import Path

import numpy as np
import pytest

from ml_eda.frames import frame_of, read_video, video_frame, video_times

av = pytest.importorskip("av")

# コマの数と, 1 秒のコマの数
COUNT, FPS = 60, 30


def write_numbers(path: Path, codec: str, options: dict[str, str]) -> None:
    """
    コマの番号を 2 進の白黒で描いた動画を書く関数

    Parameters
    ----------
    path: Path
        書く場所
    codec: str
        圧縮の方式
    options: dict[str, str]
        圧縮の設定

    Returns
    ----------
    None
    """
    if codec not in av.codecs_available:
        pytest.skip(f"{codec} で書けない PyAV")
    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=FPS, options=options)
        context = stream.codec_context
        context.width, context.height, context.pix_fmt = 96, 64, "yuv420p"
        for number in range(COUNT):
            image = np.full((64, 96, 3), 40, dtype=np.uint8)
            for bit in range(6):
                if number >> bit & 1:
                    image[:, 16 * bit:16 * (bit + 1)] = 210
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(image, format="rgb24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def read_number(image: np.ndarray) -> int:
    """
    画像からコマの番号を読む関数

    Parameters
    ----------
    image: np.ndarray
        動画から読んだコマ

    Returns
    ----------
    number: int
        コマの番号
    """
    number = sum(
        1 << bit for bit in range(6)
        if image[:, 16 * bit + 4:16 * bit + 12].mean() > 125
    )

    return number


@pytest.mark.parametrize("codec, options", [
    # LeRobot が hevc を選んだときの設定
    ("libx265", {"g": "2", "crf": "30", "x265-params": "log-level=error"}),
    ("libx264", {"g": "12", "bf": "3", "x264-params": "open-gop=1"}),
    ("mpeg4", {"g": "12", "bf": "2"}),
])
def test_jumping_reads_the_same_frame(
    tmp_path: Path, codec: str, options: dict[str, str]
) -> None:
    """
    前のコマに頼るキーフレームのある動画でも, 飛び飛びに読んだコマが
    ずれないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    codec: str
        圧縮の方式
    options: dict[str, str]
        圧縮の設定

    Returns
    ----------
    None
    """
    path = tmp_path / "numbers.mp4"
    write_numbers(path, codec, options)
    times = video_times(path, path.stat().st_mtime_ns)
    assert len(times) == COUNT
    order = np.random.default_rng(0).permutation(COUNT)
    places = [video_frame(str(path), times[number]) for number in order]
    found = [read_number(read_video(frame_of(place))) for place in places]
    assert found == order.tolist()


@pytest.mark.parametrize("seconds", [0.05, 1.99, 9.0])
def test_absent_time_is_refused(tmp_path: Path, seconds: float) -> None:
    """
    その時刻のコマが無ければ, 近くのコマを返さずに止まり, 次のコマは読める
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    seconds: float
        コマの無い時刻

    Returns
    ----------
    None
    """
    path = tmp_path / "numbers.mp4"
    write_numbers(path, "mpeg4", {})
    with pytest.raises(ValueError, match="秒のコマがありません"):
        read_video(frame_of(video_frame(str(path), seconds)))
    image = read_video(frame_of(video_frame(str(path), 10 / FPS)))
    assert read_number(image) == 10
