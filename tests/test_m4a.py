import sys
from pathlib import Path

import numpy as np
import pytest

from ml_eda import check_place, load_data, profile, read_audio
from ml_eda.audio import audio_chunks

# 枠の数で割り切れない長さ (標本の数)
LENGTH = 100_000


def make_sound(rate: int = 44100, channels: int = 2) -> np.ndarray:
    """
    場所ごとに違う音を作る関数

    Parameters
    ----------
    rate: int = 44100
        標本化の周波数
    channels: int = 2
        チャンネルの数

    Returns
    ----------
    samples: np.ndarray
        (標本の数, チャンネル) の float32. チャンネルごとに高さが違い, 後ろほど
        高い
    """
    times = np.arange(LENGTH) / rate
    samples = np.stack([
        0.4 * np.sin(2 * np.pi * (200 * (k + 1) + 300 * times) * times)
        for k in range(channels)
    ], axis=1).astype(np.float32)

    return samples


def write_m4a(
    path: Path, samples: np.ndarray, rate: int = 44100, codec: str = "aac",
    late: int = 0
) -> None:
    """
    音を m4a のファイルに書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    samples: np.ndarray
        (標本の数, チャンネル) の float32
    rate: int = 44100
        標本化の周波数
    codec: str = "aac"
        音の縮め方 (aac か, 元の音に戻る alac)
    late: int = 0
        音の始まりの時刻 (秒)

    Returns
    ----------
    None
    """
    av = pytest.importorskip("av")
    path.parent.mkdir(parents=True, exist_ok=True)
    layout = {1: "mono", 2: "stereo"}[samples.shape[1]]
    with av.open(str(path), "w", format="ipod") as container:
        stream = container.add_stream(codec, rate=rate, layout=layout)
        values, form = samples, "fltp"
        if codec == "alac":
            values, form = np.round(samples * 32767).astype(np.int16), "s16p"
        frame = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(values.T), format=form, layout=layout
        )
        # 始まりの時刻を書くと, AAC が先頭に足す余分な 1 枠を除く印も書かれる
        frame.sample_rate, frame.pts = rate, late * rate
        container.mux(stream.encode(frame))
        container.mux(stream.encode(None))


@pytest.mark.parametrize(("codec", "gap"), [("aac", 0.05), ("alac", 1e-4)])
@pytest.mark.parametrize("channels", [1, 2])
def test_read_m4a(
    tmp_path: Path, codec: str, gap: float, channels: int
) -> None:
    """
    m4a の音が, 書いた音と同じ位置で同じ大きさになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    codec: str
        音の縮め方
    gap: float
        元の音との差の上限
    channels: int
        チャンネルの数

    Returns
    ----------
    None
    """
    path = tmp_path / "song.m4a"
    samples = make_sound(channels=channels)
    write_m4a(path, samples, codec=codec)

    # ヘッダーの長さは 1 枠までの差
    chunks = audio_chunks(path)
    assert chunks["sample_rate"] == 44100 and chunks["channels"] == channels
    assert chunks["format"] == "compressed" and chunks["bits"] is None
    assert abs(chunks["frames"] - LENGTH) <= 4096

    audio = read_audio(path)
    assert audio["sample_rate"] == 44100
    assert audio["samples"].dtype == np.float32
    assert audio["samples"].shape[1] == channels
    read = audio["samples"][:LENGTH]
    assert len(read) == LENGTH
    assert np.abs(read[2000:-2000] - samples[2000:-2000]).max() < gap


@pytest.mark.parametrize("start", [0.0, 0.01, 0.7, 1.5, 2.2])
def test_read_part(tmp_path: Path, start: float) -> None:
    """
    途中の区間だけを読んだ音が, 全体を読んだ音の同じ所と一致することを確かめる
    関数

    雑音を含まない音で確かめる. AAC には, 雑音を音に戻すたびに作り直す方式がある

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    start: float
        区間の始まり (秒)

    Returns
    ----------
    None
    """
    path = tmp_path / "song.m4a"
    write_m4a(path, make_sound())
    whole = read_audio(path)["samples"]
    part = read_audio(f"{path}#t={start},{start + 0.5}")["samples"]
    first = round(start * 44100)
    wanted = whole[first:first + len(part)]
    assert len(part) == round((start + 0.5) * 44100) - first
    np.testing.assert_array_equal(part[:len(wanted)], wanted)

    # 録音の終わりより先は無音
    assert not part[len(wanted):].any()

    # 先頭から決まった長さだけ
    head = read_audio(path, seconds=0.3)["samples"]
    np.testing.assert_array_equal(head, whole[:len(head)])
    assert len(head) == int(0.3 * 44100)


def test_late_start(tmp_path: Path) -> None:
    """
    音が遅れて始まるファイルでも, 長さと途中の区間が正しいことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = tmp_path / "late.m4a"
    write_m4a(path, make_sound(), late=5)
    av = pytest.importorskip("av")
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        assert float(stream.start_time * stream.time_base) > 4

    # 始まりの遅れは長さから引かない
    assert abs(audio_chunks(path)["frames"] - LENGTH) <= 4096
    whole = read_audio(path)["samples"]
    assert abs(len(whole) - LENGTH) <= 4096
    part = read_audio(f"{path}#t=1,1.5")["samples"]
    np.testing.assert_array_equal(part, whole[44100:66150])


def test_unknown_codec(tmp_path: Path) -> None:
    """
    音の形式が分からないファイルだけを, 理由付きで除くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_m4a(tmp_path / "a.m4a", make_sound())
    # 音の形式を書いた 2 か所を, 知らない名前に書き換え
    broken = (tmp_path / "a.m4a").read_bytes()
    for name in (b"mp4a", b"esds"):
        broken = broken.replace(name, b"zzzz")
    (tmp_path / "b.m4a").write_bytes(broken)
    frame = load_data(tmp_path).frame.set_index("path")
    assert frame["error"].isna().tolist() == [True, False]
    assert "音の形式が分からない" in frame.loc["b.m4a", "error"]


def test_load_m4a_folder(tmp_path: Path) -> None:
    """
    m4a のフォルダを読み込み, 壊れたファイルだけを理由付きで除くことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = tmp_path / "songs"
    write_m4a(root / "a: first.m4a", make_sound())
    write_m4a(root / "b.M4A", make_sound(channels=1))
    (root / "c.m4a").write_bytes(b"\0\0\0\x20ftypM4A broken")
    assert check_place(root)["readable"] is True
    data = load_data(root)
    frame = data.frame.set_index("path")
    assert data.kind == "audio" and len(frame) == 3
    assert frame.loc["a: first.m4a", "duration"] == pytest.approx(
        LENGTH / 44100, abs=0.1
    )
    assert frame["error"].isna().tolist() == [True, True, False]
    reason = frame.loc["c.m4a", "error"]
    assert "c.m4a を音声として読めません" in reason
    assert str(tmp_path) not in reason

    # 分析でも音の大きさまで読める
    items = profile(data)["items"]
    assert items["sampled"] == 2 and items["level"]["peak"] > 0.3
    with pytest.raises(ValueError, match="音声として読めません"):
        read_audio(root / "c.m4a")


def test_missing_pyav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    PyAV が無い場合に, 入れ方を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        PyAV を読み込めなくする

    Returns
    ----------
    None
    """
    monkeypatch.setitem(sys.modules, "av", None)
    path = tmp_path / "song.m4a"
    path.write_bytes(b"\0\0\0\x20ftypM4A ")
    with pytest.raises(ImportError, match=r"PyAV .*ml-eda\[audio\]"):
        load_data(path)
    with pytest.raises(ImportError, match="PyAV"):
        read_audio(path)
