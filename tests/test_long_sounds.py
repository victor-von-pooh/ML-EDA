"""
長い録音を決まった長さの区間に分けて読むこと (設定 split_seconds) を確認するテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest

from ml_eda import export_dataset, load_data, load_dataset, prepare, profile
from ml_eda import longsounds
from ml_eda.audio import read_audio
from ml_eda.data import Data
from ml_eda.frames import frame_file, part_of, sound_part
from ml_eda.longsounds import lapped_step, part_starts, sounds_split
from test_audio import write_float_wave, write_wave

RATE = 1000


def noise(count: int, channels: int = 1, seed: int = 0) -> np.ndarray:
    """
    区間の位置を取り違えると値が合わなくなる, 乱数の音を作る関数

    Parameters
    ----------
    count: int
        サンプルの数
    channels: int = 1
        チャンネルの数
    seed: int = 0
        乱数のシード

    Returns
    ----------
    samples: np.ndarray
        (サンプルの数, チャンネル) の振幅
    """
    samples = np.random.default_rng(seed).uniform(-0.9, 0.9, (count, channels))

    return samples


def write_pairs(
    root: Path, counts: list[int], others: Optional[list[int]] = None,
    rate: int = RATE
) -> Path:
    """
    混ざった音 (mix) と元の音 (bass) の録音の組を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    counts: list[int]
        録音ごとのサンプルの数
    others: Optional[list[int]] = None
        元の音の側のサンプルの数 (None なら counts と同じ)
    rate: int = RATE
        元の音の側の標本化の周波数 (混ざった音は RATE)

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    for index, (count, other) in enumerate(zip(counts, others or counts)):
        write_wave(root / "mix" / f"{index:02}.wav",
                   noise(count, seed=index), RATE)
        write_wave(root / "bass" / f"{index:02}.wav",
                   noise(other, seed=100 + index), rate)

    return root


def load_pairs(root: Path, seconds: Any = 1, **options: Any) -> Data:
    """
    録音の組を, 区間に分けて読む関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    seconds: Any = 1
        分ける長さ (秒)
    **options: Any
        ほかの読み込みの設定

    Returns
    ----------
    data: Data
        読んだデータ
    """
    data = load_data(root, loader="audio_folder", folders="pair",
                     split_seconds=seconds, **options)

    return data


def joined(data: Data, column: str, file: str, count: int) -> np.ndarray:
    """
    1 本の録音の区間を, 始まりの秒の場所に並べて 1 つに戻す関数

    Parameters
    ----------
    data: Data
        区間に分けたデータ
    column: str
        場所の列
    file: str
        録音の場所
    count: int
        元のサンプルの数

    Returns
    ----------
    whole: np.ndarray
        戻した音 (どの区間にも無い所は NaN)
    """
    rows = data.frame[data.frame["file"] == file]
    parts = [data.file_loader(place) for place in rows[column]]
    whole = np.full((count, parts[0]["samples"].shape[1]), np.nan, np.float32)
    for start, part in zip(rows["start"], parts):
        first = round(start * part["sample_rate"])
        piece = part["samples"][:count - first]
        whole[first:first + len(piece)] = piece

    return whole


def codes(data: Data) -> dict[str, str]:
    """
    気付きのコードから文への辞書を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ

    Returns
    ----------
    messages: dict[str, str]
        コードから文
    """
    messages = {item["code"]: item["message"]
                for item in profile(data)["findings"]}

    return messages


@pytest.mark.parametrize("count, length, starts", [
    (20, 10, [0, 10]), (23, 10, [0, 10, 13]), (12, 10, [0, 2]),
    (10, 10, [0]), (4, 10, [0]), (0, 10, [0])
])
def test_last_part_ends_with_the_recording(
    count: int, length: int, starts: list[int]
) -> None:
    """
    余りがあれば, 最後の区間を録音の終わりに合わせる. 短い録音は 1 つの区間にする
    """
    assert part_starts(count, length, length) == starts


def test_places_name_file_and_seconds(tmp_path: Path) -> None:
    """
    区間の場所は元のファイルに戻せて, その名前のファイルが本当にあれば, 区間とみなさ
    ずにそのまま読む
    """
    place = sound_part("mix/a.b.wav", 2.5, 10)
    assert place == "mix/a.b.wav#t=2.5,10"
    assert frame_file(Path(place)) == Path("mix/a.b.wav")
    assert frame_file(Path("clip.mp4#t=1.5")) == Path("clip.mp4")
    for plain in ("a#t=1,2.wav", "a.png#t=1,2", "a.wav#t=1"):
        assert part_of(plain) is None

    write_wave(tmp_path / "a.wav", noise(300), RATE)
    write_wave(tmp_path / "b.wav", noise(50, seed=1), RATE)
    named = tmp_path / "a.wav#t=0,0.1"
    assert len(read_audio(named)["samples"]) == 100
    (tmp_path / "b.wav").rename(named)
    assert np.array_equal(read_audio(named)["samples"],
                          read_audio(str(named))["samples"])
    assert len(read_audio(named)["samples"]) == 50


@pytest.mark.parametrize("bits, channels", [
    (8, 1), (16, 2), (24, 1), (32, 2), (None, 1)
])
def test_parts_hold_the_same_samples(
    bits: Optional[int], channels: int, tmp_path: Path
) -> None:
    """
    どの bit 数でも, 区間をつなぐと, 全体を 1 度に読んだ値と 1 つも違わない
    """
    count, place = 3456, tmp_path / "data/a.wav"
    if bits is None:
        place.parent.mkdir()
        write_float_wave(place, noise(count, channels), RATE)
    else:
        write_wave(place, noise(count, channels), RATE, bits)
    data = load_data(tmp_path / "data", loader="audio_folder",
                     split_seconds="0.7")
    assert data.frame["start"].tolist() == [0, 0.7, 1.4, 2.1, 2.756]
    assert set(data.frame["frames"]) == {700}
    assert set(data.frame["duration"]) == {0.7}
    assert set(data.frame["whole_seconds"]) == {3.456}
    assert not data.frame["silence"].any()
    whole = joined(data, "path", "a.wav", count)
    assert np.array_equal(whole, read_audio(place)["samples"])
    head = data.load_item(1, 0.1)["samples"]
    assert np.array_equal(head, whole[700:800])


@pytest.mark.parametrize("ending, rate", [
    ("flac", 22050), ("ogg", 22050), ("aiff", 22050), ("mp3", 22050),
    ("mp3", 24000), ("mp3", 44100)
])
def test_compressed_parts_start_at_the_same_sample(
    ending: str, rate: int, tmp_path: Path
) -> None:
    """
    圧縮した音を途中から読んでも, 全体を 1 度に読んだ値とサンプルの番号がずれない
    """
    soundfile = pytest.importorskip("soundfile")
    count = rate * 7 + 123
    place = tmp_path / f"data/a.{ending}"
    place.parent.mkdir()
    times = np.arange(count) / rate
    sound = 0.4 * np.sin(2 * np.pi * (200 + 40 * times) * times)
    sound += 0.1 * noise(count)[:, 0]
    soundfile.write(place, sound, rate)
    data = load_data(tmp_path / "data", loader="audio_folder",
                     split_seconds=2)
    assert len(data.frame) == 4
    whole = read_audio(place)["samples"]
    assert abs(len(whole) - count) < 2
    found = joined(data, "path", place.name, len(whole))
    assert np.abs(found - whole).max() < 1e-5


@pytest.mark.parametrize("rate", [RATE, 1600])
def test_pairs_are_split_at_the_same_seconds(
    rate: int, tmp_path: Path
) -> None:
    """
    組の相手も同じ秒で分ける. 周波数が違っても, どちらも元の値に戻せる
    """
    counts = [2500, 3000, 4321]
    others = [count * rate // RATE for count in counts]
    data = load_pairs(write_pairs(tmp_path / "data", counts, others, rate))
    assert data.frame["file"].value_counts(sort=False).tolist() == [3, 3, 5]
    assert data.frame["frame"].tolist() == [0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 4]
    for index, (count, other) in enumerate(zip(counts, others)):
        name = f"mix/{index:02}.wav"
        for column, place, size in (
            ("path", name, count), ("bass", f"bass/{index:02}.wav", other)
        ):
            assert np.array_equal(
                joined(data, column, name, size),
                read_audio(tmp_path / "data" / place)["samples"]
            )
    found = codes(data)
    assert f"(1 件の形は 1 x {rate})" in found["paired_files"]
    assert "3 本を、1 秒ごとの 11 件に分けて読みました" in found["split_sounds"]
    assert "「グループごと」(列 file)" in found["split_sounds"]
    assert "正解にすると" not in found["split_sounds"]
    assert "uneven_sounds" not in found and "silent_parts" not in found


def test_few_missing_samples_of_a_partner_are_silent(tmp_path: Path) -> None:
    """
    組の長さの違いが 0.05 秒までなら, 件の側の長さに合わせて, 足りない所を無音にする
    """
    data = load_pairs(write_pairs(tmp_path / "data", [2000] * 3,
                                  [1970, 2000, 2030]))
    assert len(data.frame) == 6 and "uneven_sounds" not in codes(data)
    short = data.file_loader(data.frame["bass"].iloc[1])["samples"]
    assert short.shape == (1000, 1)
    assert short[:970].all() and not short[970:].any()


def test_uneven_pairs_use_the_shorter_side(tmp_path: Path) -> None:
    """
    組の長さが大きく違えば, 短いほうの終わりまでを使い, 録音の例を伝える
    """
    data = load_pairs(write_pairs(tmp_path / "data", [3000] * 3,
                                  [3000, 2400, 3500]))
    rows = data.frame[data.frame["file"] == "mix/01.wav"]
    assert rows["start"].tolist() == [0, 1, 1.4]
    assert set(rows["whole_seconds"]) == {3} and not rows["silence"].any()
    message = codes(data)["uneven_sounds"]
    assert "2 本あります (例: mix/01.wav、mix/02.wav)" in message


def export(data: Data, split: dict, place: Path) -> dict[str, pd.DataFrame]:
    """
    録音の組を書き出し, 分割ごとの, 録音と始まりの秒を返す関数

    書き出した値が, 元の録音の同じ所と合うことも確かめる

    Parameters
    ----------
    data: Data
        区間に分けた録音の組
    split: dict
        レシピの分割
    place: Path
        書き出す場所

    Returns
    ----------
    parts: dict[str, pd.DataFrame]
        分割の名前から, 使った区間の行
    """
    info = export_dataset(data, {
        "task": "none", "split": split, "item_steps": [],
        "materials": [{"name": "bass", "kind": "audio", "column": "bass",
                       "align": True}],
    }, place)
    found = {}
    for name in info["splits"]:
        items = np.load(place / info["splits"][name]["items"])
        bass = np.load(
            place / info["splits"][name]["materials"]["bass"]["items"]
        )
        rows = []
        for item, other in zip(items, bass):
            row = next(
                index for index in range(len(data.frame))
                if np.array_equal(data.load_item(index)["samples"].T, item)
            )
            pair = data.file_loader(data.frame["bass"].iloc[row])["samples"]
            assert np.array_equal(pair.T, other)
            rows.append(row)
        found[name] = data.frame.iloc[rows]

    return found


@pytest.mark.parametrize("counts, splits", [
    # 重なる区間が無い 1 本, 重なる区間のある 1 本 (少なければテスト用を作らない)
    ([5000], 3), ([8500], 3), ([5500], 2), ([3300], 2),
    # 2 本と 4 本
    ([4500, 4500], 2), ([7500, 7500], 3), ([9000, 1200], 2),
    ([2200, 2300, 2400, 900], 3)
])
def test_splits_do_not_share_sounds(
    counts: list[int], splits: int, tmp_path: Path
) -> None:
    """
    下書きの分割では, 録音が少なくても, 同じ音が 2 つの分割に入らず, 検証用が残る
    """
    data = load_pairs(write_pairs(tmp_path / "data", counts))
    split = profile(data)["items"]["recommended"]["split"]
    assert split["method"] == ("group" if len(counts) > 2 else "time")
    parts = export(data, split, tmp_path / "out")
    assert len(parts) == splits and "valid" in parts
    used = {}
    for name, rows in parts.items():
        for file, start in zip(rows["file"], rows["start"]):
            first = round(start * RATE)
            for sample in range(first, first + RATE):
                assert used.setdefault((file, sample), name) == name


@pytest.mark.parametrize("count, starts", [
    # ちょうど割り切れる録音, 余りのある録音 2 つ, 分ける長さより短い録音
    (2520, [0, 0.76, 1.52]), (2600, [0, 0.76, 1.52, 1.6]),
    (2610, [0, 0.76, 1.52, 1.64]), (700, [0])
])
def test_parts_can_lap(count: int, starts: list, tmp_path: Path) -> None:
    """
    隣の区間と重ねて分けられる. 始まりは 0.04 秒の倍数にする. 組の相手も同じ所で分
    け, 重ねたことを伝える
    """
    root = write_pairs(tmp_path / "data", [count])
    data = load_pairs(root, split_overlap="0.25")
    assert data.source["sound_split"]["overlap"] == 0.25
    assert data.frame["start"].tolist() == starts
    for name in ("path", data.source["paired_files"][0]["column"]):
        ends = [place.split("#t=")[1] for place in data.frame[name]]
        assert ends == [f"{start:g},{start + 1:g}" for start in starts]
    message = next(item["message"] for item in profile(data)["findings"]
                   if item["code"] == "split_sounds")
    told = (
        "隣の区間と 0.24 秒ずつ重ねました (区間の始まりをそろえるので、入れた 0.25 秒"
        "とは少し違います)。"
    )
    assert (told in message) is (len(starts) > 1)
    assert "手前へずらした" not in message
    ends = data.frame["start"] + 1 - data.frame["silence"]
    assert ends.max() == pytest.approx(count / RATE)


@pytest.mark.parametrize("counts, seconds, overlap, told", [
    # 入れた長さのまま重なるときと, 半分より短くなるとき
    ([6000, 5000], 1, 0.2, "隣の区間と 0.2 秒ずつ重ねました。"),
    ([6000, 5000], 0.7, 0.05,
     "隣の区間と 0.02 秒ずつ重ねました (区間の始まりをそろえるので、"),
    # 2 つにしか分かれない録音. 2 つ目は録音の終わりに合わせるので, 長く重なる
    ([5000], 4, 1, "より長く、3 秒重なります。"),
    ([5000, 6000, 7000], 4, 1, "入れた 1 秒より長く、最大 3 秒重なります。"),
    ([7000], 4, 1, "隣の区間と 1 秒ずつ重ねました。")
])
def test_real_overlap_is_told(
    counts: list[int], seconds: float, overlap: float, told: str,
    tmp_path: Path
) -> None:
    """
    重ねた長さは, 入れた秒数でなく, 実際の長さと, 違うわけを伝える
    """
    root = write_pairs(tmp_path / "data", counts)
    data = load_pairs(root, seconds, split_overlap=overlap)
    message = next(item["message"] for item in profile(data)["findings"]
                   if item["code"] == "split_sounds")
    assert told in message


def test_lapped_parts_do_not_cross_splits(tmp_path: Path) -> None:
    """
    重ねて分けても, 同じ音は学習用と検証用の両方に入らない
    """
    root = write_pairs(tmp_path / "data", [9000])
    data = load_pairs(root, split_overlap=0.5)
    split = profile(data)["items"]["recommended"]["split"]
    parts = export(data, split, tmp_path / "out")
    assert set(parts) == {"train", "valid", "test"}
    last = -1.0
    for name in ("train", "valid", "test"):
        assert parts[name]["start"].min() >= last
        last = parts[name]["start"].max() + 1


@pytest.mark.parametrize("rate", [8000, 11025, 22050, 44100, 48000])
@pytest.mark.parametrize("seconds", [0.7, 2, 10])
def test_lapped_starts_fit_other_rates(rate: int, seconds: float) -> None:
    """
    重ねた区間の始まりは, どの周波数にそろえても, ちょうどサンプルの番号になる
    """
    count, length = rate * 33 + 77, round(seconds * rate)
    step, grid = lapped_step(length, round(seconds * rate / 4), rate)
    starts = part_starts(count, length, step, grid)
    assert starts[-1] < count <= starts[-1] + length
    assert length / 2 <= max(np.diff(starts)) < length
    for other in (8000, 11025, 16000, 24000, 44100, 48000):
        assert not any(start * other % rate for start in starts)


@pytest.mark.parametrize("options, message", [
    ({"split_overlap": 0.2}, "録音を分けるときだけ使えます"),
    ({"split_seconds": 1, "split_overlap": 0.6}, r"半分 \(0.5\) まで"),
    ({"split_seconds": 1, "split_overlap": -1}, "0 以上で"),
    ({"split_seconds": 1, "split_overlap": "長め"}, "数にしてください: 長め")
])
def test_bad_overlaps_are_refused(
    options: dict, message: str, tmp_path: Path
) -> None:
    """
    使えない重なりの長さは, 理由を伝えて止まる. 0 なら重ねない
    """
    root = write_pairs(tmp_path / "data", [3000])
    with pytest.raises(ValueError, match=message):
        load_data(root, loader="audio_folder", folders="pair", **options)
    data = load_pairs(root, split_overlap="0")
    assert "overlap" not in data.source["sound_split"]


def test_dropped_part_is_told(tmp_path: Path) -> None:
    """
    分け目で重なる区間を除いたら, 除いた数を書き出しの注意で伝える
    """
    data = load_pairs(write_pairs(tmp_path / "data", [4500]))
    notes = "".join(prepare(data, {
        "task": "none", "item_steps": [], "split": {
            "method": "time", "time": "frame", "valid": 0.2, "test": 0.0
        }
    }).notes)
    assert "前の区間と同じ音を含む 1 件を除きました" in notes
    assert "分かれています" not in notes


def test_random_split_of_parts_is_warned(tmp_path: Path) -> None:
    """
    区間を無作為に分けると, 同じ録音が両方に入ることと, 分け方を伝える
    """
    data = load_pairs(write_pairs(tmp_path / "data", [6000] * 4))
    message = "".join(prepare(data, {
        "task": "none", "item_steps": [],
        "split": {"method": "random", "valid": 0.3, "test": 0.0}
    }).notes)
    assert "録音の区間が、学習用と検証用などに分かれています" in message
    assert "分割を「グループごと」(列 file)にしてください" in message


def write_table(root: Path, rows: list[str]) -> None:
    """
    正解の表を書く関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    rows: list[str]
        見出しと行

    Returns
    ----------
    None
    """
    (root / "metadata.csv").write_text("\n".join(rows) + "\n", "utf-8")


def test_recordings_of_one_answer_stay_together(tmp_path: Path) -> None:
    """
    1 つの雑音の無い音声に違う雑音を足した録音は, 同じまとまりとして分割する
    """
    root = tmp_path / "data"
    for index in range(6):
        write_wave(root / f"noisy/{index}.wav", noise(2500, seed=index), RATE)
    for index in range(3):
        write_wave(root / f"clean/{index}.wav",
                   noise(2500, seed=50 + index), RATE)
    write_table(root, ["file_name,clean_file"] + [
        f"noisy/{index}.wav,clean/{index // 2}.wav" for index in range(6)
    ])
    data = load_data(root, loader="audio_folder", split_seconds=1)
    assert set(data.frame["sound_group"]) == {
        "noisy/0.wav", "noisy/2.wav", "noisy/4.wav"
    }
    split = sounds_split(data.frame)
    assert split["column"] == "sound_group"
    recipe = {
        "task": "none", "target": "clean_file", "split": split,
        "target_steps": [{"op": "align_audio"}], "item_steps": [
            {"op": "resample", "rate": RATE},
            {"op": "mix_channels", "channels": 1},
            {"op": "fix_length", "seconds": 1}
        ]
    }
    assert "分かれています" not in "".join(prepare(data, recipe).notes)
    export_dataset(data, recipe, tmp_path / "out")
    answers = np.load(tmp_path / "out/valid_target_items.npy")
    assert answers.shape == (6, 1, 1000)

    # 録音ごとに分けると, 同じ正解が両方に入ることを伝える
    recipe["split"] = {**split, "column": "file"}
    assert "まとまり (同じ相手の音を使う録音) の区間が、" in "".join(
        prepare(data, recipe).notes
    )


def test_one_value_per_recording_is_told(tmp_path: Path) -> None:
    """
    録音 1 本に 1 つの値を付けた列があれば, どの区間も同じ答えになることを伝える
    """
    root = tmp_path / "data"
    for index in range(4):
        write_wave(root / f"{'ab'[index % 2]}/{index}.wav",
                   noise(2500, seed=index), RATE)
    write_table(root, ["file_name,speed"] + [
        f"{'ab'[index % 2]}/{index}.wav,{index}" for index in range(4)
    ])
    data = load_data(root, loader="audio_folder", split_seconds=1)
    assert data.frame["speed"].tolist() == [
        str(index) for index in (0, 2, 1, 3) for _ in range(3)
    ] or len(data.frame) == 12
    assert "値を付けた列 (label、speed) を正解にすると" in codes(data)[
        "split_sounds"
    ]


def test_silence_of_short_recordings_is_told(tmp_path: Path) -> None:
    """
    短い録音に足した無音の割合が大きければ, 誤差が小さく出る量と, 無音を減らせる長
    さを伝える. 伝えた長さにすると, 注意は出ない
    """
    counts = [400, 500, 600, 5000]
    root = write_pairs(tmp_path / "data", counts)
    data = load_pairs(root)
    silent = data.frame["silence"].tolist()
    assert np.allclose(silent, [0.6, 0.5, 0.4, 0, 0, 0, 0, 0])
    last = data.load_item(0)["samples"]
    assert len(last) == 1000 and last[:400].all() and not last[400:].any()
    message = codes(data)["silent_parts"]
    assert "録音 3 本は 1 秒より短い" in message
    assert "無音は全体の 19% です" in message and "約 10% 小さく" in message
    assert "を 0.6 秒以下にすると" in message
    assert "silent_parts" not in codes(load_pairs(root, 0.6))


def test_too_few_parts_are_told(tmp_path: Path) -> None:
    """
    検証用の区間を作れないほど少なければ, 短く分けることを伝える
    """
    data = load_pairs(write_pairs(tmp_path / "data", [1200]))
    assert "区間が 2 件しか無いので" in codes(data)["few_parts"]
    assert "few_parts" not in codes(load_pairs(tmp_path / "data", 0.2))


def test_long_recordings_can_be_split(tmp_path: Path) -> None:
    """
    分けずに長い録音を読んだら, 分ける設定を伝える. 短い音では伝えない
    """
    root = write_pairs(tmp_path / "data", [31_000, 31_000])
    data = load_data(root, loader="audio_folder", folders="pair")
    message = codes(data)["long_sounds"]
    assert "一番長い音は 31 秒あります" in message
    assert "「録音を分ける長さ (秒)」に秒数を入れると" in message
    assert "file" not in data.frame.columns
    assert "long_sounds" not in codes(load_pairs(root, 10))
    data = load_data(write_pairs(tmp_path / "short", [500] * 2),
                     loader="audio_folder", folders="pair", split_seconds="")
    assert "long_sounds" not in codes(data) and len(data.frame) == 2


def test_pairs_read_as_classes_are_still_told(tmp_path: Path) -> None:
    """
    クラスとして読んだ録音の組は, 区間に分けても, 組として読めることを伝える
    """
    root = write_pairs(tmp_path / "data", [2500] * 3)
    data = load_data(root, loader="audio_folder", split_seconds=1)
    assert "組あります" in codes(data)["pairable_files"]


@pytest.mark.parametrize("seconds", [0, -1, "短く", float("nan"), "inf"])
def test_bad_seconds_are_refused(seconds: Any, tmp_path: Path) -> None:
    """
    0 より大きい数でない長さは, 設定の名前を挙げて止める
    """
    root = write_pairs(tmp_path / "data", [500] * 2)
    with pytest.raises(ValueError, match="録音を分ける長さ .* 0 より大きい数"):
        load_pairs(root, seconds)


def test_unsplittable_data_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    録音の全体に付いた区間の表と組の配列があるとき, 列の名前が重なるときと, 件数が多
    すぎるときは, 理由を挙げて止める
    """
    root = write_pairs(tmp_path / "data", [2500] * 3)
    with monkeypatch.context() as patch:
        patch.setattr(longsounds, "MAX_FILES", 5)
        with pytest.raises(ValueError, match="上限の 5 件を超えます"):
            load_pairs(root)
    write_table(root, ["file_name,start", "mix/00.wav,1"])
    with pytest.raises(ValueError, match="列 start は、録音を分けるとき"):
        load_pairs(root)
    (root / "metadata.csv").unlink()
    segments = root / "segments.csv"
    segments.write_text("file_name,start,end,label\nmix/00.wav,0,1,a\n",
                        "utf-8")
    with pytest.raises(ValueError, match="区間の表 segments.csv があるデータ"):
        load_pairs(root)
    segments.unlink()
    for index in range(3):
        (root / "pose").mkdir(exist_ok=True)
        np.save(root / f"pose/{index:02}.npy", np.zeros((4, 2)))
    with pytest.raises(ValueError, match="組の配列 pose があるデータ"):
        load_pairs(root)


def test_unreadable_recordings_keep_their_reason(tmp_path: Path) -> None:
    """
    読めない録音は 1 行のまま理由を残し, ほかの録音は分ける
    """
    root = write_pairs(tmp_path / "data", [2500] * 3)
    (root / "mix/01.wav").write_bytes(b"broken")
    data = load_pairs(root)
    row = data.frame[data.frame["file"] == "mix/01.wav"]
    assert row["path"].tolist() == ["mix/01.wav"]
    assert row["error"].notna().all()
    assert len(data.frame) == 7
    assert "録音 2 本を、1 秒ごとの 6 件" in codes(data)["split_sounds"]


def test_links_outside_are_refused(tmp_path: Path) -> None:
    """
    外を指すリンクの録音は, 区間の場所を付けても読まない
    """
    root = write_pairs(tmp_path / "data", [2500] * 3)
    write_wave(tmp_path / "secret.wav", noise(2500), RATE)
    (root / "mix/03.wav").symlink_to(tmp_path / "secret.wav")
    write_wave(root / "bass/03.wav", noise(2500), RATE)
    data = load_pairs(root)
    with pytest.raises(ValueError, match="外を指す"):
        data.file_loader("mix/03.wav#t=0,1")


def test_steps_and_notes_read_parts(tmp_path: Path) -> None:
    """
    区間の場所を渡した前処理は区間だけを読み, 書き出しの注意は, 組の相手の区間の周波
    数の違いを見つける
    """
    root = write_pairs(tmp_path / "data", [2500] * 3)
    write_wave(root / "bass/02.wav", noise(5000), 2 * RATE)
    data = load_pairs(root)
    steps = [{"op": "resample", "rate": 500}]
    recipe = {
        "task": "none", "split": sounds_split(data.frame), "item_steps": steps,
        "materials": [{"name": "bass", "kind": "audio", "column": "bass",
                       "item_steps": steps}],
    }
    assert "そろっていません" not in "".join(prepare(data, recipe).notes)
    export_dataset(data, recipe, tmp_path / "out")
    place = root / data.frame["path"].iloc[2]
    item = load_dataset(tmp_path / "out").transform_item(place)
    assert item.shape == (1, 500)
    recipe["materials"][0]["item_steps"] = []
    notes = "".join(prepare(data, recipe, read_items=False).notes)
    assert "音声の標本化の周波数がそろっていません" in notes
