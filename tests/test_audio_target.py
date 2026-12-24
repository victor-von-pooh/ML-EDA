"""
音声の正解 (正解の表が指す正解の音声と, 正解の音声を入力にそろえる手順
align_audio) のテスト
"""
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from ml_eda import (
    ENTRY_KIND_NAMES, STEP_NAMES, align_target_audio, describe_target_steps,
    export_dataset, load_data, load_dataset, load_recipe, model_inputs,
    prepare, profile
)

# 雑音の除去のレシピの 1 件ごとの前処理 (16 kHz, 1 チャンネル, 0.5 秒)
ITEM_STEPS = [
    {"op": "resample", "rate": 16000},
    {"op": "mix_channels", "channels": 1},
    {"op": "fix_length", "seconds": 0.5},
]


def write_wave(
    path: Path, samples: np.ndarray, rate: int = 8000
) -> None:
    """
    16 bit の PCM の音を書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    samples: np.ndarray
        (標本の数,) か (標本の数, チャンネル) の -1 から 1 の値
    rate: int = 8000
        標本化の周波数

    Returns
    ----------
    None
    """
    # チャンネルの軸をそろえてから 16 bit の整数に
    path.parent.mkdir(parents=True, exist_ok=True)
    values = samples.reshape(len(samples), -1)
    numbers = np.round(np.clip(values, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(values.shape[1])
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(numbers.tobytes())


def tone(index: int, seconds: float = 1.0, rate: int = 8000) -> np.ndarray:
    """
    件ごとに高さの違う音を返す関数

    Parameters
    ----------
    index: int
        件の番号
    seconds: float = 1.0
        長さ (秒)
    rate: int = 8000
        標本化の周波数

    Returns
    ----------
    samples: np.ndarray
        (標本の数,) の float64
    """
    # 220 Hz から 20 Hz ずつ上げる
    times = np.arange(int(round(rate * seconds))) / rate
    samples = 0.5 * np.sin(2 * np.pi * (220 + 20 * index) * times)

    return samples


def write_pairs(root: Path, count: int = 10, stereo: bool = False) -> None:
    """
    雑音の入った音声と雑音の無い音声の対と, 正解の表を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ (noisy/ と clean/ に分けて置く)
    count: int = 10
        対の数
    stereo: bool = False
        雑音の入った音声を 2 チャンネルにするか

    Returns
    ----------
    None
    """
    # 正解の列の名前は使う人が決める (ここでは clean)
    rng = np.random.default_rng(0)
    rows = ["file_name,clean"]
    for index in range(count):
        clean = tone(index)
        noisy = clean + 0.1 * rng.standard_normal(len(clean))
        if stereo:
            noisy = np.stack([noisy, noisy], axis=1)
        write_wave(root / "clean" / f"{index:02d}.wav", clean)
        write_wave(root / "noisy" / f"{index:02d}.wav", noisy)
        rows.append(f"noisy/{index:02d}.wav,clean/{index:02d}.wav")
    (root / "metadata.csv").write_text("\n".join(rows) + "\n")


def recipe(**extra: object) -> dict:
    """
    雑音の除去のレシピを返す関数

    Parameters
    ----------
    **extra: object
        上書きする欄

    Returns
    ----------
    found: dict
        目的変数 clean, 3 つの 1 件ごとの前処理, align_audio のレシピ
    """
    # 分割は無作為
    found = {
        "target": "clean", "item_steps": [dict(s) for s in ITEM_STEPS],
        "target_steps": [{"op": "align_audio"}],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
        **extra,
    }

    return found


def test_load_skips_target_audio(tmp_path: Path) -> None:
    """
    正解の表が正解として指す音声を入力の件にせず, 列の値を音声の場所に
    そろえることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # noisy/ と clean/ に分けて置いても, clean はクラスにならない
    write_pairs(tmp_path)
    data = load_data(tmp_path, loader="audio_folder")
    assert len(data.frame) == 10
    assert "label" not in data.frame.columns
    assert data.frame["path"].str.startswith("noisy/").all()
    assert data.frame["clean"].iloc[0] == "clean/00.wav"
    record = data.source["metadata"]
    assert record["missing"] == 0
    assert record["target_audio"] == {
        "columns": ["clean"], "files": 10, "missing": 0,
        "missing_examples": [],
    }

    # 正解の音声は読み込みの file_loader で読める
    audio = data.file_loader("clean/00.wav")
    assert audio["sample_rate"] == 8000
    assert audio["samples"].shape == (8000, 1)


def test_load_marks_missing_target_audio(tmp_path: Path) -> None:
    """
    見つからない音声を指す値を欠損にし, 気付きで伝えることを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 書き間違えた 1 行と, 外を指す 1 行. 先頭の ./ と \\ は当てる
    write_pairs(tmp_path, count=4)
    (tmp_path / "metadata.csv").write_text(
        "file_name,clean\n"
        "noisy/00.wav,./clean/00.wav\n"
        "noisy/01.wav,clean\\01.wav\n"
        "noisy/02.wav,clean/2.wav\n"
        "noisy/03.wav,../clean/03.wav\n"
    )
    data = load_data(tmp_path, loader="audio_folder")
    values = dict(zip(data.frame["path"], data.frame["clean"]))
    assert values["noisy/00.wav"] == "clean/00.wav"
    assert values["noisy/01.wav"] == "clean/01.wav"
    assert values["noisy/02.wav"] is None
    assert values["noisy/03.wav"] is None

    # 指されなかった正解の音声は入力の件に残る (表に行の無い音声)
    assert set(data.frame["path"]) == {
        "noisy/00.wav", "noisy/01.wav", "noisy/02.wav", "noisy/03.wav",
        "clean/02.wav", "clean/03.wav",
    }
    found = {
        item["code"]: item for item in profile(data)["findings"]
    }
    assert found["missing_target_audio"]["severity"] == "warning"
    assert "clean/2.wav" in found["missing_target_audio"]["message"]
    assert found["missing_target_audio"]["columns"] == ["clean"]


def test_load_keeps_text_columns(tmp_path: Path) -> None:
    """
    音声の場所でない値のある列 (文字起こしの文など) は, 正解の音声の列に
    しないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 つでも音声の場所でない値があれば, 文字のまま
    write_wave(tmp_path / "a.wav", tone(0))
    write_wave(tmp_path / "b.wav", tone(1))
    (tmp_path / "metadata.csv").write_text(
        "file_name,text\na.wav,b.wav\nb.wav,hello\n"
    )
    data = load_data(tmp_path, loader="audio_folder")
    assert list(data.frame["path"]) == ["a.wav", "b.wav"]
    assert list(data.frame["text"]) == ["b.wav", "hello"]
    assert "target_audio" not in data.source["metadata"]


def test_load_stops_without_inputs(tmp_path: Path) -> None:
    """
    全ての音声が正解の音声のときに止まることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 つの音声が互いを正解として指す
    write_wave(tmp_path / "a.wav", tone(0))
    write_wave(tmp_path / "b.wav", tone(1))
    (tmp_path / "metadata.csv").write_text(
        "file_name,clean\na.wav,b.wav\nb.wav,a.wav\n"
    )
    with pytest.raises(ValueError, match="入力の音声を置いて"):
        load_data(tmp_path, loader="audio_folder")


def test_export_aligns_target_audio(tmp_path: Path) -> None:
    """
    正解の音声を入力と同じ形にそろえて書き出し, モデルの入力が音声の
    正解とチャンネルの数を返すことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 8 kHz の 1 秒を 16 kHz の 0.5 秒にそろえる (入力は 2 チャンネル)
    write_pairs(tmp_path / "data", stereo=True)
    data = load_data(tmp_path / "data", loader="audio_folder")
    export_dataset(data, recipe(), tmp_path / "set")
    dataset = load_dataset(tmp_path / "set")
    x, y = dataset.arrays("train")
    assert x.shape == y.shape == (8, 1, 8000)
    assert y.dtype == np.float32
    assert dataset.recipe["target_steps"][0]["state"] == {}

    # 書き出しの正解は, 公開の関数で 1 件をそろえたものと同じ
    frame = dataset.frames["train"]
    first = tmp_path / "data" / frame["clean"].iloc[0]
    aligned = align_target_audio(first, dataset.recipe["item_steps"])
    assert np.array_equal(aligned, y[0])
    assert aligned.shape == (1, 8000)

    # モデルの入力は音声の正解で, 出す値の数はチャンネルの数
    inputs = model_inputs(tmp_path / "set")
    assert inputs["target_kind"] == "audio"
    assert inputs["outputs"] == 1
    assert inputs["classes"] is None
    assert inputs["inputs"][0]["shape"] == [None, 1, 8000]
    assert ENTRY_KIND_NAMES["audio"] == "音声"
    json.dumps(inputs)


def test_align_needs_item_steps(tmp_path: Path) -> None:
    """
    音声を変える 3 つの手順のどれかが無いレシピと, 特徴の抽出のある
    レシピで, 中身を読む前に止まることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 長さをそろえない
    write_pairs(tmp_path, count=4)
    data = load_data(tmp_path, loader="audio_folder")
    with pytest.raises(ValueError, match="長さの統一"):
        prepare(data, recipe(item_steps=ITEM_STEPS[:2]))

    # 特徴の抽出の後ろの入力は波形でない
    steps = [*ITEM_STEPS, {"op": "pretrained_feature_extractor",
                           "model": "x"}]
    with pytest.raises(ValueError, match="一緒に"):
        prepare(data, recipe(item_steps=steps))

    # 引数は持たない. タスクを決めたレシピでは使えない
    with pytest.raises(ValueError, match="対応していない引数"):
        load_recipe(recipe(target_steps=[{"op": "align_audio", "rate": 1}]))
    with pytest.raises(ValueError, match="task: none"):
        load_recipe(recipe(task="regression"))
    with pytest.raises(ValueError, match="長さの統一"):
        align_target_audio(tmp_path / "clean" / "00.wav", ITEM_STEPS[:2])


def test_align_needs_audio(tmp_path: Path) -> None:
    """
    音声でないデータと, 正解の音声の場所でない目的変数で止まることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 表のデータでは使えない
    (tmp_path / "t.csv").write_text("a,b\n1,x.wav\n2,y.wav\n3,z.wav\n")
    table = load_data(tmp_path / "t.csv")
    with pytest.raises(ValueError, match="音声のデータだけ"):
        prepare(table, recipe(target="b", item_steps=[]))

    # 文の列を目的変数にすると, 正解の音声の場所を書くよう案内する
    root = tmp_path / "speech"
    for index in range(5):
        write_wave(root / f"{index}.wav", tone(index))
    (root / "metadata.csv").write_text(
        "file_name,text\n" + "".join(
            f"{index}.wav,hello {index}\n" for index in range(5)
        )
    )
    data = load_data(root, loader="audio_folder")
    with pytest.raises(ValueError, match="正解の音声の場所の列ではありません"):
        prepare(data, recipe(target="text"))


def test_align_reports_unreadable_target(tmp_path: Path) -> None:
    """
    読めない正解の音声で, 場所を添えて止まることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 読み込んだ後に正解の音声を壊す
    write_pairs(tmp_path, count=5)
    data = load_data(tmp_path, loader="audio_folder")
    for path in (tmp_path / "clean").iterdir():
        path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="正解の音声 clean/0"):
        prepare(data, recipe())


def test_align_names() -> None:
    """
    正解の音声を入力にそろえる手順の名前と一覧を確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 画面の名前は約束の名前
    assert STEP_NAMES["align_audio"] == "正解の音声を入力にそろえる"
    steps = {step["op"]: step for step in describe_target_steps()}
    assert steps["align_audio"]["kinds"] == ["audio"]


def test_load_ignores_copies_of_file_name(tmp_path: Path) -> None:
    """
    file_name の写しの列と, 読み込みが作る列と重なる列を正解の音声の列に
    しないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 自分を指すだけの列は文字のまま
    write_wave(tmp_path / "a.wav", tone(0))
    write_wave(tmp_path / "b.wav", tone(1))
    (tmp_path / "metadata.csv").write_text(
        "file_name,audio\na.wav,a.wav\nb.wav,b.wav\n"
    )
    data = load_data(tmp_path, loader="audio_folder")
    assert list(data.frame["audio"]) == ["a.wav", "b.wav"]
    assert "target_audio" not in data.source["metadata"]

    # 読み込みが作る列と重なる列は, 正解の表の決まりどおりに止める
    (tmp_path / "metadata.csv").write_text(
        "file_name,path\na.wav,a.wav\nb.wav,b.wav\n"
    )
    with pytest.raises(ValueError, match="読み込みが作る列と名前が重なります"):
        load_data(tmp_path, loader="audio_folder")


def test_load_tells_skipped_audio(tmp_path: Path) -> None:
    """
    正解の音声として外した音声の数を気付きで伝え, 見つからない音声を指す
    行を行の数で数えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 つの正解の音声の列が, 同じ行で同じ見つからない音声を指す
    write_pairs(tmp_path, count=3)
    (tmp_path / "metadata.csv").write_text(
        "file_name,clean,reference\n"
        "noisy/00.wav,clean/00.wav,clean/x.wav\n"
        "noisy/01.wav,clean/x.wav,clean/x.wav\n"
        "noisy/02.wav,clean/02.wav,clean/01.wav\n"
    )
    data = load_data(tmp_path, loader="audio_folder")
    record = data.source["metadata"]["target_audio"]
    assert record["columns"] == ["clean", "reference"]
    assert record["files"] == 3
    assert record["missing"] == 2
    assert record["missing_examples"] == ["clean/x.wav"]
    found = {
        item["code"]: item for item in profile(data)["findings"]
    }
    assert found["target_audio_items"]["severity"] == "info"
    assert "3 件の音声" in found["target_audio_items"]["message"]
    assert "2 行" in found["missing_target_audio"]["message"]


def test_prepare_warns_shared_target(tmp_path: Path) -> None:
    """
    1 つの正解の音声を指す件が分割をまたぐと気付きを出し, 正解の音声の
    列で分けると出さないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 つの正解の音声に, 雑音の強さの違う 4 件
    rng = np.random.default_rng(1)
    rows = ["file_name,clean"]
    for index in range(5):
        write_wave(tmp_path / "clean" / f"{index}.wav", tone(index))
        for level in range(4):
            noisy = tone(index) + 0.05 * level * rng.standard_normal(8000)
            name = f"noisy/{index}_{level}.wav"
            write_wave(tmp_path / name, noisy)
            rows.append(f"{name},clean/{index}.wav")
    (tmp_path / "metadata.csv").write_text("\n".join(rows) + "\n")
    data = load_data(tmp_path, loader="audio_folder")
    prepared = prepare(data, recipe(), read_items=False)
    codes = [item["code"] for item in prepared.findings]
    assert "target_overlap" in codes
    grouped = prepare(
        data, recipe(split={"method": "group", "column": "clean",
                            "valid": 0.2, "seed": 0}),
        read_items=False
    )
    assert "target_overlap" not in [
        item["code"] for item in grouped.findings
    ]


def test_align_checks_before_reading(tmp_path: Path) -> None:
    """
    中身を読まない確認でも目的変数を確かめ, そろえられない正解の音声で
    場所を添えて止まることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 音声の場所でない列を目的変数にすると, 中身を読む前に止まる
    write_pairs(tmp_path, count=5)
    data = load_data(tmp_path, loader="audio_folder")
    with pytest.raises(ValueError, match="正解の音声の場所の列ではありません"):
        prepare(data, recipe(target="duration"), read_items=False)

    # 3 チャンネルの正解の音声は 2 チャンネルにそろえられない
    for path in (tmp_path / "clean").iterdir():
        write_wave(path, np.stack([tone(0)] * 3, axis=1))
    steps = [dict(spec) for spec in ITEM_STEPS]
    steps[1]["channels"] = 2
    with pytest.raises(ValueError, match="正解の音声 clean/0.*チャンネル"):
        prepare(data, recipe(item_steps=steps))
