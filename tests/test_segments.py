"""
時間の区間の正解 (区間の表 segments.csv と, 区間の正解の手順
segment_frames) のテスト
"""
import json
import unicodedata
import wave
from pathlib import Path

import numpy as np
import pytest

from ml_eda import (
    SEGMENT_MIN_STEP, SEGMENTS_COLUMN, describe_target_steps, export_dataset,
    load_data, load_dataset, load_recipe, model_inputs, prepare, profile
)
from ml_eda import textunits
from ml_eda.segments import (
    encode_segments, frame_count, segment_array, segment_seconds
)


def write_wave(path: Path, seconds: float = 1.0, rate: int = 8000) -> None:
    """
    1 チャンネルの 16 bit の PCM の音を書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    seconds: float = 1.0
        長さ (秒)
    rate: int = 8000
        標本化の周波数

    Returns
    ----------
    None
    """
    # 440 Hz の音
    path.parent.mkdir(parents=True, exist_ok=True)
    times = np.arange(int(round(rate * seconds))) / rate
    numbers = np.round(0.5 * np.sin(2 * np.pi * 440 * times) * 32767)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(numbers.astype("<i2").tobytes())


def write_birds(root: Path) -> None:
    """
    区間の表の決まりを確かめる音声と区間の表を書く関数

    a は重なる 2 つの区間, b は区間の無い音声, c は長さ (0.5 秒) を
    超える区間, d は刻み (0.1 秒) の境目にかかる区間, e は 1 秒より長い
    音声の 1 秒を超える区間. f, g, h は全ての刻みが 2 つの種類の音声

    Parameters
    ----------
    root: Path
        書くディレクトリ

    Returns
    ----------
    None
    """
    # 音声の長さ
    for name in ("a", "b", "d", "f", "g", "h"):
        write_wave(root / f"{name}.wav")
    write_wave(root / "c.wav", 0.5)
    write_wave(root / "e.wav", 1.5)

    # 区間の表 (d の 0.80 から 0.84 は同じ行が 2 つ. 0.90 から 0.93 と
    # 0.93 から 0.96 は接する)
    rows = [
        ("a.wav", 0.0, 0.5, "speech"), ("a.wav", 0.3, 0.8, "music"),
        ("c.wav", 0.2, 0.9, "speech"),
        ("d.wav", 0.15, 0.36, "speech"), ("d.wav", 0.52, 0.58, "music"),
        ("d.wav", 0.61, 0.64, "music"), ("d.wav", 0.80, 0.84, "speech"),
        ("d.wav", 0.80, 0.84, "speech"), ("d.wav", 0.90, 0.93, "speech"),
        ("d.wav", 0.93, 0.96, "speech"),
        ("e.wav", 0.9, 1.4, "music"),
    ]
    rows += [(f"{name}.wav", 0.0, 1.0, label) for name in ("f", "g", "h")
             for label in ("speech", "music")]
    lines = ["file_name,start,end,label"] + [
        f"{file},{start},{end},{label}" for file, start, end, label in rows
    ]
    (root / "segments.csv").write_text("\n".join(lines) + "\n",
                                       encoding="utf-8")


def segment_recipe(**step: float) -> dict:
    """
    区間を刻みごとのクラスにするレシピを返す関数

    Parameters
    ----------
    **step: float
        区間の正解の手順の引数 (step)

    Returns
    ----------
    recipe: dict
        目的変数 segments, 1 秒にそろえる 1 件ごとの前処理, 区間の正解の
        手順のレシピ
    """
    # 音声は 1 秒にそろえるだけ. タスクは書かない (none)
    recipe = {
        "target": "segments",
        "item_steps": [{"op": "fix_length", "seconds": 1.0}],
        "target_steps": [{"op": "segment_frames", **step}],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }

    return recipe


# 刻み 0.1 秒で 1 秒にそろえたときの, 音声ごとの 1 が立つ刻みの番号
# (music, speech の順)
EXPECTED = {
    "a.wav": ([3, 4, 5, 6, 7], [0, 1, 2, 3, 4]),
    "b.wav": ([], []),
    "c.wav": ([], [2, 3, 4]),
    "d.wav": ([5], [1, 2, 3, 9]),
    "e.wav": ([9], []),
    "f.wav": (list(range(10)), list(range(10))),
    "g.wav": (list(range(10)), list(range(10))),
    "h.wav": (list(range(10)), list(range(10))),
}


def expected_array(path: str) -> list:
    """
    音声の刻みごとのクラスの配列の期待の値を返す関数

    Parameters
    ----------
    path: str
        音声の場所

    Returns
    ----------
    array: list
        (10, 2) の 0 と 1 の入れ子のリスト (music, speech の順)
    """
    # 番号の刻みに 1
    array = np.zeros((10, 2), dtype=np.uint8)
    for column, frames in enumerate(EXPECTED[path]):
        array[frames, column] = 1

    return array.tolist()


def test_segments_table(tmp_path: Path) -> None:
    """
    直下の segments.csv の区間が音声ごとの区間の列に入り, 長さを超える区間
    と音声の無い行が気付きになることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 下のフォルダの音声, ./ と \ の書き方, 重なる区間, 区間の無い音声,
    # 長さを超える区間, 音声の無い行, 種類の前後の空白, 使わない列, 全て
    # 空の行
    root = tmp_path / "meeting"
    for name in ("x/0.wav", "x/1.wav", "2.wav"):
        write_wave(root / name)
    write_wave(root / "3.wav", 0.5)
    (root / "segments.csv").write_text(
        "file_name,start,end,label,speaker\n"
        "./x/0.wav,0.5,0.9, speech ,tanaka\n"
        "x\\0.wav,0.1,0.6,speech,sato\n"
        "x/0.wav,0.2,0.4,laugh,\n"
        "3.wav,0.25,0.75,speech,\n"
        "ghost.wav,0,1,speech,\n"
        ",,,,\n",
        encoding="utf-8"
    )
    data = load_data(root)
    rows = data.frame.set_index("path")["segments"].map(json.loads)
    assert rows.to_dict() == {
        "2.wav": [],
        "3.wav": [{"start": 0.25, "end": 0.5, "label": "speech"}],
        "x/0.wav": [
            {"start": 0.1, "end": 0.6, "label": "speech"},
            {"start": 0.2, "end": 0.4, "label": "laugh"},
            {"start": 0.5, "end": 0.9, "label": "speech"},
        ],
        "x/1.wav": [],
    }
    assert data.source["segments"] == {
        "rows": 5, "clipped": 1,
        "clipped_examples": ["3.wav の区間の終わり 0.75 秒 (音声は 0.5 秒)"],
        "missing": 1, "missing_examples": ["ghost.wav"],
    }

    # 分析の気付き (切った区間 1 行と, 音声の無い行 1 行)
    result = profile(data)
    json.dumps(result)
    found = {item["code"]: item for item in result["findings"]}
    assert found["segments_over_length"]["severity"] == "info"
    assert "1 行" in found["segments_over_length"]["message"]
    assert found["missing_segment_audio"]["severity"] == "warning"
    assert "ghost.wav" in found["missing_segment_audio"]["message"]

    # 日本語の名前と種類は NFC にそろえて比べる
    kana = tmp_path / "kana"
    write_wave(kana / unicodedata.normalize("NFD", "が.wav"))
    (kana / "segments.csv").write_text(
        "file_name,start,end,label\n"
        + unicodedata.normalize("NFC", "が.wav") + ",0,0.5,"
        + unicodedata.normalize("NFD", "がちょう") + "\n",
        encoding="utf-8"
    )
    loaded = json.loads(load_data(kana).frame["segments"].iloc[0])
    assert loaded[0]["label"] == unicodedata.normalize("NFC", "がちょう")

    # 正解の表と一緒に持てる. 更新時刻は最も新しい表の時刻
    (root / "metadata.csv").write_text("file_name,text\n2.wav,hello\n",
                                       encoding="utf-8")
    both = load_data(root)
    assert both.frame.set_index("path").loc["2.wav", "text"] == "hello"
    assert "segments" in both.frame.columns
    assert both.source["modified"] == max(
        place.stat().st_mtime
        for place in (root, root / "metadata.csv", root / "segments.csv")
    )

    # 表の無いディレクトリと, ファイル 1 つは今までどおり
    assert "segments" not in load_data(root / "2.wav").frame.columns
    plain = tmp_path / "plain"
    write_wave(plain / "0.wav")
    assert "segments" not in load_data(plain).source


def test_segments_errors(tmp_path: Path) -> None:
    """
    読めない行のある区間の表が, 何が悪いかを書いたエラーで止まることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 表ごとのエラーの文
    root = tmp_path / "meeting"
    write_wave(root / "0.wav")
    write_wave(root / "1.wav", 0.5)
    table = root / "segments.csv"
    cases = (
        ('file_name,start,end,label\n"0.wav,0,1,a\n', "読めません"),
        ("file_name,start,label\n0.wav,0,a\n", "列 end がありません"),
        ("file,start,end,label\n0.wav,0,1,a\n",
         "列 file は、正解の表 metadata.csv と同じ列 file_name に"),
        ("file_name,start,end,label\n,0,1,a\n",
         "列 file_name か label が空の行が 1"),
        ("file_name,start,end,label\n0.wav,0,1,\n",
         "列 file_name か label が空"),
        ("file_name,start,end,label\n0.wav,abc,1,a\n0.wav,0,,a\n",
         "秒の数でない行が 2 行.*0.wav の abc から 1"),
        ("file_name,start,end,label\n0.wav,inf,1,a\n", "秒の数でない行"),
        ("file_name,start,end,label\n0.wav,-0.1,1,a\n", "0 より小さい行"),
        ("file_name,start,end,label\n0.wav,0.5,0.5,a\n0.wav,0.6,0.2,a\n",
         "start が end 以上の行が 2 行"),
        ("file_name,start,end,label\n1.wav,0.5,0.9,a\n",
         "音声の長さ以上の行が 1 行.*1.wav の区間の始まり 0.5 秒"),
    )
    for content, message in cases:
        table.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=message) as error:
            load_data(root)
        assert str(tmp_path) not in str(error.value)

    # 正解の表の列と名前が重なる
    table.write_text("file_name,start,end,label\n0.wav,0,1,a\n",
                     encoding="utf-8")
    (root / "metadata.csv").write_text("file_name,segments\n0.wav,x\n",
                                       encoding="utf-8")
    with pytest.raises(ValueError, match="列 segments は"):
        load_data(root)
    (root / "metadata.csv").unlink()

    # 外を指すリンクの表は, 外を指すリンクの先も読む設定のときだけ
    outside = tmp_path / "outside.csv"
    outside.write_text("file_name,start,end,label\n0.wav,0,1,a\n",
                       encoding="utf-8")
    table.unlink()
    table.symlink_to(outside)
    with pytest.raises(ValueError, match="segments.csv"):
        load_data(root)
    data = load_data(root, follow_links=True)
    assert json.loads(data.frame.set_index("path").loc["0.wav", "segments"])


def test_segment_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    区間が刻みごとのクラスの配列で書き出され, 当てはめた値, 残した区間,
    モデルの入力が決まりどおりになることを確認する関数 (transformers を
    使わない)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    # transformers が無くても書き出せる
    monkeypatch.setattr(textunits, "has_pretrained", lambda: False)
    root = tmp_path / "birds"
    write_birds(root)
    data = load_data(root)
    info = export_dataset(data, segment_recipe(step=0.1), tmp_path / "ds")

    # 分割ごとの正解の配列 (表の行と同じ数). タスクの注意は出さない
    assert info["task"] == "none" and info["target"] == "segments"
    assert not any("タスク" in note for note in info["notes"])
    assert sum(split["rows"] for split in info["splits"].values()) == 8
    for name, split in info["splits"].items():
        assert split["target_items"] == f"{name}_target_items.npy"
        assert split["target_shape"] == [split["rows"], 10, 2]

    # 1 件は (刻みの数, クラスの数) の 0 と 1. 表の行と並びがそろう
    dataset = load_dataset(tmp_path / "ds")
    for name in info["splits"]:
        x, y = dataset.arrays(name)
        assert x.shape[1:] == (1, 8000)
        assert y.dtype == np.uint8 and y.shape == (len(x), 10, 2)
        paths = dataset.frames[name]["path"].tolist()
        assert [row.tolist() for row in y] == [
            expected_array(path) for path in paths
        ]

    # 当てはめた値 (学習用の種類を名前の順に, 刻みの秒, そろえた秒数)
    state = dataset.recipe["target_steps"][0]["state"]
    assert state == {
        "classes": ["music", "speech"], "step": 0.1, "seconds": 1.0
    }

    # 区間そのもの (秒) は分割の表の目的変数の列に残る (長さで切った後)
    frames = {
        path: json.loads(value)
        for frame in dataset.frames.values()
        for path, value in zip(frame["path"], frame["segments"])
    }
    assert frames["c.wav"] == [{"start": 0.2, "end": 0.5, "label": "speech"}]
    assert frames["b.wav"] == []
    assert len(frames["d.wav"]) == 7

    # モデルの入力は区間の正解, クラス, 刻みの秒と刻みの数 (刻みの数は
    # 書き出した正解の配列の 2 番目の軸). 入力はそのまま. 目的変数は
    # 公開の名前の区間の列
    result = model_inputs(tmp_path / "ds")
    json.dumps(result)
    assert result["target_kind"] == "segments"
    assert result["target"] == SEGMENTS_COLUMN
    assert result["classes"] == ["music", "speech"]
    assert result["outputs"] == 2
    assert result["target_segments"] == {
        "step": 0.1, "seconds": 1.0, "frames": 10
    }
    assert result["task"] is None and result["target_tokenizer"] is None
    assert result["target_sequence"] is None
    assert result["inputs"] == [
        {"name": "x", "shape": [None, 1, 8000], "dtype": "float32"}
    ]

    # 推論の 1 件には区間の正解の手順をかけない
    assert dataset.transform_item(str(root / "a.wav")).shape == (1, 8000)

    # 刻みの秒の既定は 0.02 秒 (1 秒で 50 刻み)
    info = export_dataset(data, segment_recipe(), tmp_path / "fine")
    assert info["splits"]["train"]["target_shape"][1:] == [50, 2]
    fine = load_dataset(tmp_path / "fine")
    assert fine.recipe["target_steps"][0]["state"]["step"] == 0.02
    assert model_inputs(tmp_path / "fine")["target_segments"] == {
        "step": 0.02, "seconds": 1.0, "frames": 50
    }

    # 下限ちょうどの刻みは書き出せる (1 秒で 200 刻み)
    info = export_dataset(
        data, segment_recipe(step=SEGMENT_MIN_STEP), tmp_path / "finest"
    )
    assert info["splits"]["train"]["target_shape"][1:] == [200, 2]
    assert model_inputs(tmp_path / "finest")["target_segments"] == {
        "step": 0.005, "seconds": 1.0, "frames": 200
    }


def test_segment_frames() -> None:
    """
    刻みの数, 刻みの境目にかかる区間, 同じ種類の重なり, そろえた秒数での
    切り方を確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 刻みの数 (丸めの誤差は割り切れたとみなし, 割り切れなければ切り上げ)
    assert frame_count(1.0, 0.02) == 50
    assert frame_count(3.0, 0.02) == 150
    assert frame_count(1.0, 0.03) == 34
    assert frame_count(0.01, 0.02) == 1

    # 半分ちょうどは 1, 半分未満は 0. 同じ行の 2 つは 2 度数えない.
    # 接する 2 つはつないで数える. そろえた秒数より後ろは切る
    state = {"classes": ["a", "b"], "step": 0.1, "seconds": 0.5}
    array = segment_array([
        (0.05, 0.12, "a"), (0.21, 0.24, "a"), (0.21, 0.24, "a"),
        (0.31, 0.33, "b"), (0.33, 0.36, "b"), (0.45, 2.0, "b"),
    ], state)
    assert array.dtype == np.uint8
    assert array.T.tolist() == [[1, 0, 0, 0, 0], [0, 0, 0, 1, 1]]

    # 割り切れない刻みの最後の刻みは, そろえた秒数の後ろにはみ出す
    # (はみ出した所は区間に入れない)
    state = {"classes": ["a"], "step": 0.3, "seconds": 1.0}
    assert segment_array([(0.85, 1.5, "a")], state).T.tolist() == [
        [0, 0, 0, 0]
    ]
    assert segment_array([(0.7, 1.0, "a")], state).T.tolist() == [
        [0, 0, 1, 0]
    ]

    # 1 件の値から. 学習用に無い種類は止める
    state = {"classes": ["a"], "step": 0.5, "seconds": 1.0}
    value = json.dumps([{"start": 0.0, "end": 0.5, "label": "a"}])
    assert encode_segments(value, {}, state).tolist() == [[1], [0]]
    unknown = json.dumps([{"start": 0.0, "end": 0.5, "label": "z"}])
    with pytest.raises(ValueError, match="区間の種類 z"):
        encode_segments(unknown, {}, state)

    # そろえる秒数は最後に長さをそろえる手順から
    assert segment_seconds([
        {"op": "resample", "rate": 16000},
        {"op": "pretrained_feature_extractor", "model": "m", "seconds": 2.5},
    ]) == 2.5
    assert segment_seconds([{"op": "fix_length", "seconds": 3}]) == 3.0


def test_segment_recipe_checks(tmp_path: Path) -> None:
    """
    区間の正解の手順の書き方, 種類, 1 件ごとの前処理, 目的変数, 種類の
    分かれ方のエラーを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 書き方のエラー
    step = {"op": "segment_frames"}
    base = {"target": "segments"}
    cases = (
        ([{**step, "step": 0}], "0 より大きい数"),
        ([{**step, "step": True}], "0 より大きい数"),
        ([{**step, "step": "0.1"}], "0 より大きい数"),
        ([{**step, "step": 0.001}], "0.005 秒以上"),
        ([{**step, "length": 3}], "length"),
        ([step, step], "1 つだけ"),
    )
    for steps, message in cases:
        with pytest.raises(ValueError, match=message):
            load_recipe({**base, "target_steps": steps})
    with pytest.raises(ValueError, match="task: none"):
        load_recipe({**base, "task": "classification",
                     "target_steps": [step]})

    # 刻みの秒の下限は, 手順を組む欄の引数の説明にも出す
    load_recipe({**base, "target_steps": [
        {**step, "step": SEGMENT_MIN_STEP}
    ]})
    described = {
        item["op"]: item for item in describe_target_steps()
    }["segment_frames"]
    assert "0.005 以上" in described["params"]["step"]

    # 音声だけで, 先頭を残して長さをそろえた音声にだけ使える (中身を読む
    # 前に止める)
    root = tmp_path / "birds"
    write_birds(root)
    data = load_data(root)
    table = load_data(root / "segments.csv")
    with pytest.raises(ValueError, match="音声のデータだけ"):
        prepare(table, {**segment_recipe(), "item_steps": []},
                read_items=False)
    cases = (
        ([{"op": "resample", "rate": 8000}], "長さをそろえる秒数"),
        ([{"op": "fix_length", "seconds": 1.0, "align": "center"}],
         "start にしてください"),
    )
    for item_steps, message in cases:
        with pytest.raises(ValueError, match=message):
            prepare(data, {**segment_recipe(), "item_steps": item_steps},
                    read_items=False)
    prepared = prepare(data, segment_recipe(), read_items=False)
    assert prepared.target == "segments"

    # 区間の並びでない列を目的変数にした
    with pytest.raises(ValueError, match="区間の並びの列ではありません"):
        prepare(data, {**segment_recipe(), "target": "path"})

    # 学習用に区間が無い. 検証用に学習用に無い種類がある (分割は区間の
    # 表に依らないので, 中身を読まない前処理の分割で置き方を決める)
    train = sorted(prepared.frames["train"]["path"])
    valid = sorted(prepared.frames["valid"]["path"])
    lines = ["file_name,start,end,label"]
    (root / "segments.csv").write_text(
        "\n".join(lines + [f"{path},0,0.5,a" for path in valid]) + "\n",
        encoding="utf-8"
    )
    with pytest.raises(ValueError, match="区間が 1 つもありません"):
        prepare(load_data(root), segment_recipe())
    (root / "segments.csv").write_text(
        "\n".join(lines + [f"{path},0,0.5,a" for path in train]
                  + [f"{path},0,0.5,z" for path in valid]) + "\n",
        encoding="utf-8"
    )
    with pytest.raises(ValueError, match="検証用: z"):
        prepare(load_data(root), segment_recipe())
