"""
音声と正解の文の組 (正解の表 metadata.csv と, 正解の文の手順 target_steps)
のテスト
"""
import json
import os
import sys
import types
import unicodedata
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import yaml

from ml_eda import (
    describe_target_steps, export_dataset, load_data, load_dataset,
    load_recipe, model_inputs, prepare, profile, suggest_target_length
)
from ml_eda import textunits
from ml_eda import targetprep
from ml_eda.itemprep import check_item_steps
from ml_eda.targetprep import common_prefix, encode_target


class FakeTokenizer:
    def __init__(
        self, pad: Optional[int] = 0, eos: Optional[int] = 3,
        limit: int = 512
    ):
        # 語から番号 (0 は詰め物, 1 と 2 は先頭の特別な番号, 3 は終わり)
        self.vocab = {"[PAD]": 0, "<s>": 1, "<ja>": 2, "</s>": 3,
                      "[UNK]": 4, "hello": 5, "world": 6, "number": 7}
        self.vocab.update({str(digit): 10 + digit for digit in range(10)})
        # 詰め物と終わりの番号, 特別な番号, 長さの上限を保存
        self.pad_token_id = pad
        self.eos_token_id = eos
        self.all_special_ids = [0, 1, 2, 3, 4]
        self.unk_token_id = 4
        self.model_max_length = limit

    def convert_ids_to_tokens(self, number: int) -> str:
        """
        番号を語に戻す関数

        Parameters
        ----------
        number: int
            番号

        Returns
        ----------
        word: str
            語
        """
        # 語の表を逆に引く
        word = {value: key for key, value in self.vocab.items()}[number]

        return word

    def __len__(self) -> int:
        """
        語彙の数を返す関数 (後から足した特別な番号を含む数をまねる)

        Parameters
        ----------
        None

        Returns
        ----------
        size: int
            語彙の数
        """
        # 語の表に 2 つ足した数
        size = len(self.vocab) + 2

        return size

    def __call__(
        self, text: Optional[str] = None, text_target: Optional[str] = None,
        add_special_tokens: bool = True
    ) -> dict:
        """
        文を, 先頭の 2 つの特別な番号と終わりの番号を付けた番号の並びに
        する関数 (切らず, 詰め物も入れない)

        Parameters
        ----------
        text: Optional[str] = None
            文
        text_target: Optional[str] = None
            正解の側の文 (text の代わりに渡す. 番号の付け方は同じ)
        add_special_tokens: bool = True
            特別な番号を付けるか

        Returns
        ----------
        encoded: dict
            input_ids
        """
        # 空白で区切り, 知らない語は 4
        text = text_target if text is None else text
        ids = [self.vocab.get(word, 4) for word in str(text).split()]
        encoded = {"input_ids": [1, 2, *ids, 3] if add_special_tokens
                   else ids}

        return encoded


class PrefixTokenizer(FakeTokenizer):
    @property
    def prefix_tokens(self) -> list[int]:
        """
        先頭に付ける番号を返す関数 (Whisper の tokenizer をまねる)

        Parameters
        ----------
        None

        Returns
        ----------
        prefix: list[int]
            始まりの番号 1 と, 言語と課題の番号
        """
        # set_prefix_tokens で決めた番号
        prefix = [1, *getattr(self, "extra", [])]

        return prefix

    def set_prefix_tokens(
        self, language: Optional[str] = None, task: Optional[str] = None
    ) -> None:
        """
        先頭の番号を言語と課題の番号にする関数 (Whisper の tokenizer の
        呼び方をまねる)

        Parameters
        ----------
        language: Optional[str] = None
            言語 (japanese だけを受ける)
        task: Optional[str] = None
            課題 (transcribe だけを受ける)

        Returns
        ----------
        None
        """
        # 知らない言語と課題はエラー. 番号は 8 (日本語) と 9 (書き起こし)
        if language not in (None, "japanese") or task not in (
            None, "transcribe"
        ):
            raise ValueError(f"Unsupported: {language} {task}")
        self.extra = [number for number, value in ((8, language),
                                                    (9, task)) if value]
        self.all_special_ids = [*self.all_special_ids, 8, 9]

    def __call__(
        self, text: Optional[str] = None, text_target: Optional[str] = None,
        add_special_tokens: bool = True
    ) -> dict:
        """
        文を, 始まり, 言語と課題, 文, 終わりの番号の並びにする関数

        Parameters
        ----------
        text: Optional[str] = None
            文
        text_target: Optional[str] = None
            正解の側の文 (text の代わりに渡す)
        add_special_tokens: bool = True
            特別な番号を付けるか

        Returns
        ----------
        encoded: dict
            input_ids
        """
        # 始まりの番号 1 の後に言語と課題の番号
        if not add_special_tokens:
            return super(PrefixTokenizer, self).__call__(
                text, text_target, False
            )
        ids = super(PrefixTokenizer, self).__call__(
            text, text_target
        )["input_ids"]
        encoded = {"input_ids": [1, *getattr(self, "extra", []), *ids[2:]]}

        return encoded


@pytest.fixture
def fake_hub(monkeypatch: pytest.MonkeyPatch) -> list:
    """
    transformers の代わりに偽の tokenizer を読み込ませる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    calls: list
        from_pretrained に渡した (モデル, 引数) の並び
    """
    # 偽の transformers (版と AutoTokenizer). revision はハッシュに固定
    # できたことにする
    calls: list = []

    def from_pretrained(model: str, **kwargs: Any) -> FakeTokenizer:
        calls.append((model, kwargs))
        return FakeTokenizer()

    module = types.ModuleType("transformers")
    module.__version__ = "9.9.9"  # type: ignore
    module.AutoTokenizer = types.SimpleNamespace(  # type: ignore
        from_pretrained=from_pretrained
    )
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setattr(textunits, "has_pretrained", lambda: True)
    monkeypatch.setattr(targetprep, "PREFIXED_CACHE", {})
    monkeypatch.setattr(targetprep, "CONFIG_CACHE", {})
    monkeypatch.setattr(textunits, "PRETRAINED_CACHE", {})
    monkeypatch.setattr(
        textunits, "pinned_revision", lambda model, revision: "a" * 40
    )

    return calls


def write_wave(path: Path, seconds: float = 0.2, rate: int = 8000) -> None:
    """
    1 チャンネルの 16 bit の PCM の短い音を書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    seconds: float = 0.2
        長さ (秒)
    rate: int = 8000
        標本化の周波数

    Returns
    ----------
    None
    """
    # 440 Hz の音
    path.parent.mkdir(parents=True, exist_ok=True)
    times = np.arange(int(rate * seconds)) / rate
    numbers = np.round(0.5 * np.sin(2 * np.pi * 440 * times) * 32767)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(numbers.astype("<i2").tobytes())


def write_transcripts(root: Path, count: int = 8) -> None:
    """
    音声と, 音声ごとの正解の文を書いた metadata.csv を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    count: int = 8
        音声の数

    Returns
    ----------
    None
    """
    # 0.wav から順に, 「hello number <番号>」の文
    lines = ["file_name,text"]
    for index in range(count):
        write_wave(root / f"{index}.wav")
        lines.append(f"{index}.wav,hello number {index}")
    (root / "metadata.csv").write_text("\n".join(lines) + "\n",
                                       encoding="utf-8")


def transcript_recipe(**step: Any) -> dict:
    """
    正解の文を学習済みのモデルの tokenizer で番号にするレシピを返す関数

    Parameters
    ----------
    **step: Any
        正解の文の手順の引数 (model を省くと org/whisper)

    Returns
    ----------
    recipe: dict
        目的変数 text, 長さをそろえる 1 件ごとの前処理, 正解の文の手順の
        レシピ
    """
    # 音声は長さをそろえるだけ. タスクは書かない (none)
    recipe = {
        "target": "text",
        "item_steps": [{"op": "fix_length", "seconds": 0.2}],
        "target_steps": [
            {"op": "pretrained_tokenizer", "model": "org/whisper", **step}
        ],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }

    return recipe


def test_metadata_table(tmp_path: Path) -> None:
    """
    直下の metadata.csv の列が音声の行に足され, 表に行の無い音声と音声の
    無い行が気付きになることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 下のフォルダの音声, ./ と \ の書き方, 表に無い音声, 音声の無い行,
    # 空白だけの文と NA の文, 行末の余分なカンマでできる名前の無い空の列
    root = tmp_path / "speech"
    for name in ("a/0.wav", "a/1.wav", "2.wav", "3.wav", "4.wav"):
        write_wave(root / name)
    (root / "metadata.csv").write_text(
        "file_name,text,speaker,\n"
        "./a/0.wav,hello world,07,\n"
        "a\\1.wav,NA,8,\n"
        "2.wav,  ,9,\n"
        "ghost.wav,nobody,1,\n"
        "A/0.wav,upper case,2,\n",
        encoding="utf-8"
    )
    data = load_data(root)
    rows = data.frame.set_index("path")
    assert rows.loc["a/0.wav", "text"] == "hello world"
    assert rows.loc["a/0.wav", "speaker"] == "07"
    assert rows.loc["a/1.wav", "text"] == "NA"
    assert rows["text"].isna().to_dict() == {
        "2.wav": True, "3.wav": True, "4.wav": True, "a/0.wav": False,
        "a/1.wav": False,
    }
    assert data.source["metadata"] == {
        "columns": ["text", "speaker"], "unlisted": 2, "missing": 2,
        "missing_examples": ["ghost.wav", "A/0.wav"],
    }

    # 分析の気付き (表に行の無い音声 2 件と, 音声の無い行 2 行)
    result = profile(data)
    json.dumps(result)
    found = {item["code"]: item for item in result["findings"]}
    assert "2 件" in found["unlisted_audio"]["message"]
    assert found["unlisted_audio"]["columns"] == ["text", "speaker"]
    assert "2 行" in found["missing_audio"]["message"]
    assert "ghost.wav" in found["missing_audio"]["message"]

    # ディスクの名前が NFD で表が NFC の日本語の名前も当てる
    kana = tmp_path / "kana"
    write_wave(kana / unicodedata.normalize("NFD", "が.wav"))
    (kana / "metadata.csv").write_text(
        "file_name,text\n" + unicodedata.normalize("NFC", "が.wav")
        + ",hello\n", encoding="utf-8"
    )
    assert load_data(kana).frame["text"].tolist() == ["hello"]

    # 表の無いディレクトリと, ファイル 1 つは今までどおり
    plain = tmp_path / "plain"
    write_wave(plain / "0.wav")
    assert "metadata" not in load_data(plain).source
    single = load_data(root / "2.wav")
    assert "text" not in single.frame.columns


def test_metadata_errors(tmp_path: Path) -> None:
    """
    読めない表, file_name の無い表, 同じ音声の行が 2 つある表, 読み込みの
    列と名前の重なる列, 外を指すリンクの表がエラーになることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 表ごとのエラーの文
    root = tmp_path / "speech"
    write_wave(root / "0.wav")
    write_wave(root / "1.wav")
    table = root / "metadata.csv"
    cases = (
        ('file_name,text\n"0.wav,hello\n', "読めません"),
        ("path_name,text\n0.wav,hello\n", "列 file_name がありません"),
        ("file_name,text\n0.wav,a\n./0.wav,b\n", "同じ音声の行"),
        ("file_name,duration\n0.wav,3\n", "列 duration"),
    )
    for content, message in cases:
        table.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=message) as error:
            load_data(root)
        assert str(tmp_path) not in str(error.value)

    # 外を指すリンクの表は, 外を指すリンクの先も読む設定のときだけ
    outside = tmp_path / "outside.csv"
    outside.write_text("file_name,text\n0.wav,hello\n", encoding="utf-8")
    table.unlink()
    table.symlink_to(outside)
    with pytest.raises(ValueError, match="metadata.csv"):
        load_data(root)
    data = load_data(root, follow_links=True)
    assert data.frame.set_index("path").loc["0.wav", "text"] == "hello"


def test_target_recipe_checks(
    tmp_path: Path, fake_hub: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    正解の文の手順の書き方, 目的変数, タスク, 種類, 依存のエラーを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    fake_hub: list
        偽の読み込みの呼び出しの記録
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    # 書き方のエラー
    step = {"op": "pretrained_tokenizer", "model": "org/whisper"}
    base = {"target": "text"}
    cases = (
        ({"target_steps": step}, "並び"),
        ({"target_steps": ["pretrained_tokenizer"]}, "辞書"),
        ({"target_steps": [{"op": "vocabulary"}]}, "対応していません"),
        ({"target_steps": [{**step, "lowercase": True}]}, "lowercase"),
        ({"target_steps": [{**step, "length": None}]}, "length"),
        ({"target_steps": [{"op": "pretrained_tokenizer"}]}, "モデルの名前"),
        ({"target_steps": [step, step]}, "1 つだけ"),
        ({"target": None, "target_steps": [step]}, "目的変数"),
        ({"task": "classification", "target_steps": [step]}, "task: none"),
        ({"target_steps": [{**step, "length": "abc"}]}, "1 以上の整数"),
        ({"target_steps": [{**step, "length": True}]}, "1 以上の整数"),
        ({"target_steps": [{**step, "length": 0}]}, "1 以上の整数"),
        ({"target_steps": [{**step, "language": ""}]}, "空でない文字"),
        ({"target_steps": [{**step, "task": 3}]}, "空でない文字"),
    )
    for extra, message in cases:
        with pytest.raises(ValueError, match=message):
            load_recipe({**base, **extra})

    # 入力の文の手順の並びの長さも 1 以上の整数
    for length in ("abc", True, 0, 1.5):
        with pytest.raises(ValueError, match="1 以上の整数"):
            check_item_steps(
                [{"op": "pretrained_tokenizer", "model": "org/bert",
                  "length": length}], "text"
            )

    # 書かないレシピと空の並びは今までどおり (レシピに欄を足さない)
    assert "target_steps" not in load_recipe(base)
    assert load_recipe({**base, "target_steps": []})["target_steps"] == []

    # 表のままでは使えない. 文の列を文として読む設定を案内する
    write_transcripts(tmp_path / "speech")
    table = load_data(tmp_path / "speech" / "metadata.csv")
    with pytest.raises(ValueError, match="画像、文、点群、音声.*"
                       "読み込みの設定の text_column .*「読み方」"):
        prepare(table, {**base, "target_steps": [step]})

    # transformers が無ければ, 中身を読む前に入れ方を添えて止める
    monkeypatch.setattr(textunits, "has_pretrained", lambda: False)
    with pytest.raises(ValueError, match="sentencepiece>=0.2"):
        prepare(load_data(tmp_path / "speech"), transcript_recipe(),
                read_items=False)


def test_target_export(tmp_path: Path, fake_hub: list) -> None:
    """
    正解の文が番号の並びと注意のマスクの配列で書き出され, 当てはめた値,
    モデルの入力, 推論の 1 件への手順が決まりどおりになることを確認する
    関数 (ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    fake_hub: list
        偽の読み込みの呼び出しの記録

    Returns
    ----------
    None
    """
    # 9 件のうち 1 件は表に行が無い (正解の無い件として除く)
    root = tmp_path / "speech"
    write_transcripts(root)
    write_wave(root / "extra.wav")
    data = load_data(root)
    info = export_dataset(data, transcript_recipe(length=6), tmp_path / "ds")

    # 分割ごとの正解の配列 (表の行と同じ数). タスクの注意は出さない
    assert info["task"] == "none" and info["target"] == "text"
    assert not any("タスク" in note for note in info["notes"])
    total = 0
    for name, split in info["splits"].items():
        assert split["target_items"] == f"{name}_target_items.npy"
        assert split["target_shape"] == [split["rows"], 2, 6]
        total += split["rows"]
    assert total == 8

    # 1 件は (2, 長さ). 番号は tokenizer が返したまま (先頭の特別な番号と
    # 終わり), 詰め物は後ろ, マスクは詰め物の位置が 0
    dataset = load_dataset(tmp_path / "ds")
    x, y = dataset.arrays("train")
    assert x.shape[1:] == (1, 1600)
    assert y.dtype == np.int64 and y.shape == (len(x), 2, 6)
    assert y.flags.writeable
    # 全ての行で, 表の文の番号と同じ (配列と表の並びがそろう)
    for name in info["splits"]:
        _, y = dataset.arrays(name)
        texts = dataset.frames[name]["text"].tolist()
        assert [row.tolist() for row in y[:, 0]] == [
            [1, 2, 5, 7, 10 + int(text.split()[-1]), 3] for text in texts
        ]
        assert y[:, 1].tolist() == [[1, 1, 1, 1, 1, 1]] * len(texts)

    # 当てはめた値 (固定した版, transformers の版, 詰め物, 終わり, 共通の
    # 先頭, 語彙の数). 配布元のコードは動かさない
    state = dataset.recipe["target_steps"][0]["state"]
    assert state == {
        "model": "org/whisper", "revision": "a" * 40,
        "transformers": "9.9.9", "length": 6, "pad": 0, "eos": 3,
        "end": None, "start": None, "prefix": [1, 2], "vocabulary": 20,
        "language": None, "task": None,
        "decoding": "autoregressive", "blank": None,
    }
    assert fake_hub[0] == (
        "org/whisper", {"revision": None, "trust_remote_code": False}
    )

    # モデルの入力は正解の種類, tokenizer, 語彙の数. 入力はそのまま
    result = model_inputs(tmp_path / "ds")
    json.dumps(result)
    assert result["target_kind"] == "text" and result["outputs"] == 20
    assert result["target_tokenizer"] == {
        "model": "org/whisper", "revision": "a" * 40
    }
    assert result["target_sequence"] == {
        "length": 6, "prefix": [1, 2], "language": None, "task": None
    }
    assert result["task"] is None and result["classes"] is None
    assert result["inputs"] == [
        {"name": "x", "shape": [None, 1, 1600], "dtype": "float32"}
    ]

    # 推論の 1 件には正解の文の手順をかけない
    one = dataset.transform_item(str(root / "0.wav"))
    assert one.shape == (1, 1600)

    # 1 件への変換も当てはめた値で同じ番号にする
    pair = encode_target("hello world", {}, state)
    assert pair.tolist() == [[1, 2, 5, 6, 3, 0], [1, 1, 1, 1, 1, 0]]


def test_target_keep_and_length(tmp_path: Path, fake_hub: list) -> None:
    """
    正解の無い分割には正解の配列を書かず, 長さを超える正解の文は切らずに
    止まることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    fake_hub: list
        偽の読み込みの呼び出しの記録

    Returns
    ----------
    None
    """
    # 表に行の無い音声を unlabeled に残す
    root = tmp_path / "speech"
    write_transcripts(root)
    write_wave(root / "extra.wav")
    recipe = transcript_recipe(length=6)
    recipe["split"]["unlabeled"] = "keep"
    info = export_dataset(load_data(root), recipe, tmp_path / "ds")
    assert info["splits"]["unlabeled"]["rows"] == 1
    assert "target_items" not in info["splits"]["unlabeled"]
    dataset = load_dataset(tmp_path / "ds")
    x, y = dataset.arrays("unlabeled")
    assert y is None and len(x) == 1

    # 長さ 5 では 6 つの番号の文が入らない. 切らずに件数と最も長い文を挙げる
    with pytest.raises(ValueError, match="8 件") as error:
        prepare(load_data(root), transcript_recipe(length=5))
    assert "最も長い文は 6 トークン" in str(error.value)
    assert "6 以上" in str(error.value)

    # モデルの上限も超える文は件を除くよう案内する
    textunits.PRETRAINED_CACHE[("org/short", None)] = FakeTokenizer(limit=5)
    textunits.PRETRAINED_CACHE[("org/short", "a" * 40)] = FakeTokenizer(
        limit=5
    )
    with pytest.raises(ValueError, match="除いて"):
        prepare(load_data(root),
                transcript_recipe(model="org/short", length=5))

    # 詰め物の番号の無い tokenizer は終わりの番号を詰め物に使う. 終わりの
    # 番号も無ければ止める. 上限を超える長さも止める
    textunits.PRETRAINED_CACHE[("org/nopad", None)] = FakeTokenizer(pad=None)
    state = targetprep.fit_target_tokenizer([], {"model": "org/nopad"})
    assert (state["pad"], state["eos"], state["end"]) == (3, 3, None)
    textunits.PRETRAINED_CACHE[("org/noend", None)] = FakeTokenizer(
        pad=None, eos=None
    )
    with pytest.raises(ValueError, match="パディングトークン"):
        prepare(load_data(root), transcript_recipe(model="org/noend"))
    with pytest.raises(ValueError, match="上限 5"):
        prepare(load_data(root),
                transcript_recipe(model="org/short", length=8))


def test_target_outside(tmp_path: Path, fake_hub: list) -> None:
    """
    説明の正解の配列の場所がデータセットの外を指せば, 読み込みとモデルの
    入力が止まることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    fake_hub: list
        偽の読み込みの呼び出しの記録

    Returns
    ----------
    None
    """
    # 書き出した説明の正解の配列を外に向ける
    root = tmp_path / "speech"
    write_transcripts(root)
    export_dataset(load_data(root), transcript_recipe(length=6),
                   tmp_path / "ds")
    described = tmp_path / "ds" / "dataset.yaml"
    info = yaml.safe_load(described.read_text(encoding="utf-8"))
    info["splits"]["train"]["target_items"] = "../outside.npy"
    described.write_text(yaml.safe_dump(info), encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(tmp_path / "ds")

    # レシピの正解の文の手順の知らない引数でも止まる
    info["splits"]["train"]["target_items"] = "train_target_items.npy"
    described.write_text(yaml.safe_dump(info), encoding="utf-8")
    recipe_file = tmp_path / "ds" / "recipe.yaml"
    recipe = yaml.safe_load(recipe_file.read_text(encoding="utf-8"))
    recipe["target_steps"][0]["unknown"] = 1
    recipe_file.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        load_dataset(tmp_path / "ds")


def test_target_language(tmp_path: Path, fake_hub: list) -> None:
    """
    言語と課題を渡すと先頭に番号が付き, 受け付けない tokenizer と知らない
    言語はエラーになることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    fake_hub: list
        偽の読み込みの呼び出しの記録

    Returns
    ----------
    None
    """
    # 言語と課題を受け付ける tokenizer
    root = tmp_path / "speech"
    write_transcripts(root)
    data = load_data(root)
    for revision in (None, "a" * 40):
        textunits.PRETRAINED_CACHE[("org/prefix", revision)] = (
            PrefixTokenizer()
        )
    recipe = transcript_recipe(
        model="org/prefix", length=8, language="japanese", task="transcribe"
    )
    prepared = prepare(data, recipe)
    state = prepared.recipe["target_steps"][0]["state"]
    assert state["prefix"] == [1, 8, 9]
    assert prepared.target_arrays["train"][0, 0, :3].tolist() == [1, 8, 9]

    # 読み込みのキャッシュの tokenizer は書き換えない. 渡さなければ今まで
    # どおり
    assert textunits.PRETRAINED_CACHE[("org/prefix", None)]("hi")[
        "input_ids"
    ][:2] == [1, 4]
    plain = prepare(data, transcript_recipe(model="org/prefix", length=8))
    assert plain.recipe["target_steps"][0]["state"]["prefix"] == [1]

    # 知らない言語と, 言語を受け付けない tokenizer
    with pytest.raises(ValueError, match="受け付けませんでした"):
        prepare(data, transcript_recipe(model="org/prefix", length=8,
                                        language="klingon"))
    with pytest.raises(ValueError, match="付けられません"):
        prepare(data, transcript_recipe(length=8, task="transcribe"))


def test_target_special_text(tmp_path: Path, fake_hub: list) -> None:
    """
    正解の文に特別な番号の文字があると件数と例を添えて止まり, 知らない語は
    止まらないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    fake_hub: list
        偽の読み込みの呼び出しの記録

    Returns
    ----------
    None
    """
    # 2 件の文の途中に <ja> と </s> を書く
    root = tmp_path / "speech"
    write_transcripts(root)
    table = root / "metadata.csv"
    lines = table.read_text(encoding="utf-8").splitlines()
    lines[1] = "0.wav,hello <ja> 0"
    lines[2] = "1.wav,hello </s> 1"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="2 件.*<ja>、</s>"):
        prepare(load_data(root), transcript_recipe(length=6))

    # 推論で番号にする 1 件も同じ. 語彙に無い語 (知らない語の番号) は通す
    state = {"model": "org/whisper", "revision": "a" * 40, "length": 6,
             "pad": 0, "prefix": [1, 2]}
    with pytest.raises(ValueError, match="1 件.*<s>"):
        encode_target("hello <s>", {}, state)
    assert encode_target("hello unknown", {}, state)[0].tolist() == [
        1, 2, 5, 4, 3, 0
    ]


def test_target_prefix(tmp_path: Path, fake_hub: list) -> None:
    """
    先頭の番号が件の少なさに左右されず, 終わりの番号を含まず, tokenizer の
    prefix_tokens があればそれを使い, 推論の先頭が違えば止まることを確認
    する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    fake_hub: list
        偽の読み込みの呼び出しの記録

    Returns
    ----------
    None
    """
    # 1 件だけの特別な番号で始まる文と, 全て空の文
    from ml_eda.targetprep import fit_target_tokenizer

    params = {"model": "org/whisper", "length": 6}
    assert fit_target_tokenizer(["<ja> hello"], params)["prefix"] == [1, 2]
    assert fit_target_tokenizer(["", ""], params)["prefix"] == [1, 2]
    textunits.PRETRAINED_CACHE.clear()
    textunits.PRETRAINED_CACHE[("org/whisper", "a" * 40)] = FakeTokenizer(
        eos=None
    )
    assert fit_target_tokenizer([""], params)["prefix"] == [1, 2]

    # prefix_tokens を持つ tokenizer はその値. 言語と課題は state にも残す
    for revision in (None, "a" * 40):
        textunits.PRETRAINED_CACHE[("org/prefix", revision)] = (
            PrefixTokenizer()
        )
    params = {"model": "org/prefix", "length": 8, "language": "japanese",
              "task": "transcribe"}
    state = fit_target_tokenizer(["", ""], params)
    assert state["prefix"] == [1, 8, 9]
    assert (state["language"], state["task"]) == ("japanese", "transcribe")

    # 推論では state の言語と課題を使う. 先頭が違えば止まる
    pair = encode_target("hello", {"model": "org/prefix"}, state)
    assert pair[0, :4].tolist() == [1, 8, 9, 5]
    with pytest.raises(ValueError, match="先頭が当てはめたときの先頭と違い"):
        encode_target("hello", {}, {**state, "prefix": [1, 9]})


def test_target_findings(tmp_path: Path, fake_hub: list) -> None:
    """
    言語と課題の番号を付けられる tokenizer でどちらも省いたときと, 上限を
    モデルの設定から読めなかったときに気付きが出ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    fake_hub: list
        偽の読み込みの呼び出しの記録

    Returns
    ----------
    None
    """
    # 偽の transformers は AutoConfig を持たないので設定を読めない
    root = tmp_path / "speech"
    write_transcripts(root)
    data = load_data(root)
    for revision in (None, "a" * 40):
        textunits.PRETRAINED_CACHE[("org/prefix", revision)] = (
            PrefixTokenizer()
        )
    prepared = prepare(data, transcript_recipe(model="org/prefix", length=8))
    found = {item["code"]: item for item in prepared.findings}
    assert found["no_language_prefix"]["severity"] == "warning"
    assert found["target_limit_unknown"]["severity"] == "info"
    assert "512 トークン" in found["target_limit_unknown"]["message"]
    assert found["no_language_prefix"]["message"] in prepared.notes

    # 言語か課題を渡せば言語の気付きは出ない. 設定を読めれば上限の気付きも
    # 出ない
    sys.modules["transformers"].AutoConfig = types.SimpleNamespace(
        from_pretrained=lambda model, **kwargs: types.SimpleNamespace(
            max_target_positions=448
        )
    )
    targetprep.CONFIG_CACHE.clear()
    prepared = prepare(data, transcript_recipe(
        model="org/prefix", length=8, task="transcribe"
    ))
    codes = {item["code"] for item in prepared.findings}
    assert not codes & {"no_language_prefix", "target_limit_unknown"}


def test_metadata_modified(tmp_path: Path) -> None:
    """
    正解の表だけを書き直したときも, 元のデータの更新時刻が新しくなることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # ディレクトリより後に表を書き直す
    root = tmp_path / "speech"
    write_transcripts(root)
    os.utime(root, (1_000_000, 1_000_000))
    table = root / "metadata.csv"
    os.utime(table, (2_000_000, 2_000_000))
    assert load_data(root).source["modified"] == 2_000_000
    os.utime(table, (3_000_000, 3_000_000))
    os.utime(root, (1_000_000, 1_000_000))
    assert load_data(root).source["modified"] == 3_000_000


def test_common_prefix() -> None:
    """
    全ての並びに共通する先頭の特別な番号の求め方を確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 特別な番号の続く所まで. 違う番号か普通の番号で止める
    special = {1, 2, 3}
    assert common_prefix([[1, 2, 9, 3], [1, 2, 8, 3]], special) == [1, 2]
    assert common_prefix([[1, 2, 3], [1, 3, 3]], special) == [1]
    assert common_prefix([[9, 1], [9, 1]], special) == []
    assert common_prefix([[1, 2]], special) == [1, 2]
    assert common_prefix([], special) == []


def test_target_real_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    手元で作った本物の tokenizer (先頭に 2 つ, 最後に 1 つの特別な番号を
    付ける) で書き出し, tokenizer をそのまま呼んだ番号と同じになることを
    確認する関数 (transformers が無ければ飛ばす. ネットワークを使わない)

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
    # Hugging Face に取りに行かない設定で, 語の表と前後の特別な番号の
    # tokenizer を作って保存
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    monkeypatch.setattr(textunits, "PRETRAINED_CACHE", {})
    words = ["[PAD]", "[UNK]", "<s>", "<ja>", "</s>", "hello", "number",
             "0", "1", "2", "3", "4", "5", "6", "7"]
    index = {word: k for k, word in enumerate(words)}
    core = Tokenizer(models.WordLevel(index, unk_token="[UNK]"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    core.post_processor = processors.TemplateProcessing(
        single="<s> <ja> $A </s>",
        special_tokens=[(word, index[word]) for word in ("<s>", "<ja>",
                                                         "</s>")]
    )
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token="[PAD]", unk_token="[UNK]",
        bos_token="<s>", eos_token="</s>",
        additional_special_tokens=["<ja>"]
    ).save_pretrained(tmp_path / "saved")

    # 書き出しと, tokenizer をそのまま呼んだ結果の比較
    root = tmp_path / "speech"
    write_transcripts(root)
    model = str(tmp_path / "saved")
    export_dataset(load_data(root), transcript_recipe(model=model, length=8),
                   tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    state = dataset.recipe["target_steps"][0]["state"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(model)
    assert state == {
        "model": model, "revision": None,
        "transformers": transformers.__version__, "length": 8,
        "pad": 0, "eos": 4, "end": None, "start": None, "prefix": [2, 3],
        "vocabulary": len(tokenizer),
        "language": None, "task": None,
        "decoding": "autoregressive", "blank": None,
    }
    _, y = dataset.arrays("train")
    for row, text in zip(y, dataset.frames["train"]["text"]):
        expected = tokenizer(text)["input_ids"]
        rest = 8 - len(expected)
        assert row[0].tolist() == expected + [0] * rest
        assert row[1].tolist() == [1] * len(expected) + [0] * rest


def test_target_ctc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    設定の architectures が ForCTC のモデル (小さな wav2vec2) では, 戻し方が
    ctc になり, 正解の並びに始まりと終わりの番号を足さず, 空白の番号が
    詰め物の番号になることを確認する関数 (transformers が無ければ飛ばす.
    ネットワークを使わない)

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
    # 文字の語の表から Wav2Vec2CTCTokenizer を作り, 小さな設定と保存.
    # この tokenizer は </s> を持つが文の後ろに付けない
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(textunits, "PRETRAINED_CACHE", {})
    monkeypatch.setattr(targetprep, "CONFIG_CACHE", {})
    words = ["<pad>", "<s>", "</s>", "<unk>", "|",
             *"abcdefghijklmnopqrstuvwxyz", *"0123456789"]
    saved = tmp_path / "saved"
    saved.mkdir()
    (saved / "vocab.json").write_text(
        json.dumps({word: k for k, word in enumerate(words)}),
        encoding="utf-8"
    )
    transformers.Wav2Vec2CTCTokenizer(
        str(saved / "vocab.json")
    ).save_pretrained(saved)
    transformers.Wav2Vec2Config(
        vocab_size=len(words), hidden_size=8, num_hidden_layers=1,
        num_attention_heads=1, intermediate_size=8, pad_token_id=0,
        architectures=["Wav2Vec2ForCTC"]
    ).save_pretrained(saved)

    # 書き出した正解は tokenizer をそのまま呼んだ番号だけで, 後ろは空白
    root = tmp_path / "speech"
    write_transcripts(root)
    model = str(saved)
    export_dataset(load_data(root), transcript_recipe(model=model, length=16),
                   tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    state = dataset.recipe["target_steps"][0]["state"]
    assert state["decoding"] == "ctc" and state["blank"] == 0
    assert state["pad"] == 0 and state["end"] is None
    assert state["eos"] is None
    assert state["start"] is None and state["prefix"] == []
    tokenizer = transformers.AutoTokenizer.from_pretrained(model)
    _, y = dataset.arrays("train")
    for row, text in zip(y, dataset.frames["train"]["text"]):
        expected = tokenizer(text)["input_ids"]
        assert 2 not in expected
        rest = 16 - len(expected)
        assert row[0].tolist() == expected + [0] * rest
        assert row[1].tolist() == [1] * len(expected) + [0] * rest
    pair = encode_target("hello number 1", {}, state)
    assert int(pair[1].sum()) == len("hello number 1")
    # 空白 (語の区切りの | ) は止めず, 文に書いた終わりの番号の文字は止める
    with pytest.raises(ValueError, match="</s>"):
        encode_target("hello </s>", {}, state)

    # 勧める長さの数え方も終わりの番号を数えない (14 文字で 14)
    assert suggest_target_length(
        ["hello number 1"], {"model": model}
    )["longest"] == 14

    # 語彙と大文字か小文字かが合わない文は, 未知のトークンが多すぎて止まる
    with pytest.raises(ValueError, match="大文字にそろえて"):
        targetprep.fit_target_tokenizer(
            ["HELLO NUMBER 1", "HELLO NUMBER 2"], {"model": model}
        )


def test_target_decoding(fake_hub: list, monkeypatch: pytest.MonkeyPatch
                         ) -> None:
    """
    設定の architectures から戻し方を決めることと, 設定を読めないときと
    1 語ずつ生成するモデルでは autoregressive で空白の番号を書かないこと,
    CTC で詰め物の番号が無ければ止まることを確認する関数

    Parameters
    ----------
    fake_hub: list
        偽の読み込みの呼び出しの記録
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    # 名前が ForCTC で終わるものがあれば ctc
    names = types.SimpleNamespace
    assert targetprep.config_decoding(
        names(architectures=["Wav2Vec2ForCTC"])
    ) == "ctc"
    for config in (names(architectures=["WhisperForConditionalGeneration"]),
                   names(architectures=None), names()):
        assert targetprep.config_decoding(config) == "autoregressive"

    # 偽の transformers は設定を読めないので autoregressive
    state = targetprep.fit_target_tokenizer(["hello"], {"model": "org/fake"})
    assert state["decoding"] == "autoregressive" and state["blank"] is None

    # 未知のトークンは全ての文の番号で数え, 1 割を超えると止まる (10 個の
    # うち 1 個はちょうど 1 割で通り, 2 個は止まる). 欠損は数えない
    known = ["hello world number 1 2", "3 4 5 6 7", None]
    targetprep.fit_target_tokenizer([*known, "foo"], {"model": "org/fake"})
    with pytest.raises(ValueError, match="20% \\(2 / 10\\)"):
        targetprep.fit_target_tokenizer(
            [*known[:1], "3 4 5", "foo bar"], {"model": "org/fake"}
        )

    # CTC で詰め物の番号が無い tokenizer は, 終わりの番号で代えずに止まる
    monkeypatch.setattr(targetprep, "target_decoding",
                        lambda model, revision: "ctc")
    textunits.PRETRAINED_CACHE[("org/nopad", None)] = FakeTokenizer(pad=None)
    with pytest.raises(ValueError, match="CTC の空白"):
        targetprep.fit_target_tokenizer(["hello"], {"model": "org/nopad"})


def test_target_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    手元のキャッシュにある openai/whisper-tiny の tokenizer で, 共通の先頭が
    始まりと時刻なしの番号になり, 版がハッシュに固定されることを確認する
    関数 (transformers かキャッシュが無ければ飛ばす. ネットワークを使わない)

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    # キャッシュに無ければ飛ばす
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    transformers = pytest.importorskip("transformers")
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache("openai/whisper-tiny",
                                    "tokenizer_config.json")
    if not isinstance(cached, str):
        pytest.skip("openai/whisper-tiny が手元のキャッシュにありません")
    monkeypatch.setattr(textunits, "PRETRAINED_CACHE", {})
    from ml_eda.targetprep import fit_target_tokenizer

    # 先頭は <|startoftranscript|> と <|notimestamps|>. 詰め物と終わりは同じ
    texts = ["hello world", "good morning"]
    state = fit_target_tokenizer(
        texts, {"model": "openai/whisper-tiny", "length": 16}
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        "openai/whisper-tiny"
    )
    assert state["prefix"] == tokenizer("hello world")["input_ids"][:2]
    assert state["pad"] == state["eos"] == tokenizer.eos_token_id
    assert state["vocabulary"] == len(tokenizer)
    assert len(state["revision"]) == 40
    pair = encode_target("hello world", {}, state)
    expected = tokenizer("hello world")["input_ids"]
    assert pair[0, :len(expected)].tolist() == expected
    assert int(pair[1].sum()) == len(expected)
    assert state["prefix"] == [50258, 50363]
    with pytest.raises(ValueError, match="<\\|en\\|>"):
        encode_target("hello <|en|> world", {}, state)
    # 知らない語と終わりが同じ番号でも, 文の途中の終わりの番号で止まる
    for text in ("途中に<|endoftext|>がある", "末尾<|endoftext|>"):
        with pytest.raises(ValueError, match="endoftext"):
            encode_target(text, {}, state)

    # 言語と課題を渡すと, 始まりの後に日本語と書き起こしの番号が付く.
    # 上限はモデルの設定の max_target_positions (448)
    monkeypatch.setattr(targetprep, "PREFIXED_CACHE", {})
    monkeypatch.setattr(targetprep, "CONFIG_CACHE", {})
    params = {"model": "openai/whisper-tiny", "length": 16,
              "language": "japanese", "task": "transcribe"}
    state = fit_target_tokenizer(texts, params)
    assert state["prefix"] == [50258, 50266, 50359, 50363]
    pair = encode_target("hello world", params, state)
    assert pair[0, :4].tolist() == [50258, 50266, 50359, 50363]
    whisper = textunits.pretrained_tokenizer("openai/whisper-tiny", None)
    assert targetprep.target_limit(
        whisper, "openai/whisper-tiny", None
    ) == 448
    assert whisper("hi")["input_ids"][:2] == [50258, 50363]
    with pytest.raises(ValueError, match="上限 448"):
        fit_target_tokenizer(texts, {**params, "length": 500})
    with pytest.raises(ValueError, match="受け付けませんでした"):
        fit_target_tokenizer(texts, {**params, "language": "klingon"})


def test_describe_target_steps() -> None:
    """
    正解の手順の一覧が, 書ける種類, 引数, 省けない引数を返すことを
    確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 正解の文の手順は中身のある種類に, 区間の正解の手順と正解の音声を
    # 入力にそろえる手順は音声だけに, 正解の配列をそろえる手順は数値の
    # 配列だけに書ける
    steps = describe_target_steps()
    assert [step["op"] for step in steps] == [
        "pretrained_tokenizer", "segment_frames", "align_audio",
        "align_array"
    ]
    step = steps[0]
    assert step["kinds"] == ["image", "text", "pointcloud", "audio"]
    assert list(step["params"]) == [
        "model", "revision", "length", "language", "task"
    ]
    assert step["required"] == ["model"]
    assert step["description"]
    segment = steps[1]
    assert segment["kinds"] == ["audio"]
    assert list(segment["params"]) == ["step"]
    assert segment["required"] == []
    assert segment["description"]
    align = steps[2]
    assert align["kinds"] == ["audio"]
    assert align["params"] == {}
    assert align["required"] == []
    assert align["description"]
    array = steps[3]
    assert array["kinds"] == ["array"]
    assert array["params"] == {}
    assert array["required"] == []
    assert array["description"]
    json.dumps(steps)


def test_suggest_target_length(fake_hub: list) -> None:
    """
    正解の文の並びの長さの勧めが, 書き出しと同じ数え方で最も長い文を
    8 の倍数に切り上げ, 上限までに収めることを確認する関数

    Parameters
    ----------
    fake_hub: list
        偽の読み込みの呼び出しの記録

    Returns
    ----------
    None
    """
    # 先頭の 2 つと終わりの番号を含めて数え, 欠損は数えない. 最も長い文は
    # 4 語なので 7 トークン, 8 に切り上げる
    texts = ["hello", "hello world number 1", float("nan"), None, ""]
    suggested = suggest_target_length(texts, {"model": "org/fake"})
    assert suggested == {"count": 3, "longest": 7, "limit": 512, "over": 0,
                         "length": 8}

    # 上限を超える文は数え, 勧める長さは上限まで. 文が無ければ 1
    textunits.PRETRAINED_CACHE[("org/short", None)] = FakeTokenizer(limit=5)
    short = suggest_target_length(texts, {"model": "org/short"})
    assert short["limit"] == 5 and short["over"] == 1
    assert short["length"] == 5
    empty = suggest_target_length([None], {"model": "org/fake"})
    assert empty["count"] == 0 and empty["longest"] == 0
    assert empty["length"] == 1

    # 言語と課題の番号も数える (始まり, 言語, 課題, 語, 終わり)
    textunits.PRETRAINED_CACHE[("org/prefix", None)] = PrefixTokenizer()
    prefixed = suggest_target_length(["hello"], {
        "model": "org/prefix", "language": "japanese", "task": "transcribe"
    })
    assert prefixed["longest"] == 5
    with pytest.raises(ValueError, match="付けられません"):
        suggest_target_length(["hello"], {"model": "org/fake",
                                          "language": "japanese"})
    with pytest.raises(ValueError, match="学習済みのモデルの名前"):
        suggest_target_length(["hello"], {})


def test_suggest_target_length_without_transformers(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    transformers が無い環境では, 入れ方を添えて止まることを確認する関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    # 読み込む前に止まる
    monkeypatch.setattr(textunits, "has_pretrained", lambda: False)
    with pytest.raises(ValueError, match="sentencepiece>=0.2"):
        suggest_target_length(["hello"], {"model": "org/fake"})
