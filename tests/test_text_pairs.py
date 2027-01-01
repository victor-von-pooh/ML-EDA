"""
文と正解の文の組 (翻訳のように, 文のフォルダに正解の表 metadata.csv を
添えたもの) のテスト
"""
import io
import json
import os
import warnings
from pathlib import Path
from typing import Any

import pytest

from ml_eda import (
    export_dataset, load_data, load_dataset, profile, suggest_target_length
)
from ml_eda import targetprep, textunits
from ml_eda.targetprep import encode_target

# 手元で作る tokenizer の語 (先頭の 3 つは詰め物, 終わり, 知らない語)
WORDS = ["<pad>", "</s>", "<unk>", "<s>", "hello", "world", "good",
         "morning", "number", *[str(digit) for digit in range(10)]]


def write_sentences(root: Path, count: int = 8) -> None:
    """
    1 ファイル 1 文の文と, ファイルごとの正解の文を書いた metadata.csv を
    書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    count: int = 8
        文の数

    Returns
    ----------
    None
    """
    # 0.txt から順に「hello number <番号>」, 正解は「world number <番号>」.
    # 文は末尾に改行を付けて書く (テキストエディタで保存したときの形)
    root.mkdir(parents=True, exist_ok=True)
    lines = ["file_name,translation"]
    for index in range(count):
        (root / f"{index}.txt").write_text(
            f"hello number {index}\n", encoding="utf-8"
        )
        lines.append(f"{index}.txt,world number {index}")
    (root / "metadata.csv").write_text("\n".join(lines) + "\n",
                                       encoding="utf-8")


def pair_recipe(model: str, length: int = 8) -> dict:
    """
    文を学習済みのモデルの tokenizer で番号にし, 正解の文も同じモデルの
    tokenizer で番号にするレシピを返す関数

    Parameters
    ----------
    model: str
        学習済みのモデルの名前 (手元のディレクトリ)
    length: int = 8
        入力と正解の並びの長さ

    Returns
    ----------
    recipe: dict
        目的変数 translation, 入力と正解の文の手順のレシピ
    """
    # タスクは書かない (none)
    recipe = {
        "target": "translation",
        "item_steps": [
            {"op": "pretrained_tokenizer", "model": model, "length": length}
        ],
        "target_steps": [
            {"op": "pretrained_tokenizer", "model": model, "length": length}
        ],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }

    return recipe


def save_word_model(
    place: Path, template: str, config: Any
) -> None:
    """
    語の表の tokenizer とモデルの設定を手元のディレクトリに保存する関数
    (重みは保存しない. PyTorch が無くても作れる)

    Parameters
    ----------
    place: Path
        保存するディレクトリ
    template: str
        tokenizer が文の前後に付ける番号の形 ("$A </s>" など)
    config: Any
        transformers のモデルの設定 (T5Config など)

    Returns
    ----------
    None
    """
    # 空白で区切る語の表. 前後の特別な番号は template のとおり
    import transformers
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    index = {word: k for k, word in enumerate(WORDS)}
    core = Tokenizer(models.WordLevel(index, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    core.post_processor = processors.TemplateProcessing(
        single=template,
        special_tokens=[(word, index[word]) for word in ("<s>", "</s>")
                        if word in template]
    )
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token="<pad>", unk_token="<unk>",
        eos_token="</s>", bos_token="<s>"
    ).save_pretrained(place)
    config.save_pretrained(place)


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> Any:
    """
    Hugging Face に取りに行かない設定で, 読み込みのキャッシュを空にする
    関数 (transformers が無ければ飛ばす)

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    transformers: Any
        transformers のモジュール
    """
    # 手元のディレクトリだけを読む
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(textunits, "PRETRAINED_CACHE", {})
    monkeypatch.setattr(targetprep, "PREFIXED_CACHE", {})
    monkeypatch.setattr(targetprep, "CONFIG_CACHE", {})

    return transformers


def test_text_metadata_table(tmp_path: Path) -> None:
    """
    文のフォルダの直下の metadata.csv の列が文の行に足され, 末尾の改行が
    文に残らず, 表に行の無いファイルとファイルの無い行が気付きになることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 改行の形が違う文, 文の中の改行, 表に無いファイル, ファイルの無い行
    root = tmp_path / "sentences"
    (root / "a").mkdir(parents=True)
    (root / "0.txt").write_bytes(b"good morning\r\n")
    (root / "1.txt").write_bytes(b"line one\nline two\n\n")
    (root / "2.txt").write_bytes(b"no newline")
    (root / "a" / "3.txt").write_bytes(b"in folder\n")
    (root / "metadata.csv").write_text(
        "file_name,translation\n"
        "0.txt,おはよう\n"
        "./1.txt,二行\n"
        "a\\3.txt,フォルダの中\n"
        "ghost.txt,誰もいない\n",
        encoding="utf-8"
    )
    data = load_data(root)
    assert data.source["loader"] == "text_lines"
    rows = data.frame.set_index("file")
    assert rows["text"].to_dict() == {
        "0.txt": "good morning", "1.txt": "line one\nline two",
        "2.txt": "no newline", "a/3.txt": "in folder",
    }
    assert rows.loc["0.txt", "length"] == len("good morning")
    assert rows["translation"].dropna().to_dict() == {
        "0.txt": "おはよう", "1.txt": "二行", "a/3.txt": "フォルダの中",
    }
    assert rows["translation"].isna().to_dict()["2.txt"]
    first = data.frame.index[data.frame["file"] == "0.txt"][0]
    assert data.load_item(int(first)) == "good morning"
    assert data.source["metadata"] == {
        "columns": ["translation"], "unlisted": 1, "missing": 1,
        "missing_examples": ["ghost.txt"],
    }

    # 分析の気付き (表に行の無いファイル 1 件と, ファイルの無い行 1 行)
    result = profile(data)
    json.dumps(result)
    found = {item["code"]: item for item in result["findings"]}
    assert "1 件" in found["unlisted_texts"]["message"]
    assert found["unlisted_texts"]["columns"] == ["translation"]
    assert "ghost.txt" in found["missing_texts"]["message"]
    assert found["missing_texts"]["columns"] == ["file"]

    # 表の無いディレクトリと, 1 行 1 文のファイルは今までどおり
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "0.txt").write_text("hello\n", encoding="utf-8")
    assert "metadata" not in load_data(plain).source
    lines = tmp_path / "lines.txt"
    lines.write_text("hello\nworld\n", encoding="utf-8")
    single = load_data(lines)
    assert single.frame["text"].tolist() == ["hello", "world"]
    assert "translation" not in single.frame.columns


def test_text_metadata_errors(tmp_path: Path) -> None:
    """
    読み込みの列と名前の重なる列, file_name の無い表, 同じファイルの行が
    2 つある表が, 直し方を添えたエラーになることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 列 text は読み込みの文の列と重なる. 名前を勝手に替えず, 重ならない
    # 名前に変えるよう伝える
    root = tmp_path / "sentences"
    write_sentences(root, 2)
    table = root / "metadata.csv"
    cases = (
        ("file_name,text\n0.txt,a\n", "列 text は.*text、file、error"),
        ("file_name,length\n0.txt,3\n", "列 length は"),
        ("path_name,translation\n0.txt,a\n", "ファイルの場所 \\(0001.txt"),
        ("file_name,translation\n0.txt,a\n./0.txt,b\n",
         "同じファイルの行"),
    )
    for content, message in cases:
        table.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=message) as error:
            load_data(root)
        assert str(tmp_path) not in str(error.value)


def test_metadata_label(tmp_path: Path) -> None:
    """
    平らなフォルダでは正解の表の列 label を文のラベルにし, クラスのフォルダ
    では読み込みの label と重なって止まることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 平らなフォルダ: 表の label がラベルの役割になる
    flat = tmp_path / "flat"
    write_sentences(flat, 2)
    (flat / "metadata.csv").write_text(
        "file_name,label\n0.txt,good\n1.txt,bad\n", encoding="utf-8"
    )
    data = load_data(flat)
    assert data.roles["label"] == "label"
    assert data.frame.set_index("file")["label"].to_dict() == {
        "0.txt": "good", "1.txt": "bad"
    }

    # クラスのフォルダ: 読み込みが作る label と重なる
    classes = tmp_path / "classes"
    for name in ("a/0.txt", "b/1.txt"):
        (classes / name).parent.mkdir(parents=True, exist_ok=True)
        (classes / name).write_text("hello\n", encoding="utf-8")
    (classes / "metadata.csv").write_text(
        "file_name,label\na/0.txt,good\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="列 label は.*label"):
        load_data(classes)


def test_text_metadata_modified(tmp_path: Path) -> None:
    """
    文のフォルダの正解の表だけを書き直したときも, 元のデータの更新時刻が
    新しくなることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # ディレクトリより後に表を書き直す
    root = tmp_path / "sentences"
    write_sentences(root, 2)
    os.utime(root, (1_000_000, 1_000_000))
    os.utime(root / "metadata.csv", (2_000_000, 2_000_000))
    assert load_data(root).source["modified"] == 2_000_000


def test_target_decoder_start(tmp_path: Path, offline: Any) -> None:
    """
    始まりの番号を付けない tokenizer (T5 の形) では, モデルの設定の
    decoder_start_token_id を正解の並びの頭に足し, 始まりの番号を付ける
    tokenizer (BART の形) では今までどおりにすることを確認する関数
    (transformers が無ければ飛ばす. ネットワークも PyTorch も使わない)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    offline: Any
        transformers のモジュール

    Returns
    ----------
    None
    """
    # T5 の形: 文の後ろに終わりの番号だけ. 始まりは設定の 0 (詰め物と同じ)
    transformers = offline
    t5 = tmp_path / "tiny-t5"
    save_word_model(t5, "$A </s>", transformers.T5Config(
        vocab_size=len(WORDS), pad_token_id=0, eos_token_id=1,
        decoder_start_token_id=0
    ))
    root = tmp_path / "sentences"
    write_sentences(root)
    export_dataset(load_data(root), pair_recipe(str(t5)), tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    state = dataset.recipe["target_steps"][0]["state"]
    assert (state["start"], state["prefix"]) == (0, [0])
    tokenizer = transformers.AutoTokenizer.from_pretrained(t5)
    _, y = dataset.arrays("train")
    for row, text in zip(y, dataset.frames["train"]["translation"]):
        expected = [0, *tokenizer(text_target=text)["input_ids"]]
        rest = 8 - len(expected)
        assert row[0].tolist() == expected + [0] * rest
        assert row[1].tolist() == [1] * len(expected) + [0] * rest

    # 推論で番号にする 1 件と, 長さの勧めも始まりの番号を数える
    pair = encode_target("world number 3", {}, state)
    assert pair[0, :5].tolist() == [0, 5, 8, 12, 1]
    assert int(pair[1].sum()) == 5
    suggested = suggest_target_length(["world number 3"], {"model": str(t5)})
    assert suggested["longest"] == 5

    # start を持たない古い state は, 始まりの番号を足さない
    old = {key: value for key, value in state.items() if key != "start"}
    pair = encode_target("world number 3", {}, {**old, "prefix": []})
    assert pair[0, :4].tolist() == [5, 8, 12, 1]

    # BART の形: tokenizer が <s> を付けるので, 設定の始まり (終わりと同じ
    # 2) は足さない
    bart = tmp_path / "tiny-bart"
    save_word_model(bart, "<s> $A </s>", transformers.BartConfig(
        vocab_size=len(WORDS), pad_token_id=0, bos_token_id=3,
        eos_token_id=1, decoder_start_token_id=1
    ))
    state = targetprep.fit_target_tokenizer(
        ["world"], {"model": str(bart), "length": 8}
    )
    assert (state["start"], state["prefix"]) == (None, [3])
    pair = encode_target("world", {}, state)
    assert pair[0, :3].tolist() == [3, 5, 1]

    # 設定の無い tokenizer だけのディレクトリは, 始まりを足さない
    only = tmp_path / "only-tokenizer"
    save_word_model(only, "$A </s>", transformers.T5Config())
    (only / "config.json").unlink()
    state = targetprep.fit_target_tokenizer(
        ["world"], {"model": str(only), "length": 8}
    )
    assert (state["start"], state["prefix"]) == (None, [])


def test_table_pairs(tmp_path: Path, offline: Any) -> None:
    """
    文と正解の文を 1 行に並べた表を, 文の列を選んで読むと, 正解の番号の
    並びを書き出せることを確かめる関数 (transformers が無ければ飛ばす)

    正解の欠けた行は落とし, 文と正解でない列 (話者) は, 同じ話者の文を分割で
    分けないために使える

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    offline: Any
        transformers のモジュール

    Returns
    ----------
    None
    """
    # 12 行のうち最後の 1 行は正解が無い. 話者は 4 人
    transformers = offline
    t5 = tmp_path / "tiny-t5"
    save_word_model(t5, "$A </s>", transformers.T5Config(
        vocab_size=len(WORDS), pad_token_id=0, eos_token_id=1,
        decoder_start_token_id=0
    ))
    lines = ["source,translation,speaker"] + [
        f"hello number {k},{'' if k == 11 else f'world number {k % 10}'},"
        f"speaker{k % 4}" for k in range(12)
    ]
    path = tmp_path / "pairs.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    recipe = pair_recipe(str(t5))
    recipe["split"] = {"method": "group", "column": "speaker",
                       "valid": 0.25, "seed": 0}
    data = load_data(path, text_column="source")
    info = export_dataset(data, recipe, tmp_path / "ds")

    # 分割ごとに, 正解の番号の並びと注意のマスクの組 (件数, 2, 長さ 8)
    assert info["text_column"] == "source"
    dataset = load_dataset(tmp_path / "ds")
    tokenizer = transformers.AutoTokenizer.from_pretrained(t5)
    speakers = {}
    total = 0
    for name, split in info["splits"].items():
        assert split["target_items"] == f"{name}_target_items.npy"
        frame = dataset.frames[name]
        assert split["target_shape"] == [len(frame), 2, 8]
        speakers[name] = set(frame["speaker"])
        total += len(frame)
        _, y = dataset.arrays(name)
        for row, text in zip(y, frame["translation"]):
            expected = [0, *tokenizer(text_target=text)["input_ids"]]
            assert row[0].tolist() == expected + [0] * (8 - len(expected))
    assert total == 11
    assert not speakers["train"] & speakers["valid"]


def test_target_text_target(tmp_path: Path, offline: Any) -> None:
    """
    元と先で語彙の違う tokenizer (Marian) では, 正解の文を先の語彙で番号に
    することを確認する関数 (transformers か sentencepiece が無ければ飛ばす.
    ネットワークも PyTorch も使わない)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    offline: Any
        transformers のモジュール

    Returns
    ----------
    None
    """
    # 元は英語, 先は日本語の文字で学んだ, 文字ごとの sentencepiece
    transformers = offline
    sentencepiece = pytest.importorskip("sentencepiece")
    place = tmp_path / "tiny-marian"
    place.mkdir()
    pieces = []
    for name, sentences in (
        ("source.spm", ["hello number", "good morning"]),
        ("target.spm", ["おはよう", "おやすみ", "こんにちは"]),
    ):
        written = io.BytesIO()
        sentencepiece.SentencePieceTrainer.train(
            sentence_iterator=iter(sentences), model_writer=written,
            vocab_size=len(set("".join(sentences).replace(" ", ""))) + 2,
            model_type="char", character_coverage=1.0, unk_id=0,
            bos_id=-1, eos_id=-1, pad_id=-1, minloglevel=2
        )
        (place / name).write_bytes(written.getvalue())
        processor = sentencepiece.SentencePieceProcessor(
            model_proto=written.getvalue()
        )
        pieces += [processor.id_to_piece(k)
                   for k in range(processor.get_piece_size())]
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2}
    for piece in pieces:
        vocab.setdefault(piece, len(vocab))
    (place / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        transformers.MarianTokenizer(
            str(place / "source.spm"), str(place / "target.spm"),
            str(place / "vocab.json")
        ).save_pretrained(place)
    transformers.MarianConfig(
        vocab_size=len(vocab), pad_token_id=0, eos_token_id=1,
        decoder_start_token_id=0
    ).save_pretrained(place)

    # 先の語彙なら知らない語にならない. 頭に設定の始まりの番号 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        state = targetprep.fit_target_tokenizer(
            ["おはよう"], {"model": str(place), "length": 12}
        )
        tokenizer = textunits.pretrained_tokenizer(str(place), None)
        pair = encode_target("おやすみ", {}, state)
    target = tokenizer(text_target="おやすみ")["input_ids"]
    assert tokenizer.unk_token_id not in target
    assert tokenizer.unk_token_id in tokenizer("おやすみ")["input_ids"]
    assert (state["start"], state["prefix"]) == (0, [0])
    assert pair[0, :len(target) + 1].tolist() == [0, *target]
