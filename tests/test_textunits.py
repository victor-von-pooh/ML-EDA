from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    compare_tokenizers, export_dataset, load_data, load_dataset, profile,
    textunits
)
from ml_eda import itemprep
from ml_eda.itemprep import (
    check_item_steps, encode_tokens, fit_vocabulary
)

# 部分語の試験は tokenizers が要る
needs_subword = pytest.mark.skipif(
    not textunits.has_subword(), reason="tokenizers がありません"
)


def japanese_reviews(count: int, seed: int = 0) -> list[str]:
    """
    句を組み合わせた日本語の文を作る関数

    Parameters
    ----------
    count: int
        文の数
    seed: int = 0
        乱数のシード

    Returns
    ----------
    texts: list[str]
        空白で区切らない文
    """
    # 同じ句の繰り返し (部分語で短くなる)
    rng = np.random.default_rng(seed)
    subjects = ["本体は", "配送は", "説明書は", "付属品は", "梱包は"]
    states = ["問題なかった", "期待通りではない", "しっかりしている",
              "悪くない", "壊れていた"]
    texts = [
        "、".join(
            str(rng.choice(subjects)) + str(rng.choice(states))
            for _ in range(int(rng.integers(2, 5)))
        ) + "。"
        for _ in range(count)
    ]

    return texts


def test_compare_char_for_few_kinds() -> None:
    """
    並びが短くならない文では文字を勧め, 測った値の形を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 文字ずつ空白で区切った文は, どの区切り方でも短くならない
    rng = np.random.default_rng(0)
    letters = list("abcdefghij")
    texts = [" ".join(rng.choice(letters, 6)) for _ in range(300)]
    result = compare_tokenizers(texts)
    units = [c["unit"] for c in result["candidates"]]
    assert units[:2] == ["char", "word"]
    char = result["candidates"][0]
    assert char["vocabulary"] == 12 and char["unknown_rate"] == 0.0
    assert char["tokens_p95"] == 6.0 and char["length"] == 8
    assert result["recommended"]["unit"] == "char"

    # 空の文だけなら, 勧めも注意も無し
    empty = compare_tokenizers(["", "  "])
    assert empty["recommended"] is None and empty["candidates"] == []
    assert empty["notes"] == []


def test_recommend_rule() -> None:
    """
    勧め方の境目 (ちょうど 2 割, 語彙に無い語が 1 % を超える場合) を
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 語彙の小さい順にたどり, ちょうど 2 割短ければ大きい語彙へ
    def make(unit: str, vocabulary: int, p95: float, unknown: float) -> dict:
        return {
            "unit": unit, "vocabulary": vocabulary, "tokens_p95": p95,
            "unknown_rate": unknown,
        }

    char = make("char", 50, 100.0, 0.0)
    small = make("subword", 500, 80.0, 0.0)
    large = make("subword", 2000, 70.0, 0.0)
    best, reason = textunits.recommend([char, small, large])
    assert best is small and "文字は 100 個" in reason
    best, _ = textunits.recommend([char, make("subword", 500, 81.0, 0.0)])
    assert best is char

    # 語彙に無い語が多い候補は外し, 1 つだけ残ればそれ
    word = make("word", 900, 20.0, 0.05)
    best, reason = textunits.recommend([char, word])
    assert best is char and "語彙の最も小さい" not in reason
    assert "文字だけ" in reason
    # 全てが多ければ, 最も少ないもの
    best, reason = textunits.recommend([
        make("char", 50, 100.0, 0.03), make("word", 900, 20.0, 0.02)
    ])
    assert best["unit"] == "word" and "1 % を超える" in reason


def test_compare_word_for_english(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    同じ語が繰り返す英語では, 文字より短い語を勧める関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        部分語を外すため

    Returns
    ----------
    None
    """
    # 部分語が無い場合は, その旨の注意
    monkeypatch.setattr(textunits, "has_subword", lambda: False)
    rng = np.random.default_rng(1)
    words = ["good", "movie", "bad", "story", "acting", "great", "boring"]
    texts = [" ".join(rng.choice(words, 8)) for _ in range(400)]
    result = compare_tokenizers(texts)
    assert [c["unit"] for c in result["candidates"]] == ["char", "word"]
    assert result["notes"] and "tokenizers" in result["notes"][0]
    assert result["recommended"]["unit"] == "word"
    assert result["recommended"]["length"] == 8

    # 部分語の手順は tokenizers が無いとエラー
    with pytest.raises(ValueError, match="tokenizers"):
        check_item_steps([{"op": "vocabulary", "unit": "subword"}], "text")
    with pytest.raises(ValueError, match="unit"):
        check_item_steps([{"op": "vocabulary", "unit": "byte"}], "text")

    # 語彙の手順が無い文は, 画面と同じ手順の名前で足すよう勧める
    with pytest.raises(
        ValueError,
        match="「語彙の作成とトークン化」か「学習済みのモデルの tokenizer でトークン化」の"
    ):
        check_item_steps([], "text")


@needs_subword
def test_subword_export(tmp_path: Path) -> None:
    """
    日本語の文で部分語を勧め, 書き出しと新しい文の変換が同じ区切りに
    なることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 分析での部分語の勧め (文字より並びが短い)
    texts = japanese_reviews(600)
    frame = pd.DataFrame({
        "review": texts, "label": ["良い", "悪い"] * 300,
    })
    path = tmp_path / "reviews.csv"
    frame.to_csv(path, index=False)
    data = load_data(path, text_column="review")
    result = profile(data, "label")["items"]["tokenizers"]
    char, _, subword = result["candidates"]
    assert subword["unit"] == "subword"
    assert subword["tokens_p95"] < char["tokens_p95"] * 0.8
    assert subword["unknown_rate"] <= 0.01
    recommended = result["recommended"]
    assert recommended["unit"] == "subword"

    # 勧めた手順での書き出しと, 新しい文への同じ区切り
    recipe = {
        "target": "label", "task": "classification",
        "item_steps": [recommended],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }
    export_dataset(data, recipe, tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    arrays, _ = dataset.arrays("train")
    assert arrays.shape[1] == recommended["length"]
    state = dataset.recipe["item_steps"][0]["state"]
    assert state["vocabulary"][:2] == ["<pad>", "<unk>"]
    first = dataset.transform_item(texts[0])
    again = dataset.transform_item(texts[0])
    assert first.tolist() == again.tolist() and first[0] > 1
    # 文字より短く, 埋め草は 0. 知らない文字は 1
    assert int((first > 0).sum()) < len(texts[0])
    assert 1 in dataset.transform_item("☃☃☃").tolist()

    # 部分語の区切りが無い状態はエラー
    with pytest.raises(ValueError, match="区切り"):
        encode_tokens(texts[0], {"unit": "subword"}, {"vocabulary": []})

    # 語彙の上限は文字も含む (多い文字から残し, 外れた文字は語彙に無い語)
    rare = [chr(0x4e00 + k) for k in range(600)]
    state = fit_vocabulary(rare + texts, {
        "unit": "subword", "max_tokens": 100
    })
    assert len(state["vocabulary"]) <= 100




def test_vocabulary_index_reused_id() -> None:
    """
    消えた語彙の id が別の語彙に使い回されても, 前の語彙の辞書を使わない
    ことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 語彙 first の辞書を作り, first を消す. 同じ長さで中身の違う語彙を,
    # first と同じ id になるまで作り直す (直す前は, 消したリストの場所が
    # すぐ使い回され, first の辞書が返った). 並べる途中のリストは先に作る
    itemprep.INDEX_CACHE.clear()
    kept: list = []
    first = ["<pad>", "<unk>", "a", "b"]
    itemprep.vocabulary_index(first)
    old_id = id(first)
    del first
    reused = None
    for count in range(10_000):
        candidate = ["<pad>", "<unk>", f"x{count}", f"y{count}"]
        if id(candidate) == old_id:
            reused = candidate
            break
        kept.append(candidate)
    if reused is None:
        # キャッシュが first を持つ間は, その id は使い回されない
        assert itemprep.INDEX_CACHE[old_id][0] == ["<pad>", "<unk>", "a", "b"]
        reused = kept[0]
    index = itemprep.vocabulary_index(reused)
    assert index == {word: k for k, word in enumerate(reused)}

    # 同じ語彙なら同じ辞書. 足した後は作り直す. 9 件を超えると捨てる
    assert itemprep.vocabulary_index(reused) is index
    reused.append("z")
    assert itemprep.vocabulary_index(reused)["z"] == 4
    itemprep.INDEX_CACHE.clear()
    words = [["<pad>", "<unk>", f"w{count}"] for count in range(10)]
    for vocabulary in words[:9]:
        itemprep.vocabulary_index(vocabulary)
    assert len(itemprep.INDEX_CACHE) == 9
    itemprep.vocabulary_index(words[9])
    assert len(itemprep.INDEX_CACHE) == 1
    itemprep.INDEX_CACHE.clear()
