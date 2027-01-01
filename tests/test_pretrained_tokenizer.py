import sys
import types
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from ml_eda import export_dataset, load_data, load_dataset, prepare
from ml_eda import textunits
from ml_eda.itemprep import check_item_steps, encode_pretrained


class FakeTokenizer:
    def __init__(self, pad: Optional[str] = "[PAD]", limit: int = 512):
        # 語から番号 (0 はパディング, 1 は語彙に無い語) を保存
        self.vocab = {"[PAD]": 0, "[UNK]": 1, "this": 2, "is": 3}
        # パディングトークンと長さの上限を保存
        self.pad_token = pad
        self.model_max_length = limit

    def __call__(
        self, text: str, padding: str, truncation: bool, max_length: int
    ) -> dict:
        """
        文を語の番号と attention_mask にする関数 (transformers の呼び方を
        まねる)

        Parameters
        ----------
        text: str
            文
        padding: str
            max_length だけを受ける
        truncation: bool
            True だけを受ける
        max_length: int
            トークン列の長さ

        Returns
        ----------
        encoded: dict
            input_ids と attention_mask
        """
        # 空白で区切り, 知らない語は 1, 長さで切ってからパディングで埋める
        assert padding == "max_length" and truncation
        ids = [self.vocab.get(word, 1) for word in text.split()][:max_length]
        mask = [1] * len(ids) + [0] * (max_length - len(ids))
        encoded = {
            "input_ids": ids + [0] * (max_length - len(ids)),
            "attention_mask": mask,
        }

        return encoded


def write_reviews(root: Path) -> None:
    """
    2 つのラベルの短い文のフォルダを書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ

    Returns
    ----------
    None
    """
    # クラスごとに 6 件の文
    for label, words in (("pos", "good great"), ("neg", "bad awful")):
        (root / label).mkdir(parents=True)
        for index in range(6):
            (root / label / f"{index}.txt").write_text(
                f"this is {words} {index}", encoding="utf-8"
            )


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
    # 偽の transformers の AutoTokenizer と, 読み込みのキャッシュの空にした
    # もの (revision はハッシュに固定できたことにする)
    calls: list = []

    def from_pretrained(model: str, **kwargs: Any) -> FakeTokenizer:
        calls.append((model, kwargs))
        return FakeTokenizer()

    module = types.ModuleType("transformers")
    module.AutoTokenizer = types.SimpleNamespace(  # type: ignore
        from_pretrained=from_pretrained
    )
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setattr(textunits, "has_pretrained", lambda: True)
    monkeypatch.setattr(textunits, "PRETRAINED_CACHE", {})
    monkeypatch.setattr(
        textunits, "pinned_revision", lambda model, revision: "a" * 40
    )

    return calls


def test_pretrained_export(tmp_path: Path, fake_hub: list) -> None:
    """
    学習済みのモデルの tokenizer で, 文が input_ids と attention_mask の配列で
    書き出され, モデルの名前と固定した revision がレシピに残ることを
    確認する関数 (ネットワークを使わない)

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
    # 長さ 6 で書き出す
    write_reviews(tmp_path / "reviews")
    recipe = {
        "target": "label", "task": "classification",
        "item_steps": [
            {"op": "pretrained_tokenizer", "model": "org/bert", "length": 6}
        ],
        "split": {"method": "stratified", "valid": 0.25},
    }
    export_dataset(load_data(tmp_path / "reviews"), recipe, tmp_path / "ds")

    # 1 件は (2, 長さ) の int64. 0 行目は番号, 1 行目は attention_mask
    dataset = load_dataset(tmp_path / "ds")
    x, _ = dataset.arrays("train")
    assert x.dtype == np.int64 and x.shape[1:] == (2, 6)
    assert x[:, 0, :2].tolist() == [[2, 3]] * len(x)
    assert x[:, 1].tolist() == [[1, 1, 1, 1, 1, 0]] * len(x)

    # レシピにモデルと固定した revision. 配布元のコードは動かさない
    state = dataset.recipe["item_steps"][0]["state"]
    assert state == {"model": "org/bert", "revision": "a" * 40}
    assert fake_hub[0] == (
        "org/bert", {"revision": None, "trust_remote_code": False}
    )

    # 新しい 1 件にも当てはめた revision の tokenizer を使う
    one = dataset.transform_item("this is new")
    assert one.shape == (2, 6) and one[0, :3].tolist() == [2, 3, 1]
    assert fake_hub[-1][1]["revision"] == "a" * 40


def test_prefix_and_cut_texts(tmp_path: Path, fake_hub: list) -> None:
    """
    文の前に付ける言葉が, 書き出す文と新しい 1 件の両方に付くことと, 長すぎて後
    ろを切った文の件数を伝えることを確認する関数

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
    # 文は 5 語. 前に 1 語を付けると 6 語
    write_reviews(tmp_path / "reviews")
    (tmp_path / "reviews/pos/0.txt").write_text(
        "this is good great and long", encoding="utf-8"
    )
    step = {"op": "pretrained_tokenizer", "model": "org/bert", "length": 6,
            "prefix": "is "}
    recipe = {"target": "label", "task": "classification",
              "item_steps": [step],
              "split": {"method": "stratified", "valid": 0.25}}
    data = load_data(tmp_path / "reviews")
    export_dataset(data, recipe, tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    x, _ = dataset.arrays("train")
    assert x[:, 0, :3].tolist() == [[3, 2, 3]] * len(x)
    assert dataset.transform_item("this is new")[0].tolist() == [
        3, 2, 3, 1, 0, 0
    ]

    # ちょうど 6 語の文は切っていないので数えない
    [note] = prepare(data, recipe).notes
    assert note.startswith("長すぎて後ろを切った文が 1 件あります (並びの長さ")
    assert "「並びの長さ」を増やしてください。" in note
    longer = {**recipe, "item_steps": [{**step, "length": 8}]}
    assert prepare(data, longer).notes == []
    with pytest.raises(ValueError, match="文字で書いてください: 3"):
        check_item_steps([{**step, "prefix": 3}], "text")

    # 表に足した文でも同じ
    table = tmp_path / "table.csv"
    table.write_text("\n".join(["説明,値"] + [
        f"this is{' long' * (index % 7)},{index}" for index in range(28)
    ]), encoding="utf-8")
    [note] = [text for text in prepare(load_data(table), {
        "target": "値", "task": "regression", "split": {"valid": 0.25},
        "steps": [{"op": "drop_columns", "columns": ["説明"]}],
        "materials": [{"name": "about", "kind": "text", "column": "説明",
                       "item_steps": [step]}]
    }).notes if "切った" in text]
    assert note.startswith("入力データ about: 長すぎて後ろを切った文が 12 件あります")


def test_pretrained_checks(tmp_path: Path, fake_hub: list) -> None:
    """
    手順の置き方, パディングトークン, 長さの上限, 読めない tokenizer の
    エラーを確認する関数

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
    # 自前の語彙と一緒, 最後でない, モデルの名前が無い
    step = {"op": "pretrained_tokenizer", "model": "org/bert"}
    for steps in (
        [{"op": "vocabulary"}, step],
        [step, {"op": "normalize_text"}],
        [step, step],
    ):
        with pytest.raises(ValueError, match="最後に"):
            check_item_steps(steps, "text")
    with pytest.raises(ValueError, match="学習済みのモデルの名前"):
        check_item_steps([{"op": "pretrained_tokenizer"}], "text")
    check_item_steps([{"op": "normalize_text"}, step], "text")

    # パディングトークンが無い, 長さがモデルの上限を超える
    from ml_eda.itemprep import fit_pretrained

    textunits.PRETRAINED_CACHE[("org/gpt", None)] = FakeTokenizer(pad=None)
    with pytest.raises(ValueError, match="パディングトークン"):
        fit_pretrained([], {"model": "org/gpt"})
    textunits.PRETRAINED_CACHE[("org/short", None)] = FakeTokenizer(limit=8)
    with pytest.raises(ValueError, match="上限 8"):
        fit_pretrained([], {"model": "org/short", "length": 16})

    # 読めない tokenizer は場所を出さずに日本語の文で止める
    def broken(model: str, **kwargs: Any) -> None:
        raise OSError(f"{model} is not a valid model identifier")

    sys.modules["transformers"].AutoTokenizer.from_pretrained = broken
    local = tmp_path / "saved"
    with pytest.raises(ValueError, match="tokenizer を読めません") as error:
        encode_pretrained("this", {"model": str(local)}, {})
    assert str(tmp_path) not in str(error.value)


def test_pretrained_without_transformers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    transformers が無い環境では, データを読む前に入れ方を添えて止まることを
    確認する関数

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
    # 無いことにして, 確認と前と後の様子の準備
    monkeypatch.setattr(textunits, "has_pretrained", lambda: False)
    step = {"op": "pretrained_tokenizer", "model": "org/bert"}
    with pytest.raises(ValueError, match="sentencepiece>=0.2"):
        check_item_steps([step], "text")
    write_reviews(tmp_path / "reviews")
    recipe = {
        "target": "label", "item_steps": [step],
        "split": {"method": "stratified", "valid": 0.25},
    }
    with pytest.raises(ValueError, match="transformers"):
        prepare(load_data(tmp_path / "reviews"), recipe)


def test_pretrained_real_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    手元に保存した本物の tokenizer で書き出し, tokenizer をそのまま呼んだ
    番号と同じになることを確認する関数 (transformers が無ければ飛ばす.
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
    # Hugging Face に取りに行かない設定で, 語の表だけの tokenizer を
    # 作って保存 (読み込みは保存したディレクトリから)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = ["[PAD]", "[UNK]", "this", "is", "good", "great", "bad"]
    core = Tokenizer(models.WordLevel(
        {word: k for k, word in enumerate(words)}, unk_token="[UNK]"
    ))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token="[PAD]", unk_token="[UNK]"
    ).save_pretrained(tmp_path / "saved")

    # 書き出しと, tokenizer をそのまま呼んだ結果の比較
    write_reviews(tmp_path / "reviews")
    model = str(tmp_path / "saved")
    recipe = {
        "target": "label", "task": "classification",
        "item_steps": [
            {"op": "pretrained_tokenizer", "model": model, "length": 8}
        ],
        "split": {"method": "stratified", "valid": 0.25},
    }
    export_dataset(load_data(tmp_path / "reviews"), recipe, tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    assert dataset.recipe["item_steps"][0]["state"] == {
        "model": model, "revision": None,
    }
    tokenizer = transformers.AutoTokenizer.from_pretrained(model)
    expected = tokenizer(
        "this is good great 0", padding="max_length", truncation=True,
        max_length=8
    )
    one = dataset.transform_item("this is good great 0")
    assert one[0].tolist() == expected["input_ids"]
    assert one[1].tolist() == expected["attention_mask"]
