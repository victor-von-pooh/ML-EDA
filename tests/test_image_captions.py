"""
画像と説明文の組 (画像のフォルダに正解の表 metadata.csv を添えたもの) と,
学習済みのモデルの画像の前処理, 正解の並びの終わりの番号のテスト
"""
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    check_place, export_dataset, load_data, load_dataset, model_inputs,
    prepare, profile, suggest_target_length
)
from ml_eda import imageprep, targetprep, textunits
from ml_eda.itemprep import check_item_steps
from ml_eda.targetprep import encode_target

# 画像の一辺の画素の数 (前処理器がそろえる大きさ)
SIZE = 32

# 説明文 (画像の番号ごと)
CAPTIONS = ["あかい まる", "あおい まる", "きいろい まる", "あかい しかく",
            "あおい しかく", "きいろい しかく", "あかい さんかく",
            "あおい さんかく"]


def write_images(root: Path, count: int = 8, table: bool = True) -> None:
    """
    色の違う画像と, 画像ごとの説明文を書いた metadata.csv を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    count: int = 8
        画像の数
    table: bool = True
        metadata.csv も書くか

    Returns
    ----------
    None
    """
    # 大きさをばらつかせ (前処理器がそろえる), 1 枚は灰色にする
    from PIL import Image

    root.mkdir(parents=True, exist_ok=True)
    lines = ["file_name,caption"]
    for index in range(count):
        size = (20 + index, 24)
        color = (index * 30 % 256, 100, 200 - index * 20)
        image = Image.new("RGB", size, color)
        if index == 1:
            image = image.convert("L")
        image.save(root / f"{index:02d}.png")
        lines.append(f"{index:02d}.png,{CAPTIONS[index % len(CAPTIONS)]}")
    if table:
        (root / "metadata.csv").write_text("\n".join(lines) + "\n",
                                           encoding="utf-8")


def image_processor() -> Any:
    """
    小さな ViT の画像の前処理器を返す関数 (平均と標準偏差は 0.5)

    Parameters
    ----------
    None

    Returns
    ----------
    processor: Any
        transformers の ViTImageProcessor
    """
    # 学習済みのモデルが学んだ値の代わり
    import transformers

    processor = transformers.ViTImageProcessor(
        size={"height": SIZE, "width": SIZE}, do_resize=True,
        do_normalize=True, image_mean=[0.5] * 3, image_std=[0.5] * 3
    )

    return processor


def encoder_decoder(decoder: Any, **values: Any) -> Any:
    """
    小さな ViT と文を出す側を組んだ VisionEncoderDecoder の設定を返す関数

    Parameters
    ----------
    decoder: Any
        文を出す側の設定 (GPT2Config など)
    **values: Any
        組んだ設定に書く値 (decoder_start_token_id など)

    Returns
    ----------
    config: Any
        transformers の VisionEncoderDecoderConfig
    """
    # 重みは作らない (PyTorch が無くても作れる)
    import transformers

    encoder = transformers.ViTConfig(
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, image_size=SIZE, patch_size=8
    )
    config = transformers.VisionEncoderDecoderConfig \
        .from_encoder_decoder_configs(encoder, decoder)
    for name, value in values.items():
        setattr(config, name, value)

    return config


def save_vit_gpt2(place: Path, pad: bool = True) -> Any:
    """
    ViT と GPT-2 の形のモデルの前処理器, tokenizer, 設定を保存する関数
    (GPT-2 の tokenizer は終わりの番号を付けない)

    Parameters
    ----------
    place: Path
        保存するディレクトリ
    pad: bool = True
        詰め物の番号を終わりの番号と同じにして保存するか (False なら
        GPT-2 の配布のまま詰め物の番号を持たない)

    Returns
    ----------
    tokenizer: Any
        保存した tokenizer
    """
    # バイトごとの語彙. 始まり, 終わり, 詰め物は全て <|endoftext|> (0)
    import transformers
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    vocab = {"<|endoftext|>": 0}
    for char in bytes_to_unicode().values():
        vocab.setdefault(char, len(vocab))
    core = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    core.decoder = decoders.ByteLevel()
    tokenizer = transformers.GPT2TokenizerFast(
        tokenizer_object=core, bos_token="<|endoftext|>",
        eos_token="<|endoftext|>", unk_token="<|endoftext|>"
    )
    if pad:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(place)
    image_processor().save_pretrained(place)
    decoder = transformers.GPT2Config(
        vocab_size=len(tokenizer), n_embd=16, n_layer=1, n_head=2,
        n_positions=64, bos_token_id=0, eos_token_id=0,
        add_cross_attention=True, is_decoder=True
    )
    encoder_decoder(
        decoder, decoder_start_token_id=0, pad_token_id=0, eos_token_id=0
    ).save_pretrained(place)

    return tokenizer


def letter_tokenizer(cls: bool = True) -> Any:
    """
    文字ごとの語の表の tokenizer を返す関数

    Parameters
    ----------
    cls: bool = True
        BERT の形 ([CLS] 文 [SEP]) にするか. False なら前後に何も付けず,
        終わりの番号も区切りの番号も持たない

    Returns
    ----------
    tokenizer: Any
        transformers の PreTrainedTokenizerFast
    """
    # 先頭の 5 つは特別な番号
    import transformers
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from tokenizers import processors

    letters = sorted(set("".join(CAPTIONS)) | {"▁", "a"})
    index = {word: k for k, word in enumerate(
        ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    )}
    for letter in letters:
        index.setdefault(letter, len(index))
    core = Tokenizer(models.WordLevel(vocab=index, unk_token="[UNK]"))
    core.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Metaspace(), pre_tokenizers.Split("", "isolated")]
    )
    core.decoder = decoders.Metaspace()
    if not cls:
        tokenizer = transformers.PreTrainedTokenizerFast(
            tokenizer_object=core, unk_token="[UNK]", pad_token="[PAD]"
        )
        return tokenizer
    core.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", index["[CLS]"]),
                        ("[SEP]", index["[SEP]"])]
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, unk_token="[UNK]", pad_token="[PAD]",
        cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]"
    )

    return tokenizer


def save_vit_bert(place: Path, cls: bool = True) -> Any:
    """
    ViT と BERT の形のモデルの前処理器, tokenizer, 設定を保存する関数
    (BERT の tokenizer は [SEP] で終わり, eos_token_id を持たない)

    Parameters
    ----------
    place: Path
        保存するディレクトリ
    cls: bool = True
        letter_tokenizer の cls

    Returns
    ----------
    tokenizer: Any
        保存した tokenizer
    """
    # 始まりは [CLS] (2), 終わりは [SEP] (3). 設定の終わりは組んだ設定の
    # 上の階でなく, 文を出す側の設定にだけ書く
    import transformers

    tokenizer = letter_tokenizer(cls)
    tokenizer.save_pretrained(place)
    image_processor().save_pretrained(place)
    decoder = transformers.BertConfig(
        vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=64, is_decoder=True,
        add_cross_attention=True, pad_token_id=0, eos_token_id=3
    )
    encoder_decoder(
        decoder, decoder_start_token_id=2, pad_token_id=0
    ).save_pretrained(place)

    return tokenizer


def caption_recipe(model: str, length: int = 24) -> dict:
    """
    画像を学習済みのモデルの画像の前処理器で pixel_values にし, 説明文を同じ
    モデルの tokenizer で番号にするレシピを返す関数

    Parameters
    ----------
    model: str
        学習済みのモデルの名前 (手元のディレクトリ)
    length: int = 24
        正解の並びの長さ

    Returns
    ----------
    recipe: dict
        目的変数 caption, 画像と正解の文の手順のレシピ
    """
    # タスクは書かない (none)
    recipe = {
        "target": "caption",
        "item_steps": [{"op": "pretrained_image_processor", "model": model}],
        "target_steps": [
            {"op": "pretrained_tokenizer", "model": model, "length": length}
        ],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }

    return recipe


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> Any:
    """
    Hugging Face に取りに行かない設定で, 読み込みのキャッシュを空にする
    関数 (transformers か Pillow が無ければ飛ばす)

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
    pytest.importorskip("PIL")
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(textunits, "PRETRAINED_CACHE", {})
    monkeypatch.setattr(targetprep, "PREFIXED_CACHE", {})
    monkeypatch.setattr(targetprep, "CONFIG_CACHE", {})
    monkeypatch.setattr(imageprep, "PROCESSOR_CACHE", {})

    return transformers


def test_image_metadata_table(tmp_path: Path) -> None:
    """
    画像のフォルダの直下の metadata.csv の列が画像の行に足され, 表に行の
    無い画像とファイルの無い行が気付きになることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 03.png は表に無い. ghost.png は画像が無い. 区切りの \\ と ./ もそろえる
    pytest.importorskip("PIL")
    root = tmp_path / "shapes"
    write_images(root, 4, table=False)
    (root / "a").mkdir()
    (root / "03.png").rename(root / "a" / "03.png")
    (root / "metadata.csv").write_text(
        "file_name,caption\n"
        "00.png,あかい まる\n"
        "./01.png,あおい まる\n"
        "02.png,007\n"
        "ghost.png,だれもいない\n",
        encoding="utf-8"
    )
    result = check_place(root)
    assert result["readable"] is True
    assert result["notes"] == [
        "表 metadata.csv の列を、画像ごとの行に足して読みます。列 file_name "
        "に書いた場所の画像と結び付けます。"
    ]
    data = load_data(root)
    assert data.source["loader"] == "image_folder"
    rows = data.frame.set_index("path")
    assert rows["caption"].dropna().to_dict() == {
        "00.png": "あかい まる", "01.png": "あおい まる", "02.png": "007",
    }
    assert rows["caption"].isna().to_dict()["a/03.png"]
    assert "label" not in data.frame.columns
    assert data.source["metadata"] == {
        "columns": ["caption"], "unlisted": 1, "missing": 1,
        "missing_examples": ["ghost.png"],
    }
    first = int(data.frame.index[data.frame["path"] == "00.png"][0])
    assert data.load_item(first).shape == (24, 20, 3)

    # 分析の気付き (表に行の無い画像 1 枚と, 画像の無い行 1 行)
    result = profile(data)
    json.dumps(result)
    found = {item["code"]: item for item in result["findings"]}
    assert "1 件" in found["unlisted_images"]["message"]
    assert found["unlisted_images"]["columns"] == ["caption"]
    assert "ghost.png" in found["missing_images"]["message"]
    assert found["missing_images"]["columns"] == ["path"]

    # 同じ画像の行が 2 つある表は, 直し方を添えて止める
    (root / "metadata.csv").write_text(
        "file_name,caption\n00.png,a\n./00.png,b\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="同じ画像の行") as error:
        load_data(root)
    assert str(tmp_path) not in str(error.value)

    # 読み込みの列と重なる列は, 名前の後ろに _ を付けて読む
    (root / "metadata.csv").write_text(
        "file_name,width,caption\n00.png,3,a\n", encoding="utf-8"
    )
    data = load_data(root)
    first = data.frame.set_index("path").loc["00.png"]
    assert (first["width"], first["width_"], first["caption"]) == (
        20, "3", "a"
    )
    assert data.source["metadata"]["renamed"] == {"width": "width_"}
    renamed = ("表 metadata.csv の、読み込みが作る列と同じ名前の列は、名前の後"
               "ろに _ を付けて読みます (width は width_)。")
    assert check_place(root)["notes"][0].endswith(f"結び付けます。{renamed}")
    assert renamed in [item["message"] for item in profile(data)["findings"]]


def test_image_metadata_kept_label_table(tmp_path: Path) -> None:
    """
    文字のラベルの列がある metadata.csv は, 今までどおりラベルを付けてから残
    りの列を足し, クラスのフォルダでは正解の表の列とフォルダのラベルを一緒に
    持つことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # ラベルの列 (class) がある表: 表に無い画像は読まず, 残りの列だけを足す
    pytest.importorskip("PIL")
    labeled = tmp_path / "labeled"
    write_images(labeled, 3, table=False)
    (labeled / "metadata.csv").write_text(
        "file_name,class,caption\n00.png,cat,a\n01.png,dog,b\n",
        encoding="utf-8"
    )
    data = load_data(labeled)
    assert data.frame["path"].tolist() == ["00.png", "01.png"]
    assert data.frame["label"].tolist() == ["cat", "dog"]
    assert data.source["label_table"]["table"] == "metadata.csv"
    assert data.source["metadata"]["columns"] == ["caption"]
    assert data.frame["caption"].tolist() == ["a", "b"]
    assert "class" not in data.frame.columns

    # ラベルの表 (labels.csv) と正解の表を一緒に置くと, ラベルの表で除いた
    # 画像の行を, 画像の無い行に数えない
    both = tmp_path / "both"
    write_images(both, 3, table=False)
    (both / "labels.csv").write_text(
        "file,label\n00.png,cat\n01.png,dog\n", encoding="utf-8"
    )
    (both / "metadata.csv").write_text(
        "file_name,caption\n00.png,a\n01.png,b\n02.png,c\nghost.png,d\n",
        encoding="utf-8"
    )
    data = load_data(both)
    assert data.frame["label"].tolist() == ["cat", "dog"]
    assert data.frame["caption"].tolist() == ["a", "b"]
    assert data.source["metadata"] == {
        "columns": ["caption"], "unlisted": 0, "missing": 1,
        "missing_examples": ["ghost.png"],
    }

    # 列 file_name の無い表も今までどおり (ラベルの列が無ければ使わない)
    plain = tmp_path / "plain"
    write_images(plain, 2, table=False)
    (plain / "metadata.csv").write_text(
        "name,caption\n00.png,a\n", encoding="utf-8"
    )
    data = load_data(plain)
    assert "caption" not in data.frame.columns
    assert "metadata" not in data.source

    # クラスのフォルダ: ラベルはフォルダ, 説明文は表
    classes = tmp_path / "classes"
    write_images(classes / "cat", 2, table=False)
    write_images(classes / "dog", 1, table=False)
    (classes / "metadata.csv").write_text(
        "file_name,caption\ncat/00.png,ねこ\ncat/01.png,こねこ\n"
        "dog/00.png,いぬ\n", encoding="utf-8"
    )
    data = load_data(classes)
    assert data.roles["label"] == "label"
    assert data.frame.set_index("path")[["label", "caption"]].to_dict(
        "index"
    ) == {"cat/00.png": {"label": "cat", "caption": "ねこ"},
          "cat/01.png": {"label": "cat", "caption": "こねこ"},
          "dog/00.png": {"label": "dog", "caption": "いぬ"}}


def test_label_numbers_are_columns(tmp_path: Path) -> None:
    """
    数のラベルの列は, ラベルに使った上で数の列にもなり, 残りの列と一緒に, 推論
    の読み方 (label_table=False) でも同じ名前で同じ写真に付くことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 02 は正解が空, ghost は画像が無い. 名前は, ラベルの表と同じく拡張子が無くて
    # もよい
    pytest.importorskip("PIL")
    root = tmp_path / "photos"
    write_images(root / "img", 3, table=False)
    for name, column in (("target", "target"), ("label", "label_")):
        (root / "metadata.csv").write_text(
            f"file_name,{name},age\n00,1.5,10\n01,2.5,20\n02,,30\n"
            "ghost,3.5,40\n", encoding="utf-8"
        )
        data = load_data(root)
        assert data.frame["path"].tolist() == ["img/00.png", "img/01.png"]
        assert data.frame["label"].tolist() == ["1.5", "2.5"]
        assert data.frame[column].tolist() == ["1.5", "2.5"]
        assert data.frame["age"].tolist() == ["10", "20"]
        assert data.source["metadata"]["columns"] == [column, "age"]
        codes = [item["code"] for item in profile(data)["findings"]]
        assert codes.count("missing_images") == 1
        assert ("renamed_columns" in codes) == (name == "label")
        assert f"列 ({name}、age) を" in check_place(root)["notes"][1]

        data = load_data(root, loader="image_folder", label_table=False)
        assert data.frame["age"].tolist() == ["10", "20", "30"]
        assert data.frame[column].tolist()[:2] == ["1.5", "2.5"]
        assert data.source["metadata"]["columns"] == [column, "age"]


def test_added_columns_keep_classes(tmp_path: Path) -> None:
    """
    ラベルの他の列があっても, 分類の課題で読む写真とラベルと書き出す値は, ラベ
    ルだけの表と変わらないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("PIL")
    found = []
    for name, head in (("plain", "file_name,label"),
                       ("wide", "file_name,label,width,age")):
        root = tmp_path / name
        write_images(root, 12, table=False)
        rows = [f"{index:02}.png,{index % 2}" + (
            f",{index},{index * 10}" if name == "wide" else ""
        ) for index in range(12)]
        (root / "metadata.csv").write_text(
            "\n".join([head, *rows]) + "\n", encoding="utf-8"
        )
        data = load_data(root)
        export_dataset(data, {
            "format_version": 1, "task": "classification", "target": "label",
            "steps": [], "split": {"method": "random", "valid": 0.25,
                                   "test": 0.25, "seed": 0},
            "item_steps": [{"op": "grayscale"},
                           {"op": "resize", "height": 8, "width": 8}]
        }, tmp_path / f"{name}_dataset")
        dataset = load_dataset(tmp_path / f"{name}_dataset")
        found.append((data, dataset))
    (first, narrow), (second, wide) = found
    assert list(second.frame.columns) == [
        *first.frame.columns, "width_", "age"
    ]
    pd.testing.assert_frame_equal(first.frame, second.frame[
        first.frame.columns
    ])
    assert first.roles == second.roles
    for split in ("train", "valid", "test"):
        for left, right in zip(narrow.arrays(split), wide.arrays(split)):
            np.testing.assert_array_equal(left, right)


def test_columns_beside_labels_never_stop(tmp_path: Path) -> None:
    """
    残りの列を読めない表でも, 今までどおりラベルを付けてフォルダを読み, 読まな
    い理由を伝えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("PIL")
    root = tmp_path / "photos"
    write_images(root, 2, table=False)
    (root / "metadata.csv").write_text(
        "file_name,label,age\n00.png,cat,1\n./00.png,dog,2\n01.png,dog,3\n",
        encoding="utf-8"
    )
    data = load_data(root)
    assert data.frame["label"].tolist() == ["cat", "dog"]
    assert "age" not in data.frame and "metadata" not in data.source
    [found] = [item for item in profile(data)["findings"]
               if item["code"] == "unread_metadata"]
    assert found["severity"] == "warning"
    assert "同じ画像の行が 2 つ以上あります (例: 00.png)" in found["message"]


def test_image_processor_export(tmp_path: Path, offline: Any) -> None:
    """
    学習済みのモデルの画像の前処理器で, 学習と推論の画像が前処理器を直接
    呼んだときと同じ pixel_values になり, model_inputs が image_processor
    の鍵で前処理器を返すことを確認する関数 (transformers か Pillow が無けれ
    ば飛ばす. ネットワークも PyTorch も使わない)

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
    # 大きさがばらつき灰色の混ざる画像でも, 大きさと色の注意は出ない
    from PIL import Image

    transformers = offline
    model = tmp_path / "tiny-vit-gpt2"
    save_vit_gpt2(model)
    root = tmp_path / "shapes"
    write_images(root)
    data = load_data(root)
    recipe = caption_recipe(str(model))
    prepared = prepare(data, recipe, read_items=False)
    assert not [note for note in prepared.notes
                if "大きさ" in note or "灰色" in note]

    # 書き出した配列は前処理器を直接呼んだ値 (灰色は RGB にしてから)
    export_dataset(data, recipe, tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    step = dataset.recipe["item_steps"][0]
    assert step["state"] == {
        "model": str(model), "revision": None,
        "transformers": transformers.__version__, "input": "pixel_values",
    }
    processor = transformers.AutoImageProcessor.from_pretrained(model)
    x, _ = dataset.arrays("train")
    assert x.shape[1:] == (3, SIZE, SIZE) and x.dtype == np.float32
    for row, path in zip(x, dataset.frames["train"]["path"]):
        image = Image.open(root / path).convert("RGB")
        expected = processor(images=image, return_tensors="np")
        assert np.allclose(row, expected["pixel_values"][0])

    # 推論の 1 件も同じ配列
    first = np.asarray(Image.open(root / dataset.frames["train"]["path"]
                                  .iloc[0]))
    assert np.allclose(dataset.transform_item(first), x[0])

    # モデルの入力は pixel_values で, 鍵 image_processor に前処理器を持つ
    result = model_inputs(tmp_path / "ds")
    json.dumps(result)
    assert result["inputs"] == [{
        "name": "pixel_values", "shape": [None, 3, SIZE, SIZE],
        "dtype": "float32",
        "image_processor": {"model": str(model), "revision": None},
    }]
    assert result["target_kind"] == "text"


def test_image_processor_placement() -> None:
    """
    学習済みのモデルの画像の前処理を, 最後でない所や正規化と一緒に置くと止まる
    ことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 最後に 1 つだけ置き, normalize とは一緒に使わない
    pytest.importorskip("transformers")
    step = {"op": "pretrained_image_processor", "model": "m"}
    check_item_steps([{"op": "resize", "width": 8, "height": 8}, step],
                     "image")
    for steps in (
        [step, {"op": "rgb"}],
        [step, step],
        [{"op": "normalize"}, step],
    ):
        with pytest.raises(ValueError, match="最後に 1 つだけ"):
            check_item_steps(steps, "image")
    with pytest.raises(ValueError, match="学習済みのモデルの名前"):
        check_item_steps([{"op": "pretrained_image_processor"}], "image")


def test_target_end_gpt2(tmp_path: Path, offline: Any) -> None:
    """
    終わりの番号を付けない tokenizer (GPT-2 の形) では, 終わりの番号を
    正解の並びの後ろに足し, 書き出し, 1 件の番号, 長さの勧めで同じに数える
    ことを確認する関数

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
    # 始まり, 終わり, 詰め物は全て 0. 並びは [0, 文, 0] で, 詰め物とは
    # マスクで見分ける
    model = tmp_path / "tiny-vit-gpt2"
    tokenizer = save_vit_gpt2(model)
    root = tmp_path / "shapes"
    write_images(root)
    export_dataset(load_data(root), caption_recipe(str(model)),
                   tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    state = dataset.recipe["target_steps"][0]["state"]
    assert (state["eos"], state["end"], state["start"], state["prefix"]) == (
        0, 0, 0, [0]
    )
    _, y = dataset.arrays("train")
    for row, text in zip(y, dataset.frames["train"]["caption"]):
        expected = [0, *tokenizer(text)["input_ids"], 0]
        rest = 24 - len(expected)
        assert row[0].tolist() == expected + [0] * rest
        assert row[1].tolist() == [1] * len(expected) + [0] * rest

    # 推論で番号にする 1 件と, 長さの勧めも終わりの番号を数える
    body = tokenizer("あかい まる")["input_ids"]
    pair = encode_target("あかい まる", {}, state)
    assert pair[0, :len(body) + 2].tolist() == [0, *body, 0]
    assert int(pair[1].sum()) == len(body) + 2
    suggested = suggest_target_length(["あかい まる"], {"model": str(model)})
    assert suggested["longest"] == len(body) + 2

    # end を持たない古い state は, 終わりの番号を足さない
    old = {key: value for key, value in state.items() if key != "end"}
    assert int(encode_target("あかい まる", {}, old)[1].sum()) == (
        len(body) + 1
    )

    # 文の途中の終わりの番号は今までどおり止める
    with pytest.raises(ValueError, match="特別な番号"):
        encode_target("あか<|endoftext|>い", {}, state)

    # 詰め物の番号を持たない配布のままの tokenizer は, 終わりの番号を
    # 詰め物にも使う
    bare = tmp_path / "tiny-vit-gpt2-bare"
    assert save_vit_gpt2(bare, pad=False).pad_token_id is None
    state = targetprep.fit_target_tokenizer(
        ["あかい まる"], {"model": str(bare), "length": 24}
    )
    assert (state["pad"], state["eos"], state["end"]) == (0, 0, 0)
    pair = encode_target("あかい まる", {}, state)
    assert pair[0, :len(body) + 2].tolist() == [0, *body, 0]
    assert int(pair[1].sum()) == len(body) + 2


def test_target_end_bert(tmp_path: Path, offline: Any) -> None:
    """
    [SEP] で終わる tokenizer (BERT の形) では [SEP] を終わりの番号にして
    足さず, 終わりの番号を持たない tokenizer ではモデルの設定の値を足す
    ことを確認する関数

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
    # BERT の形: [CLS] 文 [SEP]. eos は [SEP] (3), 足す番号は無い
    model = tmp_path / "tiny-vit-bert"
    tokenizer = save_vit_bert(model)
    root = tmp_path / "shapes"
    write_images(root)
    export_dataset(load_data(root), caption_recipe(str(model)),
                   tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    state = dataset.recipe["target_steps"][0]["state"]
    assert (state["eos"], state["end"], state["start"], state["prefix"]) == (
        3, None, None, [2]
    )
    _, y = dataset.arrays("train")
    for row, text in zip(y, dataset.frames["train"]["caption"]):
        expected = tokenizer(text)["input_ids"]
        assert expected[0] == 2 and expected[-1] == 3
        assert row[0, :len(expected)].tolist() == expected
        assert int(row[1].sum()) == len(expected)

    # 前後に何も付けず, 終わりと区切りの番号を持たない tokenizer: モデルの
    # 設定 (文を出す側) の eos_token_id を後ろに足す. 始まりも設定の値
    bare = tmp_path / "tiny-vit-bare"
    plain = save_vit_bert(bare, cls=False)
    state = targetprep.fit_target_tokenizer(
        ["あかい"], {"model": str(bare), "length": 16}
    )
    assert (state["eos"], state["end"], state["start"], state["prefix"]) == (
        3, 3, 2, [2]
    )
    body = plain("あかい")["input_ids"]
    pair = encode_target("あかい", {}, state)
    assert pair[0, :len(body) + 2].tolist() == [2, *body, 3]
    suggested = suggest_target_length(["あかい"], {"model": str(bare)})
    assert suggested["longest"] == len(body) + 2


def test_target_end_unknown_is_eos(tmp_path: Path, offline: Any) -> None:
    """
    知らない語の番号が終わりの番号と同じで, 後ろに終わりの番号を付けない
    tokenizer でも, 文の最後の知らない語を後ろに付けた番号と取り違えず,
    終わりの番号を足すことを確認する関数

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
    # 語は「あ」と「い」だけ. a は知らない語で, 終わりと同じ 1 になる
    from tokenizers import Tokenizer, models, pre_tokenizers

    transformers = offline
    index = {"<pad>": 0, "</s>": 1, "あ": 2, "い": 3}
    core = Tokenizer(models.WordLevel(vocab=index, unk_token="</s>"))
    core.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    place = tmp_path / "unknown-eos"
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token="<pad>", eos_token="</s>",
        unk_token="</s>"
    ).save_pretrained(place)
    state = targetprep.fit_target_tokenizer(
        ["あい"], {"model": str(place), "length": 8}
    )
    assert (state["eos"], state["end"]) == (1, 1)
    assert encode_target("あい", {}, state)[0, :3].tolist() == [2, 3, 1]
