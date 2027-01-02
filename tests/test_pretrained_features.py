import json
import sys
import types
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from ml_eda import (
    export_dataset, load_data, load_dataset, model_inputs, prepare,
    preview_items, read_audio
)
from ml_eda import audioprep, textunits
from ml_eda.audioprep import apply_extractor, fit_extractor
from ml_eda.audioprep import mix_channels, resample
from ml_eda.itemprep import check_item_steps, fit_item_steps


class FakeExtractor:
    def __init__(
        self, name: str = "input_values", mask: bool = True,
        rate: int = 16000
    ):
        # 入力の名前, 注意のマスクを使うか, 標本化の周波数を保存
        self.model_input_names = [name, "attention_mask"]
        self.return_attention_mask = mask
        self.sampling_rate = rate

    def __call__(
        self, samples: np.ndarray, sampling_rate: int, return_tensors: str,
        padding: Optional[str] = None, max_length: Optional[int] = None,
        truncation: Optional[bool] = None,
        return_attention_mask: Optional[bool] = None
    ) -> dict:
        """
        音声を 2 倍にして決まった長さに埋めるか切る関数 (transformers の
        呼び方をまねる. input_features では (4, 10) の 1 を返す)

        Parameters
        ----------
        samples: np.ndarray
            (サンプル数,) のサンプル
        sampling_rate: int
            標本化の周波数
        return_tensors: str
            np だけを受ける
        padding: Optional[str] = None
            max_length か None
        max_length: Optional[int] = None
            埋めるか切るサンプル数
        truncation: Optional[bool] = None
            長い音声を切るか
        return_attention_mask: Optional[bool] = None
            マスクも返すか

        Returns
        ----------
        encoded: dict
            件数の軸を前に付けた配列
        """
        # 1 次元の標本だけを受け, 周波数はモデルと同じ
        assert samples.ndim == 1 and return_tensors == "np"
        assert sampling_rate == self.sampling_rate
        if self.model_input_names[0] == "input_features":
            encoded = {"input_features": np.ones((1, 4, 10), np.float32)}
            return encoded
        values = samples * 2
        mask = np.ones(len(values), dtype=np.int32)
        if padding == "max_length":
            assert truncation
            values = np.pad(values[:max_length],
                            (0, max(max_length - len(values), 0)))
            mask = (np.arange(max_length) < len(samples)).astype(np.int32)
        encoded = {"input_values": values[None].astype(np.float32)}
        if return_attention_mask:
            encoded["attention_mask"] = mask[None]

        return encoded


def write_sounds(root: Path, rate: int = 8000, channels: int = 1) -> None:
    """
    2 つのラベルの短い音声のフォルダを書く関数 (長さは 0.25 秒から 0.5 秒)

    Parameters
    ----------
    root: Path
        書くディレクトリ
    rate: int = 8000
        標本化の周波数
    channels: int = 1
        チャンネルの数

    Returns
    ----------
    None
    """
    # クラスごとに 5 件の 16 bit の PCM の WAVE
    for label, pitch in (("cat", 440), ("dog", 220)):
        (root / label).mkdir(parents=True)
        for index in range(5):
            count = int(rate * (0.25 + 0.05 * index))
            times = np.arange(count) / rate
            tone = 0.5 * np.sin(2 * np.pi * pitch * times)
            numbers = np.round(tone * 32767).astype("<i2")
            frames = np.repeat(numbers[:, None], channels, axis=1)
            with wave.open(str(root / label / f"{index}.wav"), "wb") as out:
                out.setnchannels(channels)
                out.setsampwidth(2)
                out.setframerate(rate)
                out.writeframes(frames.tobytes())


def sound_recipe(step: dict) -> dict:
    """
    周波数をそろえてから学習済みのモデルの特徴の抽出をかけるレシピを返す関数

    Parameters
    ----------
    step: dict
        学習済みのモデルの特徴の抽出の手順

    Returns
    ----------
    recipe: dict
        分類のレシピ
    """
    # 16 kHz の 1 チャンネルにそろえてから抽出
    recipe = {
        "target": "label", "task": "classification",
        "item_steps": [
            {"op": "resample", "rate": 16000},
            {"op": "mix_channels", "channels": 1}, step,
        ],
        "split": {"method": "stratified", "valid": 0.2, "seed": 0},
    }

    return recipe


@pytest.fixture
def fake_hub(monkeypatch: pytest.MonkeyPatch) -> dict:
    """
    transformers の代わりに偽の feature extractor を読み込ませる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    hub: dict
        calls (from_pretrained に渡した (モデル, 引数) の並び) と,
        extractor (返す偽の feature extractor. 差し替えられる)
    """
    # 偽の transformers の AutoFeatureExtractor と, 読み込みのキャッシュの
    # 空にしたもの (revision はハッシュに固定できたことにする)
    hub: dict = {"calls": [], "extractor": FakeExtractor()}

    def from_pretrained(model: str, **kwargs: Any) -> FakeExtractor:
        hub["calls"].append((model, kwargs))
        return hub["extractor"]

    def pinned(
        model: str, revision: Optional[str], filename: str
    ) -> Optional[str]:
        hub["pinned"] = filename
        return "c" * 40

    module = types.ModuleType("transformers")
    module.AutoFeatureExtractor = types.SimpleNamespace(  # type: ignore
        from_pretrained=from_pretrained
    )
    module.__version__ = "9.9.9"  # type: ignore
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setattr(textunits, "has_pretrained", lambda: True)
    monkeypatch.setattr(audioprep, "EXTRACTOR_CACHE", {})
    monkeypatch.setattr(textunits, "pinned_revision", pinned)

    return hub


def test_extractor_export(tmp_path: Path, fake_hub: dict) -> None:
    """
    学習済みのモデルの feature extractor で, 音声が input_values と
    attention_mask の配列で書き出され, モデルの名前, 固定した revision,
    transformers のバージョンがレシピに残り, model_inputs が使ったモデルを返す
    ことを確認する関数 (ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    fake_hub: dict
        偽の読み込みの記録と feature extractor

    Returns
    ----------
    None
    """
    # 8 kHz の音声を 16 kHz にそろえ, 0.5 秒 (8000 サンプル) で書き出す
    write_sounds(tmp_path / "sounds")
    step = {"op": "pretrained_feature_extractor", "model": "org/wav2vec2",
            "seconds": 0.5}
    export_dataset(
        load_data(tmp_path / "sounds"), sound_recipe(step), tmp_path / "ds"
    )

    # 1 件は (2, サンプル数) の float32. 0 行目は値, 1 行目は注意のマスク
    dataset = load_dataset(tmp_path / "ds")
    x, _ = dataset.arrays("train")
    assert x.dtype == np.float32 and x.shape[1:] == (2, 8000)
    assert set(np.unique(x[:, 1]).tolist()) == {0.0, 1.0}
    assert x[:, 1, 0].tolist() == [1.0] * len(x)
    assert float(np.abs(x[:, 0]).max()) > 0.5

    # レシピにモデル, 固定した revision, 版. 配布元のコードは動かさない
    state = dataset.recipe["item_steps"][-1]["state"]
    assert state == {
        "model": "org/wav2vec2", "revision": "c" * 40,
        "transformers": "9.9.9", "sampling_rate": 16000,
        "input": "input_values", "attention_mask": True,
    }
    assert fake_hub["pinned"] == "preprocessor_config.json"
    assert fake_hub["calls"][0] == (
        "org/wav2vec2", {"revision": None, "trust_remote_code": False}
    )

    # モデルの入力は 2 つで, 最初の入力に使ったモデルと revision
    result = model_inputs(tmp_path / "ds")
    json.dumps(result)
    assert result["inputs"] == [
        {"name": "input_values", "shape": [None, 8000], "dtype": "float32",
         "row": 0, "feature_extractor": {
             "model": "org/wav2vec2", "revision": "c" * 40}},
        {"name": "attention_mask", "shape": [None, 8000],
         "dtype": "float32", "row": 1},
    ]
    assert result["classes"] == ["cat", "dog"] and result["outputs"] == 2

    # 新しい 1 件にも当てはめた revision の feature extractor を使い,
    # 学習と同じ配列
    frame = dataset.frames["train"]
    first = tmp_path / "sounds" / frame["path"].iloc[0]
    assert np.array_equal(dataset.transform_item(first), x[0])
    assert fake_hub["calls"][-1][1]["revision"] == "c" * 40


def test_extractor_shapes(tmp_path: Path, fake_hub: dict) -> None:
    """
    マスクを使わない波形のモデルと特徴のモデルで, 1 件の形と
    model_inputs の入力の名前を確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    fake_hub: dict
        偽の読み込みの記録と feature extractor

    Returns
    ----------
    None
    """
    # マスクを使わない波形: (サンプル数,) で input_values だけ
    write_sounds(tmp_path / "sounds")
    data = load_data(tmp_path / "sounds")
    fake_hub["extractor"] = FakeExtractor(mask=False)
    step = {"op": "pretrained_feature_extractor", "model": "org/base",
            "seconds": 0.25}
    export_dataset(data, sound_recipe(step), tmp_path / "wave")
    x, _ = load_dataset(tmp_path / "wave").arrays("train")
    assert x.shape[1:] == (4000,)
    assert model_inputs(tmp_path / "wave")["inputs"] == [
        {"name": "input_values", "shape": [None, 4000], "dtype": "float32",
         "feature_extractor": {"model": "org/base", "revision": "c" * 40}},
    ]

    # 特徴: feature extractor の返す形のまま, 秒数は書かない
    fake_hub["extractor"] = FakeExtractor("input_features", mask=False)
    step = {"op": "pretrained_feature_extractor", "model": "org/whisper"}
    export_dataset(data, sound_recipe(step), tmp_path / "mel")
    x, _ = load_dataset(tmp_path / "mel").arrays("train")
    assert x.shape[1:] == (4, 10)
    inputs = model_inputs(tmp_path / "mel")["inputs"]
    assert inputs[0]["name"] == "input_features"
    assert inputs[0]["shape"] == [None, 4, 10]
    assert inputs[0]["feature_extractor"]["model"] == "org/whisper"


def test_extractor_checks(tmp_path: Path, fake_hub: dict) -> None:
    """
    手順の置き方, 周波数とチャンネル, 秒数, 扱えない入力のエラーを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    fake_hub: dict
        偽の読み込みの記録と feature extractor

    Returns
    ----------
    None
    """
    # 最後でない, 2 つある, 前に周波数をそろえる手順が無い
    step = {"op": "pretrained_feature_extractor", "model": "org/wav2vec2",
            "seconds": 1}
    resample = {"op": "resample", "rate": 16000}
    for steps in (
        [resample, step, {"op": "fix_length", "seconds": 1}],
        [resample, step, step],
        [step],
        [{"op": "mix_channels", "channels": 1}, step],
    ):
        with pytest.raises(ValueError, match="最後に 1 つだけ"):
            check_item_steps(steps, "audio")
    with pytest.raises(ValueError, match="学習済みのモデルの名前"):
        check_item_steps(
            [resample, {"op": "pretrained_feature_extractor"}], "audio"
        )
    with pytest.raises(ValueError, match="seconds"):
        check_item_steps([resample, {**step, "seconds": 0}], "audio")
    with pytest.raises(ValueError, match="text に使えない"):
        check_item_steps([step], "text")
    check_item_steps([resample, step], "audio")

    # 波形のモデル (seconds を書いたもの) の前の長さの統一は止め, 特徴の
    # モデル (seconds を書かないもの) の前には置ける
    fixed = [resample, {"op": "fix_length", "seconds": 1}]
    with pytest.raises(ValueError, match="置かないでください"):
        check_item_steps([*fixed, step], "audio")
    check_item_steps(
        [*fixed, {"op": "pretrained_feature_extractor", "model": "org/s2t"}],
        "audio"
    )

    # 周波数がモデルと違う (直し方として resample の周波数を出す)
    sound = {"samples": np.zeros((800, 1), np.float32), "sample_rate": 8000}
    params = {"model": "org/wav2vec2", "seconds": 0.1}
    with pytest.raises(ValueError, match="を 16000 にして"):
        fit_extractor([sound], params)
    state = fit_extractor([], params)
    with pytest.raises(ValueError, match="8000 Hz"):
        apply_extractor(sound, params, state)

    # 2 チャンネル, 当てはめていない
    stereo = {"samples": np.zeros((1600, 2), np.float32),
              "sample_rate": 16000}
    with pytest.raises(ValueError, match="チャンネルの数」を 1"):
        apply_extractor(stereo, params, state)
    with pytest.raises(ValueError, match="当てはめて"):
        apply_extractor(stereo, params, {})

    # 波形で秒数が無い, 特徴のモデルで秒数がある, 扱えない入力の名前,
    # 特徴のモデルが注意のマスクを使う (読み込みはモデルの名前ごとに保持
    # されるので, 偽の feature extractor ごとに名前を変える)
    with pytest.raises(ValueError, match=r"そろえる長さ \(秒\)」を"):
        fit_extractor([], {"model": "org/wav2vec2"})
    fake_hub["extractor"] = FakeExtractor("input_features", mask=False)
    with pytest.raises(ValueError, match="書かないで"):
        fit_extractor([], {**params, "model": "org/mel"})
    fake_hub["extractor"] = FakeExtractor("input_features", mask=True)
    with pytest.raises(ValueError, match="まだ扱えません"):
        fit_extractor([], {"model": "org/whisper"})
    fake_hub["extractor"] = FakeExtractor("pixel_values")
    with pytest.raises(ValueError, match="pixel_values"):
        fit_extractor([], {"model": "org/vision"})

    # 読めない feature extractor は場所を出さずに日本語の文で止める
    def broken(model: str, **kwargs: Any) -> None:
        raise OSError(f"{model} is not a valid model identifier")

    sys.modules["transformers"].AutoFeatureExtractor.from_pretrained = broken
    local = tmp_path / "saved"
    with pytest.raises(ValueError, match="feature extractor を読めません"
                       ) as error:
        fit_extractor([], {"model": str(local), "seconds": 1})
    assert str(tmp_path) not in str(error.value)


def test_extractor_without_transformers(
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
    # 無いことにして, 確認と書き出しの準備
    monkeypatch.setattr(textunits, "has_pretrained", lambda: False)
    step = {"op": "pretrained_feature_extractor", "model": "org/wav2vec2",
            "seconds": 1}
    with pytest.raises(ValueError, match="sentencepiece>=0.2"):
        check_item_steps([{"op": "resample", "rate": 16000}, step], "audio")
    write_sounds(tmp_path / "sounds")
    with pytest.raises(ValueError, match="transformers"):
        prepare(load_data(tmp_path / "sounds"), sound_recipe(step))


def test_extractor_real(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    手元に保存した本物の feature extractor (wav2vec2 と Whisper) で書き
    出し, feature extractor をそのまま呼んだ結果と同じになることを確認する
    関数 (transformers が無ければ飛ばす. ネットワークを使わない)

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
    # Hugging Face に取りに行かない設定で, 既定の設定の feature extractor を
    # 作って保存 (読み込みは保存したディレクトリから)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(audioprep, "EXTRACTOR_CACHE", {})
    transformers.Wav2Vec2FeatureExtractor(
        return_attention_mask=True
    ).save_pretrained(tmp_path / "wav2vec2")
    transformers.WhisperFeatureExtractor().save_pretrained(
        tmp_path / "whisper"
    )
    write_sounds(tmp_path / "sounds", rate=8000, channels=2)
    data = load_data(tmp_path / "sounds")

    # wav2vec2: 書き出しと, feature extractor をそのまま呼んだ結果の比較
    model = str(tmp_path / "wav2vec2")
    step = {"op": "pretrained_feature_extractor", "model": model,
            "seconds": 0.5}
    export_dataset(data, sound_recipe(step), tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    state = dataset.recipe["item_steps"][-1]["state"]
    assert state["model"] == model and state["revision"] is None
    assert state["transformers"] == transformers.__version__
    assert state["sampling_rate"] == 16000 and state["attention_mask"]
    x, _ = dataset.arrays("train")
    assert x.shape[1:] == (2, 8000)
    frame = dataset.frames["train"]
    first = tmp_path / "sounds" / frame["path"].iloc[0]
    sound = mix_channels(
        resample(read_audio(first), {"rate": 16000}, {}),
        {"channels": 1}, {}
    )
    extractor = transformers.AutoFeatureExtractor.from_pretrained(model)
    expected = extractor(
        sound["samples"][:, 0], sampling_rate=16000, padding="max_length",
        max_length=8000, truncation=True, return_attention_mask=True,
        return_tensors="np"
    )
    assert np.allclose(x[0, 0], expected["input_values"][0])
    assert np.array_equal(x[0, 1], expected["attention_mask"][0])

    # Whisper: 30 秒に詰めた対数メルのまま, 入力は input_features
    step = {"op": "pretrained_feature_extractor",
            "model": str(tmp_path / "whisper")}
    export_dataset(data, sound_recipe(step), tmp_path / "mel")
    mel = load_dataset(tmp_path / "mel")
    x, _ = mel.arrays("train")
    first = tmp_path / "sounds" / mel.frames["train"]["path"].iloc[0]
    sound = mix_channels(
        resample(read_audio(first), {"rate": 16000}, {}),
        {"channels": 1}, {}
    )
    whisper = transformers.AutoFeatureExtractor.from_pretrained(
        str(tmp_path / "whisper")
    )
    expected = whisper(
        sound["samples"][:, 0], sampling_rate=16000, return_tensors="np"
    )
    assert np.allclose(x[0], expected["input_features"][0])
    result = model_inputs(tmp_path / "mel")
    assert result["inputs"] == [
        {"name": "input_features", "shape": [None, 80, 3000],
         "dtype": "float32", "feature_extractor": {
             "model": str(tmp_path / "whisper"), "revision": None}},
    ]


def test_extractor_real_without_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    注意のマスクを使わない本物の wav2vec2 の設定で, 音の部分だけで正規化
    してから 0 でパディングした値になる (パディングの 0 を正規化に
    含めない) ことを確認する関数 (transformers が無ければ飛ばす.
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
    # wav2vec2-base と同じ既定の設定 (マスクを使わず, 正規化する) で保存
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(audioprep, "EXTRACTOR_CACHE", {})
    transformers.Wav2Vec2FeatureExtractor(
        return_attention_mask=False, do_normalize=True
    ).save_pretrained(tmp_path / "base")

    # 0.25 秒から 0.45 秒の音を 1 秒にそろえて書き出す
    write_sounds(tmp_path / "sounds")
    step = {"op": "pretrained_feature_extractor",
            "model": str(tmp_path / "base"), "seconds": 1.0}
    export_dataset(
        load_data(tmp_path / "sounds"), sound_recipe(step), tmp_path / "ds"
    )
    dataset = load_dataset(tmp_path / "ds")
    assert dataset.recipe["item_steps"][-1]["state"]["attention_mask"] is (
        False
    )
    x, _ = dataset.arrays("train")
    assert x.shape[1:] == (16000,)

    # パディングせずに正規化してから 0 でパディングした値との比べ
    frame = dataset.frames["train"]
    for number in range(len(x)):
        path = tmp_path / "sounds" / frame["path"].iloc[number]
        sound = mix_channels(
            resample(read_audio(path), {"rate": 16000}, {}),
            {"channels": 1}, {}
        )["samples"][:, 0]
        normalized = (sound - sound.mean()) / np.sqrt(sound.var() + 1e-7)
        expected = np.zeros(16000, dtype=np.float32)
        expected[:len(sound)] = normalized
        assert np.allclose(x[number], expected, atol=1e-4)
        assert abs(float(x[number, :len(sound)].std()) - 1.0) < 1e-3


def test_extractor_preview_and_fit(tmp_path: Path, fake_hub: dict) -> None:
    """
    preview_items が抽出の後の配列を返すことと, 当てはめで読む音声が
    先頭の 1 件だけであることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    fake_hub: dict
        偽の読み込みの記録と feature extractor

    Returns
    ----------
    None
    """
    # 前と後: 前は音声の辞書, 後は (2, サンプル数) の配列
    write_sounds(tmp_path / "sounds")
    step = {"op": "pretrained_feature_extractor", "model": "org/wav2vec2",
            "seconds": 0.5}
    result = preview_items(
        load_data(tmp_path / "sounds"), sound_recipe(step), count=3
    )
    assert len(result["items"]) == 3
    for item in result["items"]:
        assert item["before"]["sample_rate"] == 8000
        assert item["after"].shape == (2, 8000)
        assert item["after"].dtype == np.float32
    assert result["steps"][-1]["state"]["input"] == "input_values"

    # 当てはめでの読み込みは 1 件だけ
    read: list = []

    def load(index: int) -> dict:
        read.append(index)
        sound = {"samples": np.zeros((1600, 1), np.float32),
                 "sample_rate": 16000}
        return sound

    steps = [{"op": "resample", "rate": 16000}, dict(step)]
    fit_item_steps(load, list(range(20)), steps)
    assert len(read) == 1 and steps[-1]["state"]["sampling_rate"] == 16000
