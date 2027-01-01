"""
件と種類の違う相手 (写真の件の音声など) をそろえる手順の下書きのテスト

下書きのままで書き出せることと, 切る件や無音を足す件の数を画面の文で伝えることを確
かめる
"""
import re
from pathlib import Path

import numpy as np
import pytest
from test_filepairs import (
    COUNT, draft, found_codes, write_picture, write_sound, written
)
from test_mixedkinds import LOADERS

from ml_eda import load_data, partnersteps
from ml_eda.audioprep import resample

pytest.importorskip("PIL.Image")

# そろえる手順を伝える気付き
CODES = ("paired_shapes", "paired_rates", "paired_large")

# よく使う手順
MONO = {"op": "mix_channels", "channels": 1}
COLORS = {"op": "rgb"}


def write_takes(
    root: Path, sounds: tuple = ((400, 8000, 1),),
    sides: tuple = ((8, 8, 3),)
) -> Path:
    """
    写真と音の組を, 決めた長さと大きさで書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    sounds: tuple = ((400, 8000, 1),)
        サンプルの数, 周波数, チャンネルの数 (件ごとに順に使う)
    sides: tuple = ((8, 8, 3),)
        画像の配列の形 (件ごとに順に使う)

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    for index in range(COUNT):
        count, rate, channels = sounds[index % len(sounds)]
        write_sound(root / f"audio/{index:03}.wav",
                    np.full((count, channels), 0.1), rate)
        write_picture(root / f"photo/{index:03}.png",
                      np.full(sides[index % len(sides)], index))

    return root


def told(data: object) -> str:
    """
    そろえる手順の気付きの文を, 続けて 1 つにする関数

    Parameters
    ----------
    data: object
        読み込んだデータ

    Returns
    ----------
    text: str
        文 (無ければ空)
    """
    found = found_codes(data)
    text = "".join(found[code]["message"] for code in CODES if code in found)

    return text


@pytest.mark.parametrize("sounds, steps, texts", (
    # そろっていれば, 何も足さない
    (((400, 8000, 1),), [], ()),
    # 長さの違い. 一番多い形にそろえ, 変わる件の数を伝える
    (((400, 8000, 1), (400, 8000, 1), (600, 8000, 1), (300, 8000, 1)),
     [MONO, {"op": "fix_length", "seconds": 0.05}],
     ("一番多い形", "長い 5 件は終わりを切り、短い 5 件は足りない所を無音に")),
    # 同じ長さの件が無ければ, 真ん中の長さにそろえることを伝える
    (tuple((400 + 8 * index, 8000, 1) for index in range(COUNT)),
     [MONO, {"op": "fix_length", "seconds": 0.06}],
     ("1 件ごとに違います", "真ん中の長さに合わせて",
      f"長い {COUNT - 1 - COUNT // 2} 件は終わりを切り、短い {COUNT // 2} 件は"
      "足りない所を無音に")),
    # 先頭の件だけが 2 チャンネルなら, 多い方の数にする
    (tuple((400 + 8 * index, 8000, 1 if index else 2)
           for index in range(COUNT)),
     [MONO, {"op": "fix_length", "seconds": 0.06}],
     ("真ん中の長さに合わせて", "切り", "無音に")),
    # たまたま同じ長さになった 2 件には合わせない
    (tuple((400 + 8 * max(index, 1), 8000, 1) for index in range(COUNT)),
     [MONO, {"op": "fix_length", "seconds": 0.06}],
     ("真ん中の長さに合わせて", "切り", "無音に")),
    # 周波数をそろえると同じ長さになる件が全体の 4 分の 1 あれば, その長さにする
    (tuple((800, 16000, 1) if 0 < index < COUNT // 4 else (
        400 + 8 * index, 8000, 1
    ) for index in range(COUNT)),
     [{"op": "resample", "rate": 8000}, MONO,
      {"op": "fix_length", "seconds": 0.05}],
     ("一番多い形", "終わりを切ります")),
    # 形が同じ 2 件は, 周波数をそろえると違う長さになる
    (((400, 16000, 1), *((400 + 8 * index, 8000, 1)
                         for index in range(COUNT - 1))),
     [{"op": "resample", "rate": 8000}, MONO,
      {"op": "fix_length", "seconds": 0.059}],
     ("真ん中の長さに合わせて", "切り", "無音に")),
    # 周波数の違い. 同じ秒の音は, そろえた後に切らない
    (((400, 8000, 1), (400, 8000, 1), (800, 16000, 1)),
     [{"op": "resample", "rate": 8000}, MONO,
      {"op": "fix_length", "seconds": 0.05}],
     ("「リサンプリング」で 8,000 Hz に",)),
    # サンプルの数が同じでも, 周波数が違えば秒が違う
    (((400, 8000, 1), (400, 8000, 1), (400, 16000, 1)),
     [{"op": "resample", "rate": 8000}, MONO,
      {"op": "fix_length", "seconds": 0.05}],
     ("短い 6 件は足りない所を無音にします",)),
    # チャンネルの数だけの違い
    (((400, 8000, 2), (400, 8000, 2), (400, 8000, 1)),
     [{"op": "mix_channels", "channels": 2},
      {"op": "fix_length", "seconds": 0.05}],
     ("「チャンネル数の統一」で 2 チャンネルに",)),
))
def test_sounds_are_matched(
    tmp_path: Path, sounds: tuple, steps: list, texts: tuple
) -> None:
    """
    写真と組にした音の長さがそろわなくても, 下書きのまま書き出せるか. 切る件と無音を
    足す件の数を伝えるか
    """
    data = load_data(write_takes(tmp_path / "data", sounds),
                     loader="image_folder", folders="pair")
    [material] = draft(data)["materials"]
    assert material["item_steps"] == steps
    text = told(data)
    assert all(part in text for part in texts) and bool(text) == bool(steps)
    counts = [name for name in ("切り", "無音") if name in text]
    assert counts == [name for name in ("切り", "無音")
                      if any(name in part for part in texts)]
    arrays = written(data, tmp_path / "out")
    channels, count = (steps[-2]["channels"], round(
        steps[-1]["seconds"] * 8000
    )) if steps else (1, 400)
    assert arrays["audio"].shape[1:] == (channels, count)
    assert arrays["x"].shape[1:] == (3, 8, 8)


def test_long_sounds_use_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    そろっていても長い音は, 始めの所だけにする下書きと, その理由を出すか
    """
    monkeypatch.setattr(partnersteps, "WHOLE_SAMPLES", 2000)
    monkeypatch.setattr(partnersteps, "PART_SAMPLES", 2000)
    data = load_data(write_takes(tmp_path / "data", ((2400, 8000, 1),)),
                     loader="image_folder", folders="pair")
    [material] = draft(data)["materials"]
    assert material["item_steps"] == [{"op": "fix_length", "seconds": 0.25}]
    found = found_codes(data)["paired_large"]
    assert found["severity"] == "info"
    assert f"長い {COUNT} 件は終わりを切ります" in found["message"]
    assert "始めの所だけを使います" in found["message"]
    assert written(data, tmp_path / "out")["audio"].shape[1:] == (1, 2000)

    # 長さが上限までなら, 手順も気付きも足さない
    monkeypatch.setattr(partnersteps, "WHOLE_SAMPLES", 2400)
    data = load_data(tmp_path / "data", loader="image_folder", folders="pair")
    assert draft(data)["materials"][0]["item_steps"] == []
    assert told(data) == ""


@pytest.mark.parametrize(("lengths", "length", "middle"), [
    ([3], 3, False), ([3, 3], 3, False), ([3, 9], 9, True),
    ([3, 9, 5], 5, True), ([3, 3, 9], 3, False), ([3, 9, 5, 7], 7, True),
    ([3, 3, *range(10, 16)], 3, False), ([3, 3, *range(10, 17)], 12, True),
    ([3, 3, 3, *range(10, 19)], 3, False),
    ([3, 3, 3, *range(10, 20)], 13, True)
])
def test_common_length_or_middle(
    lengths: list[int], length: int, middle: bool
) -> None:
    """
    一番多い長さが全体の 4 分の 1 以上ならその長さ, 満たないか 1 件だけなら真ん中の長
    さにすることを確認する関数

    Parameters
    ----------
    lengths: list[int]
        件ごとの長さ
    length: int
        そろえる長さ
    middle: bool
        真ん中の長さにしたか

    Returns
    ----------
    None
    """
    ones = [1] * len(lengths)
    assert partnersteps.sound_form(ones, lengths) == ((1, length), middle)

    # チャンネルは, 真ん中の長さにするときと, 同じ形の件が無いときは, 一番多い数
    channels = [2, *[1] * (len(lengths) - 1)]
    [found, _], told = partnersteps.sound_form(channels, lengths)
    assert told == middle and found == (2 if len(lengths) < 3 else 1)


@pytest.mark.parametrize("sides, steps, texts", (
    (((8, 8, 3),), [], ()),
    # 縦横の比が同じ大きさ違いは, ゆがまない
    (((8, 8, 3), (8, 8, 3), (16, 16, 3), (12, 8, 3)),
     [COLORS, {"op": "resize", "width": 8, "height": 8}],
     ("一番多い形", "大きさの違う 10 件を伸び縮みさせます",
      "縦横の比が違う 5 件は、形がゆがみます")),
    # 白黒の画像は白黒のまま
    (((8, 8), (8, 8), (16, 16)),
     [{"op": "grayscale"}, {"op": "resize", "width": 8, "height": 8}],
     ("白黒に",)),
    # 色の数だけの違い. 読み込みが付けた手順を 2 度書かない
    (((8, 8, 3), (8, 8, 3), (8, 8)),
     [COLORS, {"op": "resize", "width": 8, "height": 8}], ("3 つの色に",)),
    # 大きい画像は, そろっていても縮める
    (((300, 400, 3),), [{"op": "resize", "width": 256, "height": 192}],
     ("400 x 300 と大きいので、縮めてあります",)),
    (((300, 400, 3), (300, 400, 3), (200, 400, 3)),
     [COLORS, {"op": "resize", "width": 256, "height": 192}],
     ("縦横の比が違う 6 件は", "縮めてあります")),
    # 細長い画像は, そろっていれば縮めない
    (((40, 300, 3),), [], ()),
))
def test_pictures_are_matched(
    tmp_path: Path, sides: tuple, steps: list, texts: tuple
) -> None:
    """
    音と組にした画像の大きさがそろわなくても, 下書きのまま書き出せるか. 大きさの変わ
    る件の数を伝えるか
    """
    data = load_data(write_takes(tmp_path / "data", sides=sides),
                     loader="audio_folder", folders="pair")
    [material] = draft(data)["materials"]
    assert material["item_steps"] == steps
    text = told(data)
    assert all(part in text for part in texts) and bool(text) == bool(steps)
    assert ("ゆがみ" in text) == any("ゆがみ" in part or "縦横" in part
                                     for part in texts)
    shape = written(data, tmp_path / "out")["photo"].shape[1:]
    size = steps[-1] if steps else {
        "height": sides[0][0], "width": sides[0][1]
    }
    assert shape == (3 if len(sides[0]) == 3 else 1, size["height"],
                     size["width"])


def test_other_partners_stay(tmp_path: Path) -> None:
    """
    件と同じ種類の相手は, 件の側の手順でそろえるので, 下書きに手順を足さないか. 気付
    きの文は, 手順を足すことを求めるままか
    """
    for index in range(COUNT):
        side = 12 if index == 3 else 8
        for name in ("blur", "sharp"):
            write_picture(tmp_path / f"{name}/{index:03}.png",
                          np.full((side, 8, 3), index))
    data = load_data(tmp_path, loader="image_folder", folders="pair")
    [material] = draft(data)["materials"]
    assert (material["align"], material["item_steps"]) == (True, [])
    assert "fit" not in data.source["paired_files"][0]
    message = found_codes(data)["paired_shapes"]["message"]
    assert "「画像のリサイズ」を足すと" in message


@pytest.mark.parametrize("source, rate", (
    (44100, 48000), (48000, 44100), (11025, 8000), (16000, 8000),
    (8000, 22050),
))
def test_counts_follow_the_real_resampling(source: int, rate: int) -> None:
    """
    周波数をそろえた後の長さの見積もりが, 手順が実際に作る長さと同じか. 1 サンプルず
    れると, 切らない件を切ると伝えてしまう
    """
    for count in (441, 1000, 1001, 4801):
        made = resample({
            "samples": np.zeros((count, 1), dtype=np.float32),
            "sample_rate": source
        }, {"rate": rate}, {})["samples"]
        fit = partnersteps.sound_fit(
            {"rate": rate, "rates": 1, "odd": 1, "shape": [1, len(made)]},
            [{"shape": (1, count), "rate": source}]
        )
        assert (fit["cut"], fit["filled"]) == (0, 0)


@pytest.mark.parametrize("kind", LOADERS)
def test_advice_can_be_replaced(tmp_path: Path, kind: str) -> None:
    """
    手順の文は「入力データ … の 1 件ごとの前処理に」で始まるか (ML-Quest が, そこから後ろを
    自分の下書きの文に替える)
    """
    data = load_data(write_takes(
        tmp_path / "data", ((400, 8000, 1), (400, 8000, 1), (600, 8000, 1)),
        ((8, 8, 3), (8, 8, 3), (12, 8, 3))
    ), loader=LOADERS[kind], folders="pair")
    message = found_codes(data)["paired_shapes"]["message"]
    left = re.sub(r"入力データ \S+ の 1 件ごとの前処理に.*$", "", message)
    assert left.endswith("。") and "手順" not in left
