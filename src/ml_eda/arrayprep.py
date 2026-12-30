"""
数値の配列の 1 件の並びをそろえる関数と, 1 件ごとの前処理 standardize_array.
1 件の配列は, 元のファイルの軸の並びによらず (チャンネル, 空間...) に
そろえて扱う. 元の並びは channel_axis に残す (None はチャンネルの軸が無い, 0 は
1 件の配列の先頭, -1 は最後の軸がチャンネル). 値は標準化の引き算が終わるまで
元の桁のまま (to_float) 持ち, 書き出しで float32 にする. 複素数の配列は,
どの段階でも複素数のまま持ち, 書き出しで complex64 にする
"""
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

import numpy as np

# 数値として読む numpy の型の種類 (真偽値, 整数, 符号なしの整数, 小数,
# 複素数)
NUMBER_KINDS = "biufc"

# 複素数の配列の説明 (dataset.yaml の arrays の input と target) に書く dtype.
# 実数の配列の説明には dtype を書かない
COMPLEX_DTYPE = "complex64"

# float32 で表せる絶対値の上限
FLOAT32_LIMIT = float(np.finfo(np.float32).max)


def dtype_reason(dtype: np.dtype) -> Optional[str]:
    """
    数値の配列として読めない型なら, 理由と直し方の文を返す関数

    Parameters
    ----------
    dtype: np.dtype
        配列の型

    Returns
    ----------
    reason: Optional[str]
        「は」に続く理由と直し方 (読める型なら None)
    """
    # Python のオブジェクトの配列は pickle を使うので読まない. 形の違う
    # 件を並べて保存したときもこの型になる
    if dtype.hasobject:
        reason = (
            " Python のオブジェクトの配列なので読みません。件ごとに大きさが"
            "違う場合は同じ大きさにそろえ、数値の型に直して保存し直して"
            "ください。"
        )
        return reason
    if dtype.kind not in NUMBER_KINDS:
        reason = (
            f"数値の配列ではないので読めません (型 {dtype})。数値の型に"
            "直して保存し直してください。"
        )
        return reason

    return None


def is_complex(side: dict) -> bool:
    """
    入力か正解の説明が, 複素数の配列のものかを返す関数

    Parameters
    ----------
    side: dict
        dataset.yaml の arrays の input か target

    Returns
    ----------
    marked: bool
        dtype が complex64 なら True (dtype が無ければ実数)
    """
    marked = side.get("dtype") == COMPLEX_DTYPE

    return marked


def to_single(array: np.ndarray) -> np.ndarray:
    """
    数値の配列を, 学習に渡す単精度の型にする関数

    Parameters
    ----------
    array: np.ndarray
        数値の配列

    Returns
    ----------
    converted: np.ndarray
        float32 の配列 (複素数は complex64. float32 で表せない大きさの値は
        無限大)
    """
    # 大きすぎる値は無限大になり, 無限大の確認で止まるので警告を出さない
    values = np.asarray(array)
    single = np.complex64 if np.iscomplexobj(values) else np.float32
    with np.errstate(over="ignore"):
        converted = np.asarray(values, dtype=single)

    return converted


def magnitude(array: np.ndarray) -> np.ndarray:
    """
    複素数の配列の大きさ (絶対値) を, float64 で求める関数

    Parameters
    ----------
    array: np.ndarray
        複素数の配列

    Returns
    ----------
    size: np.ndarray
        同じ形の float64 の配列 (実部か虚部が NaN なら NaN, 無限大なら
        無限大)
    """
    # 単精度のまま求めると, 上限に近い値の大きさが無限大になるため
    size = np.hypot(array.real, array.imag, dtype=np.float64)

    return size


def polar_channels(
    item: np.ndarray, channels: Sequence[str]
) -> tuple[np.ndarray, list[str]]:
    """
    複素数の 1 件を, 大きさと位相の実数のチャンネルに分ける関数 (実数しか
    描けない画面で見るため)

    Parameters
    ----------
    item: np.ndarray
        (チャンネル, 空間...) の配列
    channels: Sequence[str]
        チャンネルの名前

    Returns
    ----------
    found: tuple[np.ndarray, list[str]]
        (チャンネルの 2 倍の数, 空間...) の float64 の配列と, その名前.
        元のチャンネルごとに, 大きさ, 位相 (-π から π のラジアン. 大きさが
        0 の位置は 0) の順に並べる. 実数の配列は, 配列も名前も元のまま
    """
    names = [str(name) for name in channels]
    if not np.iscomplexobj(item):
        return item, names

    # チャンネルごとに 2 つずつ並べる
    parts = np.stack([magnitude(item), np.angle(item)], axis=1)
    found = (
        parts.reshape(-1, *item.shape[1:]),
        [f"{name} の{part}" for name in names for part in ("大きさ", "位相")]
    )

    return found


def to_float(array: np.ndarray) -> np.ndarray:
    """
    数値の配列を, 元の桁を落とさない小数の型にする関数

    Parameters
    ----------
    array: np.ndarray
        数値の配列

    Returns
    ----------
    converted: np.ndarray
        float32 で全ての値を表せる型 (float16, float32, 16 ビットまでの整数,
        真偽値) なら float32, 他は float64 の配列. 複素数は, complex64 で
        表せる型なら complex64, 他は complex128
    """
    # 101325 Pa の周りの 0.01 Pa の揺れは, 平均を引く前に float32 にすると
    # 消えるため. float64 を超える型の大きな値は無限大
    values = np.asarray(array)
    single, double = (
        (np.complex64, np.complex128) if np.iscomplexobj(values)
        else (np.float32, np.float64)
    )
    kept = single if np.can_cast(values.dtype, single) else double
    with np.errstate(over="ignore"):
        converted = np.asarray(values, dtype=kept)

    return converted


def read_array(path: Path, index: Optional[int] = None) -> np.ndarray:
    """
    .npy のファイルから数値の配列を読む関数

    Parameters
    ----------
    path: Path
        .npy のファイルか, .npz の中の配列の場所 (run_000.npz/heat)
    index: Optional[int] = None
        先頭の軸の何番目だけを読むか (None なら全て)

    Returns
    ----------
    array: np.ndarray
        元の軸の並びの配列 (型は to_float と同じ. 1 つの数だけのファイルは
        長さ 1 の配列)

    Raises
    ----------
    ValueError
        .npy でない場合と, 数値の配列でない場合
    """
    # 1 つの時刻だけを読むなら, 残りの時刻をメモリに置かない
    held = open_array(path, None if index is None else "r")
    array = np.atleast_1d(to_float(
        held if index is None else np.array(held[index])
    ))

    return array


def open_array(path: Path, mode: Optional[str] = "r") -> np.ndarray:
    """
    .npy のファイルを, 型を確かめてから開く関数

    Parameters
    ----------
    path: Path
        .npy のファイルか, .npz の中の配列の場所 (run_000.npz/heat)
    mode: Optional[str] = "r"
        numpy の load の mmap_mode (None なら全てを読む)

    Returns
    ----------
    held: np.ndarray
        元の軸の並びと型の配列

    Raises
    ----------
    ValueError
        .npy でない場合と, 数値の配列でない場合
    """
    # .npz の部品は, この部品を使う側なので使うときに読む
    from ml_eda.npzfiles import array_header, load_array

    # pickle は読まない. 型は中身より先に頭で確かめる
    _, dtype = array_header(path)
    reason = dtype_reason(dtype)
    if reason is not None:
        raise ValueError(f"{path.name} は{reason}")
    held = load_array(path, mode)

    return held


def read_header(file: Any) -> tuple[tuple, np.dtype]:
    """
    .npy の頭から, 中身を読まずに形と型を読む関数

    Parameters
    ----------
    file: Any
        バイナリで開いた .npy のファイル

    Returns
    ----------
    header: tuple[tuple, np.dtype]
        配列の形と型

    Raises
    ----------
    ValueError
        .npy でない場合と, 頭の形式を知らない場合
    """
    # 1.0 と 2.0 の他 (3.0) は, 列の名前に日本語などを使う表の形だけ
    version = np.lib.format.read_magic(file)
    if version == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(file)
    elif version == (2, 0):
        shape, _, dtype = np.lib.format.read_array_header_2_0(file)
    else:
        raise ValueError(f".npy のバージョン {version} は読めません。")
    header = (tuple(int(size) for size in shape), dtype)

    return header


def fit_length(array: np.ndarray, fitted: Optional[dict]) -> np.ndarray:
    """
    件ごとに長さの違う軸を, 決めた長さにそろえる関数

    Parameters
    ----------
    array: np.ndarray
        元の軸の並びの 1 件
    fitted: Optional[dict]
        そろえ方の記録 (lengths の部品が決める). axis (元の並びの軸の番号),
        length (そろえる長さ), fill (足りない所の埋め方. mean か zero か edge),
        cut (長い件の残す所. start か center). None ならそろえない

    Returns
    ----------
    fixed: np.ndarray
        軸の長さを length にした配列 (足りない所は, いつも後ろを埋める. 元の長さだ
        けから, 埋めた所が分かるように). 軸が無いか, 長さが 0 の配列は元のまま
    """
    if fitted is None or array.ndim <= fitted["axis"]:
        return array
    axis, length = fitted["axis"], fitted["length"]
    count = array.shape[axis]
    if count in (0, length):
        return array
    first = (count - length) // 2 if fitted["cut"] == "center" else 0
    if count > length:
        places = [slice(None)] * array.ndim
        places[axis] = slice(first, first + length)
        fixed = array[tuple(places)]
    elif fitted["fill"] == "mean":
        array = to_float(array)
        fixed = np.concatenate([
            array, np.repeat(item_mean(array, axis), length - count, axis)
        ], axis)
    else:
        blank = [(0, length - count if place == axis else 0)
                 for place in range(array.ndim)]
        fixed = np.pad(array, blank, mode=(
            "edge" if fitted["fill"] == "edge" else "constant"
        ))

    return fixed


def item_mean(array: np.ndarray, axis: int) -> np.ndarray:
    """
    1 件の配列の平均を, ほかの軸の位置ごと (チャンネルごとなど) に返す関数

    Parameters
    ----------
    array: np.ndarray
        1 件の配列 (小数か複素数)
    axis: int
        平均する軸

    Returns
    ----------
    mean: np.ndarray
        axis の長さが 1 の, array と同じ型の平均. NaN と無限大は数えず, 数える値が
        無い位置は 0
    """
    good = np.isfinite(array)
    total = np.where(good, array, 0).sum(
        axis, keepdims=True,
        dtype=np.complex128 if np.iscomplexobj(array) else np.float64
    )
    mean = total / np.maximum(good.sum(axis, keepdims=True), 1)

    return mean.astype(array.dtype)


def is_uneven(shape: tuple, original: tuple, fitted: Optional[dict]) -> bool:
    """
    そろえる軸の長さだけが, 学習に使った形と違うかを返す関数

    Parameters
    ----------
    shape: tuple
        新しい 1 件の, 元の軸の並びの形
    original: tuple
        学習に使った 1 件の, 元の軸の並びの形
    fitted: Optional[dict]
        そろえ方の記録 (None ならそろえていない)

    Returns
    ----------
    uneven: bool
        fit_length で同じ形にできるなら True
    """
    if fitted is None or len(shape) != len(original):
        return False
    axis = fitted["axis"]
    rest = (*shape[:axis], *shape[axis + 1:])
    uneven = shape != original and shape[axis] > 0 and (
        rest == (*original[:axis], *original[axis + 1:])
    )

    return uneven


def channels_first(
    array: np.ndarray, channel_axis: Optional[int]
) -> np.ndarray:
    """
    1 件の配列を, 元の軸の並びから (チャンネル, 空間...) にする関数

    Parameters
    ----------
    array: np.ndarray
        元の軸の並びの 1 件
    channel_axis: Optional[int]
        チャンネルの軸 (None は無い, 0 は先頭, -1 は最後)

    Returns
    ----------
    item: np.ndarray
        (チャンネル, 空間...) の配列 (チャンネルの軸が無ければチャンネルは
        1 つ. 型は to_float と同じ)
    """
    # 軸の無い配列には長さ 1 の軸を足す
    moved = (
        array[None] if channel_axis is None
        else np.moveaxis(array, channel_axis, 0)
    )
    item = np.ascontiguousarray(to_float(moved))

    return item


def original_axes(
    array: np.ndarray, channel_axis: Optional[int]
) -> np.ndarray:
    """
    (チャンネル, 空間...) の 1 件を, 元の軸の並びに戻す関数 (推論の出力を,
    正解のファイルと同じ並びで保存するため)

    Parameters
    ----------
    array: np.ndarray
        (チャンネル, 空間...) の配列
    channel_axis: Optional[int]
        元の並びのチャンネルの軸 (dataset.yaml の arrays の
        channel_axis)

    Returns
    ----------
    restored: np.ndarray
        元の軸の並びの配列 (channels_first の逆)

    Raises
    ----------
    ValueError
        チャンネルの軸の無い並びに, 2 つ以上のチャンネルを戻す場合
    """
    # 軸の無い並びに戻せるのは 1 チャンネルだけ
    if channel_axis is None and array.shape[0] != 1:
        raise ValueError(
            f"チャンネルが {array.shape[0]} つある配列は、チャンネルの軸の"
            "無い並びに戻せません。"
        )
    restored = np.ascontiguousarray(
        array[0] if channel_axis is None
        else np.moveaxis(array, 0, channel_axis)
    )

    return restored


def array_item(
    item: Union[str, Path, np.ndarray], side: dict
) -> np.ndarray:
    """
    新しい 1 件の配列を, 学習のときと同じ (チャンネル, 空間...) の並びに
    そろえる関数

    Parameters
    ----------
    item: Union[str, Path, np.ndarray]
        元の軸の並びの .npy の場所か配列. 既に (チャンネル, 空間...) に
        そろえた配列 (Data.load_item の結果など) と, 元の並びに長さ 1 の
        チャンネルを足した配列も渡せる
    side: dict
        dataset.yaml の arrays の input か target (shape, channel_axis,
        dtype, coarsened, fitted を使う)

    Returns
    ----------
    array: np.ndarray
        side の shape の配列 (型は to_float と同じ). 格子を粗くして学習した
        ときは, 粗くする前の形

    Raises
    ----------
    ValueError
        数値の配列でない場合, 学習のときと実数か複素数かが違う場合, 形が
        違う場合, NaN か無限大がある場合, float32 で表せない大きさの値が
        ある場合
    """
    # 格子を粗くして学習したときも, 新しい 1 件は元の細かい格子で受け取る
    side = original_side(side)

    # 場所はファイルから読み, 配列は型を確かめる
    stored = False
    if isinstance(item, (str, Path)):
        stored = True
        raw = read_array(Path(item).expanduser())
    else:
        raw = np.asarray(item)
        reason = dtype_reason(raw.dtype)
        if reason is not None:
            raise ValueError(f"渡した配列は{reason}")

    # 複素数を実数にすると位相が消え, 実数を複素数にすると位相が全て 0 に
    # なる. どちらも値は計算できてしまうので, 直さずに止める
    if np.iscomplexobj(raw) != is_complex(side):
        given, trained = (
            ("複素数", "実数") if np.iscomplexobj(raw) else ("実数", "複素数")
        )
        raise ValueError(
            f"渡した配列は{given}ですが、学習に使った配列は{trained}です。"
            f"{trained}の配列を渡してください。"
        )

    # 元の並びか, そろえ終えた並びのどちらかだけ. 2 つの形が同じ (軸の
    # 長さが全て同じ) なら, ファイルは元の並び, 配列はそろえ終えた並び
    ready, original = tuple(side["shape"]), raw_shape(side)

    # 長さをそろえて学習したときは, 新しい 1 件も同じ長さにそろえる
    if is_uneven(raw.shape, original, side.get("fitted")):
        raw, stored = fit_length(raw, side["fitted"]), True

    # 入力だけのファイルは, 正解の形からチャンネルの軸を決められず, 軸の無い
    # 並びとして読むことがある. 足した長さ 1 の軸を除けば元の並び
    if raw.shape == (1, *original) and raw.shape != ready:
        raw, stored = raw[0], True
    if raw.shape not in (ready, original):
        raise ValueError(
            f"配列の形 {raw.shape} が、学習に使った形 {original} と"
            "違います。同じ形にそろえてください。"
        )
    aligned = raw.shape == ready and not (stored and ready == original)
    array = (
        to_float(raw) if aligned
        else channels_first(raw, side["channel_axis"])
    )
    if not np.isfinite(array).all():
        raise ValueError(
            "配列に値の無い位置 (NaN) か無限大があります。値を埋めてから"
            "渡してください。"
        )
    size = magnitude(array) if is_complex(side) else np.abs(array)
    if size.max() > FLOAT32_LIMIT:
        raise ValueError(
            "配列に、大きすぎて学習に使う float32 で表せない値があります。"
            "学習に使った配列と同じ単位の値を渡してください。"
        )

    return array


def original_side(side: dict) -> dict:
    """
    入力か正解の説明を, 格子を粗くする前の形にする関数

    Parameters
    ----------
    side: dict
        dataset.yaml の arrays の input か target

    Returns
    ----------
    original: dict
        shape を元のファイルの格子の形にした説明 (格子を粗くしていなければ
        元のまま)
    """
    coarsened = side.get("coarsened")
    original = side if coarsened is None else {
        **side, "shape": coarsened["shape"]
    }

    return original


def raw_shape(side: dict) -> tuple:
    """
    (チャンネル, 空間...) の形から, 元の軸の並びの形を返す関数 (画面の文に
    元のファイルの形で書くため)

    Parameters
    ----------
    side: dict
        shape と channel_axis を持つ辞書

    Returns
    ----------
    shape: tuple
        元の軸の並びの形
    """
    # チャンネルの長さを元の位置に戻す
    channels, *space = [int(size) for size in side["shape"]]
    axis = side["channel_axis"]
    if axis is None:
        shape = tuple(space)
    elif axis == 0:
        shape = (channels, *space)
    else:
        shape = (*space, channels)

    return shape


def channel_stats(items: Iterable[np.ndarray]) -> dict:
    """
    (チャンネル, 空間...) の配列の並びから, チャンネルごとの平均, 標準偏差,
    最小, 最大を求める関数

    Parameters
    ----------
    items: Iterable[np.ndarray]
        (チャンネル, 空間...) の配列の並び

    Returns
    ----------
    stats: dict
        mean, std, min, max (どれもチャンネルごとの float64 の配列)

    Raises
    ----------
    ValueError
        件が無い場合と, チャンネルの数がそろわない場合
    """
    # チャンネルごとの和と二乗和を 1 件ずつ足す (全てを並べない).
    # 最初の値を引いてから足すのは, 101325 Pa の周りの小さな揺れのように
    # 平均に比べて標準偏差が小さい量で, 二乗和の桁が落ちるのを防ぐため
    shift = None
    count = 0
    for item in items:
        flat = np.asarray(item, dtype=np.float64)
        flat = flat.reshape(flat.shape[0], -1)
        if shift is None:
            shift = flat[:, :1].copy()
            total = np.zeros(len(flat))
            squares = np.zeros(len(flat))
            low = np.full(len(flat), np.inf)
            high = np.full(len(flat), -np.inf)
        if len(flat) != len(shift):
            raise ValueError(
                f"チャンネルの数がそろいません ({len(shift)} と "
                f"{len(flat)})。"
            )
        low = np.minimum(low, flat.min(axis=1))
        high = np.maximum(high, flat.max(axis=1))
        moved = flat - shift
        total += moved.sum(axis=1)
        squares += (moved ** 2).sum(axis=1)
        count += flat.shape[1]
    if shift is None:
        raise ValueError("平均と標準偏差を求める件がありません。")
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 0))
    stats = {"mean": mean + shift[:, 0], "std": std, "min": low,
             "max": high}

    return stats


def polar_stats(items: Iterable[np.ndarray]) -> dict:
    """
    (チャンネル, 空間...) の複素数の配列の並びから, チャンネルごとの大きさと
    位相の統計を求める関数

    Parameters
    ----------
    items: Iterable[np.ndarray]
        (チャンネル, 空間...) の複素数の配列の並び

    Returns
    ----------
    stats: dict
        mean, std, min, max (大きさの平均, 標準偏差, 最小, 最大),
        phase_mean (大きさで重みを付けた平均の位相. -π から π の
        ラジアン), phase_alignment (位相のそろい方. 全ての位置で同じ
        位相なら 1, 打ち消し合うほどばらばらなら 0). どれもチャンネル
        ごとの float64 の配列で, 位相の 2 つは, 値が全て 0 のチャンネルでは
        NaN

    Raises
    ----------
    ValueError
        件が無い場合と, チャンネルの数がそろわない場合
    """
    # 大きさ, 実部, 虚部を並べて 1 度で数える. 位相は 2π で 1 周するので,
    # 角度の平均でなく, 複素数の平均の向きと長さで見る. 大きさで重みを
    # 付けるのは, 大きさがほぼ 0 の位置の位相が雑音で決まるため
    found = channel_stats(
        np.concatenate([magnitude(item), item.real, item.imag])
        for item in items
    )
    parts = {key: np.split(values, 3) for key, values in found.items()}
    stats = {key: values[0] for key, values in parts.items()}
    _, real, imaginary = parts["mean"]
    with np.errstate(invalid="ignore"):
        alignment = np.minimum(np.hypot(real, imaginary) / stats["mean"], 1)
    stats["phase_mean"] = np.where(
        np.isnan(alignment), np.nan, np.arctan2(imaginary, real)
    )
    stats["phase_alignment"] = alignment

    return stats


def fit_standardize_array(items: list, params: dict) -> dict:
    """
    標準化の平均と標準偏差を, 学習用の配列からチャンネルごとに求める関数

    Parameters
    ----------
    items: list
        学習用の (チャンネル, 空間...) の配列
    params: dict
        使わない

    Returns
    ----------
    state: dict
        チャンネルごとの center (引く値. 平均) と scale (割る値. 標準偏差.
        全て同じ値のチャンネルは 1). 複素数の配列では, center は 0, scale は
        大きさの二乗平均平方根 (全て 0 のチャンネルは 1)
    """
    # 複素数から平均を引くと, 位相も, 大きさの比も変わる. 実数で割るだけに
    # して, 位相を変えずに大きさだけをそろえる
    if any(np.iscomplexobj(item) for item in items):
        sizes = channel_stats(magnitude(item) for item in items)
        power = np.hypot(sizes["mean"], sizes["std"])
        state = {
            "center": [0.0] * len(power),
            "scale": np.where(power > 0, power, 1.0).tolist(),
        }
        return state

    # 画像の正規化と違い, 値を丸めない (0.000001 のような小さな単位の量を
    # 小数点以下 6 桁に丸めると, 標準偏差が 0 になるため)
    stats = channel_stats(items)
    state = {
        "center": stats["mean"].tolist(),
        "scale": np.where(stats["std"] > 0, stats["std"], 1.0).tolist(),
    }

    return state


def standardize_array(
    item: np.ndarray, params: dict, state: dict
) -> np.ndarray:
    """
    1 件の配列を, 学習用の配列から求めたチャンネルごとの値で標準化する関数

    Parameters
    ----------
    item: np.ndarray
        (チャンネル, 空間...) の配列
    params: dict
        使わない
    state: dict
        チャンネルごとの center と scale

    Returns
    ----------
    standardized: np.ndarray
        同じ形の float32 の配列 (複素数は complex64)

    Raises
    ----------
    ValueError
        チャンネルの数が当てはめたときと違う場合
    """
    # 引き算は float64 で行う (平均に近い値どうしの差の桁を残すため)
    array = np.asarray(
        item,
        dtype=np.complex128 if np.iscomplexobj(item) else np.float64
    )
    if array.shape[0] != len(state["center"]):
        raise ValueError(
            f"チャンネルの数 {array.shape[0]} が、標準化の値を求めたとき "
            f"({len(state['center'])}) と違います。"
        )
    sizes = (-1, *([1] * (array.ndim - 1)))
    center = np.array(state["center"], dtype=np.float64).reshape(sizes)
    scale = np.array(state["scale"], dtype=np.float64).reshape(sizes)
    standardized = to_single((array - center) / scale)

    return standardized
