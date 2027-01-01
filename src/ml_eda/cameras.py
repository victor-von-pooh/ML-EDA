"""
写真の 1 枚ごとに組にする, カメラの位置と向き

読む形は次の 4 つ. 先に見つかったものを使う

- transforms.json (Nerfstudio)
- transforms_train.json など (NeRF の合成データ)
- COLMAP の結果 (images と cameras の .bin か .txt)
- poses_bounds.npy (LLFF)

向きの決まりは形ごとに違うので, Nerfstudio と同じ 1 つにそろえる. カメラ座標系から
世界座標系への 3 x 4 の変換行列 (camera-to-world) で, カメラの右が +X, 上が +Y,
見ている向きが -Z. 世界座標は元のまま. 内部パラメータ (焦点距離と主点) は, 写真の
大きさを変えても使えるように, 幅と高さに対する比で持つ. 場面のフォルダが並んでい
れば, 場面ごとに読み, 場面の名前も写真ごとに残す
"""
import json
import math
import re
import struct
import unicodedata
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, NamedTuple, Optional

import numpy as np
import pandas as pd

from ml_eda.capture import (
    TRANSFORMS, depth_scale, forward_sign, is_tracked
)
from ml_eda.imageprep import keeps_frame
from ml_eda.loaders import check_inside, error_reason
from ml_eda.media import (
    EXAMPLES, IMAGE_EXTENSIONS, IMAGE_LEVELS, entry_is_file, scan_levels
)
from ml_eda.names import SPLIT_METHOD_NAMES, quoted_step
from ml_eda.recipe import GIVEN_SPLITS

# 学習のコードで使う名前 (表の列の名前も同じ). カメラの位置と向き, 内部
# パラメータ (焦点距離と主点), 時刻, 深度の範囲 (near と far)
POSE = "camera_pose"
LENS = "camera_intrinsics"
TIME = "camera_time"
BOUNDS = "camera_bounds"

# 名前ごとの 1 件の形
SHAPES = {POSE: [3, 4], LENS: [4], TIME: [1], BOUNDS: [2]}

# カメラの位置を並べたファイルの名前
SPLIT_TRANSFORMS = re.compile(r"transforms_([^/]+)\.json", re.IGNORECASE)
LLFF_FILE = "poses_bounds.npy"

# 元のファイルに書いてある分け方を入れる表の列
SPLIT = "camera_split"

# 場面のフォルダが並ぶときに, 写真ごとの場面の名前を入れる表の列
SCENE = "scene"

# 使わなかったファイルを気付きの文に並べる数の上限
SHOWN_REST = 6

# transforms.json の, 分け方ごとの写真の場所の並び
SPLIT_LISTS = {"test_filenames": "test", "val_filenames": "valid",
               "train_filenames": "train"}

# 絶対パスか, .. で始まる場所 (Windows の C:/ の形も)
OUTER_PLACE = re.compile(r"/|\.\./|[A-Za-z]:/")

# LLFF の 1 行の数 (3 x 5 の行列と, 深度の範囲の near と far)
LLFF_WIDTH = 17

# COLMAP の結果のファイルの名前と, images と cameras の形の選び方 (先のものから)
COLMAP_FILE = re.compile(r"(images|cameras)\.(bin|txt)")
COLMAP_PAIRS = ((".bin", ".bin"), (".txt", ".txt"), (".bin", ".txt"),
                (".txt", ".bin"))

# COLMAP の結果を探すディレクトリの数の上限
MAX_MODELS = 20

# images.bin の写真 1 枚の, 最も短い長さ (番号, 位置と向き, カメラの番号, 空の
# 名前, 点の数)
IMAGE_BYTES = 73

# COLMAP のカメラモデルの番号と名前, 値の並び (f は焦点距離が 1 つ. ゆがみの
# 値は名前だけを伝える)
COLMAP_MODELS = {
    0: ("SIMPLE_PINHOLE", "f cx cy"),
    1: ("PINHOLE", "fx fy cx cy"),
    2: ("SIMPLE_RADIAL", "f cx cy k1"),
    3: ("RADIAL", "f cx cy k1 k2"),
    4: ("OPENCV", "fx fy cx cy k1 k2 p1 p2"),
    5: ("OPENCV_FISHEYE", "fx fy cx cy k1 k2 k3 k4"),
    6: ("FULL_OPENCV", "fx fy cx cy k1 k2 p1 p2 k3 k4 k5 k6"),
    7: ("FOV", "fx fy cx cy omega"),
    8: ("SIMPLE_RADIAL_FISHEYE", "f cx cy k1"),
    9: ("RADIAL_FISHEYE", "f cx cy k1 k2"),
    10: ("THIN_PRISM_FISHEYE", "fx fy cx cy k1 k2 p1 p2 k3 k4 sx1 sy1"),
}

# transforms.json のゆがみ係数
DISTORTIONS = ("k1", "k2", "k3", "k4", "p1", "p2")

# 焦点距離と主点だけでは光線を表せないカメラモデルの名前に入る語 (魚眼と全方位)
CURVED_MODELS = ("FISHEYE", "EQUIRECTANGULAR", "FOV", "OMNI", "SPHERICAL")

# transforms.json の 1 枚の項目のうち, 読むか, 読まなくても伝えないもの
KNOWN_KEYS = {
    "file_path", "transform_matrix", "time", "rotation", "fl_x", "fl_y",
    "cx", "cy", "w", "h", "camera_angle_x", "camera_angle_y",
    "camera_model", "tracking_state", *DISTORTIONS,
}

# transforms.json の, Nerfstudio の深度の画像の場所のキー (後のものを優先する) と,
# 深度の数をメートルにする倍率のキー (先のものを優先する)
DEPTH_FILES = ("raw_depth_file_path", "depth_file_path")
DEPTH_SCALES = ("integer_depth_scale", "depth_unit_scale_factor")

# transforms.json の 1 枚の項目のうち, 写真の場所のキーと, 写真のほかに指すファイル
# (深度, マスクなど) の場所のキーの終わりと, 深度のキーの名前に入る語. NeRFCapture
# と instant-ngp は, 深度の場所を depth_path に, 倍率を integer_depth_scale に書く
PHOTO_KEY = "file_path"
PLACE_KEY = "_path"
DEPTH_WORD = "depth"

# カメラの記録と写真の, 縦横の比のずれの上限 (縮めたときの端数は通す)
RATIO_GAP = 0.02

# 向きの行列が, 回転行列からずれてよい大きさ
ROTATION_GAP = 0.01


class Shot(NamedTuple):
    # 写真の場所 (元のファイルに書いた形. LLFF は書いていないので空)
    name: str
    # camera-to-world の 3 x 4 (軸の向きはこのモジュールの決まり)
    pose: np.ndarray
    # 焦点距離と主点 (画素か角度. キーは transforms.json と同じ)
    lens: dict
    # 時刻と深度の範囲 (名前から値の並び)
    extra: dict
    # 元のファイルに書いてある分け方 (train, valid, test. 無ければ空)
    split: str = ""


class Cameras(NamedTuple):
    # 名前から, 写真ごとの値 (数の並びを JSON にした文字. 無ければ None)
    columns: dict[str, list[Optional[str]]]
    # 写真ごとの, 元のファイルに書いてある分け方 (書いていなければ空)
    splits: list[Optional[str]]
    # 読み込みの記録 (Data.source の cameras)
    record: dict
    # 読んだファイル
    files: list[Path]
    # 写真ごとの場面の名前 (場面のフォルダが並んでいなければ空)
    scenes: list[Optional[str]] = []
    # 深度の画像の場所から, 場所を書いたキーと, メートルにするために掛ける数 (書い
    # ていなければ None)
    depths: dict[str, tuple[str, Optional[float]]] = {}


class FrameFiles(NamedTuple):
    # 1 枚の項目の名前 (depth_file_path など)
    key: str
    # 写真の場所から, その項目が指す画像の場所
    places: dict[str, str]
    # 組にする写真の無い画像の場所
    extra: list[str]


class Source(NamedTuple):
    # 形の名前 (nerfstudio, nerf, colmap, llff)
    form: str
    # 読んだファイル
    files: list[Path]
    # 1 枚ごとのカメラ
    shots: list[Shot]
    # カメラモデルの名前と, 0 でないゆがみ係数の名前
    models: set
    distortion: set
    # 使わなかった項目の名前
    unused: set
    # 位置を読めなかった写真の場所
    broken: list[str]
    # 位置を読めなかった写真の直し方の文 (決まった直し方が無ければ空)
    fix: str = ""
    # 深度の画像の場所から, 場所を書いたキーと, メートルにするために掛ける数 (書い
    # ていなければ None)
    depths: dict[str, tuple[str, Optional[float]]] = {}
    # 写真のほかに指すファイルの, キー, 写真の場所, ファイルの場所
    others: list[tuple[str, str, str]] = []


class Scene(NamedTuple):
    # 場面のフォルダ
    folder: Path
    # 使うカメラ (読めなければ None) と, カメラごとの写真の場所
    source: Optional[Source]
    places: list[Optional[str]]
    # 使わなかったファイルと, 使えなかった理由 (使えれば空の文字)
    others: list[str]
    reason: str


def numbers_of(value: Any, shapes: tuple) -> Optional[np.ndarray]:
    """
    書かれた値が, 決まった形の有限の数の並びなら配列にする関数

    Parameters
    ----------
    value: Any
        書かれた値
    shapes: tuple
        受け付ける形

    Returns
    ----------
    array: Optional[np.ndarray]
        float64 の配列 (形が違うか, 数でなければ None)
    """
    try:
        array: Optional[np.ndarray] = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if array.shape not in shapes or not np.isfinite(array).all():
        array = None

    return array


def number_of(value: Any) -> Optional[float]:
    """
    書かれた値が有限の数なら返す関数

    Parameters
    ----------
    value: Any
        書かれた値

    Returns
    ----------
    number: Optional[float]
        数 (真偽値, 文字, 有限でない値は None)
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value) if math.isfinite(value) else None

    return number


def flip_axes(pose: np.ndarray) -> np.ndarray:
    """
    カメラの下が +Y で前が +Z の行列を, 上が +Y で前が -Z の行列にする関数

    Parameters
    ----------
    pose: np.ndarray
        camera-to-world の 3 x 4

    Returns
    ----------
    flipped: np.ndarray
        カメラの Y 軸と Z 軸の向きを逆にした 3 x 4
    """
    flipped = pose * np.array([1.0, -1.0, -1.0, 1.0])

    return flipped


def entry_fix(entry: dict, pose: Optional[np.ndarray]) -> str:
    """
    transforms.json の 1 枚の位置を使えないときの, 直し方の文を返す関数

    Parameters
    ----------
    entry: dict
        frames の 1 つ
    pose: Optional[np.ndarray]
        読んだ行列 (形が違えば None)

    Returns
    ----------
    fix: str
        直し方の文 (使えるなら空の文字)
    """
    if pose is None:
        fix = "transform_matrix を 4 x 4 か 3 x 4 の数の行列にしてください。"
    elif not entry.get("file_path"):
        fix = "file_path に写真の場所を書いてください。"
    elif not is_tracked(entry):
        # 追跡できなかった写真の位置は正しくない
        fix = ("tracking_state が TRACKING でない写真の位置は、正しくないので"
               "使いません。撮影し直したデータを選んでください。")
    else:
        fix = ""

    return fix


def read_transforms_file(
    root: Path, files: list[Path], base: Optional[Path]
) -> Source:
    """
    transforms.json か, 分けて書いた transforms_train.json などを読む関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    files: list[Path]
        読むファイル
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    source: Source
        1 枚ごとのカメラ

    Raises
    ----------
    ValueError
        JSON でない場合と, 写真の並び frames が無い場合
    """
    shots, broken, fixes = [], [], []
    models, distortion, unused = set(), set(), set()
    depths: dict[str, tuple[str, Optional[float]]] = {}
    others: list[tuple[str, str, str]] = []
    for file in files:
        check_inside(base, file, file.name)
        with file.open(encoding="utf-8") as opened:
            content = json.load(opened)
        frames = content.get("frames") if isinstance(content, dict) else None
        if not isinstance(frames, list) or not all(
            isinstance(entry, dict) for entry in frames
        ):
            raise ValueError(f"{file.name} に写真の並び frames がありません。")

        # カメラの向きと画素の数え方の決まりが書いてあれば, それに合わせる
        convention = content.get("coordinate_convention")
        if not isinstance(convention, dict):
            convention = {}
        pixel = number_of(convention.get("pixel_center"))
        shift = 0.0 if pixel is None else 0.5 - pixel
        opencv = forward_sign({"coordinate_convention": convention}) > 0

        # 分け方は, ファイルの名前か, 分け方ごとの写真の並びに
        title = SPLIT_TRANSFORMS.fullmatch(file.name)
        given = GIVEN_SPLITS.get(title[1].lower(), "") if title else ""
        listed = {
            name_parts(str(place)): name
            for key, name in reversed(SPLIT_LISTS.items())
            for place in content.get(key) or []
        }
        scale = depth_unit(content)
        depths.update({
            str(entry[key]): (key, scale)
            for entry in frames for key in depth_keys(entry) if entry[key]
        })
        others += [
            (key, str(entry.get(PHOTO_KEY) or ""), place)
            for entry in frames for key, place in entry.items()
            if key.endswith(PLACE_KEY) and key != PHOTO_KEY
            and isinstance(place, str) and place
        ]
        for entry in frames:
            # 写真ごとに書いた値を, 全体に書いた値より先に使う
            held = {**content, **entry}
            name = str(entry.get("file_path") or "")
            pose = numbers_of(
                entry.get("transform_matrix"), ((4, 4), (3, 4))
            )
            fix = entry_fix(entry, pose)
            if fix:
                broken.append(name or f"{file.name} の名前の無い写真")
                fixes.append(fix)
                continue
            pose = flip_axes(pose[:3]) if opencv else pose[:3]
            lens = {key: number_of(held.get(key)) for key in (
                "fl_x", "fl_y", "cx", "cy", "w", "h", "camera_angle_x",
                "camera_angle_y"
            )}
            for key in ("cx", "cy"):
                if lens[key] is not None:
                    lens[key] += shift
            time = number_of(entry.get("time"))
            shots.append(Shot(
                name, pose, lens, {} if time is None else {TIME: [time]},
                given or listed.get(name_parts(name), "")
            ))
            models.add(str(held.get("camera_model") or ""))
            distortion |= {key for key in DISTORTIONS
                           if number_of(held.get(key))}
            unused |= set(entry) - KNOWN_KEYS
    source = Source(
        "nerfstudio" if files[0].name == TRANSFORMS else "nerf", files,
        shots, models - {""}, distortion, unused, broken,
        "".join(dict.fromkeys(fixes)) or "frames に、写真ごとの file_path と "
        "transform_matrix を書いてください。", depths, others
    )

    return source


def depth_keys(entry: dict) -> list[str]:
    """
    transforms.json の 1 枚の項目のうち, 深度の画像の場所を書くものを返す関数

    Parameters
    ----------
    entry: dict
        1 枚の項目

    Returns
    ----------
    keys: list[str]
        名前に depth が入り, _path で終わるもの (優先するものほど後)
    """
    keys = [key for key in entry
            if DEPTH_WORD in key.lower() and key.endswith(PLACE_KEY)
            and key not in DEPTH_FILES]
    keys += [key for key in DEPTH_FILES if key in entry]

    return keys


def depth_unit(content: dict) -> Optional[float]:
    """
    transforms.json の深度の画像の数を, メートルにするために掛ける数を返す関数

    Parameters
    ----------
    content: dict
        transforms.json の中身

    Returns
    ----------
    scale: Optional[float]
        書いてある倍率か単位から決めた数 (書いていなければ None)
    """
    scales = [scale for key in DEPTH_SCALES
              if (scale := number_of(content.get(key))) and scale > 0]
    if scales:
        return scales[0]
    depth = content.get("depth")
    scale = depth_scale(depth) if (
        isinstance(depth, dict) and depth.get("depth_format")
    ) else None

    return scale


def rotation_of(quaternion: np.ndarray) -> np.ndarray:
    """
    四元数 (実部が先) を, 3 x 3 の回転行列にする関数

    Parameters
    ----------
    quaternion: np.ndarray
        w, x, y, z

    Returns
    ----------
    rotation: np.ndarray
        3 x 3 の行列

    Raises
    ----------
    ValueError
        長さが 0 の場合
    """
    length = float(np.linalg.norm(quaternion))
    if not length > 0:
        raise ValueError("向きの四元数の長さが 0 です。")
    w, x, y, z = quaternion / length
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])

    return rotation


def colmap_lens(
    model: str, width: float, height: float, values: list[float]
) -> tuple[dict, set]:
    """
    COLMAP のカメラの値を, transforms.json と同じキーの辞書にする関数

    Parameters
    ----------
    model: str
        カメラモデルの名前
    width: float
        写真の幅
    height: float
        写真の高さ
    values: list[float]
        カメラモデルごとの並びの値

    Returns
    ----------
    lens: tuple[dict, set]
        焦点距離と主点の辞書と, 0 でないゆがみ係数の名前

    Raises
    ----------
    ValueError
        知らないカメラモデルの場合, 値の数が違う場合と, 有限の数でない場合
    """
    layouts = {name: layout.split() for name, layout in COLMAP_MODELS.values()}
    if model not in layouts or len(values) != len(layouts[model]):
        raise ValueError(
            f"COLMAP のカメラモデル {model} (値は {len(values)} 個) は読めません。"
        )
    if not np.isfinite([width, height, *values]).all():
        raise ValueError("COLMAP のカメラの値に、数でないものがあります。")
    held = dict(zip(layouts[model], values))
    first = held.get("f", held.get("fx"))
    lens = {"fl_x": first, "fl_y": held.get("fy", first), "cx": held["cx"],
            "cy": held["cy"], "w": width, "h": height}
    bent = {key for key, value in held.items() if value and key not in (
        "f", "fx", "fy", "cx", "cy"
    )}

    return lens, bent


def read_colmap_cameras(file: Path) -> dict[int, tuple[str, dict, set]]:
    """
    COLMAP の cameras.bin か cameras.txt を読む関数

    Parameters
    ----------
    file: Path
        読むファイル

    Returns
    ----------
    cameras: dict[int, tuple[str, dict, set]]
        カメラの番号から, カメラモデルの名前と colmap_lens の値

    Raises
    ----------
    ValueError
        途中で切れている場合と, 知らないカメラモデルの場合
    """
    cameras = {}
    if file.suffix.lower() == ".txt":
        for line in file.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            values = [float(value) for value in parts[2:]]
            if len(values) < 2:
                raise ValueError(f"{file.name} の行の並びが違います。")
            cameras[int(parts[0])] = (
                parts[1], *colmap_lens(parts[1], *values[:2], values[2:])
            )
        return cameras
    with file.open("rb") as opened:
        for _ in range(take(opened, "<Q")[0]):
            number, kind, width, height = take(opened, "<iiQQ")
            if kind not in COLMAP_MODELS:
                raise ValueError(
                    f"COLMAP のカメラモデルの番号 {kind} は読めません。"
                )
            model, layout = COLMAP_MODELS[kind]
            values = take(opened, f"<{len(layout.split())}d")
            cameras[number] = (
                model, *colmap_lens(model, width, height, list(values))
            )

    return cameras


def take(opened: Any, form: str) -> tuple:
    """
    バイナリのファイルから, 決まった並びの値を読む関数

    Parameters
    ----------
    opened: Any
        開いたファイル
    form: str
        struct の書き方

    Returns
    ----------
    values: tuple
        読んだ値

    Raises
    ----------
    ValueError
        途中で終わっている場合
    """
    size = struct.calcsize(form)
    held = opened.read(size)
    if len(held) != size:
        raise ValueError("ファイルが途中で終わっています。")
    values = struct.unpack(form, held)

    return values


def read_colmap_images(file: Path) -> list[tuple[str, int, np.ndarray]]:
    """
    COLMAP の images.bin か images.txt を読む関数

    Parameters
    ----------
    file: Path
        読むファイル

    Returns
    ----------
    images: list[tuple[str, int, np.ndarray]]
        写真の場所, カメラの番号, world-to-camera の四元数と平行移動 (7 つの数)

    Raises
    ----------
    ValueError
        途中で切れている場合と, 並びが違う場合
    """
    images = []
    if file.suffix.lower() == ".txt":
        # 写真 1 枚に 2 行. 2 行目 (写真の中の点) は空のこともある
        with file.open(encoding="utf-8") as opened:
            lines = (line for line in opened if not line.startswith("#"))
            for line in lines:
                parts = line.split(maxsplit=9)
                if not parts:
                    continue
                if len(parts) != 10:
                    raise ValueError(f"{file.name} の行の並びが違います。")
                images.append((
                    parts[9].strip(), int(parts[8]),
                    np.array([float(value) for value in parts[1:8]])
                ))
                next(lines, None)
        return images
    size = file.stat().st_size
    with file.open("rb") as opened:
        count = take(opened, "<Q")[0]
        if count * IMAGE_BYTES > size:
            raise ValueError("ファイルが途中で終わっています。")
        for _ in range(count):
            *_, camera = values = take(opened, "<i7di")
            name = bytearray()
            while (letter := take(opened, "<c")[0]) != b"\x00":
                name += letter
            points = take(opened, "<Q")[0]
            opened.seek(24 * points, 1)
            if opened.tell() > size:
                raise ValueError("ファイルが途中で終わっています。")
            images.append((
                name.decode("utf-8"), camera, np.array(values[1:8])
            ))

    return images


def is_colmap(file: Path, base: Optional[Path]) -> bool:
    """
    images と cameras の片方だけのファイルが, COLMAP の結果かを返す関数

    写真の一覧を書いた images.txt のように, 名前だけが同じファイルを除く

    Parameters
    ----------
    file: Path
        images か cameras のファイル
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    found: bool
        隣に点群 points3D があるか, 中身を COLMAP の形で読めれば True
    """
    if any((file.parent / f"points3D{suffix}").is_file()
           for suffix in (".bin", ".txt")):
        return True
    read = read_colmap_images if file.stem == "images" else (
        read_colmap_cameras
    )
    try:
        found = bool(read(check_inside(base, file, file.name)))
    except Exception:
        # 読めないファイルは, COLMAP の結果とはみなさない
        found = False

    return found


def find_colmap(files: list[Path], base: Optional[Path]) -> list[list[Path]]:
    """
    COLMAP の結果 (images と cameras の組) を並べる関数

    Parameters
    ----------
    files: list[Path]
        find_files の結果
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    models: list[list[Path]]
        images と cameras のファイルの組 (浅い場所から). 片方しか無い結果は,
        そのファイルだけを組の後ろに並べる
    """
    held: dict[Path, dict[str, Path]] = {}
    for file in files:
        if COLMAP_FILE.fullmatch(file.name):
            held.setdefault(file.parent, {})[file.name] = file
    models, alone = [], []
    for folder in sorted(held, key=lambda item: (len(item.parts), item)):
        inside = held[folder]
        pairs = [(f"images{first}", f"cameras{second}")
                 for first, second in COLMAP_PAIRS]
        whole = [pair for pair in pairs if set(pair) <= set(inside)]
        if whole:
            models.append([inside[name] for name in whole[0]])
        else:
            alone += [[file] for file in inside.values()
                      if is_colmap(file, base)][:1]
    models = [*models[:MAX_MODELS], *alone[:MAX_MODELS]]

    return models


def read_colmap(
    pair: list[Path], root: Path, base: Optional[Path]
) -> Source:
    """
    COLMAP の結果の 1 つを読む関数

    Parameters
    ----------
    pair: list[Path]
        images と cameras のファイル
    root: Path
        読むディレクトリ
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    source: Source
        1 枚ごとのカメラ

    Raises
    ----------
    ValueError
        読めない場合と, 写真の指すカメラが無い場合
    """
    for file in pair:
        check_inside(base, file, file.relative_to(root).as_posix())
    cameras = read_colmap_cameras(pair[1])
    shots, broken = [], []
    models, distortion = set(), set()
    for name, number, values in read_colmap_images(pair[0]):
        if number not in cameras:
            raise ValueError(
                f"cameras に、写真 {name} が指すカメラ番号 {number} がありません。"
            )
        if not np.isfinite(values).all():
            broken.append(name)
            continue
        model, lens, bent = cameras[number]
        models.add(model)
        distortion |= bent

        # world-to-camera の向きと平行移動を, camera-to-world の行列に
        rotation = rotation_of(values[:4]).T
        pose = np.column_stack([rotation, -rotation @ values[4:]])
        shots.append(Shot(name, flip_axes(pose), lens, {}))
    source = Source(
        "colmap", pair, shots, models, distortion, set(), broken
    )

    return source


def read_llff(file: Path, base: Optional[Path]) -> Source:
    """
    LLFF の poses_bounds.npy を読む関数

    Parameters
    ----------
    file: Path
        読むファイル
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    source: Source
        1 枚ごとのカメラ (写真の場所は空)

    Raises
    ----------
    ValueError
        1 行が 17 個の有限の数でない場合
    """
    check_inside(base, file, file.name)
    table = np.load(file, allow_pickle=False)
    if table.ndim != 2 or table.shape[1] != LLFF_WIDTH or not (
        np.issubdtype(table.dtype, np.number) and np.isfinite(table).all()
    ):
        raise ValueError(
            f"1 行が {LLFF_WIDTH} 個の数の配列ではありません (形 "
            f"{' x '.join(map(str, table.shape))})。"
        )
    shots = []
    for row in table.astype(np.float64):
        # 軸の並びは, 下, 右, 後ろ. 最後の列は高さ, 幅, 焦点距離
        matrix = row[:15].reshape(3, 5)
        down, right, back, center, (height, width, focal) = matrix.T
        shots.append(Shot(
            "", np.column_stack([right, -down, back, center]),
            {"fl_x": focal, "fl_y": focal, "w": width, "h": height},
            {BOUNDS: row[15:].tolist()}
        ))
    source = Source("llff", [file], shots, set(), set(), set(), [])

    return source


def name_parts(name: str) -> tuple[str, ...]:
    """
    写真の場所を, フォルダとファイルの名前の組にする関数

    Parameters
    ----------
    name: str
        書かれた場所

    Returns
    ----------
    parts: tuple[str, ...]
        . と .. と / を除いた名前 (日本語は NFC にそろえる)
    """
    text = unicodedata.normalize("NFC", name).replace("\\", "/")
    parts = tuple(part for part in PurePosixPath(text).parts
                  if part not in (".", "..", "/"))

    return parts


def without_suffix(parts: tuple[str, ...]) -> tuple[str, ...]:
    """
    名前の組の最後から, 画像の拡張子を除く関数

    Parameters
    ----------
    parts: tuple[str, ...]
        フォルダとファイルの名前

    Returns
    ----------
    stems: tuple[str, ...]
        拡張子を除いた名前の組 (画像の拡張子でなければそのまま)
    """
    last = PurePosixPath(parts[-1]) if parts else PurePosixPath("")
    stems = (*parts[:-1], last.stem) if (
        last.suffix.lower() in IMAGE_EXTENSIONS
    ) else parts

    return stems


def match_photos(
    names: list[str], items: list[str]
) -> list[Optional[str]]:
    """
    書かれた写真の場所を, 読んだ写真の場所に当てる関数

    書かれた場所の上にフォルダを足すと読んだ写真になる (a.png と
    images/a.png) ものを当てる. 絶対パスと .. で始まる場所は, 別の PC の場所の
    こともあるので, 後ろの部分が読んだ写真と同じなら当てる

    Parameters
    ----------
    names: list[str]
        書かれた場所 (拡張子は無くてもよい)
    items: list[str]
        読んだ写真の場所

    Returns
    ----------
    places: list[Optional[str]]
        写真の場所 (無ければ None). 大きさの違う写真が images と images_4 の
        ように並ぶときは, 1 つのフォルダだけに当てる
    """
    # 場所の後ろの部分から, 上に足すフォルダごとの写真
    index: dict[tuple, dict[tuple, str]] = {}
    for item in items:
        parts = name_parts(item)
        for spot in range(len(parts)):
            for tail in (parts[spot:], without_suffix(parts[spot:])):
                index.setdefault(tail, {}).setdefault(parts[:spot], item)
    choices = []
    for name in names:
        parts = name_parts(name)
        found = index.get(parts) or index.get(without_suffix(parts)) or {}
        text = name.replace("\\", "/")
        moved = OUTER_PLACE.match(text) is not None
        for spot in range(1, len(parts) if moved else 1):
            if found:
                break
            tail = parts[spot:]
            exact = index.get(tail) or index.get(without_suffix(tail)) or {}
            found = {(): exact[()]} if () in exact else {}
        choices.append(found)

    # 上に足すフォルダは, 最も多くの写真に当たるものを 1 つ
    counts = Counter(above for found in choices for above in found)
    best = min(counts, key=lambda above: (
        -counts[above], len(above), above != ("images",), above
    ), default=())
    places = [found.get(best) for found in choices]

    return places


def photos_in_order(count: int, items: list[str]) -> list[Optional[str]]:
    """
    名前の書いていないカメラの並びに, 枚数の同じフォルダの写真を順に当てる
    関数

    Parameters
    ----------
    count: int
        カメラの数
    items: list[str]
        読んだ写真の場所 (名前の順)

    Returns
    ----------
    places: list[Optional[str]]
        写真の場所 (枚数の同じフォルダが無ければ全て None). いくつもあれば
        images を先に使う
    """
    folders: dict[str, list] = {}
    for item in items:
        folders.setdefault(str(PurePosixPath(item).parent), []).append(item)
    same = sorted(
        (folder for folder, inside in folders.items()
         if len(inside) == count),
        key=lambda folder: (folder != "images", len(folder), folder)
    )
    places = list(folders[same[0]]) if same else [None] * count

    return places


def lens_ratios(
    lens: dict, size: tuple[Optional[float], Optional[float]]
) -> Optional[list[float]]:
    """
    焦点距離と主点を, 幅と高さに対する比にする関数

    Parameters
    ----------
    lens: dict
        焦点距離と主点 (画素か角度)
    size: tuple[Optional[float], Optional[float]]
        読んだ写真の幅と高さ (元のファイルに大きさが無いときに使う)

    Returns
    ----------
    ratios: Optional[list[float]]
        fx / 幅, fy / 高さ, cx / 幅, cy / 高さ (焦点距離か大きさが分からなけ
        れば None). 主点が無ければ 0.5
    """
    width = lens.get("w") or size[0]
    height = lens.get("h") or size[1]
    if not width or not height or width <= 0 or height <= 0:
        return None
    first, second = lens.get("fl_x"), lens.get("fl_y")
    if not first and lens.get("camera_angle_x"):
        first = 0.5 * width / math.tan(lens["camera_angle_x"] / 2)
    if not second and lens.get("camera_angle_y"):
        second = 0.5 * height / math.tan(lens["camera_angle_y"] / 2)

    # 片方だけなら, 正方形の画素とみなす
    first, second = first or second, second or first
    if not first or not second or min(first, second) <= 0:
        return None
    center = [0.5 * side if lens.get(key) is None else lens[key]
              for key, side in (("cx", width), ("cy", height))]
    ratios = [first / width, second / height, center[0] / width,
              center[1] / height]

    return ratios


def find_files(root: Path) -> list[Path]:
    """
    カメラの位置を書くファイルの名前のものを, 下のフォルダまで探す関数

    Parameters
    ----------
    root: Path
        読むディレクトリ

    Returns
    ----------
    files: list[Path]
        名前の順のファイル
    """
    found = [
        (parts, Path(entry.path))
        for entry, parts in scan_levels(root, IMAGE_LEVELS)
        if (entry.name in (TRANSFORMS, LLFF_FILE)
            or COLMAP_FILE.fullmatch(entry.name)
            or SPLIT_TRANSFORMS.fullmatch(entry.name))
        and entry_is_file(entry)
    ]
    files = [file for _, file in sorted(found)]

    return files


def find_sources(
    root: Path, files: list[Path], base: Optional[Path]
) -> list[tuple[str, list[Path]]]:
    """
    カメラの位置を書いたファイルを, 使う順に並べる関数

    Parameters
    ----------
    root: Path
        読むディレクトリか, 場面のフォルダ
    files: list[Path]
        その下の, カメラの位置を書く名前のファイル (find_files)
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    found: list[tuple[str, list[Path]]]
        形の名前と, 読むファイル (COLMAP は結果ごとに 1 つ). 直下のファイルも
        COLMAP の結果も無ければ, 下のフォルダの中で最も浅い所のファイル
    """
    models = find_colmap(files, base)
    listed = [file for file in files if file.name in (TRANSFORMS, LLFF_FILE)
              or SPLIT_TRANSFORMS.fullmatch(file.name)]
    place = root
    if listed and not models:
        place = min((file.parent for file in listed),
                    key=lambda folder: (len(folder.parts), folder))
    direct = {file.name: file for file in listed if file.parent == place}
    found: list[tuple[str, list[Path]]] = []
    if TRANSFORMS in direct:
        found.append(("nerfstudio", [direct[TRANSFORMS]]))

    # 同じ写真が 2 つのファイルにあれば, 学習用より, テスト用と検証用を先に
    titles = {file: GIVEN_SPLITS.get(title[1].lower())
              for file in direct.values()
              if (title := SPLIT_TRANSFORMS.fullmatch(file.name))}
    order = [*SPLIT_LISTS.values()]
    divided = sorted(
        titles, key=lambda file: order.index(titles[file] or order[-1])
    )
    if divided:
        found.append(("nerf", divided))
    found += [("colmap", model) for model in models]
    if LLFF_FILE in direct:
        found.append(("llff", [direct[LLFF_FILE]]))

    return found


def find_scenes(
    root: Path, items: list[str], base: Optional[Path]
) -> dict[Path, list[tuple[str, list[Path]]]]:
    """
    場面のフォルダごとに, カメラの位置を書いたファイルを並べる関数

    場面のフォルダは, カメラの位置を書いたファイルから上にたどって, 初めに写真の
    あるフォルダ (scene/sparse/0/images.bin と scene/images/0.png なら scene)

    Parameters
    ----------
    root: Path
        読むディレクトリ
    items: list[str]
        読んだ写真の場所
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    scenes: dict[Path, list[tuple[str, list[Path]]]]
        場面のフォルダから, find_sources の結果. 読むディレクトリがそのまま 1 つ
        の場面なら, それだけ. カメラの位置を書いたファイルが無ければ空
    """
    files = find_files(root)
    holders = {folder for item in items
               for folder in PurePosixPath(item).parents}
    inside: dict[Path, list[Path]] = {}
    for file in files:
        folder = file.parent
        while folder != root and (
            PurePosixPath(folder.relative_to(root).as_posix()) not in holders
        ):
            folder = folder.parent
        inside.setdefault(folder, []).append(file)
    scenes = {folder: found for folder, held in inside.items()
              if (found := find_sources(folder, held, base))}

    # 直下のファイルか, 直下の写真の COLMAP の結果があれば, 下のフォルダの場面は
    # 読まない. COLMAP の結果が 1 つなら, 同じ写真の置いてある所を全体から探す
    top = root in scenes and any(
        file.parent == root or form == "colmap"
        for form, held in scenes[root] for file in held
    )
    alone = len(scenes) == 1 and all(
        form == "colmap" for found in scenes.values() for form, _ in found
    )
    if top or alone:
        return {root: find_sources(root, files, base)}
    if len(scenes) > 1:
        scenes.pop(root, None)

    return scenes


def scene_owners(
    root: Path, items: list[str], scenes: Iterable[Path]
) -> list[Optional[Path]]:
    """
    写真ごとに, 入っている場面のフォルダを返す関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    items: list[str]
        写真の場所
    scenes: Iterable[Path]
        場面のフォルダ

    Returns
    ----------
    owners: list[Optional[Path]]
        場面のフォルダ (場面の外の写真は None)
    """
    known = {PurePosixPath(folder.relative_to(root).as_posix()): folder
             for folder in scenes}
    owners = [
        next((known[folder] for folder in PurePosixPath(item).parents
              if folder in known), None) for item in items
    ]

    return owners


def frame_files(
    root: Path, items: list[str], base: Optional[Path]
) -> tuple[list[FrameFiles], set[str]]:
    """
    transforms.json が, 写真のほかに 1 枚ごとに指す画像を返す関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    items: list[str]
        読むディレクトリの画像の場所
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    found: tuple[list[FrameFiles], set[str]]
        項目ごとの画像 (深度, マスクなど) と, そのうち写真ではない画像の場所. 書
        いた写真が 1 枚も無い場面のものは入れない
    """
    # 名前で先に確かめ, 時間のかかる COLMAP の結果などは読まない
    if not any(is_transforms(file) for file in find_files(root)):
        return [], set()
    scenes = find_scenes(root, items, base)
    joined: dict[str, FrameFiles] = {}
    left: set[str] = set()
    for folder, inside in scene_items(root, items, scenes).items():
        above = folder.relative_to(root).as_posix()
        above = "" if folder == root else f"{above}/"
        for _, files in scenes[folder]:
            if not is_transforms(files[0]):
                continue
            try:
                source = read_transforms_file(folder, files, base)
            except Exception:
                # 読めない理由は, カメラの位置を付けるときに残す
                continue
            pairs, alone = match_others(source, inside)
            left |= {above + place for place in alone}
            for key, photo, place in pairs:
                held = joined.setdefault(key, FrameFiles(key, {}, []))
                if photo is None or above + place != (
                    held.places.setdefault(above + photo, above + place)
                ):
                    held.extra.append(above + place)
            if pairs:
                break
    found = ([*joined.values()], left)

    return found


def is_transforms(file: Path) -> bool:
    """
    transforms.json か, 分けて書いた transforms_train.json などかを返す関数

    Parameters
    ----------
    file: Path
        ファイル

    Returns
    ----------
    same: bool
        その名前なら True
    """
    same = file.name == TRANSFORMS or (
        SPLIT_TRANSFORMS.fullmatch(file.name) is not None
    )

    return same


def match_others(
    source: Source, items: list[str]
) -> tuple[list[tuple[str, Optional[str], str]], set[str]]:
    """
    transforms.json が写真のほかに指すファイルを, 読む画像に当てる関数

    Parameters
    ----------
    source: Source
        1 枚ごとのカメラ
    items: list[str]
        場面のフォルダの画像の場所

    Returns
    ----------
    matched: tuple[list[tuple[str, Optional[str], str]], set[str]]
        キー, 写真の場所 (写真が無ければ None), 指された画像の場所の組と, そのう
        ち写真ではない画像の場所. 画像に当たらないもの (配列のファイルなど) は入
        れず, 写真に当たるものが 1 つも無ければ空. 指された画像だけのフォルダの,
        指されていない画像 (位置の求まらなかった写真の深度など) も, 写真の無いも
        のとして入れる
    """
    places = match_photos([place for *_, place in source.others], items)

    # 写真を先に除いて当てると, 同じ名前の深度を写真と取り違えない. 次の写真を指す
    # 項目もあるので, 自分の枚もある画像は写真に残す
    names = [*(shot.name for shot in source.shots), *source.broken]
    written = {name_parts(name) for name in names}
    alone = {
        place: key for (key, _, name), place in zip(source.others, places)
        if place is not None and name_parts(name) not in written
    }
    left = [item for item in items if item not in alone]
    photos = match_photos([name for _, name, _ in source.others], left)
    if not any(photos):
        return [], set()
    folders = {PurePosixPath(place).parent: key
               for place, key in alone.items()}
    for photo in filter(None, match_photos(names, left)):
        folders.pop(PurePosixPath(photo).parent, None)
    rest = [(folders[above], None, item) for item in left
            if (above := PurePosixPath(item).parent) in folders]
    pairs = [
        (key, photo, place)
        for (key, *_), photo, place in zip(source.others, photos, places)
        if place is not None and place != photo
    ]
    matched = (pairs + rest, {*alone, *(place for *_, place in rest)})

    return matched


def scene_items(
    root: Path, items: list[str], scenes: Iterable[Path]
) -> dict[Path, list[str]]:
    """
    場面のフォルダごとに, 中の写真を並べる関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    items: list[str]
        写真の場所
    scenes: Iterable[Path]
        場面のフォルダ

    Returns
    ----------
    inside: dict[Path, list[str]]
        場面のフォルダから, 場面のフォルダからの写真の場所
    """
    inside: dict[Path, list[str]] = {folder: [] for folder in scenes}
    for item, owner in zip(items, scene_owners(root, items, inside)):
        if owner is not None:
            depth = len(owner.relative_to(root).parts)
            inside[owner].append("/".join(
                PurePosixPath(item).parts[depth:]
            ))

    return inside


def scene_depths(
    root: Path, items: list[str], base: Optional[Path]
) -> dict[str, int]:
    """
    場面のフォルダが並ぶときに, 写真ごとの, 場面のフォルダの深さを返す関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    items: list[str]
        写真の場所
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    depths: dict[str, int]
        写真の場所から, 読むディレクトリから場面のフォルダまでの段の数. 場面が 2
        つ以上並んでいなければ空
    """
    scenes = find_scenes(root, items, base)
    if len(scenes) < 2:
        return {}
    depths = {
        item: len(owner.relative_to(root).parts)
        for item, owner in zip(items, scene_owners(root, items, scenes))
        if owner is not None
    }

    return depths


def scene_names(root: Path, scenes: Iterable[Path]) -> dict[Path, str]:
    """
    場面のフォルダに, 見分けられる短い名前を付ける関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    scenes: Iterable[Path]
        場面のフォルダ

    Returns
    ----------
    names: dict[Path, str]
        フォルダから名前. 深さがそろっていれば, 全ての場面で同じ段を除く
        (a/dense と b/dense なら a と b). そろわなければ, 読むディレクトリから
        の場所
    """
    parts = {folder: folder.relative_to(root).parts for folder in scenes}
    varied = [len(set(column)) > 1 for column in zip(*parts.values())]
    even = len({len(held) for held in parts.values()}) == 1 and any(varied)
    names = {
        folder: "/".join(part for part, kept in zip(held, varied) if kept)
        if even else "/".join(held)
        for folder, held in parts.items()
    }

    return names


def is_scene_label(
    labels: list[str], scenes: list[Optional[str]]
) -> bool:
    """
    フォルダの名前から付けたクラスが, 場面の名前か, 場面の中のフォルダの名前か
    を返す関数

    Parameters
    ----------
    labels: list[str]
        写真ごとのクラス
    scenes: list[Optional[str]]
        写真ごとの場面の名前

    Returns
    ----------
    same: bool
        場面を分ける段か, その下の段の名前なら True. いくつもの場面をまとめる段
        の名前 (物の種類など) なら False
    """
    owners: dict[str, set] = {}
    inside: dict[str, set] = {}
    for label, scene in zip(labels, scenes):
        if scene is not None:
            owners.setdefault(label, set()).add(scene)
            inside.setdefault(scene, set()).add(label)
    same = all(len(held) == 1 for held in owners.values()) or any(
        len(held) > 1 for held in inside.values()
    )

    return same


def read_source(
    form: str, files: list[Path], root: Path, base: Optional[Path]
) -> Source:
    """
    カメラの位置を書いたファイルを, 形に合わせて読む関数

    Parameters
    ----------
    form: str
        形の名前 (find_sources)
    files: list[Path]
        読むファイル
    root: Path
        読むディレクトリ
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    source: Source
        1 枚ごとのカメラ
    """
    if form == "colmap":
        source = read_colmap(files, root, base)
    elif form == "llff":
        source = read_llff(files[0], base)
    else:
        source = read_transforms_file(root, files, base)

    return source


def unread_reason(file: Path, root: Path) -> str:
    """
    COLMAP の結果の片方だけがあるときの, 読まない理由と直し方を返す関数

    Parameters
    ----------
    file: Path
        images か cameras のファイル
    root: Path
        読むディレクトリか, 場面のフォルダ

    Returns
    ----------
    reason: str
        理由と直し方の文
    """
    lost = "cameras" if file.stem == "images" else "images"
    reason = (
        f"COLMAP の {file.stem} ({file.relative_to(root).as_posix()}) はあります"
        f"が、{lost} が無いのでカメラの位置を読めません。同じフォルダに "
        f"{lost}.bin か {lost}.txt を置いて、データを選び直してください。"
    )

    return reason


def unmatched_reason(shown: str, source: Source, items: list[str]) -> str:
    """
    カメラの位置が, 読んだ写真のどれにも当たらない理由と直し方を返す関数

    Parameters
    ----------
    shown: str
        読んだファイル
    source: Source
        1 枚ごとのカメラ
    items: list[str]
        読んだ写真の場所

    Returns
    ----------
    reason: str
        理由と直し方の文
    """
    count = len(source.shots)
    if not count:
        fix = source.fix or (
            "カメラの位置を求め直したデータを選んでください。"
        )
        reason = f"{shown} に、位置の分かる写真が 1 枚もありません。{fix}"
    elif source.form == "llff":
        reason = (
            f"{shown} には {count:,} 枚分の位置がありますが、写真が {count:,} 枚"
            f"あるフォルダがありません (読んだ写真は {len(items):,} 枚)。位置を"
            "求めたときの写真だけを 1 つのフォルダに入れて、データを選び直して"
            "ください。"
        )
    else:
        fix = "COLMAP に渡したときと同じ名前の写真を入れて" if (
            source.form == "colmap"
        ) else "file_path を写真の場所に合わせて"
        reason = (
            f"{shown} に書いた写真 ({source.shots[0].name} など {count:,} 枚) が、"
            f"選んだフォルダの写真 ({items[0]} など) と合いません。{fix}、データを"
            "選び直してください。"
        )

    return reason


def choose_source(
    root: Path, found: list[tuple[str, list[Path]]], items: list[str],
    base: Optional[Path]
) -> tuple[Optional[Source], list[Optional[str]], list[str], str]:
    """
    写真に当たるカメラの位置を選ぶ関数

    Parameters
    ----------
    root: Path
        読むディレクトリか, 場面のフォルダ
    found: list[tuple[str, list[Path]]]
        カメラの位置を書いたファイル (find_sources)
    items: list[str]
        読んだ写真の場所 (名前の順)
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    chosen: tuple[Optional[Source], list[Optional[str]], list[str], str]
        使うカメラ (無ければ None), カメラごとの写真の場所, 使わなかった
        ファイル, 使えなかった理由 (使えれば空の文字). COLMAP の結果がいくつも
        あれば, 最も多くの写真に当たるもの
    """
    source: Optional[Source] = None
    places: list[Optional[str]] = []
    reason, most = "", 0
    for form, files in found:
        if source is not None and form != source.form:
            break
        if form == "colmap" and len(files) == 1:
            reason = reason or unread_reason(files[0], root)
            continue
        shown = "、".join(file.relative_to(root).as_posix()
                          for file in files[:EXAMPLES])
        try:
            held = read_source(form, files, root, base)
        except Exception as error:
            # カメラの位置を読めなくても, 写真は読めるように理由だけを残す
            detail = error_reason(error).removesuffix("。")
            reason = reason or f"{shown} を読めません。{detail}。"
            continue
        names = [shot.name for shot in held.shots]
        matched = photos_in_order(len(names), items) if form == "llff" else (
            match_photos(names, items)
        )
        count = len(set(matched) - {None})
        if count > most:
            source, places, most = held, matched, count
        elif source is None:
            reason = reason or unmatched_reason(shown, held, items)
    used = source.files if source is not None else []
    others = [files[0].relative_to(root).as_posix() for _, files in found
              if files[0] not in used]
    chosen = (source, places, others, "" if source is not None else reason)

    return chosen


def read_scenes(
    root: Path, items: list[str], base: Optional[Path]
) -> list[Scene]:
    """
    場面ごとに, 写真に当たるカメラの位置を選ぶ関数

    Parameters
    ----------
    root: Path
        読むディレクトリ
    items: list[str]
        読んだ写真の場所 (名前の順)
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    scenes: list[Scene]
        場面ごとのカメラ (名前の順). 写真とファイルの場所は, 読むディレクトリから
        の形にそろえる
    """
    found = find_scenes(root, items, base)
    inside = scene_items(root, items, found)
    scenes = []
    for folder in sorted(found):
        head = folder.relative_to(root).as_posix()
        head = "" if folder == root else f"{head}/"
        source, places, others, reason = choose_source(
            folder, found[folder], inside[folder], base
        )
        if source is not None:
            source = source._replace(
                shots=[shot._replace(name=shot.name and head + shot.name)
                       for shot in source.shots],
                broken=[head + name for name in source.broken],
                depths={head + name: depth
                        for name, depth in source.depths.items()}
            )
        scenes.append(Scene(
            folder, source,
            [None if place is None else head + place for place in places],
            [head + name for name in others], reason
        ))

    return scenes


def join_scenes(scenes: list[Scene]) -> Source:
    """
    読めた場面のカメラを, 1 つにまとめる関数

    Parameters
    ----------
    scenes: list[Scene]
        カメラのある場面 (1 つ以上)

    Returns
    ----------
    source: Source
        全ての場面のカメラ. 形が場面ごとに違えば, 名前は mixed
    """
    held = [scene.source for scene in scenes if scene.source is not None]
    forms = {source.form for source in held}
    source = Source(
        held[0].form if len(forms) == 1 else "mixed",
        [file for source in held for file in source.files],
        [shot for source in held for shot in source.shots],
        set().union(*(source.models for source in held)),
        set().union(*(source.distortion for source in held)),
        set().union(*(source.unused for source in held)),
        [name for source in held for name in source.broken],
        depths={name: depth for source in held
                for name, depth in source.depths.items()}
    )

    return source


def scene_record(
    scenes: list[Scene], names: Mapping[Path, str], held: Mapping[str, Shot]
) -> dict:
    """
    並んだ場面の記録を作る関数

    Parameters
    ----------
    scenes: list[Scene]
        場面
    names: Mapping[Path, str]
        場面のフォルダから名前
    held: Mapping[str, Shot]
        写真の場所からカメラ (表にある写真だけ)

    Returns
    ----------
    record: dict
        count (カメラの付いた場面の数), examples (その名前の例), radius (カメラ
        の位置の平均から最も遠いカメラまでの距離の, 場面ごとの最小と最大),
        unread (カメラの付かなかった場面の数), unread_examples (その名前の例),
        reason (その先頭の理由. 分からなければ空)
    """
    used, unread, radius = [], [], []
    for scene in scenes:
        centers = np.array([held[place].pose[:, 3] for place in scene.places
                            if place in held])
        if len(centers):
            used.append(names[scene.folder])
            radius.append(float(np.linalg.norm(
                centers - centers.mean(axis=0), axis=1
            ).max()))
        else:
            unread.append((names[scene.folder], scene.reason))
    record = {
        "count": len(used), "examples": used[:EXAMPLES],
        "radius": [min(radius, default=0.0), max(radius, default=0.0)],
        "unread": len(unread),
        "unread_examples": [name for name, _ in unread[:EXAMPLES]],
        "reason": next((reason for _, reason in unread if reason), ""),
    }

    return record


def attach_cameras(
    frame: Any, root: Path, items: list[str], base: Optional[Path]
) -> Optional[Cameras]:
    """
    写真ごとのカメラの位置と向き, 焦点距離と主点を返す関数

    Parameters
    ----------
    frame: Any
        1 行が 1 枚の写真の表 (列 path, width, height を持つ)
    root: Path
        読むディレクトリ
    items: list[str]
        ラベルの表で除いたものも含む, 全ての写真の場所 (名前の順)
    base: Optional[Path]
        外を指すリンクを確かめるときのルート (None なら確かめない)

    Returns
    ----------
    cameras: Optional[Cameras]
        表の行ごとの値と記録 (カメラの位置を書いたファイルが無ければ None).
        使えなければ, 値は空で, 記録は理由 error だけ
    """
    scenes = read_scenes(root, items, base)
    read = [scene for scene in scenes if scene.source is not None]
    if not read:
        reason = next((scene.reason for scene in scenes if scene.reason), "")
        return Cameras({}, [], {"error": reason}, []) if reason else None
    source = join_scenes(read)
    places = [place for scene in read for place in scene.places]
    held: dict[str, Shot] = {}
    clash = set()
    for shot, place in zip(source.shots, places):
        if place is None:
            continue
        first = held.setdefault(place, shot)
        if not np.allclose(first.pose, shot.pose):
            clash.add(place)
    held = {place: shot for place, shot in held.items() if place not in clash}

    # 表の行ごとの値. 縦横の比が記録と違う写真と, 回転行列でない向きを数える
    paths = frame["path"].tolist()
    sizes = {
        path: tuple(None if value != value else value for value in size)
        for path, *size in zip(paths, frame["width"], frame["height"])
    }
    rows: dict[str, list] = {name: [] for name in SHAPES}
    odd, bent = [], []
    for path in paths:
        shot = held.get(path)
        values: dict[str, Any] = {}
        if shot is not None:
            values = {POSE: shot.pose.tolist(), **shot.extra,
                      LENS: lens_ratios(shot.lens, sizes[path])}
            if is_reshaped(shot.lens, sizes[path]):
                odd.append(path)
            turn = shot.pose[:, :3]
            if np.abs(turn.T @ turn - np.eye(3)).max() > ROTATION_GAP or (
                np.linalg.det(turn) < 0
            ):
                bent.append(path)
        for name, column in rows.items():
            column.append(None if values.get(name) is None
                          else json.dumps(values[name]))
    columns = {name: column for name, column in rows.items() if any(column)}
    if not columns:
        # 位置が 2 つ以上ある写真だけか, ラベルの表に無い写真だけの場面
        twice = [path for path in paths if path in clash]
        reason = (
            f"読んだ写真 ({twice[0]} など) に、違うカメラの位置が 2 つ以上書いて"
            "あります。写真 1 枚に位置を 1 つだけ書いて、データを選び直して"
            "ください。"
        ) if twice else (
            f"位置の分かる写真 ({min(held)} など) が、ラベルの表にありません。"
            "ラベルの表に行を足して、データを選び直してください。"
        )
        return Cameras({}, [], {"error": reason}, source.files)
    lost = [path for path in paths if path not in held and path not in clash]
    blind = [path for path, pose, lens in zip(paths, rows[POSE], rows[LENS])
             if pose is not None and lens is None]
    alone = [shot.name for shot, place in zip(source.shots, places)
             if place is None and shot.name] + source.broken
    placed = {path: held[path] for path in paths if path in held}
    centers = np.array([shot.pose[:, 3] for shot in placed.values()])
    middle = centers.mean(axis=0)
    record: dict = {
        "format": source.form,
        "files": [file.relative_to(root).as_posix() for file in source.files],
        "columns": list(columns), "count": len(centers),
        "models": sorted(source.models),
        "distortion": sorted(source.distortion),
        "unused": sorted(source.unused),
        "others": [name for scene in scenes for name in scene.others],
    }
    owned: list[Optional[str]] = []
    if len(scenes) > 1:
        # 世界座標は場面ごとに違うので, カメラの広がりは場面ごとに
        folders = [scene.folder for scene in scenes]
        names = scene_names(root, folders)
        record["scenes"] = scene_record(scenes, names, placed)
        owned = [None if owner is None else names[owner]
                 for owner in scene_owners(root, paths, folders)]
    else:
        record.update({
            "center": middle.tolist(),
            "radius": float(np.linalg.norm(centers - middle, axis=1).max()),
        })
    first = [scene.places[0] for scene in read
             if scene.source and scene.source.form == "llff"]
    if first:
        record["first"] = first[0]

    # 位置のある全ての写真の分け方が分かり, 学習用があるときだけ使う
    splits = [held[path].split if path in held else None for path in paths]
    counts = Counter(name for name in splits if name is not None)
    if counts["train"] and not counts[""]:
        record["splits"] = {
            name: counts[name] for name in ("train", "valid", "test")
        }
    else:
        splits = []
    twice = [path for path in paths if path in clash]
    for key, found in (("missing", lost), ("clash", twice), ("extra", alone),
                       ("no_lens", blind), ("odd", odd), ("bent", bent)):
        record[key] = len(found)
        record[f"{key}_examples"] = found[:EXAMPLES]
    cameras = Cameras(
        columns, splits, record, source.files, owned, source.depths
    )

    return cameras


def is_reshaped(
    lens: dict, size: tuple[Optional[float], Optional[float]]
) -> bool:
    """
    写真の縦横の比が, カメラの記録と違うかを返す関数

    Parameters
    ----------
    lens: dict
        焦点距離と主点と, 記録した幅 w と高さ h
    size: tuple[Optional[float], Optional[float]]
        読んだ写真の幅と高さ

    Returns
    ----------
    reshaped: bool
        切り抜いたか, 縦と横が入れ替わったなら True (分からなければ False)
    """
    sides = (lens.get("w"), lens.get("h"), *size)
    if not all(sides):
        return False
    width, height, seen_width, seen_height = sides
    ratio = (seen_width * height) / (seen_height * width)
    reshaped = abs(math.log(ratio)) > RATIO_GAP

    return reshaped


def camera_message(record: dict, noun: str) -> str:
    """
    カメラの位置をどう組にしたかを伝える文を作る関数

    Parameters
    ----------
    record: dict
        attach_cameras の記録
    noun: str
        件の呼び方 (画像)

    Returns
    ----------
    message: str
        組にした数, 学習のコードでの名前と決まり, カメラの広がり
    """
    forms = {
        POSE: f"{POSE} (カメラ座標系から世界座標系への 3 x 4 の変換行列、"
              "camera-to-world。カメラの右が +X、上が +Y、見ている向きが -Z)",
        LENS: f"{LENS} (内部パラメータ: 焦点距離と主点。fx / 幅、fy / 高さ、"
              "cx / 幅、cy / 高さの順)",
        TIME: f"{TIME} (撮った時刻)",
        BOUNDS: f"{BOUNDS} (写っている物の深度の範囲。near、far の順)",
    }
    scenes = record.get("scenes")
    where = "、".join(record["files"])
    if scenes:
        more = " など" * (scenes["count"] > len(scenes["examples"]))
        where = (f"{scenes['count']:,} 個の場面のフォルダ "
                 f"({'、'.join(scenes['examples'])}{more})")
    message = (
        f"{where} に書いたカメラの位置を、{noun} {record['count']:,} 件と組に"
        "しました。書き出しの入力データに足すと、学習のコードに次の名前で届きます: "
        f"{'、'.join(forms[name] for name in record['columns'])}。"
    )
    if scenes:
        least, most = scenes["radius"]
        message += (
            f"場面の名前は、列「{scenes['column']}」に入れました。分割の方法を"
            f"「{SPLIT_METHOD_NAMES['group']}」にして、この列を選ぶと、同じ場面"
            f"の{noun}が学習用と検証用に分かれません。世界座標の原点、向き、長さ"
            "の単位は、場面ごとに違うことがあります。場面をまたいで、カメラの位置"
            "や距離を比べないでください。カメラの位置の平均から最も遠いカメラまで"
            f"の距離は、場面ごとに {least:.3g} から {most:.3g} です。"
        )
    else:
        middle = ", ".join(f"{value:.3g}" for value in record["center"])
        message += (
            f"カメラの位置の平均は ({middle}) で、そこから最も遠いカメラまでの"
            f"距離は {record['radius']:.3g} です。"
        )
    if "first" in record:
        message += (
            f"{noun}の名前が書いていない形なので、名前の順に組にしました "
            f"(先頭は {record['first']} の分)。"
        )
    if "splits" in record:
        counts = record["splits"]
        message += (
            f"元のファイルに書いてある分け方 (学習用 {counts['train']:,} 件、"
            f"検証用 {counts['valid']:,} 件、テスト用 {counts['test']:,} 件) は、"
            f"列「{record['split_column']}」に入れました。分割の方法を"
            f"「{SPLIT_METHOD_NAMES['given']}」にして、この列を選ぶと、同じ"
            "分け方で書き出せます。"
        )

    return message


def camera_warnings(
    record: dict, noun: str, keep: str
) -> list[tuple[str, str]]:
    """
    カメラの位置の, 足りない件や使わない値を伝える文を作る関数

    Parameters
    ----------
    record: dict
        attach_cameras の記録
    noun: str
        件の呼び方 (画像)
    keep: str
        値のある行だけを残す案内 (列の名前を {column} で受け取る)

    Returns
    ----------
    warnings: list[tuple[str, str]]
        気付きのコードと文 (直す所が無ければ空)
    """
    examples = {key: "、".join(record[f"{key}_examples"])
                for key in ("missing", "clash", "extra", "no_lens", "odd",
                            "bent")}
    messages = {
        "missing": ("camera_missing", (
            f"{noun} {record['missing']:,} 件には、カメラの位置がありません "
            f"(例: {examples['missing']})。{keep.format(column=POSE)}"
        )),
        "clash": ("camera_clash", (
            f"{noun} {record['clash']:,} 件には、違うカメラの位置が 2 つ以上"
            f"書いてあるので、組にしていません (例: {examples['clash']})。"
            f"{keep.format(column=POSE)}"
        )),
        "extra": ("camera_extra", (
            f"カメラの位置のうち {record['extra']:,} 件分は、{noun}が無いか、"
            f"位置の値を読めないので使いません (例: {examples['extra']})。"
        )),
        "no_lens": ("camera_no_lens", (
            f"{noun} {record['no_lens']:,} 件は、焦点距離が書いていないので "
            f"{LENS} がありません (例: {examples['no_lens']})。"
        )),
        "odd": ("camera_reshaped", (
            f"{noun} {record['odd']:,} 件は、縦と横の比がカメラの記録と違います "
            f"(例: {examples['odd']})。切り抜いたか、向きを変えた{noun}では、"
            f"{LENS} が合いません。カメラの位置を求めたときの{noun}を使って"
            "ください。"
        )),
        "bent": ("camera_rotation", (
            f"{noun} {record['bent']:,} 件のカメラの向きが、回転行列になって"
            f"いません (例: {examples['bent']})。座標系が反転しているか、拡大縮小が"
            "含まれているので、元のファイルの値を確認してください。"
        )),
    }
    warnings = [message for key, message in messages.items() if record[key]]
    scenes = record.get("scenes") or {}
    if scenes.get("unread"):
        more = " など" * (scenes["unread"] > len(scenes["unread_examples"]))
        warnings.append(("camera_scenes", (
            f"場面のフォルダ {scenes['unread']:,} 個 "
            f"({'、'.join(scenes['unread_examples'])}{more}) には、使えるカメラの"
            f"位置がありません。{scenes['reason']}"
        )))

    # 魚眼などは, 焦点距離と主点だけでは画素から光線を求められない
    curved = [model for model in record["models"]
              if any(word in model.upper() for word in CURVED_MODELS)]
    undistort = (
        f"ゆがみを除いた{noun}と、そのカメラの記録 (COLMAP なら "
        "image_undistorter の結果) を入れたフォルダを選び直してください。"
    )
    if curved:
        warnings.append(("camera_distortion", (
            f"カメラモデル {'、'.join(curved)} は、{LENS} だけでは画素ごとの光線"
            f"の向きを表せません。{undistort}"
        )))
    elif record["distortion"]:
        warnings.append(("camera_distortion", (
            f"レンズのゆがみ係数 ({'、'.join(record['distortion'])}) は使いませ"
            f"ん。{noun}の端で、位置が合わなくなることがあります。気になる場合は、"
            f"{undistort}"
        )))

    return warnings


def camera_findings(
    record: Optional[dict], noun: str, keep: str
) -> list[tuple[str, str, str, list]]:
    """
    組にしたカメラの位置の気付きを返す関数

    Parameters
    ----------
    record: Optional[dict]
        読み込みの記録 (Data.source の cameras. 無ければ None)
    noun: str
        件の呼び方 (画像)
    keep: str
        値のある行だけを残す案内 (列の名前を {column} で受け取る)

    Returns
    ----------
    found: list[tuple[str, str, str, list]]
        重さ, コード, 文, 列の組 (カメラの位置が無ければ空)
    """
    if record is None:
        return []
    if "error" in record:
        found = [("warning", "camera_unused", (
            f"カメラの位置を{noun}と組にできませんでした。{record['error']}"
        ), [])]
        return found
    columns = record["columns"]
    found = [("info", "cameras", camera_message(record, noun), columns)]
    found += [("warning", code, message, columns)
              for code, message in camera_warnings(record, noun, keep)]
    rest = [*record["others"], *(f"項目 {key}" for key in record["unused"])]
    if rest:
        shown = "、".join(rest[:SHOWN_REST])
        more = f" など {len(rest):,} 個" * (len(rest) > SHOWN_REST)
        found.append(("info", "camera_rest", (
            f"カメラの位置と一緒にある {shown}{more} は使っていません。"
        ), []))

    return found


def check_camera_frame(frame: pd.DataFrame, recipe: dict) -> None:
    """
    カメラの焦点距離と主点を使うのに, 写真の端を切り抜く前処理をかけていないか
    を確かめる関数

    Parameters
    ----------
    frame: pd.DataFrame
        書き出す件の, 読み込みの表の行 (width と height の列)
    recipe: dict
        読み込んだレシピ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        切り抜くか余白を足すので, 焦点距離と主点が合わなくなる場合
    """
    steps = recipe.get("item_steps") or []
    lens = any(item.get("column") == LENS
               for item in recipe.get("materials") or [])
    last = "pretrained_image_processor"
    if not lens or not steps or steps[-1]["op"] != last or not (
        {"width", "height"} <= {*frame.columns}
    ):
        return

    # 前の手順で大きさをそろえていなければ, 一番細長い写真で確かめる
    sizes = [(int(step["width"]), int(step["height"])) for step in steps
             if step["op"] == "resize"]
    if not sizes:
        shapes = frame[["width", "height"]].dropna().drop_duplicates()
        sizes = sorted(
            ((int(wide), int(high)) for wide, high in shapes.to_numpy()),
            key=lambda size: max(size) / min(size)
        )
    if not sizes or keeps_frame(steps[-1], *sizes[-1]):
        return
    width, height = sizes[-1]
    square = min(width, height)
    way = (
        f"その前に{quoted_step('resize')}を置き、幅と高さを同じ数にしてください。"
        "写真の全体が残ります。" if keeps_frame(steps[-1], square, square) else
        f"この手順を外し、{quoted_step('resize')}で大きさをそろえてください。"
    )
    raise ValueError(
        f"{quoted_step(last)}は、{width} x {height} の写真の端を切り抜くか、余白"
        f"を足すので、焦点距離と主点 ({LENS}) が合わなくなります。{way}"
    )
