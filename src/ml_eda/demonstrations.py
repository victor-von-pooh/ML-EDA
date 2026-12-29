"""
ロボットの実演の記録 (LeRobot の形のフォルダ) の読み込みと分析

1 行が 1 時刻の表にする. 列は, 何番目の実演か, 実演の中の番号と時刻, 指示の文,
カメラごとの画像の場所, 状態, これからの行動. カメラがあれば画像のデータ
(1 台目が先頭の材料), 無ければ表のデータとして, 実演をまねて動きを学ぶ課題の
入口にする
"""
import json
import math
import re
from pathlib import Path
from typing import Any, NamedTuple, Optional, Union

import numpy as np
import pandas as pd

from ml_eda.data import Data
from ml_eda.filepairs import (
    MILLIMETER, NUMBERS_LIMIT, numbers_record, shown_number, shown_share
)
from ml_eda.frames import (
    DEPTH_BITS, DepthRange, cell_frame, import_av, video_frame, video_times
)
from ml_eda.loaders import Loader, points_outside, register_loader
from ml_eda.media import NUMBER_MODES, image_header, read_image
from ml_eda.names import OPTION_NAMES, PARAM_NAMES, quoted_step
from ml_eda.neighbors import NEIGHBOR_STEP

# 形の説明のファイル
INFO_FILE = "meta/info.json"

# 読める形のバージョン
VERSIONS = ("v2", "v3")

# 表の列の名前
EPISODE_COLUMN = "episode"
FRAME_COLUMN = "frame"
TIME_COLUMN = "timestamp"
TASK_COLUMN = "task"

# 画像の大きさと色の形式の列 (画像のフォルダの読み込みと同じ名前)
HEADER_COLUMNS = ("width", "height", "channels", "mode", "format")

# 記録の中の, 行を並べるための列 (使わない列として知らせない)
INDEX_FEATURES = ("episode_index", "frame_index", "timestamp", "index",
                  "task_index")

# 行動の後の結果の記録から, 表の列の名前. 報酬や成功から動き方を学ぶ課題で使う
OUTCOME_FEATURES = {"next.reward": "reward", "next.success": "success"}

# カメラの記録の型
CAMERA_TYPES = ("video", "image")

# 数として読む記録の型
NUMBER_TYPE = re.compile(r"(?:float|u?int)\d+|bool")

# 実演の終わりで, これからの行動が足りない行の扱い
END_MODES = {
    "repeat": "最後の行動を繰り返す",
    "drop": "その行を除く",
}

# 数を書いた画像を写真として読んだときに, 細かい違いが消えたとみなす明るさの種類の
# 数 (これより少ないとき. 8 ビットの写真の 256 種類の 4 分の 1)
COARSE_LEVELS = 64

# 画像ごとに最も大きい値を 255 に合わせると, 同じ値の明るさが画像によって変わったと
# みなす, 明るさの差 (0 から 255 のうち)
SHIFTED_LEVELS = 2

# カメラを使わないと書く値
NO_CAMERA = "none"

# 目標の写真の列の名前
GOAL_COLUMN = "camera_goal"

# 出す数 (歩数と行動の数の積) の上限. 列ごとに調べて書き出すので, これより
# 多いと分析と書き出しに時間がかかりすぎる
MAX_ACTIONS = 2000

# 記録の時刻と動画のコマの時刻が同じとみなす差 (行の間隔に対する割合)
CLOCK_SLACK = 0.25

# レシピの下書きの材料の名前
STATE_MATERIAL = "robot_state"
TASK_MATERIAL = "instruction"

# レシピの下書きで, 画像の短い辺をそろえる画素の数と, 辺の長さの刻み
SHORT_SIDE = 96
SIDE_STEP = 8

# レシピの下書きの, 検証用とテスト用の割合
VALID_RATIO = 0.15
TEST_RATIO = 0.15

# 書き出しの大きさを知らせる境目 (バイト)
LARGE_EXPORT = 10 * 1024 ** 3

# 分析の結果に載せる指示の文の数
LISTED_TASKS = 20

# 気付きの文に名前を挙げる列の数
LISTED_COLUMNS = 5


class Settings(NamedTuple):
    """
    読み込みの設定

    Attributes
    ----------
    chunk: int
        1 行の正解にまとめる行動の歩数
    end: str
        実演の終わりで行動が足りない行の扱い (END_MODES)
    every: int
        何行おきに使うか
    cameras: Optional[list[str]]
        使うカメラの名前 (None は全て, 空は使わない)
    goal: Optional[str]
        実演の最後の写真を, 目標の写真として各行に付けるカメラの名前 (None は付け
        ない)
    """
    chunk: int
    end: str
    every: int
    cameras: Optional[list[str]]
    goal: Optional[str]


class Layout(NamedTuple):
    """
    記録の列の使い方

    Attributes
    ----------
    states: dict[str, list[str]]
        状態の記録の名前から, 表の列の名前の並び
    actions: list[str]
        行動の 1 つずつの名前
    cameras: dict[str, str]
        表の列の名前から, 使うカメラの記録の名前
    outcomes: dict[str, str]
        行動の後の結果 (報酬と成功) の記録の名前から, 表の列の名前
    unused: list[str]
        使わない記録の名前
    goals: dict[str, str]
        目標の写真の列の名前から, その写真を撮ったカメラの列の名前 (付けなければ
        空)
    """
    states: dict[str, list[str]]
    actions: list[str]
    cameras: dict[str, str]
    outcomes: dict[str, str]
    unused: list[str]
    goals: dict[str, str]


class Record(NamedTuple):
    """
    1 行が 1 時刻の, 並べ替えた記録

    Attributes
    ----------
    index: pd.DataFrame
        実演の番号, 実演の中の番号, 時刻, 指示の番号, 行のある parquet の
        場所 (file) と, その中の行 (row)
    values: dict[str, np.ndarray]
        状態と行動と結果の記録の名前から (行, 数) の配列
    """
    index: pd.DataFrame
    values: dict[str, np.ndarray]


class Match(NamedTuple):
    """
    カメラの画像のファイル 1 つの, 行との合わせ方

    Attributes
    ----------
    kind: str
        same (時刻が合う), aligned (コマと行の数が同じなので順に合わせた),
        different (数が違うが時刻は合う), unmatched (どのコマがどの行か
        決められない), unreadable (開けない)
    file: str
        ファイルの場所
    rows: int
        このファイルの画像を使う行の数
    lost: int
        そのうち, 画像の無い行の数
    frames: int = 0
        動画のコマの数
    start: float = 0.0
        動画の初めのコマの時刻
    fps: float = 0.0
        動画の 1 秒のコマの数
    """
    kind: str
    file: str
    rows: int
    lost: int
    frames: int = 0
    start: float = 0.0
    fps: float = 0.0


class Camera(NamedTuple):
    """
    カメラ 1 台の, 行ごとの画像

    Attributes
    ----------
    frames: pd.DataFrame
        file (ファイルの場所) と place (画像を指す場所. 無ければ None)
    headers: dict[str, dict]
        ファイルの場所から, 幅, 高さ, 色の形式 (開けなければ幅が None)
    matches: list[Match]
        ファイルごとの, 行との合わせ方
    """
    frames: pd.DataFrame
    headers: dict[str, dict]
    matches: list[Match]


def sniff_demonstrations(path: Path) -> float:
    """
    LeRobot の形のフォルダとして読めるかの確率を返す関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    score: float
        確率
    """
    # 形の説明のファイルに, バージョンと記録の一覧があるか
    file = path / INFO_FILE
    if not path.is_dir() or not file.is_file():
        return 0.0
    info = json.loads(file.read_text(encoding="utf-8"))
    score = 1.0 if (
        isinstance(info, dict) and "codebase_version" in info
        and isinstance(info.get("features"), dict)
    ) else 0.0

    return score


def inside(root: Path, name: str) -> Path:
    """
    フォルダの中のファイルの場所を, 外を指さないことを確かめて返す関数

    Parameters
    ----------
    root: Path
        選んだフォルダ
    name: str
        フォルダからの場所

    Returns
    ----------
    file: Path
        ファイルの場所

    Raises
    ----------
    ValueError
        リンクをたどった先がフォルダの外の場合
    """
    file = root / name
    if points_outside(root, file):
        raise ValueError(
            f"{name} は、選んだフォルダの外を指しているので読みません。リンク"
            "ではなく、ファイルの中身ごとコピーしたフォルダを選び直してください。"
        )

    return file


def read_info(root: Path) -> dict:
    """
    形の説明 (meta/info.json) を読み, 読める形かを確かめる関数

    Parameters
    ----------
    root: Path
        選んだフォルダ

    Returns
    ----------
    info: dict
        形の説明

    Raises
    ----------
    ValueError
        説明が壊れている場合と, 読めないバージョンの場合
    """
    try:
        info = json.loads(inside(root, INFO_FILE).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"{INFO_FILE} を読めません。フォルダをダウンロードし直してください。"
        ) from error
    version = str(info.get("codebase_version", ""))
    if version.split(".")[0] not in VERSIONS:
        raise ValueError(
            f"LeRobot の形のバージョン {version} は読めません "
            f"({' と '.join(VERSIONS)} だけ)。LeRobot の変換の機能で v3 に"
            "変換してから、選び直してください。"
        )

    return info


def whole_number(name: str, value: Any) -> int:
    """
    読み込みの設定の値を, 1 以上の整数で読む関数 (画面からの文字も読む)

    Parameters
    ----------
    name: str
        設定の名前
    value: Any
        設定の値

    Returns
    ----------
    number: int
        設定の値

    Raises
    ----------
    ValueError
        1 以上の整数でない場合
    """
    text = str(value).strip()
    if not re.fullmatch(r"[0-9]+", text) or int(text) < 1:
        raise ValueError(
            f"読み込みの設定の「{OPTION_NAMES[name]}」は、1 以上の整数にして"
            f"ください: {text}"
        )
    number = int(text)

    return number


def read_settings(options: dict) -> Settings:
    """
    読み込みの設定を読む関数

    Parameters
    ----------
    options: dict
        chunk, episode_end, every, cameras (コンマ区切りの文字か並び), goal

    Returns
    ----------
    settings: Settings
        読み込みの設定

    Raises
    ----------
    ValueError
        使えない値の場合
    """
    end = str(options.get("episode_end", "repeat")).strip()
    if end not in END_MODES:
        listed = "、".join(f"{key} ({name})" for key, name in
                          END_MODES.items())
        raise ValueError(
            f"読み込みの設定の「{OPTION_NAMES['episode_end']}」は、{listed} の"
            f"どちらかにしてください: {end}"
        )

    # カメラは, 書かなければ全て
    given = options.get("cameras")
    names = given.split(",") if isinstance(given, str) else list(given or [])
    names = [str(name).strip() for name in names if str(name).strip()]
    cameras = None if not names else (
        [] if names == [NO_CAMERA] else names
    )
    goal = str(options.get("goal") or NO_CAMERA).strip()
    settings = Settings(
        chunk=whole_number("chunk", options.get("chunk", 1)), end=end,
        every=whole_number("every", options.get("every", 1)),
        cameras=cameras, goal=None if goal in ("", NO_CAMERA) else goal
    )

    return settings


def value_names(feature: dict) -> list[str]:
    """
    数の並びの記録の, 1 つずつの名前を返す関数

    Parameters
    ----------
    feature: dict
        形の説明の features の 1 つ (shape と names)

    Returns
    ----------
    names: list[str]
        名前の並び (付いていないか数が合わなければ, 0 からの番号)
    """
    # 名前は, 並びか, まとまりごとの並びの辞書 ({"motors": [...]})
    count, found = int(feature["shape"][0]), feature.get("names")
    if isinstance(found, dict):
        found = [name for part in found.values()
                 for name in (part if isinstance(part, list) else [part])]
    names = [str(name) for name in found or []]
    if len(names) != count or len(set(names)) != count:
        names = [str(index) for index in range(count)]

    return names


def unique_name(name: str, used: set) -> str:
    """
    使った名前と重ならない名前を返し, 使った名前に加える関数

    Parameters
    ----------
    name: str
        付けたい名前
    used: set
        使った名前 (小文字)

    Returns
    ----------
    chosen: str
        付けたい名前か, 後ろに番号を付けた名前
    """
    # 大文字と小文字だけが違う材料の名前は使えないので, 区別しない
    chosen, number = name, 2
    while chosen.lower() in used:
        chosen, number = f"{name}_{number}", number + 1
    used.add(chosen.lower())

    return chosen


def is_depth(feature: dict) -> bool:
    """
    カメラの記録が, 色でなく深度かを返す関数

    Parameters
    ----------
    feature: dict
        形の説明の features の 1 つ

    Returns
    ----------
    depth: bool
        深度なら True
    """
    details = camera_details(feature)
    depth = bool(details.get("video.is_depth_map")
                 or details.get("is_depth_map"))

    return depth


def camera_details(feature: dict) -> dict:
    """
    カメラの記録の説明を, 1 つの辞書にまとめる関数

    Parameters
    ----------
    feature: dict
        形の説明の features の 1 つ

    Returns
    ----------
    details: dict
        記録の説明と, その中の動画の説明 (バージョンによって場所が違う)
    """
    details = {**feature, **(feature.get("video_info") or {}),
               **(feature.get("info") or {})}

    return details


def recorded_range(feature: dict) -> Optional[DepthRange]:
    """
    深度の動画の番号を, 距離に戻すための値を返す関数

    Parameters
    ----------
    feature: dict
        形の説明の features の 1 つ

    Returns
    ----------
    depth: Optional[DepthRange]
        距離に戻すための値 (LeRobot の 12 ビットの深度の動画でないか, 値が書いてい
        なければ None)
    """
    details = camera_details(feature)
    log = bool(details.get("video.use_log", True))
    found = [details.get(f"video.{name}")
             for name in ("depth_min", "depth_max", "shift")]
    if found[2] is None and not log:
        found[2] = 0.0
    if not str(details.get("video.pix_fmt")).endswith(f"{DEPTH_BITS}le") or (
        not all(isinstance(value, (int, float)) for value in found)
    ):
        return None
    low, high, shift = map(float, found)
    depth = DepthRange(low, high, shift, log) if low < high and (
        low + shift > 0 or not log
    ) else None

    return depth


def is_camera(feature: dict) -> bool:
    """
    記録が, 使えるカメラかを返す関数

    Parameters
    ----------
    feature: dict
        形の説明の features の 1 つ

    Returns
    ----------
    camera: bool
        写真か, 距離に戻せる深度なら True
    """
    kind = feature.get("dtype")
    camera = kind in CAMERA_TYPES and (
        kind == "image" or not is_depth(feature)
        or recorded_range(feature) is not None
    )

    return camera


def is_vector(feature: dict) -> bool:
    """
    記録が, 表の列に分けられる 1 列の数の並びかを返す関数

    Parameters
    ----------
    feature: dict
        形の説明の features の 1 つ

    Returns
    ----------
    vector: bool
        数の並びなら True (2 次元より大きい並びは False)
    """
    shape = feature.get("shape")
    vector = NUMBER_TYPE.fullmatch(str(feature.get("dtype"))) is not None and (
        isinstance(shape, (list, tuple)) and len(shape) == 1
    )

    return vector


def plan_layout(info: dict, settings: Settings) -> Layout:
    """
    記録の一覧から, 状態, 行動, カメラに使う列を決める関数

    Parameters
    ----------
    info: dict
        形の説明
    settings: Settings
        読み込みの設定

    Returns
    ----------
    layout: Layout
        記録の列の使い方

    Raises
    ----------
    ValueError
        行動の記録が無い場合, 選んだカメラが無い場合と, カメラも状態も無い
        場合
    """
    features = info["features"]
    if not is_vector(features.get("action") or {}):
        raise ValueError(
            "行動の記録 (action) が無いか、数の並びではありません。実演をまねて"
            "学ぶには、時刻ごとの行動の記録が必要です。"
        )
    used = {EPISODE_COLUMN, FRAME_COLUMN, TIME_COLUMN, TASK_COLUMN,
            *HEADER_COLUMNS}
    states: dict[str, list[str]] = {}
    outcomes: dict[str, str] = {}
    found: dict[str, str] = {}
    unused: list[str] = []
    for key, feature in features.items():
        short = key.removeprefix("observation.")
        if key in (*INDEX_FEATURES, "action"):
            continue
        if key != short and is_vector(feature):
            names = value_names(feature)
            # 1 つだけの数は, 記録の名前だけで分かる
            states[key] = [
                unique_name(short if len(names) == 1 else f"{short}_{name}",
                            used)
                for name in names
            ]
        elif key in OUTCOME_FEATURES and is_vector(feature) and (
            feature["shape"][0] == 1
        ):
            outcomes[key] = unique_name(OUTCOME_FEATURES[key], used)
        elif is_camera(feature):
            word = re.sub(r"[^A-Za-z0-9_]+", "_",
                          short.removeprefix("images."))
            found[unique_name(f"camera_{word}", used)] = key
        else:
            unused.append(key)
    cameras = pick_cameras(found, settings.cameras)
    unused += [key for column, key in found.items() if column not in cameras]
    if not cameras and not states:
        raise ValueError(
            "使うカメラも状態の記録 (observation.state など) も無いので、行動を"
            f"決める材料がありません。読み込みの設定の「{OPTION_NAMES['cameras']}」"
            "を見直してください。"
        )
    goals = {} if settings.goal is None else {
        unique_name(GOAL_COLUMN, used): pick_goal(cameras, settings.goal)
    }
    layout = Layout(states=states, actions=value_names(features["action"]),
                    cameras=cameras, outcomes=outcomes, unused=unused,
                    goals=goals)

    return layout


def pick_cameras(
    found: dict[str, str], wanted: Optional[list[str]]
) -> dict[str, str]:
    """
    選んだカメラだけを, 選んだ順に返す関数

    Parameters
    ----------
    found: dict[str, str]
        表の列の名前から, カメラの記録の名前
    wanted: Optional[list[str]]
        使うカメラの名前 (None は全て, 空は使わない)

    Returns
    ----------
    cameras: dict[str, str]
        表の列の名前から, 使うカメラの記録の名前

    Raises
    ----------
    ValueError
        選んだカメラが無い場合
    """
    if wanted is None:
        return found
    known = camera_words(found)
    missing = [name for name in wanted if name not in known]
    if missing:
        listed = "、".join(key.split(".")[-1] for key in found.values())
        raise ValueError(
            f"カメラ {'、'.join(missing)} がありません。読み込みの設定の"
            f"「{OPTION_NAMES['cameras']}」は、"
            f"{listed or '(カメラの記録が無い)'} から選んでください。"
        )
    cameras = {known[name]: found[known[name]] for name in wanted}

    return cameras


def camera_words(cameras: dict[str, str]) -> dict[str, str]:
    """
    読み込みの設定に書けるカメラの名前から, 表の列の名前を引く辞書を作る関数

    Parameters
    ----------
    cameras: dict[str, str]
        表の列の名前から, カメラの記録の名前

    Returns
    ----------
    words: dict[str, str]
        記録の名前, その最後の部分, 表の列の名前のどれからも, 表の列の名前
    """
    words = {
        name: column for column, key in cameras.items()
        for name in (key, key.split(".")[-1], column)
    }

    return words


def pick_goal(cameras: dict[str, str], wanted: str) -> str:
    """
    目標の写真を撮ったカメラの, 表の列の名前を返す関数

    Parameters
    ----------
    cameras: dict[str, str]
        表の列の名前から, 使うカメラの記録の名前
    wanted: str
        読み込みの設定に書いたカメラの名前

    Returns
    ----------
    column: str
        表の列の名前

    Raises
    ----------
    ValueError
        使うカメラの中に無い場合
    """
    words = camera_words(cameras)
    if wanted not in words:
        listed = "、".join(key.split(".")[-1] for key in cameras.values())
        raise ValueError(
            f"カメラ {wanted} は、使うカメラの中にありません。読み込みの設定の"
            f"「{OPTION_NAMES['goal']}」は、"
            f"{listed or '(使うカメラが無い)'} から選んでください。"
        )
    column = words[wanted]

    return column


def read_table(root: Path, name: str, columns: list[str]) -> Any:
    """
    フォルダの中の parquet から, 決まった列を読む関数

    Parameters
    ----------
    root: Path
        選んだフォルダ
    name: str
        parquet の場所 (フォルダから)
    columns: list[str]
        読む列 (無い列は飛ばす)

    Returns
    ----------
    table: Any
        pyarrow の表

    Raises
    ----------
    ImportError
        pyarrow が無い場合
    ValueError
        parquet として読めない場合
    """
    try:
        import pyarrow
        from pyarrow import parquet
    except ImportError as error:
        raise ImportError(
            "ロボットの実演を読むには pyarrow が必要です (pip install pyarrow)。"
        ) from error
    file = inside(root, name)
    try:
        # 画像の列は大きいので, 使う列だけの読み込み
        with parquet.ParquetFile(file) as opened:
            known = opened.schema_arrow.names
            table = opened.read([key for key in columns if key in known])
    except (pyarrow.ArrowException, OSError) as error:
        raise ValueError(
            f"{name} を読めません。ダウンロードが途中で止まったか、ファイルが"
            "壊れています。フォルダをダウンロードし直してください。"
        ) from error

    return table


def number_array(table: Any, key: str, count: int, file: str) -> np.ndarray:
    """
    数の並びの列を, (行, 数) の配列にする関数

    Parameters
    ----------
    table: Any
        pyarrow の表
    key: str
        記録の名前
    count: int
        1 行の数の個数
    file: str
        エラーに書くファイルの場所

    Returns
    ----------
    array: np.ndarray
        (行, 数) の配列

    Raises
    ----------
    ValueError
        列が無いか, 個数が説明と違う場合
    """
    import pyarrow

    if key in table.column_names:
        column = table.column(key).combine_chunks()
        if not pyarrow.types.is_primitive(column.type):
            column = column.flatten()
        array = column.to_numpy(zero_copy_only=False)
        # 標準化などの手順が真偽値を受け取らないので, 0 と 1 にする
        array = array.astype(np.float32) if array.dtype == bool else array
        if array.dtype != object and array.size == len(table) * count:
            return array.reshape(len(table), count)
    raise ValueError(
        f"{file} の {key} が、{INFO_FILE} に書いた形 ({count} 個の数) と"
        "合いません。"
    )


def read_record(root: Path, info: dict, layout: Layout) -> Record:
    """
    全ての parquet から, 状態と行動と結果を, 実演と時刻の順に読む関数

    画像の列は大きいので読まない (場所だけを持ち, 1 枚ずつ後で読む)

    Parameters
    ----------
    root: Path
        選んだフォルダ
    info: dict
        形の説明
    layout: Layout
        記録の列の使い方

    Returns
    ----------
    record: Record
        並べ替えた記録

    Raises
    ----------
    ValueError
        parquet が無いか, 読めない場合
    """
    files = sorted(
        file.relative_to(root).as_posix()
        for file in (root / "data").rglob("*.parquet")
    )
    if not files:
        raise ValueError(
            "data フォルダに parquet のファイルがありません。フォルダを"
            "ダウンロードし直してください。"
        )
    counts = {key: int(info["features"][key]["shape"][0])
              for key in (*layout.states, "action", *layout.outcomes)}
    parts, arrays = [], {key: [] for key in counts}
    for file in files:
        table = read_table(root, file, [*INDEX_FEATURES, *counts])
        parts.append(pd.DataFrame({
            **{key: number_array(table, key, 1, file)[:, 0]
               for key in INDEX_FEATURES[:3]},
            "task_index": number_array(table, "task_index", 1, file)[:, 0]
            if "task_index" in table.column_names else -1,
            "file": file, "row": np.arange(len(table)),
        }))
        for key, count in counts.items():
            arrays[key].append(number_array(table, key, count, file))
    index = pd.concat(parts, ignore_index=True)
    order = np.lexsort((index["frame_index"], index["episode_index"]))
    record = Record(
        index=index.iloc[order].reset_index(drop=True),
        values={key: np.concatenate(found)[order]
                for key, found in arrays.items()}
    )

    return record


def blank_infinite(
    values: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    測れなかった行の無限大を, 欠けた値に直す関数

    無限大のままだと欠損として数えられず, 欠損の手順で除くことも埋めることもで
    きないため

    Parameters
    ----------
    values: dict[str, np.ndarray]
        記録の名前から, (行, 数) の値

    Returns
    ----------
    blanked: dict[str, np.ndarray]
        無限大を NaN にした値 (無限大の無い記録は, 整数の型も含めて元のまま)
    infinite: dict[str, np.ndarray]
        記録の名前から, 無限大だった場所
    """
    infinite = {key: np.isinf(array) for key, array in values.items()}
    blanked = {
        key: np.where(infinite[key], np.nan, array).astype(array.dtype)
        if infinite[key].any() else array
        for key, array in values.items()
    }

    return blanked, infinite


def read_tasks(root: Path) -> dict[int, str]:
    """
    指示の番号から, 指示の文への辞書を読む関数

    Parameters
    ----------
    root: Path
        選んだフォルダ

    Returns
    ----------
    tasks: dict[int, str]
        指示の文 (一覧のファイルが無ければ空)

    Raises
    ----------
    ValueError
        一覧が壊れている場合
    """
    # v3 は parquet (文が行の名前か列 task にある), v2 は 1 行 1 件の JSON
    if (root / "meta/tasks.parquet").is_file():
        table = read_table(
            root, "meta/tasks.parquet",
            ["task_index", "task", "__index_level_0__"]
        ).to_pandas().reset_index()
        texts = next((name for name in table.columns
                      if table[name].map(type).eq(str).all()), None)
        tasks = {} if texts is None else dict(zip(
            table["task_index"].astype(int), table[texts].astype(str)
        ))
        return tasks
    file = root / "meta/tasks.jsonl"
    if not file.is_file():
        return {}
    lines = inside(root, "meta/tasks.jsonl").read_text(encoding="utf-8")
    try:
        items = [json.loads(line) for line in lines.splitlines()
                 if line.strip()]
        tasks = {int(item["task_index"]): str(item["task"]) for item in items}
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(
            "meta/tasks.jsonl を読めません。フォルダをダウンロードし直して"
            "ください。"
        ) from error

    return tasks


def video_places(
    root: Path, info: dict, key: str, episodes: list[int]
) -> dict[int, tuple[str, float]]:
    """
    実演ごとの, 動画の場所と, 動画の中で実演が始まる秒を返す関数

    Parameters
    ----------
    root: Path
        選んだフォルダ
    info: dict
        形の説明
    key: str
        カメラの記録の名前
    episodes: list[int]
        実演の番号

    Returns
    ----------
    places: dict[int, tuple[str, float]]
        実演の番号から, 動画の場所 (フォルダから) と始まる秒

    Raises
    ----------
    ValueError
        動画の場所の書き方を読めない場合
    """
    # v3 は 1 つの動画に実演を続けて入れるので, 実演の一覧に場所と始まりが
    # ある. v2 は 1 本ずつの動画なので, 実演の番号から決まる
    size = int(info.get("chunks_size") or 1000)
    rows = {number: {"episode_chunk": number // size, "start": 0.0}
            for number in episodes}
    fields = {"chunk_index": int, "file_index": int, "from_timestamp": float}
    try:
        for file in sorted((root / "meta/episodes").rglob("*.parquet")):
            table = read_table(root, file.relative_to(root).as_posix(), [
                "episode_index",
                *(f"videos/{key}/{field}" for field in fields)
            ]).to_pandas()
            table = table[table["episode_index"].isin(list(rows))]
            for row in table.to_dict("records"):
                found = {field: kind(row[f"videos/{key}/{field}"])
                         for field, kind in fields.items()}
                if math.isnan(found["from_timestamp"]):
                    raise ValueError("from_timestamp")
                rows[int(row["episode_index"])].update(
                    found, start=found["from_timestamp"]
                )
        places = {
            number: (str(info["video_path"]).format(
                video_key=key, episode_index=number, **row
            ), row["start"])
            for number, row in rows.items()
        }
    except (KeyError, IndexError, ValueError, TypeError,
            AttributeError) as error:
        raise ValueError(
            f"カメラ {key} の動画の場所と、動画の中で実演が始まる時刻が、meta "
            "フォルダの説明から分かりません。フォルダをダウンロードし直して"
            "ください。"
        ) from error

    return places


def match_frames(
    times: np.ndarray, shown: np.ndarray, fps: float
) -> tuple[str, np.ndarray]:
    """
    記録の行ごとに, 同じ時刻のコマを選ぶ関数

    LeRobot は, 実演の始まり + 行の時刻と同じ時刻のコマを使い, 動画の時刻は
    0 秒から数える. 合わない動画で近くのコマを使うと, 違う時刻の画像で学ぶ
    ことになるので, 合わせ方が決まる場合だけ合わせ, 他は画像が無いとする

    Parameters
    ----------
    times: np.ndarray
        行の時刻 (動画の初めを 0 とした秒. 小さい順)
    shown: np.ndarray
        動画のコマの時刻 (小さい順)
    fps: float
        記録の 1 秒の行の数

    Returns
    ----------
    result: tuple[str, np.ndarray]
        合わせ方 (Match の kind) と, 行ごとのコマの時刻 (無ければ NaN)
    """
    none = np.full(len(times), np.nan)
    if not len(shown) or (np.diff(times) * fps < 1 - CLOCK_SLACK).any():
        return "unmatched", none

    # 1 行に 1 コマなら, 初めの時刻や fps が違っても順に合わせられる
    if len(shown) == len(times):
        same = np.abs(shown - times).max() * fps <= CLOCK_SLACK
        return "same" if same else "aligned", shown

    # 数が違えば, 時刻で選ぶ. 抜けたコマの行は, 隣のコマまで 1 行分より
    # 離れる. 半端に離れる行があれば, 初めの時刻か fps が違う
    right = np.clip(np.searchsorted(shown, times), 1, len(shown) - 1) if (
        len(shown) > 1
    ) else np.zeros(len(times), dtype=int)
    left = np.maximum(right - 1, 0)
    near = np.where(
        times - shown[left] <= shown[right] - times, shown[left], shown[right]
    )
    apart = np.abs(near - times) * fps
    if shown[0] * fps > CLOCK_SLACK or (
        (apart > CLOCK_SLACK) & (apart < 1 - CLOCK_SLACK)
    ).any():
        return "unmatched", none
    result = ("different", np.where(apart <= CLOCK_SLACK, near, np.nan))

    return result


def match_video(
    root: Path, file: str, times: pd.Series, fps: float
) -> tuple[Match, np.ndarray]:
    """
    動画 1 つのコマを, 記録の行に合わせる関数

    Parameters
    ----------
    root: Path
        選んだフォルダ
    file: str
        動画の場所 (フォルダから)
    times: pd.Series
        この動画を使う行の時刻 (動画の初めを 0 とした秒)
    fps: float
        記録の 1 秒の行の数

    Returns
    ----------
    result: tuple[Match, np.ndarray]
        合わせ方と, times と同じ並びのコマの時刻 (無ければ NaN)
    """
    path = root / file
    shown = video_times(path, path.stat().st_mtime_ns)
    order = np.argsort(times.to_numpy(), kind="stable")
    kind, chosen = match_frames(times.to_numpy()[order], shown, fps)
    seconds = np.empty(len(times))
    seconds[order] = chosen
    length = float(shown[-1] - shown[0]) if len(shown) > 1 else 0.0
    match = Match(
        kind, file, len(times), int(np.isnan(seconds).sum()), len(shown),
        round(float(shown[0]), 3) if len(shown) else 0.0,
        round((len(shown) - 1) / length, 3) if length else 0.0
    )

    return match, seconds


def read_camera(
    root: Path, info: dict, key: str, index: pd.DataFrame
) -> Camera:
    """
    行ごとの, カメラの画像を指す場所を作る関数

    ダウンロードしていない動画, 中身の無い動画, 記録と時刻の合わない動画に,
    書き出しの途中でなく読み込みで気付くため, ファイルごとに開いて確かめる

    Parameters
    ----------
    root: Path
        選んだフォルダ
    info: dict
        形の説明
    key: str
        カメラの記録の名前
    index: pd.DataFrame
        記録の行 (Record.index)

    Returns
    ----------
    camera: Camera
        カメラ 1 台の, 行ごとの画像

    Raises
    ----------
    ValueError
        動画の場所か, 1 秒の行の数が分からない場合
    """
    # 画像の列なら, 行のある parquet がそのまま画像のファイル
    feature = info["features"][key]
    video = feature["dtype"] == "video"
    depth = recorded_range(feature) if is_depth(feature) else None
    if video:
        numbers = index["episode_index"]
        places = video_places(root, info, key, numbers.unique().tolist())
        files = numbers.map(lambda number: places[number][0])
        times = numbers.map(lambda number: places[number][1]) + (
            index["timestamp"].astype(float)
        )
        fps = float(info.get("fps") or 0)
        if fps <= 0:
            raise ValueError(
                f"{INFO_FILE} に 1 秒の行の数 (fps) が無いので、動画のコマを"
                "行に合わせられません。フォルダをダウンロードし直してください。"
            )
    else:
        files = index["file"]
    place = pd.Series(None, index=index.index, dtype=object)
    headers, matches = {}, []
    for file, rows in files.groupby(files, sort=True).groups.items():
        inside(root, file)
        cells = None if video else [
            cell_frame(file, key, row) for row in index["row"][rows]
        ]
        headers[file] = image_header(
            root / (video_frame(file, 0.0, depth) if cells is None
                    else cells[0])
        )
        if headers[file]["width"] is None:
            matches.append(Match("unreadable", file, len(rows), len(rows)))
        elif cells is not None:
            place[rows] = cells
        else:
            match, seconds = match_video(root, file, times[rows], fps)
            matches.append(match)
            place[rows] = [
                None if math.isnan(second) else (
                    video_frame(file, second, depth)
                )
                for second in seconds
            ]
    camera = Camera(
        pd.DataFrame({"file": files, "place": place}), headers, matches
    )

    return camera


def depth_numbers(
    root: Path, feature: dict, places: pd.Series
) -> Optional[dict]:
    """
    深度のカメラの, 数の範囲と単位と, 測れなかった所の印を調べる関数

    Parameters
    ----------
    root: Path
        選んだフォルダ
    feature: dict
        形の説明の features の 1 つ
    places: pd.Series
        行ごとの, 画像を指す場所 (1 行以上)

    Returns
    ----------
    record: Optional[dict]
        組にした深度の画像と同じ記録 (filepairs.numbers_record) に, unit (単位が
        記録に書いてあれば recorded, LeRobot の決まりで決めたなら assumed) を足し
        たもの. 深度のカメラでないか, 8 ビットの写真にした深度なら None (写真とし
        て使う)
    """
    mode = image_header(root / places.iloc[0])["mode"] or ""
    if not is_depth(feature) or not mode.startswith(NUMBER_MODES):
        return None

    # LeRobot の決まりでは, 整数の画像はミリメートル, 小数の画像はメートル. 動画の
    # 番号は, 記録に書いてあるメートルの範囲から, ミリメートルに戻して読む
    video = feature["dtype"] == "video"
    scale = MILLIMETER if video or not mode.startswith("F") else None
    chosen = places.iloc[::max(len(places) // NUMBERS_LIMIT, 1)]
    record = {
        **numbers_record(root, dict.fromkeys(chosen, mode),
                         dict.fromkeys(chosen, ("", scale)), depth=True),
        "unit": "recorded" if video else "assumed",
    }

    return record


def last_places(places: pd.Series, episode: pd.Series) -> np.ndarray:
    """
    行ごとに, 同じ実演の最後の画像を指す場所を返す関数

    画像は写さず, 最後の行と同じ場所を指す

    Parameters
    ----------
    places: pd.Series
        行ごとの, 画像を指す場所 (無ければ None)
    episode: pd.Series
        行ごとの, 実演の番号

    Returns
    ----------
    lasts: np.ndarray
        行ごとの場所 (最後の行に画像が無ければ, 画像のある一番後ろの行の場所.
        画像の無い実演は None)
    """
    lasts = places.groupby(episode).transform("last").to_numpy()

    return lasts


def ahead_actions(
    actions: np.ndarray, last: np.ndarray, chunk: int
) -> np.ndarray:
    """
    行ごとに, 今から chunk 歩の行動を並べる関数

    Parameters
    ----------
    actions: np.ndarray
        (行, 数) の行動
    last: np.ndarray
        行ごとの, 同じ実演の最後の行の位置
    chunk: int
        まとめる歩数

    Returns
    ----------
    ahead: np.ndarray
        (行, 歩数 × 数) の行動. 実演の終わりを越える歩は最後の行動
    """
    # 次の実演の行動が混ざらないように, 実演の最後の行で止める
    steps = np.arange(len(actions))[:, None] + np.arange(chunk)[None, :]
    ahead = actions[np.minimum(steps, last[:, None])]
    ahead = ahead.reshape(len(actions), -1)

    return ahead


def action_columns(names: list[str], chunk: int) -> list[str]:
    """
    正解の列の名前を, 歩数, 行動の順に返す関数

    Parameters
    ----------
    names: list[str]
        行動の 1 つずつの名前
    chunk: int
        まとめる歩数

    Returns
    ----------
    columns: list[str]
        列の名前 (まとめるときは, 今を 0 とした歩の番号を入れる)
    """
    columns = [f"action_{name}" for name in names] if chunk == 1 else [
        f"action_{step}_{name}" for step in range(chunk) for name in names
    ]

    return columns


def check_chunk(settings: Settings, names: list[str]) -> None:
    """
    1 行に出す行動の数が, 扱える数に収まるかを確かめる関数

    Parameters
    ----------
    settings: Settings
        読み込みの設定
    names: list[str]
        行動の 1 つずつの名前

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        多すぎる場合
    """
    if settings.chunk * len(names) > MAX_ACTIONS:
        raise ValueError(
            f"1 歩の行動が {len(names)} 個なので、{settings.chunk} 歩をまとめると "
            f"{settings.chunk * len(names)} 個になり、扱える {MAX_ACTIONS} 個を"
            f"超えます。読み込みの設定の「{OPTION_NAMES['chunk']}」を "
            f"{MAX_ACTIONS // len(names)} 以下にしてください。"
        )


def load_demonstrations(path: Path, **options: Any) -> Data:
    """
    LeRobot の形のフォルダを, 1 行 1 時刻のデータとして読み込む関数

    Parameters
    ----------
    path: Path
        フォルダ
    **options: Any
        chunk (1 行の正解にまとめる行動の歩数. 既定 1), episode_end
        (実演の終わりで行動が足りない行の扱い. repeat か drop. 既定
        repeat), every (何行おきに使うか. 既定 1), cameras (使うカメラ.
        コンマ区切り. 既定は全て, none は使わない), goal (実演の最後の写真を,
        目標の写真として各行に付けるカメラ. 既定は none で付けない)

    Returns
    ----------
    data: Data
        カメラがあれば画像 (1 台目が中身), 無ければ表のデータ. source の
        demonstrations に, 実演の数, 行動の並びなどの記録を残す

    Raises
    ----------
    ImportError
        pyarrow が無い場合と, 動画のカメラを使うのに PyAV が無い場合
    ValueError
        読めない形の場合と, 設定が合わない場合
    """
    # 記録の一覧と設定から, 使う列を決める
    root = path.absolute()
    info = read_info(root)
    settings = read_settings(options)
    layout = plan_layout(info, settings)
    check_chunk(settings, layout.actions)
    if any(info["features"][key]["dtype"] == "video"
           for key in layout.cameras.values()):
        check_video_reader()

    # 状態と行動. 実演の長さは, 行を減らす前に数える
    record = read_record(root, info, layout)
    values, infinite = blank_infinite(record.values)
    episode = record.index["episode_index"]
    place = episode.groupby(episode).cumcount().to_numpy()
    length = episode.groupby(episode).transform("size").to_numpy()
    last = np.arange(len(episode)) - place + length - 1

    # 画像の場所. どれかのカメラの画像が無い行は, 書き出しが途中で止まらない
    # ように除く. 行動は行を除く前の記録から並べるので, 除いた行の行動も入る
    cameras = {column: read_camera(root, info, key, record.index)
               for column, key in layout.cameras.items()}
    lost = np.zeros(len(episode), dtype=bool)
    for camera in cameras.values():
        lost |= camera.frames["place"].isna().to_numpy()
    videos = sum_matches([match for camera in cameras.values()
                          for match in camera.matches])
    keep = ~lost & (place % settings.every == 0)
    if settings.end == "drop":
        keep &= place + settings.chunk <= length
    if not keep.any():
        raise ValueError(empty_reason(
            lost_reason(videos, info.get("fps")) if lost.all() else "",
            settings
        ))

    # 1 行 1 時刻の表
    tasks = read_tasks(root)
    table = {
        EPISODE_COLUMN: episode.to_numpy()[keep],
        FRAME_COLUMN: record.index["frame_index"].to_numpy()[keep],
        TIME_COLUMN: record.index["timestamp"].to_numpy()[keep],
    }
    if tasks:
        table[TASK_COLUMN] = record.index["task_index"].map(
            tasks
        ).to_numpy()[keep]
    for column in layout.cameras:
        table[column] = cameras[column].frames["place"].to_numpy()[keep]
    for column, camera in layout.goals.items():
        table[column] = last_places(
            cameras[camera].frames["place"], episode
        )[keep]
    main = next(iter(layout.cameras), None)
    if main is not None:
        files, headers = cameras[main].frames["file"][keep], (
            cameras[main].headers
        )
        table.update({
            name: files.map(lambda file: headers[file][name]).to_numpy()
            for name in HEADER_COLUMNS
        })
    depths = {column: depth_numbers(root, info["features"][key], pd.Series(
        table[column]
    )) for column, key in layout.cameras.items()}
    depths |= {column: depths[camera]
               for column, camera in layout.goals.items()}
    targets = action_columns(layout.actions, settings.chunk)
    frame = pd.concat([
        pd.DataFrame(table),
        *(pd.DataFrame(values[key][keep], columns=columns)
          for key, columns in layout.states.items()),
        pd.DataFrame(
            ahead_actions(values["action"], last, settings.chunk)[keep],
            columns=targets
        ),
        pd.DataFrame({column: values[key][keep, 0]
                      for key, column in layout.outcomes.items()})
    ], axis=1)

    # 画像は, 使うときに 1 枚ずつ読む
    data = Data(
        kind="table" if main is None else "image", frame=frame,
        roles={} if main is None else {"path": main},
        item_loader=None if main is None else (
            lambda i: read_image(root / frame[main].iloc[i])
        )
    )
    lengths = episode.value_counts()

    # 無限大を直した列. まとめた行動では, どの歩の列にも同じ値が入る
    columns = {**layout.states, "action": targets, **{
        key: [column] for key, column in layout.outcomes.items()
    }}
    marks = {key: np.resize(infinite[key].any(axis=0), len(names))
             for key, names in columns.items()}
    data.source = {
        "root": str(root), "modified": last_change(root),
        "demonstrations": {
            "version": str(info["codebase_version"]),
            "fps": info.get("fps"),
            "episodes": int(frame[EPISODE_COLUMN].nunique()),
            "length": {"min": int(lengths.min()),
                       "median": float(lengths.median()),
                       "max": int(lengths.max())},
            "cameras": [*layout.cameras, *layout.goals],
            "goals": layout.goals,
            "depths": {column: found for column, found in depths.items()
                       if found is not None},
            "state": [name for names in layout.states.values()
                      for name in names],
            "action": {"names": layout.actions, "steps": settings.chunk},
            "outcomes": list(layout.outcomes.values()),
            "episode_end": settings.end, "every": settings.every,
            "unused": layout.unused,
            "missing": {"rows": int(lost.sum()),
                        "episodes": int(episode[lost].nunique())},
            "infinite": {
                "rows": int(np.any([found.any(axis=1)
                                    for found in infinite.values()],
                                   axis=0).sum()),
                "columns": [name for key, names in columns.items()
                            for name, mark in zip(names, marks[key]) if mark],
            },
            "videos": videos,
        },
    }

    return data


def check_video_reader() -> None:
    """
    動画のカメラを読めるかを, 読み込みの初めに確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None

    Raises
    ----------
    ImportError
        PyAV が無い場合 (入れ方と, 動画を使わない進め方を案内)
    """
    try:
        import_av()
    except ImportError as error:
        raise ImportError(
            f"カメラの{error}動画を使わずに状態だけで進めるなら、読み込みの設定の"
            f"「{OPTION_NAMES['cameras']}」に {NO_CAMERA} と書いてください。"
        ) from error


def sum_matches(matches: list[Match]) -> dict[str, dict]:
    """
    時刻の合わない画像のファイルを, 合わせ方ごとにまとめる関数

    Parameters
    ----------
    matches: list[Match]
        全てのカメラの, ファイルごとの合わせ方

    Returns
    ----------
    videos: dict[str, dict]
        合わせ方 (Match の kind. same は除く) から, files (ファイルの数),
        lost (画像の無い行の数), example (画像の無い行が最も多い 1 つ)
    """
    videos: dict[str, dict] = {}
    for match in sorted(matches, key=lambda match: -match.lost):
        if match.kind == "same":
            continue
        found = videos.setdefault(match.kind, {
            "files": 0, "lost": 0, "example": {
                key: value for key, value in match._asdict().items()
                if key not in ("kind", "lost")
            },
        })
        found["files"] += 1
        found["lost"] += match.lost

    return videos


def lost_reason(videos: dict[str, dict], fps: Any) -> str:
    """
    画像の無い行がある理由の文を返す関数

    Parameters
    ----------
    videos: dict[str, dict]
        合わせ方ごとの, 時刻の合わない画像のファイル (sum_matches)
    fps: Any
        記録の 1 秒の行の数

    Returns
    ----------
    reason: str
        理由の文 (画像の無い行が無ければ空)
    """
    texts = {
        "unreadable": "画像のファイルが無いか、壊れていて開けません (例: "
                      "{file})。",
        "unmatched": "動画のコマの時刻が記録と合わず、どのコマがどの行か"
                     "決められません (例: {file} は {start} 秒から {fps} fps で "
                     "{frames} コマ、記録は 0 秒から {rate} fps で {rows} 行)。",
        "different": "動画が記録より短いか、途中のコマが抜けています (例: "
                     "{file} は {frames} コマ、記録は {rows} 行)。",
    }
    reason = "".join(
        text.format(rate=fps, **videos[kind]["example"])
        for kind, text in texts.items()
        if kind in videos and videos[kind]["lost"]
    )

    return reason


def empty_reason(lost: str, settings: Settings) -> str:
    """
    使える行が 1 つも無い理由と, 直し方を返す関数

    Parameters
    ----------
    lost: str
        どの行にも画像が無いときの, その理由 (画像のある行があれば空)
    settings: Settings
        読み込みの設定

    Returns
    ----------
    reason: str
        理由と直し方の文
    """
    if lost:
        reason = (
            f"カメラの画像のある行がありません。{lost}フォルダをダウンロード"
            "し直すか、動画を作り直してください。読み込みの設定の"
            f"「{OPTION_NAMES['cameras']}」で、使うカメラを選び直すこともでき"
            "ます。"
        )
    else:
        reason = (
            f"まとめる {settings.chunk} 歩の行動がそろう行がありません。"
            f"読み込みの設定の「{OPTION_NAMES['chunk']}」を小さくするか、"
            f"「{OPTION_NAMES['episode_end']}」を repeat にしてください。"
        )

    return reason


def last_change(root: Path) -> float:
    """
    記録のファイルのうち, 最も新しい更新の時刻を返す関数

    フォルダの更新の時刻は, 中のファイルを書き直しても変わらないため

    Parameters
    ----------
    root: Path
        選んだフォルダ

    Returns
    ----------
    modified: float
        更新の時刻
    """
    modified = max(
        file.stat().st_mtime for name in ("meta", "data", "videos")
        for file in (root / name).rglob("*") if file.is_file()
    )

    return modified


def draft_size(width: int, height: int) -> tuple[int, int]:
    """
    レシピの下書きの, 画像の大きさを返す関数

    Parameters
    ----------
    width: int
        元の幅
    height: int
        元の高さ

    Returns
    ----------
    size: tuple[int, int]
        短い辺を SHORT_SIDE にそろえた幅と高さ (小さい画像は元のまま)
    """
    short = min(width, height)
    if short <= SHORT_SIDE:
        return width, height
    sides = [max(round(side * SHORT_SIDE / short / SIDE_STEP), 1) * SIDE_STEP
             for side in (width, height)]
    size = (sides[0], sides[1])

    return size


def camera_steps(data: Data, column: str) -> list[dict]:
    """
    レシピの下書きの, カメラの画像の手順を返す関数

    Parameters
    ----------
    data: Data
        実演のデータ
    column: str
        カメラの列

    Returns
    ----------
    steps: list[dict]
        写真なら, 大きさと色の形式をそろえ, 画素の値を正規化する手順. 深度なら,
        測れなかった所を埋めたメートルの距離にし, 平均で縮める手順
    """
    header = image_header(
        Path(data.source["root"]) / data.frame[column].iloc[0]
    )
    width, height = draft_size(header["width"], header["height"])
    size = {"op": "resize", "width": width, "height": height}
    depth = data.source["demonstrations"]["depths"].get(column)
    steps: list[dict] = [size, {"op": "rgb"}, {"op": "normalize"}] if (
        depth is None
    ) else [
        {"op": "raw_values", **{
            key: depth[key] for key in ("scale", "missing")
            if depth[key] is not None
        }, "fill": "near"},
        {**size, "method": "mean"}
    ]

    return steps


def draft_ratios(episodes: pd.Series) -> dict[str, float]:
    """
    レシピの下書きの, 検証用とテスト用の割合を返す関数

    Parameters
    ----------
    episodes: pd.Series
        行ごとの実演の番号

    Returns
    ----------
    ratios: dict[str, float]
        valid と test の割合. 実演が少ないときは, 1 本が収まる割合まで
        増やす (実演を 2 つの分割に分けないので, 収まらないと 0 件になる)
    """
    longest = episodes.value_counts().max() / len(episodes)
    needed = math.ceil(longest * 100) / 100
    ratios = {"valid": VALID_RATIO, "test": TEST_RATIO}
    if needed > VALID_RATIO and needed * 2 < 1:
        ratios = {"valid": needed, "test": needed}
    elif needed * 2 >= 1 > needed:
        ratios = {"valid": needed, "test": 0.0}

    return ratios


def demonstration_recipe(data: Data, seed: int = 0) -> dict:
    """
    カメラと状態から, これからの行動を出す課題のレシピの下書きを返す関数

    Parameters
    ----------
    data: Data
        実演のデータ
    seed: int = 0
        分割と, 指示の文の区切り方を比べる乱数のシード

    Returns
    ----------
    recipe: dict
        分割は実演ごと (同じ実演の行は隣どうしでほとんど同じなので, 学習用と
        検証用に分かれると良く見えすぎる)
    """
    from ml_eda.textunits import compare_tokenizers

    record = data.source["demonstrations"]
    recipe: dict[str, Any] = {
        "task": "regression", "targets": action_columns(
            record["action"]["names"], record["action"]["steps"]
        ), "steps": [], "split": {
            "method": "group", "column": EPISODE_COLUMN,
            **draft_ratios(data.frame[EPISODE_COLUMN]), "seed": seed,
        },
    }
    materials: list[dict] = []
    if record["cameras"]:
        first, *others = record["cameras"]
        recipe["item_steps"] = camera_steps(data, first)
        if record["state"]:
            materials.append({"name": STATE_MATERIAL, "kind": "table",
                              "columns": list(record["state"])})
        materials += [
            {"name": name, "kind": "image", "column": name,
             "item_steps": camera_steps(data, name)} for name in others
        ]
    else:
        # 表では, 残した列が全て学習に使う列になる
        kept = {*record["state"], *recipe["targets"]}
        recipe["steps"].append({"op": "drop_columns", "columns": [
            name for name in data.frame.columns
            if name not in kept and name != TASK_COLUMN
        ]})
    if record["state"]:
        recipe["steps"].append(
            {"op": "standardize", "columns": list(record["state"])}
        )

    # 指示が 1 種類なら, どの行も同じ値なので材料にしない
    texts = data.frame[TASK_COLUMN].dropna().unique().tolist() if (
        TASK_COLUMN in data.frame.columns
    ) else []
    if len(texts) > 1:
        step = compare_tokenizers(texts, seed)["recommended"]
        materials.append({"name": TASK_MATERIAL, "kind": "text",
                          "column": TASK_COLUMN, "item_steps": [step]})
    elif not record["cameras"] and TASK_COLUMN in data.frame.columns:
        recipe["steps"][0]["columns"].append(TASK_COLUMN)
    if materials:
        recipe["materials"] = materials

    return recipe


def export_bytes(rows: int, recipe: dict) -> int:
    """
    下書きのとおりに書き出したときの, 画像の配列の大きさを返す関数

    Parameters
    ----------
    rows: int
        行の数
    recipe: dict
        レシピの下書き

    Returns
    ----------
    size: int
        バイト数 (画素は 3 チャンネルの 4 バイトの小数. 深度は 1 チャンネル)
    """
    steps = [recipe.get("item_steps") or [], *(
        item["item_steps"] for item in recipe.get("materials") or []
        if item["kind"] == "image"
    )]
    size = sum(
        rows * (3 if {"op": "rgb"} in found else 1) * 4
        * step["width"] * step["height"]
        for found in steps for step in found if step["op"] == "resize"
    )

    return size


def video_findings(record: dict) -> list[dict]:
    """
    画像の無い行と, 動画と記録の時刻の違いの気付きを返す関数

    Parameters
    ----------
    record: dict
        読み込みの記録 (source の demonstrations)

    Returns
    ----------
    findings: list[dict]
        気付きの並び (全ての時刻が合えば空)
    """
    from ml_eda.profile import finding

    findings, videos = [], record["videos"]
    columns = list(record["cameras"])
    if record["missing"]["rows"]:
        findings.append(finding(
            "warning", "missing_frames",
            f"カメラの画像の無い行が {record['missing']['rows']} 行 (実演 "
            f"{record['missing']['episodes']} 本) あり、除きました。"
            f"{lost_reason(videos, record['fps'])}使うなら、フォルダを"
            "ダウンロードし直すか、動画を作り直してから、選び直してください。",
            columns
        ))
    check = "画像と状態が合っているかを、画像を見て確認してください。"
    if "aligned" in videos:
        example = videos["aligned"]["example"]
        findings.append(finding(
            "warning", "video_times",
            f"コマの時刻が記録と違う動画が {videos['aligned']['files']} 個"
            f"あります (例: {example['file']} は {example['start']} 秒から "
            f"{example['fps']} fps、記録は 0 秒から {record['fps']} fps)。コマの"
            "数と行の数が同じなので、先頭から 1 コマずつ順に合わせました。"
            f"{check}", columns
        ))
    if "different" in videos:
        example = videos["different"]["example"]
        findings.append(finding(
            "warning", "video_counts",
            "コマの数が記録の行の数と違う動画が "
            f"{videos['different']['files']} 個あります (例: {example['file']} "
            f"は {example['frames']} コマ、記録は {example['rows']} 行)。時刻が"
            "同じコマを使いました。録画のときに抜けたコマの分だけ時刻を詰めた"
            f"動画では、画像が状態より先に進みます。{check}", columns
        ))

    return findings


def camera_numbers(root: Path, places: pd.Series) -> Optional[dict]:
    """
    1 色の 16 ビットか 32 ビットの画像のカメラで, 数の範囲と, 写真として読んだ明る
    さを調べる関数

    Parameters
    ----------
    root: Path
        元のフォルダ
    places: pd.Series
        行ごとの, 画像の場所 (1 行以上)

    Returns
    ----------
    record: Optional[dict]
        seen (調べた画像の数), least と most (0 でない値の最小と最大), values
        (値の種類の数), levels (写真として読んだ明るさの種類の数), tops (画像ご
        とに 255 に合わせた値の最小と最大. 16 ビットは, どの画像も同じ幅で縮める
        ので None). ほかの形式の画像か, 読める画像が無ければ None
    """
    mode = image_header(root / places.iloc[0])["mode"] or ""
    if not mode.startswith(NUMBER_MODES):
        return None
    step = max(len(places) // NUMBERS_LIMIT, 1)
    values, levels, tops = [], [], []
    for place in places.iloc[::step][:NUMBERS_LIMIT]:
        try:
            image = read_image(root / place)
        except Exception:
            # 途中で切れた画像は, 書き出すときに理由と一緒に伝える
            continue
        numbers = getattr(image, "numbers", None)
        if numbers is not None:
            found = np.unique(numbers[np.isfinite(numbers)])
            values.append(found)
            levels.append(np.unique(image))
            tops.append(max(float(found.max(initial=0)), 1.0))
    if not values:
        return None
    joined = np.unique(np.concatenate(values))
    given = joined[joined != 0]
    record = {
        "seen": len(values),
        "least": float(given.min()) if len(given) else 0.0,
        "most": float(given.max()) if len(given) else 0.0,
        "values": len(joined),
        "levels": len(np.unique(np.concatenate(levels))),
        "tops": None if mode.startswith("I;16") else (min(tops), max(tops)),
    }

    return record


def number_findings(data: Data) -> list[dict]:
    """
    数を書いた画像を写真として読むと, 値の違いが消えるか, 画像ごとに明るさが変わ
    るカメラの気付きを返す関数

    深度の印のあるカメラは元の数で使う (camera_steps) ので, 印の無いものだけが当た
    る

    Parameters
    ----------
    data: Data
        実演のデータ

    Returns
    ----------
    findings: list[dict]
        気付きの並び (カメラごとに 1 つまで)
    """
    from ml_eda.profile import finding

    # 目標の写真は, 撮ったカメラの写真と同じもの
    findings, demos = [], data.source["demonstrations"]
    for name in demos["cameras"]:
        known = name in demos["goals"] or name in demos["depths"]
        record = None if known else camera_numbers(
            Path(data.source["root"]), data.frame[name]
        )
        if record is None:
            continue
        tops, levels = record["tops"], record["levels"]
        if tops is None and levels < min(COARSE_LEVELS, record["values"]):
            told = (
                "0 から 65,535 を 0 から 255 に縮めます。257 より小さい違いは、"
                f"ほとんど消えます。調べた {record['seen']} 枚では、0 でない値は "
                f"{shown_number(record['least'])} から "
                f"{shown_number(record['most'])} で、{record['values']:,} 種類の"
                f"値が {levels} 種類の明るさになりました。"
            )
        elif tops is not None and (
            255 * (1 - tops[0] / tops[1]) >= SHIFTED_LEVELS
        ):
            told = (
                "画像ごとに、最も大きい値を 255 に合わせます。調べた "
                f"{record['seen']} 枚では、最も大きい値が "
                f"{shown_number(tops[0])} から {shown_number(tops[1])} まで違う"
                "ので、同じ値でも、画像によって違う明るさになります。"
            )
        else:
            continue
        findings.append(finding(
            "warning", "camera_numbers",
            f"{name} は、1 色の 16 ビットか 32 ビットの画像です。写真として読む"
            f"ので、{told}深度のカメラなら、{INFO_FILE} にあるこのカメラの info "
            "に \"is_depth_map\": true を書き足すと、測った距離のまま使います。深"
            "度でなく、値の違いを使う画像なら、使う範囲を 0 から 255 に伸ばした "
            "8 ビットの画像で記録し直してください。学習した後に渡す画像も、同じ範"
            "囲で伸ばします。使わないカメラなら、読み込みの設定の「"
            f"{OPTION_NAMES['cameras']}」から外してください。", [name]
        ))

    return findings


def depth_findings(record: dict) -> list[dict]:
    """
    深度のカメラの数の範囲と単位と, 測れなかった所の扱いの気付きを返す関数

    Parameters
    ----------
    record: dict
        読み込みの記録 (source の demonstrations)

    Returns
    ----------
    findings: list[dict]
        気付きの並び (深度のカメラが無ければ空)
    """
    from ml_eda.profile import finding

    findings = []
    for name, numbers in record["depths"].items():
        if name in record["goals"]:
            continue
        scale, known = numbers["scale"], numbers["unit"] == "recorded"
        lost = numbers["zeros"] + (numbers["marks"] if numbers["missing"]
                                   else 0)
        unit = "" if known else (
            "単位は記録に書いていないので、LeRobot の決まりどおり、"
            + ("整数の画像はミリメートルとみなし、0.001 を掛けます。" if scale
               else "小数の画像はメートルとみなします。")
            + f"距離が合わなければ、{quoted_step('raw_values')}の「"
            f"{PARAM_NAMES['scale']}」を直してください。"
        )
        findings.append(finding(
            "info" if known else "warning", "depth_camera",
            f"{name} は、深度のカメラです。測った距離をメートルで使います (調べ"
            f"た {numbers['seen']} 枚では {numbers['least'] * (scale or 1):.2f}"
            f" から {numbers['most'] * (scale or 1):.2f} m)。{unit}" + (
                f"画素の約 {shown_share(lost)} % は測れていないので、周りの測れ"
                "た値で埋めます。" if lost else
                "測れなかった画素があれば、周りの測れた値で埋めます。"
            ) + "画像を縮めるときは、測れた画素だけを平均します。", [name]
        ))

    return findings


def goal_findings(record: dict) -> list[dict]:
    """
    目標の写真の列が何の写真で, 使うときに何を渡すかの気付きを返す関数

    Parameters
    ----------
    record: dict
        読み込みの記録 (source の demonstrations)

    Returns
    ----------
    findings: list[dict]
        気付きの並び (目標の写真を付けていなければ空)
    """
    from ml_eda.profile import finding

    findings = [
        finding(
            "info", "goal_pictures",
            f"{name} には、1 回の実演の最後の {camera} の写真を、目標の写真とし"
            "て、その実演の全ての行に付けました。学習した後に使うときは、ロボット"
            "が目標の動作を終えた姿の写真を渡してください。最後が成功で終わってい"
            "ない実演があると、間違った目標を学びます。その実演は、記録から外して"
            "ください。",
            [name]
        ) for name, camera in record["goals"].items()
    ]

    return findings


def describe_demonstrations(data: Data, seed: int = 0) -> dict:
    """
    ロボットの実演の分析と気付きを求める関数 (profile の demonstrations)

    Parameters
    ----------
    data: Data
        実演のデータ
    seed: int = 0
        乱数のシード

    Returns
    ----------
    result: dict
        読み込みの記録 (episodes, length, fps, cameras, state, action など)
        に, tasks (指示の文と実演の数. 多い順), recommended (レシピの
        下書き), export_bytes (下書きで書き出す画像の配列の大きさ),
        findings (気付き) を足したもの
    """
    from ml_eda.profile import finding

    record = data.source["demonstrations"]
    recipe = demonstration_recipe(data, seed)
    size = export_bytes(len(data.frame), recipe)
    counts = data.frame.groupby(TASK_COLUMN)[EPISODE_COLUMN].nunique(
    ).sort_values(ascending=False, kind="stable") if (
        TASK_COLUMN in data.frame.columns
    ) else pd.Series(dtype=int)
    findings = [*video_findings(record), *number_findings(data),
                *depth_findings(record), *goal_findings(record)]
    if record["infinite"]["rows"]:
        columns = record["infinite"]["columns"]
        named = "、".join(columns[:LISTED_COLUMNS]) + (
            f" など {len(columns)} 列" if len(columns) > LISTED_COLUMNS else ""
        )
        # 測れなかった状態を補完すると, 間違った今の状態と, 正しい次の状態の組が
        # でき, 動きの学習が悪くなる
        findings.append(finding(
            "warning", "infinite_values",
            f"無限大の値がある行が {record['infinite']['rows']} 行あり、欠けた"
            f"値に直しました (列: {named})。{quoted_step('drop_missing')}の手順"
            "で除いてください。値を埋めると、その行の状態と次の行の状態が合わな"
            f"くなります。{quoted_step(NEIGHBOR_STEP)}の手順を使うなら、除く手順"
            "はその後に置きます。先に除くと、離れた行が続いているように見えます"
            "。", columns
        ))
    if record["unused"]:
        findings.append(finding(
            "info", "unused_features",
            f"次の記録は使っていません: {'、'.join(record['unused'])}。",
            []
        ))
    if size > LARGE_EXPORT:
        findings.append(finding(
            "warning", "large_export",
            f"下書きのとおりに書き出すと、画像だけで約 {size / 1024 ** 3:.0f} "
            "GB になります。隣の時刻の画像はほとんど同じなので、読み込みの設定の"
            f"「{OPTION_NAMES['every']}」を大きくすると、情報をあまり減らさずに"
            "小さくできます。", list(record["cameras"])
        ))
    result = {
        **record,
        "tasks": [{"task": str(text), "episodes": int(count)}
                  for text, count in counts.head(LISTED_TASKS).items()],
        "recommended": recipe, "export_bytes": size, "findings": findings,
    }

    return result


def split_episodes(
    data: Data, rows: Union[np.ndarray, list], splits: pd.Series
) -> int:
    """
    行が複数の分割に分かれた実演の数を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    rows: Union[np.ndarray, list]
        元の行の位置
    splits: pd.Series
        行ごとの分割の名前 (rows と同じ並び)

    Returns
    ----------
    count: int
        実演の数 (実演のデータでなければ 0)
    """
    if not data.source.get("demonstrations"):
        return 0
    episodes = data.frame[EPISODE_COLUMN].iloc[rows].to_numpy()
    count = int((splits.groupby(episodes).nunique() > 1).sum())

    return count


register_loader(Loader(
    "lerobot", "image", (), sniff_demonstrations, load_demonstrations,
    {"chunk": "今の時刻から何歩先までの行動を、まとめて 1 回で出すか (既定 1。"
              "8 から 50 ほどにすると、動きが滑らかにつながりやすい)",
     "episode_end": "実演の終わりで、まとめる行動が足りない行の扱い (repeat は"
                    "最後の行動を繰り返す、drop はその行を除く。既定 repeat。"
                    "行動が速度や差分のときは、繰り返すと動き続ける正解に"
                    "なるので drop が合う)",
     "every": "何行おきに使うか (既定 1。隣の時刻はほとんど同じなので、大きく"
              "すると書き出しと学習が軽くなる。まとめる行動は元の間隔のまま)",
     "cameras": "使うカメラの名前 (コンマ区切り。既定は全て。none は使わない)",
     "goal": "1 回の実演の最後の写真を、目標の写真として、その実演の全ての行に"
             "付けるカメラの名前 (既定は none で付けない。今の写真だけでは目標が"
             "分からない作業で使う。学習した後は、ロボットが目標の動作を終えた姿"
             "の写真を渡す)"},
    "ロボットの実演の記録 (meta/info.json のある LeRobot のフォルダ。pyarrow と"
    " Pillow が必要。カメラが動画のときは PyAV も必要)"
))
