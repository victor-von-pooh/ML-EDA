"""
入力データを 2 つ以上持つデータセット (1 件に画像と文, 画像と表の列など)

先頭の入力データは, 読み込みの種類 (Data.kind) の中身で, 今までと同じ場所
(<分割>_items.npy か features) に書く. 足す入力データはレシピの materials に書き,
中身は <分割>_<名前>_items.npy, 表の列は features に書く
"""
import re
import struct
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from ml_eda.coarsen import COARSE_STEP, coarse_step
from ml_eda.data import Data
from ml_eda.frames import frame_file
from ml_eda.itemprep import (
    PRETRAINED_STEPS, apply_steps, audio_notes, check_item_steps,
    cut_text_note, grayscale, image_shape_notes, rgb, run_item_steps, to_array,
    unaligned_image
)
from ml_eda.names import quoted_step
from ml_eda.pointvalues import is_point_values, last_axis, picked_values
from ml_eda.profile import SAMPLE_ROWS, association, leak_findings
from ml_eda.written import made_columns

# 入力データを 2 つ以上持つデータセットの形のバージョン (バージョン 1 に materials を
# 足した形. 入力データを知らない読む側が, 足した入力データを見落とさずに止まるように)
MATERIALS_FORMAT_VERSION = 4

# 先頭の入力データの名前 (入力データが 1 つのときのモデルの入力の名前と同じ)
MAIN_MATERIAL = "x"

# 入力データの名前に使えない名前と, その理由 (推論パッケージの入力の出どころ source の
# 値と, 正解の配列のファイル <分割>_target_items.npy に使う名前)
RESERVED_NAMES = {
    **dict.fromkeys(
        ("features", "items", "state", "time"), "推論で別の意味に使う名前"
    ),
    "target": "正解のファイルに使う名前",
}

# 中身を表の列の値から読む入力データの種類 (文は値がそのまま中身, 画像, 音声, 数値の
# 配列, 点群は値がファイルの場所)
CONTENT_KINDS = ("text", "image", "audio", "array", "pointcloud")

# align を書いた入力データに, 先頭の入力データと同じ値でかける, 大きさをそろえる手順 (色の
# 形式は, 白黒の画像からカラーの画像を出す課題があるのでそろえない)
ALIGNED_STEPS = {
    "image": ("resize",),
    "audio": ("resample", "mix_channels", "fix_length"),
}

# 書き出しの前に点の数を確かめる, 点群の入力データのファイルの数の上限 (点の数は, ファイル
# を全て読まないと分からないため)
NOTED_CLOUDS = 200

# 足す入力データを持てるタスク
MATERIAL_TASKS = ("classification", "regression", "forecasting", "none")

# 入力データの名前 (モデルの入力とファイルの名前に使う)
NAME_FORM = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def check_materials(recipe: dict) -> None:
    """
    レシピの足す入力データ (materials) の形を確かめる関数

    Parameters
    ----------
    recipe: dict
        レシピ (task と materials を読む)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        並びでない, 名前が使えないか重なる, 種類に要る項目が無い場合と,
        タスクが足す入力データを持てない場合
    """
    materials = recipe.get("materials")
    if materials is None:
        return
    if not isinstance(materials, list) or not all(
        isinstance(item, dict) for item in materials
    ):
        raise ValueError("materials は入力データの並び (リスト) にしてください。")
    if materials and recipe["task"] not in MATERIAL_TASKS:
        raise ValueError(
            f"タスク {recipe['task']} では入力データを足せません "
            f"({'、'.join(MATERIAL_TASKS)} だけ)。"
        )
    names = [MAIN_MATERIAL]
    for item in materials:
        name, kind = item.get("name"), item.get("kind")
        if not isinstance(name, str) or not NAME_FORM.fullmatch(name):
            raise ValueError(
                f"入力データの名前は英字で始まる英数字と _ にしてください: {name}"
            )
        # 大文字と小文字を区別しない PC では, 小文字にして同じ名前は同じ
        # ファイルになる
        lower = name.lower()
        if lower in RESERVED_NAMES:
            raise ValueError(
                f"入力データの名前に {name} は使えません ({RESERVED_NAMES[lower]})。"
            )
        if lower in names:
            raise ValueError(
                f"入力データの名前 {name} が重なっています (大文字と小文字は区別しま"
                f"せん。先頭の入力データの名前は {MAIN_MATERIAL} です)。"
            )
        names.append(lower)
        if kind == "table":
            columns = item.get("columns")
            if not isinstance(columns, list) or not columns or (
                item.get("item_steps")
            ):
                raise ValueError(
                    f"表の入力データ {name} には、使う列 (columns) を 1 つ以上書いて"
                    "ください (前処理は steps に書きます)。"
                )
            continue
        if kind not in CONTENT_KINDS:
            raise ValueError(
                f"入力データ {name} の種類 {kind} はまだ足せません "
                f"(table、{'、'.join(CONTENT_KINDS)} だけ)。"
            )
        if not isinstance(item.get("column"), str):
            raise ValueError(f"入力データ {name} の中身の列 (column) を書いてください。")
        if not isinstance(item.get("align", False), bool):
            raise ValueError(
                f"入力データ {name} の align は true か false にしてください: "
                f"{item['align']}"
            )
        item.setdefault("item_steps", [])
        check_item_steps(item["item_steps"], kind)
        if coarse_step(item["item_steps"]) is not None:
            raise ValueError(
                f"入力データ {name} には{quoted_step(COARSE_STEP)}を使えません。先頭の"
                "入力データの数値の配列だけで使えます。"
            )
    if sum(item["kind"] == "table" for item in materials) > 1:
        raise ValueError(
            "表の入力データは 1 つにまとめてください (列は columns に並べます)。"
        )


def align_materials(kind: str, recipe: dict) -> None:
    """
    align を書いた入力データに, 先頭の入力データの大きさをそろえる手順を足す関数

    ぼけた画像ときれいな画像のような組で, 片方の大きさだけを変えたまま書き
    出さないため

    Parameters
    ----------
    kind: str
        先頭の入力データの種類
    recipe: dict
        レシピ (materials の item_steps を書き換える. 書き出したレシピをもう一度
        渡しても, 手順は重ならない)

    Returns
    ----------
    None
    """
    # 元の数の縮め方は, 元の数にする手順を置いた入力データだけのもの
    shared = [
        {name: value for name, value in step.items()
         if step["op"] != "resize" or name != "method"}
        for step in recipe.get("item_steps") or []
        if step["op"] in ALIGNED_STEPS.get(kind, ())
    ]
    ops = {step["op"] for step in shared}
    for material in recipe.get("materials") or []:
        if material.get("align") and material["kind"] == kind:
            material["item_steps"] = [dict(step) for step in shared] + [
                step for step in material["item_steps"]
                if step["op"] not in ops
            ]


def table_material(materials: list) -> list[str]:
    """
    足す入力データのうち, 表の入力データに選んだ元の列を返す関数

    Parameters
    ----------
    materials: list
        レシピの materials

    Returns
    ----------
    columns: list[str]
        元の列の名前 (表の入力データが無ければ空)
    """
    columns = [str(name) for item in materials if item["kind"] == "table"
               for name in item["columns"]]

    return columns


def check_answers(materials: list, answers: set) -> None:
    """
    正解の列を, 文や画像の入力データに選んでいないことを確かめる関数

    Parameters
    ----------
    materials: list
        レシピの materials
    answers: set
        正解の列の名前

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        正解の列を選んだ場合
    """
    for item in materials:
        if item["kind"] != "table" and item["column"] in answers:
            raise ValueError(
                f"入力データ {item['name']} の列 {item['column']} は正解の列なので"
                "選べません (答えを見て予測することになるため)。"
            )


def column_origins(steps: list) -> dict[str, str]:
    """
    表の手順が作った列の名前から, 元の表の列の名前を返す関数

    Parameters
    ----------
    steps: list
        当てはめた値を含む表の手順

    Returns
    ----------
    origins: dict[str, str]
        作った列 (ワンホットの列など) の名前から元の表の列の名前
    """
    # 作った列からさらに作った列も, 元の表の列までたどる
    origins: dict[str, str] = {}
    for spec in steps:
        for made, source in made_columns(spec).items():
            origins[made] = origins.get(source, source)

    return origins


def chosen_features(
    names: list[str], steps: list, columns: list[str], known: set,
    answers: set
) -> list[str]:
    """
    前処理の後の列から, 選んだ元の列に由来するものを返す関数

    Parameters
    ----------
    names: list[str]
        前処理の後の列のうち, 役割 (目的の列など) の無い列
    steps: list
        当てはめた値を含む表の手順
    columns: list[str]
        表の入力データに選んだ元の列
    known: set
        元の表の列の名前
    answers: set
        正解の列の名前

    Returns
    ----------
    features: list[str]
        選んだ列と, その列から手順が作った列 (ワンホットの列など)

    Raises
    ----------
    ValueError
        選んだ列のうち, 返す列に 1 つも届かない列がある場合
    """
    origins = column_origins(steps)
    features = [name for name in names if origins.get(name, name) in columns]
    reached = {origins.get(name, name) for name in features}
    reasons = [
        lost_reason(name, origins, known, answers)
        for name in columns if name not in reached
    ]
    if reasons:
        raise ValueError(f"表の入力データに使えない列があります。{''.join(reasons)}")

    return features


def lost_reason(
    name: str, origins: dict[str, str], known: set, answers: set
) -> str:
    """
    表の入力データに選んだ列が, 学習に使う列に届かない理由を返す関数

    Parameters
    ----------
    name: str
        選んだ列
    origins: dict[str, str]
        手順が作った列の名前から元の表の列の名前
    known: set
        元の表の列の名前
    answers: set
        正解の列の名前

    Returns
    ----------
    reason: str
        理由と, 分かるときは直し方の文
    """
    source = origins.get(name, name)
    if name in answers:
        reason = f"{name} は正解の列です。"
    elif source != name:
        reason = (
            f"{name} は手順で作った列なので、元の列を選んでください ({source})。"
        )
    elif name not in known:
        reason = f"{name} はデータにありません。"
    else:
        reason = (
            f"{name} は前処理の後に残っていないか、id や時刻などの役割が"
            "あります。"
        )

    return reason


def leaking_columns(
    frame: pd.DataFrame, features: list[str], steps: list, answers: list[str],
    task: str
) -> list[dict]:
    """
    表の入力データに選んだ列のうち, 正解とほぼ同じ情報を持つ列の気付きを返す関数

    画像などのデータの分析は表の列を学習に使わないものとして調べないので,
    足した列を選んだ後に, 表のデータの分析と同じ決まりで調べる

    Parameters
    ----------
    frame: pd.DataFrame
        前処理の後の表
    features: list[str]
        学習に使う列
    steps: list
        当てはめた値を含む表の手順
    answers: list[str]
        正解の列
    task: str
        レシピのタスク

    Returns
    ----------
    findings: list[dict]
        元の列と正解の列の組ごとの, target_leak の気付き
    """
    if task == "none":
        return []
    kind = "classification" if task == "classification" else "regression"
    if len(frame) > SAMPLE_ROWS:
        frame = frame.sample(SAMPLE_ROWS, random_state=0)
    origins = column_origins(steps)
    findings = []
    for target in answers:
        # 1 つの列から作った列は, 最も強いものだけを見る. 正解の過去の値は
        # 予測のときに手に入るので調べない
        strengths: dict[str, float] = {}
        for name in features:
            source = origins.get(name, name)
            if source in answers or not (
                pd.api.types.is_numeric_dtype(frame[name])
            ):
                continue
            value = association(frame[name], "numeric", frame[target], kind)
            strengths[source] = max(strengths.get(source, 0.0), value or 0.0)
        findings += leak_findings([
            {"column": name, "strength": value}
            for name, value in strengths.items()
        ], target)

    return findings


def read_material(material: dict, value: Any, root: Any = None) -> Any:
    """
    入力データの 1 件の中身を, 表の列の値から読む関数

    Parameters
    ----------
    material: dict
        入力データ (kind を読む. 数値の配列では, fitted (lengths の fit_materials) があ
        れば, その長さにそろえる)
    value: Any
        入力データの列 (column) の値. 文は中身そのもの, 画像, 音声, 数値の配列, 点群は
        ファイルの場所
    root: Any = None
        ファイルの場所の起点 (外を指す場所は読まない)

    Returns
    ----------
    item: Any
        手順をかける前の中身

    Raises
    ----------
    ValueError
        ファイルの場所が欠損の場合, 起点が分からない場合, 起点の外を指す場合と,
        数値の配列に使えない値がある場合
    """
    if material["kind"] == "text":
        return "" if pd.isna(value) else str(value)

    # 画像, 音声, 数値の配列, 点群は, 学習のときと同じ読み方で
    from ml_eda.arrayprep import fit_length
    from ml_eda.audio import read_audio
    from ml_eda.loaders import check_inside
    from ml_eda.media import read_cloud, read_image
    from ml_eda.paired import is_written, read_paired

    if not isinstance(value, (str, Path)):
        raise ValueError(f"入力データ {material['name']} のファイルの場所がありません。")
    if material["kind"] == "array" and is_written(value):
        item = fit_length(read_paired(Path(), str(value)),
                          material.get("fitted"))
        return item
    if root is None:
        raise ValueError(
            f"入力データ {material['name']} のファイルを探す場所が分かりません。"
        )
    if material["kind"] == "array":
        item = fit_length(read_paired(root, str(value)),
                          material.get("fitted"))
        return item
    place = root / value
    check_inside(root, frame_file(place), str(value))
    readers = {"audio": read_audio, "pointcloud": read_cloud}
    item = readers.get(material["kind"], read_image)(place)

    return item


def material_root(source: dict) -> Optional[Path]:
    """
    入力データのファイルの場所の起点を返す関数

    Parameters
    ----------
    source: dict
        読み込みの記録 (Data.source)

    Returns
    ----------
    root: Optional[Path]
        読み込んだフォルダ. 表のファイルなら, そのファイルのあるフォルダ
        (場所の記録が無ければ None)
    """
    place = source.get("root") or source.get("path")
    root = None if place is None else Path(place)
    if root is not None and root.is_file():
        root = root.parent

    return root


def described_well(info: dict) -> bool:
    """
    データセットの説明が, 入力データの並びを 2 つ以上持つかを返す関数

    Parameters
    ----------
    info: dict
        データセットの説明 (dataset.yaml)

    Returns
    ----------
    well: bool
        名前と種類を持つ入力データが 2 つ以上並んでいるか
    """
    found = info.get("materials")
    well = isinstance(found, list) and len(found) > 1 and all(
        isinstance(item, dict) and {"name", "kind"} <= set(item)
        for item in found
    )

    return well


def material_reader(
    data: Data, material: dict, steps: Optional[list] = None
) -> Callable[[int], Any]:
    """
    足す入力データの中身を, 元のデータの位置で読む関数を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ (入力データの列を持つ)
    material: dict
        レシピの materials の 1 つ
    steps: Optional[list] = None
        先頭の入力データの手順 (item_steps). 点ごとの値は, 点群の手順が選ぶ点の分だけを読
        む

    Returns
    ----------
    read: Callable[[int], Any]
        位置から中身を読む関数

    Raises
    ----------
    ValueError
        入力データの列がデータに無い場合
    """
    column = material["column"]
    if column not in data.frame.columns:
        raise ValueError(
            f"入力データ {material['name']} の列 {column} がデータにありません。"
        )
    values, root = data.frame[column], material_root(data.source)
    places = data.frame.get(data.roles.get("path", ""))
    if is_point_values(material):
        return lambda index: read_values(data, material, index, steps)

    return lambda index: read_row(
        material, values.iloc[index], root,
        None if places is None else places.iloc[index]
    )


def read_row(material: dict, value: Any, root: Any, item: Any = None) -> Any:
    """
    書き出しで入力データの 1 件の中身を読み, 読めなければ, どの値かを添えて
    止まる関数

    Parameters
    ----------
    material: dict
        入力データ
    value: Any
        入力データの列の値
    root: Any
        ファイルの場所の起点
    item: Any = None
        その行の件の場所 (数値の配列のエラーの文に書く. 表のデータなら None)

    Returns
    ----------
    content: Any
        手順をかける前の中身

    Raises
    ----------
    ValueError
        読めない場合 (外部のライブラリが出す英語の文と手元の場所は入れない)
    """
    from ml_eda.loaders import error_reason

    column, step = material["column"], quoted_step("filter_rows")
    try:
        content = read_material(material, value, root)
    except Exception as error:
        if pd.api.types.is_scalar(value) and (
            pd.isna(value) or not str(value).strip()
        ):
            raise ValueError(
                f"列 {column} に空の行があります。{step}で、値のある行だけを"
                "残してください。"
            ) from error
        reason = error_reason(error).rstrip("。")
        if material["kind"] == "array":
            from ml_eda.paired import shown_place

            owner = f"列 {column}" if item is None else item
            raise ValueError(
                f"{owner} の配列 ({shown_place(str(value))}) を使えません。"
                f"{reason}。値を直して保存し直すか、{step}でその行を除いて"
                "ください。"
            ) from error
        raise ValueError(
            f"列 {column} の値 {value} の中身を読めません ({reason})。"
            f"ファイルを直すか、{step}でその行を除いてください。"
        ) from error

    return content


def read_values(
    data: Data, material: dict, index: int, steps: Optional[list]
) -> np.ndarray:
    """
    点ごとの値の 1 件を読み, 点群の手順が選んだ点の分を返す関数

    Parameters
    ----------
    data: Data
        点群のデータ
    material: dict
        入力データ
    index: int
        元のデータの位置
    steps: Optional[list]
        点群の手順

    Returns
    ----------
    picked: np.ndarray
        (値の数, 選んだ点の数) の配列

    Raises
    ----------
    ValueError
        読めないか, 値の数が点の数と違う場合
    """
    value = data.frame[material["column"]].iloc[index]
    item = data.frame[data.roles["path"]].iloc[index]
    values = read_row(material, value, material_root(data.source), item)
    try:
        picked = picked_values(values, data.load_item(index), steps)
    except ValueError as error:
        raise ValueError(f"{item} と {value} の組: {error}") from error

    return picked


def material_notes(data: Data, recipe: dict, rows: list[int]) -> list[str]:
    """
    足した文が空の件と, 足した画像の大きさと色の形式や, 足した音声の長さや, 足した
    点群の点の数などがそろわず書き出しで失敗しそうなことを挙げる関数 (先頭の入力データの
    注意と同じ決まり)

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        レシピ
    rows: list[int]
        書き出す件の, 元のデータの位置

    Returns
    ----------
    notes: list[str]
        入力データの名前を付けた注意
    """
    notes: list[str] = []
    root = material_root(data.source)
    for material in recipe.get("materials") or []:
        column = material.get("column")
        if column not in data.frame.columns:
            continue
        values = data.frame[column].iloc[rows]
        if material["kind"] == "text":
            found = empty_text_notes(values)
        elif material["kind"] == "image" and root is not None:
            found = photo_notes(values, material["item_steps"], root)
        elif material["kind"] == "audio" and root is not None:
            found = sound_notes(values, material["item_steps"], root)
        elif material["kind"] == "pointcloud" and root is not None:
            found = cloud_notes(values, material["item_steps"], root)
        else:
            continue
        notes += [f"入力データ {material['name']}: {note}" for note in found]

    return notes


def empty_text_notes(values: pd.Series) -> list[str]:
    """
    空の文の件数の注意を返す関数

    Parameters
    ----------
    values: pd.Series
        文の列の, 書き出す件の値

    Returns
    ----------
    notes: list[str]
        注意 (空の文が無ければ空)
    """
    empty = int((values.fillna("").astype(str).str.strip() == "").sum())
    if not empty:
        return []
    notes = [
        f"空の文が {empty} 件あります。全てがパディングになるので、"
        f"{quoted_step('filter_rows')}で列 {values.name} に文のある行だけを"
        "残すことを検討してください。"
    ]

    return notes


def photo_notes(values: pd.Series, steps: list, root: Path) -> list[str]:
    """
    画像の大きさと色の形式がそろっていない注意を返す関数

    Parameters
    ----------
    values: pd.Series
        画像の場所の列の, 書き出す件の値
    steps: list
        画像の手順
    root: Path
        画像の場所の起点

    Returns
    ----------
    notes: list[str]
        注意 (そろえる手順があれば, 画像を調べずに空)
    """
    # 読み込みの部品は, この部品を使う側なので使うときに読む
    from ml_eda.loaders import points_outside
    from ml_eda.media import image_header

    ops = {spec["op"] for spec in steps}
    if not unaligned_image(ops):
        return []

    # 画素は読まずにヘッダーだけ. 外を指す場所と, 読めない画像は書き出しが
    # 理由を付けて止まるので数えない
    frame = pd.DataFrame([
        image_header(root / value) for value in values.unique()
        if isinstance(value, str)
        and not points_outside(root, frame_file(root / value))
    ], columns=["width", "height", "channels"])
    notes = image_shape_notes(frame.dropna(subset=["width"]), ops)

    return notes


def sound_notes(values: pd.Series, steps: list, root: Path) -> list[str]:
    """
    音声の周波数, チャンネルの数, 長さがそろっていない注意を返す関数

    Parameters
    ----------
    values: pd.Series
        音声の場所の列の, 書き出す件の値
    steps: list
        音声の手順
    root: Path
        音声の場所の起点

    Returns
    ----------
    notes: list[str]
        注意 (そろえる手順があれば空)
    """
    # 読み込みの部品は, この部品を使う側なので使うときに読む
    from ml_eda.audio import audio_chunks
    from ml_eda.loaders import points_outside

    # 音は読まずにヘッダーだけ. 外を指す場所と, 読めない音声は書き出しが
    # 理由を付けて止まるので数えない
    ops = {spec["op"] for spec in steps}
    rows = []
    for value in values.unique():
        if not isinstance(value, str) or (
            points_outside(root, frame_file(root / value))
        ):
            continue
        try:
            chunks = audio_chunks(root / value)
        except (ValueError, ImportError, OSError, struct.error):
            continue
        rows.append({
            "sample_rate": chunks["sample_rate"],
            "channels": chunks["channels"], "frames": chunks["frames"],
            "duration": chunks["frames"] / chunks["sample_rate"],
        })
    notes = audio_notes(pd.DataFrame(rows), ops)

    return notes


def cloud_notes(values: pd.Series, steps: list, root: Path) -> list[str]:
    """
    点群の点の数がそろっていないか, 位置が数でない点がある注意を返す関数

    Parameters
    ----------
    values: pd.Series
        点群の場所の列の, 書き出す件の値
    steps: list
        点群の手順
    root: Path
        点群の場所の起点

    Returns
    ----------
    notes: list[str]
        注意 (点の数をそろえる手順があれば空)
    """
    # 読み込みの部品は, この部品を使う側なので使うときに読む
    from ml_eda.loaders import points_outside
    from ml_eda.media import read_cloud

    if any(spec["op"] == "sample_points" for spec in steps):
        return []
    counts: set[tuple[int, bool]] = set()
    for value in values.unique()[:NOTED_CLOUDS]:
        if not isinstance(value, str) or points_outside(root, root / value):
            continue
        try:
            points = read_cloud(root / value)["points"]
        except (ValueError, OSError, IndexError, struct.error):
            continue
        counts.add((len(points), bool(np.isfinite(points).all())))
        if len(counts) > 1:
            break
    whole = all(finite for _, finite in counts)
    notes = [
        f"点の数がそろっていません。{quoted_step('sample_points')}を足してくだ"
        "さい。" if whole else
        f"位置が数でない点があります。{quoted_step('sample_points')}を足すと、"
        "使える点だけを書き出します。"
    ] if len(counts) > 1 or not whole else []

    return notes


def material_arrays(
    data: Data, recipe: dict, positions: dict, item_dir: Any
) -> dict:
    """
    足す入力データの中身の手順を学習用の件で当てはめ, 分割ごとの配列を作る関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        レシピ (materials の手順に, 当てはめた値を書き込む)
    positions: dict
        分割の名前から元のデータの位置
    item_dir: Any
        配列を書くディレクトリ (None ならメモリに置く)

    Returns
    ----------
    arrays: dict
        入力データの名前から, 分割の名前ごとの (件数, ...) の配列

    Raises
    ----------
    ValueError
        入力データの中身を読めないか, 形がそろわない場合 (入力データの名前を付ける)
    """
    arrays = {}
    for material in recipe.get("materials") or []:
        if material["kind"] == "table":
            continue
        # ファイルの名前は <分割>_<名前>_items.npy
        name = material["name"]
        read = material_reader(data, material, recipe.get("item_steps"))
        try:
            found = run_item_steps(
                read, positions.get("train", []),
                {f"{split}_{name}": rows
                 for split, rows in positions.items()},
                material["item_steps"], material["kind"], item_dir,
                int(recipe["split"].get("seed", 0)),
                last_axis if is_point_values(material) else np.asarray
            )
        except ValueError as error:
            raise ValueError(f"入力データ {name}: {error}") from error
        arrays[name] = {
            split: found[f"{split}_{name}"] for split in positions
        }

    return arrays


def cut_material_notes(
    data: Data, recipe: dict, positions: dict, arrays: dict
) -> list[str]:
    """
    足した文のうち, 長すぎて後ろを切ったものの件数の注意を返す関数

    Parameters
    ----------
    data: Data
        読み込んだデータ
    recipe: dict
        レシピ (手順を当てはめたもの)
    positions: dict
        分割の名前から元のデータの位置
    arrays: dict
        material_arrays の結果

    Returns
    ----------
    notes: list[str]
        入力データの名前を付けた注意
    """
    notes = [
        (material["name"], cut_text_note(
            material_reader(data, material), material["item_steps"],
            positions, arrays[material["name"]]
        )) for material in recipe.get("materials") or []
        if material["kind"] == "text"
    ]

    return [f"入力データ {name}: {note}" for name, note in notes if note]


def described_materials(kind: str, recipe: dict) -> list[dict]:
    """
    dataset.yaml に書く入力データの並びを作る関数

    Parameters
    ----------
    kind: str
        先頭の入力データの種類 (データの種類)
    recipe: dict
        レシピ

    Returns
    ----------
    materials: list[dict]
        先頭の入力データ, 足した入力データの順の名前, 種類, 列 (入力データを足していなければ空)
    """
    added = recipe.get("materials") or []
    if not added:
        return []
    materials = [{"name": MAIN_MATERIAL, "kind": kind}]
    for item in added:
        key = "columns" if item["kind"] == "table" else "column"
        materials.append({
            "name": item["name"], "kind": item["kind"], key: item[key]
        })

    return materials


def match_channels(image: np.ndarray, channels: Optional[int]) -> np.ndarray:
    """
    画像の色の形式を, 学習の入力のチャンネル数にそろえる関数

    推論で, 先頭の入力データの画像に ML-Inference がかける扱いと同じ (透明度は
    背景に合成せずに落とす. 灰色は 3 つ重ね, カラーは灰色にする)

    Parameters
    ----------
    image: np.ndarray
        (高さ, 幅) か (高さ, 幅, チャンネル) の uint8 の画像
    channels: Optional[int]
        学習の入力のチャンネル数 (分からなければ None)

    Returns
    ----------
    matched: np.ndarray
        1 なら (高さ, 幅), 3 なら (高さ, 幅, 3) の画像. 他のチャンネル数
        では元のまま
    """
    # 書き出しの手順と同じ求め方
    matched = image
    if channels == 3:
        matched = rgb(image, {}, {})
    elif channels == 1:
        matched = grayscale(image, {}, {})

    return matched


def material_channels(info: dict, name: str) -> Optional[int]:
    """
    足した画像の, 学習の入力のチャンネル数を返す関数

    Parameters
    ----------
    info: dict
        データセットの説明 (dataset.yaml)
    name: str
        入力データの名前

    Returns
    ----------
    channels: Optional[int]
        書き出した配列の形 (件数, チャンネル, 高さ, 幅) のチャンネル数
        (画像でないか, 形が分からなければ None)
    """
    # 分割のどれかの, 配列の形から
    kinds = {item["name"]: item["kind"] for item in info["materials"]}
    if kinds.get(name) != "image":
        return None
    for split in info["splits"].values():
        shape = ((split.get("materials") or {}).get(name) or {}).get("shape")
        if isinstance(shape, list) and len(shape) == 4:
            return int(shape[1])

    return None


def transform_material(
    recipe: dict, name: str, value: Any, root: Any = None,
    channels: Optional[int] = None, cloud: Any = None
) -> np.ndarray:
    """
    新しい 1 件の入力データの値に, 当てはめた中身の手順をかける関数

    Parameters
    ----------
    recipe: dict
        当てはめた値を含むレシピ
    name: str
        入力データの名前
    value: Any
        入力データの列の値
    root: Any = None
        ファイルの場所の起点
    channels: Optional[int] = None
        画像の入力データの, 学習の入力のチャンネル数 (material_channels)
    cloud: Any = None
        点ごとの値の入力データの, 組の点群 (手順をかける前の, points を持つ辞書) か, その
        場所

    Returns
    ----------
    array: np.ndarray
        学習のときと同じ形の配列

    Raises
    ----------
    ValueError
        点ごとの値の入力データで, 組の点群を渡していないか, 点の数が違う場合
    """
    # 画像は手順の前に, 学習のチャンネル数にそろえる (透明度付きの PNG や
    # 白黒の写真を, 先頭の入力データの画像と同じく受け取るため)
    material = next(item for item in recipe.get("materials") or []
                    if item["name"] == name)
    item = read_material(material, value, root)
    if material["kind"] == "image":
        item = match_channels(item, channels)
    along = is_point_values(material)
    if along:
        if cloud is None:
            raise ValueError(
                f"{name} は点群の 1 点ずつの値なので、組の点群も渡してください。"
            )
        item = picked_values(item, cloud, recipe.get("item_steps"))
    array = to_array(apply_steps(item, material["item_steps"]),
                     material["kind"])
    array = last_axis(array) if along else array

    return array


def last_pretrained(steps: list) -> Any:
    """
    中身の手順の最後が学習済みのモデルの前処理なら, その手順を返す関数

    Parameters
    ----------
    steps: list
        item_steps

    Returns
    ----------
    step: Any
        手順 (学習済みのモデルの前処理でなければ None)
    """
    step = steps[-1] if steps and steps[-1].get("op") in (
        PRETRAINED_STEPS
    ) else None

    return step
