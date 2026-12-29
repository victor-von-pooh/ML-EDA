"""
学習したときの値の記録 (書き出した後の段階が, 学習と同じ読み方で値を読むため)
"""
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Collection, Iterable, Optional

import numpy as np
import pandas as pd

from ml_eda.recipe import (
    DATE_PARTS, STEPS, category_key, mean_name, window_gap
)
from ml_eda.tidy import (
    SHAPE_STEPS, aggregate_rows, day_column, fill_dates, name_list,
    shape_count
)

# 記録の形のバージョン (dataset.yaml の written.version)
WRITTEN_FORMAT_VERSION = 1

# 値を並べる種類の数の上限 (都道府県の 47 が入る数. 超えたら, 種類の数と範囲
# だけを書く)
LISTED_KINDS = 50

# この文字数を超える値がある入力の列は, 文とみて値を並べない
LONG_TEXT = 100

# 値の種類がこれより多い目的の列は, 値がそのままクラスになる列ではなく量と
# みる (整数の列をカテゴリとみなす上限と同じ)
MANY_KINDS = 10

# 範囲 (最小と最大) を書ける型
RANGED_TYPES = ("integer", "float", "datetime")

# 条件の印としてだけモデルの入力に届くときも, 値を書く型. 文字と日時は, 外した
# 列の氏名や生年月日が残らないように書かない
MARKED_TYPES = ("integer", "float", "boolean")

# pandas の infer_dtype の名前から, 記録に書く型の名前 (無いものは other)
TYPE_WORDS = {
    "string": "text", "boolean": "boolean", "integer": "integer",
    "floating": "float", "mixed-integer-float": "float",
    "datetime64": "datetime", "datetime": "datetime", "date": "datetime",
    "mixed-integer": "mixed", "mixed": "mixed"
}

# 目的の列にかけても元の値が分かる手順. 上は値に触らないもの (目的の列が欠損の
# 行は, 前処理の前に除かれる), 下は値の書き方をそろえるか行を選ぶだけのもの
UNTOUCHED_STEPS = (
    "datetime_parts", "drop_duplicates", "drop_missing", "impute", "lag",
    "lead", "neighbor_rows"
)
SPELLING_STEPS = ("cast", "filter_rows", "normalize_text")

# 行を選ぶ, 並べる, まとめるために列を読む手順と, その列を書く引数
ROW_KEYS = {
    "filter_rows": ("column",), "drop_missing": ("columns",),
    "drop_duplicates": ("columns",), "lag": ("by", "time"),
    "lead": ("by", "time"), "aggregate_rows": ("by", "time"),
    "fill_dates": ("by", "time"), "neighbor_rows": ("by", "time")
}

# 学習用の分割に無い値をまとめたクラスの名前 (-1 が元の値にもあって使えない
# とき)
UNSEEN_NAME = "学習に無い値"

# 行をまとめるときに, 元の行の番号を入れる列 (処理の間だけ使う)
PLACE_COLUMN = "__place__"


def plain_value(value: Any) -> Any:
    """
    表の値を, dataset.yaml に書く値にする関数

    Parameters
    ----------
    value: Any
        値 (欠損でないもの)

    Returns
    ----------
    plain: Any
        真偽, 整数, 小数は型を残した Python の値. 他は文字 (日時は, 説明の
        classes と同じ 2024-01-31 00:00:00 の形)
    """
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    plain = str(value)

    return plain


def value_order(value: Any) -> tuple:
    """
    記録に書く値を, 毎回同じ順に並べるための鍵を返す関数

    Parameters
    ----------
    value: Any
        plain_value の値

    Returns
    ----------
    key: tuple
        数は小さい順, その後に真偽と文字を文字の順
    """
    number = not isinstance(value, (bool, str))
    key = (not number, value if number else 0, type(value).__name__,
           str(value))

    return key


def value_type(column: pd.Series) -> str:
    """
    列の値の型を, pandas の版で変わらない名前で返す関数

    Parameters
    ----------
    column: pd.Series
        列

    Returns
    ----------
    form: str
        integer, float, boolean, text, datetime, mixed (型の混ざった列),
        other のどれか
    """
    # カテゴリの型は中の値の型で, 決まった型の列は中を見ない
    if isinstance(column.dtype, pd.CategoricalDtype):
        column = column.cat.categories.to_series()
    if pd.api.types.is_bool_dtype(column):
        return "boolean"
    if pd.api.types.is_integer_dtype(column):
        return "integer"
    if pd.api.types.is_float_dtype(column):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(column):
        return "datetime"
    # 全て空の文字の列の型は, pandas 3 でだけ文字と分かるので, 書き分けない
    if column.isna().all():
        return "other"
    found = pd.api.types.infer_dtype(column, skipna=True)
    form = TYPE_WORDS.get(found, "other")

    return form


def describe_kinds(kinds: pd.Series, needed: Collection[str] = ()) -> dict:
    """
    値の種類を, 記録に書く並びか範囲にする関数

    Parameters
    ----------
    kinds: pd.Series
        値の種類 (欠損と重なりを除いたもの)
    needed: Collection[str] = ()
        並べきれないときも残す値の文字

    Returns
    ----------
    entry: dict
        LISTED_KINDS 種類までは values (値の並び). 超えたら kinds (種類の数)
        と, 数と日時なら min と max, 残す値があれば values
    """
    # 順序の無いカテゴリの型は大小を比べられないので, 中の値の型に戻す
    if isinstance(kinds.dtype, pd.CategoricalDtype):
        kinds = kinds.astype(kinds.cat.categories.dtype)
    if len(kinds) <= LISTED_KINDS:
        values = sorted(map(plain_value, kinds.tolist()), key=value_order)
        return {"values": values}
    entry: dict = {"kinds": int(len(kinds))}
    if value_type(kinds) in RANGED_TYPES:
        # object の列は比べられない日時が混ざることがあるので, 書く形で比べる
        if kinds.dtype == object:
            ends = sorted(map(plain_value, kinds.tolist()), key=value_order)
            low, high = ends[0], ends[-1]
        else:
            low, high = kinds.min(), kinds.max()
        entry.update(min=plain_value(low), max=plain_value(high))
    kept = [plain_value(value) for value in kinds.tolist()
            if category_key(value) in needed] if needed else []
    if kept:
        entry["values"] = sorted(kept, key=value_order)

    return entry


def describe_column(column: pd.Series, listed: bool) -> dict:
    """
    入力の列の型と値を, 記録に書く形にする関数

    Parameters
    ----------
    column: pd.Series
        列 (数える行だけ)
    listed: bool
        値も書くか (False なら型と種類の数だけ)

    Returns
    ----------
    entry: dict
        type, kinds (種類の数. 型が other なら無い) と, 値も書くなら missing
        (欠損があるときだけ), values (値の並び) か min と max
    """
    entry: dict = {"type": value_type(column)}
    present = column.dropna()
    if listed and len(present) < len(column):
        entry["missing"] = True
    try:
        kinds = pd.Series(present.unique())
    except TypeError:
        # 並びや辞書の入った列は, 種類を数えられない
        return {**entry, "type": "other"}
    if entry["type"] == "other":
        return entry
    entry["kinds"] = int(len(kinds))
    if not listed:
        return entry

    # 文の入った列は, 種類が少なくても並べない
    found = describe_kinds(kinds)
    if not any(isinstance(value, str) and len(value) > LONG_TEXT
               for value in found.get("values", [])):
        entry.update(found)

    return entry


def made_columns(spec: dict) -> dict[str, str]:
    """
    前処理の手順が作る列の名前から, 元にした列の名前を返す関数

    Parameters
    ----------
    spec: dict
        当てはめた値を含むレシピの手順

    Returns
    ----------
    made: dict[str, str]
        作った列の名前から元にした列の名前 (同じ名前の列を変えるだけの手順は
        空)
    """
    op, state = spec["op"], spec.get("state") or {}
    names, made = state.get("columns") or [], {}
    if op == "one_hot":
        made = {f"{name}={value}": name
                for name, values in state["categories"].items()
                for value in values}
    elif op == "impute" and spec.get("indicator"):
        made = {f"{name}_missing": name for name in state["values"]}
    elif op == "datetime_parts":
        made = {f"{name}_{part}": name for name in names
                for part in spec.get("parts", DATE_PARTS)}
    elif op == "condition":
        made = {spec.get("name") or spec["column"]: spec["column"]}
    elif op == "lag":
        gap = window_gap(spec)
        made = {f"{name}_lag{lag}": name for name in names
                for lag in spec.get("lags", [1])}
        made.update({mean_name(name, window, gap): name for name in names
                     for window in spec.get("windows", [])})

    return made


def reads_only_gaps(spec: dict) -> bool:
    """
    前処理の手順が作る列に, 元の値が欠損かどうかだけが残るかを返す関数

    Parameters
    ----------
    spec: dict
        レシピの手順

    Returns
    ----------
    result: bool
        欠損を示す列を足す補完か, 欠損かどうかを見る条件か
    """
    result = spec["op"] == "impute" or spec.get("compare") in (
        "notna", "isna"
    )

    return result


def used_columns(
    names: list[str], steps: list[dict], features: list[str]
) -> tuple[set[str], set[str], set[str]]:
    """
    元の表の列から, モデルの入力まで値が届く列, 条件の印か日時の一部だけが
    届く列, ほかのことにだけ使う列を選ぶ関数

    Parameters
    ----------
    names: list[str]
        元の表の列の名前
    steps: list[dict]
        当てはめた値を含むレシピの手順
    features: list[str]
        学習に使う列 (前処理の後の名前)

    Returns
    ----------
    reached: set[str]
        モデルの入力まで値が届く列 (register_step で足した手順が作った列の
        元の列は分からないので入れない)
    marked: set[str]
        条件で作った印か, 日時から取り出した年や月などだけがモデルの入力に
        届く列
    others: set[str]
        行を選ぶ, 並べる, まとめるために読む列と, 欠損かどうかだけがモデルの
        入力に届く列
    """
    # 今の列の名前から, 値の元の列, 印か日時の一部の元の列, 欠損かどうかだけを
    # 使った列へたどる
    sources = {name: {name} for name in names}
    marks: dict[str, set[str]] = {}
    gaps: dict[str, set[str]] = {}
    others: set[str] = set()
    for spec in steps:
        for key in ROW_KEYS.get(spec["op"], ()):
            value = spec.get(key)
            if value in (None, "auto"):
                continue
            for name in [value] if isinstance(value, str) else value:
                others |= sources.get(name, set()) | marks.get(name, set())
        for name, origin in made_columns(spec).items():
            values = sources.get(origin, set())
            parts = marks.get(origin, set())
            seen = gaps.get(origin, set())
            if reads_only_gaps(spec):
                values, parts, seen = set(), set(), seen | parts | values
            elif spec["op"] in ("condition", "datetime_parts"):
                values, parts = set(), parts | values
            sources[name], marks[name], gaps[name] = values, parts, seen
    reached: set[str] = set()
    marked: set[str] = set()
    for name in features:
        reached |= sources.get(name, set())
        marked |= marks.get(name, set())
        others |= gaps.get(name, set())

    return reached, marked - reached, others


def describe_columns(
    info: dict, steps: list[dict], frame: pd.DataFrame,
    train: Optional[list[int]]
) -> dict[str, dict]:
    """
    モデルが使う元の列の型と, 学習用の行にある値を返す関数

    値を書くのは, 値がモデルの入力まで届く列だけ. データセットは人に渡すことが
    あるので, 使わない列 (氏名や会員の番号など) と, 条件の印か日時の一部だけを
    残して外した文字と日時の列の値は書かない. 数えるのは, 前処理を終えて学習に
    残った行だけ (正解の無い行や除いた行にしか無い値を, 学習した値と書かない
    ため)

    Parameters
    ----------
    info: dict
        説明 (features と target)
    steps: list[dict]
        当てはめた値を含むレシピの手順
    frame: pd.DataFrame
        元の表
    train: Optional[list[int]]
        学習に残った行の, 元の表での位置 (分からなければ None か空. 入力の
        列は型だけを書き, ほかのことにだけ使う列の種類は表の全ての行で
        数える)

    Returns
    ----------
    columns: dict[str, dict]
        元の表の列の名前から describe_column の結果 (元の表の順). 値を並べきれな
        い文字の列を数に直して使うなら, spelled_range の結果も足す
    """
    names = [str(name) for name in frame.columns]
    reached, marked, others = used_columns(
        names, steps, [item["name"] for item in info["features"]]
    )
    others.discard(info.get("target"))
    columns = {}
    for place, name in enumerate(names):
        if name not in reached | marked | others:
            continue
        column = frame.iloc[:, place]
        if name in reached | marked and not train:
            columns[name] = {"type": value_type(column)}
            continue
        rows = column.iloc[train] if train else column
        listed = name in reached or (
            name in marked and value_type(rows) in MARKED_TYPES
        )
        columns[name] = describe_column(rows, listed)

        # 一緒に置いた表の列は, 数でも文字のまま読むので, 値を並べきれなければ,
        # 前処理で数にした後の範囲を書く
        if name in reached and not {"values", "min"} & {*columns[name]}:
            columns[name].update(spelled_range(rows, steps))

    return columns


def spelled_range(column: pd.Series, steps: list[dict]) -> dict:
    """
    前処理で数か日時に直して使う列の, 直した後の範囲を返す関数

    Parameters
    ----------
    column: pd.Series
        元の表の列 (学習に残った行だけ)
    steps: list[dict]
        当てはめた値を含むレシピの手順

    Returns
    ----------
    ends: dict
        min と max (数にも日時にも直さない列では空)
    """
    specs = changing_steps(steps, column.name)
    try:
        values = applied(column, specs[:spelling_count(specs)]).dropna()
    except (KeyError, ValueError, TypeError):
        # 別の時点の表では, 手順をかけられないことがある
        return {}
    if values.empty or value_type(values) not in RANGED_TYPES:
        return {}
    ends = {"min": plain_value(values.min()), "max": plain_value(values.max())}

    return ends


@lru_cache(maxsize=4096)
def number_text(name: str) -> Optional[str]:
    """
    数の文字を, 同じ数なら同じになる文字にする関数

    Parameters
    ----------
    name: str
        値の文字

    Returns
    ----------
    text: Optional[str]
        小数の終わりの 0 を除いた, 半角の数字の文字 (1.0 は 1. 01 は番号
        かもしれないので 01 のまま). 数でなければ None
    """
    digits = "".join(str(int(letter)) if letter.isdecimal() else letter
                     for letter in name.strip())
    whole, _, rest = digits.partition(".")
    if not (whole.lstrip("+-") + rest).isdecimal():
        return None
    rest = rest.rstrip("0")
    text = f"{whole}.{rest}" if rest else whole

    return text


def is_zero_led(name: str) -> bool:
    """
    0 で始まる番号 (01 など) の文字かを返す関数

    Parameters
    ----------
    name: str
        値の文字

    Returns
    ----------
    result: bool
        0 の後に数字が続くか
    """
    result = name[:1] == "0" and name[1:2].isdigit()

    return result


def matched_name(answer: str, names: list[str]) -> Optional[str]:
    """
    答えと同じ値を, 並びから選ぶ関数

    同じ文字が無ければ, 数として同じもの (1 と 1.0, 全角の数字) を選ぶ.
    01 と 1 は, 並びに 0 で始まる番号が無いときだけ同じとみる (CSV の 01 は
    数の 1 として読まれるため)

    Parameters
    ----------
    answer: str
        答え
    names: list[str]
        値の文字の並び

    Returns
    ----------
    name: Optional[str]
        選んだ値 (無いか, 1 つに決まらなければ None)
    """
    if answer in names:
        return answer
    number = number_text(answer)
    if number is None:
        return None
    texts = [number]
    if not any(is_zero_led(name) for name in names):
        texts.append(number.lstrip("0") or "0")
    for text in texts:
        found = {name for name in names if number_text(name) == text}
        if len(found) == 1:
            return found.pop()

    return None


def covers(spec: dict, target: str) -> bool:
    """
    前処理の手順が目的の列にかかるかを返す関数

    Parameters
    ----------
    spec: dict
        レシピの手順
    target: str
        目的の列

    Returns
    ----------
    result: bool
        かかるか (目的の列と別の列の間で値を写す条件の手順は, 前処理が
        止める)
    """
    if spec["op"] in ("condition", "filter_rows"):
        return spec.get("column") == target
    columns = (spec.get("state") or {}).get("columns") or spec.get(
        "columns"
    ) or []
    result = target in (
        [columns] if isinstance(columns, str) else columns
    )

    return result


def is_gathered(steps: list[dict], target: str) -> bool:
    """
    行の集計が, 目的の列をまとめた行の合計, 平均, 行の数のどれかに変えたかを
    返す関数

    Parameters
    ----------
    steps: list[dict]
        レシピの手順
    target: str
        目的の列

    Returns
    ----------
    result: bool
        変えたか (最大と最小は, まとめた行の値のどれかを選ぶだけなので除く)
    """
    result = any(
        spec["op"] == "aggregate_rows" and covers(spec, target)
        and spec.get("how") not in ("max", "min") for spec in steps
    )

    return result


def applied(values: pd.Series, specs: list[dict]) -> pd.Series:
    """
    目的の列の値に, 前処理の手順を学習のときに当てはめた値のままかける関数

    Parameters
    ----------
    values: pd.Series
        値 (名前は目的の列)
    specs: list[dict]
        かける手順

    Returns
    ----------
    result: pd.Series
        かけた後の値 (行を絞る手順で落ちた値は無い)
    """
    # 手順がほかの列にもかかるときは, 目的の列の分だけを渡す
    name, frame = values.name, values.to_frame()
    for spec in specs:
        params = {key: value for key, value in spec.items()
                  if key not in ("op", "state")}
        if "columns" in params:
            params["columns"] = [name]
        state = {
            key: {name: value[name]} if isinstance(value, dict) else value
            for key, value in (spec.get("state") or {}).items()
        }
        frame = STEPS[spec["op"]].apply(frame, params, state)
    result = frame[name]

    return result


def gathered_rows(
    frame: pd.DataFrame, steps: list[dict], target: str
) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    """
    表を整える手順をかけ, まとまりごとの集計した値と, 中にある元の値の種類を
    返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        元の表
    steps: list[dict]
        レシピの手順 (先頭の表を整える手順だけをかける)
    target: str
        目的の列

    Returns
    ----------
    values: pd.Series
        まとまりごとの, 集計した後の目的の列の値
    held: pd.DataFrame
        元の値の種類の番号 (kind) と, その値の行があるまとまりの位置 (row) の
        組
    kinds: pd.Series
        元の値の種類 (並びの位置が番号)
    """
    # 手順に使う列だけの表と, 行ごとの元の値の種類
    steps = steps[:shape_count(steps)]
    names = {target}
    for spec in steps:
        for key in ("by", "columns", "time"):
            names.update(name_list(spec.get(key), key, spec["op"]))
    table = frame[[name for name in frame.columns if name in names]]
    table = table.reset_index(drop=True)
    codes, kinds = pd.factorize(table[target])
    held = pd.DataFrame({"kind": codes, "row": np.arange(len(table))})
    held = held[codes >= 0]

    for spec in steps:
        params = {key: value for key, value in spec.items()
                  if key not in ("op", "state")}
        if spec["op"] == "aggregate_rows":
            # まとまりは, 残った番号 (まとまりの最初の行) と同じ組の行
            table[PLACE_COLUMN] = np.arange(len(table))
            by = name_list(params["by"], "by", spec["op"])
            keys = table[by].copy()
            if params.get("time"):
                keys[params["time"]] = day_column(
                    keys[params["time"]], params["time"], spec["op"]
                )
            group = keys.groupby(
                by, dropna=False, sort=False, observed=True
            ).ngroup().to_numpy()
            table, _ = aggregate_rows(table, params)
            place = np.full(len(group), -1)
            place[group[table[PLACE_COLUMN].to_numpy()]] = np.arange(
                len(table)
            )
            held = held.assign(row=place[group[held["row"]]])
        else:
            # 足した行は, 目的の列を 0 で埋めるなら元の行が無く, 埋めないなら
            # 前の日の行の値を引き継ぐ
            table[PLACE_COLUMN] = np.arange(1, len(table) + 1)
            if covers(spec, target):
                params["columns"] = [
                    *name_list(params["columns"], "columns", spec["op"]),
                    PLACE_COLUMN
                ]
            table, _ = fill_dates(table, params)
            moved = pd.DataFrame({
                "row": table[PLACE_COLUMN].to_numpy() - 1,
                "to": np.arange(len(table))
            })
            held = held.merge(moved, on="row").drop(columns="row").rename(
                columns={"to": "row"}
            )
        table = table.drop(columns=[PLACE_COLUMN])
        held = held.drop_duplicates()
    values = table[target]

    return values, held, pd.Series(kinds)


def made_values(
    steps: list[dict], target: str, classes: list[str]
) -> tuple[list[list], list[list]]:
    """
    条件で列を作る手順が目的の列に付けた値を, クラスごとに返す関数

    Parameters
    ----------
    steps: list[dict]
        目的の列の値を変える手順
    target: str
        目的の列
    classes: list[str]
        説明の classes

    Returns
    ----------
    matched: list[list]
        クラスごとの, 条件に合う行に付けた値の並び
    unmatched: list[list]
        クラスごとの, 条件に合わない行に付けた値の並び
    """
    matched: list[list] = [[] for _ in classes]
    unmatched: list[list] = [[] for _ in classes]
    for place, spec in enumerate(steps):
        if spec["op"] != "condition":
            continue
        for value, found in (
            (spec.get("positive", 1), matched),
            (spec.get("negative", 0), unmatched)
        ):
            try:
                after = applied(pd.Series([value], name=target),
                                steps[place + 1:])
            except (KeyError, ValueError, TypeError):
                # データに 1 行も無い値は, 後の手順をかけられないことがある
                continue
            for name in map(category_key, after.dropna()):
                if name in classes:
                    found[classes.index(name)].append(plain_value(value))

    return matched, unmatched


def bare_number(name: str) -> str:
    """
    値の文字を, 同じ数かもしれないものが同じになる文字にする関数

    Parameters
    ----------
    name: str
        値の文字

    Returns
    ----------
    text: str
        数なら, 初めの 0 も除いた数字の文字 (01 も 1.0 も 1). 数でなければ
        そのまま
    """
    number = number_text(name)
    text = name if number is None else number.lstrip("0") or "0"

    return text


def needed_names(
    kinds: pd.Series, made: Collection[str], shared: Collection[str] = ()
) -> set[str]:
    """
    クラスの値を並べきれないときも残す値の文字を返す関数

    答えの読み方は, 条件で付けた値と同じ値がデータにあるかと, 0 で始まる番号が
    あるかで変わる. この 2 つが分かれば, 残りの値を並べなくても決まる

    Parameters
    ----------
    kinds: pd.Series
        値の種類
    made: Collection[str]
        条件で付けた値の文字
    shared: Collection[str] = ()
        ほかに残す値の文字 (行の集計の, まとまりの全てにある値)

    Returns
    ----------
    needed: set[str]
        残す値の文字
    """
    if len(kinds) <= LISTED_KINDS:
        return set()
    names = [category_key(value) for value in kinds]
    numbers = set(map(bare_number, made))
    needed = {name for name in names
              if name in shared or bare_number(name) in numbers}
    needed.update(sorted(filter(is_zero_led, names))[:1])

    return needed


def changing_steps(steps: list[dict], target: str) -> list[dict]:
    """
    目的の列の値を変える前処理の手順を, かけた順に返す関数

    Parameters
    ----------
    steps: list[dict]
        レシピの手順
    target: str
        目的の列

    Returns
    ----------
    specs: list[dict]
        値に触らない手順と, 表を整える手順を除いたもの
    """
    specs = [
        spec for spec in steps
        if spec["op"] not in UNTOUCHED_STEPS + SHAPE_STEPS
        and covers(spec, target)
    ]

    return specs


def spelling_count(steps: list[dict]) -> int:
    """
    目的の列の書き方をそろえる手順が, 先頭にいくつ続くかを返す関数

    Parameters
    ----------
    steps: list[dict]
        目的の列の値を変える手順

    Returns
    ----------
    count: int
        手順の数
    """
    count = next((place for place, spec in enumerate(steps)
                  if spec["op"] not in SPELLING_STEPS), len(steps))

    return count


def class_values(
    values: pd.Series, steps: list[dict], classes: list[str]
) -> Optional[tuple[pd.Series, pd.Series]]:
    """
    目的の列の値が, 書き方をそろえた後にどの値になり, どのクラスになるかを
    返す関数

    Parameters
    ----------
    values: pd.Series
        値の種類 (名前は目的の列)
    steps: list[dict]
        目的の列の値を変える手順
    classes: list[str]
        説明の classes

    Returns
    ----------
    found: Optional[tuple[pd.Series, pd.Series]]
        書き方をそろえた後の値と, クラスの文字 (行の名前は values と同じ. 行を
        絞る手順で落ちた値は無い). 手順をかけられないか, 説明のクラスがそろわ
        なければ, 別の時点のデータなので None (学習用の分割に無い値のクラス
        -1 は, 当てはめた値に残っている値からは作れない)
    """
    head = spelling_count(steps)
    try:
        spelled = applied(values, steps[:head])
        labels = applied(spelled, steps[head:]).dropna().map(category_key)
    except (KeyError, ValueError, TypeError):
        return None
    if not set(classes) - {"-1"} <= set(labels):
        return None
    found = spelled.loc[labels.index], labels

    return found


def split_classes(
    kinds: pd.Series, steps: list[dict], classes: list[str],
    made: Collection[str]
) -> Optional[list[dict]]:
    """
    クラスごとの, 元の値と書き方をそろえた後の値を返す関数

    Parameters
    ----------
    kinds: pd.Series
        元の値の種類 (名前は目的の列)
    steps: list[dict]
        目的の列の値を変える手順
    classes: list[str]
        説明の classes
    made: Collection[str]
        条件で付けた値の文字

    Returns
    ----------
    entries: Optional[list[dict]]
        クラスごとの describe_kinds の結果と, 元の値と違えば spelled (同じ形).
        クラスの対応が分からなければ None
    """
    found = class_values(kinds, steps, classes)
    if found is None:
        return None
    spelled, labels = found
    groups = labels.groupby(labels).groups
    entries = []
    for name in classes:
        chosen = groups.get(name, [])
        values = kinds.loc[chosen]
        after = spelled.loc[chosen].drop_duplicates()
        entry = describe_kinds(values, needed_names(values, made))
        if set(map(category_key, after)) != set(map(category_key, values)):
            entry["spelled"] = describe_kinds(
                after, needed_names(after, made)
            )
        entries.append(entry)

    return entries


def gathered_classes(
    frame: pd.DataFrame, steps: list[dict], target: str,
    classes: list[str], made: Collection[str]
) -> Optional[tuple[list[dict], int]]:
    """
    行の集計で合計などにした目的の列の, クラスごとの元の値を返す関数

    同じ値の行が, いくつかのクラスのまとまりに入ることがある

    Parameters
    ----------
    frame: pd.DataFrame
        元の表
    steps: list[dict]
        レシピの手順の全て
    target: str
        目的の列
    classes: list[str]
        説明の classes
    made: Collection[str]
        条件で付けた値の文字

    Returns
    ----------
    found: Optional[tuple[list[dict], int]]
        クラスごとの describe_kinds の結果 (0 は, 0 だけのまとまりがあるとき
        だけ) と, 集計した後の値の種類の数. 元の値の種類が多ければ common
        (クラスのまとまりの全てに行のある値) を, 値が全て欠損のまとまりが
        あれば missing を足す. クラスの対応が分からなければ None
    """
    # まとまりごとのクラス (条件などで落ちたまとまりは欠損)
    try:
        values, held, kinds = gathered_rows(frame, steps, target)
    except (KeyError, ValueError, TypeError):
        # 別の時点の表では, 手順に使う列が無いことがある
        return None
    unique = values.dropna().drop_duplicates()
    found = class_values(unique, changing_steps(steps, target), classes)
    if found is None:
        return None
    labels = values.map(dict(zip(unique.loc[found[1].index], found[1])))

    # 0 でない値の行が無いまとまり (0 だけか, 全て欠損). 0 が 1 つも無ければ,
    # 全て欠損したまとまり
    zero = np.array([bool(kind == 0) for kind in kinds], dtype=bool)
    held = held[~zero[held["kind"]]]
    rest = np.ones(len(values), dtype=bool)
    rest[held["row"]] = False
    empty = set(labels[rest].dropna())
    filled = any(spec["op"] == "fill_dates" for spec in steps)
    zeros = kinds[zero].tolist()[:1] or ([0] if filled else [])

    # クラスごとの, まとまりに行のある値と, まとまりの全てに行のある値
    counts = held.assign(
        label=labels.iloc[held["row"]].to_numpy()
    ).groupby(["label", "kind"]).size().reset_index(name="rows")
    parts = dict(iter(counts.groupby("label")))
    sizes = labels.value_counts()
    chosen, common = {}, {}
    for name in classes:
        part = parts.get(name, counts[:0])
        chosen[name] = kinds.iloc[part["kind"]]
        common[name] = chosen[name][
            (part["rows"] == sizes.get(name)).to_numpy()
        ].tolist()
        if (~zero).sum() <= MANY_KINDS or len(common[name]) > LISTED_KINDS:
            common[name] = []
        if name in empty and zeros:
            chosen[name] = pd.Series([*zeros, *chosen[name].tolist()])

    # まとまりの全てにある値は, ほかのクラスにもあるかが分かるように残す
    shared = {category_key(value) for part in common.values()
              for value in part}
    entries = []
    for name in classes:
        entry = describe_kinds(
            chosen[name], needed_names(chosen[name], made, shared)
        )
        if name in empty and not zeros:
            entry["missing"] = True
        if common[name]:
            entry["common"] = sorted(map(plain_value, common[name]),
                                     key=value_order)
        entries.append(entry)

    return entries, len(unique)


def raw_kinds(
    column: pd.Series, steps: list[dict], target: str
) -> pd.Series:
    """
    元の表の目的の列にある値の種類を返す関数

    Parameters
    ----------
    column: pd.Series
        元の表の目的の列
    steps: list[dict]
        レシピの手順
    target: str
        目的の列

    Returns
    ----------
    kinds: pd.Series
        値の種類 (名前は目的の列. 記録の無い日を 0 で埋める手順があれば, 0 も
        入れる)
    """
    values = column.dropna().drop_duplicates().tolist()
    if any(spec["op"] == "fill_dates" and covers(spec, target)
           for spec in steps):
        values = list(dict.fromkeys([*values, 0]))
    kinds = pd.Series(values, name=target,
                      dtype=None if values else object)

    return kinds


def kept_names(
    steps: list[dict], target: str, classes: list[str]
) -> Optional[list[str]]:
    """
    書き方をそろえた後の目的の列の値のうち, データセットに残っているものを
    返す関数

    Parameters
    ----------
    steps: list[dict]
        目的の列の値を変える手順
    target: str
        目的の列
    classes: list[str]
        説明の classes

    Returns
    ----------
    names: Optional[list[str]]
        値を作り替えていなければ classes, 初めに番号に変えたなら番号を付けた
        値の文字. 残っていなければ None
    """
    rest = steps[spelling_count(steps):]
    if not rest:
        return classes
    if rest[0]["op"] != "label_encode":
        return None
    names = rest[0]["state"]["categories"][target]

    return names


def exported_kinds(
    kinds: pd.Series, steps: list[dict], classes: list[str],
    names: list[str], left: Optional[Iterable]
) -> pd.Series:
    """
    目的の列の元の値から, データセットに無い値を除く関数

    番号に変える手順は, 学習用の分割に無い値を -1 にする. 検証用かテスト用に
    ある値だけを残し, 除いた行にしか無い値は残さない

    Parameters
    ----------
    kinds: pd.Series
        元の表の値の種類 (名前は目的の列)
    steps: list[dict]
        目的の列の値を変える手順
    classes: list[str]
        説明の classes
    names: list[str]
        kept_names の結果
    left: Optional[Iterable]
        分割に残った行の元の値 (分からなければ None. -1 のクラスがあれば, 番号の
        付かない値を全て残す)

    Returns
    ----------
    result: pd.Series
        データセットにある値の種類
    """
    head = spelling_count(steps)
    try:
        spelled = applied(kinds, steps[:head]).dropna()
    except (KeyError, ValueError, TypeError):
        # 別の時点の表では, 手順をかけられないことがある
        return kinds
    fresh = spelled.index[~spelled.map(category_key).isin(names)]
    if left is not None:
        found = set(map(category_key, left))
        fresh = [place for place in fresh
                 if category_key(kinds.loc[place]) not in found]
    elif steps[head:] and "-1" in classes:
        fresh = []
    result = kinds.drop(fresh)

    return result


def describe_target(
    info: dict, steps: list[dict], frame: Optional[pd.DataFrame],
    left: Optional[Iterable] = None
) -> Optional[dict]:
    """
    分類の目的の列の, 元の値とクラスの対応を返す関数

    Parameters
    ----------
    info: dict
        説明 (target と classes)
    steps: list[dict]
        当てはめた値を含むレシピの手順
    frame: Optional[pd.DataFrame]
        元の表 (無ければ, データセットに残っている値だけで作る)
    left: Optional[Iterable] = None
        分割に残った行の, 目的の列の元の値

    Returns
    ----------
    record: Optional[dict]
        type (元の値の型. 元の表が無ければ other), kinds (元の値の種類の
        数), gathered_kinds (合計などで集計した後の値の種類の数. 集計した
        ときだけ), classes (クラスごとの値). 対応が分からなければ None
    """
    target, classes = info["target"], list(info.get("classes") or [])
    specs = changing_steps(steps, target)
    matched, unmatched = made_values(specs, target, classes)
    made = {category_key(value) for values in matched + unmatched
            for value in values}
    column = None if frame is None or target not in frame.columns else (
        frame[target]
    )
    record: dict = {"type": "other" if column is None
                    else value_type(column)}
    kinds = None if column is None else raw_kinds(column, steps, target)
    entries: Optional[list[dict]] = None
    if is_gathered(steps, target):
        if kinds is None:
            return None
        found = gathered_classes(frame, steps, target, classes, made)
        if found is None:
            return None
        entries, count = found
        record.update(kinds=len(kinds), gathered_kinds=count)
    else:
        # 元の表の値. 値を変えないか, 初めに番号に変えたなら, データセットに
        # ある値だけを数える. 元の表で作れなければ, データセットに残っている値
        names = kept_names(specs, target, classes)
        head = spelling_count(specs)
        if kinds is not None:
            if names is not None:
                kinds = exported_kinds(kinds, specs, classes, names, left)
            entries = split_classes(kinds, specs, classes, made)
        if entries is None:
            if names is None:
                return None
            kinds = pd.Series(names, name=target, dtype=object)
            entries = split_classes(kinds, specs[head:], classes, made)
            record["type"] = "other"
        if entries is None:
            return None
        record["kinds"] = len(kinds)

    # 条件で付けた値
    for entry, yes, no in zip(entries, matched, unmatched):
        if yes:
            entry["matched"] = yes
        if no:
            entry["unmatched"] = no
    record["classes"] = entries

    return record


def describe_written(
    info: dict, recipe: dict, frame: Optional[pd.DataFrame],
    train: Optional[list[int]] = None, left: Optional[Iterable] = None
) -> Optional[dict]:
    """
    学習したときの値の記録 (dataset.yaml の written) を作る関数

    Parameters
    ----------
    info: dict
        説明 (task, target, features, classes を読む)
    recipe: dict
        当てはめた値を含むレシピ
    frame: Optional[pd.DataFrame]
        読み込みが返した, 前処理の前の表 (無ければ, 目的の列だけを, データ
        セットに残っている値で作る)
    train: Optional[list[int]] = None
        学習に残った行の, 表での位置 (渡さなければ, 入力の列は型だけを書く)
    left: Optional[Iterable] = None
        どれかの分割に残った行の, 目的の列の元の値 (重なりがあってもよい.
        渡さなければ, 学習用の分割に無い値のクラス -1 に, 除いた行にしか無い
        値も入ることがある)

    Returns
    ----------
    record: Optional[dict]
        version, target (分類のときだけ. 元の値が分からなければ無い),
        columns (表と時系列だけ). 書くことが無ければ None
    """
    # 列の名前は, 前処理と同じく文字にそろえる
    if frame is not None:
        frame = frame.copy(deep=False)
        frame.columns = [str(name) for name in frame.columns]
    steps = recipe.get("steps") or []
    record: dict = {"version": WRITTEN_FORMAT_VERSION}
    if info["task"] == "classification" and info.get("target"):
        target = describe_target(info, steps, frame, left)
        if target is not None:
            record["target"] = target
    if info.get("features") and frame is not None:
        record["columns"] = describe_columns(info, steps, frame, train)
    if len(record) == 1:
        return None

    return record


def value_names(entry: dict) -> list[str]:
    """
    記録に並べた値を, 比べるための文字にする関数

    Parameters
    ----------
    entry: dict
        describe_kinds の結果

    Returns
    ----------
    names: list[str]
        値の文字 (重なりを除く)
    """
    names = list(dict.fromkeys(map(category_key, entry.get("values") or [])))

    return names


def in_range(name: str, entry: dict) -> bool:
    """
    数の文字が, 記録に書いた範囲に入るかを返す関数

    Parameters
    ----------
    name: str
        値の文字
    entry: dict
        describe_kinds の結果

    Returns
    ----------
    result: bool
        入るか (範囲が無いか, 数でなければ False)
    """
    text, low, high = number_text(name), entry.get("min"), entry.get("max")
    if text is None or low is None or isinstance(low, str):
        return False
    result = low <= float(text) <= high and (
        isinstance(low, float) or float(text).is_integer()
    )

    return result


@lru_cache(maxsize=4096)
def day_value(name: str) -> Optional[pd.Timestamp]:
    """
    年から書いた日時の文字を, 比べられる日時にする関数

    Parameters
    ----------
    name: str
        値の文字

    Returns
    ----------
    day: Optional[pd.Timestamp]
        日時 (数か, 年から書いた日時でなければ None. now や 12:30 は, 今日の
        日時と読まれるので除く)
    """
    if not name[:4].isdecimal() or number_text(name) is not None:
        return None
    try:
        day = pd.Timestamp(name)
    except (ValueError, OverflowError):
        return None

    return day


def may_hide(name: str, entry: dict) -> bool:
    """
    値の文字が, 種類が多くて並べていない値かもしれないかを返す関数

    Parameters
    ----------
    name: str
        値の文字 (並べた値に無いもの)
    entry: dict
        describe_kinds の結果

    Returns
    ----------
    result: bool
        並べていない値があり, 数か日時なら範囲に入るか (文字は見分けられない
        ので True)
    """
    low, high = entry.get("min"), entry.get("max")
    if low is None:
        return "kinds" in entry
    if not isinstance(low, str):
        return in_range(name, entry)
    day = day_value(name)
    if day is None:
        return False
    try:
        result = day_value(low) <= day <= day_value(high)
    except TypeError:
        # 片方だけに時差が付いていると比べられない
        result = True

    return result


def made_labels(
    answer: str, steps: list[list[tuple[str, int]]]
) -> set[int]:
    """
    答えを, 条件の手順が付けた値として読んだときのクラスを返す関数

    Parameters
    ----------
    answer: str
        答え
    steps: list[list[tuple[str, int]]]
        条件の手順ごとの, 付けた値とクラスの番号の組

    Returns
    ----------
    labels: set[int]
        クラスの番号 (付けた値に無ければ空)
    """
    labels = {
        number for pairs in steps for text, number in pairs
        if text == matched_name(answer, [name for name, _ in pairs])
    }

    return labels


@dataclass
class Written:
    # 説明の classes
    classes: list[str]
    # 目的の列の型と, クラスごとの元の値 (分類でないか, 元の値が分からな
    # ければ None. 形は docs/FORMAT.md の written)
    target: Optional[dict] = None
    # 入力の列の名前から, 型と値 (形は docs/FORMAT.md の written)
    columns: dict[str, dict] = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        """
        クラスの順の, 画面に出す名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        names: list[str]
            条件で付けた言葉 (要る, など), 元の値の 1 種類ずつがクラスに
            なったなら元の値, 条件で付けた数, 説明の classes の順に選び,
            全てのクラスに違う名前が付く初めのもの. find に渡すと別のクラスに
            なる名前は使わない. 学習用の分割に無い値のクラスの名前は -1 (元の
            値の -1 が別のクラスにあれば, 1 つだけの元の値か UNSEEN_NAME)
        """
        if self.target is None:
            return list(self.classes)
        entries = self.target["classes"]
        made = [
            [category_key(value) for key in ("matched", "unmatched")
             for value in entry.get(key) or []] for entry in entries
        ]
        words = [[name for name in names if number_text(name) is None]
                 for names in made]
        single = [
            value_names(entry.get("spelled") or entry)
            if self.is_single(number) else []
            for number, entry in enumerate(entries)
        ] if "gathered_kinds" not in self.target else []

        # 同じ値と読めるもの (1 と 01 など) のあるクラス
        owners: dict[str, set[int]] = {}
        for number, entry in enumerate(entries):
            for part in (entry, entry.get("spelled") or {}):
                for name in value_names(part):
                    owners.setdefault(bare_number(name), set()).add(number)

        def is_usable(name: str, number: int) -> bool:
            # 条件で付けた値が無く, 同じ値と読めるものがほかのクラスに無ければ
            # find を呼ばなくても決まる (クラスが多いと find は遅い)
            if not any(made) and owners.get(bare_number(name)) == {number}:
                return True
            return self.find(name)[0] in (None, number)

        # 学習用の分割に無い値をまとめたクラス
        unseen = next((
            number for number, name in enumerate(self.classes)
            if name == "-1" and "-1" not in made[number]
        ), None)
        for choices in (words, single, made):
            names = []
            for number, found in enumerate(choices):
                if number == unseen:
                    found = ["-1", *found, UNSEEN_NAME]
                names += [name for name in found
                          if is_usable(name, number)][:1]
            if len(set(names)) == len(entries):
                return names

        return list(self.classes)

    def is_single(self, number: int, value: Optional[str] = None) -> bool:
        """
        クラスが, 元の値の 1 種類だけでできているかを返す関数

        Parameters
        ----------
        number: int
            クラスの番号
        value: Optional[str] = None
            このクラスにある元の値の文字 (渡すと, 行の集計で, クラスの
            まとまりの全てに行のある値かも見る)

        Returns
        ----------
        result: bool
            書き方をそろえた後の値が 1 種類だけか
        """
        entry = self.target["classes"][number]
        if value is not None and value in map(
            category_key, entry.get("common") or []
        ):
            return True
        entry = entry.get("spelled") or entry
        result = "kinds" not in entry and not entry.get("missing") and (
            len(value_names(entry)) == 1
        )

        return result

    def written_labels(
        self, name: str
    ) -> tuple[Optional[str], set[int]]:
        """
        値の文字を, データに書いてある値として読んだときのクラスを返す関数

        Parameters
        ----------
        name: str
            値の文字

        Returns
        ----------
        value: Optional[str]
            記録に並べた値の文字 (書き方をそろえた後の値でもよい. 無ければ
            None)
        labels: set[int]
            クラスの番号 (無ければ空)
        """
        entries = self.target["classes"]
        for lists in (
            [value_names(entry) for entry in entries],
            [value_names(entry.get("spelled") or entry)
             for entry in entries]
        ):
            value = matched_name(name, [text for names in lists
                                        for text in names])
            if value is not None:
                return value, {number for number, names in enumerate(lists)
                               if value in names}

        return None, set()

    def ranged_labels(self, name: str) -> set[int]:
        """
        数の文字が範囲に入るクラスを返す関数

        Parameters
        ----------
        name: str
            値の文字

        Returns
        ----------
        labels: set[int]
            クラスの番号 (無ければ空)
        """
        labels = {number for number, entry in enumerate(
            self.target["classes"]
        ) if in_range(name, entry)}

        return labels

    def made_pairs(self) -> list[list[tuple[str, int]]]:
        """
        条件の手順ごとに, 付けた値とクラスの番号の組を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        steps: list[list[tuple[str, int]]]
            手順ごとの組の並び (条件に合う行に付けた値, 合わない行に付けた値
            の順)
        """
        matched, unmatched = (
            [[(category_key(value), number) for value in entry.get(key) or []]
             for number, entry in enumerate(self.target["classes"])
             if entry.get("matched") or entry.get("unmatched")]
            for key in ("matched", "unmatched")
        )
        if len(matched) != 2:
            return [[pair] for pairs in matched + unmatched
                    for pair in pairs]

        # 1 つの手順が付けた 2 つの値は別のクラスになるので, 手順の順に並ぶ
        # 値を, もう片方のクラスの値と組にできる
        steps = [list(pair) for number in (0, 1)
                 for pair in zip(matched[number], unmatched[1 - number])]

        return steps

    def find(self, answer: str) -> tuple[Optional[int], Optional[str], str]:
        """
        当たりのクラスの答えが, どのクラスかを決める関数

        データに書いてある値として読む. 条件で付けた値として読むのは, その値が
        データに無いときと, 種類の多い値を条件で分けたとき. どちらとも読めて
        違うクラスになるなら, 決めない

        Parameters
        ----------
        answer: str
            当たりのクラスの答え

        Returns
        ----------
        number: Optional[int]
            クラスの番号 (決められなければ None)
        value: Optional[str]
            データに書いてある値 (条件で付けた値として読んだなら答えの文字.
            決められなければ None)
        cause: str
            決められない理由. lost (元の値が分からない), absent (値に無い),
            unlisted (種類が多くて並べていない値か, 無い値), both (データの
            値とも条件で付けた値とも読める), merged (ほかの値と同じクラスに
            なった), split (行の集計で, 同じ値がいくつかのクラスに分かれた)
            のどれか. 決まれば空の文字
        """
        if self.target is None:
            return None, None, "lost"
        entries = self.target["classes"]
        many = max(self.target["kinds"],
                   self.target.get("gathered_kinds", 0)) > MANY_KINDS
        value, labels = self.written_labels(answer)
        steps, listed = self.made_pairs(), bool(labels)
        named = made_labels(answer, steps)

        # 条件で付けた値と同じ値は必ず並べてあるので, 並びに無いのに範囲に
        # 入る値は, 条件で付けた値に無いときだけ, ある値とみる
        if value is None and not named:
            labels = self.ranged_labels(answer)
            value = number_text(answer) if labels else None

        # 答えの文字のままの値がデータにあり, 条件で付けた値とは書き方が違う
        # (01 と 1 など) なら, 条件で付けた値としては読まない
        if value == answer and all(
            text != answer for pairs in steps for text, _ in pairs
        ):
            named = set()

        # 書いてある値に決めるのは, 条件で付けた値として読んでも同じクラスか,
        # 値の 1 種類ずつがクラスになったか, ほかの値の混ざらないクラスに
        # なったとき
        alone = any(self.is_single(number, value) for number in labels)
        single = not many and all(
            self.is_single(number) for number, entry in enumerate(entries)
            if entry.get("values") or entry.get("missing")
        )
        if len(labels) == 1 and (
            named == labels or single or (alone and not named)
        ):
            return labels.pop(), value, ""

        # 条件で付けた値に決めるのは, 書いてある値に無いとき, 答えの値の行の
        # あるまとまりだけがそのクラスになったとき (行の集計), 種類の多い値を
        # 分けたとき. ただし 1 種類だけを分け, その値と, 条件に合わない行に
        # 付けた値が同じなら, どちらのことか分からない (0 なら 1, ほかは 0 と
        # 分けて, 0 と答えたとき)
        held = any(self.is_single(number, value)
                   for number in named & labels)
        if len(named) == 1 and (not labels or held or (many and (
            not alone or bool(made_labels(
                answer, [pairs[:1] for pairs in steps]
            ))
        ))):
            return named.pop(), answer, ""

        # 決められない理由. 並べた値でも, 行の集計では, 並べきれないほかの
        # クラスにもあるかもしれない
        gathered = "gathered_kinds" in self.target
        hidden = not named and (gathered or not listed) and any(
            may_hide(answer, entry) for number, entry in enumerate(entries)
            if not listed or number not in labels
        )
        if listed and len(labels) > 1:
            cause = "split"
        elif hidden:
            cause = "unlisted"
        elif not listed:
            cause = "absent"
        else:
            cause = "both" if named else "merged"

        return None, None, cause

    def side(self, values: Iterable) -> str:
        """
        正解の列の値が, データに書いてある値か, 前処理 (条件, 番号, 行の
        集計) の後の値かを返す関数

        Parameters
        ----------
        values: Iterable
            正解の列の値 (欠損は見ない)

        Returns
        ----------
        side: str
            written (書いてある値か, どちらで読んでも同じクラス. 学習に無い値が
            混ざっていてもよい), made (全てが前処理の後の値), both (全ての値が
            どちらとも読めて, クラスが変わる. 書いてある値として読み, 知ら
            せる), unlisted (種類が多くて並べていない値か, 無い値. 書いてある
            値として読んでよいかを確かめてもらう), none (どちらでもないか,
            元の値が分からない)
        """
        if self.target is None:
            return "none"
        steps = self.made_pairs()

        def as_written(name: str) -> set[int]:
            return self.written_labels(name)[1] or self.ranged_labels(name)

        def as_made(name: str) -> set[int]:
            return made_labels(name, steps) or {
                number for number, text in enumerate(self.classes)
                if text == matched_name(name, self.classes)
            }

        # 種類の多い列でも, 決まった所で見るのをやめる
        names = {category_key(value) for value in values
                 if not pd.isna(value)}
        if names and all(map(as_made, names)):
            if not all(map(as_written, names)):
                return "made"
            same = all(as_written(name) == as_made(name) for name in names)
            return "written" if same else "both"
        if any(map(as_written, names)):
            return "written"
        hidden = any(may_hide(name, entry) for name in names
                     for entry in self.target["classes"])
        side = "unlisted" if hidden else "none"

        return side


def read_written(info: dict) -> Optional[Written]:
    """
    dataset.yaml を読んだ辞書から, 学習したときの値の記録を読む関数

    Parameters
    ----------
    info: dict
        dataset.yaml の中身 (推論パッケージにコピーしたものでもよい)

    Returns
    ----------
    written: Optional[Written]
        記録 (無いか, 知らないバージョンなら None)
    """
    record = info.get("written")
    if not isinstance(record, dict) or record.get("version") != (
        WRITTEN_FORMAT_VERSION
    ):
        return None
    written = Written(
        classes=list(info.get("classes") or []),
        target=record.get("target"), columns=record.get("columns") or {}
    )

    return written
