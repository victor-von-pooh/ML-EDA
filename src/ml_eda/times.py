"""
文字で書いた日時の読み方を決め, 決めた読み方で日時に直す処理

pandas に任せると, 初めの値から決めた読み方に合わない値が黙って欠損になる. 写真の
撮影日時 (2026:12:01 10:00:03) は年が 1 年と読まれ, 01/02/2026 は月が先と読まれる.
エラーにならないので, 読み方を先に決めて手順に残す
"""
from typing import Any, Optional

import pandas as pd

# 年が先の日時の書き方をまとめた, pandas での呼び方 (2026-12-01T10:00:03.5+09:00
# など. 秒の小数や時刻の有無が混ざっても読める)
YEAR_FIRST = "ISO8601"

# 決まった書き方の日時 (写真の撮影日時, 日本語, 時刻だけ)
FIXED_FORMATS = (
    "%Y:%m:%d %H:%M:%S", "%Y年%m月%d日", "%Y年%m月%d日 %H:%M",
    "%Y年%m月%d日 %H:%M:%S", "%Y年%m月%d日 %H時%M分",
    "%Y年%m月%d日 %H時%M分%S秒", "%H:%M", "%H:%M:%S", "%H:%M:%S.%f"
)

# 年が後の日付の, 日と月の順ごとの書き方と, その後に続く時刻の書き方
DAY_FIRST = tuple(f"%d{mark}%m{mark}%Y" for mark in "/-.")
MONTH_FIRST = tuple(f"%m{mark}%d{mark}%Y" for mark in "/-.")
CLOCKS = ("", " %H:%M", " %H:%M:%S", " %H:%M:%S.%f", " %I:%M %p",
          " %I:%M:%S %p")
TIME_FORMATS = (YEAR_FIRST, *FIXED_FORMATS, *(
    f"{day}{clock}" for days in zip(DAY_FIRST, MONTH_FIRST)
    for clock in CLOCKS for day in days
))

# 年が後の日付の書き方から, 日と月を入れ替えた書き方
TURNED_DAYS = {**dict(zip(DAY_FIRST, MONTH_FIRST)),
               **dict(zip(MONTH_FIRST, DAY_FIRST))}

# 数字だけの日時の形と書き方. ほかの桁は年や短い時刻とも読めるので日時とみなさない
NUMBER_FORMATS = (
    (r"(?:19|20)\d{6}", "%Y%m%d"), (r"(?:19|20)\d{12}", "%Y%m%d%H%M%S")
)

# 数字だけの日時の列が, 小数の列として書かれたときの形 (20261201.0)
WHOLE_NUMBER = r"^(\d+)\.0+$"

# 時刻の後に付いた時差 (Z, +09:00, +0900, +09)
OFFSET = r":\d{2}(?:\.\d+)?\s*(Z|[+-]\d{2}(?::?\d{2})?)$"

# pandas が西暦 1 年より前と読む書き方. コマの番号 (0000-01) や日時でない数がこの
# 形で, そう読んだ日時は文にして見せられない
BEFORE_YEARS = r"\D|0000"

# 読み方の候補を絞るのに使う, 違う値の数
TRIED_VALUES = 20


def read_times(values: pd.Series, form: str, name: str = "列") -> pd.Series:
    """
    文字の列を, 決めた読み方で日時の列にする関数

    Parameters
    ----------
    values: pd.Series
        文字か, 数字だけの日時の列
    form: str
        読み方 (YEAR_FIRST か書式)
    name: str = "列"
        列の名前 (エラーの文に使う)

    Returns
    ----------
    times: pd.Series
        日時の列 (読めない値は欠損. 時差が 2 通り以上あれば協定世界時)

    Raises
    ----------
    ValueError
        時差の付いた値と付かない値が混ざる場合と, 読み方が書式でない場合
    """
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    mixed = mixed_offsets(values)
    if mixed:
        raise ValueError(
            f"{name} に、時差の付いた日時 ({mixed[0]} など) と、付かない日時 "
            f"({mixed[1]} など) が混ざっています。どちらかにそろえてください。"
        )
    offsets = written_offsets(values).dropna().unique()
    texts = written_texts(values)
    try:
        times = pd.to_datetime(texts, errors="coerce", format=form,
                               utc=len(offsets) > 1)
    except ValueError as error:
        raise ValueError(
            f"日時の書き方を読めません: {form} (ISO8601 か、%d/%m/%Y %H:%M の"
            "ような書式で書いてください)。"
        ) from error

    return times


def written_texts(values: pd.Series) -> pd.Series:
    """
    日時として読む文字を, 前後の空白と数字の後の .0 を除いて取り出す関数

    Parameters
    ----------
    values: pd.Series
        文字か数の列

    Returns
    ----------
    texts: pd.Series
        文字の列
    """
    texts = values.astype(str).str.strip().str.replace(
        WHOLE_NUMBER, r"\1", regex=True
    ).mask(values.isna())

    return texts


def written_offsets(values: pd.Series) -> pd.Series:
    """
    日時の後に書いてある時差を取り出す関数

    Parameters
    ----------
    values: pd.Series
        文字の列

    Returns
    ----------
    offsets: pd.Series
        値のある行ごとの時差 (書いていなければ欠損)
    """
    offsets = values.dropna().astype(str).str.strip().str.extract(
        OFFSET, expand=False
    )

    return offsets


def mixed_offsets(values: pd.Series) -> list[str]:
    """
    時差の付いた値と付かない値の, それぞれの初めの値を返す関数

    Parameters
    ----------
    values: pd.Series
        文字の列

    Returns
    ----------
    examples: list[str]
        時差の付いた値と, 付かない値 (混ざっていなければ空)
    """
    held, offsets = values.dropna().astype(str), written_offsets(values)
    examples = [
        held[offsets.notna()].iloc[0], held[offsets.isna()].iloc[0]
    ] if offsets.notna().any() and offsets.isna().any() else []

    return examples


def find_time_format(values: pd.Series) -> Optional[dict[str, Any]]:
    """
    文字の列の, 日時としての読み方を決める関数

    読み方が 1 つに決まらなければ, 決まらない理由を返す. 選ぶのは, 値の意味を
    知っている画面の側

    Parameters
    ----------
    values: pd.Series
        文字の列

    Returns
    ----------
    found: Optional[dict[str, Any]]
        format (最も多くの値を読める読み方), example (初めの値と読んだ日時の組),
        unread (読めない値の件数と初めの値), either (日と月を入れ替えても同じ数
        だけ読めるときの 2 通りの日時), offsets (時差のある値と無い値が混ざる
        ときの初めの値). 1 つも読めなければ None
    """
    held = written_texts(values.dropna())
    some = held.drop_duplicates().head(TRIED_VALUES)
    forms = TIME_FORMATS if not held.str.fullmatch(r"\d+").all() else [
        form for shape, form in NUMBER_FORMATS
        if held.str.fullmatch(shape).all()
        and compared_times(held, form).notna().all()
    ]
    counts = {form: int(compared_times(held, form).notna().sum())
              for form in forms
              if compared_times(some, form).notna().any()}
    if not counts:
        return None
    form = max(counts, key=lambda form: counts[form])
    times = compared_times(held, form)
    lost, mixed = held[times.isna()], mixed_offsets(held)
    found: dict[str, Any] = {
        "format": form, "example": read_example(held[times.notna()], form),
        **({"unread": [len(lost), lost.iloc[0]]} if len(lost) else {}),
        **({"offsets": mixed} if mixed else {})
    }

    # 日と月を入れ替えた読み方でも同じ数の値が読めるなら, 違う日付になる値を探す
    other = next((
        f"{turned}{form[len(day):]}" for day, turned in TURNED_DAYS.items()
        if form.startswith(day)
    ), form)
    turned = compared_times(held, other)
    differs = held[(turned != times) & turned.notna() & times.notna()]
    if counts.get(other) == counts[form] and len(differs):
        found["either"] = [differs.iloc[0], *(
            read_example(differs, side)[1] for side in (form, other)
        )]

    return found


def compared_times(texts: pd.Series, form: str) -> pd.Series:
    """
    違う読み方の結果を比べるために, 時差をそろえて日時にする関数

    Parameters
    ----------
    texts: pd.Series
        文字の列
    form: str
        読み方

    Returns
    ----------
    times: pd.Series
        協定世界時の日時 (読めない値と, 西暦 1 年より前と読める値は欠損)
    """
    texts = texts.mask(texts.str.match(BEFORE_YEARS, na=False))
    times = pd.to_datetime(texts, errors="coerce", format=form, utc=True)

    return times


def read_example(texts: pd.Series, form: str) -> list[str]:
    """
    初めの値をどう読むかを, 画面に出せる形で返す関数

    Parameters
    ----------
    texts: pd.Series
        読める文字の列
    form: str
        読み方

    Returns
    ----------
    example: list[str]
        初めの値と, 年月日と時刻の順に書き直した日時
    """
    first = texts.iloc[0]
    time = pd.to_datetime(first, format=form)
    timed = ":" in first or "時" in first or form.endswith("%d%H%M%S")
    # %Y は OS によって 999 年までを 4 桁にそろえない (1-01-01 になる)
    parts = [
        *([f"{time.year:04}-%m-%d"] if not form.startswith("%H") else []),
        *(["%H:%M:%S"] if timed else [])
    ]
    example = [first, f"{time:{' '.join(parts)}}"]

    return example
