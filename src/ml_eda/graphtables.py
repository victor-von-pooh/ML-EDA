"""
頂点の表と辺の表を, 頂点の名前を文字のまま残して読む関数と, どの列が辺の
両端やグラフの番号かを見つける関数

辺だけの表の配布でよくある, 先頭に # の行があるものと, 列の名前の行が無い
ものも読む
"""
import re
from pathlib import Path
from typing import NamedTuple, Optional

import pandas as pd

from ml_eda.loaders import (
    ENCODINGS, LOADERS, SNIFF_BYTES, finish_table, guess_delimiter,
    guess_encoding, number_value, place_name, read_head, split_line,
    split_lines, unique_names, uneven_message
)
from ml_eda.recipe import category_key

# 読む表の拡張子 (前の 2 つは, 中身が辺の表だと名前で分かるもの)
EDGE_SUFFIXES = (".edges", ".edgelist")
TEXT_SUFFIXES = EDGE_SUFFIXES + (".csv", ".tsv", ".txt", ".dat", ".data")
OTHER_SUFFIXES = {
    ".parquet": "parquet", ".xlsx": "excel", ".xlsm": "excel",
    ".json": "json", ".jsonl": "json", ".ndjson": "json",
}

# 注釈の行の始まり
COMMENTS = ("#", "%")

# 値が無いとみなす文字
EMPTY_WORDS = (
    "", "NA", "N/A", "n/a", "<NA>", "#N/A", "NaN", "nan", "-nan", "-NaN",
    "NULL", "Null", "null", "None"
)

# 辺の両端の列の名前の組 (小文字にし, 区切りの記号と空白を除いて比べる)
EDGE_PAIRS = (
    ("source", "target"), ("sourceid", "targetid"),
    ("sourcenode", "targetnode"), ("source", "destination"), ("src", "dst"),
    ("srcid", "dstid"), ("from", "to"), ("fromid", "toid"),
    ("fromnode", "tonode"), ("fromnodeid", "tonodeid"),
    ("frombus", "tobus"), ("bus0", "bus1"), ("head", "tail"),
    ("headid", "tailid"), ("node1", "node2"), ("nodea", "nodeb"),
    ("u", "v"), ("origin", "destination"), ("sender", "receiver"),
    ("始点", "終点"), ("起点", "終点"), ("出発", "到着"),
    ("出発駅", "到着駅"),
)

# グラフの番号の列の名前 (比べ方は辺の両端と同じ)
GRAPH_NAMES = (
    "graphid", "graph", "graphindex", "graphidx", "graphname", "networkid",
    "グラフ", "グラフの番号", "グラフid"
)

# 頂点の番号の列の名前 (比べ方は辺の両端と同じ. 前のものほど先に選ぶ)
NODE_NAMES = (
    "nodeid", "node", "id", "vertexid", "vertex", "busid", "bus", "name",
    "index", "頂点", "頂点の番号", "番号", "名前"
)

# 頂点の名前とみなす文字の長さの上限 (これより長いものは文とみなす)
NAME_LENGTH = 60

# 両端の列が同じ頂点の集まりを指すとみなす, 重なる名前の割合の下限
SHARED_NAMES = 0.1

# 名前の無い列に付ける名前
SOURCE, TARGET, NODE = "source", "target", "node"


class Peek(NamedTuple):
    # 先頭の, 注釈と空の行の数
    skip: int
    # 区切り文字と文字コード
    sep: str
    encoding: str
    # 列の名前の並びと, それがファイルに行として書いてあるか
    names: list[str]
    named: bool
    # 列の名前を, こちらで付けたか
    guessed: bool
    # 先頭の行の値 (列の名前の行を除く)
    rows: list[list[str]]


class Table(NamedTuple):
    # ファイルの名前
    name: str
    # 値の表
    frame: pd.DataFrame
    # 全ての列を文字のまま読んだ表 (文字のファイルだけ)
    texts: Optional[pd.DataFrame]


def plain_name(name: object) -> str:
    """
    列の名前を, 大文字と小文字, 区切りの記号を区別しない形にする関数

    Parameters
    ----------
    name: object
        列の名前

    Returns
    ----------
    plain: str
        比べるための名前
    """
    plain = re.sub(r"[\s_\-.]+", "", str(name)).lower()

    return plain


def edge_columns(names: list) -> Optional[tuple[str, str]]:
    """
    列の名前から, 辺の両端の列の組を見つける関数

    Parameters
    ----------
    names: list
        列の名前の並び

    Returns
    ----------
    pair: Optional[tuple[str, str]]
        辺の始まりと終わりの列の名前. 2 つがそろわなければ None (target
        だけの表は, 正解の列を持つ普通の表なので辺の表としない)
    """
    # 先に書いた組を優先
    known = {plain_name(name): str(name) for name in reversed(names)}
    for first, second in EDGE_PAIRS:
        if first in known and second in known:
            return known[first], known[second]

    return None


def first_known(names: list, wanted: tuple[str, ...]) -> Optional[str]:
    """
    知っている名前の列のうち, 先に選ぶものを返す関数

    Parameters
    ----------
    names: list
        列の名前の並び
    wanted: tuple[str, ...]
        知っている名前 (先に選ぶ順)

    Returns
    ----------
    found: Optional[str]
        列の名前 (無ければ None)
    """
    known = {plain_name(name): str(name) for name in reversed(names)}
    found = next((known[name] for name in wanted if name in known), None)

    return found


def without_names(rows: list[list[str]]) -> bool:
    """
    先頭の行が, 列の名前ではなく値かを返す関数

    Parameters
    ----------
    rows: list[list[str]]
        先頭の行の値

    Returns
    ----------
    values: bool
        値の行か (数が入っているか, 同じ文字が後の行にも出てくる)
    """
    # 辺の両端の列の名前がそろっていれば, 名前の行
    first = [cell.strip() for cell in rows[0]]
    if edge_columns(first) is not None:
        return False
    if any(number_value(cell) is not None for cell in first):
        return True
    later = {cell.strip() for row in rows[1:] for cell in row}
    values = any(cell and cell in later for cell in first)

    return values


def edge_names(rows: list[list[str]]) -> list[str]:
    """
    列の名前の無い表に付ける名前を, 値から決める関数

    Parameters
    ----------
    rows: list[list[str]]
        先頭の行の値

    Returns
    ----------
    names: list[str]
        列の名前. 1 列なら頂点の番号だけの表, 2 列からは辺の両端と辺の値.
        3 列の文字の表は, 両端と関係の名前
    """
    width = max(len(row) for row in rows)
    full = [row for row in rows if len(row) == width]
    if width == 1:
        return [NODE]
    if width == 2:
        return [SOURCE, TARGET]
    rest = [f"value_{index}" for index in range(2, width)]
    numeric = all(number_value(row[2]) is not None for row in full)
    if width != 3 or numeric:
        return [SOURCE, TARGET, *(["weight"] if numeric else rest[:1]),
                *rest[1:]]

    # 関係の名前は, 両端と重ならない方の列
    first, middle, last = ({row[index] for row in full} for index in range(3))
    if len(first & last) >= len(first & middle):
        return [SOURCE, "relation", TARGET]

    return [SOURCE, TARGET, "relation"]


def peek_text(path: Path) -> Optional[Peek]:
    """
    文字の表の先頭から, 注釈の行, 区切り文字, 列の名前を決める関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    peek: Optional[Peek]
        読み方 (値の行が無いか, 文字のファイルでなければ None)
    """
    # 途中で切れた最後の行を除いた先頭
    head = read_head(path)
    if b"\x00" in head:
        return None
    encoding = guess_encoding(head)
    lines = split_lines(head.decode(encoding, errors="replace"))
    if len(head) >= SNIFF_BYTES:
        lines = lines[:-1]

    # 先頭の注釈と空の行
    skip = 0
    while skip < len(lines) and (
        not lines[skip].strip() or lines[skip].lstrip().startswith(COMMENTS)
    ):
        skip += 1
    body = [line for line in lines[skip:] if line.strip()]
    if not body:
        return None
    sep = guess_delimiter("\n".join(body[:50]))
    rows = [split_line(line, sep) for line in body]

    # 列の名前は, 注釈の最後の行, 先頭の行の順に探し, 無ければ値から決める
    notes = [line.lstrip().lstrip("".join(COMMENTS)) for line in lines[:skip]
             if line.strip()]
    noted = split_line(notes[-1].strip(), sep) if notes else []
    named = edge_columns(noted) or first_known(noted, NODE_NAMES)
    if named is not None and len(noted) == len(rows[0]):
        peek = Peek(skip, sep, encoding, unique_names(
            [name.strip() for name in noted]
        ), False, False, rows)
    elif without_names(rows):
        peek = Peek(skip, sep, encoding, edge_names(rows), False, True, rows)
    else:
        peek = Peek(skip, sep, encoding, unique_names(
            [name.strip() for name in rows[0]]
        ), True, False, rows[1:])

    return peek


def read_texts(path: Path, peek: Peek) -> pd.DataFrame:
    """
    文字の表の全ての列を, 文字のまま読む関数

    頂点の名前の 001 を 1 に, NA を欠損に変えないため

    Parameters
    ----------
    path: Path
        ファイル
    peek: Peek
        読み方

    Returns
    ----------
    texts: pd.DataFrame
        全ての列が文字の表 (前後の空白は除く. 空の値は空の文字)

    Raises
    ----------
    ValueError
        行ごとに列の数が違う場合
    """
    # 先頭より後で読めない文字があれば, 次の文字コードで読み直す
    order = [peek.encoding] + [e for e in ENCODINGS if e != peek.encoding]
    for encoding in order:
        try:
            texts = pd.read_csv(
                path, sep=r"\s+" if peek.sep == " " else peek.sep,
                encoding=encoding, skiprows=peek.skip,
                header=0 if peek.named else None, dtype=str,
                keep_default_na=False
            )
            break
        except UnicodeDecodeError:
            continue
        except (pd.errors.ParserError, ValueError) as error:
            raise ValueError(uneven_message(path.name, str(error))) from error
    # 列の名前の行より値の行の列が多いと, 多い分が行の名前になる
    uneven = not texts.index.equals(pd.RangeIndex(len(texts)))
    if uneven or len(texts.columns) != len(peek.names):
        raise ValueError(uneven_message(path.name, ""))
    texts.columns = peek.names
    texts = texts.fillna("").apply(lambda column: column.str.strip())

    return texts


def typed_column(texts: pd.Series) -> pd.Series:
    """
    文字の列を, 全ての値が数か真偽値ならその型にする関数

    Parameters
    ----------
    texts: pd.Series
        文字の列

    Returns
    ----------
    typed: pd.Series
        数, 真偽値, 文字のどれかの列 (空の値は欠損)
    """
    # 1 つでも数にならない値があれば文字のまま
    values = texts.where(~texts.isin(EMPTY_WORDS))
    given = values.dropna()
    numbers = pd.to_numeric(given, errors="coerce")
    if len(given) == 0 or numbers.notna().all():
        typed = pd.to_numeric(values)
        return typed
    lowered = given.str.lower()
    if len(given) == len(values) and lowered.isin(["true", "false"]).all():
        typed = lowered == "true"
        return typed

    return values


def read_graph_table(path: Path) -> Table:
    """
    頂点の表か辺の表のファイルを読む関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    table: Table
        値の表と, 文字のまま読んだ表

    Raises
    ----------
    ValueError
        値の行が無い場合と, 表として読めない場合
    """
    # parquet などは普通の表と同じ読み込み
    loader = OTHER_SUFFIXES.get(path.suffix.lower())
    if loader is not None:
        frame = LOADERS[loader].load(path, kind="table").frame
        table = Table(path.name, frame, None)
        return table

    # 文字の表は文字のまま読み, 値の型はその後で決める
    peek = peek_text(path)
    if peek is None:
        raise ValueError(f"{place_name(path)} に、値の行がありません。")
    texts = read_texts(path, peek)
    frame = finish_table(texts.apply(typed_column), {"kind": "table"}).frame
    table = Table(path.name, frame, texts)

    return table


def names_of(table: Table, column: str) -> pd.Series:
    """
    頂点かグラフの名前の列を, 文字で返す関数

    Parameters
    ----------
    table: Table
        読んだ表
    column: str
        列の名前

    Returns
    ----------
    names: pd.Series
        文字の名前 (空の値は欠損. 整数の 1 と 1.0 は同じ名前にする)
    """
    # 文字のファイルは書いてあるとおり
    if table.texts is not None:
        names = table.texts[column]
        names = names.where(names != "")
        return names
    names = table.frame[column].map(category_key, na_action="ignore")

    return names


def peek_table(path: Path) -> Optional[pd.DataFrame]:
    """
    表の先頭だけを読む関数 (辺の表かを, 全ての行を読まずに見るため)

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    frame: Optional[pd.DataFrame]
        先頭の行 (JSON は先頭だけを読めないので None)
    """
    # 文字の表, Excel, parquet の順
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        peek = peek_text(path)
        if peek is None:
            return None
        width = len(peek.names)
        frame = pd.DataFrame(
            [row for row in peek.rows if len(row) == width],
            columns=peek.names
        )
        return frame
    if suffix in (".xlsx", ".xlsm"):
        frame = pd.read_excel(path, nrows=200)
        return frame
    if suffix == ".parquet":
        from pyarrow import parquet

        # 画像などの大きな列を持つ表があるので, 両端の列だけを読む
        with parquet.ParquetFile(path) as opened:
            names = opened.schema_arrow.names
            frame = pd.DataFrame(columns=names)
            pair = edge_columns(names)
            if pair is None:
                return frame
            batch = next(opened.iter_batches(1000, columns=list(pair)), None)
        if batch is not None:
            frame = batch.to_pandas().reindex(columns=names)
        return frame

    return None


def short_names(column: pd.Series) -> Optional[pd.Series]:
    """
    頂点の名前に見える列の値を, 文字で返す関数

    Parameters
    ----------
    column: pd.Series
        列

    Returns
    ----------
    names: Optional[pd.Series]
        文字の値. 長い文か, 全て小数の列 (測った値) か, 空の列なら None
    """
    names = column.dropna().map(category_key)
    if names.empty or names.str.len().max() > NAME_LENGTH:
        return None
    if names.str.fullmatch(r"[+-]?\d*\.\d+(?:[eE][+-]?\d+)?").all():
        return None

    return names


def share_names(first: pd.Series, second: pd.Series) -> bool:
    """
    2 つの列に, 同じ名前が十分に出てくるかを返す関数

    Parameters
    ----------
    first: pd.Series
        名前
    second: pd.Series
        もう一方の名前

    Returns
    ----------
    shared: bool
        種類の少ない方の名前の 1 割以上が, もう一方にも出てくるか
    """
    left, right = set(first), set(second)
    shared = len(left & right) >= SHARED_NAMES * min(len(left), len(right))

    return shared


def linked(
    frame: pd.DataFrame, pair: tuple[str, str], numbers: bool = True
) -> bool:
    """
    2 つの列が, 同じ頂点の集まりを指す名前に見えるかを返す関数

    翻訳の元の文と訳文も source と target と書かれるので, 値も見る

    Parameters
    ----------
    frame: pd.DataFrame
        表 (先頭だけでよい)
    pair: tuple[str, str]
        2 つの列の名前
    numbers: bool = True
        整数の列は, 重なる番号が先頭に無くても頂点の番号とみなすか

    Returns
    ----------
    linked: bool
        整数か短い文字で, 両方の列に出てくる名前があるか
    """
    names = [short_names(frame[name]) for name in pair]
    if names[0] is None or names[1] is None:
        return False
    whole = all(column.str.fullmatch(r"\d+").all() for column in names)
    linked = (numbers and whole) or share_names(*names)

    return linked


def points_to(
    frame: pd.DataFrame, pair: tuple[str, str], other: pd.DataFrame
) -> bool:
    """
    辺の両端の列が, 別の表のどれかの列の名前を指すかを返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        辺の表の先頭
    pair: tuple[str, str]
        辺の両端の列の名前
    other: pd.DataFrame
        頂点の表の先頭

    Returns
    ----------
    found: bool
        両端とも, 別の表の 1 つの列に出てくるか
    """
    ends = [short_names(frame[name]) for name in pair]
    if ends[0] is None or ends[1] is None:
        return False
    columns = (short_names(other[name]) for name in other.columns)
    found = any(
        names is not None and all(share_names(end, names) for end in ends)
        for names in columns
    )

    return found
