"""
頂点の表と辺の表を, 頂点の名前を文字のまま残して読む関数と, どの列が辺の
両端やグラフの番号かを見つける関数

辺だけの表の配布でよくある, 先頭に # の行があるものと, 列の名前の行が無い
ものも読む
"""
import re
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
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

# 日付の形 (期間の始まりと終わりも from と to と書かれる)
DATE_FORM = r"\d{4}[-/.年]\d{1,2}[-/.月]\d{1,2}.*"

# 両端の列が同じ頂点の集まりを指すとみなす, 重なる名前の割合と数の下限
SHARED_NAMES = 0.1
SHARED_COUNT = 3

# 名前の無い列に付ける名前
SOURCE, TARGET, NODE = "source", "target", "node"


# 頂点の名前の列やグラフの番号の列とみなすのに要る, 辺の表と合う割合 (これより
# 多ければみなす). 全てが合うことを求めると, 指す頂点が 1 つ抜けただけの表を読め
# ず, 抜けた頂点を伝えられない
MATCHED = 0.5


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
    # 注釈の行の付いた, 空白区切りの表か
    marked: bool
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


def noted_names(noted: list[str], rows: list[list[str]]) -> bool:
    """
    注釈の最後の行が, 列の名前かを返す関数

    「# road network」のような説明も, 語の数が列の数と同じになることがある

    Parameters
    ----------
    noted: list[str]
        注釈の最後の行を, 値と同じ区切り文字で分けたもの
    rows: list[list[str]]
        先頭の行の値

    Returns
    ----------
    titled: bool
        列の数と同じで, 辺の両端の名前がそろっているか, 頂点の名前の列の値が
        全て違うか (「# bus network」の下の辺では, 同じ頂点が何度も出る)
    """
    if not noted or len(noted) != len(rows[0]):
        return False
    if edge_columns(noted) is not None:
        return True
    node = first_known(noted, NODE_NAMES)
    if node is None:
        return False
    place = noted.index(node)
    values = [row[place] for row in rows if len(row) == len(noted)]
    titled = len(set(values)) == len(values)

    return titled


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
    marked = bool(notes) and sep in (" ", "\t")
    if noted_names(noted, rows):
        peek = Peek(skip, sep, encoding, unique_names(
            [name.strip() for name in noted]
        ), False, False, marked, rows)
    elif without_names(rows):
        peek = Peek(skip, sep, encoding, edge_names(rows), False, True, marked,
                    rows)
    else:
        peek = Peek(skip, sep, encoding, unique_names(
            [name.strip() for name in rows[0]]
        ), True, False, marked, rows[1:])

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
    # 文字のファイルは書いてあるとおり. 整数の後の .0 だけは, 欠けた値のある
    # 表を書き出したときに付くので除く (列ごとに決めると, 名前の混ざり方の
    # 違う両端で, 同じ頂点が別の頂点になる)
    if table.texts is not None:
        names = table.texts[column]
        names = names.where(names != "")
        names = names.str.replace(r"^(-?\d+)\.0+$", r"\1", regex=True)
        return names
    names = table.frame[column].map(category_key, na_action="ignore")

    return names


def named_columns(table: Table, wanted: set[str]) -> dict[str, pd.Series]:
    """
    辺の表が指す頂点の名前の, 半分より多くが入っている列を返す関数

    Parameters
    ----------
    table: Table
        読んだ表
    wanted: set[str]
        辺の表が指す頂点の名前

    Returns
    ----------
    columns: dict[str, pd.Series]
        列の名前から, 文字の名前 (表の列の順)
    """
    columns = {}
    for column in table.frame.columns:
        names = names_of(table, column)
        if len(wanted.intersection(names.dropna())) > MATCHED * len(wanted):
            columns[column] = names

    return columns


def dividing_columns(
    edges: Table, pair: tuple[str, str], tables: list[Table],
    node: Optional[str]
) -> Optional[tuple[str, str]]:
    """
    グラフの番号の列を, 名前でなく値から見つける関数

    頂点の表と辺の表の両方にある列のうち, 分けると頂点の名前が重ならず, 辺の
    両端も同じグラフに入るものを選ぶ. 分け方がいくつもあれば, 最も少ない枚数
    にする (町ごとに 0 から番号を付け直している表なら, 町が 1 枚にあたるため)

    Parameters
    ----------
    edges: Table
        辺の表
    pair: tuple[str, str]
        辺の両端の列
    tables: list[Table]
        辺の表を除いた表
    node: Optional[str]
        設定で選んだ, 頂点の名前の列

    Returns
    ----------
    found: Optional[tuple[str, str]]
        グラフの番号の列と, 頂点の名前の列. 分けなくても頂点の名前が重なら
        ないときは, 1 枚のグラフかもしれないので None
    """
    ends = [names_of(edges, name) for name in pair]
    wanted = {name for end in ends for name in end.dropna().unique()}
    best, found = (MATCHED, False, 0), None
    for table in tables:
        shared = [name for name in table.frame.columns
                  if name in edges.frame.columns and name not in pair]
        columns = named_columns(table, wanted) if shared else {}
        for column, names in columns.items():
            if node not in (None, "", column):
                continue
            size, words = len(names), pd.concat([names, *ends])
            codes, kinds = pd.factorize(words)
            alone = not names.dropna().duplicated().any()
            for group in shared:
                if group == column:
                    continue

                # グラフと名前の番号の組が, 頂点の表で重ならないか. 空の値
                # は, 表をつなぐときに行の数を伝えるので, ここでは除く
                owner = names_of(table, group)
                given = names_of(edges, group)
                owners = pd.factorize(pd.concat([owner, given, given]))[0]
                keys = np.where((owners < 0) | (codes < 0), -1,
                                owners * len(kinds) + codes)
                held = pd.Index(keys[:size][keys[:size] >= 0])
                if held.has_duplicates:
                    continue

                # 両端とも同じグラフの中にある辺の割合, 分けなくても重なら
                # ないか, 枚数の少なさの順. 同じなら左の列
                inside = held.get_indexer(keys[size:]).reshape(2, -1) >= 0
                rank = (float(inside.all(axis=0).mean()), alone,
                        -owner.nunique())
                if rank[0] > MATCHED and rank > best:
                    best, found = rank, None if alone else (group, column)

    return found


def repeated_way(table: Table, column: str) -> str:
    """
    同じ頂点が何行もある頂点の表の, 直し方の文を返す関数

    Parameters
    ----------
    table: Table
        頂点の表
    column: str
        頂点の名前の列

    Returns
    ----------
    way: str
        直し方の文. 分けると名前が重ならなくなる列があれば, その列を挙げる
    """
    # 測った値の列でも, 名前と組にすれば重ならないことが多い. 1 枚に平均で 2 つ
    # 以上の頂点が入る列だけを挙げる
    names, counts = names_of(table, column), {}
    for name in table.frame.columns:
        owner = names_of(table, name)
        both = pd.DataFrame({"graph": owner, "node": names}).dropna()
        if name != column and 2 * owner.nunique() <= len(owner) and (
            not both.duplicated().any()
        ):
            counts[name] = owner.nunique()
    if not counts:
        return ("グラフが 1 枚なら、どちらの値を使うかを決められないので、同じ"
                "頂点を 1 行にまとめてから、選び直してください。2 枚以上あるな"
                "ら、グラフの番号の列 (graph_id) を、頂点の表と辺の表の両方に足"
                "してから、選び直してください。")
    group = min(counts, key=counts.get)
    way = (f"列「{group}」で分けると、同じ頂点は 1 行ずつになります。"
           f"「{group}」がグラフの番号なら、列の名前を graph_id に変えてくださ"
           "い。辺の表にも、どのグラフの辺かを表す graph_id の列が要ります (ど"
           f"のグラフも辺が同じなら、要りません)。「{group}」がグラフの番号でな"
           "ければ、同じ頂点を 1 行にまとめるか、グラフの番号の列 (graph_id) を"
           "足してください。直したら、選び直してください。")

    return way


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
        異なる値の文字. 長い文, 小数 (測った値), 日付, 並び, 空の列なら None
    """
    # 1 つの欄に並びが入った列 (JSON のメールの宛先など) は, 名前ではない
    try:
        values = column.dropna().unique()
    except TypeError:
        return None
    names = pd.Series(values, dtype=object).map(category_key)
    if names.empty or names.str.len().max() > NAME_LENGTH:
        return None
    numbers = pd.to_numeric(names, errors="coerce")
    if numbers.notna().all() and (numbers % 1 != 0).any():
        return None
    if names.str.fullmatch(DATE_FORM).all():
        return None

    return names


def share_names(first: pd.Series, second: pd.Series) -> bool:
    """
    2 つの列に, 同じ名前が十分に出てくるかを返す関数 (異なる値で渡す)

    Parameters
    ----------
    first: pd.Series
        名前
    second: pd.Series
        もう一方の名前

    Returns
    ----------
    shared: bool
        種類の少ない方の名前の 1 割以上で, 3 つ以上が, もう一方にも出てくるか
        (0 と 1 の正解の列は, 番号の列とたまたま重なるため)
    """
    left, right = set(first), set(second)
    least = max(SHARED_NAMES * min(len(left), len(right)), SHARED_COUNT)
    shared = len(left & right) >= least

    return shared


def holds_names(path: Path, wanted: set[str]) -> bool:
    """
    表のどれかの列に, 名前の大半が入っているかを返す関数

    Parameters
    ----------
    path: Path
        表のファイル
    wanted: set[str]
        頂点の名前

    Returns
    ----------
    held: bool
        半分より多くが, 1 つの列に出てくるか
    """
    # 先頭の行だけで足りなければ, 全ての行を見る (大きな網では, 頂点の番号の順に
    # 並んだ表の先頭に, 辺の表の先頭の頂点がほとんど無い)
    head = peek_table(path)
    peek = peek_text(path) if path.suffix.lower() in TEXT_SUFFIXES else None
    tables = [
        lambda: Table(path.name, head, None if peek is None else head),
        lambda: read_graph_table(path) if peek is None else Table(
            path.name, *[read_texts(path, peek)] * 2
        ),
    ]
    for read in tables[head is None:]:
        table = read()
        for column in table.frame.columns:
            names = names_of(table, column).dropna().unique()
            if 2 * len(wanted.intersection(names)) > len(wanted):
                return True

    return False
