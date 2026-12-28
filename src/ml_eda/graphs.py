"""
頂点と辺の表を, つながりを保ったまま読むグラフの読み込みと分析

頂点の名前は, グラフごとに 0 から数えた番号に直し, 元の名前を別に残す.
グラフの大きさはそろえず, 全てのグラフの頂点と辺をつなげた表と, グラフの
区切りの位置で持つ
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, Optional, Union

import numpy as np
import pandas as pd

from ml_eda.data import Data
from ml_eda.demonstrations import inside
from ml_eda.graphtables import (
    EDGE_SUFFIXES, GRAPH_NAMES, NODE_NAMES, OTHER_SUFFIXES, TEXT_SUFFIXES,
    Table, dividing_columns, edge_columns, first_known, holds_names,
    named_columns, names_of, peek_table, peek_text, plain_name,
    read_graph_table, repeated_way, share_names, short_names
)
from ml_eda.loaders import (
    Loader, json_frame, place_name, read_head, register_loader, unique_names
)

# 1 枚を 1 行にした表の列の名前
GRAPH_COLUMN = "graph"
NODES_COLUMN = "nodes"
EDGES_COLUMN = "edges"
NETWORK_COLUMN = "network"

# フォルダの中の表の数の上限 (頂点, 辺, グラフの 3 つより多いものは, 1 枚ごとに
# 分けたファイルか, 種類の違う頂点の表)
MAX_TABLES = 3

# 列の名前の無い表を, 辺の表とみなす列の数の上限 (これより多いものは, 数を
# 並べた行列とみなす)
GUESSED_WIDTH = 4

# 説明の文のファイルの名前の始まり
README_NAMES = ("readme", "license", "licence", "citation")

# 文に出す例の数
EXAMPLES = 3

# 列の統計を求める行の数の上限
COLUMN_ROWS = 100_000


@dataclass
class Graphs:
    # 全てのグラフをつなげた頂点の値と, グラフごとの始まりの位置 (最後は全体の
    # 数. 全てのグラフが同じ頂点の表を使うなら None で, 表は 1 枚分)
    nodes: pd.DataFrame
    node_starts: Optional[np.ndarray]
    # 頂点の元の名前 (nodes の行の順)
    node_names: np.ndarray
    # 全てのグラフをつなげた辺の値と, グラフごとの始まりの位置 (持ち方は頂点と
    # 同じ)
    edges: pd.DataFrame
    edge_starts: Optional[np.ndarray]
    # 辺の始まりと終わりの頂点の, グラフの中の番号 (0 から. edges の行の順)
    src: np.ndarray
    dst: np.ndarray
    # グラフの元の名前
    names: list[str]
    # グラフごとの, 元の網の番号 (頂点の名前と辺のつながりが同じなら同じ番号.
    # 辺の向きは見ない)
    networks: np.ndarray

    def __len__(self) -> int:
        """
        グラフの数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        count: int
            グラフの数
        """
        count = len(self.names)

        return count

    def span(self, part: str, index: int) -> slice:
        """
        1 枚のグラフの頂点か辺が, つなげた表のどこにあるかを返す関数

        Parameters
        ----------
        part: str
            nodes か edges
        index: int
            グラフの番号 (0 から)

        Returns
        ----------
        span: slice
            行の範囲
        """
        starts = self.node_starts if part == "nodes" else self.edge_starts
        if starts is None:
            span = slice(0, len(getattr(self, part)))
        else:
            span = slice(int(starts[index]), int(starts[index + 1]))

        return span

    def take(self, index: int) -> dict[str, Any]:
        """
        1 枚のグラフを返す関数

        Parameters
        ----------
        index: int
            グラフの番号 (0 から)

        Returns
        ----------
        graph: dict[str, Any]
            頂点の名前 (names), 頂点の値の表 (nodes), 辺の両端の頂点の番号
            (src と dst), 辺の値の表 (edges)
        """
        if not 0 <= index < len(self):
            raise IndexError(f"グラフ {index} はありません。")
        held, joined = self.span("nodes", index), self.span("edges", index)
        graph = {
            "names": self.node_names[held],
            "nodes": self.nodes.iloc[held].reset_index(drop=True),
            "src": self.src[joined], "dst": self.dst[joined],
            "edges": self.edges.iloc[joined].reset_index(drop=True),
        }

        return graph


class Rows(NamedTuple):
    # グラフごとの並びにした行の番号
    order: np.ndarray
    # グラフごとの始まりの位置 (全てのグラフで同じ表なら None)
    starts: Optional[np.ndarray]
    # 並べた後の, 行ごとのグラフの番号
    owner: np.ndarray


class Parts(NamedTuple):
    # 辺の表, 頂点の表 (無ければ None), グラフの表 (無ければ None)
    edges: Table
    nodes: Optional[Table]
    graphs: Optional[Table]


def graph_files(root: Path) -> list[Path]:
    """
    フォルダの直下の, 表のファイルを名前の順に返す関数

    Parameters
    ----------
    root: Path
        フォルダ

    Returns
    ----------
    files: list[Path]
        表のファイル (隠しのファイルと, README などの説明の文は除く)
    """
    suffixes = TEXT_SUFFIXES + tuple(OTHER_SUFFIXES)
    files = sorted(
        file for file in root.iterdir()
        if file.is_file() and file.suffix.lower() in suffixes
        and not file.name.startswith(".")
        and not file.name.lower().startswith(README_NAMES)
    )

    return files


def edge_score(path: Path) -> float:
    """
    ファイルが辺の表に見える確率を返す関数

    source と target, from と to は, 出どころと正解, 期間の始まりと終わりなどの
    普通の表にもある名前なので, 列の名前だけでは普通の表を先にし, 選び直せる
    ように候補に残す

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    score: float
        確率 (置き方で辺の表だと分かるものだけ, 普通の表より高い)
    """
    # 辺の両端の列があり, 値が名前の形か
    frame = peek_table(path)
    pair = None if frame is None else edge_columns(list(frame.columns))
    if pair is None:
        return 0.0
    names = [short_names(frame[name]) for name in pair]
    if names[0] is None or names[1] is None:
        return 0.0

    # 拡張子, 注釈の付いた空白区切りの一覧, グラフの番号の列が目印. 列の名前が
    # 無い表は, 注釈があっても, 両端に同じ名前が出てくるものだけ
    suffix = path.suffix.lower()
    peek = peek_text(path) if suffix in TEXT_SUFFIXES else None
    guessed = peek is not None and peek.guessed
    marked = peek is not None and peek.marked
    if suffix in EDGE_SUFFIXES:
        score = 0.95
    elif guessed and len(peek.names) > GUESSED_WIDTH:
        score = 0.0
    elif guessed:
        score = 0.95 if marked and share_names(*names) else 0.05
    else:
        grouped = first_known(list(frame.columns), GRAPH_NAMES) is not None
        score = 0.95 if marked or grouped else 0.3

    return score


def sniff_graph(
    path: Path, from_column: Any = None, to_column: Any = None
) -> float:
    """
    頂点と辺の表として読めるかの確率を返す関数

    Parameters
    ----------
    path: Path
        ファイルかフォルダ
    from_column: Any = None
        選んだ, 辺の始まりの列
    to_column: Any = None
        選んだ, 辺の終わりの列

    Returns
    ----------
    score: float
        確率 (辺の両端の列を選んでいれば 1. 選び間違いは, 読むときに直し方と一
        緒に伝える)
    """
    if from_column or to_column:
        score = float(bool(table_files(path)))
        return score

    # ファイルは辺の表だけ
    if path.is_file():
        score = edge_score(path)
        return score

    # フォルダは, 直下の表の 1 つだけが辺の表で, 他の表に頂点が並ぶもの.
    # 1 つしか無い表は, フォルダを開いて選ぶ (普通の表としても読めるため)
    files = graph_files(path)
    if not 2 <= len(files) <= MAX_TABLES or (path / "dataset.yaml").is_file():
        return 0.0
    edges = edge_files(files)
    if len(edges) != 1 or not names_listed(edges[0], files):
        return 0.0
    others = [item for item in path.iterdir()
              if item not in files and not item.name.startswith(".")
              and not item.name.lower().startswith(README_NAMES)]
    score = 0.5 if others else 0.95

    return score


def table_files(path: Path) -> list[Path]:
    """
    頂点と辺の表として読むかもしれない, 表のファイルを返す関数

    Parameters
    ----------
    path: Path
        ファイルかフォルダ

    Returns
    ----------
    files: list[Path]
        表のファイル (書き出したデータセットのフォルダなら空)
    """
    if path.is_file():
        known = path.suffix.lower() in TEXT_SUFFIXES + tuple(OTHER_SUFFIXES)
        files = [path] if known else []
        return files
    files = [] if (path / "dataset.yaml").is_file() else graph_files(path)

    return files


def graph_tables(path: Union[str, Path]) -> dict[str, list[str]]:
    """
    頂点と辺の表として読むときに選べる列を, 表ごとに返す関数

    大きな表でもすぐに返るように, 表の先頭だけを読む

    Parameters
    ----------
    path: Union[str, Path]
        ファイルかフォルダ

    Returns
    ----------
    tables: dict[str, list[str]]
        表のファイルの名前から, 列の名前 (先頭だけでは列の分からない表は空の並
        び). 表が無いか, 多すぎてグラフとして読めないフォルダなら空

    Raises
    ----------
    FileNotFoundError
        場所が無い場合
    """
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"{place_name(target)} がありません。")
    files = table_files(target)
    tables = {
        file.name: record_names(file) if OTHER_SUFFIXES.get(
            file.suffix.lower()
        ) == "json" else columns_in(file) for file in files
    } if len(files) <= MAX_TABLES else {}

    return tables


def record_names(file: Path) -> list[str]:
    """
    JSON の列の名前を, 先頭だけを読んで返す関数

    Parameters
    ----------
    file: Path
        JSON のファイル

    Returns
    ----------
    names: list[str]
        列の名前 (壊れていて読めないものと, 大きくて先頭にレコードが並んでいな
        いものは空)
    """
    # 小さいファイルは, 読み込みと同じ読み方
    head = read_head(file)
    text = head.decode("utf-8-sig", errors="ignore").strip()
    if len(head) == file.stat().st_size:
        lines = file.suffix.lower() in (".jsonl", ".ndjson")
        try:
            frame = json_frame(text, lines, None, {})
        except Exception:
            return []
        names = [str(name) for name in frame.columns]
        return names

    # 大きいファイルは, 先頭で切れていないレコードだけ
    text, decoder, rows = text.removeprefix("["), json.JSONDecoder(), []
    while text := text.lstrip(", \t\r\n"):
        try:
            row, end = decoder.raw_decode(text)
        except json.JSONDecodeError:
            break
        if not isinstance(row, dict):
            return []
        rows.append(row)
        text = text[end:]
    names = [str(name) for name in pd.json_normalize(rows).columns]

    return names


def columns_in(file: Path) -> list[str]:
    """
    表のファイルの列の名前を, 先頭だけを読んで返す関数

    Parameters
    ----------
    file: Path
        表のファイル

    Returns
    ----------
    names: list[str]
        列の名前 (壊れていて読めない表と, 先頭だけを読めない JSON は空)
    """
    try:
        frame = peek_table(file)
    except Exception:
        return []
    names = [] if frame is None else [str(name) for name in frame.columns]

    return names


def edge_files(files: list[Path]) -> list[Path]:
    """
    辺の両端の列を持つ表のファイルを選ぶ関数

    Parameters
    ----------
    files: list[Path]
        表のファイル

    Returns
    ----------
    found: list[Path]
        辺の両端の列を持つもの
    """
    found = [file for file in files if edge_columns(columns_in(file))]

    return found


def part_files(edges: Path, files: list[Path]) -> list[Path]:
    """
    頂点かグラフの表かもしれないファイルを選ぶ関数

    Parameters
    ----------
    edges: Path
        辺の両端の列を持つ表のファイル
    files: list[Path]
        フォルダの表のファイル

    Returns
    ----------
    parts: list[Path]
        辺の表と, 同じ表を分けたものに見える表 (id と target だけの提出の見本
        など) を除いたもの
    """
    columns = columns_in(edges)
    ends = {plain_name(name) for name in edge_columns(columns)}
    held = {plain_name(name) for name in columns}
    parts = []
    for file in files:
        names = {plain_name(name) for name in columns_in(file)}
        if file != edges and not (names & ends and names <= held):
            parts.append(file)

    return parts


def names_listed(edges: Path, files: list[Path]) -> bool:
    """
    辺の表の両端の名前の大半が, 同じフォルダの別の表に並んでいるかを返す関数

    Parameters
    ----------
    edges: Path
        辺の両端の列を持つ表のファイル
    files: list[Path]
        フォルダの表のファイル

    Returns
    ----------
    listed: bool
        頂点の表があるか. グラフの番号の列が両方の表にある場合も含む
    """
    frame = peek_table(edges)
    texts = frame if edges.suffix.lower() in TEXT_SUFFIXES else None
    wanted = end_names(Table(edges.name, frame, texts),
                       edge_columns(list(frame.columns)))
    grouped = first_known(list(frame.columns), GRAPH_NAMES) is not None
    for file in part_files(edges, files):
        if grouped and first_known(columns_in(file), GRAPH_NAMES) is not None:
            return True
        if holds_names(file, wanted):
            return True

    return False


def folder_hint(files: list[Path]) -> str:
    """
    まとめて読めない表のフォルダで, グラフとして読む方法の案内を返す関数

    Parameters
    ----------
    files: list[Path]
        フォルダの直下の表のファイル

    Returns
    ----------
    hint: str
        案内の文 (同じ表を分けたものに見えるフォルダでは空の文字)
    """
    edges = edge_files(files)
    if not 2 <= len(files) <= MAX_TABLES or len(edges) > 1:
        return ""
    if not edges:
        return ("頂点の表と辺の表なら、辺の両端の列の名前を source と target に"
                "するか、読み込みの設定で「辺の始まりの列」と「辺の終わりの列」"
                "を選ぶと、1 つのグラフとして読めます。")
    if not part_files(edges[0], files):
        return ""
    hint = (f"頂点の表と辺の表なら、{edges[0].name} の両端の名前を、頂点の表の"
            "名前とそろえると、1 つのグラフとして読めます。")

    return hint


def examples(values: Any) -> str:
    """
    名前の例を, 「」で囲んで並べた文を返す関数

    Parameters
    ----------
    values: Any
        名前の並び

    Returns
    ----------
    text: str
        異なる名前を先頭から 3 つまで
    """
    names = list(dict.fromkeys(str(value) for value in values))
    text = "、".join(f"「{name}」" for name in names[:EXAMPLES])
    if len(names) > EXAMPLES:
        text += " など"

    return text


def chosen_column(table: Table, column: Any, label: str) -> Optional[str]:
    """
    読み込みの設定で選んだ列を返す関数

    Parameters
    ----------
    table: Table
        読んだ表
    column: Any
        設定の値 (選んでいなければ None か空の文字)
    label: str
        エラーに書く表の呼び名

    Returns
    ----------
    chosen: Optional[str]
        列の名前 (選んでいなければ None)

    Raises
    ----------
    ValueError
        選んだ列が表に無い場合
    """
    if column in (None, ""):
        return None
    if column not in table.frame.columns:
        raise ValueError(
            f"{label} ({table.name}) に列「{column}」がありません (列: "
            f"{'、'.join(str(item) for item in table.frame.columns)})。"
        )
    chosen = str(column)

    return chosen


def edge_pair(table: Table, options: dict) -> Optional[tuple[str, str]]:
    """
    表の中の, 辺の両端の列を返す関数

    Parameters
    ----------
    table: Table
        読んだ表
    options: dict
        読み込みの設定 (from_column と to_column)

    Returns
    ----------
    pair: Optional[tuple[str, str]]
        辺の始まりと終わりの列 (無ければ None)

    Raises
    ----------
    ValueError
        設定の片方だけを選んだ場合と, 同じ列を選んだ場合
    """
    # 選んだ 2 つの列があれば, その表が辺の表
    chosen = [options.get("from_column"), options.get("to_column")]
    if any(item not in (None, "") for item in chosen):
        if chosen[0] == chosen[1] or None in chosen or "" in chosen:
            raise ValueError(
                "読み込みの設定の「辺の始まりの列」と「辺の終わりの列」は、"
                "違う列を 2 つとも選んでください。"
            )
        pair = (str(chosen[0]), str(chosen[1]))
        return pair if set(pair) <= set(table.frame.columns) else None
    pair = edge_columns(list(table.frame.columns))

    return pair


def pick_edges(tables: list[Table], options: dict) -> int:
    """
    読んだ表のうち, どれが辺の表かを返す関数

    Parameters
    ----------
    tables: list[Table]
        読んだ表
    options: dict
        読み込みの設定

    Returns
    ----------
    index: int
        辺の表の位置

    Raises
    ----------
    ValueError
        辺の表が無い場合, 2 つ以上ある場合と, 辺が 1 本も無い場合
    """
    found = [index for index, table in enumerate(tables)
             if edge_pair(table, options) is not None]
    if len(found) == 1:
        if len(tables[found[0]].frame) == 0:
            raise ValueError(
                f"辺の表 ({tables[found[0]].name}) に、辺が 1 本もありません。"
            )
        return found[0]
    chosen = [options.get("from_column"), options.get("to_column")]
    picked = f"選んだ列「{chosen[0]}」と「{chosen[1]}」"
    names = "、".join(tables[index].name for index in found)
    if found and all(chosen):
        raise ValueError(
            f"{picked}のある表が {len(found)} つあり ({names})、どれが辺の表か"
            "を決められません。辺の表だけにある列を選び直すか、使わない表を"
            "フォルダから外してください。"
        )
    if found:
        raise ValueError(
            f"辺の両端の列を持つ表が {len(found)} つあります ({names})。1 つの"
            "表にまとめ、辺の種類かグラフの番号 (graph_id) の列を足してから、"
            "選び直してください。"
        )
    columns = "、".join(
        f"{table.name}: {', '.join(str(name) for name in table.frame.columns)}"
        for table in tables
    )
    if all(chosen):
        raise ValueError(
            f"{picked}の両方がある表がありません ({columns})。読み込みの設定の"
            "「辺の始まりの列」と「辺の終わりの列」で、辺の表の 2 つの列を選び"
            "直してください。"
        )
    raise ValueError(
        f"辺の両端の頂点を書いた 2 つの列が見つかりません ({columns})。列の"
        "名前を source と target にするか、読み込みの設定で「辺の始まりの列」と"
        "「辺の終わりの列」を選んでください。"
    )


def node_column(
    table: Table, ends: set[str], group: Optional[str], options: dict
) -> Optional[str]:
    """
    頂点の表の, 頂点の名前の列を返す関数

    名前で決めず, 辺の表が指す名前を最も多く含む列を選ぶ. 頂点の表には番号と
    駅名のように名前になる列が 2 つあることが多く, どちらで指すかは辺の表で
    決まるため

    Parameters
    ----------
    table: Table
        読んだ表
    ends: set[str]
        辺の表が指す頂点の名前
    group: Optional[str]
        グラフの番号の列
    options: dict
        読み込みの設定 (node_column)

    Returns
    ----------
    column: Optional[str]
        列の名前 (どの列も辺の表と合わなければ None)
    """
    chosen = chosen_column(table, options.get("node_column"), "頂点の表")
    if chosen is not None:
        return chosen

    # 重なる名前の割合, 知っている名前か, 左からの順
    best, column = (0.0, 0, 0), None
    for index, name in enumerate(table.frame.columns):
        if name == group:
            continue
        known = plain_name(name) in NODE_NAMES
        names = names_of(table, name)
        owner = names if group is None else [names_of(table, group), names]
        repeated = names.groupby(owner).size().max() if len(names) else 0
        if not known and not repeated == 1:
            continue
        shared = len(ends & set(names.dropna())) / max(len(ends), 1)
        rank = (shared, int(known), -index)
        if shared > 0 and rank > best:
            best, column = rank, name

    return column


def group_column(table: Table, options: dict) -> Optional[str]:
    """
    表の, グラフの番号の列を返す関数

    Parameters
    ----------
    table: Table
        読んだ表
    options: dict
        読み込みの設定 (graph_column)

    Returns
    ----------
    column: Optional[str]
        列の名前 (無ければ None)
    """
    chosen = options.get("graph_column")
    if chosen in table.frame.columns:
        return chosen
    column = first_known(list(table.frame.columns), GRAPH_NAMES)

    return column


def divided_options(tables: list[Table], options: dict) -> dict:
    """
    グラフの番号の列を名前から決められないときに, 値から見つけた列を設定に
    足して返す関数

    Parameters
    ----------
    tables: list[Table]
        読んだ表
    options: dict
        読み込みの設定

    Returns
    ----------
    filled: dict
        読み込みの設定 (見つかれば graph_column と node_column を足す)
    """
    known = [group_column(table, options) for table in tables]
    if options.get("graph_column") or any(known):
        return options
    position = pick_edges(tables, options)
    edges = tables[position]
    found = dividing_columns(
        edges, edge_pair(edges, options),
        [table for table in tables if table is not edges],
        options.get("node_column")
    )
    if found is None:
        return options
    filled = {**options, "graph_column": found[0], "node_column": found[1]}

    return filled


def end_names(table: Table, pair: tuple[str, str]) -> set[str]:
    """
    辺の表が指す頂点の名前を集める関数

    Parameters
    ----------
    table: Table
        辺の表
    pair: tuple[str, str]
        辺の両端の列

    Returns
    ----------
    ends: set[str]
        頂点の名前
    """
    ends: set[str] = set()
    for name in pair:
        ends.update(names_of(table, name).dropna().unique())

    return ends


def sort_tables(tables: list[Table], options: dict) -> Parts:
    """
    読んだ表を, 辺, 頂点, グラフの表に分ける関数

    Parameters
    ----------
    tables: list[Table]
        読んだ表
    options: dict
        読み込みの設定

    Returns
    ----------
    parts: Parts
        辺, 頂点, グラフの表

    Raises
    ----------
    ValueError
        どれにも見えない表と, 頂点の表が 2 つある場合
    """
    # 辺の表が指す名前を含む表が頂点の表. 残りはグラフの番号が 1 行ずつの表
    position = pick_edges(tables, options)
    edges = tables[position]
    pair = edge_pair(edges, options)
    ends = end_names(edges, pair)
    nodes, graphs = [], []
    for index, table in enumerate(tables):
        if index == position:
            continue
        group = group_column(table, options)
        one_each = group is not None and names_of(table, group).is_unique
        if one_each and first_known(
            [name for name in table.frame.columns if name != group],
            NODE_NAMES[:7]
        ) is None:
            graphs.append(table)
        elif node_column(table, ends, group, options) is not None:
            nodes.append(table)
        else:
            # 指す名前の列はあるが, 同じ名前が何行もあるもの
            for column, names in named_columns(table, ends).items():
                owner = None if group is None else pd.factorize(
                    names_of(table, group)[names.notna()]
                )[0]
                check_repeated_nodes(*pd.factorize(names.dropna()), table,
                                     column, owner)
            columns = "、".join(str(name) for name in table.frame.columns)
            raise ValueError(
                f"{table.name} のどの列 ({columns}) にも、辺の表 ({edges.name}) "
                f"が指す頂点 ({examples(sorted(ends))}) がありません。頂点の名前を"
                "そろえるか、関係の無い表ならフォルダから外してください。1 つの表"
                "だけを使うなら、フォルダを開いてそのファイルを選んでください。"
            )
    if len(nodes) > 1 or len(graphs) > 1:
        names = "、".join(table.name for table in max(nodes, graphs, key=len))
        raise ValueError(
            f"頂点の表に見える表が 2 つあります ({names})。種類の違う頂点を持つ"
            "グラフは、まだ読めません。1 つの表にまとめ、種類の列を足してください。"
            if len(nodes) > 1 else
            f"グラフの表に見える表が 2 つあります ({names})。1 つの表にまとめて"
            "ください。"
        )
    parts = Parts(edges, nodes[0] if nodes else None,
                  graphs[0] if graphs else None)

    return parts


def group_rows(groups: Optional[np.ndarray], count: int, rows: int) -> Rows:
    """
    行をグラフごとに並べ, 始まりの位置を求める関数

    Parameters
    ----------
    groups: Optional[np.ndarray]
        行ごとのグラフの番号 (全てのグラフで同じ表なら None)
    count: int
        グラフの数
    rows: int
        行の数

    Returns
    ----------
    placed: Rows
        行の順, 始まりの位置, 行ごとのグラフの番号
    """
    # グラフが 1 枚なら, 全ての行がそのグラフ
    if groups is None and count > 1:
        placed = Rows(np.arange(rows), None, np.zeros(rows, dtype=np.int64))
        return placed
    owner = np.zeros(rows, dtype=np.int64) if groups is None else groups
    order = np.argsort(owner, kind="stable")
    sizes = np.bincount(owner, minlength=count)
    starts = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    placed = Rows(order, starts, owner[order])

    return placed


def filled_names(
    table: Table, columns: tuple[Optional[str], ...], label: str
) -> list[np.ndarray]:
    """
    名前の列を読み, 空の値があれば止める関数

    Parameters
    ----------
    table: Table
        読んだ表
    columns: tuple[Optional[str], ...]
        列の名前 (無いものは None で, 読まない)
    label: str
        エラーに書く表の呼び名

    Returns
    ----------
    names: list[np.ndarray]
        列ごとの, 文字の名前の配列

    Raises
    ----------
    ValueError
        空の値がある場合
    """
    columns = tuple(column for column in columns if column is not None)
    names = [names_of(table, column) for column in columns]
    empty = np.logical_or.reduce([column.isna() for column in names])
    if empty.any():
        shown = "、".join(f"「{column}」" for column in columns)
        raise ValueError(
            f"{label} ({table.name}) の {int(empty.sum()):,} 行は、列 {shown} が"
            "空です。値を入れるか、その行を消してから、選び直してください。"
        )
    names = [column.to_numpy(dtype=object) for column in names]

    return names


def name_order(names: np.ndarray, owner: np.ndarray) -> np.ndarray:
    """
    頂点の表が無いときの, 頂点の並べ方を返す関数

    Parameters
    ----------
    names: np.ndarray
        頂点の名前 (初めに出てきた順)
    owner: np.ndarray
        頂点ごとのグラフの番号

    Returns
    ----------
    order: np.ndarray
        行の順. 番号の名前は小さい順, 文字の名前は初めに出てきた順
    """
    text = pd.Series(names, dtype=object).astype(str)
    if text.str.fullmatch(r"\d{1,18}").all():
        order = np.lexsort([text.astype(np.int64).to_numpy(), owner])
        return order
    order = np.argsort(owner, kind="stable")

    return order


def check_same_nodes(
    codes: np.ndarray, placed: Rows, names: list[str], name: str
) -> np.ndarray:
    """
    辺の表を全てのグラフで使うときに, 頂点の順をそろえる関数

    Parameters
    ----------
    codes: np.ndarray
        頂点の行ごとの, 名前の番号
    placed: Rows
        頂点の行のグラフごとの並び
    names: list[str]
        グラフの名前
    name: str
        頂点の表のファイルの名前

    Returns
    ----------
    order: np.ndarray
        どのグラフも 1 枚目と同じ頂点の順にした, 行の番号

    Raises
    ----------
    ValueError
        グラフごとに頂点が違う場合
    """
    # 1 枚目の頂点の順を全体の順にする. 1 枚目に無い頂点は後ろに置かれて合わない
    starts, held = placed.starts, codes[placed.order]
    first = held[:starts[1]]
    rank = np.full(codes.max() + 1 if len(codes) else 1, len(codes))
    rank[first] = np.arange(len(first))
    order = np.lexsort([rank[held], placed.owner])
    lined = held[order]
    sizes = np.diff(starts)
    for index in range(1, len(sizes)):
        part = lined[starts[index]:starts[index + 1]]
        if sizes[index] != len(first) or not np.array_equal(part, first):
            raise ValueError(
                f"辺の表に graph_id の列が無いので、全てのグラフで同じ辺を使い"
                f"ますが、頂点の表 ({name}) の頂点がグラフごとに違います "
                f"(例: グラフ「{names[0]}」と「{names[index]}」)。頂点をそろえる"
                "か、辺の表にも graph_id の列を足してください。"
            )

    return placed.order[order]


def hashed(values: np.ndarray, seed: int) -> np.ndarray:
    """
    整数を, 足し合わせても重なりにくい 64 ビットの数にする関数

    Parameters
    ----------
    values: np.ndarray
        0 以上の整数
    seed: int
        混ぜ方を変える数

    Returns
    ----------
    mixed: np.ndarray
        混ぜた数
    """
    # splitmix64 の混ぜ方. あふれた桁は捨てる
    mixed = values.astype(np.uint64) + np.uint64(seed)
    mixed = mixed + np.uint64(0x9E3779B97F4A7C15)
    mixed = (mixed ^ (mixed >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    mixed = (mixed ^ (mixed >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    mixed = mixed ^ (mixed >> np.uint64(31))

    return mixed


def network_codes(
    nodes: tuple[np.ndarray, Optional[np.ndarray]],
    edges: tuple[np.ndarray, Optional[np.ndarray]], count: int
) -> np.ndarray:
    """
    頂点の名前と辺のつながりが同じグラフに, 同じ番号を付ける関数

    行の順と辺の向きには依らない (向きは, 渡す側でそろえる). 頂点の番号だけを
    付け替えたものは, 違う網とする

    Parameters
    ----------
    nodes: tuple[np.ndarray, Optional[np.ndarray]]
        頂点の名前の番号と, グラフごとの始まりの位置
    edges: tuple[np.ndarray, Optional[np.ndarray]]
        辺の両端の名前の番号を, 小さい方を先にして 1 つにした数と, グラフごとの
        始まりの位置
    count: int
        グラフの数

    Returns
    ----------
    codes: np.ndarray
        グラフごとの網の番号 (0 から, 初めに出てきた順)
    """
    # グラフごとに, 混ぜた数の合計を 2 通り作って比べる. 1 枚分の表を全ての
    # グラフで使うなら, その分は同じ
    columns = {}
    for part, (values, starts) in enumerate((nodes, edges)):
        if starts is None:
            continue
        columns[f"{part}-size"] = np.diff(starts)
        for seed in (1, 2):
            total = np.concatenate([
                np.zeros(1, dtype=np.uint64),
                np.cumsum(hashed(hashed(values, seed), 7 * seed),
                          dtype=np.uint64)
            ])
            columns[f"{part}-{seed}"] = total[starts[1:]] - total[starts[:-1]]
    if not columns:
        codes = np.zeros(count, dtype=np.int64)
        return codes
    table = pd.DataFrame(columns)
    codes = table.groupby(list(table), sort=False).ngroup().to_numpy()

    return codes


class Joined(NamedTuple):
    # 頂点の表の行の順 (頂点の表が無ければ None) と, グラフごとの始まりの位置
    order: Optional[np.ndarray]
    starts: Optional[np.ndarray]
    # 並べた後の頂点ごとの, グラフと名前の番号を 1 つにした数
    keys: np.ndarray


def value_frame(
    table: Table, used: tuple[Optional[str], ...], order: np.ndarray
) -> pd.DataFrame:
    """
    名前の列を除いた値の表を, 決めた行の順で返す関数

    Parameters
    ----------
    table: Table
        読んだ表
    used: tuple[Optional[str], ...]
        名前とグラフの番号の列 (無いものは None)
    order: np.ndarray
        行の順

    Returns
    ----------
    frame: pd.DataFrame
        値の表
    """
    dropped = [name for name in used if name is not None]
    frame = table.frame.drop(columns=dropped).iloc[order]
    frame = frame.reset_index(drop=True)

    return frame


def seen_nodes(
    ends: list[np.ndarray], owner: np.ndarray, words: np.ndarray, count: int
) -> Joined:
    """
    頂点の表が無いときに, 辺に出てくる頂点を並べる関数

    Parameters
    ----------
    ends: list[np.ndarray]
        辺の始まりと終わりの, 名前の番号
    owner: np.ndarray
        辺ごとのグラフの番号
    words: np.ndarray
        番号ごとの名前
    count: int
        グラフの数

    Returns
    ----------
    joined: Joined
        頂点の並び
    """
    total = max(len(words), 1)
    keys = pd.unique(np.stack(
        [owner * total + end for end in ends], axis=1
    ).ravel())
    keys = keys[name_order(words[keys % total], keys // total)]
    placed = group_rows(keys // total, count, len(keys))
    joined = Joined(None, placed.starts, keys)

    return joined


def listed_nodes(
    table: Table, column: str, codes: np.ndarray, owner: Optional[np.ndarray],
    words: np.ndarray, names: list[str], same_edges: bool
) -> Joined:
    """
    頂点の表の行を, グラフごとに並べる関数

    Parameters
    ----------
    table: Table
        頂点の表
    column: str
        頂点の名前の列
    codes: np.ndarray
        頂点の行ごとの, 名前の番号
    owner: Optional[np.ndarray]
        頂点の行ごとの, グラフの番号 (列が無ければ None)
    words: np.ndarray
        番号ごとの名前
    names: list[str]
        グラフの名前
    same_edges: bool
        1 枚分の辺の表を全てのグラフで使うか

    Returns
    ----------
    joined: Joined
        頂点の並び
    """
    check_repeated_nodes(codes, words, table, column, owner)
    placed = group_rows(owner, len(names), len(codes))
    order = placed.order
    if same_edges and placed.starts is not None:
        order = check_same_nodes(codes, placed, names, table.name)
    keys = placed.owner * max(len(words), 1) + codes[order]
    joined = Joined(order, placed.starts, keys)

    return joined


def join_graphs(
    parts: Parts, columns: dict[str, Optional[str]], stem: str
) -> Graphs:
    """
    辺と頂点の表を, 番号でつないだグラフにする関数

    Parameters
    ----------
    parts: Parts
        辺, 頂点, グラフの表
    columns: dict[str, Optional[str]]
        役割ごとの列の名前 (from, to, edge_graph, node, node_graph)
    stem: str
        グラフが 1 枚のときの名前

    Returns
    ----------
    graphs: Graphs
        グラフ

    Raises
    ----------
    ValueError
        頂点の表に無い頂点を指す辺がある場合, 同じ頂点が頂点の表に 2 行以上
        ある場合, 名前が空の場合
    """
    # 名前の列. グラフの番号は, 初めに出てきた順
    edges, nodes = parts.edges, parts.nodes
    used = (columns["from"], columns["to"], columns["edge_graph"])
    left, right, *edge_group = filled_names(edges, used, "辺の表")
    held, node_used = [], (columns["node"], columns["node_graph"])
    if nodes is not None:
        held = filled_names(nodes, node_used, "頂点の表")
    groups = [*held[1:], *edge_group]
    owners, names = (pd.factorize(np.concatenate(groups)) if groups
                     else (None, [stem]))
    names = [str(name) for name in names]
    node_owner = owners[:len(held[0])] if held[1:] else None
    edge_owner = owners[-len(left):] if edge_group else None

    # 頂点の名前を, 全てのグラフで通した番号にする
    codes, words = pd.factorize(np.concatenate([left, right, *held[:1]]))
    size, total = len(left), max(len(words), 1)
    placed = group_rows(edge_owner, len(names), size)
    ends = [codes[:size][placed.order], codes[size:2 * size][placed.order]]
    if nodes is None:
        joined = seen_nodes(ends, placed.owner, words, len(names))
        frame = pd.DataFrame(index=pd.RangeIndex(len(joined.keys)))
    else:
        joined = listed_nodes(nodes, columns["node"], codes[2 * size:],
                              node_owner, words, names, placed.starts is None)
        frame = value_frame(nodes, node_used, joined.order)

    # 辺の両端が頂点の並びのどこにあるか. 1 枚分の頂点の表を全てのグラフで
    # 使うなら, どのグラフの辺も同じ並びを指す
    owner = placed.owner if joined.starts is not None else 0 * placed.owner
    index = pd.Index(joined.keys)
    spots = [index.get_indexer(owner * total + end) for end in ends]
    if nodes is not None:
        labels = None if node_owner is None else np.array(names)[owner]
        check_missing_nodes(spots, [words[end] for end in ends], labels,
                            edges.name, nodes.name)
    code = joined.keys % total

    # 同じ網の判定だけは, 辺の向きを見ない (両端の小さい番号を先にする)
    tips = [code[spot] for spot in spots]
    pairs = np.minimum(*tips) * total + np.maximum(*tips)
    first = 0 if joined.starts is None else joined.starts[owner]
    graphs = Graphs(
        nodes=frame, node_starts=joined.starts,
        node_names=np.asarray(words[code], dtype=object),
        edges=value_frame(edges, used, placed.order),
        edge_starts=placed.starts,
        src=(spots[0] - first).astype(np.int64),
        dst=(spots[1] - first).astype(np.int64), names=names,
        networks=network_codes(
            (code, joined.starts), (pairs, placed.starts), len(names)
        ),
    )

    return graphs


def check_repeated_nodes(
    codes: np.ndarray, words: np.ndarray, table: Table, column: str,
    groups: Optional[np.ndarray] = None
) -> None:
    """
    1 枚のグラフに同じ頂点が 2 行以上あれば止める関数

    Parameters
    ----------
    codes: np.ndarray
        頂点の行ごとの, 名前の番号
    words: np.ndarray
        番号ごとの名前
    table: Table
        頂点の表
    column: str
        頂点の名前の列
    groups: Optional[np.ndarray] = None
        頂点の行ごとの, グラフの番号 (1 枚なら None)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        同じ頂点が 2 行以上ある場合
    """
    owner = np.zeros(len(codes), dtype=np.int64) if groups is None else groups
    repeated = pd.DataFrame({"graph": owner, "node": codes}).duplicated()
    if not repeated.any():
        return
    way = repeated_way(table, column) if groups is None else (
        "どちらの値を使うかを決められないので、同じ頂点を 1 行にまとめてから、"
        "選び直してください。"
    )
    scope = "" if groups is None else "1 枚のグラフの中に"
    raise ValueError(
        f"頂点の表 ({table.name}) の列「{column}」では、{scope}同じ頂点が 2 行"
        f"以上あります (余分な行は {int(repeated.sum()):,} 行。例: "
        f"{examples(words[codes[repeated.to_numpy()]])})。{way}"
    )


def check_missing_nodes(
    spots: list[np.ndarray], names: list[np.ndarray],
    graphs: Optional[np.ndarray], edges: str, nodes: str
) -> None:
    """
    頂点の表に無い頂点を指す辺があれば止める関数

    Parameters
    ----------
    spots: list[np.ndarray]
        辺の始まりと終わりの, 頂点の行の番号 (無ければ -1)
    names: list[np.ndarray]
        辺の始まりと終わりの, 頂点の名前
    graphs: Optional[np.ndarray]
        辺ごとのグラフの名前 (頂点の表がグラフごとに分かれているときだけ)
    edges: str
        辺の表のファイルの名前
    nodes: str
        頂点の表のファイルの名前

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        頂点の表に無い頂点を指す辺がある場合
    """
    lost = [spot < 0 for spot in spots]
    if not (lost[0] | lost[1]).any():
        return
    words = np.concatenate([
        name[missing] for name, missing in zip(names, lost)
    ])
    if graphs is not None:
        owners = np.concatenate([graphs[missing] for missing in lost])
        words = [f"グラフ {owner} の {word}"
                 for owner, word in zip(owners, words)]
    # 片方の端が全て無いのは, 頂点でない列を選んだときのことが多い
    way = (
        "辺の両端の列が違うなら、読み込みの設定の「辺の始まりの列」と「辺の"
        "終わりの列」を選び直してください。列が合っているなら、頂点の表にその"
        "頂点を足してから、データを選び直してください。"
    ) if lost[0].all() or lost[1].all() else (
        "頂点の表にその頂点を足すか、その辺を消してから、選び直してください。"
    )
    raise ValueError(
        f"辺の表 ({edges}) の {int((lost[0] | lost[1]).sum()):,} 本が、頂点の表 "
        f"({nodes}) に無い頂点を指しています (例: {examples(words)})。{way}"
    )


def graph_frame(
    graphs: Graphs, table: Optional[Table], group: Optional[str]
) -> pd.DataFrame:
    """
    1 枚のグラフを 1 行にした表を作る関数

    Parameters
    ----------
    graphs: Graphs
        グラフ
    table: Optional[Table]
        グラフごとの値の表 (無ければ None)
    group: Optional[str]
        グラフごとの値の表の, グラフの番号の列

    Returns
    ----------
    frame: pd.DataFrame
        グラフの名前, 頂点と辺の数, 元の網の番号 (2 枚以上のとき). グラフの
        表の列と, どのグラフの中でも値が 1 つに決まる頂点と辺の列も足す
        (同じ都市の記録など, まとめて分けるときに選ぶため)

    Raises
    ----------
    ValueError
        グラフの表に無いグラフがある場合
    """
    count = len(graphs)
    columns: dict[str, Any] = {GRAPH_COLUMN: graphs.names}
    for name, part, starts in (
        (NODES_COLUMN, graphs.nodes, graphs.node_starts),
        (EDGES_COLUMN, graphs.edges, graphs.edge_starts),
    ):
        columns[name] = (np.full(count, len(part)) if starts is None
                         else np.diff(starts))
    if count > 1:
        columns[NETWORK_COLUMN] = graphs.networks
    frame = pd.DataFrame(columns)

    # グラフの表の行を, グラフの順に並べる
    if table is not None:
        labels = names_of(table, group)
        spots = pd.Index(labels).get_indexer(graphs.names)
        if (spots < 0).any():
            lost = [name for name, spot in zip(graphs.names, spots)
                    if spot < 0]
            raise ValueError(
                f"グラフの表 ({table.name}) に無いグラフが {len(lost):,} 枚あり"
                f"ます (例: {examples(lost)})。グラフの表に行を足してから、"
                "選び直してください。"
            )
        rows = table.frame.drop(columns=[group]).iloc[spots]
        frame = pd.concat([frame, rows.reset_index(drop=True)], axis=1)

    # 1 枚の中で値が変わらず, グラフの間で違う列 (同じ名前の列は先のもの)
    for part, starts in (
        (graphs.nodes, graphs.node_starts), (graphs.edges, graphs.edge_starts)
    ):
        if count > 1 and starts is not None and (np.diff(starts) > 0).all():
            rows = constant_columns(part, starts)
            rows = rows[[name for name in rows if name not in frame.columns]]
            frame = pd.concat([frame, rows], axis=1)
    frame.columns = unique_names(list(frame.columns))

    return frame


def constant_columns(part: pd.DataFrame, starts: np.ndarray) -> pd.DataFrame:
    """
    どのグラフの中でも値が 1 つに決まり, グラフの間で違う列を選ぶ関数

    Parameters
    ----------
    part: pd.DataFrame
        つなげた頂点か辺の値
    starts: np.ndarray
        グラフごとの始まりの位置

    Returns
    ----------
    frame: pd.DataFrame
        1 行が 1 枚の表
    """
    first = np.repeat(starts[:-1], np.diff(starts))
    chosen = {}
    for name in part.columns:
        codes = pd.factorize(part[name])[0]
        if (codes == codes[first]).all() and codes.max() > 0:
            chosen[name] = part[name].iloc[starts[:-1]].to_numpy()
    frame = pd.DataFrame(chosen, index=pd.RangeIndex(len(starts) - 1))

    return frame


def load_graph(path: Path, **options: Any) -> Data:
    """
    頂点の表と辺の表のフォルダか, 辺の表のファイルを読み込む関数

    Parameters
    ----------
    path: Path
        ファイルかフォルダ
    **options: Any
        from_column と to_column (辺の両端の列), node_column (頂点の名前の列),
        graph_column (グラフの番号の列)

    Returns
    ----------
    data: Data
        グラフのデータ (frame は 1 行が 1 枚. 頂点と辺は graphs)

    Raises
    ----------
    ValueError
        辺の表が見つからない場合と, 頂点の表に無い頂点を指す辺がある場合など
    """
    # 表を読み, 役割を決める
    files = [path] if path.is_file() else graph_files(path)
    if len(files) > MAX_TABLES:
        raise ValueError(
            f"{path.name} に表のファイルが {len(files)} 個あるので、どれが頂点と"
            "辺の表かを決められません。頂点の表と辺の表の 2 つだけにしてください。"
            "グラフごとにファイルが分かれているなら、1 つの表にまとめて、グラフの"
            "番号の列 (graph_id) を足してください。"
        )
    if path.is_dir():
        files = [inside(path, file.name) for file in files]
    tables = [read_graph_table(file) for file in files]
    options = divided_options(tables, options)
    parts = sort_tables(tables, options)

    # 使う列
    edges, nodes = parts.edges, parts.nodes
    pair = edge_pair(edges, options)
    groups = [
        None if table is None else group_column(table, options)
        for table in (edges, nodes)
    ]
    if options.get("graph_column") not in groups:
        chosen_column(edges, options.get("graph_column"), "辺の表")
    ends = set() if nodes is None else end_names(edges, pair)
    columns = {
        "from": pair[0], "to": pair[1], "edge_graph": groups[0],
        "node": None if nodes is None else node_column(
            nodes, ends, groups[1], options
        ),
        "node_graph": groups[1],
    }
    graphs = join_graphs(parts, columns, path.stem)
    data = Data(
        kind="graph", graphs=graphs,
        frame=graph_frame(graphs, parts.graphs, None if parts.graphs is None
                          else group_column(parts.graphs, options)),
        source={
            "files": {
                name: table.name for name, table in parts._asdict().items()
                if table is not None
            },
            "name_columns": {name: column for name, column in columns.items()
                             if column is not None},
        }
    )
    if path.is_dir():
        stats = [file.stat() for file in files]
        data.source["size"] = sum(stat.st_size for stat in stats)
        data.source["modified"] = max(stat.st_mtime for stat in stats)

    return data


register_loader(Loader(
    "graph", "graph",
    TEXT_SUFFIXES + tuple(OTHER_SUFFIXES), sniff_graph, load_graph,
    {
        "from_column": "辺の始まりの頂点の列 (省略すると source などの名前から"
                       "決める)",
        "to_column": "辺の終わりの頂点の列 (省略すると target などの名前から"
                     "決める)",
        "node_column": "頂点の表の、頂点の名前の列 (省略すると、辺の表が指す"
                       "名前を含む列)",
        "graph_column": "グラフの番号の列 (2 枚以上のグラフが 1 つの表に入って"
                        "いる場合。省略すると、graph_id のような決まった名前の列"
                        "を使う。無ければ、分けると頂点の名前が重ならなくなる列"
                        "を探して使う)",
    },
    "頂点の表と辺の表のフォルダ、または辺の表のファイル",
    sniff_options=("from_column", "to_column")
))
