"""
学習に使ったグラフのデータセットと同じ列の名前と種類の番号で, 新しいグラフを読
む部分

学習したモデルで計算した頂点や辺の値を, 渡した表の行の順に戻せるように, 値の行が
表のどの行にあたるかも返す. 直す所のあるグラフには理由を付け, ほかのグラフは読む
"""
from pathlib import Path
from typing import Any, Iterable, Mapping, NamedTuple, Optional, Union

import numpy as np
import pandas as pd

from ml_eda.graphs import (
    GRAPH_COLUMN, MAX_TABLES, examples, graph_files, group_rows, seen_nodes
)
from ml_eda.graphset import (
    GRAPH, NODE, PART_LABELS, PARTS, converter, joined_values
)
from ml_eda.graphtables import (
    EMPTY_WORDS, Table, names_of, read_graph_table
)
from ml_eda.loaders import place_name
from ml_eda.recipe import category_key

# 読み込みの設定の名前から, 学習した列の記録の名前. グラフの番号の列は, 頂点の表と
# 辺の表で名前が違うことがあるので, 記録は 2 つに分かれている
OPTIONS = {"from_column": ("from",), "to_column": ("to",),
           "node_column": ("node",),
           "graph_column": ("node_graph", "edge_graph")}

# 真偽値の列の, 学習のときと同じ数
TRUTHS = {"True": 1, "False": 0, "true": 1, "false": 0, "TRUE": 1, "FALSE": 0}

# 表の名前から, その表のグラフの番号の列の, 記録の名前
OWNERS = {"nodes": "node_graph", "edges": "edge_graph"}


class NewGraphs(NamedTuple):
    # 計算するグラフの値. 名前から, グラフの番号で選べる入れ物 (形は
    # GraphDataset.joined と同じ)
    values: dict[str, Any]
    # 渡した全てのグラフの名前と, 計算しない理由 (計算するグラフは空)
    names: list[str]
    reasons: list[str]
    # 結果を並べる表 (nodes, edges, graphs). 頂点と辺の表は, 渡した行の順と列の
    # まま. graphs は 1 枚が 1 行
    tables: dict[str, pd.DataFrame]
    # 表の行ごとの, グラフの番号 (names の順)
    owners: dict[str, np.ndarray]
    # 計算するグラフを順につなげた値の行が, 表のどの行か
    rows: dict[str, np.ndarray]


def read_new_graphs(
    source: Union[str, Path, Mapping[str, pd.DataFrame]], info: dict,
    names: Optional[Iterable[str]] = None, numpy: bool = False,
    **options: Any
) -> NewGraphs:
    """
    学習したデータセットと同じ列の名前と種類の番号で, 新しいグラフを読む関数

    Parameters
    ----------
    source: Union[str, Path, Mapping[str, pd.DataFrame]]
        頂点の表と辺の表のフォルダか, 辺の表のファイルか, 名前から表の辞書
    info: dict
        学習したグラフのデータセットの説明 (dataset.yaml の中身)
    names: Optional[Iterable[str]] = None
        使う値の名前 (GraphDataset.joined の名前. 省略すると, 書き出した全ての
        値). 使わない列は, 渡した表に無くてよい
    numpy: bool = False
        値を numpy の配列で返すか (False なら PyTorch のテンソル)
    **options: Any
        学習のときと違う列の名前 (from_column, to_column, node_column,
        graph_column)

    Returns
    ----------
    given: NewGraphs
        計算するグラフの値と, 結果を並べる表, グラフごとの計算しない理由

    Raises
    ----------
    ValueError
        要る表か列が無い場合と, どのグラフの行かが分からない場合
    """
    columns = named_columns(info, options)
    tables = pick_tables(read_tables(source), columns, info)
    stem = place_name(Path(source)) if isinstance(source, (str, Path)) else (
        "グラフ"
    )

    # 表の行ごとの, グラフの番号と, 頂点の名前
    owners, graphs = graph_owners(tables, columns, stem)
    frames = {part: shown_table(table, columns.values())
              for part, table in tables.items() if part != "graphs"}
    ends = {name: names_of(tables["edges"], columns[name])
            for name in ("from", "to")}
    if "nodes" in tables:
        labels = names_of(tables["nodes"], columns["node"])
    else:
        frames["nodes"], owners["nodes"] = found_nodes(
            ends, owners["edges"], graphs, columns
        )
        labels = frames["nodes"][NODE]
    frames["graphs"] = graph_table(tables, columns, graphs)
    owners["graphs"] = np.arange(len(graphs))

    # 使う列を数にし, 計算できないグラフの理由を集めて除く
    reasons: list[list[str]] = [[] for _ in graphs]
    arrays = value_arrays(
        tables, frames, owners, info, names, reasons
    )
    link_reasons(labels, ends, owners, reasons)
    good = np.array([not told for told in reasons], dtype=bool)
    given = joined_graphs(arrays, labels, ends, owners, good, numpy)
    result = NewGraphs(given[0], graphs, ["".join(told) for told in reasons],
                       frames, owners, given[1])

    return result


def named_columns(info: dict, options: Mapping[str, Any]) -> dict[str, str]:
    """
    頂点の名前などを読む列を, 学習の記録と読み込みの設定から決める関数

    Parameters
    ----------
    info: dict
        学習したグラフのデータセットの説明
    options: Mapping[str, Any]
        学習のときと違う列の名前

    Returns
    ----------
    columns: dict[str, str]
        役割 (from, to, node, node_graph, edge_graph) から, 列の名前. 学習した表
        に無かった役割は無い

    Raises
    ----------
    ValueError
        知らない設定の名前がある場合
    """
    unknown = [name for name in options if name not in OPTIONS]
    if unknown:
        raise ValueError(
            f"読み込みの設定 {'、'.join(unknown)} は使えません (使えるのは "
            f"{'、'.join(OPTIONS)})。"
        )
    columns = dict(info["source"]["name_columns"])
    for name, chosen in options.items():
        columns.update({role: str(chosen) for role in OPTIONS[name]
                        if chosen and role in columns})

    return columns


def read_tables(
    source: Union[str, Path, Mapping[str, pd.DataFrame]]
) -> list[Table]:
    """
    渡した表を, 全て読む関数

    Parameters
    ----------
    source: Union[str, Path, Mapping[str, pd.DataFrame]]
        フォルダか, ファイルか, 名前から表の辞書

    Returns
    ----------
    tables: list[Table]
        読んだ表

    Raises
    ----------
    ValueError
        表が無いか, 多すぎる場合
    """
    if isinstance(source, Mapping):
        tables = [Table(str(name), frame.reset_index(drop=True).rename(
            columns=str
        ), None) for name, frame in source.items()]
        return tables
    path = Path(source)
    if not path.exists():
        raise ValueError(f"{place_name(path)} がありません。")
    files = [path] if path.is_file() else graph_files(path)
    if not 0 < len(files) <= MAX_TABLES:
        raise ValueError(
            f"{place_name(path)} に、表のファイルが {len(files)} 個あります。学"
            "習のときと同じ、頂点の表と辺の表 (あれば、グラフごとの値の表) だけ"
            "を入れてください。"
        )
    tables = [read_graph_table(file) for file in files]

    return tables


def pick_tables(
    tables: list[Table], columns: Mapping[str, str], info: dict
) -> dict[str, Table]:
    """
    読んだ表を, 学習したときの列の名前で, 頂点, 辺, グラフの表に分ける関数

    Parameters
    ----------
    tables: list[Table]
        読んだ表
    columns: Mapping[str, str]
        役割から, 列の名前
    info: dict
        学習したグラフのデータセットの説明

    Returns
    ----------
    picked: dict[str, Table]
        nodes, edges, graphs から表 (渡していない表は無い)

    Raises
    ----------
    ValueError
        要る表が無いか, 同じ役割の表が 2 つある場合
    """
    wanted = {"edges": {columns["from"], columns["to"]}}
    if "node" in columns:
        wanted["nodes"] = {columns["node"]}
    group = columns.get("node_graph", columns.get("edge_graph"))
    if group is not None:
        wanted["graphs"] = {group}
    rest, picked = list(tables), {}
    for part, needed in wanted.items():
        found = [table for table in rest
                 if needed <= {*map(str, table.frame.columns)}]
        shown = "と".join(f"「{name}」" for name in sorted(
            needed, key=[*columns.values()].index
        ))
        if len(found) > 1:
            raise ValueError(
                f"{PART_LABELS[part]}の表に見える表が 2 つあります "
                f"({'、'.join(table.name for table in found)})。1 つの表にまと"
                "めてください。"
            )
        if not found and part != "graphs":
            raise ValueError(
                f"{PART_LABELS[part]}の表がありません。学習のときと同じ{shown}"
                "の列のある表を入れてください。列の名前が違うなら、読み込みの設"
                "定で選んでください。渡した表の列: "
                + "、".join(f"{table.name} ({'、'.join(map(str, table.frame))})"
                           for table in tables) + "。"
            )
        if found:
            picked[part] = found[0]
            rest = [table for table in rest if table is not found[0]]
    if rest:
        raise ValueError(
            f"{rest[0].name} は、頂点の表にも辺の表にも見えません。関係の無い表"
            "なら、フォルダから外してください。"
        )

    return picked


def graph_owners(
    tables: dict[str, Table], columns: Mapping[str, str], stem: str
) -> tuple[dict[str, np.ndarray], list[str]]:
    """
    表の行ごとに, どのグラフの行かを決める関数

    学習のときに 1 枚分の表を全てのグラフで使ったなら, ここでグラフの枚数だけ並
    べ直す (tables の表を替える)

    Parameters
    ----------
    tables: dict[str, Table]
        nodes, edges, graphs から表
    columns: Mapping[str, str]
        役割から, 列の名前
    stem: str
        グラフの番号の列が無いときの, 1 枚のグラフの名前

    Returns
    ----------
    owners: dict[str, np.ndarray]
        nodes と edges から, 行ごとのグラフの番号
    graphs: list[str]
        グラフの名前 (頂点の表, 辺の表, グラフの表の順に, 初めて出てきた順)

    Raises
    ----------
    ValueError
        値の行が無い場合, グラフの番号が空の行がある場合と, 片方の表にだけグラフ
        の番号の列が無くて, どのグラフの行かが分からない場合
    """
    held, lost = {}, []
    for part in ("nodes", "edges", "graphs"):
        role = OWNERS.get(part) or next(
            (name for name in OWNERS.values() if name in columns), ""
        )
        if part not in tables or role not in columns:
            continue
        if columns[role] not in tables[part].frame:
            lost.append(part)
            continue
        held[part] = names_of(tables[part], columns[role])
        empty = int(held[part].isna().sum())
        if empty:
            raise ValueError(
                f"{PART_LABELS[part]}の表 ({tables[part].name}) の {empty:,} 行"
                f"は、列「{columns[role]}」が空です。値を入れるか、その行を消し"
                "てください。"
            )
    codes, graphs = pd.factorize(np.concatenate([
        names.to_numpy(dtype=object) for names in held.values()
    ])) if held else (None, [stem])
    graphs = [str(name) for name in graphs]
    if not graphs:
        raise ValueError(
            f"渡した表 ({'、'.join(table.name for table in tables.values())}) "
            "に、値の行がありません。"
        )
    if lost and len(graphs) > 1:
        part = lost[0]
        raise ValueError(
            f"{PART_LABELS[part]}の表 ({tables[part].name}) に、列"
            f"「{columns[OWNERS[part]]}」がありません。グラフが 2 枚以上あるとき"
            "は、どのグラフの行かを書いてください。"
        )
    owners, start = {}, 0
    for part, names in held.items():
        owners[part] = codes[start:start + len(names)]
        start += len(names)
    for part in ("nodes", "edges"):
        if part in tables and part not in owners:
            tables[part], owners[part] = spread_table(tables[part], graphs)
    owners.pop("graphs", None)

    return owners, graphs


def spread_table(
    table: Table, graphs: list[str]
) -> tuple[Table, np.ndarray]:
    """
    1 枚分の表を, グラフの枚数だけ並べる関数

    Parameters
    ----------
    table: Table
        1 枚分の表 (グラフの番号の列が無いもの)
    graphs: list[str]
        グラフの名前

    Returns
    ----------
    spread: Table
        グラフの名前の列を先頭に足した表 (1 枚なら元のまま)
    owner: np.ndarray
        行ごとのグラフの番号
    """
    size = len(table.frame)
    owner = np.repeat(np.arange(len(graphs)), size)
    if len(graphs) == 1:
        return table, owner
    rows = np.tile(np.arange(size), len(graphs))
    frame = table.frame.iloc[rows].reset_index(drop=True)
    name = GRAPH_COLUMN
    while name in frame:
        name += "_"
    frame.insert(0, name, np.array(graphs, dtype=object)[owner])
    texts = None if table.texts is None else (
        table.texts.iloc[rows].reset_index(drop=True)
    )
    spread = Table(table.name, frame, texts)

    return spread, owner


def shown_table(table: Table, columns: Iterable[str]) -> pd.DataFrame:
    """
    結果を並べる表を, 名前の列を書いてあるとおりにして返す関数

    Parameters
    ----------
    table: Table
        読んだ表
    columns: Iterable[str]
        頂点とグラフの名前の列

    Returns
    ----------
    frame: pd.DataFrame
        表. 数として読むと変わる名前 (001 など) の列は, 文字のまま
    """
    frame = table.frame.copy()
    for name in {*columns} & {*frame.columns}:
        if table.texts is not None and not (
            frame[name].astype(str) == table.texts[name]
        ).all():
            frame[name] = table.texts[name]

    return frame


def found_nodes(
    ends: Mapping[str, pd.Series], owner: np.ndarray, graphs: list[str],
    columns: Mapping[str, str]
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    頂点の表の無いデータで, 辺に出てくる頂点の表を作る関数

    Parameters
    ----------
    ends: Mapping[str, pd.Series]
        from と to から, 辺の両端の頂点の名前
    owner: np.ndarray
        辺の行ごとのグラフの番号
    graphs: list[str]
        グラフの名前
    columns: Mapping[str, str]
        役割から, 列の名前

    Returns
    ----------
    frame: pd.DataFrame
        グラフの番号の列 (2 枚以上か, 辺の表にあるとき) と, 頂点の名前 node の表
    owners: np.ndarray
        頂点ごとのグラフの番号
    """
    codes, words = pd.factorize(np.concatenate([
        ends[name].to_numpy(dtype=object) for name in ("from", "to")
    ]))
    words = np.asarray(words, dtype=object)
    held = codes.reshape(2, -1)
    # 名前が空の辺は, 後でグラフごと除く
    filled = (held >= 0).all(axis=0)
    order = np.argsort(owner[filled], kind="stable")
    joined = seen_nodes([part[filled][order] for part in held],
                        owner[filled][order], words, len(graphs))
    total = max(len(words), 1)
    owners = (joined.keys // total).astype(np.int64)
    frame = pd.DataFrame({NODE: words[joined.keys % total]})
    group = columns.get("edge_graph")
    if group is not None or len(graphs) > 1:
        name = GRAPH_COLUMN if group in (None, NODE) else group
        frame.insert(0, name, np.array(graphs, dtype=object)[owners])

    return frame, owners


def graph_table(
    tables: Mapping[str, Table], columns: Mapping[str, str],
    graphs: list[str]
) -> pd.DataFrame:
    """
    1 枚のグラフが 1 行の, 結果を並べる表を作る関数

    Parameters
    ----------
    tables: Mapping[str, Table]
        nodes, edges, graphs から表
    columns: Mapping[str, str]
        役割から, 列の名前
    graphs: list[str]
        グラフの名前

    Returns
    ----------
    frame: pd.DataFrame
        グラフの名前の列と, グラフごとの値の表の列 (表に無いグラフの行は欠損)

    Raises
    ----------
    ValueError
        グラフごとの値の表に, 同じグラフが 2 行以上ある場合
    """
    group = columns.get("node_graph", columns.get("edge_graph", GRAPH_COLUMN))
    frame = pd.DataFrame({group: graphs})
    if "graphs" not in tables:
        return frame
    table = tables["graphs"]
    labels = names_of(table, group)
    if labels.duplicated().any():
        raise ValueError(
            f"グラフの表 ({table.name}) に、同じグラフが 2 行以上あります (例: "
            f"{examples(labels[labels.duplicated()])})。1 枚を 1 行にしてくだ"
            "さい。"
        )
    values = table.frame.drop(columns=[group]).set_axis(labels)
    values = values.reindex(graphs).reset_index(drop=True)
    frame = pd.concat([frame, values], axis=1)

    return frame


def value_arrays(
    tables: Mapping[str, Table], frames: Mapping[str, pd.DataFrame],
    owners: Mapping[str, np.ndarray], info: dict,
    names: Optional[Iterable[str]], reasons: list[list[str]]
) -> list[tuple]:
    """
    使う列を, 学習のときと同じ番号と型の配列にする関数

    Parameters
    ----------
    tables: Mapping[str, Table]
        nodes, edges, graphs から表
    frames: Mapping[str, pd.DataFrame]
        結果を並べる表
    owners: Mapping[str, np.ndarray]
        表の行ごとのグラフの番号
    info: dict
        学習したグラフのデータセットの説明
    names: Optional[Iterable[str]]
        使う値の名前 (None なら全て)
    reasons: list[list[str]]
        グラフごとの計算しない理由 (足す)

    Returns
    ----------
    arrays: list[tuple]
        値の名前, 表の名前, 表の行の順の値の並び

    Raises
    ----------
    ValueError
        使う列が表に無い場合
    """
    wanted = None if names is None else {*names}
    entries = {item["name"]: item for item in info["arrays"]}
    parts = {per: part for part, per in PARTS.items()}
    marks = {item["known_of"]: name for name, item in entries.items()
             if item.get("known_of")}
    arrays = []
    for name, item in entries.items():
        mark = marks.get(name)
        if item.get("column") is None or (
            wanted is not None and not wanted & {name, mark}
        ):
            continue
        part = parts[item["per"]]
        texts = column_texts(
            tables, frames, owners, part, item["column"], reasons
        )
        values, faults = coded_values(texts, item, mark is None)
        label = f"{PART_LABELS[part]}の列「{item['column']}」"
        for index, words in grouped_words(texts, faults,
                                          owners[part]).items():
            reasons[index].append(
                f"{label}に、" + (
                    "空の値があります。" if words == [] else
                    f"学習したデータに無い名前{examples(words)}があります。"
                    if item.get("kinds") is not None else
                    f"数でない値{examples(words)}があります。"
                )
            )
        arrays.append((name, part, values))
        if mark is not None:
            arrays.append((mark, part,
                           texts.notna().to_numpy(dtype=np.float32)))

    return arrays


def column_texts(
    tables: Mapping[str, Table], frames: Mapping[str, pd.DataFrame],
    owners: Mapping[str, np.ndarray], part: str, column: str,
    reasons: list[list[str]]
) -> pd.Series:
    """
    使う列の値を, 書いてあるとおりの文字で返す関数

    Parameters
    ----------
    tables: Mapping[str, Table]
        nodes, edges, graphs から表
    frames: Mapping[str, pd.DataFrame]
        結果を並べる表
    owners: Mapping[str, np.ndarray]
        表の行ごとのグラフの番号
    part: str
        何ごとの値か (nodes, edges, graphs)
    column: str
        列の名前
    reasons: list[list[str]]
        グラフごとの計算しない理由 (足す)

    Returns
    ----------
    texts: pd.Series
        結果を並べる表の行の順の値 (空の値は欠損)

    Raises
    ----------
    ValueError
        列が無い場合
    """
    if part != "graphs" and part in tables and column in tables[part].frame:
        texts = raw_values(tables[part], column)
        return texts
    if part == "graphs":
        if column in frames["graphs"]:
            known = tables["graphs"]
            labels = names_of(known, str(frames["graphs"].columns[0]))
            texts = raw_values(known, column).set_axis(labels)
            texts = texts.reindex(frames["graphs"].iloc[:, 0])
            texts = texts.reset_index(drop=True)
            return texts

        # 1 枚の中で値が変わらない頂点か辺の列は, グラフごとの値になる
        for held in ("nodes", "edges"):
            if held in tables and column in tables[held].frame:
                texts = shared_texts(raw_values(tables[held], column),
                                     owners[held], column, reasons)
                return texts
    shown = "、".join(
        f"{table.name} ({'、'.join(map(str, table.frame))})"
        for table in tables.values()
    )
    raise ValueError(
        f"{PART_LABELS[part]}ごとの値の列「{column}」がありません。学習した式で使"
        f"う列なので、表に足してください。渡した表の列: {shown}。"
    )


def raw_values(table: Table, column: str) -> pd.Series:
    """
    列の値を, 数や真偽値に直す前の文字で返す関数

    学習のときに文字だった列は, 新しい表に 001 のような名前しか無くても, 数とし
    て読まないため

    Parameters
    ----------
    table: Table
        読んだ表
    column: str
        列の名前

    Returns
    ----------
    values: pd.Series
        値 (空の値は欠損. 文字で書いたファイルでなければ, 表の値のまま)
    """
    if table.texts is None:
        values = table.frame[column]
        return values
    values = table.texts[column]
    values = values.where(~values.isin(EMPTY_WORDS))

    return values


def shared_texts(
    texts: pd.Series, owner: np.ndarray, column: str,
    reasons: list[list[str]]
) -> pd.Series:
    """
    1 枚の中で値が変わらない列から, グラフごとの値を取り出す関数

    Parameters
    ----------
    texts: pd.Series
        頂点か辺の行ごとの値
    owner: np.ndarray
        行ごとのグラフの番号
    column: str
        列の名前
    reasons: list[list[str]]
        グラフごとの計算しない理由 (足す)

    Returns
    ----------
    values: pd.Series
        グラフごとの値 (行の無いグラフは欠損)
    """
    groups = texts.groupby(owner)
    for index in groups.nunique(dropna=False).loc[lambda n: n > 1].index:
        reasons[index].append(
            f"列「{column}」の値が、1 枚のグラフの中で 2 つ以上あります。"
        )
    values = groups.first().reindex(range(len(reasons)))

    return values


def coded_values(
    texts: pd.Series, item: Mapping[str, Any], filled: bool
) -> tuple[np.ndarray, np.ndarray]:
    """
    文字の並びを, 学習のときと同じ数か番号にする関数

    Parameters
    ----------
    texts: pd.Series
        値 (空の値は欠損)
    item: Mapping[str, Any]
        学習したデータセットの, 配列の説明
    filled: bool
        空の値を, 計算できない値とみなすか (学習したデータにも空の値があり, 値が
        あるかの印を持つなら False)

    Returns
    ----------
    values: np.ndarray
        値 (使えない値は 0)
    faults: np.ndarray
        使えない値の行か
    """
    known, kinds = texts.notna().to_numpy(), item.get("kinds")
    if kinds is not None:
        # 欠けた値の番号は, 学習のときと同じく, 種類の数
        codes = pd.Index(kinds, dtype=object).get_indexer(
            texts.map(category_key, na_action="ignore").astype(object)
        )
        faults = known & (codes < 0)
        values = np.where(known, codes, len(kinds)).astype(np.int64)
    else:
        numbers = pd.to_numeric(texts.where(
            ~texts.isin(TRUTHS), texts.map(TRUTHS)
        ), errors="coerce")
        faults = known & numbers.isna().to_numpy()
        values = numbers.fillna(0).to_numpy(np.float32)
    values = np.where(faults, 0, values).astype(values.dtype)
    faults = faults | (~known if filled else False)

    return values, faults


def grouped_words(
    texts: pd.Series, rows: np.ndarray, owner: np.ndarray
) -> dict[int, list[str]]:
    """
    選んだ行の値を, グラフごとに並べる関数

    Parameters
    ----------
    texts: pd.Series
        値
    rows: np.ndarray
        選ぶ行か
    owner: np.ndarray
        行ごとのグラフの番号

    Returns
    ----------
    found: dict[int, list[str]]
        グラフの番号から, 異なる値 (空の値だけなら空)
    """
    groups = texts[rows].groupby(owner[rows])
    found = {int(index): [*dict.fromkeys(words.dropna())]
             for index, words in groups}

    return found


def link_reasons(
    labels: pd.Series, ends: Mapping[str, pd.Series],
    owners: Mapping[str, np.ndarray], reasons: list[list[str]]
) -> None:
    """
    つながりを決められないグラフに, 理由を付ける関数

    Parameters
    ----------
    labels: pd.Series
        頂点の名前
    ends: Mapping[str, pd.Series]
        from と to から, 辺の両端の頂点の名前
    owners: Mapping[str, np.ndarray]
        表の行ごとのグラフの番号
    reasons: list[list[str]]
        グラフごとの計算しない理由 (足す)

    Returns
    ----------
    None
    """
    held = np.bincount(owners["nodes"], minlength=len(reasons))
    for index in np.flatnonzero(held == 0):
        reasons[index].append("頂点の行がありません。")

    # 名前が空の行
    parts = [(labels, owners["nodes"]),
             *((names, owners["edges"]) for names in ends.values())]
    for index in np.unique(np.concatenate([
        owner[names.isna()] for names, owner in parts
    ])):
        reasons[index].append("頂点の名前が空の行があります。")

    # 同じ頂点の行と, 頂点の表に無い頂点を指す辺
    keys = pd.MultiIndex.from_arrays([owners["nodes"], labels])
    repeated = keys.duplicated() & labels.notna().to_numpy()
    for index, words in grouped_words(labels, repeated,
                                      owners["nodes"]).items():
        reasons[index].append(f"同じ頂点{examples(words)}が 2 行以上ありま"
                              "す。")
    lost = [
        names.notna().to_numpy() & (held[owners["edges"]] > 0)
        & ~pd.MultiIndex.from_arrays([owners["edges"], names]).isin(keys)
        for names in ends.values()
    ]
    for index, words in grouped_words(
        pd.concat([*ends.values()], ignore_index=True), np.concatenate(lost),
        np.tile(owners["edges"], len(lost))
    ).items():
        reasons[index].append("辺が、頂点の表に無い頂点"
                              f"{examples(words)}を指しています。")


def joined_graphs(
    arrays: list[tuple], labels: pd.Series, ends: Mapping[str, pd.Series],
    owners: Mapping[str, np.ndarray], good: np.ndarray, numpy: bool
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """
    計算するグラフの値を, グラフの番号で選べる入れ物にする関数

    Parameters
    ----------
    arrays: list[tuple]
        値の名前, 表の名前, 表の行の順の値の並び
    labels: pd.Series
        頂点の名前
    ends: Mapping[str, pd.Series]
        from と to から, 辺の両端の頂点の名前
    owners: Mapping[str, np.ndarray]
        表の行ごとのグラフの番号
    good: np.ndarray
        グラフごとの, 計算するか
    numpy: bool
        値を numpy の配列で返すか

    Returns
    ----------
    values: dict[str, Any]
        名前から入れ物
    rows: dict[str, np.ndarray]
        nodes, edges, graphs から, 計算するグラフを順につなげた値の行が, 表のど
        の行か
    """
    # 計算するグラフだけに, 番号を付け直して並べる
    count, order = int(good.sum()), np.cumsum(good) - 1
    rows, starts, placed = {}, {GRAPH: np.arange(count + 1)}, {}
    for part, per in PARTS.items():
        kept = np.flatnonzero(good[owners[part]])
        spans = group_rows(order[owners[part][kept]], count, len(kept))
        rows[part], placed[part] = kept[spans.order], spans.owner
        if part != "graphs":
            starts[per] = spans.starts

    # 辺の両端が, 同じグラフの何番目の頂点か
    keys = pd.MultiIndex.from_arrays([
        placed["nodes"], labels.iloc[rows["nodes"]]
    ])
    first = starts[NODE][placed["edges"]]
    links = [(name, "edges", (keys.get_indexer(pd.MultiIndex.from_arrays([
        placed["edges"], names.iloc[rows["edges"]]
    ])) - first).astype(np.int64)) for name, names in zip(
        ("src", "dst"), ends.values()
    )]
    convert = converter(numpy)
    values = joined_values(count, starts, [
        *((name, PARTS[part], NODE, convert(value))
          for name, part, value in links),
        *((name, PARTS[part], None, convert(value[rows[part]]))
          for name, part, value in arrays)
    ], convert)

    return values, rows
