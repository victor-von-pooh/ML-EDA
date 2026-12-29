"""
グラフの分析と気付き

重複した辺や, どこともつながっていない頂点は, 直さずに数を伝える. 間違いか,
意味のある記録かは, データを持つ人にしか決められないため
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ml_eda.data import Data
from ml_eda.graphs import (
    COLUMN_ROWS, EXAMPLES, NETWORK_COLUMN, Graphs, examples
)
from ml_eda.graphtables import (
    GRAPH_NAMES, OTHER_SUFFIXES, edge_columns, first_known, share_names,
    short_names
)
from ml_eda.loaders import LOADERS
from ml_eda.names import LOADER_NAMES, OPTION_NAMES
from ml_eda.profile import describe_column, finding
from ml_eda.recipe import category_key


def spread(values: np.ndarray) -> dict[str, float]:
    """
    数の並びの広がりを求める関数

    Parameters
    ----------
    values: np.ndarray
        数の並び (1 つ以上)

    Returns
    ----------
    result: dict[str, float]
        最小, 中央値, 平均, 最大, 合計
    """
    result = {
        "min": values.min().item(), "median": float(np.median(values)),
        "mean": float(values.mean()), "max": values.max().item(),
        "total": values.sum().item(),
    }

    return result


def sizes_of(graphs: Graphs, part: str) -> np.ndarray:
    """
    グラフごとの, 頂点か辺の数を返す関数

    Parameters
    ----------
    graphs: Graphs
        グラフ
    part: str
        nodes か edges

    Returns
    ----------
    sizes: np.ndarray
        グラフごとの数
    """
    spans = [graphs.span(part, index) for index in range(len(graphs))]
    sizes = np.array([span.stop - span.start for span in spans])

    return sizes


def joined_ends(graphs: Graphs) -> tuple[np.ndarray, np.ndarray, int]:
    """
    辺の両端を, 全てのグラフで通した頂点の番号にする関数

    Parameters
    ----------
    graphs: Graphs
        グラフ

    Returns
    ----------
    ends: tuple[np.ndarray, np.ndarray, int]
        辺の始まりと終わりの番号と, 頂点の数 (頂点の表が全てのグラフで
        同じなら, グラフごとに別の頂点と数える. 辺の表が同じなら 1 枚分)
    """
    # 辺が 1 枚分だけなら, 頂点も 1 枚分
    size = graphs.span("nodes", 0).stop
    if graphs.edge_starts is None:
        ends = (graphs.src, graphs.dst, size)
        return ends
    owner = np.repeat(np.arange(len(graphs)), np.diff(graphs.edge_starts))
    first, total = owner * size, size * len(graphs)
    if graphs.node_starts is not None:
        first, total = graphs.node_starts[owner], len(graphs.nodes)
    ends = (graphs.src + first, graphs.dst + first, total)

    return ends


def link_facts(graphs: Graphs) -> dict[str, Any]:
    """
    重複した辺, 自分に戻る辺, つながっていない頂点などを数える関数

    Parameters
    ----------
    graphs: Graphs
        グラフ

    Returns
    ----------
    facts: dict[str, Any]
        repeated_edges (余分な行の数 rows と, うち値も同じ行の数
        same_values), self_loops (始まりと終わりが同じ辺の数), both_ways
        (逆向きの辺もある辺の数), neighbors (頂点ごとの辺の数の広がり),
        isolated_nodes (つながっていない頂点の数 count と, 名前の例 names).
        グラフが 2 枚以上なら全ての合計で, 全てのグラフが同じ辺の表を使う
        なら 1 枚の数
    """
    # 始まりと終わりの組を 1 つの数にして数える
    src, dst, total = joined_ends(graphs)
    key = src * total + dst
    repeated = pd.Index(key).duplicated(keep=False)
    rows = graphs.edges.loc[repeated].assign(**{"": key[repeated]})
    extra = int(rows[""].duplicated().sum())
    same = int(rows.astype(str).duplicated().sum())

    # つながっている頂点は, 自分以外の頂点との辺があるもの
    loops = src == dst
    counts = np.bincount(
        np.concatenate([src[~loops], dst[~loops]]), minlength=total
    )
    alone = np.flatnonzero(counts == 0)
    held = alone % len(graphs.node_names)
    both = np.isin(dst[~loops] * total + src[~loops], key)
    facts = {
        "repeated_edges": {"rows": extra, "same_values": same},
        "self_loops": int(loops.sum()),
        "both_ways": int(both.sum()),
        "neighbors": spread(counts),
        "isolated_nodes": {
            "count": len(alone),
            "names": [str(name) for name in graphs.node_names[held[:20]]],
        },
    }

    return facts


def shared_names(graphs: Graphs) -> list[str]:
    """
    つながりの違う 2 つ以上の網に出てくる, 頂点の名前を返す関数

    番号だけの名前は, 違う網でも 0 から付けるのが普通なので数えない

    Parameters
    ----------
    graphs: Graphs
        グラフ

    Returns
    ----------
    names: list[str]
        頂点の名前 (初めに出てきた順)
    """
    # 網が 1 つなら無い. 頂点の表が全てのグラフで同じなら, 数えるまでもない
    if graphs.networks.max() == 0 or graphs.node_starts is None:
        return []
    names = pd.Series(graphs.node_names, dtype=object).astype(str)
    if names.str.fullmatch(r"\d+").all():
        return []
    owner = np.repeat(graphs.networks, np.diff(graphs.node_starts))
    pairs = pd.DataFrame({"name": names, "network": owner}).drop_duplicates()
    counts = pairs.groupby("name", sort=False).size()
    shared = counts.index[counts > 1].tolist()

    return shared


def link_findings(graphs: Graphs, facts: dict[str, Any]) -> list[dict]:
    """
    辺と頂点についての気付きを返す関数

    Parameters
    ----------
    graphs: Graphs
        グラフ
    facts: dict[str, Any]
        link_facts の結果

    Returns
    ----------
    findings: list[dict]
        気付きの並び
    """
    findings = []
    scope = "" if len(graphs) == 1 else (
        "どのグラフも同じ辺を使うので、1 枚の数です。"
        if graphs.edge_starts is None else "全てのグラフの合計です。"
    )
    repeated = facts["repeated_edges"]
    if repeated["rows"]:
        findings.append(finding(
            "warning" if repeated["same_values"] else "info",
            "graph_repeated_edges",
            "同じ 2 つの頂点を同じ向きに結ぶ辺が 2 行以上あります。余分な行は "
            f"{repeated['rows']:,} 行で、うち {repeated['same_values']:,} 行は"
            f"値も同じです。{scope}そのまま残しているので、つながっている頂点の"
            "値を合計する計算では、重ねて数えます。間違いなら、元の表から消して"
            "から選び直してください。", []
        ))
    if facts["self_loops"]:
        findings.append(finding(
            "info", "graph_self_loops",
            f"始まりと終わりが同じ頂点の辺が {facts['self_loops']:,} 本"
            f"あります。{scope}そのまま残しています。間違いなら、元の表から消し"
            "てから選び直してください。", []
        ))
    alone = facts["isolated_nodes"]
    if alone["count"]:
        findings.append(finding(
            "info", "graph_isolated_nodes",
            f"ほかの頂点とつながっていない頂点が {alone['count']:,} 個あります "
            f"(例: {examples(alone['names'])})。{scope}そのまま残しています。"
            "この頂点には、ほかの頂点の値は伝わりません。辺が抜けているなら、"
            "辺の表に足してから選び直してください。", []
        ))

    return findings


def missing_places(graphs: Graphs, part: str, rows: np.ndarray) -> str:
    """
    値の無い行がどこにあるかを, 元の名前で書いた文を返す関数

    Parameters
    ----------
    graphs: Graphs
        グラフ
    part: str
        nodes, edges, graphs のどれか
    rows: np.ndarray
        値の無い行の番号 (1 つ以上)

    Returns
    ----------
    text: str
        グラフごとに別の行なら, グラフの数と名前の例. 1 枚か, 全てのグラフが
        同じ表を使うなら, 頂点の名前か辺の両端の例
    """
    # 行ごとのグラフの番号 (グラフの値は, 1 行が 1 枚)
    held, starts = rows, {
        "nodes": graphs.node_starts, "edges": graphs.edge_starts
    }.get(part)
    if starts is not None:
        held = np.unique(np.searchsorted(starts, rows, side="right") - 1)
    if part == "graphs" or (starts is not None and len(graphs) > 1):
        names = examples([graphs.names[index] for index in held])
        text = f"グラフ {len(held):,} 枚: {names}"
    elif part == "nodes":
        text = f"例: {examples(graphs.node_names[rows])}"
    else:
        # 同じ辺の表を使うグラフは, 頂点の名前の並びも同じ
        first, last = (graphs.node_names[ends[rows[:EXAMPLES]]]
                       for ends in (graphs.src, graphs.dst))
        text = "例: " + "、".join(
            f"「{start}」から「{end}」" for start, end in zip(first, last)
        ) + (" など" if len(rows) > EXAMPLES else "")

    return text


def missing_findings(data: Data) -> list[dict]:
    """
    学習に使う列に, 値の無い行があることについての気付きを返す関数

    Parameters
    ----------
    data: Data
        グラフのデータ

    Returns
    ----------
    findings: list[dict]
        気付きの並び (全ての値があれば空)
    """
    # 循環の import を避けるため, ここで読む
    from ml_eda.graphset import COUNTED, PART_LABELS, chosen_columns

    # 選ばなくても書き出す列だけを見る. 行ごとに違う文の列などは, 選ばなければ
    # 学習に使わない
    graphs = data.graphs
    held = {*COUNTED, *graphs.nodes.columns, *graphs.edges.columns}
    frames = {
        "nodes": graphs.nodes, "edges": graphs.edges,
        "graphs": data.frame[[
            name for name in data.frame.columns if name not in held
        ]],
    }
    found = [
        (part, name, np.flatnonzero(frame[name].isna()))
        for part, frame in frames.items()
        for name, _ in chosen_columns(frame, None, part, [])
    ]
    found = [item for item in found if len(item[2])]
    if not found:
        return []
    listed = "、".join(
        f"{PART_LABELS[part]}の列「{name}」は {len(rows):,} 行 "
        f"({missing_places(graphs, part, rows)})"
        for part, name, rows in found[:EXAMPLES]
    )
    if len(found) > EXAMPLES:
        listed += f"。ほかに {len(found) - EXAMPLES:,} 列にもあります"

    # 欠けた値に入れる数は, 書き出し (coded) と同じ
    numeric = {pd.api.types.is_numeric_dtype(frames[part][name])
               for part, name, _ in found}
    code = "どの種類とも違う番号"
    filled = " 0 " if numeric == {True} else code if numeric == {False} else (
        f" 0 (文字の列は、{code}) "
    )
    kept = "" if len(graphs) == 1 else "グラフは 1 枚も除かずに、"
    findings = [finding(
        "warning", "graph_missing_values",
        f"値の無い行があります。{listed}。学習では、{kept}値の無い所を{filled}"
        "として計算します。値があるかどうかは、名前の終わりに _known を付けた値 "
        "(1 か 0) で分かるので、答えにする列なら、値のある所だけで学習できます。"
        "間違って空になっているなら、元の表に値を入れてから、選び直してください。",
        []
    )]

    return findings


def network_findings(graphs: Graphs, group: str) -> list[dict]:
    """
    同じ網を何度も記録したグラフについての気付きを返す関数

    Parameters
    ----------
    graphs: Graphs
        グラフ
    group: str
        グラフの番号の列

    Returns
    ----------
    findings: list[dict]
        気付きの並び
    """
    # 1 枚だけなら, 分け方の話は無い
    count, networks = len(graphs), int(graphs.networks.max()) + 1
    findings: list[dict] = []
    if count == 1:
        return findings
    if networks == 1:
        findings.append(finding(
            "info", "graph_one_network",
            f"{count:,} 枚のグラフは、頂点と辺のつながりが全て同じなので、1 つの"
            "網を何度も記録したものです。学習していない網でも当たるかは、この"
            "データでは確認できません。", [NETWORK_COLUMN]
        ))
    elif networks < count:
        findings.append(finding(
            "info", "graph_same_networks",
            f"{count:,} 枚のグラフの中に、頂点と辺のつながりが同じものがあり、"
            f"元の網は {networks:,} 個です。どれが同じ網かは、列 "
            f"{NETWORK_COLUMN} の番号で分かります。同じ網が学習用とテスト用の"
            "両方に入ると、学習していない網でも当たるかが分からなくなります。",
            [NETWORK_COLUMN]
        ))
    names = shared_names(graphs)
    if networks > 1 and graphs.node_starts is None:
        findings.append(finding(
            "info", "graph_same_nodes",
            "全てのグラフが同じ頂点を使い、つながりだけが違います。学習していない"
            "頂点でも当たるかは、このデータでは確認できません。", []
        ))
    elif names:
        findings.append(finding(
            "info", "graph_shared_names",
            f"つながりの違う網に、同じ名前の頂点が {len(names):,} 個あります "
            f"(例: {examples(names)})。同じ場所を別の時に記録したものなら、"
            f"列「{group}」と、場所の名前の列がある表をフォルダに足すと、同じ"
            "場所をまとめて分けられます。", []
        ))

    return findings


def dividing_values(graphs: Graphs) -> Optional[tuple[str, int]]:
    """
    1 枚のグラフを, 辺を切らずに分けられる列を返す関数

    Parameters
    ----------
    graphs: Graphs
        1 枚のグラフ

    Returns
    ----------
    found: Optional[tuple[str, int]]
        列の名前と, 分けた枚数. 頂点の表と辺の表の両方にあり, どの辺の値も
        両端の頂点の値と同じ列 (無ければ None)
    """
    for name in graphs.nodes.columns:
        if name not in graphs.edges.columns:
            continue
        held, given = (part[name].map(category_key, na_action="ignore")
                       for part in (graphs.nodes, graphs.edges))
        count, given = held.nunique(), given.to_numpy(dtype=object)
        ends = [held.to_numpy(dtype=object)[end]
                for end in (graphs.src, graphs.dst)]
        if count > 1 and all((end == given).all() for end in ends):
            found = (str(name), count)
            return found

    return None


def dividing_findings(data: Data) -> list[dict]:
    """
    何枚のグラフに分けて読んだかについての気付きを返す関数

    Parameters
    ----------
    data: Data
        グラフのデータ

    Returns
    ----------
    findings: list[dict]
        気付きの並び. 分け方が名前や設定で決まっているときと, 1 枚のグラフ
        で, 分けられる列も無いときは空
    """
    # 1 枚として読んだが, 分けることもできる表
    findings: list[dict] = []
    option = OPTION_NAMES["graph_column"]
    if len(data.graphs) == 1:
        found = dividing_values(data.graphs)
        if found is not None:
            findings.append(finding(
                "info", "graph_can_divide",
                "全体を 1 枚のグラフとして読んでいます。どの辺も、列"
                f"「{found[0]}」の値が同じ頂点どうしを結んでいるので、"
                f"「{found[0]}」の値ごとに分けて、{found[1]:,} 枚のグラフとして"
                "も読めます。グラフごとに値を予測するときや、学習に使っていない"
                f"グラフで試したいときは、読み込みの設定の「{option}」で"
                f"「{found[0]}」を選んで、登録し直してください。", []
            ))
        return findings

    # 値から見つけた列で分けた表
    used = (data.source.get("name_columns") or {}).get("edge_graph")
    chosen = (data.source.get("options") or {}).get("graph_column")
    if used is not None and not chosen and (
        first_known([used], GRAPH_NAMES) is None
    ):
        findings.append(finding(
            "info", "graph_divided",
            f"列「{used}」の値ごとに、{len(data.graphs):,} 枚のグラフに分けて"
            "読みました。頂点の名前は表の全体では重なっていますが、"
            f"「{used}」の値が同じ頂点の中では重ならないためです。違う列で分け"
            f"るなら、読み込みの設定の「{option}」で選んで、登録し直してくださ"
            "い。", []
        ))

    return findings


def value_columns(frame: pd.DataFrame, seed: int) -> dict[str, dict]:
    """
    頂点か辺の値の, 列ごとの型と統計を求める関数

    Parameters
    ----------
    frame: pd.DataFrame
        頂点か辺の値の表
    seed: int
        見本を選ぶ乱数のシード

    Returns
    ----------
    columns: dict[str, dict]
        列の名前から, 分析の結果 (行が多ければ, 無作為に選んだ見本で求める)
    """
    if len(frame) > COLUMN_ROWS:
        frame = frame.sample(COLUMN_ROWS, random_state=seed)
    columns = {
        str(name): describe_column(frame[name], {}) for name in frame.columns
    }

    return columns


def describe_graphs(data: Data, seed: int = 0) -> dict[str, Any]:
    """
    グラフの分析と気付きを求める関数 (profile の graphs)

    Parameters
    ----------
    data: Data
        グラフのデータ
    seed: int = 0
        見本を選ぶ乱数のシード

    Returns
    ----------
    result: dict[str, Any]
        count (グラフの数), networks (元の網の数), files (頂点, 辺, グラフの
        表のファイル), name_columns (両端などに使った列), shared (全てのグラフで
        同じ表を使うもの. nodes か edges), nodes と edges (グラフごとの数の
        広がり), node_columns と edge_columns (値の列ごとの統計), link_facts の
        数, findings (気付き)
    """
    graphs = data.graphs
    facts = link_facts(graphs)
    names = data.source.get("name_columns") or {}
    group = names.get("node_graph") or names.get("edge_graph") or "graph_id"
    shared = [
        name for name, starts in (
            ("nodes", graphs.node_starts), ("edges", graphs.edge_starts)
        ) if starts is None
    ]
    result = {
        "count": len(graphs),
        "networks": int(graphs.networks.max()) + 1,
        "files": data.source.get("files"),
        "name_columns": data.source.get("name_columns"),
        "shared": shared,
        "nodes": spread(sizes_of(graphs, "nodes")),
        "edges": spread(sizes_of(graphs, "edges")),
        "node_columns": value_columns(graphs.nodes, seed),
        "edge_columns": value_columns(graphs.edges, seed),
        **facts,
        "findings": dividing_findings(data) + missing_findings(data)
        + link_findings(graphs, facts) + network_findings(graphs, group),
    }
    item = graph_finding(data)
    result["findings"] += [] if item is None else [item]

    return result


def table_finding(frame: pd.DataFrame) -> Optional[dict]:
    """
    普通の表として読んだ表が, 辺の表としても読めるときの気付きを返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        表 (大きな網では, 同じ頂点が離れた行に出てくるので全ての行)

    Returns
    ----------
    item: Optional[dict]
        気付き (辺の表に見えなければ None)
    """
    pair = edge_columns(list(frame.columns))
    if pair is None:
        return None
    names = [short_names(frame[name]) for name in pair]
    if names[0] is None or names[1] is None or not share_names(*names):
        return None
    item = finding(
        "info", "graph_columns",
        f"列「{pair[0]}」と「{pair[1]}」に同じ名前が出てくるので、頂点と辺の"
        "データとしても読めます。今は 1 行を 1 件とする表として読んでいます。"
        f"つながりを使う課題なら、「読み込み」で「{LOADER_NAMES['graph']}」を"
        "選んで、登録し直してください。", list(pair)
    )

    return item


def graph_finding(data: Data) -> Optional[dict]:
    """
    グラフとして読んだものを, 普通の表として読み直す方法の気付きを返す関数

    Parameters
    ----------
    data: Data
        グラフのデータ

    Returns
    ----------
    item: Optional[dict]
        気付き (普通の表としては読めないファイルなら None)
    """
    # フォルダは中の 1 つの表を選び, ファイルは読み込みを選び直す
    if "path" not in data.source:
        return None
    path = Path(data.source["path"])
    loader = OTHER_SUFFIXES.get(path.suffix.lower(), "csv")
    if path.is_dir():
        way = "フォルダを開いてそのファイルを選んで"
        table = "この中の 1 つの表を、1 行を 1 件とする普通の表"
    elif path.is_file() and LOADERS[loader].sniff(path) > 0:
        way = f"「読み込み」で「{LOADER_NAMES[loader]}」を選んで"
        table = "1 行を 1 件とする普通の表"
    else:
        return None
    item = finding(
        "info", "graph_as_table",
        "頂点と辺の表として読んでいます。"
        f"{table}として読むには、{way}、登録し直してください。", []
    )

    return item
