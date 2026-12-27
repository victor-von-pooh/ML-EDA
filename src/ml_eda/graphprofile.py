"""
グラフの分析と気付き

重複した辺や, どこともつながっていない頂点は, 直さずに数を伝える. 間違いか,
意味のある記録かは, データを持つ人にしか決められないため
"""
from typing import Any, Optional

import numpy as np
import pandas as pd

from ml_eda.data import Data
from ml_eda.graphs import (
    COLUMN_ROWS, NETWORK_COLUMN, Graphs, examples
)
from ml_eda.graphtables import edge_columns, linked
from ml_eda.names import LOADER_NAMES
from ml_eda.profile import describe_column, finding

# 両端の列に見えるかを決めるのに使う行の数
CHECKED_ROWS = 1000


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
        isolated_nodes (つながっていない頂点の数 count と, 名前の例 names)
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
    # 全てのグラフが同じ頂点の表を使うなら, 全ての頂点
    if graphs.networks.max() == 0:
        return []
    names = pd.Series(graphs.node_names, dtype=object).astype(str)
    if graphs.node_starts is None:
        return names.tolist()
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
    total = "グラフごとに数えた合計。" if len(graphs) > 1 else ""
    repeated = facts["repeated_edges"]
    if repeated["rows"]:
        findings.append(finding(
            "warning" if repeated["same_values"] else "info",
            "graph_repeated_edges",
            "同じ 2 つの頂点を同じ向きに結ぶ辺が 2 行以上あります。余分な行は "
            f"{repeated['rows']:,} 行で、うち {repeated['same_values']:,} 行は"
            "値も同じです。そのまま残しているので、つながっている頂点の値を合計"
            "する計算では、重ねて数えます。間違いなら、元の表から消してから"
            "選び直してください。", []
        ))
    if facts["self_loops"]:
        findings.append(finding(
            "info", "graph_self_loops",
            f"始まりと終わりが同じ頂点の辺が {facts['self_loops']:,} 本"
            "あります。そのまま残しています。間違いなら、元の表から消してから"
            "選び直してください。", []
        ))
    alone = facts["isolated_nodes"]
    if alone["count"]:
        findings.append(finding(
            "info", "graph_isolated_nodes",
            f"ほかの頂点とつながっていない頂点が {alone['count']:,} 個あります "
            f"({total}例: {examples(alone['names'])})。そのまま残しています。"
            "この頂点には、ほかの頂点の値は伝わりません。辺が抜けているなら、"
            "辺の表に足してから選び直してください。", []
        ))

    return findings


def network_findings(graphs: Graphs) -> list[dict]:
    """
    同じ網を何度も記録したグラフについての気付きを返す関数

    Parameters
    ----------
    graphs: Graphs
        グラフ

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
    if names:
        findings.append(finding(
            "info", "graph_shared_names",
            f"つながりの違う網に、同じ名前の頂点が {len(names):,} 個あります "
            f"(例: {examples(names)})。同じ場所を別の時に記録したものなら、"
            "graph_id と場所の名前の 2 列の表をフォルダに足すと、同じ場所を"
            "まとめて分けられます。", []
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
        表のファイル), columns (両端などに使った列), shared (全てのグラフで
        同じ表を使うもの. nodes か edges), nodes と edges (グラフごとの数の
        広がり), node_columns と edge_columns (値の列ごとの統計), link_facts の
        数, findings (気付き)
    """
    graphs = data.graphs
    facts = link_facts(graphs)
    shared = [
        name for name, starts in (
            ("nodes", graphs.node_starts), ("edges", graphs.edge_starts)
        ) if starts is None
    ]
    result = {
        "count": len(graphs),
        "networks": int(graphs.networks.max()) + 1,
        "files": data.source.get("files"),
        "columns": data.source.get("columns"),
        "shared": shared,
        "nodes": spread(sizes_of(graphs, "nodes")),
        "edges": spread(sizes_of(graphs, "edges")),
        "node_columns": value_columns(graphs.nodes, seed),
        "edge_columns": value_columns(graphs.edges, seed),
        **facts,
        "findings": link_findings(graphs, facts) + network_findings(graphs),
    }

    return result


def table_finding(frame: pd.DataFrame) -> Optional[dict]:
    """
    普通の表として読んだ表が, 辺の表に見えるときの気付きを返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        表

    Returns
    ----------
    item: Optional[dict]
        気付き (辺の表に見えなければ None)
    """
    pair = edge_columns(list(frame.columns))
    if pair is None or not linked(frame.head(CHECKED_ROWS), pair):
        return None
    item = finding(
        "info", "graph_columns",
        f"列「{pair[0]}」と「{pair[1]}」は、つながっている 2 つの物の名前に"
        "見えます。今は 1 行を 1 件とする表として読んでいます。つながりを使う"
        f"課題なら、「読み込み」で「{LOADER_NAMES['graph']}」を選んで、登録し"
        "直してください。", list(pair)
    )

    return item
