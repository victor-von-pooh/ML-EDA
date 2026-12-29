"""
頂点と辺の表の読み込みのテスト

どの置き方でも, 番号に直した辺の両端を元の名前に戻すと, 表に書いた組に
なるかを確かめる
"""
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    Data, check_place, detect, export_dataset, graph_recipe, graph_tables,
    load_data, prepare, profile
)

# 駅の表 (番号は 0 で始まり, 1 つは値が空, 1 つはどこともつながらない)
STATIONS = "id,name,riders\n001,北,300\n002,中,120\n003,南,\n010,NA,5\n"


def write(root: Path, name: str, **tables: str) -> Path:
    """
    表を CSV で置いたフォルダを作る関数

    Parameters
    ----------
    root: Path
        作る場所
    name: str
        フォルダの名前
    **tables: str
        拡張子を除いたファイルの名前と中身

    Returns
    ----------
    folder: Path
        フォルダ
    """
    folder = root / name
    folder.mkdir()
    for file, text in tables.items():
        (folder / f"{file}.csv").write_text(text, encoding="utf-8")

    return folder


def pairs(data: Data, index: int = 0) -> list[tuple[str, str]]:
    """
    1 枚のグラフの辺の両端を, 元の名前に戻す関数

    Parameters
    ----------
    data: Data
        グラフのデータ
    index: int = 0
        グラフの番号

    Returns
    ----------
    found: list[tuple[str, str]]
        辺の始まりと終わりの名前
    """
    graph = data.graphs.take(index)
    names = graph["names"]
    found = [(names[a], names[b]) for a, b in zip(graph["src"], graph["dst"])]

    return found


def codes(data: Data) -> dict[str, dict]:
    """
    分析の気付きを, 識別子で引けるようにする関数

    Parameters
    ----------
    data: Data
        データ

    Returns
    ----------
    found: dict[str, dict]
        識別子から気付き
    """
    found = {item["code"]: item for item in profile(data)["findings"]}

    return found


@pytest.mark.parametrize(("edges", "column", "expected"), [
    ("source,target,km\n北,中,1.5\n中,南,2\n", "name", ["北", "中", "南", "NA"]),
    ("from,to,km\n001,002,1.5\n002,003,2\n", "id",
     ["001", "002", "003", "010"]),
])
def test_names_to_numbers(
    tmp_path: Path, edges: str, column: str, expected: list[str]
) -> None:
    """
    頂点の表の番号でも名前でも辺を結べて, 元の名前が文字のまま残ることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    edges: str
        辺の表
    column: str
        頂点の名前になる列
    expected: list[str]
        頂点の名前 (001 が 1 に, NA が欠損に変わらない)

    Returns
    ----------
    None
    """
    folder = write(tmp_path, "rail", nodes=STATIONS, edges=edges)
    data = load_data(folder)

    assert detect(folder)[0]["loader"] == "graph"
    assert (data.kind, len(data.frame)) == ("graph", 1)
    assert data.source["name_columns"]["node"] == column
    assert list(data.graphs.node_names) == expected
    assert pairs(data) == [
        (expected[0], expected[1]), (expected[1], expected[2])
    ]
    assert data.graphs.src.dtype == np.int64

    # 値の列は数のまま残り, 両端の列は値に入らない
    assert list(data.graphs.edges.columns) == ["km"]
    assert data.graphs.edges["km"].tolist() == [1.5, 2.0]
    riders = data.graphs.nodes["riders"]
    assert riders.isna().tolist() == [False, False, True, False]
    assert riders[0] == 300


def test_nodes_without_values(tmp_path: Path) -> None:
    """
    番号だけの頂点の表と, 頂点の表の無い辺だけの表を読めることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 見出しの無い, 番号だけの表
    folder = write(tmp_path, "grid", nodes="0\n1\n2\n3\n",
                   edges="source,target\n2,0\n0,1\n")
    data = load_data(folder)
    assert data.graphs.nodes.shape == (4, 0)
    assert list(data.graphs.node_names) == ["0", "1", "2", "3"]
    assert pairs(data) == [("2", "0"), ("0", "1")]

    # 辺だけの表. 番号は小さい順, 文字は出てきた順に並べる
    file = tmp_path / "friends.csv"
    file.write_text("source,target\n10,2\n2,9\n", encoding="utf-8")
    data = load_data(file, "graph")
    assert list(data.graphs.node_names) == ["2", "9", "10"]
    assert pairs(data) == [("10", "2"), ("2", "9")]
    file.write_text("source,target\n台,板\n板,ねじ\n", encoding="utf-8")
    data = load_data(file, "graph")
    assert list(data.graphs.node_names) == ["台", "板", "ねじ"]


def test_edge_list_files(tmp_path: Path) -> None:
    """
    注釈の付いた表, 見出しの無い表, 関係の名前の付いた 3 列の表を読める
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 注釈の最後の行に列の名前がある表 (そのまま読むとグラフ)
    file = tmp_path / "roads.txt"
    file.write_text(
        "# Road network\n# Nodes: 3 Edges: 2\n# FromNodeId\tToNodeId\n"
        "0\t1\n1\t5\n", encoding="utf-8"
    )
    assert detect(file)[0]["loader"] == "graph"
    data = load_data(file)
    assert pairs(data) == [("0", "1"), ("1", "5")]

    # 注釈の付いた, 列の名前の無い表
    file.write_text("# 道のつながり\n0 1\n1 2\n2 3\n3 0\n", encoding="utf-8")
    assert len(load_data(file).graphs.src) == 4

    # 注釈も列の名前も無い, 整数の 2 列の表は, 数を並べた表を先にする
    file.write_text("0\t1\n1\t2\n2\t3\n3\t0\n", encoding="utf-8")
    assert [item["loader"] for item in detect(file)] == [
        "csv", "text_lines", "graph"
    ]

    # 見出しの無い, 重みの付いた表
    file = tmp_path / "power.edges"
    file.write_text("a b 0.5\nb c 0.25\n", encoding="utf-8")
    data = load_data(file)
    assert pairs(data) == [("a", "b"), ("b", "c")]
    assert data.graphs.edges["weight"].tolist() == [0.5, 0.25]

    # 始まり, 関係, 終わりの 3 列
    file = tmp_path / "parts.tsv"
    file.write_text("ねじ\t留める\t板\n板\t支える\t台\n台\t支える\t箱\n",
                    encoding="utf-8")
    data = load_data(file, "graph")
    assert pairs(data) == [("ねじ", "板"), ("板", "台"), ("台", "箱")]
    assert data.graphs.edges["relation"].tolist() == [
        "留める", "支える", "支える"
    ]


def test_counts_without_fixing(tmp_path: Path) -> None:
    """
    重複した辺, 自分に戻る辺, つながっていない頂点を, 直さずに数えることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 北と中の辺は 3 行 (うち 2 行は値も同じ). 逆向きは重複に数えない
    folder = write(
        tmp_path, "rail", nodes=STATIONS,
        edges="source,target,km\n北,中,1\n北,中,1\n北,中,3\n中,北,1\n南,南,0\n"
    )
    data = load_data(folder)
    result = profile(data)["graphs"]
    found = codes(data)

    assert result["repeated_edges"] == {"rows": 2, "same_values": 1}
    assert (result["self_loops"], result["both_ways"]) == (1, 4)
    assert result["isolated_nodes"] == {"count": 2, "names": ["南", "NA"]}
    assert result["node_columns"]["riders"]["missing"] == 1
    assert found["graph_repeated_edges"]["severity"] == "warning"
    assert "2 行で、うち 1 行" in found["graph_repeated_edges"]["message"]
    assert "1 本" in found["graph_self_loops"]["message"]
    assert "「南」、「NA」" in found["graph_isolated_nodes"]["message"]
    assert len(data.graphs.src) == 5


def test_many_graphs(tmp_path: Path) -> None:
    """
    graph_id で分かれた大きさの違うグラフを, 行の順に依らずに読み, 同じ網を
    見つけることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 朝と夜は同じ網で, 昼は辺が 1 本多い
    links = {
        "朝": [("a", "b"), ("b", "c")],
        "昼": [("a", "b"), ("b", "c"), ("c", "d")],
        "夜": [("b", "c"), ("a", "b")],
    }
    held = {"朝": "abc", "昼": "abcd", "夜": "cab"}
    nodes = [(graph, name, "西" if graph == "昼" else "東", index)
             for graph, names in held.items()
             for index, name in enumerate(names)]
    edges = [(graph, *pair, index) for graph, rows in links.items()
             for index, pair in enumerate(rows)]
    rng = np.random.default_rng(0)
    folder = tmp_path / "days"
    folder.mkdir()
    table = pd.DataFrame(nodes, columns=["graph_id", "node", "city", "load"])
    table.to_csv(folder / "nodes.csv", index=False)
    mixed = pd.DataFrame(
        edges, columns=["graph_id", "source", "target", "flow"]
    ).iloc[rng.permutation(len(edges))]
    mixed.to_csv(folder / "edges.csv", index=False)
    (folder / "graphs.csv").write_text(
        "graph_id,nodes,rain\n夜,x,0\n朝,y,1\n昼,z,2\n", encoding="utf-8"
    )
    data = load_data(folder)

    # どのグラフも, 番号を名前に戻すと元の組
    assert data.frame["graph"].tolist() == ["朝", "昼", "夜"]
    for index, name in enumerate(data.frame["graph"]):
        assert sorted(pairs(data, index)) == sorted(links[name])
        assert list(data.graphs.take(index)["names"]) == list(held[name])
        rows = data.graphs.take(index)["nodes"]
        assert rows["load"].tolist() == list(range(len(held[name])))

    # 同じ網の番号と, グラフの表の列, グラフごとに 1 つに決まる列
    assert data.frame["network"].tolist() == [0, 1, 0]
    assert data.frame["nodes"].tolist() == [3, 4, 3]
    assert data.frame["nodes.1"].tolist() == ["y", "z", "x"]
    assert data.frame["rain"].tolist() == [1, 2, 0]
    assert data.frame["city"].tolist() == ["東", "西", "東"]
    assert "load" not in data.frame.columns
    found = codes(data)
    assert "元の網は 2 個" in found["graph_same_networks"]["message"]
    assert "3 個" in found["graph_shared_names"]["message"]


@pytest.mark.parametrize("suffix", ["csv", "parquet"])
@pytest.mark.parametrize(("nodes", "edges", "column"), [
    # グラフの番号の列が, 知っている名前でない
    (["町", "駅", "人"], ["町", "始点", "終点"], "町"),
    # まとめる単位の違う列もある
    (["県", "町", "駅", "人"], ["県", "町", "始点", "終点"], "町"),
    # どの町の番号も含む通し番号もある (1 枚と読むと, 全ての辺が初めの町を指す)
    (["通し", "町", "駅", "人"], ["町", "始点", "終点"], "町"),
    # 種類の列は, 分けるのに使えない
    (["種類", "町", "駅"], ["種類", "町", "始点", "終点"], "町"),
])
def test_graph_column_from_values(
    tmp_path: Path, nodes: list[str], edges: list[str], column: str,
    suffix: str
) -> None:
    """
    グラフの番号の列を, 名前で決まらなくても値から見つけることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    nodes: list[str]
        頂点の表の列
    edges: list[str]
        辺の表の列
    column: str
        グラフの番号の列
    suffix: str
        表のファイルの拡張子

    Returns
    ----------
    None
    """
    # parquet の読み書きは extras の parquet
    if suffix == "parquet":
        pytest.importorskip("pyarrow")

    # 町ごとに 0 から番号を付け直した駅と, 隣どうしを結ぶ道
    sizes = {"北": 4, "南": 2, "東": 3}
    rows = [{"県": "A" if town != "東" else "B", "町": town, "駅": index,
             "種類": index % 2, "人": 10 * index}
            for town, size in sizes.items() for index in range(size)]
    held = pd.DataFrame(rows)
    held["通し"] = range(len(held))
    lines = held.assign(始点=held["駅"], 終点=held["駅"] + 1)
    lines = lines[lines["終点"] < lines["町"].map(sizes)]
    folder = tmp_path / "towns"
    folder.mkdir()
    for name, table in (("nodes", held[nodes]), ("edges", lines[edges])):
        if suffix == "csv":
            table.to_csv(folder / f"{name}.csv", index=False)
        else:
            table.to_parquet(folder / f"{name}.parquet", index=False)
    data = load_data(folder)

    # どの町も, 自分の町の駅だけをつなぐ
    assert data.frame["graph"].tolist() == list(sizes)
    for index, size in enumerate(sizes.values()):
        assert pairs(data, index) == [
            (str(place), str(place + 1)) for place in range(size - 1)
        ]
    names = data.source["name_columns"]
    assert (names["node_graph"], names["edge_graph"]) == (column, column)
    assert names["node"] == "駅"
    found = codes(data)
    assert f"列「{column}」の値ごとに、3 枚" in found["graph_divided"]["message"]

    # 設定で選んだときと同じ. 選んだ列は伝え直さない
    chosen = load_data(folder, "graph", graph_column=column,
                       node_column="駅")
    pd.testing.assert_frame_equal(chosen.frame, data.frame)
    assert "graph_divided" not in codes(chosen)


def test_whole_network_is_not_divided(tmp_path: Path) -> None:
    """
    頂点の名前が重ならない表は, 分けられる列があっても 1 枚のグラフとして
    読み, 分けられることだけを伝えるのを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    nodes = "町,駅\n北,a\n北,b\n南,c\n南,d\n"
    folder = write(tmp_path, "apart", nodes=nodes,
                   edges="町,始点,終点\n北,a,b\n南,c,d\n")
    data = load_data(folder)
    assert (len(data.graphs), pairs(data)) == (1, [("a", "b"), ("c", "d")])
    message = codes(data)["graph_can_divide"]["message"]
    assert "「町」の値ごとに分けて、2 枚" in message
    data = load_data(folder, "graph", graph_column="町")
    assert data.frame["graph"].tolist() == ["北", "南"]

    # 町をまたぐ道か, 1 種類の値しか無い列では, 分けられない
    for name, edges in (("across", "町,始点,終点\n北,a,b\n北,b,c\n南,c,d\n"),
                        ("lines", "始点,終点\na,b\nb,c\n")):
        data = load_data(write(tmp_path, name, nodes=nodes, edges=edges))
        assert len(data.graphs) == 1
        assert not {"graph_can_divide", "graph_divided"} & set(codes(data))


def test_group_table_with_found_column(tmp_path: Path) -> None:
    """
    値から見つけたグラフの番号の列で, グラフごとの表もつなぐことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = write(
        tmp_path, "towns", towns="町,人口\n南,5\n北,9\n",
        nodes="町,駅\n北,a\n北,b\n南,a\n南,b\n南,c\n",
        edges="町,始点,終点\n北,a,b\n南,b,a\n南,b,c\n"
    )
    data = load_data(folder)
    assert data.frame["人口"].tolist() == [9, 5]
    assert data.source["files"]["graphs"] == "towns.csv"
    message = codes(data)["graph_shared_names"]["message"]
    assert "列「町」と、場所の名前の列がある表" in message


def test_same_network_any_direction(tmp_path: Path) -> None:
    """
    辺の両端を入れ替えただけのグラフを同じ網とし, 両端の番号は表の向きのまま
    残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 朝の道と, 両端を全て入れ替えた昼の道と, つなぐ所の違う夜の道
    links = {
        "朝": [("a", "b"), ("b", "c"), ("c", "d")],
        "昼": [("b", "a"), ("c", "b"), ("d", "c")],
        "夜": [("a", "b"), ("b", "c"), ("b", "d")],
    }
    file = tmp_path / "links.csv"
    file.write_text("graph_id,source,target\n" + "".join(
        f"{name},{start},{end}\n"
        for name, rows in links.items() for start, end in rows
    ), encoding="utf-8")
    data = load_data(file)
    names = data.frame["graph"].tolist()
    codes = dict(zip(names, data.graphs.networks))
    assert codes["朝"] == codes["昼"] != codes["夜"]
    assert pairs(data, names.index("昼")) == links["昼"]


def test_one_table_for_every_graph(tmp_path: Path) -> None:
    """
    頂点か辺の表の片方にだけ graph_id があれば, もう片方を全てのグラフで
    使うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 同じ道の速さを 2 回記録した表. 2 回目は頂点の順が違う
    nodes = "graph_id,node,speed\n1,a,30\n1,b,40\n2,b,20\n2,a,10\n"
    folder = write(tmp_path, "speed", nodes=nodes, edges="from,to\na,b\n")
    data = load_data(folder)
    assert data.graphs.edge_starts is None
    assert [pairs(data, index) for index in range(2)] == [[("a", "b")]] * 2
    assert data.graphs.take(1)["nodes"]["speed"].tolist() == [10, 20]
    result = profile(data)["graphs"]
    assert (result["networks"], result["shared"]) == (1, ["edges"])
    assert "graph_one_network" in codes(data)

    # 場所は同じで, 通れる道が日ごとに違う表
    edges = "graph_id,source,target\n1,a,b\n2,b,c\n2,a,b\n"
    folder = write(tmp_path, "open", nodes="node,x\na,1\nb,2\nc,3\n",
                   edges=edges)
    data = load_data(folder)
    assert data.graphs.node_starts is None
    assert pairs(data, 1) == [("b", "c"), ("a", "b")]
    assert data.frame["network"].tolist() == [0, 1]
    assert profile(data)["graphs"]["isolated_nodes"]["names"] == ["c"]
    found = codes(data)
    assert "同じ頂点を使い" in found["graph_same_nodes"]["message"]
    assert "graph_shared_names" not in found

    # グラフごとに頂点が違えば, 1 つの辺の表は使えない
    nodes = "graph_id,node\n1,a\n1,b\n2,a\n2,c\n"
    folder = write(tmp_path, "mixed", nodes=nodes, edges="from,to\na,b\n")
    with pytest.raises(ValueError, match="グラフごとに違います"):
        load_data(folder)


def test_shared_edges_counted_once(tmp_path: Path) -> None:
    """
    全てのグラフが同じ辺を使うときは 1 枚の数, 使わないときは合計だと
    伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    nodes = "graph_id,node,speed\n1,a,3\n1,b,4\n1,c,1\n2,a,2\n2,b,1\n2,c,5\n"
    links = ["a,b", "a,b", "b,b"]
    folder = write(tmp_path, "one", nodes=nodes,
                   edges="\n".join(["from,to", *links]))
    both = [f"{graph},{link}" for graph in (1, 2) for link in links]
    other = write(tmp_path, "each", nodes=nodes,
                  edges="\n".join(["graph_id,from,to", *both]))
    shared, each = codes(load_data(folder)), codes(load_data(other))
    for code in (
        "graph_repeated_edges", "graph_self_loops", "graph_isolated_nodes"
    ):
        assert "1 枚の数です" in shared[code]["message"]
        assert "全てのグラフの合計です" in each[code]["message"]
    assert "1 本" in shared["graph_self_loops"]["message"]
    assert "2 本" in each["graph_self_loops"]["message"]


def test_missing_values_are_told(tmp_path: Path) -> None:
    """
    値の無い行の数と, どの列とどのグラフにあるか, 学習でどう扱うかを伝えること
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 町ごとの道. 道の長さは 2 つの町で, 人口は 1 つの町で空
    towns = ["東町", "西町", "南町", "北町"]
    nodes = "".join(f"{town},{name},{index}\n" for town in towns
                    for index, name in enumerate("abc"))
    edges = "".join(f"{town},a,b,{'' if town == '西町' else 1}\n"
                    f"{town},b,c,{'' if town in towns[1:3] else 2}\n"
                    for town in towns)
    tables = {"nodes": f"graph_id,node,x\n{nodes}",
              "edges": f"graph_id,source,target,km\n{edges}"}
    data = load_data(write(tmp_path, "towns", **tables, graphs=(
        "graph_id,people\n東町,5\n西町,\n南町,7\n北町,8\n"
    )))
    found = codes(data)["graph_missing_values"]
    message = found["message"]
    assert (found["severity"], found["columns"]) == ("warning", [])
    assert ("辺の列「km」は 3 行 (グラフ 2 枚: 「西町」、「南町」)、グラフの列"
            "「people」は 1 行 (グラフ 1 枚: 「西町」)。学習では") in message
    assert "1 枚も除かずに、値の無い所を 0 として計算します" in message

    # 書き出しでも, グラフを除かずに 0 と印を入れる
    info = export_dataset(data, graph_recipe(data), tmp_path / "out")
    assert sum(item["graphs"] for item in info["splits"].values()) == 4
    assert {"km_known", "people_known"} <= {
        item["name"] for item in info["arrays"]
    }

    # 値がそろっていれば何も言わない
    whole = tables["edges"].replace(",\n", ",3\n")
    folder = write(tmp_path, "whole", nodes=tables["nodes"], edges=whole)
    assert "graph_missing_values" not in codes(load_data(folder))


def test_missing_values_in_one_graph(tmp_path: Path) -> None:
    """
    1 枚のグラフと, 全てのグラフが同じ表を使うデータでは, 値の無い頂点と辺を名
    前で伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 行ごとに違う文の列は学習に使わないので, 空の行があっても数えない
    folder = write(
        tmp_path, "rail", nodes=(
            "name,kind,riders,memo\n北,東線,3,朝\n中,,,\n南,西線,,昼\n"
            "港,東線,,夜\n岬,西線,,夕\n"
        ), edges="source,target,km\n北,中,1\n中,南,\n南,港,2\n港,岬,3\n"
    )
    message = codes(load_data(folder))["graph_missing_values"]["message"]
    assert "頂点の列「kind」は 1 行 (例: 「中」)" in message
    assert "「riders」は 4 行 (例: 「中」、「南」、「港」 など)" in message
    assert "辺の列「km」は 1 行 (例: 「中」から「南」)" in message
    assert "学習では、値の無い所を 0 (文字の列は、どの種類とも違う番号)" in message
    assert "memo" not in message

    # 全てのグラフが同じ辺を使えば, 1 枚分の辺を名前で伝える
    folder = write(
        tmp_path, "speed", edges="from,to,kind\na,b,x\nb,a,\na,a,x\n",
        nodes="graph_id,node,speed\n1,a,30\n1,b,40\n2,a,20\n2,b,10\n"
    )
    message = codes(load_data(folder))["graph_missing_values"]["message"]
    assert "辺の列「kind」は 1 行 (例: 「b」から「a」)" in message
    assert "値の無い所をどの種類とも違う番号として" in message


def test_many_missing_columns(tmp_path: Path) -> None:
    """
    値の無い列が多ければ, 先の 3 つだけを挙げて残りは数にし, 並びの値の列があっ
    ても分析と書き出しが止まらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = tmp_path / "nested"
    folder.mkdir()
    rows = [{"name": name, "lines": ["東線", name], **{
        f"x{number}": None if name == "b" else number for number in range(5)
    }} for name in "abc"]
    links = [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}]
    for name, table in (("nodes", rows), ("edges", links)):
        (folder / f"{name}.json").write_text(json.dumps(table), "utf-8")
    data = load_data(folder, loader="graph")
    message = codes(data)["graph_missing_values"]["message"]
    assert "「x2」は 1 行 (例: 「b」)。ほかに 2 列にもあります。" in message
    assert "x3" not in message
    info = export_dataset(data, {"unit": "whole"}, tmp_path / "out")
    assert "lines" not in {item["name"] for item in info["arrays"]}
    assert any("「lines」" in note for note in info["notes"])


def test_whole_numbers_match(tmp_path: Path) -> None:
    """
    欠けた値のある表を書き出したときに付く 1.0 を, 1 と同じ名前として読む
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 頂点の表の番号, 片方の表のグラフの番号, 辺だけの表の両端
    folder = write(tmp_path, "ids", nodes="id,x\n1.0,5\n2.0,6\n",
                   edges="source,target\n1,2\n2,1\n")
    data = load_data(folder)
    assert pairs(data) == [("1", "2"), ("2", "1")]
    folder = write(
        tmp_path, "groups", nodes="graph_id,id\n1.0,a\n1.0,b\n2.0,a\n2.0,b\n",
        edges="graph_id,source,target\n1,a,b\n2,b,a\n"
    )
    data = load_data(folder)
    assert data.frame["graph"].tolist() == ["1", "2"]
    file = tmp_path / "ends.csv"
    file.write_text("source,target\n1.0,2.0\n2.0,10.0\n", encoding="utf-8")
    data = load_data(file, "graph")
    assert list(data.graphs.node_names) == ["1", "2", "10"]

    # 片方の列にだけ文字が混ざっていても, 同じ頂点のまま
    file.write_text("source,target\n1.0,2.0\n2.0,v1.0\n", encoding="utf-8")
    data = load_data(file, "graph")
    assert pairs(data) == [("1", "2"), ("2", "v1.0")]


@pytest.mark.parametrize(("columns", "kind"), [
    # 出どころの番号と, 0 か 1 の正解
    ({"source": (1, 5), "target": (0, 1)}, "table"),
    ({"source": (0, 1), "target": (0, 1)}, "table"),
    # 期間の始まりと終わり
    ({"from": "day", "to": "week"}, "timeseries"),
    ({"head": (10, 40), "tail": (10, 40), "result": (0, 1)}, "table"),
    # 予測用の表は, 正解の列だけが無い
    ({"from": "station", "to": "station", "distance": (1, 90),
      "minutes": (1, 60)}, "table"),
    ({"from": "station", "to": "station", "distance": (1, 90)}, "table"),
    ({"origin": "station", "destination": "station", "cost": (100, 900)},
     "table"),
])
def test_tables_stay_first(
    tmp_path: Path, columns: dict[str, Any], kind: str
) -> None:
    """
    辺の両端と同じ名前の列を持つ普通の表が, 今までどおりに読まれることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    columns: dict[str, Any]
        列の名前と, 値の作り方 (整数の範囲, day, week, station のどれか)
    kind: str
        読んだデータの種類

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    days = pd.date_range("2025-01-01", periods=300)
    values = {
        name: rng.integers(made[0], made[1] + 1, 300)
        if isinstance(made, tuple) else {
            "day": days.strftime("%Y-%m-%d"),
            "week": (days + pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
            "station": [f"駅{number}" for number in rng.integers(0, 20, 300)],
        }[made]
        for name, made in columns.items()
    }
    file = tmp_path / "table.csv"
    pd.DataFrame(values).to_csv(file, index=False)
    data = load_data(file)

    assert detect(file)[0]["loader"] == "csv"
    assert (data.kind, len(data.frame)) == (kind, 300)
    assert list(data.frame.columns) == list(columns)

    # 両端に同じ名前が出てくる表は, グラフとしての読み方を伝える
    if "station" in columns.values():
        assert detect(file)[1]["loader"] == "graph"
        assert "「頂点と辺の表 (グラフ)」" in codes(data)["graph_columns"][
            "message"
        ]
    if kind == "timeseries" or columns.get("target") == (0, 1):
        assert "graph_columns" not in codes(data)


def test_ordinary_tables_stay(tmp_path: Path) -> None:
    """
    target の列だけの表と, 翻訳の組や測った値の表は, 辺の表の候補にも
    しないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    file = tmp_path / "table.csv"
    for text in (
        "x,target\n1,2\n2,3\n3,1\n",
        f"source,target\n{'I like it. ' * 9},好きです\nHello,こんにちは\n",
        "source,target\n0.5,1.5\n1.5,0.5\n",
    ):
        file.write_text(text, encoding="utf-8")
        assert [item["loader"] for item in detect(file)] == ["csv"]
        assert "graph_columns" not in codes(load_data(file))

    # 1 つの欄に宛先が並んだ, メールの記録
    file = tmp_path / "mails.json"
    file.write_text(
        '[{"from": ["a"], "to": ["b", "c"]}, {"from": ["b"], "to": ["a"]}]',
        encoding="utf-8"
    )
    assert "graph_columns" not in codes(load_data(file))


def test_large_network_stays_choosable(tmp_path: Path) -> None:
    """
    先頭の行では同じ頂点が 2 度出てこない大きな網も, 読み込みで選べて,
    気付きで伝わることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 初めの 1 万行は, 始まりと終わりの頂点が 1 つも重ならない
    names = np.array([f"station_{number:05}" for number in range(20_000)])
    start = np.r_[np.arange(10_000), np.arange(10_000, 20_000)]
    end = np.r_[np.arange(10_000, 20_000), np.arange(10_000)]
    file = tmp_path / "links.csv"
    pd.DataFrame({
        "source": names[start], "target": names[end], "km": start % 7
    }).to_csv(file, index=False)
    data = load_data(file)
    found = codes(data)["graph_columns"]

    assert [item["loader"] for item in detect(file)] == ["csv", "graph"]
    assert data.kind == "table"
    assert found["columns"] == ["source", "target"]
    assert "登録し直してください" in found["message"]
    assert len(load_data(file, "graph").graphs.nodes) == 20_000


def test_sure_graphs_come_first(tmp_path: Path) -> None:
    """
    置き方で頂点と辺のデータだと分かるものはグラフとして読み, 普通の表に
    戻す方法を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # グラフの番号の列がある, 辺だけの表
    file = tmp_path / "links.csv"
    file.write_text("graph_id,source,target\n1,a,b\n2,b,c\n", encoding="utf-8")
    data = load_data(file)
    assert (data.kind, len(data.graphs)) == ("graph", 2)
    assert "「CSV」を選んで" in codes(data)["graph_as_table"]["message"]

    # 頂点の表と辺の表のフォルダと, 普通の表としては読めないファイル
    folder = write(tmp_path, "rail", nodes=STATIONS,
                   edges="source,target\n北,中\n")
    message = codes(load_data(folder))["graph_as_table"]["message"]
    assert "フォルダを開いてそのファイルを選んで" in message
    file = tmp_path / "power.edges"
    file.write_text("a b\nb c\n", encoding="utf-8")
    assert "graph_as_table" not in codes(load_data(file))


@pytest.mark.parametrize("note", ["road network", "bus network"])
def test_notes_are_not_names(tmp_path: Path, note: str) -> None:
    """
    語の数が列の数と同じ説明の注釈を, 列の名前と取り違えないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    note: str
        注釈の行の言葉

    Returns
    ----------
    None
    """
    file = tmp_path / "links.txt"
    file.write_text(f"# {note}\n1 2\n1 3\n2 3\n3 1\n", encoding="utf-8")
    data = load_data(file)
    assert pairs(data) == [("1", "2"), ("1", "3"), ("2", "3"), ("3", "1")]

    # 注釈の行に列の名前がある, 頂点の表
    folder = write(tmp_path, "grid", edges="source,target\n1,2\n2,3\n")
    (folder / "nodes.txt").write_text("# id load\n1 5\n2 5\n3 7\n")
    data = load_data(folder)
    assert data.graphs.nodes["load"].tolist() == [5, 5, 7]


@pytest.mark.parametrize(("train", "other", "graph"), [
    # 提出の見本と, 正解の無い表は, 番号の列に両端の値があっても頂点の表では
    # ない
    ("id,source,target\n1,3,1\n2,1,0\n3,2,1\n", "id,target\n1,0\n2,0\n3,0\n",
     False),
    ("id,source,target\n1,3,1\n2,1,0\n3,2,1\n", "id,source\n1,2\n2,2\n3,1\n",
     False),
    # 両端の値が, 別の表のどの列にもほとんど無い
    ("from,to,price\nA,B,1\nB,C,2\nC,D,3\n", "day,rain,place\n1,0,A\n2,1,Z\n",
     False),
    # 頂点の表に, target という名前の値がある
    ("source,target\n1,3\n2,1\n3,2\n", "id,target\n1,0\n2,0\n3,1\n", True),
    # 頂点の表は無く, グラフごとの値の表がある
    ("graph_id,source,target\n1,a,b\n2,b,c\n", "graph_id,x\n1,0\n2,1\n", True),
])
def test_folders_with_nodes(
    tmp_path: Path, train: str, other: str, graph: bool
) -> None:
    """
    辺の両端の名前の表と, もう 1 つの表のフォルダを, 頂点が並んでいるとき
    だけグラフとして読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    train: str
        両端の名前の列がある表
    other: str
        もう 1 つの表
    graph: bool
        グラフとして読むか

    Returns
    ----------
    None
    """
    folder = write(tmp_path, "tables", train=train, other=other)
    assert [item["loader"] for item in detect(folder)] == ["graph"] * graph
    if graph:
        assert load_data(folder).kind == "graph"
        return
    reason = check_place(folder)["reason"]
    assert "1 つだけ選んで" in reason
    assert ("そろえると" in reason) == other.startswith("day")


def test_nodes_beyond_first_rows(tmp_path: Path) -> None:
    """
    辺の表の先頭の頂点が, 頂点の表の先頭に無い大きな網のフォルダも, グラフと
    して読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    count = 20_000
    numbers = np.arange(count)[::-1]
    folder = tmp_path / "roads"
    folder.mkdir()
    pd.DataFrame({"id": range(count), "x": range(count)}).to_csv(
        folder / "nodes.csv", index=False
    )
    pd.DataFrame({"source": numbers[:-1], "target": numbers[1:]}).to_csv(
        folder / "edges.csv", index=False
    )
    assert detect(folder)[0]["loader"] == "graph"
    assert len(load_data(folder).graphs.nodes) == count


def test_split_tables_keep_guide(tmp_path: Path) -> None:
    """
    学習用とテスト用の表に分かれたフォルダでは, 1 つだけ選ぶ案内を先に
    出し, 辺の両端の名前の話をしないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    rows = "from,to,price\nA,B,1\nB,C,2\nC,A,3\n"
    folder = write(tmp_path, "trips", train=rows, test=rows)
    reason = check_place(folder)["reason"]
    assert detect(folder) == []
    assert "1 つだけ選んで" in reason
    assert "source" not in reason


@pytest.mark.parametrize(("tables", "options", "message"), [
    ({"nodes": "id\na\nb\n", "edges": "source,target\na,b\nb,c\nd,c\n"}, {},
     r"2 本が、頂点の表 \(nodes.csv\) に無い頂点を.*「d」、「c」.*その辺を消し"),
    ({"nodes": "graph_id,id\n1,a\n1,b\n2,b\n",
      "edges": "graph_id,source,target\n1,a,b\n2,a,b\n"}, {},
     "1 本が.*「グラフ 2 の a」"),
    ({"nodes": "id,x\na,1\na,2\nb,3\n", "edges": "source,target\na,b\n"}, {},
     "同じ頂点が 2 行以上.*graph_id"),
    # 名前は頂点の表にあるが, 何行もある. 分ける列が片方の表にだけあるとき,
    # 名前が表ごとに違うとき, 無いとき, 選んだ列では足りないとき
    ({"nodes": "日,駅\n1,a\n1,b\n2,a\n2,b\n", "edges": "始点,終点\na,b\n"}, {},
     "列「駅」では、同じ頂点が.*列「日」で分けると.*graph_id に変えて"),
    ({"nodes": "町,駅\n北,a\n北,b\n南,a\n南,b\n",
      "edges": "市,始点,終点\n北,a,b\n南,b,a\n"}, {},
     "列「駅」では、同じ頂点が.*列「町」で分けると.*「町」がグラフの番号でなければ"),
    ({"nodes": "駅,人\na,1\nb,2\na,3\nb,4\n", "edges": "始点,終点\na,b\n"}, {},
     "列「駅」では、同じ頂点が.*グラフの番号の列.*両方に足して"),
    ({"nodes": "県,駅\nA,a\nA,b\nA,a\nB,b\n",
      "edges": "県,始点,終点\nA,a,b\nB,b,b\n"}, {"graph_column": "県"},
     "1 枚のグラフの中に同じ頂点が 2 行以上あります.*1 行にまとめて"),
    # 見つけた列で分けた後に, 1 本だけ無い頂点を指す
    ({"nodes": "町,駅\n北,a\n北,b\n南,a\n南,b\n",
      "edges": "町,始点,終点\n北,a,b\n南,b,a\n南,b,z\n"}, {},
     "1 本が.*「グラフ 南 の z」"),
    ({"nodes": "町,駅\n北,a\n北,b\n南,a\n南,\n南,\n",
      "edges": "町,始点,終点\n北,a,b\n南,a,a\n"}, {},
     "2 行は、列 「駅」、「町」 が空です"),
    ({"edges": "source,target\na,b\nb,\n"}, {}, "1 行は、列.*空です"),
    ({"one": "source,target\na,b\n", "two": "from,to\na,b\n"}, {},
     "2 つあります"),
    ({"nodes": "id\nx\ny\n", "edges": "source,target\na,b\nb,a\n"}, {},
     "指す頂点.*がありません"),
    ({"edges": "source,target\n"}, {}, "1 本もありません|値の行がありません"),
    ({"nodes": "id,x\na,1\nb,2\n", "edges": "source,target\n"}, {},
     r"辺の表 \(edges.csv\) に、辺が 1 本もありません"),
    ({"edges": "p,q\na,b\n"}, {}, "「辺の始まりの列」"),
    ({"edges": "p,q\na,b\n"}, {"from_column": "p"}, "違う列を 2 つとも"),
    ({"nodes": "id\na\nb\n", "edges": "source,target\na,b\n"},
     {"node_column": "z"}, "列「z」がありません"),
    ({"a": "x\n1\n", "b": "x\n1\n", "c": "x\n1\n", "d": "x\n1\n"}, {},
     "4 個ある"),
])
def test_refused_tables(
    tmp_path: Path, tables: dict[str, str], options: dict[str, Any],
    message: str
) -> None:
    """
    読めない置き方で, 理由と直し方を伝えて止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    tables: dict[str, str]
        ファイルの名前と中身
    options: dict[str, Any]
        読み込みの設定
    message: str
        エラーの文に入る言葉

    Returns
    ----------
    None
    """
    folder = write(tmp_path, "wrong", **tables)
    with pytest.raises(ValueError, match=message):
        load_data(folder, "graph", **options)


def test_chosen_columns(tmp_path: Path) -> None:
    """
    名前で決まらない列を設定で選べることと, 選ぶ前の案内を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = write(
        tmp_path, "rail", nodes="駅,番\nA,1\nB,2\nA,2\nB,1\n",
        edges="左,右,回\nA,B,1\nB,A,2\n"
    )
    assert "source と target" in check_place(folder)["reason"]
    data = load_data(
        folder, "graph", from_column="左", to_column="右", node_column="駅",
        graph_column="番"
    )
    assert data.frame["graph"].tolist() == ["1", "2"]
    assert pairs(data, 1) == [("A", "B"), ("B", "A")]


def test_chosen_ends_are_enough(tmp_path: Path) -> None:
    """
    辺の両端の列を選べば, 読み込みの種類を言わなくても, 決まった名前でない列の
    表をグラフとして読めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    ends = {"from_column": "どこから", "to_column": "どこまで"}
    folder = write(
        tmp_path, "roads", nodes="交差点,高さ\nA,1\nB,2\nC,3\n",
        edges="どこから,どこまで,長さ\nA,B,1\nB,C,2\n"
    )
    assert detect(folder) == []
    assert "「辺の始まりの列」と「辺の終わりの列」" in str(
        check_place(folder)["reason"]
    )
    data = load_data(folder, **ends)
    assert pairs(data) == [("A", "B"), ("B", "C")]
    assert data.source["loader"] == "graph"

    # 辺の表だけのファイルも, 選ばなければ普通の表
    file = folder / "edges.csv"
    assert load_data(file).kind == "table"
    assert pairs(load_data(file, **ends)) == [("A", "B"), ("B", "C")]


@pytest.mark.parametrize(("options", "message"), [
    ({"from_column": "出"}, "違う列を 2 つとも選んで"),
    ({"to_column": "着"}, "違う列を 2 つとも選んで"),
    ({"from_column": "出", "to_column": "無い列"},
     "「出」と「無い列」の両方がある表がありません .*edges.csv: 出, 着, 町"),
    ({"from_column": "町", "to_column": "駅"},
     "「町」と「駅」の両方がある表がありません"),
    ({"from_column": "町", "to_column": "色"},
     "「町」と「色」のある表が 2 つあり .*辺の表だけにある列を選び直すか"),
    # 頂点でない列
    ({"from_column": "出", "to_column": "色"},
     "1 本が、.*に無い頂点を.*「辺の終わりの列」を選び直して.*列が合っているなら"),
])
def test_wrong_ends_are_told(
    tmp_path: Path, options: dict[str, str], message: str
) -> None:
    """
    辺の両端の列を選び間違えたら, 直し方の分かる文で止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    options: dict[str, str]
        選んだ列
    message: str
        エラーの文に入る言葉

    Returns
    ----------
    None
    """
    folder = write(tmp_path, "rail", nodes="町,駅名,色\nX,A,赤\nX,B,青\n",
                   edges="出,着,町,色\nA,B,X,赤\n")
    with pytest.raises(ValueError, match=message):
        load_data(folder, **options)


def test_columns_to_choose(tmp_path: Path) -> None:
    """
    選べる列の一覧を, CSV と JSON の先頭だけを読んで返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = write(tmp_path, "roads", nodes="交差点,高さ\nA,1\n",
                   edges="どこから,どこまで\nA,B\n")
    (folder / "README.txt").write_text("説明", encoding="utf-8")
    assert graph_tables(folder) == {
        "edges.csv": ["どこから", "どこまで"], "nodes.csv": ["交差点", "高さ"]
    }
    assert graph_tables(str(folder / "nodes.csv")) == {
        "nodes.csv": ["交差点", "高さ"]
    }

    # 先頭に入りきらない大きさの表と, 小さい表
    names = ["どこから", "どこまで", "長さ"]
    for count in (3, 5000):
        frame = pd.DataFrame({name: range(count) for name in names})
        frame.to_csv(tmp_path / "a.csv", index=False)
        frame.to_json(tmp_path / "a.json", orient="records")
        frame.to_json(tmp_path / "a.jsonl", orient="records", lines=True)
        for suffix in ("csv", "json", "jsonl"):
            file = tmp_path / f"a.{suffix}"
            assert graph_tables(file) == {file.name: names}, (suffix, count)
    (tmp_path / "a.json").write_text("[" + "1, " * 40_000, encoding="utf-8")
    (tmp_path / "a.jsonl").write_text("{", encoding="utf-8")
    assert graph_tables(tmp_path / "a.json") == {"a.json": []}
    assert graph_tables(tmp_path / "a.jsonl") == {"a.jsonl": []}

    # グラフとして読めない場所
    write(folder, "many", **{name: "a,b\n1,2\n" for name in "pqrs"})
    assert graph_tables(folder / "many") == {}
    (folder / "dataset.yaml").write_text("", encoding="utf-8")
    assert graph_tables(folder) == {}
    with pytest.raises(FileNotFoundError):
        graph_tables(tmp_path / "無い場所")


@pytest.mark.parametrize(("suffix", "library"), [
    ("parquet", "pyarrow"), ("xlsx", "openpyxl")
])
def test_columns_to_choose_need_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str,
    library: str
) -> None:
    """
    parquet と Excel からも選べる列を返し, 読むライブラリが無ければ空の並びを
    返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ライブラリを隠す道具
    suffix: str
        拡張子
    library: str
        読むのに要るライブラリ

    Returns
    ----------
    None
    """
    pytest.importorskip(library)
    file = tmp_path / f"a.{suffix}"
    frame = pd.DataFrame({"どこから": ["A"], "どこまで": ["B"]})
    if suffix == "parquet":
        frame.to_parquet(file)
    else:
        frame.to_excel(file, index=False)
    assert graph_tables(file) == {file.name: ["どこから", "どこまで"]}
    monkeypatch.setitem(sys.modules, library, None)
    assert graph_tables(file) == {file.name: []}


def test_no_table_steps(tmp_path: Path) -> None:
    """
    表の前処理は, グラフには使えないと伝えて止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    file = tmp_path / "friends.csv"
    file.write_text("source,target\na,b\nb,c\n", encoding="utf-8")
    with pytest.raises(ValueError, match="表の前処理は使えません"):
        prepare(load_data(file, "graph"), {})
