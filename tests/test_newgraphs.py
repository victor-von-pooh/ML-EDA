"""
学習に使ったグラフのデータセットと同じ名前と番号で, 新しいグラフを読むことのテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    NewGraphs, export_dataset, graph_recipe, load_data, load_dataset,
    read_new_graphs
)

# PyTorch の無い環境でも確かめるため, 値は numpy の配列で読む
ARRAY = {"numpy": True}

# 建物ごとの部材の網. 頂点の名前は文字で, 材質は文字の種類
PARTS = """建物,部材,材質,重さ
A,柱1,鉄,3
A,柱2,木,1
A,梁1,鉄,2
B,柱1,木,1
B,壁1,木,4
C,柱1,鉄,2
C,柱2,鉄,2
C,梁1,木,5
C,床1,木,7
"""
LINKS = """建物,元,先,長さ
A,柱1,梁1,1.5
A,柱2,梁1,2
B,柱1,壁1,3
C,柱1,梁1,1
C,柱2,梁1,1
C,床1,梁1,4
"""

# 学習していない 2 棟. 行の順は混ざっている
NEW_PARTS = """建物,部材,材質,重さ
X,梁9,木,6
Y,柱1,鉄,8
X,柱7,鉄,5
X,柱8,木,9
"""
NEW_LINKS = """建物,元,先,長さ
X,柱8,梁9,0.5
X,柱7,梁9,2.5
"""


def write(
    root: Path, parts: Optional[str], links: Optional[str],
    houses: Optional[str] = None
) -> Path:
    """
    頂点の表, 辺の表, グラフの表をフォルダに書く関数

    Parameters
    ----------
    root: Path
        作るフォルダ
    parts: Optional[str]
        頂点の表 (None なら書かない)
    links: Optional[str]
        辺の表 (None なら書かない)
    houses: Optional[str] = None
        グラフの表

    Returns
    ----------
    folder: Path
        作ったフォルダ
    """
    root.mkdir()
    for name, text in (("parts", parts), ("links", links),
                       ("houses", houses)):
        if text is not None:
            (root / f"{name}.csv").write_text(text, encoding="utf-8")

    return root


def learned(root: Path, *tables: Optional[str], **options: Any) -> Any:
    """
    表を読んで書き出した, 学習用のデータセットを返す関数

    Parameters
    ----------
    root: Path
        作る場所
    *tables: Optional[str]
        頂点の表, 辺の表, グラフの表
    **options: Any
        読み込みの設定

    Returns
    ----------
    dataset: Any
        グラフのデータセット (全てのグラフが学習用)
    """
    folder = write(root / "learned", *tables)
    files = [*folder.iterdir()]
    data = load_data(files[0] if len(files) == 1 else folder, **options)
    recipe = {**graph_recipe(data), "split": {"method": "none"}}
    export_dataset(data, recipe, root / "dataset")
    dataset = load_dataset(root / "dataset")

    return dataset


@pytest.fixture()
def houses(tmp_path: Path) -> Any:
    """
    部材の網を書き出したデータセットを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    dataset: Any
        グラフのデータセット
    """
    dataset = learned(tmp_path, PARTS, LINKS, graph_column="建物",
                      node_column="部材", from_column="元", to_column="先")

    return dataset


def values_of(given: NewGraphs, index: Any = slice(None)) -> dict:
    """
    選んだグラフをつなげた値を, 名前ごとの並びにする関数

    Parameters
    ----------
    given: NewGraphs
        読んだグラフ
    index: Any = slice(None)
        グラフの選び方

    Returns
    ----------
    values: dict
        名前から, 値の並び
    """
    values = {name: value[index].tolist()
              for name, value in given.values.items()}

    return values


def test_learned_graphs_are_read_the_same(
    houses: Any, tmp_path: Path
) -> None:
    """
    学習に使った表をそのまま渡すと, どの選び方でも学習のときと同じ値になる
    """
    given = read_new_graphs(tmp_path / "learned", houses.info, **ARRAY)
    trained = houses.joined("train", numpy=True)
    assert given.names == ["A", "B", "C"] and given.reasons == [""] * 3
    assert {*given.values} == {*trained}
    for index in (slice(None), [2, 0], [1]):
        assert values_of(given, index) == {
            name: value[index].tolist() for name, value in trained.items()
        }
    assert {name: value[:].dtype for name, value in given.values.items()} == {
        name: value[:].dtype for name, value in trained.items()
    }


def test_values_return_to_given_rows(houses: Any, tmp_path: Path) -> None:
    """
    行の順の混ざった表でも, 計算した値を渡した行に戻せる. 種類の番号は学習のとき
    と同じで, 辺の無いグラフと頂点が 1 つのグラフも読める
    """
    folder = write(tmp_path / "new", NEW_PARTS, NEW_LINKS)
    given = read_new_graphs(folder, houses.info, **ARRAY)
    assert given.names == ["X", "Y"] and given.reasons == ["", ""]
    values = {name: value[:] for name, value in given.values.items()}
    assert (values["nodes"].tolist(), values["edges"].tolist()) == (
        [3, 1], [2, 0]
    )

    # つなげた値の行が, 渡した表のどの行か
    table = given.tables["nodes"]
    assert table["部材"].tolist() == ["梁9", "柱1", "柱7", "柱8"]
    placed = table.iloc[given.rows["nodes"]].reset_index(drop=True)
    assert placed["重さ"].tolist() == values["重さ"].tolist()
    kinds = next(item["kinds"] for item in houses.info["arrays"]
                 if item["name"] == "材質")
    assert [kinds[code] for code in values["材質"]] == (
        placed["材質"].tolist()
    )
    links = given.tables["edges"].iloc[given.rows["edges"]]
    assert placed["部材"].iloc[values["src"]].tolist() == links["元"].tolist()
    assert placed["部材"].iloc[values["dst"]].tolist() == links["先"].tolist()
    assert given.tables["graphs"]["建物"].tolist() == ["X", "Y"]
    assert given.owners["nodes"].tolist() == [0, 1, 0, 0]


@pytest.mark.parametrize("parts, links, told", [
    # 学習に無い種類の名前, 数でない値, 空の値
    ("X,柱1,銅,1\n", "", "頂点の列「材質」に、学習したデータに無い名前「銅」が"
                         "あります。"),
    ("X,柱1,鉄,重い\n", "", "頂点の列「重さ」に、数でない値「重い」があります。"),
    ("X,柱1,鉄,\n", "", "頂点の列「重さ」に、空の値があります。"),
    ("X,柱1,,1\n", "", "頂点の列「材質」に、空の値があります。"),
    # つながりを決められない
    ("X,柱1,鉄,1\n", "X,柱1,柱5,1\n",
     "辺が、頂点の表に無い頂点「柱5」を指しています。"),
    ("X,柱1,鉄,1\nX,柱1,木,2\n", "", "同じ頂点「柱1」が 2 行以上あります。"),
    ("X,柱1,鉄,1\nX,,鉄,1\n", "", "頂点の名前が空の行があります。"),
    ("X,柱1,鉄,1\n", "X,柱1,,1\n", "頂点の名前が空の行があります。"),
    ("", "X,柱1,柱2,1\n", "頂点の行がありません。")
])
def test_only_the_wrong_graph_is_left_out(
    houses: Any, tmp_path: Path, parts: str, links: str, told: str
) -> None:
    """
    計算できないグラフには理由を付け, ほかのグラフは読む. 渡した行は全て残る
    """
    folder = write(
        tmp_path / "new", "建物,部材,材質,重さ\nW,柱1,鉄,2\n" + parts
        + "Z,柱1,木,4\n", "建物,元,先,長さ\n" + links + "Z,柱1,柱1,1\n"
    )
    given = read_new_graphs(folder, houses.info, **ARRAY)
    reasons = dict(zip(given.names, given.reasons))
    assert reasons == {"W": "", "Z": "", "X": told}
    assert values_of(given)["重さ"] == [2, 4]
    table = given.tables["nodes"].iloc[given.rows["nodes"]]
    assert table["建物"].tolist() == ["W", "Z"]
    assert len(given.tables["nodes"]) == 2 + parts.count("\n")


def test_unused_columns_are_not_needed(houses: Any, tmp_path: Path) -> None:
    """
    使わない列は, 渡した表に無くても, 学習に無い名前があっても読める. 使う列が無
    ければ, 足す列を伝えて止まる
    """
    parts = "建物,部材,重さ\nX,柱1,5\nX,柱2,6\n"
    links = "建物,元,先,長さ\nX,柱1,柱2,とても長い\n"
    folder = write(tmp_path / "new", parts, links)
    given = read_new_graphs(folder, houses.info, ["重さ", "src", "graph"],
                            **ARRAY)
    assert given.reasons == [""] and "材質" not in given.values
    assert values_of(given)["重さ"] == [5, 6]
    with pytest.raises(ValueError, match="頂点ごとの値の列「材質」がありません"):
        read_new_graphs(folder, houses.info)


def test_one_graph_needs_no_number(houses: Any, tmp_path: Path) -> None:
    """
    1 枚だけなら, グラフの番号の列は要らない. 辺の表は, 列の名前だけでもよい
    """
    folder = write(tmp_path / "new", "部材,材質,重さ\n柱1,鉄,5\n柱2,木,6\n",
                   "元,先,長さ\n")
    given = read_new_graphs(folder, houses.info, **ARRAY)
    assert given.names == ["new"] and given.reasons == [""]
    values = values_of(given)
    assert (values["重さ"], values["src"], values["edges"]) == ([5, 6], [], [0])

    # 2 枚以上あるのに, 片方の表に番号の列が無ければ, どのグラフの行か分からない
    folder = write(tmp_path / "half", NEW_PARTS, "元,先,長さ\n柱7,梁9,1\n")
    with pytest.raises(ValueError, match="辺の表.*「建物」がありません"):
        read_new_graphs(folder, houses.info)


def test_other_column_names_can_be_chosen(
    houses: Any, tmp_path: Path
) -> None:
    """
    学習のときと列の名前が違えば, 読み込みの設定で選べる. 選ばなければ, 要る列の
    名前を伝える
    """
    parts = NEW_PARTS.replace("建物,部材", "棟,名前")
    links = NEW_LINKS.replace("建物,元,先", "棟,始,終")
    folder = write(tmp_path / "new", parts, links)
    with pytest.raises(ValueError, match="「元」と「先」の列のある表"):
        read_new_graphs(folder, houses.info)
    chosen = {"graph_column": "棟", "node_column": "名前",
              "from_column": "始", "to_column": "終"}
    given = read_new_graphs(folder, houses.info, **chosen, **ARRAY)
    assert given.names == ["X", "Y"] and given.reasons == ["", ""]
    with pytest.raises(ValueError, match="設定 sheet は使えません"):
        read_new_graphs(folder, houses.info, sheet="表")


@pytest.mark.parametrize("parts, links, extra, told", [
    (None, NEW_LINKS, None, "頂点の表がありません。.*「部材」"),
    (NEW_PARTS, None, None, "辺の表がありません。.*「元」と「先」"),
    (NEW_PARTS, NEW_LINKS, "人,数\na,1\n", "houses.csv は、頂点の表にも辺の表に"
                                           "も見えません"),
    (NEW_PARTS + ",柱1,鉄,1\n", NEW_LINKS, None, "1 行は、列「建物」が空です"),
    ("建物,部材,材質,重さ\n", "建物,元,先,長さ\n", None,
     "parts.csv.*に、値の行がありません")
])
def test_unreadable_tables_stop(
    houses: Any, tmp_path: Path, parts: Optional[str], links: Optional[str],
    extra: Optional[str], told: str
) -> None:
    """
    要る表か行が無いか, 関係の無い表があるか, どのグラフの行か分からなければ, 直
    し方を伝えて止まる
    """
    folder = write(tmp_path / "new", parts, links, extra)
    with pytest.raises(ValueError, match=told):
        read_new_graphs(folder, houses.info)


def test_edges_alone_make_nodes(tmp_path: Path) -> None:
    """
    辺の表だけで学習したデータセットでは, 新しいグラフも辺の表だけで読み, 辺に出
    てくる頂点の表を結果に使う
    """
    links = "graph_id,source,target,km\n0,1,2,3\n0,2,3,4\n1,5,1,6\n"
    dataset = learned(tmp_path, None, links)
    new = write(tmp_path / "new", None,
                "graph_id,source,target,km\n8,7,5,1\n9,1,1,3\n8,10,7,2\n")
    given = read_new_graphs(new / "links.csv", dataset.info, **ARRAY)
    assert given.tables["nodes"].to_dict("list") == {
        "graph_id": ["8", "8", "8", "9"], "node": ["5", "7", "10", "1"]
    }
    values = values_of(given)
    assert (values["src"], values["dst"]) == ([1, 2, 3], [0, 1, 3])
    assert values["km"] == [1, 2, 3]


def test_shared_nodes_are_repeated(tmp_path: Path) -> None:
    """
    1 枚分の頂点の表を全てのグラフで使って学習したデータセットでは, 新しい表も同
    じように使い, 結果の表はグラフの枚数だけ並べる
    """
    parts = "駅,広さ\na,1\nb,2\nc,3\n"
    links = "graph_id,source,target,人\n0,a,b,5\n0,b,c,6\n1,a,b,7\n1,b,c,8\n"
    dataset = learned(tmp_path, parts, links, node_column="駅")
    given = read_new_graphs(write(
        tmp_path / "new", "駅,広さ\na,4\nb,5\n",
        "graph_id,source,target,人\n火,a,b,1\n水,b,a,2\n"
    ), dataset.info, **ARRAY)
    assert given.tables["nodes"].to_dict("list") == {
        "graph": ["火", "火", "水", "水"], "駅": ["a", "b"] * 2,
        "広さ": [4, 5] * 2
    }
    assert values_of(given)["広さ"] == [4, 5, 4, 5]
    assert values_of(given, [1])["src"] == [1]


def test_values_of_whole_graphs(tmp_path: Path) -> None:
    """
    グラフごとの値は, グラフの表か, 1 枚の中で値の変わらない列から読む. 1 枚の中
    で値が変わるグラフと, グラフの表に無いグラフは, 理由を付けて除く
    """
    house = "建物,階\nA,2\nB,1\nC,3\n"
    options = {"graph_column": "建物", "node_column": "部材",
               "from_column": "元", "to_column": "先"}
    dataset = learned(tmp_path, PARTS, LINKS, house, **options)
    folder = write(tmp_path / "new", NEW_PARTS, NEW_LINKS, "建物,階\nY,4\n")
    given = read_new_graphs(folder, dataset.info, **ARRAY)
    assert given.reasons == ["グラフの列「階」に、空の値があります。", ""]
    assert values_of(given)["階"] == [4]
    assert given.tables["graphs"]["建物"].tolist() == ["X", "Y"]

    # グラフの表の代わりに, 頂点の表の列でもよい
    parts = "建物,部材,材質,重さ,階\n" + "".join(
        f"{line},{floor}\n" for line, floor in zip(
            NEW_PARTS.splitlines()[1:], (2, 5, 2, 2)
        )
    )
    folder = write(tmp_path / "beside", parts, NEW_LINKS)
    given = read_new_graphs(folder, dataset.info, **ARRAY)
    assert values_of(given)["階"] == [2, 5]
    folder = write(tmp_path / "mixed", parts.replace("柱8,木,9,2",
                                                     "柱8,木,9,3"), NEW_LINKS)
    given = read_new_graphs(folder, dataset.info, **ARRAY)
    assert given.reasons == [
        "列「階」の値が、1 枚のグラフの中で 2 つ以上あります。", ""
    ]
    with pytest.raises(ValueError, match="グラフごとの値の列「階」がありません"):
        read_new_graphs(write(tmp_path / "none", NEW_PARTS, NEW_LINKS),
                        dataset.info)
    with pytest.raises(ValueError, match="同じグラフが 2 行以上あります"):
        read_new_graphs(write(tmp_path / "twice", NEW_PARTS, NEW_LINKS,
                              "建物,階\nX,1\nX,2\nY,1\n"), dataset.info)


def test_marked_blanks_are_read(tmp_path: Path) -> None:
    """
    学習したデータにも空の値があった列は, 値があるかの印と一緒に, 空のまま読む
    """
    dataset = learned(tmp_path, PARTS.replace("柱2,木,1", "柱2,木,"), LINKS,
                      graph_column="建物", node_column="部材",
                      from_column="元", to_column="先")
    parts = NEW_PARTS.replace("柱7,鉄,5", "柱7,鉄,")
    given = read_new_graphs(write(tmp_path / "new", parts, NEW_LINKS),
                            dataset.info, **ARRAY)
    assert given.reasons == ["", ""]
    values = values_of(given)
    assert (values["重さ"], values["重さ_known"]) == ([6, 0, 9, 8],
                                                      [1, 0, 1, 1])


def test_names_stay_as_written(tmp_path: Path) -> None:
    """
    数に見える名前も, 渡した表に書いてあるとおりに結果の表に残す. 整数の番号は,
    0 から始まらなくても, 行が抜けていてもよい
    """
    parts = "graph_id,node,v\n01,007,1\n01,010,2\n02,007,3\n02,8,4\n"
    links = "graph_id,source,target\n01,007,010\n02,8,007\n"
    dataset = learned(tmp_path, parts, links)
    given = read_new_graphs(tmp_path / "learned", dataset.info, **ARRAY)
    assert given.tables["nodes"]["node"].tolist() == ["007", "010", "007", "8"]
    assert given.tables["edges"]["graph_id"].tolist() == ["01", "02"]
    frames = {
        "点": pd.DataFrame({"graph_id": [3, 3, 9], "node": [5, 90, 7],
                            "v": [0.5, 1.5, 2.5]}),
        "線": pd.DataFrame({"graph_id": [3], "source": [90], "target": [5]})
    }
    given = read_new_graphs(frames, dataset.info, **ARRAY)
    assert given.names == ["3", "9"]
    assert given.tables["nodes"]["node"].tolist() == [5, 90, 7]
    assert (values_of(given)["src"], values_of(given)["v"]) == (
        [1], [0.5, 1.5, 2.5]
    )
    assert np.array_equal(given.rows["nodes"], [0, 1, 2])


def test_tensors_are_the_same(houses: Any, tmp_path: Path) -> None:
    """
    何も選ばなければ PyTorch のテンソルで返し, 値と型は numpy の配列と同じ
    """
    torch = pytest.importorskip("torch")
    folder = write(tmp_path / "new", NEW_PARTS, NEW_LINKS)
    arrays = read_new_graphs(folder, houses.info, **ARRAY).values
    tensors = read_new_graphs(folder, houses.info).values
    for name, value in tensors.items():
        for index, picked in ((slice(None), slice(None)),
                              (torch.tensor([1, 0]), [1, 0])):
            chosen = value[index]
            assert torch.is_tensor(chosen)
            same = arrays[name][picked]
            assert np.array_equal(chosen.numpy(), same)
            assert chosen.numpy().dtype == same.dtype
