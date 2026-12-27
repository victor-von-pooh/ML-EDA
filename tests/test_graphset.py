"""
グラフの書き出しと読み直しのテスト

読み直して選んだグラフをつなげた値が, 元の表の値と同じになるかを, 分け方と
選び方を変えて確かめる
"""
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from ml_eda import (
    Data, Dataset, check_place, export_dataset, graph_recipe, load_data,
    load_dataset, load_items, model_inputs, plan_graphs, profile
)


def roads(root: Path, count: int = 40) -> Data:
    """
    大きさの違う道の網を, 行の順を混ぜた表に置いて読む関数

    Parameters
    ----------
    root: Path
        作る場所
    count: int = 40
        網の数

    Returns
    ----------
    data: Data
        グラフのデータ (頂点の値 start_here, 辺の値 km, 網の値 day と area)
    """
    rng = np.random.default_rng(0)
    sizes = rng.integers(3, 20, count)
    owner = np.repeat(np.arange(count), sizes)
    number = np.concatenate([np.arange(size) for size in sizes])
    links = np.repeat(np.arange(count), sizes * 2)
    tables = {
        "nodes": pd.DataFrame({
            "graph_id": owner, "node": number,
            "start_here": (number == 0).astype(int)
        }),
        "edges": pd.DataFrame({
            "graph_id": links, "from": rng.integers(0, sizes[links]),
            "to": rng.integers(0, sizes[links]), "km": rng.random(len(links))
        }),
        "graphs": pd.DataFrame({
            "graph_id": range(count), "area": rng.integers(0, 5, count),
            "day": pd.date_range("2025-01-01", periods=count).astype(str)
        }),
    }
    folder = root / "roads"
    folder.mkdir()
    for name, table in tables.items():
        table.sample(frac=1, random_state=1).to_csv(
            folder / f"{name}.csv", index=False
        )
    data = load_data(folder)

    return data


def rail(root: Path) -> Data:
    """
    名前の付いた駅の 1 枚の網を読む関数

    Parameters
    ----------
    root: Path
        作る場所

    Returns
    ----------
    data: Data
        グラフのデータ. 人の列が頂点と辺の両方にあり, 1 つは値が空
    """
    folder = root / "rail"
    folder.mkdir()
    (folder / "nodes.csv").write_text(
        "name,人,city,memo\n001,3,西,a\nNA,,東,b\n北,5,西,c\n中,8,東,d\n",
        encoding="utf-8"
    )
    (folder / "edges.csv").write_text(
        "source,target,人\n001,北,10\nNA,001,20\n北,NA,30\n",
        encoding="utf-8"
    )
    data = load_data(folder)

    return data


def test_whole_has_no_splits(tmp_path: Path) -> None:
    """
    「分けない」では, 分割を作らずに全体の値を返し, 分割を読む関数を代わりの
    呼び方を伝えて止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = rail(tmp_path)
    recipe = graph_recipe(data)
    assert recipe == {"format_version": 1, "unit": "whole"}
    assert profile(data)["graphs"]["recommended"] == recipe
    info = export_dataset(data, recipe, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    assert dataset.info == info
    assert (info["format_version"], info["unit"]) == (5, "whole")
    assert info["divided"] is False and "splits" not in info
    assert "区別はありません" in info["notes"][0]
    assert not [file for file in (tmp_path / "out").iterdir()
                if file.name.startswith(("train", "valid", "test"))]

    # 値は表の順のまま. 頂点の名前は, 番号から元に戻せる
    values = dataset.whole(numpy=True)
    names = dataset.table("nodes")["node"].tolist()
    assert names == ["001", "NA", "北", "中"]
    assert [(names[a], names[b]) for a, b in zip(
        values["src"], values["dst"]
    )] == [("001", "北"), ("NA", "001"), ("北", "NA")]
    assert values["node"].tolist() == [0, 1, 2, 3]
    assert values["edge_人"].tolist() == [10, 20, 30]
    assert (values["nodes"].tolist(), values["edges"].tolist()) == ([4], [3])

    # 表のデータセットの関数と, 1 枚を 1 件とする関数
    for call in (
        lambda: dataset.tensors("train"), lambda: dataset.arrays("train"),
        lambda: dataset.frames, lambda: dataset.joined("train")
    ):
        with pytest.raises(ValueError, match=r"「分けない」.*whole\(\)"):
            call()
    assert not hasattr(dataset, "tensors")
    with pytest.raises(ValueError, match="学習の式で決める"):
        model_inputs(tmp_path / "out")


def test_values_to_numbers(tmp_path: Path) -> None:
    """
    空の値を 0 と印に, 種類の少ない文字を番号にし, 入れない列を伝え, 選んだ
    列に名前を付けられることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = rail(tmp_path)
    info = export_dataset(data, {"unit": "whole"}, tmp_path / "out")
    values = load_dataset(tmp_path / "out").whole(numpy=True)
    held = {item["name"]: item for item in info["arrays"]}
    assert values["node_人"].tolist() == [3, 0, 5, 8]
    assert values["node_人_known"].tolist() == [1, 0, 1, 1]
    assert held["node_人_known"]["missing"] == 1
    assert [held["city"]["kinds"][code] for code in values["city"]] == [
        "西", "東", "西", "東"
    ]
    assert "memo" not in held
    assert any("「memo」" in note for note in info["notes"])

    # 書く列を選び, 名前を付ける
    recipe = {"unit": "whole", "edges": [],
              "nodes": [{"column": "人", "name": "people"}, "memo"]}
    names = [column.name for column in plan_graphs(data, recipe).columns]
    assert names == ["people", "memo"]

    # 大文字と小文字だけが違う名前も, 別のファイルに置く
    recipe["nodes"] = [{"column": "人", "name": "x"},
                       {"column": "city", "name": "X"}]
    export_dataset(data, recipe, tmp_path / "out", overwrite=True)
    values = load_dataset(tmp_path / "out").whole(numpy=True)
    assert values["x"].tolist() == [3, 0, 5, 8]
    assert values["X"].tolist() == [1, 0, 1, 0]


@pytest.mark.parametrize("split", [
    {"method": "random"},
    {"method": "group", "column": "area"},
    {"method": "time", "column": "day"},
    {"method": "size"},
    {"method": "given", "column": "part"},
    {"method": "none"},
])
def test_joined_matches_tables(tmp_path: Path, split: dict) -> None:
    """
    どの分け方でも, 選んだグラフをつなげた値が元の表と同じになることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    split: dict
        分け方

    Returns
    ----------
    None
    """
    data = roads(tmp_path)
    data.frame["part"] = np.resize(["Test", "train", "dev", "training"], 40)
    info = export_dataset(
        data, {"unit": "graph", "split": {"valid": 0.2, "test": 0.2, **split}},
        tmp_path / "out"
    )
    dataset = load_dataset(tmp_path / "out")
    tables = {name: dataset.table("graphs", name) for name in info["splits"]}
    assert sorted(
        int(name) for table in tables.values() for name in table["graph"]
    ) == list(range(40))

    # 選び方を変えて, 1 枚ずつ元の表と比べる
    places = {name: at for at, name in enumerate(data.frame["graph"])}
    for name, table in tables.items():
        values = dataset.joined(name, numpy=True)
        for index in ([2, 0, 1], slice(None), np.arange(len(table)) == 1, -1):
            chosen = np.arange(len(table))[index].reshape(-1)
            got = {key: held[index] for key, held in values.items()}
            owner = got["graph"][got["src"]]
            assert len(got["area"].reshape(-1)) == len(chosen)
            assert got["nodes"].tolist() == table["nodes"][chosen].tolist()
            assert got["edges"].tolist() == table["edges"][chosen].tolist()
            for place, spot in enumerate(chosen):
                want = data.graphs.take(places[table["graph"][spot]])
                mine, first = owner == place, np.argmax(got["graph"] == place)
                assert (got["graph"] == place).sum() == len(want["nodes"])
                assert np.array_equal(got["src"][mine] - first, want["src"])
                assert np.array_equal(got["dst"][mine] - first, want["dst"])
                assert np.allclose(got["km"][mine], want["edges"]["km"])
        assert len(values["src"]) == len(values["area"]) == len(table)

    # 分け方ごとの約束
    areas = [set(table["area"]) for table in tables.values()]
    if split["method"] == "group":
        assert sum(map(len, areas)) == len(set.union(*areas))
    elif split["method"] == "time":
        assert tables["train"]["day"].max() < tables["valid"]["day"].min()
        assert tables["valid"]["day"].max() < tables["test"]["day"].min()
    elif split["method"] == "size":
        small = max(tables["train"]["nodes"].max(),
                    tables["valid"]["nodes"].max())
        assert small < tables["test"]["nodes"].min()
    elif split["method"] == "given":
        marks = {name: set(table["part"]) for name, table in tables.items()}
        assert marks == {
            "train": {"train", "training"}, "valid": {"dev"}, "test": {"Test"}
        }
        assert dataset.recipe["split"] == split
        assert "part" not in {item["name"] for item in info["arrays"]}
        assert "「part」は、分け方に使ったので" in "".join(info["notes"])
    elif split["method"] == "none":
        assert list(tables) == ["train"]


def test_same_network_stays_together(tmp_path: Path) -> None:
    """
    同じ網の記録が, 学習用とテスト用の両方に入らないことと, 1 つの網だけの
    ときは選び方を伝えて止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 10 個の網を, 6 回ずつ違う速さで記録した表
    rows = [(f"{net}-{time}", f"場所{net}-{spot}", net + time)
            for time in range(6) for net in range(10) for spot in range(4)]
    links = [(f"{net}-{time}", f"場所{net}-{spot}", f"場所{net}-{spot + 1}")
             for time in range(6) for net in range(10) for spot in range(3)]
    folder = tmp_path / "speed"
    folder.mkdir()
    nodes = pd.DataFrame(rows, columns=["graph_id", "node", "speed"])
    edges = pd.DataFrame(links, columns=["graph_id", "source", "target"])
    nodes.to_csv(folder / "nodes.csv", index=False)
    edges.to_csv(folder / "edges.csv", index=False)
    data = load_data(folder)
    info = export_dataset(data, graph_recipe(data), tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    held = [set(dataset.table("graphs", name)["graph"].str.split("-").str[0])
            for name in ("train", "valid", "test")]
    assert sum(map(len, held)) == 10 and all(held)
    assert sum(item["networks"] for item in info["splits"].values()) == 10
    assert "学習していない網への当たり方です" in info["notes"][0]

    # 混ぜてもよいと選んだときは, 結果の読み方を伝える
    recipe = {"unit": "graph", "split": {"same_network": "shared"}}
    assert "ではありません" in plan_graphs(data, recipe).notes[0]

    # 列に書いてある分け方は, 同じ網が 2 つの分割に入っていても直さない
    recipe = {"unit": "graph", "split": {"method": "given", "column": "part"}}
    order = data.frame["graph"].str.split("-", expand=True).astype(int)
    for spot, words in ((1, "ではありません"), (0, "入っています (元の網は 10")):
        data.frame["part"] = np.where(order[spot] < 4, "test", "train")
        plan = plan_graphs(data, recipe)
        assert words in plan.notes[0]
        assert {name: len(rows) for name, rows in plan.splits.items()} == {
            "train": len(order) - (order[spot] < 4).sum(),
            "test": (order[spot] < 4).sum()
        }
    data.frame["part"] = "train"
    assert list(plan_graphs(data, recipe).splits) == ["train"]
    assert "テストの結果" not in "".join(plan_graphs(data, recipe).notes)

    # 1 つの網だけの記録. 辺の表は 1 枚分だけを書く
    nodes[nodes["graph_id"].str.startswith("3-")].to_csv(
        folder / "nodes.csv", index=False
    )
    edges[edges["graph_id"] == "3-0"].drop(columns="graph_id").to_csv(
        folder / "edges.csv", index=False
    )
    data = load_data(folder)
    with pytest.raises(ValueError, match="same_network を shared"):
        plan_graphs(data, {"unit": "graph"})
    info = export_dataset(
        data, graph_recipe(data), tmp_path / "out", overwrite=True
    )
    assert info["arrays"][0]["shared"] is True
    assert np.load(tmp_path / "out" / "src.npy").tolist() == [0, 1, 2]
    values = load_dataset(tmp_path / "out").joined("train", numpy=True)
    assert values["src"][[1, 0]].tolist() == [0, 1, 2, 4, 5, 6]
    assert len(values["speed"][[1, 0]]) == 8


def test_given_split_in_nodes(tmp_path: Path) -> None:
    """
    頂点の表の列に書いてある分け方も使え, その列は, 選んだときだけ学習に使う
    値に入ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = tmp_path / "roads"
    folder.mkdir()
    marks = ["train", "test", "train", "valid"]
    (folder / "nodes.csv").write_text("graph_id,node,x,split\n" + "".join(
        f"{at},{node},{at},{mark}\n" for at, mark in enumerate(marks)
        for node in range(at + 2)
    ))
    (folder / "edges.csv").write_text("graph_id,source,target\n" + "".join(
        f"{at},{node},{node + 1}\n" for at in range(4)
        for node in range(at + 1)
    ))
    data = load_data(folder)
    recipe = {"unit": "graph", "split": {"method": "given", "column": "split"}}
    plan = plan_graphs(data, recipe)
    assert {name: rows.tolist() for name, rows in plan.splits.items()} == {
        "train": [0, 2], "valid": [3], "test": [1]
    }
    assert [column.name for column in plan.columns] == ["x"]
    assert sum("分け方に使った" in note for note in plan.notes) == 1

    plan = plan_graphs(data, {**recipe, "graphs": ["split"]})
    assert [column.name for column in plan.columns] == ["x", "split"]
    plan = plan_graphs(data, {**recipe, "nodes": ["x"], "graphs": []})
    assert "分け方に使った" not in "".join(plan.notes)


@pytest.mark.parametrize("count", [2, 3, 6])
@pytest.mark.parametrize("networks", [1, 2])
def test_few_graphs(tmp_path: Path, count: int, networks: int) -> None:
    """
    グラフか元の網が少なくても, 下書きのレシピのまま書き出せることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    count: int
        グラフの数
    networks: int
        元の網の数

    Returns
    ----------
    None
    """
    file = tmp_path / "links.csv"
    file.write_text("graph_id,source,target\n" + "".join(
        f"{graph},a{graph % networks},b\n" for graph in range(count)
    ))
    data = load_data(file)
    sizes = {name: len(spots) for name, spots in plan_graphs(
        data, graph_recipe(data)
    ).splits.items()}
    assert sum(sizes.values()) == count
    assert ("test" in sizes) == (networks == 1 and count > 2)


def test_shared_nodes(tmp_path: Path) -> None:
    """
    全てのグラフが同じ頂点の表を使うとき, 頂点の値を 1 枚分だけ書いて, 選んだ
    グラフの数だけ並べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = tmp_path / "days"
    folder.mkdir()
    (folder / "nodes.csv").write_text("node,x\na,1\nb,2\nc,3\n")
    links = ["a,b", "b,c", "c,a", "a,c"]
    (folder / "edges.csv").write_text("graph_id,source,target\n" + "".join(
        f"{day},{link}\n" for day in range(4) for link in links[:day + 1]
    ))
    recipe = {"unit": "graph", "split": {"valid": 0, "test": 0.25}}
    export_dataset(load_data(folder), recipe, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    values = dataset.joined("train", numpy=True)
    assert len(np.load(tmp_path / "out" / "x.npy")) == 3
    assert values["x"][[0, 2]].tolist() == [1, 2, 3, 1, 2, 3]
    assert values["graph"][[0, 2]].tolist() == [0, 0, 0, 1, 1, 1]
    table = dataset.table("nodes", "train")
    assert table["node"].tolist() == ["a", "b", "c"] * 3
    assert table["graph"].nunique() == 3


@pytest.mark.parametrize(("many", "recipe", "message"), [
    (True, {}, "1 件が何かを、レシピの unit に"),
    (True, {"unit": "whole"}, "40 枚あるので"),
    (False, {"unit": "graph"}, "グラフが 1 枚だけ"),
    (False, {"unit": "whole", "split": {"method": "random"}},
     "学習用とテスト用に分けられません"),
    (False, {"unit": "whole", "steps": [{"op": "standardize"}]},
     "steps を書けません"),
    (False, {"unit": "whole", "node": []}, "知らない鍵があります: node"),
    (False, {"unit": "whole", "nodes": ["x"]}, "選んだ列がありません: x"),
    (False, {"unit": "whole", "nodes": [{"column": "人", "name": "src"}]},
     "「src」は、書き出す値の名前に使えません"),
    (False, {"unit": "whole", "nodes": [{"column": "人", "name": "a"}],
             "edges": [{"column": "人", "name": "a"}]}, "名前が重なって"),
    (False, {"unit": "whole", "nodes": [
        {"column": "人", "name": "a"}, {"column": "city", "name": "a_known"}
    ]}, "a_known が、別の列の名前と重なって"),
    (True, {"unit": "graph", "split": {"method": "stratified"}},
     "対応していない分割の方法です"),
    (True, {"unit": "graph", "split": {"method": "time"}}, "split.column"),
    (True, {"unit": "graph", "split": {"method": "group", "column": "z"}},
     "列「z」がありません"),
    (True, {"unit": "graph", "split": {"valid": 0.6, "test": 0.5}},
     "合計を 1 未満"),
    (True, {"unit": "graph", "split": {"method": "size", "test": 0}},
     "0 より大きく"),
    (True, {"unit": "graph", "split": {"method": "group", "column": "same"}},
     "入れるグラフがありません"),
    (True, {"unit": "graph", "split": {"method": "time", "column": "word"}},
     "日時として読めない値"),
    (True, {"unit": "graph", "split": {"method": "given"}}, "が必要です"),
    (True, {"unit": "graph", "split": {"method": "given", "column": "z"}},
     "列「z」がありません"),
    (True, {"unit": "graph", "split": {"method": "given", "column": "odd"}},
     r"無いグラフが 2 枚、分割の名前でない値のグラフが 3 枚 \(例: other\) あり"),
    (True, {"unit": "graph", "split": {"method": "given", "column": "late"}},
     r"学習用 \(train\) のグラフがありません"),
])
def test_refused_recipes(
    tmp_path: Path, many: bool, recipe: dict[str, Any], message: str
) -> None:
    """
    使えないレシピで, 理由と直し方を伝えて, 何も書かずに止まることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    many: bool
        大きさの違う多数の網を使うか (偽なら 1 枚の網)
    recipe: dict[str, Any]
        レシピ
    message: str
        エラーの文に入る言葉

    Returns
    ----------
    None
    """
    data = roads(tmp_path) if many else rail(tmp_path)
    rows = len(data.frame)
    odd = [None, " ", "other", "other", "other", *["train"] * 40][:rows]
    data.frame = data.frame.assign(same=1, word="朝", odd=odd, late="test")
    with pytest.raises(ValueError, match=message):
        export_dataset(data, recipe, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_words_of_training(tmp_path: Path) -> None:
    """
    文字の番号の一覧を学習用のグラフだけから作り, 値の無い行と, 検証用と
    テスト用にしか無い文字の行を, 一覧にある文字と混ぜないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 頂点の多い 2 枚がテスト用になる, 6 枚の部品の網
    sizes = [3, 3, 3, 3, 5, 5]
    words = {0: "軸", 1: "歯車", 2: ""}
    folder = tmp_path / "parts"
    folder.mkdir()
    pd.DataFrame([
        (graph, spot, "ばね" if spot > 2 else words[spot])
        for graph, size in enumerate(sizes) for spot in range(size)
    ], columns=["graph_id", "node", "shape"]).to_csv(
        folder / "nodes.csv", index=False
    )
    pd.DataFrame([
        (graph, spot, spot + 1)
        for graph, size in enumerate(sizes) for spot in range(size - 1)
    ], columns=["graph_id", "source", "target"]).to_csv(
        folder / "edges.csv", index=False
    )
    data = load_data(folder)
    recipe = {"unit": "graph", "split": {
        "method": "size", "valid": 0, "test": 0.3, "same_network": "shared"
    }}
    info = export_dataset(data, recipe, tmp_path / "out")
    held = {item["name"]: item for item in info["arrays"]}
    assert held["shape"]["kinds"] == ["歯車", "軸"]
    dataset = load_dataset(tmp_path / "out")
    values = dataset.joined("train", numpy=True)
    assert values["shape"][0].tolist() == [1, 0, 2]
    assert values["shape_known"][0].tolist() == [1, 1, 0]
    values = dataset.joined("test", numpy=True)
    assert values["shape"][0].tolist() == [1, 0, 2, 2, 2]
    assert values["shape_known"][0].tolist() == [1, 1, 0, 1, 1]
    notes = "".join(info["notes"])
    assert "値の無い行が 6 行あります。番号を 2 にし" in notes
    assert "学習用のグラフに無い文字が 4 行あります" in notes

    # 全て学習用なら, 全ての文字を一覧にする
    recipe["split"] = {"method": "none"}
    column = plan_graphs(data, recipe).columns[0]
    assert column.kinds == ["ばね", "歯車", "軸"]
    assert column.values[:3].tolist() == [2, 1, 3]


def test_new_links(tmp_path: Path) -> None:
    """
    後のバージョンで増えるものごとの値と, それを指す番号を, 区切りがあれば
    正しくずらし, 無ければ読まずに止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    out = tmp_path / "out"
    export_dataset(roads(tmp_path), {
        "unit": "graph", "split": {"method": "none"}
    }, out)
    file = out / "dataset.yaml"
    info = yaml.safe_load(file.read_text(encoding="utf-8"))

    # 道順ごとの, 通る辺の番号 (1 枚に 2 行ずつ) と, 1 枚に 1 つの着く頂点
    np.save(out / "path_starts.npy", np.arange(41) * 2)
    np.save(out / "via.npy", np.tile([1, 0], 40))
    np.save(out / "goal.npy", np.full(40, 2))
    via = {"name": "via", "per": "path", "points_to": "edge", "shared": False,
           "files": {"train": "via.npy"}}
    goal = {"name": "goal", "per": "graph", "points_to": "node",
            "shared": False, "files": {"train": "goal.npy"}}
    info["spans"]["path"] = {"starts": {"train": "path_starts.npy"}}
    known = {**info, "arrays": [*info["arrays"], via, goal]}
    file.write_text(yaml.safe_dump(known, allow_unicode=True),
                    encoding="utf-8")
    values = load_dataset(out).joined("train", numpy=True)
    edges, nodes = values["edges"][[3]][0], values["nodes"][[3]][0]
    assert values["via"][[3, 5]].tolist() == [1, 0, edges + 1, edges]
    assert values["goal"][[3, 5]].tolist() == [2, nodes + 2]

    # 区切りの無いものごとの値と, それを指す番号
    for change in ({"per": "face"}, {"points_to": "face"},
                   {"points_to": "graph"}):
        wrong = {**info, "arrays": [*info["arrays"], {**via, **change}]}
        file.write_text(yaml.safe_dump(wrong, allow_unicode=True),
                        encoding="utf-8")
        with pytest.raises(ValueError, match="ML-EDA を新しくしてください"):
            load_dataset(out)


@pytest.mark.parametrize("sizes", [[4] + [10] * 6, [4, 10]])
def test_same_size_graphs(tmp_path: Path, sizes: list[int]) -> None:
    """
    同じ大きさのグラフが多く, 大きいグラフをテスト用にすると学習用が残らない
    ときに, その原因と選び直し方を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    sizes: list[int]
        グラフごとの頂点の数

    Returns
    ----------
    None
    """
    file = tmp_path / "links.csv"
    pd.DataFrame([
        (graph, f"{graph}-{spot}", f"{graph}-{spot + 1}")
        for graph, size in enumerate(sizes) for spot in range(size - 1)
    ], columns=["graph_id", "source", "target"]).to_csv(file, index=False)
    data = load_data(file)
    recipe = {"unit": "graph", "split": {
        "method": "size", "valid": 0.15, "test": 0.15
    }}
    with pytest.raises(ValueError, match="頂点の数が同じグラフは、まとめて"):
        plan_graphs(data, recipe)

    # 文のとおりに検証用を 0 にすれば, 分けられる
    recipe["split"]["valid"] = 0
    splits = plan_graphs(data, recipe).splits
    assert splits["train"].tolist() == [0]
    assert len(splits["test"]) == len(sizes) - 1


def test_joined_to_other_process(tmp_path: Path) -> None:
    """
    入れ物を pickle にして, 別のプロセスに渡せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    export_dataset(roads(tmp_path), {"unit": "graph"}, tmp_path / "out")
    values = load_dataset(tmp_path / "out").joined("train", numpy=True)
    copied = pickle.loads(pickle.dumps(values))
    for name, held in values.items():
        assert np.array_equal(copied[name][[2, 0]], held[[2, 0]])


def test_written_folder(tmp_path: Path) -> None:
    """
    書き出したフォルダをほかの読み方で開いたときに, 正しい開き方を伝えることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    out = tmp_path / "out"
    export_dataset(roads(tmp_path), {"unit": "graph"}, out)
    with pytest.raises(ValueError, match="load_dataset で読んでください"):
        load_items(out)
    result = check_place(out)
    assert result["readable"] is False and result["loader"] is None
    assert "元の頂点と辺の表を選んでください" in result["reason"]


def test_other_datasets_keep_version(tmp_path: Path) -> None:
    """
    表のデータセットのバージョンと読み方が変わらないことと, 知らない書き方の
    データセットを読まずに止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({"x": range(20), "y": range(20)})
    recipe = {"task": "regression", "target": "y"}
    info = export_dataset(
        Data(kind="table", frame=frame), recipe, tmp_path / "table"
    )
    assert info["format_version"] == 1
    assert "unit" not in info and "divided" not in info
    assert isinstance(load_dataset(tmp_path / "table"), Dataset)

    # 後のバージョンで増える 1 件の種類と, 新しいバージョン
    export_dataset(rail(tmp_path), {"unit": "whole"}, tmp_path / "out")
    file = tmp_path / "out" / "dataset.yaml"
    info = yaml.safe_load(file.read_text(encoding="utf-8"))
    for change, message in (
        ({"unit": "edge"}, "ML-EDA を新しくしてください"),
        ({"format_version": 6}, "バージョン 5 まで"),
    ):
        file.write_text(
            yaml.safe_dump({**info, **change}, allow_unicode=True),
            encoding="utf-8"
        )
        with pytest.raises(ValueError, match=message):
            load_dataset(tmp_path / "out")


def test_tensors_for_training(tmp_path: Path) -> None:
    """
    PyTorch のテンソルで, 番号の並びを渡して選べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    torch = pytest.importorskip("torch")
    export_dataset(
        roads(tmp_path), {"unit": "graph"}, tmp_path / "out"
    )
    dataset = load_dataset(tmp_path / "out")
    index = torch.tensor([3, 1])
    tensors = dataset.joined("train")
    arrays = dataset.joined("train", numpy=True)
    for name, held in tensors.items():
        assert torch.is_tensor(held[index])
        assert held[index].tolist() == arrays[name][index.numpy()].tolist()
    assert tensors["src"][index].dtype == torch.int64
    assert tensors["km"][index].dtype == torch.float32
