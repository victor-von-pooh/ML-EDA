"""
グラフの, 学習用の書き出しと読み直し (データセットのバージョン 5)

大きさの違うグラフを, 詰め物を入れずに持つ. 頂点ごとの値と辺ごとの値を
つなげた配列と, グラフごとの区切りの位置を書き, 渡すときに選んだグラフの分を
つなげる. 「分けない」では, 1 枚のグラフを毎回全て渡す
"""
import copy
import datetime as dt
import keyword
import re
import unicodedata
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterable, NamedTuple, Optional, Union

import numpy as np
import pandas as pd
import yaml

from ml_eda.data import Data
from ml_eda.graphprofile import link_facts, link_findings
from ml_eda.graphs import GRAPH_COLUMN, NETWORK_COLUMN, Graphs
from ml_eda.names import SAME_NETWORK_NAMES, UNIT_NAMES
from ml_eda.pipeline import (
    GRAPHS_FORMAT_VERSION, Dataset, assign_splits, drop_writing, fill_groups,
    finish_writing, read_splits, shared_source, split_counts, start_writing,
    write_frame
)
from ml_eda.recipe import to_plain

# 1 件が何か (分けない, グラフ) と, グラフの分け方
UNITS = tuple(UNIT_NAMES)
GRAPH_SPLIT_METHODS = ("random", "group", "time", "size", "given", "none")

# 値の種類ごとの, 1 件の中の数え方の名前 (レシピの鍵と, 説明に書く名前)
PARTS = {"nodes": "node", "edges": "edge", "graphs": "graph"}
PART_LABELS = {"nodes": "頂点", "edges": "辺", "graphs": "グラフ"}

# つながりを表す配列の名前 (頂点の番号, 辺の両端, 頂点ごとのグラフの番号,
# グラフごとの頂点と辺の数)
NODE, GRAPH, SOURCE, TARGET = "node", "graph", "src", "dst"
NODE_COUNT, EDGE_COUNT = "nodes", "edges"
LINK_NAMES = (NODE, GRAPH, SOURCE, TARGET, NODE_COUNT, EDGE_COUNT)

# 1 枚を 1 行にした表のうち, 数えて作った列 (値としては書かない)
COUNTED = (GRAPH_COLUMN, NODE_COUNT, EDGE_COUNT, NETWORK_COLUMN)

# 書く列を選んでいないときに, 番号に直す文字の列の種類の上限
MAX_KINDS = 50

# レシピの鍵. 前処理の手順は, まだ使えない
RECIPE_KEYS = ("format_version", "unit", "nodes", "edges", "graphs", "split")
EMPTY_KEYS = ("task", "target", "steps", "item_steps")
SPLIT_KEYS = ("method", "valid", "test", "seed", "column", "same_network")


class Column(NamedTuple):
    # 配列の名前 (式で使う) と, 値の種類 (PARTS の鍵), 元の列の名前
    name: str
    part: str
    column: str
    # 値 (全てのグラフをつなげた並び)
    values: np.ndarray
    # 番号に直した文字の値 (数の列は None)
    kinds: Optional[list[str]]
    # 値のある行 (欠けた値が無ければ None)
    known: Optional[np.ndarray]


class Plan(NamedTuple):
    # 既定の値を入れたレシピ
    recipe: dict
    # 書く値の列
    columns: list[Column]
    # 分割の名前から, グラフの位置 (分けないなら None)
    splits: Optional[dict[str, np.ndarray]]
    # 画面に出す注意
    notes: list[str]


class Joined:
    def __init__(
        self, count: int, starts: Union[np.ndarray, int],
        values: Any = None, into: Union[np.ndarray, int, None] = None,
        convert: Optional[Callable[[np.ndarray], Any]] = None
    ):
        # 件数と, 件ごとの始まりの位置 (全ての件で同じ行なら, その数)
        self.count = count
        self.starts = starts

        # つなげた値 (無ければ, 件の中の番号) と, 番号が指す側の始まりの位置
        self.values = values
        self.into = into

        # numpy の番号を, 値を選べる形に直す関数
        self.convert = convert or unchanged

    def __len__(self) -> int:
        """
        件数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        count: int
            件数
        """
        return self.count

    def __getitem__(self, index: Any) -> Any:
        """
        選んだ件の値を, 1 つにつなげて返す関数

        Parameters
        ----------
        index: Any
            件の番号, 番号の並び, 範囲, 真偽値の並びのどれか

        Returns
        ----------
        chosen: Any
            つなげた値. 頂点を指す番号は, つなげた後の頂点の位置にずらす
        """
        picked = picked_items(index, self.count)
        first, sizes = spans_of(self.starts, picked)
        inner = np.arange(int(sizes.sum())) - np.repeat(
            np.cumsum(sizes) - sizes, sizes
        )
        if self.values is None:
            chosen = self.convert(inner)
            return chosen
        chosen = self.values[self.convert(np.repeat(first, sizes) + inner)]
        if self.into is not None:
            held = spans_of(self.into, picked)[1]
            shift = np.repeat(np.cumsum(held) - held, sizes)
            chosen = chosen + self.convert(shift)

        return chosen


class Owners(Joined):
    def __getitem__(self, index: Any) -> Any:
        """
        選んだ件の行ごとに, 選んだ中で何番目の件かを返す関数

        Parameters
        ----------
        index: Any
            件の番号, 番号の並び, 範囲, 真偽値の並びのどれか

        Returns
        ----------
        owners: Any
            行ごとの, 件の番号 (0 から)
        """
        sizes = spans_of(self.starts, picked_items(index, self.count))[1]
        owners = self.convert(np.repeat(np.arange(len(sizes)), sizes))

        return owners


class Counts(Joined):
    def __getitem__(self, index: Any) -> Any:
        """
        選んだ件ごとの, 頂点か辺の数を返す関数

        Parameters
        ----------
        index: Any
            件の番号, 番号の並び, 範囲, 真偽値の並びのどれか

        Returns
        ----------
        counts: Any
            件ごとの数
        """
        sizes = spans_of(self.starts, picked_items(index, self.count))[1]
        counts = self.convert(sizes)

        return counts


def unchanged(values: np.ndarray) -> np.ndarray:
    """
    渡された配列を, そのまま返す関数

    名前の無い関数は pickle できず, 入れ物を別のプロセスに渡せないため

    Parameters
    ----------
    values: np.ndarray
        配列

    Returns
    ----------
    values: np.ndarray
        同じ配列
    """
    return values


def picked_items(index: Any, count: int) -> np.ndarray:
    """
    件の選び方を, 番号の並びにそろえる関数

    Parameters
    ----------
    index: Any
        件の番号, 番号の並び, 範囲, 真偽値の並びのどれか
    count: int
        件数

    Returns
    ----------
    picked: np.ndarray
        0 からの番号

    Raises
    ----------
    IndexError
        件数の外の番号の場合
    """
    if isinstance(index, slice):
        picked = np.arange(count)[index]
        return picked
    if hasattr(index, "detach"):
        index = index.detach().cpu().numpy()
    chosen = np.atleast_1d(np.asarray(index))
    if chosen.dtype == bool:
        picked = np.flatnonzero(chosen)
        return picked
    chosen = chosen.astype(np.int64)
    if len(chosen) and not -count <= chosen.min() <= chosen.max() < count:
        raise IndexError(f"件の番号は 0 から {count - 1} までです。")
    picked = np.where(chosen < 0, chosen + count, chosen)

    return picked


def spans_of(
    starts: Union[np.ndarray, int], picked: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    選んだ件の, 始まりの位置と数を返す関数

    Parameters
    ----------
    starts: Union[np.ndarray, int]
        件ごとの始まりの位置 (全ての件で同じ行なら, その数)
    picked: np.ndarray
        選んだ件の番号

    Returns
    ----------
    spans: tuple[np.ndarray, np.ndarray]
        始まりの位置と数
    """
    if isinstance(starts, int):
        spans = (np.zeros(len(picked), dtype=np.int64),
                 np.full(len(picked), starts))
        return spans
    spans = (starts[picked], starts[picked + 1] - starts[picked])

    return spans


def graph_recipe(data: Data, seed: int = 0) -> dict:
    """
    グラフを書き出すレシピの下書きを作る関数

    Parameters
    ----------
    data: Data
        グラフのデータ
    seed: int = 0
        分割の乱数のシード

    Returns
    ----------
    recipe: dict
        1 枚なら「分けない」, 2 枚以上なら「グラフ」を 1 件とするレシピ (分け
        られるまとまりが 2 つだけなら, テスト用は作らない)
    """
    graphs = data.graphs
    recipe: dict[str, Any] = {"format_version": 1, "unit": "whole"}
    if len(graphs) > 1:
        networks = int(graphs.networks.max()) + 1
        one = networks == 1
        parts = len(graphs) if one else networks
        recipe = {
            "format_version": 1, "unit": "graph",
            "split": {
                "method": "random", "valid": 0.15,
                "test": 0.15 if parts > 2 else 0.0, "seed": seed,
                "same_network": "shared" if one else "separate",
            },
        }

    return recipe


def load_graph_recipe(recipe: Union[str, Path, dict], count: int) -> dict:
    """
    グラフのレシピを読み, 使えるかを確かめる関数

    Parameters
    ----------
    recipe: Union[str, Path, dict]
        レシピ (YAML のファイルか辞書)
    count: int
        グラフの数

    Returns
    ----------
    loaded: dict
        既定の値を入れたレシピのコピー

    Raises
    ----------
    ValueError
        1 件が何かを選んでいない場合と, 知らない鍵, 使えない分け方の場合
    """
    if isinstance(recipe, (str, Path)):
        loaded = yaml.safe_load(Path(recipe).read_text(encoding="utf-8"))
    else:
        loaded = copy.deepcopy(recipe)
    if not isinstance(loaded, dict):
        raise ValueError("レシピは辞書 (YAML のマップ) にしてください。")

    # 前処理の手順は, まだ使えない
    used = [key for key in EMPTY_KEYS
            if loaded.pop(key, None) not in (None, [], "none")]
    if used:
        raise ValueError(
            f"グラフのレシピには {'、'.join(used)} を書けません。前処理の手順と"
            "目的変数は、グラフではまだ使えません。"
        )
    unknown = [str(key) for key in loaded if key not in RECIPE_KEYS]
    if unknown:
        raise ValueError(
            f"グラフのレシピに知らない鍵があります: {'、'.join(unknown)}"
        )
    if loaded.setdefault("format_version", 1) != 1:
        raise ValueError(
            f"format_version {loaded['format_version']} のグラフのレシピは"
            "読めません。"
        )
    check_unit(loaded, count)
    if loaded["unit"] == "graph":
        loaded["split"] = graph_split(loaded.get("split") or {})

    return loaded


def check_unit(recipe: dict, count: int) -> None:
    """
    1 件が何かの選び方が, グラフの数と合うかを確かめる関数

    Parameters
    ----------
    recipe: dict
        レシピ
    count: int
        グラフの数

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        選んでいない場合, グラフの数と合わない場合, 「分けない」で分け方を
        書いた場合
    """
    unit = recipe.get("unit")
    names = "、".join(f"{key} ({name})" for key, name in UNIT_NAMES.items())
    if unit not in UNITS:
        raise ValueError(
            f"1 件が何かを、レシピの unit に書いてください ({names})。"
        )
    if unit == "whole" and count > 1:
        raise ValueError(
            f"グラフが {count:,} 枚あるので、「{UNIT_NAMES['whole']}」は"
            f"選べません。1 枚を 1 件とする「{UNIT_NAMES['graph']}」を選んで"
            "ください。"
        )
    if unit == "graph" and count == 1:
        raise ValueError(
            f"グラフが 1 枚だけなので、「{UNIT_NAMES['graph']}」を 1 件にすると"
            f"学習用とテスト用に分けられません。「{UNIT_NAMES['whole']}」を"
            "選んでください。"
        )
    method = (recipe.get("split") or {}).get("method", "none")
    if unit == "whole" and method != "none":
        raise ValueError(
            f"「{UNIT_NAMES['whole']}」では、1 枚のグラフを毎回全て使うので、"
            "学習用とテスト用に分けられません。分け方 (split) を消してください。"
        )
    if unit == "whole":
        recipe.pop("split", None)


def graph_split(split: dict) -> dict:
    """
    分け方に既定の値を入れ, 使えるかを確かめる関数

    Parameters
    ----------
    split: dict
        レシピの split

    Returns
    ----------
    filled: dict
        既定の値を入れた分け方 (列に書いた分け方では, 使わない割合などを除く)

    Raises
    ----------
    ValueError
        知らない鍵か値の場合と, 要る列を書いていない場合
    """
    unknown = [str(key) for key in split if key not in SPLIT_KEYS]
    if unknown:
        raise ValueError(
            f"グラフの分け方に知らない鍵があります: {'、'.join(unknown)}"
        )
    filled = {"method": "random", "valid": 0.15, "test": 0.15, "seed": 0,
              "same_network": "separate", **split}
    if filled["method"] not in GRAPH_SPLIT_METHODS:
        raise ValueError(
            f"対応していない分割の方法です: {filled['method']} "
            f"({'、'.join(GRAPH_SPLIT_METHODS)} のどれかにしてください)。"
        )
    if filled["same_network"] not in SAME_NETWORK_NAMES:
        raise ValueError(
            "split.same_network は separate か shared にしてください: "
            f"{filled['same_network']}"
        )
    if filled["method"] in ("group", "time") and not filled.get("column"):
        raise ValueError(
            "グループか時刻の順で分けるには、その列 (split.column) を書いて"
            "ください。"
        )
    if filled["method"] == "given":
        if not filled.get("column"):
            raise ValueError(
                "列に書いた分け方 (given) には、グラフごとに train、valid、"
                "test のどれかを書いた列 (split.column) が必要です。"
            )
        filled = {key: filled[key] for key in ("method", "column")}
        return filled
    if filled["method"] == "size" and not float(filled["test"]) > 0:
        raise ValueError(
            "大きいグラフをテスト用にするには、テスト用の割合 (split.test) を "
            "0 より大きくしてください。"
        )

    return filled


def formula_name(column: str) -> str:
    """
    列の名前を, 式で使える名前にする関数

    Parameters
    ----------
    column: str
        列の名前

    Returns
    ----------
    name: str
        文字, 数字, _ だけの名前 (日本語は残す)
    """
    # 式は全角の英数字を半角とみなすので, 先にそろえる
    text = unicodedata.normalize("NFKC", str(column))
    name = re.sub(r"\W+", "_", text).strip("_")
    if not name or name[0].isdigit():
        name = f"x_{name}".rstrip("_")
    if keyword.iskeyword(name):
        name += "_"

    return name


def chosen_columns(
    frame: pd.DataFrame, wanted: Optional[list], part: str, notes: list[str]
) -> list[tuple[str, Optional[str]]]:
    """
    書く列と, 付ける名前を決める関数

    Parameters
    ----------
    frame: pd.DataFrame
        頂点, 辺, グラフのどれかの値
    wanted: Optional[list]
        レシピに書いた列 (名前か, column と name の辞書. None は選んでいない)
    part: str
        値の種類 (PARTS の鍵)
    notes: list[str]
        注意を足す並び

    Returns
    ----------
    chosen: list[tuple[str, Optional[str]]]
        列の名前と, 付ける名前 (決めていなければ None)

    Raises
    ----------
    ValueError
        無い列を書いた場合と, 書き方の違う場合
    """
    label = PART_LABELS[part]
    if wanted is not None:
        items = [item if isinstance(item, dict) else {"column": item}
                 for item in wanted]
        chosen = [(item.get("column"), item.get("name")) for item in items]
        lost = [str(name) for name, _ in chosen if name not in frame.columns]
        if lost:
            raise ValueError(
                f"{label}の値に、選んだ列がありません: {'、'.join(lost)}"
            )
        return chosen

    # 選んでいなければ, 数の列と, 種類の少ない文字の列
    chosen = []
    for name in frame.columns:
        column = frame[name]
        if pd.api.types.is_numeric_dtype(column):
            chosen.append((name, None))
            continue
        try:
            kinds = column.nunique()
        except TypeError:
            # 並びや辞書の値は, 種類を数えられない
            kinds = MAX_KINDS + 1
        if is_text(column) and kinds <= MAX_KINDS and (
            kinds < column.notna().sum()
        ):
            chosen.append((name, None))
            continue
        notes.append(
            f"{label}の列「{name}」は、行ごとに違う文字か、数にできない値なので"
            "入れていません。使うなら、書き出す列に選んでください。"
        )

    return chosen


def is_text(column: pd.Series) -> bool:
    """
    文字の列かを返す関数

    Parameters
    ----------
    column: pd.Series
        列

    Returns
    ----------
    text: bool
        文字の列か (日時や辞書の列は False)
    """
    text = pd.api.types.is_string_dtype(column.dtype) or bool(
        column.dropna().map(lambda value: isinstance(value, str)).all()
    )

    return text


def coded(
    column: pd.Series, label: str, learned: Optional[np.ndarray] = None
) -> tuple[np.ndarray, Optional[list[str]], Optional[np.ndarray]]:
    """
    列を, 数の配列にする関数

    Parameters
    ----------
    column: pd.Series
        列
    label: str
        エラーに書く列の呼び名
    learned: Optional[np.ndarray] = None
        文字の種類の一覧を作る行 (学習用の行. None は全ての行)

    Returns
    ----------
    result: tuple[np.ndarray, Optional[list[str]], Optional[np.ndarray]]
        値 (数は float32 で, 欠けた値は 0. 文字は番号の int64 で, 欠けた値と
        一覧に無い文字は一覧の数), 番号ごとの文字 (数の列は None), 値のある行
        (欠けた値が無ければ None)

    Raises
    ----------
    ValueError
        数にも種類にもできない列の場合
    """
    known = column.notna().to_numpy()
    given = None if known.all() else known
    if pd.api.types.is_numeric_dtype(column):
        values = column.astype("float64").fillna(0).to_numpy(np.float32)
        result = (values, None, given)
        return result
    if not is_text(column):
        raise ValueError(
            f"{label}は、数にも文字にもできない値なので書き出せません。"
        )
    seen = column if learned is None else column.iloc[learned]
    kinds = sorted(seen.dropna().unique())
    codes = pd.Index(kinds, dtype=object).get_indexer(column.astype(object))
    result = (np.where(codes < 0, len(kinds), codes).astype(np.int64),
              [str(kind) for kind in kinds], given)

    return result


def filled_notes(column: Column, label: str) -> list[str]:
    """
    値の無い行と, 学習用に無い文字の行に入れた数を伝える文を作る関数

    Parameters
    ----------
    column: Column
        書く値
    label: str
        文に書く列の呼び名

    Returns
    ----------
    notes: list[str]
        注意の文 (どちらの行も無ければ空)
    """
    notes = []
    filled = "値を 0" if column.kinds is None else (
        f"番号を {len(column.kinds)}"
    )
    empty = 0 if column.known is None else int((~column.known).sum())
    if empty:
        notes.append(
            f"{label}は、値の無い行が {empty:,} 行あります。{filled} にし、値が"
            f"あるかどうか (1 か 0) を {column.name}_known に入れました。"
        )
    if column.kinds is None:
        return notes
    unseen = int((column.values == len(column.kinds)).sum()) - empty
    if unseen:
        notes.append(
            f"{label}は、学習用のグラフに無い文字が {unseen:,} 行あります。学習"
            f"用にある文字と混ざらないように、{filled} にしました。"
        )

    return notes


def value_columns(
    data: Data, recipe: dict, splits: Optional[dict[str, np.ndarray]],
    notes: list[str]
) -> list[Column]:
    """
    頂点, 辺, グラフの値の列を, 名前の付いた配列にする関数

    Parameters
    ----------
    data: Data
        グラフのデータ
    recipe: dict
        レシピ
    splits: Optional[dict[str, np.ndarray]]
        分割の名前から, グラフの位置 (分けないなら None)
    notes: list[str]
        注意を足す並び

    Returns
    ----------
    columns: list[Column]
        書く値

    Raises
    ----------
    ValueError
        付けた名前を式で使えない場合と, 名前が重なる場合
    """
    frames = {
        "nodes": data.graphs.nodes, "edges": data.graphs.edges,
        "graphs": data.frame.drop(columns=[
            name for name in COUNTED if name in data.frame.columns
        ]),
    }

    # 書く列を選んでいなければ, 分け方を書いた列は学習に使う値に入れない
    split = recipe.get("split") or {}
    marked = split.get("column") if split.get("method") == "given" else None
    held = [part for part, frame in frames.items()
            if recipe.get(part) is None and marked in frame.columns]
    if held:
        frames.update({
            part: frames[part].drop(columns=[marked]) for part in held
        })
        notes.append(
            f"列「{marked}」は、分け方に使ったので、学習に使う値には入れてい"
            "ません。使うなら、書き出す列に選んでください。"
        )
    chosen = [
        (part, column, name) for part, frame in frames.items()
        for column, name in chosen_columns(
            frame, recipe.get(part), part, notes
        )
    ]

    # 頂点か辺の列から選んだグラフの列は, 頂点か辺の値として書いてある
    if recipe.get("graphs") is None:
        held = {column for part, column, _ in chosen if part != "graphs"}
        chosen = [item for item in chosen
                  if item[0] != "graphs" or item[1] not in held]
    names = array_names(chosen)

    # 文字の種類の一覧は, 学習用のグラフの行だけから作る
    learned = {
        part: None if splits is None or starts is None
        else graph_rows(starts, splits["train"])
        for part, starts in part_starts(data.graphs).items()
    }
    columns = []
    for (part, column, _), name in zip(chosen, names):
        label = f"{PART_LABELS[part]}の列「{column}」"
        values, kinds, known = coded(frames[part][column], label,
                                     learned[part])
        if known is not None and f"{name}_known" in names:
            raise ValueError(
                f"{label}の、値があるかどうかを入れる名前 {name}_known が、別の"
                "列の名前と重なっています。レシピの列に name を書いて、違う名前を"
                "付けてください。"
            )
        columns.append(Column(name, part, str(column), values, kinds, known))
        notes.extend(filled_notes(columns[-1], label))

    return columns


def array_names(
    chosen: list[tuple[str, str, Optional[str]]]
) -> list[str]:
    """
    書く列に, 重ならない名前を付ける関数

    Parameters
    ----------
    chosen: list[tuple[str, str, Optional[str]]]
        値の種類, 列の名前, レシピで付けた名前 (無ければ None)

    Returns
    ----------
    names: list[str]
        配列の名前. 頂点と辺で同じ名前の列は, node_ と edge_ を前に付ける

    Raises
    ----------
    ValueError
        付けた名前を式で使えない場合と, 名前が重なる場合
    """
    plain = [name or formula_name(column) for _, column, name in chosen]
    names = [
        given if given is not None or (
            plain.count(name) == 1 and name not in LINK_NAMES
        ) else f"{PARTS[part]}_{name}"
        for (part, _, given), name in zip(chosen, plain)
    ]
    names = [name or other for name, other in zip(names, plain)]
    for name in names:
        if name != formula_name(name) or name in LINK_NAMES:
            raise ValueError(
                f"「{name}」は、書き出す値の名前に使えません。文字、数字、_ "
                f"だけを使い、{'、'.join(LINK_NAMES)} の他にしてください。"
            )
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(
            f"書き出す値の名前が重なっています: {'、'.join(repeated)}。レシピの"
            "列に name を書いて、違う名前を付けてください。"
        )

    return names


def file_stem(name: str, index: int, used: set[str]) -> str:
    """
    値の配列を置くファイルの, 重ならない名前を決める関数

    Parameters
    ----------
    name: str
        配列の名前
    index: int
        書く順の番号
    used: set[str]
        使った名前 (小文字. 決めた名前を足す)

    Returns
    ----------
    stem: str
        拡張子を除いた名前. 英数字でない名前と, 大文字と小文字だけが違う名前は,
        value と番号にする (区別しないファイルシステムで重なるため)
    """
    stem = name
    if not name.isascii() or name.lower() in used:
        stem = f"value_{index}"
    while stem.lower() in used:
        stem += "_"
    used.update((stem.lower(), f"{stem}_known".lower()))

    return stem


def tied_groups(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """
    2 つの番号のどちらかが同じ行を, 1 つのまとまりにする関数

    Parameters
    ----------
    first: np.ndarray
        行ごとの番号
    second: np.ndarray
        行ごとの, もう一方の番号

    Returns
    ----------
    groups: np.ndarray
        まとまりの番号
    """
    # 同じ番号の行の, 最も小さい番号に合わせることを, 変わらなくなるまで繰り返す
    groups = np.arange(len(first))
    while True:
        before = groups
        for codes in (first, second):
            groups = pd.Series(groups).groupby(codes).transform(
                "min"
            ).to_numpy()
        if np.array_equal(before, groups):
            return groups


def spread_groups(
    groups: np.ndarray, wanted: dict[str, int], seed: int
) -> np.ndarray:
    """
    まとまりを崩さずに, グラフを分割に配る関数

    Parameters
    ----------
    groups: np.ndarray
        グラフごとの, まとまりの番号
    wanted: dict[str, int]
        分割の名前 (test と valid) から, 入れたい数
    seed: int
        乱数のシード

    Returns
    ----------
    labels: np.ndarray
        グラフごとの分割の名前. 入れたい数が 0 でない分割には, まとまりが
        足りる限り 1 つは入れる
    """
    sizes = pd.Series(groups).value_counts(sort=False).sort_values(
        ascending=False, kind="stable"
    )
    order = list(sizes.index)
    np.random.default_rng(seed).shuffle(order)
    named = fill_groups(order, sizes, wanted["valid"], wanted["test"])
    for split in ("test", "valid"):
        rest = [key for key in reversed(sizes.index) if named[key] == "train"]
        if wanted[split] and split not in named.values() and len(rest) > 1:
            named[rest[0]] = split
    labels = np.array([named[key] for key in groups], dtype=object)

    return labels


def assign_graphs(data: Data, split: dict) -> np.ndarray:
    """
    グラフを学習用, 検証用, テスト用に分ける関数

    Parameters
    ----------
    data: Data
        グラフのデータ
    split: dict
        分け方 (graph_split の結果)

    Returns
    ----------
    labels: np.ndarray
        グラフごとの分割の名前

    Raises
    ----------
    ValueError
        列が無い場合, 列に書いた分け方のとおりに分けられない場合, 同じ網を
        まとめると分けられない場合, 同じ大きさのグラフが多く, 大きいグラフを
        テスト用にできない場合
    """
    # 分けない場合と, 使う列
    frame, networks = data.frame, data.graphs.networks
    method, column = split["method"], split.get("column")
    if method == "none":
        return np.full(len(frame), "train", dtype=object)
    if method in ("group", "time", "given") and (
        column not in frame.columns
    ):
        raise ValueError(
            f"分け方に選んだ列「{column}」がありません (選べる列: "
            f"{'、'.join(str(name) for name in frame.columns)})。"
        )
    if method == "given":
        # 元から決まっている分け方なので, 同じ網が 2 つの分割に入っていても
        # 直さない (結果の読み方は split_notes が伝える)
        labels = written_splits(frame[column])
        return labels
    keep = split["same_network"] == "separate"
    if keep and networks.max() == 0:
        raise ValueError(
            "全てのグラフが同じ網の記録なので、網ごとには分けられません。同じ"
            "網の別の記録で確かめるなら、分け方の same_network を shared "
            f"({SAME_NETWORK_NAMES['shared']}) にしてください。その場合、学習"
            "していない網でも当たるかは分かりません。"
        )
    if method == "time":
        check_times(frame[column])
        labels = assign_splits(frame, split, {"time": column}).to_numpy(object)
        check_networks_apart(labels, networks, keep)
        check_filled(labels, split, len(frame))
        return labels

    # まとめて同じ分割に入れるグラフ
    groups = networks if keep else np.arange(len(frame))
    if method == "group":
        groups = tied_groups(groups, pd.factorize(frame[column])[0])
    valid, test = float(split["valid"]), float(split["test"])
    if valid < 0 or test < 0 or valid + test >= 1:
        raise ValueError(
            "valid と test の割合は 0 以上にし、合計を 1 未満にしてください。"
        )
    n_valid, n_test = split_counts(len(frame), valid, test)
    labels = np.full(len(frame), "train", dtype=object)
    rest = np.ones(len(frame), dtype=bool)
    if method == "size":
        limit = size_limit(frame["nodes"].to_numpy(), n_test)
        rest = frame["nodes"].to_numpy() <= limit
        labels[~rest], n_test = "test", 0
        if valid > 0 and rest.sum() == 1:
            raise ValueError(
                "大きいグラフをテスト用にすると、残りが 1 枚だけになり、学習用と"
                "検証用に分けられません。頂点の数が同じグラフは、まとめてテスト"
                f"用に入れるためです (頂点が {limit:,} 個より多いグラフは "
                f"{(~rest).sum():,} 枚)。検証用の割合を 0 にするか、ほかの分け方"
                "を選んでください。"
            )
    labels[rest] = spread_groups(
        groups[rest], {"valid": n_valid, "test": n_test}, int(split["seed"])
    )
    check_filled(labels, split, len(np.unique(groups[rest])))

    return labels


def written_splits(column: pd.Series) -> np.ndarray:
    """
    列に書いてある分け方のとおりに, グラフを割り当てる関数

    Parameters
    ----------
    column: pd.Series
        グラフごとの, 分け方の値 (train, valid, test など)

    Returns
    ----------
    labels: np.ndarray
        グラフごとの分割の名前

    Raises
    ----------
    ValueError
        値の無いグラフか, 分割の名前でない値のグラフがある場合と, 学習用の
        グラフが無い場合
    """
    named = read_splits(column)
    empty = column.isna() | (column.astype(str).str.strip() == "")
    wrong = column[named.isna() & ~empty]
    lost = [f"値の無いグラフが {empty.sum():,} 枚"] if empty.any() else []
    if len(wrong):
        lost.append(
            f"分割の名前でない値のグラフが {len(wrong):,} 枚 "
            f"(例: {wrong.iloc[0]}) "
        )
    if lost:
        raise ValueError(
            f"列「{column.name}」のとおりには分けられません。{'、'.join(lost)}"
            "あります。どのグラフの値も train、valid、test のどれかに直した"
            "データを、読み込み直してください。"
        )
    if not (named == "train").any():
        raise ValueError(
            f"列「{column.name}」に、学習用 (train) のグラフがありません。値を"
            "直したデータを読み込み直すか、ほかの分け方を選んでください。"
        )
    labels = named.to_numpy(object)

    return labels


def check_times(column: pd.Series) -> None:
    """
    時刻の順に分ける列に, 日時か数の順が付くかを確かめる関数

    Parameters
    ----------
    column: pd.Series
        グラフごとの値

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        日時として読めない値か, 空の値がある場合
    """
    times = pd.to_datetime(column, utc=True, errors="coerce")
    wrong = column[times.isna()]
    if len(wrong):
        raise ValueError(
            f"時刻の順に分ける列「{column.name}」に、日時として読めない値か空の"
            f"値が {len(wrong):,} 個あります (例: {wrong.iloc[0]})。日時か、順番の"
            "数の列を選んでください。"
        )


def size_limit(sizes: np.ndarray, count: int) -> int:
    """
    テスト用に入れるグラフの, 頂点の数の境目を決める関数

    Parameters
    ----------
    sizes: np.ndarray
        グラフごとの頂点の数
    count: int
        テスト用に入れたい数

    Returns
    ----------
    limit: int
        これより頂点の多いグラフを全てテスト用にする (入れたい数に最も近く
        なる境目. テスト用のどのグラフも, 学習用のどのグラフより大きい)

    Raises
    ----------
    ValueError
        頂点の数が全て同じ場合
    """
    kinds, counts = np.unique(sizes, return_counts=True)
    if len(kinds) == 1:
        raise ValueError(
            f"どのグラフも頂点の数が {kinds[0]:,} 個で同じなので、大きいグラフを"
            "テスト用にできません。ほかの分け方を選んでください。"
        )
    above = len(sizes) - np.cumsum(counts)[:-1]
    limit = int(kinds[np.argmin(np.abs(above - count))])

    return limit


def check_networks_apart(
    labels: np.ndarray, networks: np.ndarray, keep: bool
) -> None:
    """
    時刻の順に分けたときに, 同じ網が 2 つの分割に入っていれば止める関数

    Parameters
    ----------
    labels: np.ndarray
        グラフごとの分割の名前
    networks: np.ndarray
        グラフごとの網の番号
    keep: bool
        同じ網を 1 つの分割にまとめるか

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        まとめると決めた網が, 2 つの分割に入った場合
    """
    mixed = int((pd.Series(labels).groupby(networks).nunique() > 1).sum())
    if keep and mixed:
        raise ValueError(
            f"時刻の順に分けると、同じ網のグラフが 2 つ以上の分割に入ります "
            f"({mixed:,} 個の網)。同じ網の後の記録で確かめるなら、分け方の "
            f"same_network を shared ({SAME_NETWORK_NAMES['shared']}) にして"
            "ください。その場合、学習していない網でも当たるかは分かりません。"
        )


def check_filled(labels: np.ndarray, split: dict, count: int) -> None:
    """
    割合を書いた分割が空なら止める関数

    Parameters
    ----------
    labels: np.ndarray
        グラフごとの分割の名前
    split: dict
        分け方
    count: int
        まとめて同じ分割に入れるまとまりの数

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        割合が 0 でない分割か, 学習用に 1 枚も入らない場合
    """
    names = {"train": "学習用", "valid": "検証用", "test": "テスト用"}
    wanted = ["train"] + [name for name in ("valid", "test")
                          if float(split[name]) > 0]
    empty = [names[name] for name in wanted if name not in set(labels)]
    if empty:
        raise ValueError(
            f"{'、'.join(empty)}に入れるグラフがありません。まとめて同じ分割に"
            f"入れるグラフが多く、分けられるまとまりは {count:,} 個です。割合を "
            "0 にするか、グラフを増やしてください。"
        )


def split_notes(
    split: dict, labels: np.ndarray, networks: np.ndarray
) -> list[str]:
    """
    分け方についての注意を作る関数

    Parameters
    ----------
    split: dict
        分け方
    labels: np.ndarray
        グラフごとの分割の名前
    networks: np.ndarray
        グラフごとの網の番号

    Returns
    ----------
    notes: list[str]
        注意の文
    """
    notes = []
    count = int(networks.max()) + 1
    mixed = int((pd.Series(labels).groupby(networks).nunique() > 1).sum())
    if mixed:
        notes.append(
            f"{mixed:,} 個の網は、記録が 2 つ以上の分割に入っています。テストの"
            "結果は、学習した網の別の記録への当たり方で、学習していない網への"
            "当たり方ではありません。"
        )
    elif count < len(labels) and len(set(labels)) > 1:
        given = split["method"] == "given"
        kept = "入っています" if given else "まとめました"
        notes.append(
            f"同じ網の記録は、同じ分割に{kept} (元の網は {count:,} 個)。"
            "テストの結果は、学習していない網への当たり方です。"
        )

    return notes


def plan_graphs(data: Data, recipe: Union[str, Path, dict]) -> Plan:
    """
    書き出す値と分け方を, 書く前に決める関数 (画面で中身を見るときにも使う)

    Parameters
    ----------
    data: Data
        グラフのデータ
    recipe: Union[str, Path, dict]
        レシピ

    Returns
    ----------
    plan: Plan
        レシピ, 値の列, 分割ごとのグラフの位置, 注意

    Raises
    ----------
    ValueError
        グラフのデータでない場合と, レシピを使えない場合
    """
    if data.graphs is None:
        raise ValueError(f"{data.kind} のデータはグラフではありません。")
    graphs = data.graphs
    loaded = load_graph_recipe(recipe, len(graphs))
    notes = [item["message"]
             for item in link_findings(graphs, link_facts(graphs))]
    if loaded["unit"] == "whole":
        columns = value_columns(data, loaded, None, notes)
        plan = Plan(loaded, columns, None, [
            f"「{UNIT_NAMES['whole']}」なので、1 枚のグラフを毎回全て使います。"
            "学習用、検証用、テスト用の区別はありません。", *notes
        ])
        return plan
    labels = assign_graphs(data, loaded["split"])
    splits = {
        name: np.flatnonzero(labels == name)
        for name in ("train", "valid", "test") if (labels == name).any()
    }
    columns = value_columns(data, loaded, splits, notes)
    notes = split_notes(loaded["split"], labels, graphs.networks) + notes
    plan = Plan(loaded, columns, splits, notes)

    return plan


def part_starts(graphs: Graphs) -> dict[str, Optional[np.ndarray]]:
    """
    値の種類ごとの, グラフの始まりの位置を返す関数

    Parameters
    ----------
    graphs: Graphs
        グラフ

    Returns
    ----------
    starts: dict[str, Optional[np.ndarray]]
        値の種類 (PARTS の鍵) から, 始まりの位置 (全てのグラフで同じ表は None)
    """
    starts = {
        "nodes": graphs.node_starts, "edges": graphs.edge_starts,
        "graphs": np.arange(len(graphs) + 1),
    }

    return starts


def graph_rows(starts: np.ndarray, picked: np.ndarray) -> np.ndarray:
    """
    選んだグラフの, つなげた表の中の行を返す関数

    Parameters
    ----------
    starts: np.ndarray
        グラフごとの始まりの位置
    picked: np.ndarray
        グラフの位置

    Returns
    ----------
    rows: np.ndarray
        行の番号
    """
    first, sizes = spans_of(starts, picked)
    inner = np.arange(int(sizes.sum())) - np.repeat(
        np.cumsum(sizes) - sizes, sizes
    )
    rows = np.repeat(first, sizes) + inner

    return rows


class Writer:
    def __init__(self, target: Path, graphs: Graphs, plan: Plan):
        # 書くディレクトリと, 書くもの
        self.target = target
        self.graphs = graphs
        self.plan = plan

        # 値の種類ごとの, グラフの始まりの位置
        self.starts = part_starts(graphs)

    def save(self, part: str, stem: str, values: np.ndarray) -> dict:
        """
        1 つの配列を, 分割ごとのファイルに書く関数

        Parameters
        ----------
        part: str
            値の種類 (PARTS の鍵)
        stem: str
            ファイルの名前の, 分割の後ろに付ける部分
        values: np.ndarray
            全てのグラフをつなげた値

        Returns
        ----------
        files: dict
            shared (全ての件で同じ値か) と, file (同じ値か, 分けない場合) か
            files (分割の名前からファイルの名前)
        """
        shared = self.plan.splits is not None and self.starts[part] is None
        if shared or self.plan.splits is None:
            np.save(self.target / f"{stem}.npy", values, allow_pickle=False)
            files = {"shared": shared, "file": f"{stem}.npy"}
            return files
        names = {}
        for split, picked in self.plan.splits.items():
            names[split] = f"{split}_{stem}.npy"
            np.save(self.target / names[split],
                    values[graph_rows(self.starts[part], picked)],
                    allow_pickle=False)
        files = {"shared": False, "files": names}

        return files

    def arrays(self) -> list[dict]:
        """
        つながりと値の配列を書き, 説明を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        arrays: list[dict]
            配列ごとの説明
        """
        arrays = [
            {"name": name, "per": "edge", "points_to": NODE,
             "dtype": "int64", **self.save("edges", name, values)}
            for name, values in (
                (SOURCE, self.graphs.src), (TARGET, self.graphs.dst)
            )
        ]
        used = {SOURCE, TARGET, *(f"{name}_starts" for name in PARTS.values())}
        for index, item in enumerate(self.plan.columns):
            stem = file_stem(item.name, index, used)
            entry = {
                "name": item.name, "per": PARTS[item.part],
                "points_to": None, "column": item.column,
                "dtype": str(item.values.dtype),
                **self.save(item.part, stem, item.values),
            }
            if item.kinds is not None:
                entry["kinds"] = item.kinds
            arrays.append(entry)
            if item.known is not None:
                arrays.append({
                    "name": f"{item.name}_known", "per": PARTS[item.part],
                    "points_to": None, "known_of": item.name,
                    "missing": int((~item.known).sum()), "dtype": "float32",
                    **self.save(item.part, f"{stem}_known",
                                item.known.astype(np.float32)),
                })

        return arrays

    def spans(self) -> dict:
        """
        グラフごとの始まりの位置を, 分割ごとに書く関数

        Parameters
        ----------
        None

        Returns
        ----------
        spans: dict
            頂点 (node) と辺 (edge) ごとの, count (1 枚の数. 分けないか, 全ての
            グラフで同じ表の場合) か starts (分割の名前からファイルの名前)
        """
        spans: dict[str, dict] = {}
        for part in ("nodes", "edges"):
            starts, name = self.starts[part], PARTS[part]
            if self.plan.splits is None or starts is None:
                spans[name] = {"count": len(getattr(self.graphs, part))}
                continue
            files = {}
            for split, picked in self.plan.splits.items():
                sizes = np.diff(starts)[picked]
                files[split] = f"{split}_{name}_starts.npy"
                np.save(
                    self.target / files[split],
                    np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
                    allow_pickle=False
                )
            spans[name] = {"starts": files}

        return spans

    def names(self, frame: pd.DataFrame) -> dict:
        """
        頂点の元の名前と, グラフごとの表を書く関数

        Parameters
        ----------
        frame: pd.DataFrame
            1 枚を 1 行にした表

        Returns
        ----------
        files: dict
            nodes (頂点の名前の表) と graphs (グラフごとの表) の, ファイルの
            名前 (分割で違うものは, 分割の名前からファイルの名前)
        """
        names = pd.DataFrame({NODE: self.graphs.node_names.astype(str)})
        if self.plan.splits is None:
            files = {"nodes": write_frame(names, self.target / "nodes"),
                     "graphs": write_frame(frame, self.target / "graphs")}
            return files
        files = {"nodes": {}, "graphs": {}}
        for split, picked in self.plan.splits.items():
            files["graphs"][split] = write_frame(
                frame.iloc[picked].reset_index(drop=True),
                self.target / f"{split}_graphs"
            )
            if self.starts["nodes"] is None:
                continue
            rows = graph_rows(self.starts["nodes"], picked)
            files["nodes"][split] = write_frame(
                names.iloc[rows].reset_index(drop=True),
                self.target / f"{split}_nodes"
            )
        if self.starts["nodes"] is None:
            files["nodes"] = write_frame(names, self.target / "nodes")

        return files


def split_sizes(graphs: Graphs, splits: dict[str, np.ndarray]) -> dict:
    """
    分割ごとの, グラフ, 元の網, 頂点の数をまとめる関数

    Parameters
    ----------
    graphs: Graphs
        グラフ
    splits: dict[str, np.ndarray]
        分割の名前から, グラフの位置

    Returns
    ----------
    sizes: dict
        分割の名前から, graphs (グラフの数), networks (元の網の数), nodes と
        edges (1 枚の数の, 最小と最大)
    """
    counts = {
        part: np.full(len(graphs), len(getattr(graphs, part)))
        if starts is None else np.diff(starts)
        for part, starts in (
            ("nodes", graphs.node_starts), ("edges", graphs.edge_starts)
        )
    }
    sizes = {
        split: {
            "graphs": len(picked),
            "networks": len(np.unique(graphs.networks[picked])),
            **{part: [int(count[picked].min()), int(count[picked].max())]
               for part, count in counts.items()},
        }
        for split, picked in splits.items()
    }

    return sizes


def export_graphs(
    data: Data, recipe: Union[str, Path, dict], path: Union[str, Path],
    name: Optional[str] = None, overwrite: bool = False,
    parent: Optional[int] = None
) -> dict:
    """
    グラフを, 学習用のディレクトリに書き出す関数 (export_dataset から呼ぶ)

    Parameters
    ----------
    data: Data
        グラフのデータ
    recipe: Union[str, Path, dict]
        レシピ (鍵は RECIPE_KEYS)
    path: Union[str, Path]
        書き出すディレクトリ
    name: Optional[str] = None
        データセットの名前 (省略するとディレクトリの名前)
    overwrite: bool = False
        既にあるディレクトリを置き換えるか
    parent: Optional[int] = None
        書き出す場所の親のディレクトリの記述子 (export_dataset と同じ)

    Returns
    ----------
    info: dict
        書き出した dataset.yaml の中身
    """
    plan = plan_graphs(data, recipe)
    final, target = start_writing(path, overwrite, parent)
    try:
        writer = Writer(target, data.graphs, plan)
        facts = link_facts(data.graphs)
        (target / "recipe.yaml").write_text(
            yaml.safe_dump(to_plain(plan.recipe), allow_unicode=True,
                           sort_keys=False),
            encoding="utf-8"
        )
        info = {
            "format_version": GRAPHS_FORMAT_VERSION,
            "name": name or final.name,
            "created_at": dt.datetime.now().astimezone().isoformat(),
            "kind": data.kind,
            "task": "none",
            "unit": plan.recipe["unit"],
            "divided": plan.splits is not None,
            "arrays": writer.arrays(),
            "spans": writer.spans(),
            "names": writer.names(data.frame),
            "links": {
                "repeated_edges": facts["repeated_edges"]["rows"],
                "self_loops": facts["self_loops"],
                "isolated_nodes": facts["isolated_nodes"]["count"],
            },
            **({} if plan.splits is None else
               {"splits": split_sizes(data.graphs, plan.splits)}),
            "source": to_plain(shared_source(data)),
            "recipe": "recipe.yaml",
            "notes": plan.notes,
        }
        finish_writing(target, final, info, parent)
    except Exception:
        drop_writing(target, parent)
        raise

    return info


class NotForGraphs(ValueError, AttributeError):
    pass


class GraphDataset:
    def __init__(self, path: Path, info: dict, recipe: dict, place: Callable):
        # 場所, 説明, レシピ
        self.path = path
        self.info = info
        self.recipe = recipe

        # 説明に書かれたファイルを, データセットの中に限って開く関数
        self.place = place

    def __getattr__(self, name: str) -> Any:
        """
        1 行が 1 件のデータセットの関数を呼ばれたときに, 代わりを伝えて止まる
        関数

        Parameters
        ----------
        name: str
            属性の名前

        Returns
        ----------
        value: Any
            返さない

        Raises
        ----------
        NotForGraphs
            1 行が 1 件のデータセットにだけある名前の場合
        AttributeError
            知らない名前の場合
        """
        if name in Dataset.__annotations__ or (
            not name.startswith("_") and hasattr(Dataset, name)
        ):
            raise NotForGraphs(f"{name} は使えません。{self.guide()}")
        raise AttributeError(name)

    def guide(self) -> str:
        """
        値を受け取る関数の案内の文を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        text: str
            1 件が何かと, 使う関数
        """
        if self.info["unit"] == "whole":
            text = (
                f"このデータセットは「{UNIT_NAMES['whole']}」で書き出したので、"
                "学習用、検証用、テスト用の区別がありません。whole() で、グラフ"
                "全体の値を名前ごとに受け取ってください。"
            )
        else:
            text = (
                "このデータセットは、大きさの違うグラフの 1 枚を 1 件とするので、"
                "1 つの配列にできません。joined(\"train\") などで、選んだグラフを"
                "つなげて返す入れ物を名前ごとに受け取ってください。"
            )

        return text

    def read(self, name: str, numpy: bool) -> Any:
        """
        配列のファイルを読む関数

        Parameters
        ----------
        name: str
            ファイルの名前
        numpy: bool
            numpy の配列のまま返すか (False なら PyTorch のテンソル)

        Returns
        ----------
        values: Any
            配列
        """
        values = np.load(self.place(name), allow_pickle=False)
        if numpy:
            return values

        # PyTorch は使うときだけ読み込む
        import torch

        values = torch.from_numpy(values)

        return values

    def whole(self, numpy: bool = False) -> dict[str, Any]:
        """
        「分けない」で書き出したグラフの, 全体の値を返す関数

        Parameters
        ----------
        numpy: bool = False
            numpy の配列で返すか (False なら PyTorch のテンソル)

        Returns
        ----------
        values: dict[str, Any]
            名前から値. 頂点の番号 node, 辺の両端の頂点の番号 src と dst, 頂点と
            辺の数 nodes と edges (長さ 1), 書き出した列の値 (頂点の列は頂点の
            順, 辺の列は辺の順, グラフの列は長さ 1)

        Raises
        ----------
        NotForGraphs
            1 枚を 1 件として書き出したデータセットの場合
        """
        if self.info["unit"] != "whole":
            raise NotForGraphs(f"whole() は使えません。{self.guide()}")
        spans, convert = self.info["spans"], converter(numpy)
        values = {
            NODE: convert(np.arange(spans[NODE]["count"])),
            NODE_COUNT: convert(np.array([spans[NODE]["count"]])),
            EDGE_COUNT: convert(np.array([spans["edge"]["count"]])),
        }
        for item in self.info["arrays"]:
            values[item["name"]] = self.read(item["file"], numpy)

        return values

    def joined(self, split: str, numpy: bool = False) -> dict[str, Any]:
        """
        1 枚を 1 件とする分割の, 選んだグラフをつなげて返す入れ物を返す関数

        入れ物は len() で件数を返し, value[index] で選んだグラフの値を 1 つに
        つなげて返す. src と dst は, つなげた後の頂点の位置を指す. PyTorch
        Geometric の edge_index は src と dst を重ねたもの, batch は graph と
        同じ

        Parameters
        ----------
        split: str
            train, valid, test のどれか
        numpy: bool = False
            numpy の配列で返すか (False なら PyTorch のテンソル)

        Returns
        ----------
        values: dict[str, Any]
            名前から入れ物. グラフの中の頂点の番号 node, 頂点ごとの, 選んだ中で
            何番目のグラフか graph, 辺の両端 src と dst, グラフごとの頂点と辺の
            数 nodes と edges, 書き出した列の値 (グラフの列は, 1 枚に 1 つの値の
            配列)

        Raises
        ----------
        NotForGraphs
            「分けない」で書き出したデータセットの場合
        ValueError
            分割が無い場合
        """
        if self.info["unit"] != "graph":
            raise NotForGraphs(f"joined() は使えません。{self.guide()}")
        self.check_split(split)
        count = self.info["splits"][split]["graphs"]
        starts = {name: self.starts(name, split)
                  for name in self.info["spans"]}
        starts[GRAPH] = np.arange(count + 1)
        values = joined_values(count, starts, (
            (item["name"], item["per"], item["points_to"], self.read(
                item["file"] if item["shared"] else item["files"][split], numpy
            )) for item in self.info["arrays"]
        ), converter(numpy))

        return values

    def check_split(self, split: Optional[str]) -> None:
        """
        分割の名前が, 書き出したものにあるかを確かめる関数

        Parameters
        ----------
        split: Optional[str]
            分割の名前

        Returns
        ----------
        None

        Raises
        ----------
        ValueError
            分割が無い場合
        """
        splits = self.info["splits"]
        if split not in splits:
            raise ValueError(
                f"分割 {split} はありません (あるのは {'、'.join(splits)})。"
            )

    def starts(self, name: str, split: str) -> Union[np.ndarray, int]:
        """
        分割のグラフごとの, 頂点や辺の始まりの位置を返す関数

        Parameters
        ----------
        name: str
            説明の spans の鍵 (node, edge)
        split: str
            分割の名前

        Returns
        ----------
        starts: Union[np.ndarray, int]
            始まりの位置 (全てのグラフで同じ表なら, 1 枚の数)
        """
        span = self.info["spans"][name]
        if "count" in span:
            starts: Union[np.ndarray, int] = int(span["count"])
        else:
            starts = self.read(span["starts"][split], True)

        return starts

    def table(self, part: str, split: Optional[str] = None) -> pd.DataFrame:
        """
        結果を元の名前で見るための表を返す関数

        Parameters
        ----------
        part: str
            nodes (頂点の元の名前) か graphs (グラフの元の名前と, 数や値)
        split: Optional[str] = None
            分割の名前 (「分けない」では要らない)

        Returns
        ----------
        frame: pd.DataFrame
            joined か whole が返す頂点かグラフの順の表. 分割した頂点の表は,
            グラフの名前の列 graph も持つ
        """
        file = self.info["names"][part]
        if self.info["unit"] == "whole":
            frame = read_frame(self.place(file))
            return frame
        self.check_split(split)
        frame = read_frame(self.place(
            file[split] if isinstance(file, dict) else file
        ))
        if part == "graphs":
            return frame

        # 頂点の行に, グラフの名前を付ける
        names = self.table("graphs", split)[GRAPH_COLUMN].to_numpy()
        starts = self.starts(NODE, str(split))
        rows = Joined(len(names), starts, np.arange(len(frame)))[:]
        owners = Owners(len(names), starts)[:]
        frame = frame.iloc[rows].reset_index(drop=True)
        frame.insert(0, GRAPH_COLUMN, names[owners])

        return frame


def joined_values(
    count: int, starts: dict[str, Union[np.ndarray, int]],
    arrays: Iterable[tuple[str, str, Optional[str], Any]],
    convert: Callable[[np.ndarray], Any]
) -> dict[str, Any]:
    """
    つながりと値の配列を, グラフの番号で選べる入れ物にする関数

    Parameters
    ----------
    count: int
        グラフの数
    starts: dict[str, Union[np.ndarray, int]]
        何ごとの値か (node, edge, graph) から, グラフごとの始まりの位置
    arrays: Iterable[tuple[str, str, Optional[str], Any]]
        値の名前, 何ごとの値か, 番号が指す先 (番号でなければ None), 値
    convert: Callable[[np.ndarray], Any]
        numpy の配列を, 渡す形に直す関数

    Returns
    ----------
    values: dict[str, Any]
        名前から入れ物 (グラフごとの値は, 番号をずらさないなら配列のまま)
    """
    values: dict[str, Any] = {
        NODE: Joined(count, starts[NODE], convert=convert),
        GRAPH: Owners(count, starts[NODE], convert=convert),
        NODE_COUNT: Counts(count, starts[NODE], convert=convert),
        EDGE_COUNT: Counts(count, starts["edge"], convert=convert),
    }
    for name, per, into, held in arrays:
        values[name] = held if per == GRAPH and into is None else Joined(
            count, starts[per], held, starts.get(into), convert
        )

    return values


def converter(numpy: bool) -> Callable[[np.ndarray], Any]:
    """
    numpy の配列を, 渡す形に直す関数を返す関数

    Parameters
    ----------
    numpy: bool
        numpy の配列のまま渡すか

    Returns
    ----------
    convert: Callable[[np.ndarray], Any]
        配列を直す関数
    """
    if numpy:
        return unchanged

    # PyTorch は使うときだけ読み込む
    import torch

    convert = torch.from_numpy

    return convert


def read_frame(file: Path) -> pd.DataFrame:
    """
    名前の表を読む関数

    Parameters
    ----------
    file: Path
        parquet か csv のファイル

    Returns
    ----------
    frame: pd.DataFrame
        表 (名前の列は, csv でも文字のまま)
    """
    if file.suffix == ".parquet":
        frame = pd.read_parquet(file)
        return frame
    # 変換の関数を渡した列は, 001 や NA も文字のまま残る
    frame = pd.read_csv(file, converters={NODE: str, GRAPH_COLUMN: str})

    return frame


def check_arrays(info: dict) -> None:
    """
    配列が何ごとの値かと, 番号が指す先を, このライブラリが読めるかを確かめる
    関数

    Parameters
    ----------
    info: dict
        説明 (dataset.yaml)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        区切り (spans) の書かれていないものごとの値か, それを指す番号がある場合
    """
    spans = tuple(info["spans"])
    for item in info["arrays"]:
        per, into = item["per"], item["points_to"]
        if per in (*spans, GRAPH) and into in (None, *spans):
            continue
        raise ValueError(
            f"配列 {item['name']} (per が {per}、points_to が {into}) は、"
            "このバージョンの ML-EDA では読めません。ML-EDA を新しくして"
            "ください。"
        )


def load_graph_dataset(
    path: Path, info: dict, place: partial
) -> GraphDataset:
    """
    書き出したグラフのデータセットを読む関数 (load_dataset から呼ぶ)

    Parameters
    ----------
    path: Path
        データセットのディレクトリ
    info: dict
        説明 (dataset.yaml)
    place: partial
        説明に書かれた場所を, データセットの中に限って返す関数

    Returns
    ----------
    dataset: GraphDataset
        説明とレシピ. 値は whole か joined を呼んだときに読む

    Raises
    ----------
    ValueError
        1 件が何かか, 配列が何ごとの値かが, このライブラリの知らないものの場合
    """
    if info.get("unit") not in UNITS:
        raise ValueError(
            f"1 件が {info.get('unit')} のデータセットは、このバージョンの "
            "ML-EDA では読めません。ML-EDA を新しくしてください。"
        )
    check_arrays(info)
    recipe = yaml.safe_load(
        place(info.get("recipe", "recipe.yaml")).read_text(encoding="utf-8")
    )
    dataset = GraphDataset(path, info, recipe, place)

    return dataset
