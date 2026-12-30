"""
点群のファイルの中に, 座標と並べて書いた点ごとの値のテスト

圧力や部位の番号を .ply などの列に書いたデータを, 点群と組にした配列として読み, 点を
選んでも, 点と値の対応が崩れないかを確かめる. 値は座標から計算した数にして, 書き出し
た点から計算し直した数と照らす
"""
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import pytest
from test_filepairs import SPLIT, draft, found_codes, written
from test_point_values import PICK, check_pairs, pressures

from ml_eda import (
    Data, export_dataset, load_data, load_dataset, profile, read_cloud,
    read_cloud_values
)
from ml_eda.cloudfields import value_columns
from ml_eda.items import write_ply
from ml_eda.paired import CLOUD_PLACE

COUNT = 12

# 1 点に 3 個の値を分けて書いた列
MOVED = ("ux", "uy", "uz")


def write_table(path: Path, table: dict[str, np.ndarray]) -> None:
    """
    列の名前と値を, 拡張子に合わせた点群のファイルに書く関数

    Parameters
    ----------
    path: Path
        書くファイル. .ply は float のバイナリ, .pcd と .xyz と .pts は文字. .pts に
        は列の名前を書かない
    table: dict[str, np.ndarray]
        列の名前から, 点ごとの値

    Returns
    ----------
    None
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    names, count = [*table], len(table["x"])
    values = np.stack([*table.values()], axis=1).astype("<f4")
    lines = [" ".join(map(repr, row)) for row in values.tolist()]
    if path.suffix == ".ply":
        head = "\n".join([
            "ply", "format binary_little_endian 1.0",
            f"element vertex {count}",
            *(f"property float {name}" for name in names), "end_header", ""
        ])
        path.write_bytes(head.encode("ascii") + values.tobytes())
        return
    head = {
        ".pcd": [f"FIELDS {' '.join(names)}", "SIZE" + " 4" * len(names),
                 "TYPE" + " F" * len(names), "COUNT" + " 1" * len(names),
                 f"POINTS {count}", "DATA ascii"],
        ".xyz": [" ".join(names)], ".pts": [str(count)],
    }[path.suffix]
    path.write_text("\n".join([*head, *lines, ""]), encoding="ascii")


def write_fields(
    root: Path, names: Sequence[str] = ("pressure",), suffix: str = ".ply",
    counts: Sequence[int] = (40, 55, 70), folders: Sequence[str] = (),
    without: Sequence[int] = (), given: Optional[dict] = None
) -> Path:
    """
    座標から計算した値を持つ点群を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    names: Sequence[str] = ("pressure",)
        値の列の名前. 2 つ目からは, 1 つ目の 2 倍, 3 倍の値
    suffix: str = ".ply"
        拡張子
    counts: Sequence[int] = (40, 55, 70)
        点の数 (件ごとに順に使う)
    folders: Sequence[str] = ()
        入れるフォルダ (件ごとに順に使う. 空なら直下)
    without: Sequence[int] = ()
        値の列を書かない件の番号
    given: Optional[dict] = None
        足す列の名前から値 (1 つの数)

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    rng = np.random.default_rng(0)
    for index in range(COUNT):
        points = rng.normal(size=(counts[index % len(counts)], 3)).astype(
            np.float32
        )
        values = pressures(points)
        table = {axis: points[:, k] for k, axis in enumerate("xyz")}
        if index not in without:
            table.update({name: values * (k + 1)
                          for k, name in enumerate(names)})
        table.update({name: np.full(len(points), value)
                      for name, value in (given or {}).items()})
        folder = folders[index % len(folders)] if folders else ""
        write_table(root / folder / f"{index:03}{suffix}", table)

    return root


def load_fields(root: Path) -> tuple[Data, list[dict]]:
    """
    点群として読み, 組にした配列の記録を返す関数

    Parameters
    ----------
    root: Path
        読むフォルダ

    Returns
    ----------
    data: Data
        読み込んだデータ
    records: list[dict]
        組にした配列の記録
    """
    data = load_data(root, loader="pointcloud")
    records = data.source.get("paired_arrays") or []

    return data, records


def grouped(text: str) -> dict[str, list[str]]:
    """
    座標の列に続けて書いた列の, まとめ方を返す関数

    Parameters
    ----------
    text: str
        空白で区切った列の名前

    Returns
    ----------
    groups: dict[str, list[str]]
        value_columns の結果
    """
    groups = value_columns(["x", "y", "z", *text.split()])

    return groups


@pytest.mark.parametrize("suffix, name", (
    (".ply", "pressure"), (".pcd", "pressure"), (".xyz", "pressure"),
    (".pts", "intensity")
))
def test_values_inside_follow_their_points(
    tmp_path: Path, suffix: str, name: str
) -> None:
    """
    どの形式でも, 点群のファイルの中の値が点ごとの値になり, 点を選んでも組のままか
    """
    root = write_fields(tmp_path / "a", suffix=suffix)
    data, [record] = load_fields(root)
    assert data.kind == "pointcloud" and len(data.frame) == COUNT
    assert (record["layout"], record["along"], record["column"]) == (
        "cloud", "points", name
    )
    assert record["count"] == COUNT and record["shape"][1] == 1
    assert data.frame[name].iloc[3] == f"003{suffix}/{name}"
    message = found_codes(data)["paired_arrays"]["message"]
    assert f"点群 12 件のファイルの中に、点ごとの値 {name} があります" in message
    assert "1 点に 1 個の値" in message and "選ぶまで" not in message
    recipe = draft(data, item_steps=PICK)
    assert recipe["materials"] == [
        {"name": name, "kind": "array", "column": name, "align": True}
    ]
    arrays = written(data, tmp_path / "out", recipe)
    assert arrays[name].shape[1:] == (32, 1)
    check_pairs(arrays, name)


@pytest.mark.parametrize("form", ("ascii", "binary_big_endian"))
@pytest.mark.parametrize("kind", ("uchar", "int"))
def test_numbers_of_parts_are_read(
    tmp_path: Path, form: str, kind: str
) -> None:
    """
    部位の番号のような整数の列も, 小数の列と並べて読み, 数のまま書き出すか
    """
    dtype = [*((axis, ">f4") for axis in "xyz"),
             ("part", {"uchar": "u1", "int": ">i4"}[kind])]
    head = "\n".join([
        "ply", f"format {form} 1.0", "element vertex 30",
        *(f"property float {axis}" for axis in "xyz"),
        f"property {kind} part", "end_header", ""
    ]).encode("ascii")
    rng = np.random.default_rng(0)
    for index in range(COUNT):
        rows = np.zeros(30, dtype)
        for axis in "xyz":
            rows[axis] = rng.normal(size=30)
        rows["part"] = np.where(rows["x"] > 0, 2, 1)
        lines = "".join(f"{x!r} {y!r} {z!r} {part}\n"
                        for x, y, z, part in rows.tolist())
        (tmp_path / f"{index:03}.ply").write_bytes(head + (
            lines.encode("ascii") if form == "ascii" else rows.tobytes()
        ))
    data, [record] = load_fields(tmp_path)
    assert record["name"] == "part" and "aside" not in record
    arrays = written(data, tmp_path / "out", draft(data))
    expected = np.where(arrays["x"][..., :1] > 0, 2, 1)
    assert np.array_equal(arrays["part"], expected)


def test_same_counts_need_no_steps(tmp_path: Path) -> None:
    """
    点の数がそろっていれば, 下書きのまま, 全ての点と値を書き出せるか
    """
    data, _ = load_fields(write_fields(tmp_path / "a", counts=(50,)))
    arrays = written(data, tmp_path / "out", draft(data))
    assert arrays["pressure"].shape[1:] == (50, 1)
    check_pairs(arrays, "pressure")


@pytest.mark.parametrize("names, name, shown", (
    (MOVED, "u", "ux、uy、uz の 3 列を"),
    ([f"shape_{k}" for k in range(11)], "shape", "shape_0 から shape_10 まで"),
))
def test_parted_columns_are_one_value(
    tmp_path: Path, names: Sequence[str], name: str, shown: str
) -> None:
    """
    1 つの量を分けて書いた列は, 書いた順の 1 つの値にまとめ, まとめたことを伝えるか
    """
    data, [record] = load_fields(write_fields(tmp_path / "a", names))
    assert record["name"] == name and record["shape"][1] == len(names)
    assert record["columns_inside"] == [*names]
    message = found_codes(data)["paired_arrays"]["message"]
    assert shown in message and f"1 点に {len(names)} 個の値" in message
    arrays = written(data, tmp_path / "out", draft(data, item_steps=PICK))
    assert arrays[name].shape[1:] == (32, len(names))
    check_pairs(arrays, name)


def test_value_columns() -> None:
    """
    座標, 色, 法線, 詰め物の列を除き, 全てそろう量だけをまとめるか. まとめた名前がほ
    かの列と重なれば, 分けたままにするか
    """
    assert grouped("red green blue alpha nx ny nz") == {}
    assert grouped("r g b a rgb _ __0 __1 normal_x normal_y normal_z") == {}
    assert grouped("r alpha nx") == {"r": ["r"], "alpha": ["alpha"],
                                     "nx": ["nx"]}
    assert grouped("p vx vy vz") == {"p": ["p"], "v": ["vx", "vy", "vz"]}
    assert grouped("vz vx vy") == {"v": ["vx", "vy", "vz"]}
    assert grouped("vx vy q_1 q_2 s_1 s_3 column_4 column_5") == {
        "vx": ["vx"], "vy": ["vy"], "q": ["q_1", "q_2"], "s_1": ["s_1"],
        "s_3": ["s_3"], "column_4": ["column_4"], "column_5": ["column_5"]
    }
    assert grouped("u ux uy uz") == {name: [name]
                                     for name in ("u", "ux", "uy", "uz")}


def test_plain_clouds_have_no_values(tmp_path: Path) -> None:
    """
    座標と色と法線だけの点群では, 記録も列も下書きも増えないか
    """
    rng = np.random.default_rng(0)
    for index in range(COUNT):
        normals = rng.normal(size=(30, 3))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        (tmp_path / "a").mkdir(exist_ok=True)
        write_ply(tmp_path / f"a/{index:03}.ply", {
            "points": rng.normal(size=(30, 3)), "normals": normals,
            "colors": rng.integers(0, 256, (30, 3))
        })
    data, records = load_fields(tmp_path / "a")
    assert records == [] and data.frame.columns[-1] == "invalid_points"
    assert "recommended" not in profile(data)["items"]


@pytest.mark.parametrize("answer", ("folders", "table", "array"))
def test_other_answers_keep_their_draft(tmp_path: Path, answer: str) -> None:
    """
    正解がほかにあるデータでは, 下書きを変えずに, 選べることを伝えるか. 選べば書き出
    せるか
    """
    folders = ("chair", "table") if answer == "folders" else ()
    drafts = {}
    for name, columns in (("plain", ()), ("rich", ("intensity",))):
        root = write_fields(tmp_path / name, columns, folders=folders)
        if answer == "table":
            pd.DataFrame({
                "file_name": [f"{k:03}.ply" for k in range(COUNT)],
                "drag": np.arange(COUNT) / 8
            }).to_csv(root / "metadata.csv", index=False)
        elif answer == "array":
            for index in range(COUNT):
                np.save(root / f"{index:03}.npy", np.ones(4, np.float32))
        data, records = load_fields(root)
        drafts[name] = profile(data)["items"].get("recommended")
    assert drafts["plain"] == drafts["rich"]
    record = records[-1]
    assert (record["name"], record["aside"]) == ("intensity", "answered")
    messages = [item["message"] for item in profile(data)["findings"]
                if "intensity" in item["columns"]]
    assert len(messages) == 1 and "ほかにあるので、" in messages[0]
    assert "選ぶまで入れません" in messages[0]
    optional = profile(data)["items"]["optional"]
    assert optional == {"materials": [{
        "name": "intensity", "kind": "array", "column": "intensity",
        "align": True
    }]}
    recipe = {**SPLIT, "item_steps": PICK, **optional}
    check_pairs(written(data, tmp_path / "out", recipe), "intensity")


def test_values_same_everywhere_are_not_drafted(tmp_path: Path) -> None:
    """
    全ての点で同じ値 (ほかのソフトが足す印の列など) は, 選ぶまで下書きに入れないか. 正
    解がほかにあるデータでも, 同じ値だと分かる印が残るか
    """
    _, records = load_fields(write_fields(
        tmp_path / "classed", given={"flags": 0.0}, folders=("chair", "desk")
    ))
    assert [item["aside"] for item in records] == ["answered", "constant"]
    data, records = load_fields(
        write_fields(tmp_path / "a", given={"flags": 0.0})
    )
    assert [item.get("aside") for item in records] == [None, "constant"]
    assert [item["name"] for item in draft(data)["materials"]] == ["pressure"]
    optional = profile(data)["items"]["optional"]["materials"]
    assert [item["name"] for item in optional] == ["flags"]
    messages = [item["message"] for item in profile(data)["findings"]
                if item["columns"] == ["flags"]]
    assert "全ての点で値が同じなので、" in messages[0]


def test_clouds_without_the_value(tmp_path: Path) -> None:
    """
    値の列の無い件が少しなら, 下書きの手順で除くか. 半分より多ければ, 残りを除かない
    ように, 下書きに入れないか
    """
    data, [record] = load_fields(
        write_fields(tmp_path / "a", without=(2, 5))
    )
    assert record["missing"] == 2
    message = found_codes(data)["paired_missing"]["message"]
    assert "点群 2 件に、組になる点ごとの値 pressure がありません" in message
    recipe = draft(data, item_steps=PICK)
    assert recipe["steps"] == [
        {"op": "filter_rows", "column": "pressure", "compare": "notna"}
    ]
    check_pairs(written(data, tmp_path / "out", recipe), "pressure")

    data, _ = load_fields(write_fields(tmp_path / "b", without=range(8)))
    items = profile(data)["items"]
    assert "recommended" not in items and items["optional"] == {
        key: recipe[key] for key in ("materials", "steps")
    }
    message = found_codes(data)["paired_missing"]["message"]
    assert "選ぶまで入れません" in message


def test_new_cloud_gives_its_values(tmp_path: Path) -> None:
    """
    新しい 1 件の値も, 点群のファイルの中から, 書き出しと同じ点の分を読むか
    """
    root = write_fields(tmp_path / "a", MOVED)
    data, _ = load_fields(root)
    export_dataset(data, draft(data, item_steps=PICK), tmp_path / "out")
    made = load_dataset(tmp_path / "out")
    row = data.frame.iloc[4]
    cloud = root / row["path"]
    values = made.transform_material("u", row["u"], {"root": str(root)},
                                     cloud=cloud)
    points = made.transform_item(read_cloud(cloud))
    check_pairs({"x": points[None], "u": values[None]}, "u")
    # 1 つのファイルだけを渡しても, フォルダのときと同じ列ができる
    alone, [record] = load_fields(cloud)
    assert len(alone.frame) == 1 and record["columns_inside"] == [*MOVED]
    assert alone.frame["u"].iloc[0] == row["u"]


def test_one_array_file_has_no_columns(tmp_path: Path) -> None:
    """
    点群として渡した 1 つの .npy では, 4 列目からを点ごとの値の列にしないか
    """
    points = np.random.default_rng(0).normal(size=(60, 5))
    np.save(tmp_path / "scan.npy", points)
    data, records = load_fields(tmp_path / "scan.npy")
    assert records == [] and data.frame["points"].iloc[0] == 60


def test_lost_values_are_told(tmp_path: Path) -> None:
    """
    数でない値のある件では, どの点群のどの値かを伝えて止まるか
    """
    root = write_fields(tmp_path / "a", counts=(50,))
    points = np.zeros((50, 3), np.float32)
    write_table(root / "003.ply", {
        **{axis: points[:, 0] for axis in "xyz"},
        "pressure": np.full(50, np.nan)
    })
    data, _ = load_fields(root)
    with pytest.raises(ValueError, match="003.ply の中の pressure") as caught:
        export_dataset(data, draft(data), tmp_path / "out")
    assert "値の無い位置" in str(caught.value)


def test_read_cloud_values(tmp_path: Path) -> None:
    """
    1 つのファイルの値を, 名前で読めるか. 無い名前では理由を伝えるか. 名前の無い列は番
    号で呼ぶか
    """
    root = write_fields(tmp_path / "a", (*MOVED, "part"), counts=(50,))
    points = read_cloud(root / "000.ply")["points"]
    moved = read_cloud_values(root / "000.ply", "u")
    np.testing.assert_allclose(moved[:, 1], 2 * pressures(points), rtol=1e-4)
    part = read_cloud_values(str(root / "000.ply"), "part")
    np.testing.assert_allclose(part, 4 * pressures(points), rtol=1e-4)
    for name in ("ux", "speed"):
        with pytest.raises(ValueError, match=f"点ごとの値 {name} がありません"):
            read_cloud_values(root / "000.ply", name)
    place = tmp_path / "scan.xyz"
    place.write_text("0 0 0 0.5 7\n1 0 0 1.5 9\n", encoding="ascii")
    assert read_cloud_values(place, "column_4").tolist() == [0.5, 1.5]
    assert read_cloud_values(place, "column_5").tolist() == [7, 9]
    assert read_cloud(place)["colors"] is None


def test_folders_named_like_clouds_hold_arrays() -> None:
    """
    点群の拡張子で終わる名前のフォルダに置いた .npy を, 点群の中の値とみなさないか
    """
    for place in ("a.ply/000.npy", "a.ply/poses.npy[3]", "a/000.npy",
                  "a.npz/heat", "a/000.ply"):
        assert CLOUD_PLACE.fullmatch(place) is None
    for place in ("a/000.ply/heat", "a.PLY/heat", "a/b.pcd/s[0]"):
        assert CLOUD_PLACE.fullmatch(place) is not None
