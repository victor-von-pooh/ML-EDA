"""
点群と, 点ごとの値の配列の組のテスト

形の面の圧力や温度のように, 点群の 1 点ずつに値のある配列を組にしたとき, 点を選んで
も, 点と値の対応が崩れないかを確かめる. 値は座標から計算した数にして, 書き出した点か
ら計算し直した数と照らす
"""
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pytest
from test_filepairs import draft, found_codes, written

from ml_eda import (
    Data, export_dataset, load_data, load_dataset, profile
)
from ml_eda.items import write_ply
from ml_eda.media import read_cloud
from ml_eda.pointvalues import along_points

COUNT = 12

# 置き方ごとの, 点群と値の場所の形と, 記録に残る置き方
LAYOUTS = {
    "folders": ("shape/{i:03}.ply", "pressure/{i:03}.npy", "folder"),
    "beside": ("{i:03}.ply", "{i:03}.npy", "beside"),
    "numbered": ("shape/mesh_{i:03}.ply", "pressure/press_{i:03}.npy",
                 "numbered"),
    "rooms": ("room{i:03}/scan.ply", "room{i:03}/pressure.npy", "inside"),
    "table": ("shape/{i:03}.ply", "pressure/{j:03}.npy", "table"),
}

# 点の数をそろえる手順
PICK = [{"op": "sample_points", "points": 32}]


def pressures(points: np.ndarray) -> np.ndarray:
    """
    座標から, 1 点に 1 つの値を計算する関数

    Parameters
    ----------
    points: np.ndarray
        (..., 3) の座標

    Returns
    ----------
    values: np.ndarray
        (...) の値
    """
    values = points @ np.array([1.0, 10.0, 100.0])

    return values


def write_values(
    root: Path, layout: str = "folders", counts: Sequence[int] = (50,),
    width: int = 0, sides: Sequence[int] = (), lost: Sequence[int] = (),
    short: Sequence[int] = ()
) -> Path:
    """
    点群と, 座標から計算した値の組を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    layout: str = "folders"
        LAYOUTS のキー. 表の置き方では, 値のファイルの番号は点群と逆の順
    counts: Sequence[int] = (50,)
        点の数 (件ごとに順に使う)
    width: int = 0
        1 点の値の数 (0 なら, 値の軸の無い配列)
    sides: Sequence[int] = ()
        1 点の値を行列にするときの, 行と列の数 (width は, その積)
    lost: Sequence[int] = ()
        位置が数でない点を, 始めに 3 つ入れる番号
    short: Sequence[int] = ()
        値を 1 点の分だけ減らす番号

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    rng = np.random.default_rng(0)
    shape, value, _ = LAYOUTS[layout]
    rows = []
    for index in range(COUNT):
        points = rng.normal(size=(counts[index % len(counts)], 3))
        # .ply は float32 なので, 値も丸めた座標から計算する
        points = points.astype(np.float32)
        values = pressures(points)
        if width:
            values = np.stack([values * (k + 1) for k in range(width)], 1)
        if sides:
            values = values.reshape(-1, *sides)
        if index in lost:
            points[:3, 0] = np.nan
        if index in short:
            values = values[:-1]
        places = [form.format(i=index, j=COUNT - 1 - index)
                  for form in (shape, value)]
        for place in places:
            (root / place).parent.mkdir(parents=True, exist_ok=True)
        write_ply(root / places[0], {"points": points})
        np.save(root / places[1], values.astype(np.float32))
        rows.append(places)
    if layout == "table":
        pd.DataFrame(rows, columns=["file_name", "pressure"]).to_csv(
            root / "metadata.csv", index=False
        )

    return root


def load_clouds(root: Path) -> tuple[Data, dict]:
    """
    点群として読み, 組にした配列の記録を 1 つ返す関数

    Parameters
    ----------
    root: Path
        読むフォルダ

    Returns
    ----------
    data: Data
        読み込んだデータ
    record: dict
        組にした配列の記録
    """
    data = load_data(root, loader="pointcloud")
    [record] = data.source["paired_arrays"]

    return data, record


def check_pairs(arrays: dict[str, np.ndarray], name: str) -> None:
    """
    書き出した値が, 同じ番号の点の値のままかを確かめる関数

    Parameters
    ----------
    arrays: dict[str, np.ndarray]
        入力データの名前から配列
    name: str
        値の入力データの名前

    Returns
    ----------
    None
    """
    points, values = arrays["x"], arrays[name]
    assert values.shape[:2] == points.shape[:2] and values.dtype == "float32"
    expected = pressures(points)
    assert expected.std() > 1
    for place in range(values.shape[2]):
        np.testing.assert_allclose(
            values[..., place], expected * (place + 1), rtol=1e-4, atol=1e-3
        )


@pytest.mark.parametrize("counts", ((50,), (40, 55, 70)))
@pytest.mark.parametrize("layout", LAYOUTS)
def test_values_follow_their_points(
    tmp_path: Path, layout: str, counts: tuple
) -> None:
    """
    どの置き方でも, 点ごとの値として組になり, 点を選んでも点と値の組のままか
    """
    data, record = load_clouds(write_values(tmp_path / "a", layout, counts))
    assert data.kind == "pointcloud" and len(data.frame) == COUNT
    assert (record["layout"], record["along"]) == (LAYOUTS[layout][2],
                                                   "points")
    assert record["count"] == COUNT and record["shape"][1] == 1
    assert not record["odd"] and not record["unreadable"]
    message = found_codes(data)["paired_arrays"]["message"]
    assert "点ごとの値とみなしています" in message and "1 点に 1 個" in message
    assert "paired_points" not in found_codes(data)
    recipe = draft(data, item_steps=PICK)
    assert recipe["materials"] == [{
        "name": record["name"], "kind": "array", "column": record["column"],
        "align": True
    }]
    arrays = written(data, tmp_path / "out", recipe)
    assert arrays[record["name"]].shape[1:] == (32, 1)
    check_pairs(arrays, record["name"])


def test_same_counts_need_no_steps(tmp_path: Path) -> None:
    """
    点の数がそろっていれば, 手順が無くても全ての点と値を書き出せるか
    """
    data, record = load_clouds(write_values(tmp_path / "a", width=3))
    assert record["shape"] == [50, 3]
    arrays = written(data, tmp_path / "out", draft(data))
    assert arrays[record["name"]].shape[1:] == (50, 3)
    check_pairs(arrays, record["name"])


@pytest.mark.parametrize("counts", ((50,), (40, 55)))
@pytest.mark.parametrize("sides", ((3, 3), (2, 3)))
def test_matrices_are_laid_out_by_rows(
    tmp_path: Path, sides: tuple, counts: tuple
) -> None:
    """
    1 点の値が行列 (応力の 3 x 3 など) でも, 同じ点を選び, 行ごとに並べるか. 並べ方を
    伝えるか
    """
    width = sides[0] * sides[1]
    data, record = load_clouds(
        write_values(tmp_path / "a", counts=counts, width=width, sides=sides)
    )
    assert record["along"] == "points" and record["shape"][1] == width
    assert record["value_shape"] == [*sides] and not record["odd"]
    message = found_codes(data)["paired_arrays"]["message"]
    assert (f"1 点に {sides[0]} x {sides[1]} の値は、行ごとに並べて、{width} 個の"
            "値にします。") in message
    recipe = draft(data, item_steps=PICK)
    arrays = written(data, tmp_path / "out", recipe)
    assert arrays[record["name"]].shape[1:] == (32, width)
    check_pairs(arrays, record["name"])
    place = data.frame["path"].iloc[1]
    values = load_dataset(tmp_path / "out").transform_material(
        record["name"], data.frame[record["column"]].iloc[1],
        data.source, cloud=tmp_path / "a" / place
    )
    assert values.shape == (32, width)


def test_stacked_matrices_are_read(tmp_path: Path) -> None:
    """
    全ての件をまとめた 1 つの .npy でも, 1 点の値の行列を並べるか
    """
    root = write_values(tmp_path / "a", width=9, sides=(3, 3))
    places = sorted((root / "pressure").glob("*.npy"))
    np.save(root / "stress.npy", np.stack([np.load(p) for p in places]))
    for place in places:
        place.unlink()
    data, record = load_clouds(root)
    assert (record["layout"], record["shape"]) == ("stacked", [50, 9])
    arrays = written(data, tmp_path / "out", draft(data, item_steps=PICK))
    check_pairs(arrays, record["name"])


def test_lost_points_do_not_shift_values(tmp_path: Path) -> None:
    """
    位置が数でない点を除いて選ぶときも, 点と値の組がずれないか. 点が足りずに重ねる件
    も同じ
    """
    root = write_values(tmp_path / "a", counts=(20, 60), lost=range(COUNT))
    data, record = load_clouds(root)
    arrays = written(data, tmp_path / "out", draft(data, item_steps=PICK))
    assert np.isfinite(arrays["x"]).all()
    check_pairs(arrays, record["name"])


def test_marks_are_added_to_handwritten_recipes(tmp_path: Path) -> None:
    """
    レシピに align を書かなくても, 同じ点を選ぶか. 書き出したレシピには印が残り, もう
    一度使っても同じ配列になるか
    """
    data, record = load_clouds(write_values(tmp_path / "a", counts=(40, 55)))
    recipe = draft(data, item_steps=PICK)
    del recipe["materials"][0]["align"]
    first = written(data, tmp_path / "one", recipe)
    check_pairs(first, record["name"])
    kept = load_dataset(tmp_path / "one").recipe
    assert kept["materials"][0]["align"] is True
    again = written(data, tmp_path / "two", kept)
    for name, array in first.items():
        assert np.array_equal(array, again[name])


def test_steps_scale_each_value(tmp_path: Path) -> None:
    """
    値にも数値の配列の手順をかけられ, 1 点の値の何番目かごとに平均と幅がそろうか
    """
    data, record = load_clouds(
        write_values(tmp_path / "a", counts=(40, 55), width=2)
    )
    recipe = draft(data, item_steps=PICK)
    recipe["materials"][0]["item_steps"] = [{"op": "standardize_array"}]
    values = written(data, tmp_path / "out", recipe)[record["name"]]
    assert values.shape[1:] == (32, 2)
    np.testing.assert_allclose(values.mean((0, 1)), 0, atol=0.05)
    np.testing.assert_allclose(values.std((0, 1)), 1, atol=0.05)


def test_new_values_use_their_cloud(tmp_path: Path) -> None:
    """
    新しい 1 件の値は, 組の点群を渡すと, 書き出しと同じ点の値になるか. 渡さなければ理
    由を伝えて止まるか
    """
    root = write_values(tmp_path / "a", counts=(40, 55))
    data, record = load_clouds(root)
    export_dataset(data, draft(data, item_steps=PICK), tmp_path / "out")
    made = load_dataset(tmp_path / "out")
    row = data.frame.iloc[5]
    place, value = root / row["path"], row[record["column"]]
    points = made.transform_item(read_cloud(place))
    source = {"root": str(root)}
    for cloud in (place, str(place), read_cloud(place)):
        values = made.transform_material(
            record["name"], value, source, cloud=cloud
        )
        assert values.shape == (32, 1)
        check_pairs({"x": points[None], "y": values[None]}, "y")
    with pytest.raises(ValueError, match="組の点群も渡してください"):
        made.transform_material(record["name"], value, source)
    with pytest.raises(ValueError, match="55 が、点群の点の数 40 と違います"):
        made.transform_material(
            record["name"], value, source, cloud=root / "shape/004.ply"
        )


def test_wrong_counts_are_left_out(tmp_path: Path) -> None:
    """
    値の数が点の数と違う件は, 理由を伝え, 下書きの手順で除いて書き出すか. 除か
    なければ止まるか
    """
    data, record = load_clouds(
        write_values(tmp_path / "a", counts=(40, 55), short=(3, 7))
    )
    assert record["along"] == "points" and record["unreadable"] == 2
    text = "\n".join(
        item["message"] for item in found_codes(data).values()
    )
    assert "pressure/003.npy の値は 54 点の分で" in text
    assert "shape/003.ply の点の数 55 と違います" in text
    assert data.frame[record["column"]].isna().sum() == 2
    recipe = draft(data, item_steps=PICK)
    assert recipe["steps"] == [{
        "op": "filter_rows", "column": record["column"], "compare": "notna"
    }]
    check_pairs(written(data, tmp_path / "out", recipe), record["name"])
    sizes = [len(load_dataset(tmp_path / "out").materials(split)["x"])
             for split in ("train", "valid", "test")]
    assert sum(sizes) == COUNT - 2
    with pytest.raises(ValueError, match="入力データ pressure: "):
        export_dataset(data, {**recipe, "steps": []}, tmp_path / "bad")


def test_nearly_all_wrong_counts_are_told(tmp_path: Path) -> None:
    """
    どの件も数が少しだけ違えば, 点ごとの値とはみなさず, 数をそろえるように伝えるか
    """
    data, record = load_clouds(
        write_values(tmp_path / "a", counts=(50,), short=range(COUNT))
    )
    assert "along" not in record and record["shape"] == [49]
    finding = found_codes(data)["paired_points"]
    assert "点ごとの値としては読んでいません" in finding["message"]
    assert "pressure/000.npy の値は 49 点の分で" in finding["message"]
    assert "align" not in draft(data)["materials"][0]


def test_arrays_for_whole_clouds_stay_arrays(tmp_path: Path) -> None:
    """
    点群の 1 件に 1 つのカメラの位置 (3 x 4) などは, 点ごとの値とみなさず, 形のまま書
    き出すか. レシピに align を書いても, 点では選ばないか
    """
    root = write_values(tmp_path / "a", counts=(40, 55))
    for index in range(COUNT):
        np.save(root / f"pressure/{index:03}.npy",
                np.full((3, 4), index, np.float32))
    data, record = load_clouds(root)
    assert not {"along", "uneven"} & {*record} and record["shape"] == [3, 4]
    assert "paired_points" not in found_codes(data)
    recipe = draft(data, item_steps=PICK)
    recipe["materials"][0]["align"] = True
    arrays = written(data, tmp_path / "out", recipe)
    assert arrays[record["name"]].shape[1:] == (3, 4)


def test_clouds_without_arrays_are_read_as_before(tmp_path: Path) -> None:
    """
    配列の無い点群のフォルダと, 1 つの点群のファイルでは, 記録も下書きも増えないか
    """
    root = write_values(tmp_path / "a")
    for place in (root / "shape", root / "shape/000.ply"):
        data = load_data(place, loader="pointcloud")
        assert "paired_arrays" not in data.source
        assert [*data.frame.columns][:1] == ["path"]
        assert "recommended" not in profile(data)["items"]


def test_along_points_decides_by_majority() -> None:
    """
    半分より多い件で数が同じときだけ, 点ごとの値とみなすか. 点の数の分からない件は数え
    ないか
    """
    counts = [10, 20, 30, None]
    along = along_points({0: (10,), 1: (20, 2), 2: (31,), 3: (5,)}, counts)
    assert (along.values, along.different, along.near) == (True, [2], False)
    along = along_points({0: (10,), 1: (21,), 2: (31,)}, counts)
    assert (along.values, along.different, along.near) == (False, [1, 2],
                                                           True)
    along = along_points({0: (10, 2, 2), 1: (20, 2, 2), 2: ()}, counts)
    assert (along.values, along.different, along.near) == (True, [2], False)
    along = along_points({0: (11, 3, 3), 1: (21, 3, 3)}, counts)
    assert (along.values, along.near) == (False, True)
    # 写真のような配列は, 数が近くても書き間違いとみなさない
    along = along_points({0: (11, 32, 3), 1: (21, 32, 3)}, counts)
    assert (along.values, along.near) == (False, False)
    along = along_points({3: (5,)}, counts)
    assert (along.values, along.different, along.near) == (False, [], False)
